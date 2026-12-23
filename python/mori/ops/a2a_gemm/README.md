# `mori.ops.a2a_gemm` -- all-to-all fused into the fp8 or bf16 GEMM that consumes it

Ulysses sequence parallelism ends attention with every rank holding all
`world * m_local` tokens for its own `K / world` columns of heads. The
o-projection needs the opposite -- this rank's `m_local` tokens over all `K` --
times the replicated weight `B [N, K]`:

    C_d = concat_s(A_s[d*m_local:(d+1)*m_local]) @ B.T     # [m_local, N]

where source `s` owns columns `[s*k_shard, (s+1)*k_shard)` of the concatenation.
Split, that is `all_to_all_single` then a GEMM. Fused here, the GEMM starts on
this rank's own columns while the copy engines move everyone else's, and each
remote K segment is read as soon as its band of rows has landed. It is the
reverse of `mori.ops.gemm_a2a` (#695), which fuses the QKV projection's GEMM
*into* the exchange that follows it.

## How it works

The window keeps what this rank sends and what it receives side by side, in the
same per-source layout (`layout.py`):

    [ control | send: [world][m_local][k_shard] fp8 | recv: [world][m_local][k_shard] fp8 ]

`send[d]` -- the row block bound for rank `d` -- is one contiguous slab, so the
head shard goes out as one put per destination and band. The GEMM reads A one K
segment at a time from wherever it lives: `send[rank]` for this rank's own
columns, which never travel, and `recv[s]` for every other source. Only the A
addressing changes in the GEMM (row stride `k_shard`, a base per segment); the
8-wave main loop is `gemm_ar`'s, untouched.

A band is `ceil(m_tiles / chunks)` row tiles, so `chunks` need not divide the
row tiles: the last band is short, but its put moves a whole band's bytes like
the others (the poster takes one size for every band). What it reads past
`send[d]` lands in the tail of a `recv` slot sized for `chunks` whole bands
(`recv_slot_bytes`), which no tile reads; with even bands the slots are a slab
apart, as drawn above.

1. **Block 0 is the poster.** Lanes `0..world-1` each own a peer and push it
   `send[peer]` in `chunks` row bands, back to back. Each put carries a trailing
   copy-engine atomic that bumps the peer's signal counter for this rank: same
   queue, after the bytes, so seeing the count is seeing the band. Block 0 then
   computes its tile and only *then* `quiet`s, which keeps the rank from reusing
   `send` while bytes are on the wire without putting the transfer in front of
   that tile.
2. **K order.** A tile walks K starting with this rank's own segment, then the
   other sources rank-rotated, so it has `1/world` of its work before anything
   needs to arrive. Tiles go band-major: the first wave needs only band 0.
3. **The wait** (`wait=`). `segment`: every wave spins on a segment's band just
   before its first A load of it. `tile`: thread 0 waits for the band from every
   source before the prologue. Block 0 takes the last tile, which needs the last
   band anyway, so posting costs it nothing.
4. **A barrier-only kernel closes every call** and advances the epoch the
   counts are compared against: nobody may refill a peer's `recv` while that
   peer still reads it.

The signal counters are never reset, so the op counts from a snapshot of them:
`build_phases()["arm"]` takes it before the first call, and every call's closing
barrier takes it again -- after every band of that call has landed, before any
peer can post the next call's. A band has landed when its source's counter
reaches `snapshot + band + 1`, compared as `(int32)(cur - target) >= 0` so it
holds across the counter's wrap at 2^32, and a call's chunk count is its own.
The counters belong to the communicator: the (source, queue) slot this op waits
on must carry nothing else, so a second user of the communicator needs its own
queue.

**ptpc, with a scale over all heads.** The A scale is one fp32 per token over
the whole K, so it is computed before quantization from the row maxima gathered
across ranks -- what ATOM's fp8 head exchange (ROCm/ATOM#2364) already does --
and is local to the receiver. It never travels.

### Three things that cost more than the overlap saved

The first two were measured on the M3 shape below, `m_local=2048`, one round;
the third on the 70B shape.

* **A full system fence after each wait.** `cco_system_fence` is
  `__threadfence_system`, whose release half writes back L2 -- dirty with the
  kernel's own C stores -- and every wave issued one per remote segment. Fused
  `c1` took 187.5us against 132.4us for `split-sdma`. An acquire-only fence
  (`buffer_inv`) brought it to 151.8us.
* **`quiet` and a flag store per band.** The first poster drained each band
  before posting the next, so the copy engine idled between bands and more
  chunks meant *slower*. Per-band remote signals let the bands stream:
  `m_local=4096 c2` went from 199.1 to 190.2us, and the chunk count stopped
  hurting at large M.
* **Block 0 draining before its own tile.** The poster `quiet`ed right after
  posting, so block 0 started its tile only once the whole transfer had landed:
  the transfer *plus* a full tile on the critical path. With the waits switched
  off (`--wait none`, a diagnostic) the fused kernel was a flat 51us over
  `gemm-only` at both `m_local=4096` and 8192 at P=8; deferring the quiet past
  the tile took that to 9us at 4096, and took M3's best cells 2-4% lower.

`acquire="none"` drops the invalidate as well and is what the tables use. It is
correct because cco allocates windows uncached by default
(`CCO_UNCACHED_WINDOW`): A's loads from the window never hit a cached line, so
there is no stale one to invalidate, and they cannot pass the spin's loads.
`A2aGemmOp` takes it on such a window unless told otherwise; on a cached one
(`CCO_UNCACHED_WINDOW=0`) it takes `acquire="inv"`, and its fused mode refuses
`"none"` (split mode has no band waits). It decides before it allocates, so
every rank refuses alike.

## Measured

fp8 ptpc in, bf16 out, 256x256 tile. MI355X, one node (`crsuse2-m2m-v3-095`,
2026-10-28), FlyDSL 0.4.0, torch 2.12.0+rocm7.14.0. Every case runs in one
process on one communicator; a case replays its CUDA graph back to back with an
event between launches for at least 3 s and reports the median launch gap, max
over ranks; three rounds interleaved (spread 0.0-2.0%). Every case validated
every row of C at the fp8 floor (relL2 1.66e-3) against an fp32 reference, for
two different operand sets. `--acquire none` throughout.

`split-rccl` is `all_to_all_single` and the same GEMM; `split-sdma` is push,
barrier, the same GEMM, barrier. Times in us.

**MiniMax-M3 o-projection at Ulysses SP4** -- `K = N = 6144`, P=4,
`k_shard = 1536`:

| m_local | gemm-only | split-rccl | split-sdma | best fused | vs split-sdma | vs RCCL |
|---:|---:|---:|---:|---|---:|---:|
| 2048 | 63.0 | 144.0 | 132.9 | **121.7** `segment c1` | -8.5% | -15.5% |
| 4096 | 125.1 | 264.9 | 244.0 | **184.1** `segment c2` | -24.5% | -30.5% |
| 8192 | 208.6 | 479.0 | 438.7 | **300.2** `segment c4` | -31.6% | -37.3% |

**Llama-3.1-70B o-projection at P=8** -- `K = N = 8192`, `k_shard = 1024`:

| m_local | gemm-only | split-rccl | split-sdma | best fused | vs split-sdma | vs RCCL |
|---:|---:|---:|---:|---|---:|---:|
| 2048 | 94.3 | 156.2 | 145.8 | **134.4** `segment c1` | -7.8% | -14.0% |
| 4096 | 182.6 | 294.6 | 269.6 | **258.6** `tile c2` | -4.1% | -12.2% |
| 8192 | 356.4 | 552.5 | 506.4 | **435.2** `tile c8` | -14.0% | -21.2% |

Every fused configuration:

| shape | m_local | wait | c1 | c2 | c4 | c8 |
|---|---:|---|---:|---:|---:|---:|
| M3 P=4 | 2048 | segment | **121.7** | 128.2 | 136.8 | 157.5 |
| | 2048 | tile | 128.8 | 136.6 | 144.6 | 165.5 |
| | 4096 | segment | 234.0 | **184.1** | 190.8 | 209.4 |
| | 4096 | tile | 240.7 | 188.1 | 198.8 | 217.0 |
| | 8192 | segment | 424.0 | 356.1 | **300.2** | 317.6 |
| | 8192 | tile | 434.7 | 363.7 | 307.6 | 326.2 |
| 70B P=8 | 2048 | segment | **134.4** | 139.0 | 149.0 | 176.0 |
| | 2048 | tile | 141.8 | 141.8 | 151.6 | 179.0 |
| | 4096 | segment | 262.4 | 259.7 | 261.4 | 263.0 |
| | 4096 | tile | 264.0 | **258.6** | 259.0 | 259.7 |
| | 8192 | segment | 515.2 | 499.8 | 466.0 | 448.3 |
| | 8192 | tile | 506.9 | 482.9 | 452.8 | **435.2** |

**Reading it.**

- **Fusing wins in all six cells**, 4-32% against `split-sdma` and 12-37%
  against RCCL. It wins most where the transfer is the larger half: at P=4 the
  exchange (`split-sdma - gemm`) is 70-230us against a 63-209us GEMM.
- **The chunks are the mechanism, again** (as in `ag_gemm`). With one chunk a
  remote segment waits for a peer's whole slab and the gain is a few percent;
  bands let a wave start after a fraction of the transfer. At P=4 the best count
  rises with M -- 1, 2, 4 -- and smaller bands lose more to per-put bandwidth
  than they gain.
- **`segment` is the default to reach for.** It is best or within 0.5% in five
  of six cells, and wins whenever the tiles fit in one wave (`m_local=2048`):
  there, starting on the own segment is the only overlap there is. `tile` is
  ahead only at P=8, M >= 4096, by 0.4-3%.
- **At P=8 the first wave of tiles waits on bands it cannot do without.** The
  transfer is short there (below) and fused still trails `gemm-only` by
  40-80us; the next section shows where that goes.

### Where the time goes at P=8

`timeline_a2a_gemm.py` stamps, on every rank, when each band has landed from
every source and when each tile starts and ends (70B shape, P=8, medians of 10;
`idle` is block 0 alone on the GPU, `nowait` the full grid with the waits
switched off):

| m_local | chunks | last band landed: idle | under the GEMM (`nowait`) | `tile` | fused ends (`tile`) | `gemm-only` |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 84-93 | 87-98 | 85-93 | 259-268 | 183 |
| 4096 | 8 | 120-127 | 121-141 | 117-129 | 252-263 | 183 |
| 8192 | 1 | 154-178 | 152-175 | 145-177 | 495-532 | 356 |
| 8192 | 8 | 186-211 | 193-207 | 182-208 | 425-447 | 356 |

(ranges over the eight ranks, us from block 0's start.)

* **The copy engines are not slowed by the GEMM.** Every band lands within a few
  us of where it lands on an idle GPU, and the whole exchange is done long
  before the GEMM is: ~90-130us of a 183us GEMM at `m_local=4096`.
* **The tiles are.** 512 tiles are two waves on 256 CUs, and the first wave
  covers bands 0-3. At `c8` those land at 30, 44, 58 and 72us, and a tile
  holds its CU while it waits -- ~50us idle per CU on average before the
  first wave is done, which is most of the 75us gap to `gemm-only`. With `c1`
  every tile waits the full ~90us, then the GEMM runs as if alone.
* **`segment` cannot fill that wait at P=8.** A tile's own segment is 1/8 of
  its K -- about 11us of a ~87us tile -- against a quarter at P=4, where the
  same mechanism gives 8-32%.
* **The slowest link sets the end.** Bands from the slowest rank's peers land
  up to ~25us after the fastest rank's at `m_local=8192`, and fused time is the
  max over ranks.

The floor for this static band-major schedule is roughly the last first-wave
band plus the rest of the GEMM; recovering more needs the first wave to have
work that does not wait -- more of K local (smaller P), or tiles scheduled by
arrival rather than by index.

**Tried and dropped: every tile's own K first.** Two kernels: the first posts
and computes the own segment of *every* tile, storing fp32 partial sums; the
second loads them, waits for its band and finishes the tile. Its first wave
starts with the bands already ~25us on the wire. One round, 70B shape:

| m_local | chunks | wait | one kernel | own first |
|---:|---:|---|---:|---:|
| 4096 | 1 | segment | 262.1 | 284.5 |
| 4096 | 4 | tile | 261.3 | **245.6** |
| 4096 | 8 | tile | **257.8** | 258.6 |
| 8192 | 8 | tile | **433.9** | 493.2 |

It wins one cell (-4.7% against the best one-kernel time) and loses the rest.
The `c1` row, where neither schedule can start before everything has landed,
prices the overhead at ~20us for 512 tiles: a second kernel, a second pipeline
fill per tile, and 256 KiB of partials per tile written and read back -- 512
MiB at `m_local=8192`, where it costs 40-70us. The own segment it moves forward
is 1/8 of the GEMM, which bounds what it can save.

### What bounds it, and three more things that did not help

Re-measured on 2026-11-02 (crsuse2, ROCm 10 image, FlyDSL 0.4.0), 70B shape,
P=8, `c8`, with the timeline's per-tile waves and two controls:

| m_local | `gemm-only` | `nopost` | band interval | fused (`tile`) |
|---:|---:|---:|---:|---:|
| 4096 | 182 | 170-178 | 14.5 us | 252 |
| 8192 | 355 | 338-353 | 23 us | 434 |

`nopost` is the fused kernel with neither the posts nor the waits: the kernel
itself costs nothing over `gemm-only`. The band interval is the same with and
without the waits, so, as above, the copy engines are not slowed by the GEMM.

**The gap is the first wave's data at the link's rate.** Fused time is close to
"the last band the first wave needs, plus two tiles": at `m_local=4096` the
first wave needs bands 0-3, half the rows, which land at about 23 + 3 x 14.5 =
66 us, and 66 + 2 x 87 = 240 us against 252 measured. A 512 KiB band every
14.5 us is ~36 GB/s per link; on an idle GPU the same exchange moves ~47 GB/s
per link in one band and ~33 GB/s in eight, so most of what chunking costs is
a fixed per-band overhead.

Tried and dropped, all at P=8 on the 70B shape:

* **Uneven bands** (small first, e.g. 1,1,2,4,8 row tiles): the first band
  lands earlier (~21 us instead of 24), but the first wave still needs half
  the bytes. Best case -1.3% (249.6 against 252.8 us, `m_local=4096`); none
  at 8192.
* **`BLOCK_M=128`**: the first wave covers a quarter of the rows and its
  bands land by ~35 us, yet the gap stays ~72 us: the GEMM is 15% slower
  (209 against 182 us) and its tiles another ~18% slower with the transfer
  running (47.5 to 56 us). Fused 280.9 against 252.8.
* **Two or four copy-engine queues per (source, destination) pair**, bands
  round-robin over them: slower in every cell (4096: 251.8 / 256.3 / 266.2 us
  for 1 / 2 / 4 queues; 8192: 431.9 / 437.6 / 472.5), and on an idle GPU
  eight bands take 120-130 / 126-145 / 135-154 us. The per-band cost is not one
  queue serializing its signal behind its copy.

Inside this kernel the bound holds: what is left is to have the bytes on the
wire before the GEMM starts -- posting from the producer of A (attention's
epilogue under Ulysses) rather than from block 0.

## BF16 — MiniMax-H3's o-projection at P=8

`kernels_bf16.compile_bf16_a2a_gemm` is this kernel on `gemm_ag`'s 8-wave bf16
mainloop: bf16 A per source segment, bf16 `B [N, K]` as stored (no preshuffle,
no scales), bf16 C, over the same window (`A2aGemmConfig(elem_bytes=2)`) with
the same poster, waits and closing barrier; `build_phases` serves both dtypes.
Its tile is 128 or 256 rows by 128 or 256 columns. `A2aGemmOp(quant="bf16")`
runs it at 256x256: `op(a, b)`, bf16 `a [world*M, K/world]` and the weight
`b [N, K]` as stored, no scales, `M` padded to 128 rows (`padded_m`), four
bands (`BF16_CHUNKS`, fewer when M has fewer row tiles) and `wait="tile"`
(`BF16_WAIT`) unless `chunks=` / `wait=` say otherwise. The bench's
`--dtype bf16` and `tests/python/cco/test_a2a_gemm.py` call
`compile_bf16_a2a_gemm` directly.

The shape it was built for is MiniMax-H3's DiT under Ulysses-8: `K = 7168` (56
heads of 128), `N = 5376`, `k_shard = 896`, and `m_local = 3968 / 7808 / 11520`
tokens per rank (5 / 10 / 15 s of 768p video). At 256x256 those are 15.5 /
30.5 / 45 row tiles. The last tile of the first two is partial: its rows past
`m_local` read what lies past them in the window -- the band's padding in
`recv`, the next slab in `send` -- and are not stored. 16 and 31 row tiles do
not split evenly into most chunk counts, hence the uneven bands above.
`m_local` must still be whole 128-row granules (3968 = 31 x 128).

Measured on one node of 8x MI355X (bare metal; torch 2.11.0+rocm10.0.0, FlyDSL
0.4.2; 2026-12-11): 256x256, `--wait tile --acquire inv`, the timing above, two
interleaved rounds, the better one shown (spread 0.0–1.7%). Every case validated
every row of C against an fp32 reference (relL2 1.66e-3), and every mode
produced the same bytes. The **torch path** is what SGLang runs around this
projection under Ulysses: `all_to_all_single` of the attention output, a copy
from `[src][m_local][k_shard]` into `[m_local, K]`, then `torch.mm` (hipBLASLt)
(`benchmark/cco/flydsl/gemm_a2a/bench_torch_ulysses.py`; same node, same
timing). Times in us:

| m_local | torch path | its torch.mm | gemm-only | split-rccl | split-sdma | fused c1 | c2 | c4 | c8 | vs torch path |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3968 | 437 | 218 | 297 | 467 | 430 | 430 | 379 | 375 | **367** | -16.1% |
| 7808 | 822 | 419 | 493 | 799 | 728 | 732 | 648 | **604** | 610 | -26.5% |
| 11520 | 1180 | 624 | 701 | 1118 | 1016 | 1027 | 886 | **804** | 836 | -31.9% |

One band (`c1`) is `split-sdma`'s time: the whole transfer stands in front of
the first remote segment. What is left is mostly the GEMM: FlyDSL's 256x256
bf16 GEMM is 12–36% slower than hipBLASLt here, most at `m_local` 3968, where
16 x 21 = 336 tiles fill 1.3 waves of 256 CUs. The best fused cell is 70–112 us
over `gemm-only`.

`wait="segment"` loses here, and most of what it loses is its acquire. On
another node of the same kind, at 256x256 with `acquire=inv`, it took
1.13–1.44x `tile`'s time. With four bands that was 433 / 758 / 1118 us against
369 / 598 / 774 us; with eight it was 409 / 709 / 1045 against 361 / 606 /
828 us. At 128x256 tiles the ratio was 1.35–1.57x. Under `segment` each of a
tile's eight waves invalidates before each remote segment, 56 times a tile at
P=8, against `tile`'s once. With `acquire="none"` (MiniMax-H3's real rows,
4736 / 9216 / 13696 tokens per rank; FlyDSL 0.5.5, 2026-12-18, three
interleaved rounds) `segment` took 19–29% less and was still 0.9 / 0.9 / 3.2%
slower than `tile` with four bands, and within 0.4% of it with eight. Hence
`BF16_WAIT = "tile"`. Dropping `tile`'s single acquire per tile saved
0.0–0.4% in the same runs.

### BF16 on four waves

`A2aGemmOp(quant="bf16", waves=4)`, and the bench's `--waves 4`, run the bf16
GEMM of `kernels_bf16_4w.compile_bf16_a2a_gemm_4w`: the 4-wave mainloop of
`GemmA2AOp(waves=4)` (`gemm_ar/_gemm_a16w16_4wave.py`, whose docstring has the
design), four waves of 128x128 on the 256x256 tile, inside this kernel's
poster, walk, gate and drain. A tile walks K this kernel's way, its own
segment first and then the other sources rank-rotated, so every C element's
MFMAs run in the 8-wave kernel's order and the two return the same bytes
(`test_a2a_gemm.py` checks it in every mode, at 2, 3 and 14 K tiles per
source). Where K tile `k` lies, which source's segment and which step of it,
is the `soffset` of the tile's copies: a constant in the unrolled tiles, and
in the loop over pairs of tiles a token the loop carries and steps with adds
and selects between its MFMAs (below). Its fused path waits per tile only; a
gate before each remote segment would sit inside that loop, and `segment` does
not pay here anyway (above). 8 stays the default.

Measured at MiniMax-H3's o-projection (N 5376, K 7168, P=8) at its real rows,
on one node of 8x MI355X (bare metal; torch 2.11.0+rocm10.0.0, FlyDSL 0.5.5;
2026-12-18): the timing above, `--wait tile --acquire none`, 8 and 4 waves in
the same three interleaved rounds, medians (spread at most 1.2%). Every case
validated against an fp32 reference (relL2 1.66e-3), and every case on
either wave count landed the 8-wave gemm-only's bytes on all 8 ranks. Times
in us:

| m_local | mode | 8 waves | 4 waves | Δ |
|---:|---|---:|---:|---:|
| 4736 | gemm-only | 310.6 | 295.5 | -4.9% |
| | split-sdma | 460.3 | 447.0 | -2.9% |
| | fused c4 | 404.0 | 394.5 | **-2.4%** |
| 9216 | gemm-only | 511.6 | 488.1 | -4.6% |
| | split-sdma | 810.4 | 789.7 | -2.6% |
| | fused c4 | 706.6 | 693.5 | **-1.9%** |
| | fused c8 | 698.6 | 687.8 | -1.5% |
| 13696 | gemm-only | 818.3 | 787.1 | -3.8% |
| | split-sdma | 1235.7 | 1202.2 | -2.7% |
| | fused c4 | 946.1 | 916.4 | **-3.1%** |
| | fused c8 | 975.8 | 964.0 | -1.2% |

Each round gave each cell the sign above. At four bands, the op's default, the
fused call keeps 9.5 us of the GEMM's 15 at 4736, 13 of 23.5 at 9216 and 30 of
31 at 13696. The GEMM gains about what the same mainloop gains in `gemm_a2a`
(3.8-5.8% at N 21504, K 5376; its README, "BF16 on four waves"), once the
loop stopped computing each copy's offset from `k`: a division by the tiles
in a segment and the source's wrap, up to 30 scalar instructions a tile,
most of them after its barrier and before its first MFMA, where with one wave
per SIMD nothing else issues. That had halved the gain (1.7-2.3%; at shapes both ops
take, M 9216, K 7168, N 6144 and 21504, the 8-wave GEMMs timed within 0.5% of
each other and this one's 4-wave GEMM 0.9-1.4% slower than `gemm_a2a`'s).
The loop now carries the offsets and steps them with adds and selects
between the MFMAs of its first tile's P1 (`kernels_bf16_4w._SegmentWalk`, the
4-wave `Mainloop`'s walk). Against the old loop, in one process each over
four paired rounds, the GEMM went from -2.9/-2.1% to -4.5/-4.4% at 4736/9216
and the fused call at four bands from -1.5/-1.2% to -2.3/-1.9%.

## Using it

```python
from mori.ops.a2a_gemm import A2aGemmOp
from mori.ops.gemm_ar import preshuffle_b

op = A2aGemmOp(comm, n=N, k=K, m_max=max_tokens_per_rank)  # mode="fused"
op.self_test()                       # raises if the copy engines move nothing
b = preshuffle_b(w_o)                # [N, K] fp8, the same on every rank

m = op.padded_m(tokens_per_rank)
a = op.send_buffer(m)                # [world*m, K/world] fp8, in the window
quantize_attention_output_into(a)    # or pass any [world*m, K/world] fp8 tensor
c = op(a, b, a_scale, b_scale)       # [m, N] bf16; a_scale [m], b_scale [N]

op16 = A2aGemmOp(comm, n=N, k=K, m_max=max_tokens_per_rank, quant="bf16")
a16 = op16.send_buffer(op16.padded_m(tokens_per_rank))  # bf16, in the window
c16 = op16(a16, w_o_bf16)            # the weight as stored, no scales
```

One instance serves one weight shape and every `M` up to `m_max`, with a plan
(and a compile) per `M`. Bands per call and the wait mode default per `M` from
the tables above (`default_chunks`, `default_wait`): P=4 one band per 2048
rows; P=8 one band at 2048, then one per 1024 rows, with `wait="tile"` from
4096. `chunks=` and `wait=` override them. `mode="split"` is push, barrier,
GEMM, barrier over the same window. `C` belongs to the op and the next call
with the same `M` overwrites it; `send` may be refilled as soon as a call is
on the stream, since the closing barrier holds every rank until every GEMM
has finished reading. The op captures into a CUDA graph and replays like a
fresh call. `acquire` defaults to `"none"` on cco's default uncached window,
as in the tables, and to `"inv"` on a cached one.

Through the op (defaults, `acquire="none"`, graph replay, input written into
`send_buffer`), the 70B shape at P=8 measured 136.6 / 262.0 / 430.9 us fused
and 149.7 / 290.1 / 557.4 us split at `m_local` 2048 / 4096 / 8192. Against the
best fused cells of the table above (134.4 / 258.6 / 435.2 us), the fused
times are +1.6%, +1.3% and -1.0%.

## Running it

```bash
# M3 at P=4 (the 70B table: --nproc_per_node=8, -n 8192 -k 8192)
HIP_VISIBLE_DEVICES=0,1,2,3 MORI_SOCKET_IFNAME=lo MORI_ENABLE_SDMA=1 \
  torchrun --standalone --nproc_per_node=4 \
  benchmark/cco/flydsl/a2a_gemm/bench_a2a_gemm.py -m 2048 4096 8192 \
  -n 6144 -k 6144 --chunks 1 2 4 8 --wait segment tile --acquire none \
  --rounds 3 --out m3.jsonl

# bf16: MiniMax-H3's o-projection at P=8 (the BF16 table)
MORI_SOCKET_IFNAME=lo MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/a2a_gemm/bench_a2a_gemm.py --dtype bf16 --block-m 256 \
  --block-n 256 -m 3968 7808 11520 -n 5376 -k 7168 --chunks 1 2 4 8 --wait tile \
  --acquire inv --rounds 2 --warmup 10 --iters 50 --min-seconds 1.5 --out h3.jsonl

# bf16 on 8 and 4 waves, in the same rounds (the four-wave table)
MORI_SOCKET_IFNAME=lo MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/a2a_gemm/bench_a2a_gemm.py --dtype bf16 --waves 8 4 \
  -m 4736 9216 13696 -n 5376 -k 7168 --modes gemm-only split-sdma fused-sdma \
  --chunks 4 8 --wait tile --acquire none --rounds 3 --warmup 10 --iters 50 \
  --min-seconds 1 --print-hash --out h3-4w.jsonl

MORI_ENABLE_SDMA=1 pytest -q tests/python/cco/test_a2a_gemm.py \
  tests/python/cco/test_a2a_gemm_op.py
```

`timeline_a2a_gemm.py` produces the timeline above. `--wait none` and
`--no-post` are diagnostics (no waits, so not validated; no
puts): they split a fused time into what the poster costs and what the waits
cost. `--back-to-back R` adds R calls with no host sync between them, each with its
own operands and output, one rank held on the GPU before each, and validates
every one.

## Not done yet

Posting before the GEMM at P=8, from attention's epilogue (see above); a per-M
tile choice (the op always uses 256x256); blockscale
and mxfp8; N that is not a multiple of 256; fp8 head shards quantized against a
per-shard scale (the scale has to be global, see above); a model integration
(MiniMax-H3: q/k RMSNorm and RoPE move after the exchange).
