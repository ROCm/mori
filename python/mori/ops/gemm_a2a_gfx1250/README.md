# gemm_a2a_gfx1250 — fused mxfp8 GEMM + all-to-all for gfx1250

The gfx950 op's operation (`mori.ops.gemm_a2a`, `GemmA2AOp`) on gfx1250: every rank
holds its own activation `a [m, k]` and the same weight `w [n, k]`, computes
`c = a @ w.T`, and sends column block `d` (`n / W` columns) to rank `d`. Rank `d` gets
back `[W * m, n / W]` bf16, source rank `r` at rows `[r * m, (r + 1) * m)` — a QKV
projection under Ulysses sequence parallelism, `m = S / P`.

```python
from mori.cco import Communicator
from mori.ops.gemm_a2a_gfx1250 import GemmA2AGfx1250Op
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight

wq, wsq = preshuffle_weight(w_fp8), preshuffle_w_scale(w_scale)   # once, at load
with GemmA2AGfx1250Op(comm, n=N, k=K, m_max=M_MAX) as op:
    m = op.padded_m(rows)                       # pad before quantising
    x = op.pad_rows(x_bf16, m)
    a, a_scale = quantise(x)                    # e4m3 + ue8m0 per 32 along K
    out = op(a, a_scale, wq, wsq)               # [W*m, N/W] bf16, a view of the window
    q_k_v = out.view(W, m, N // W)[:, :rows]    # each source's rows, padding sliced off
```

## Operands

| | shape | dtype | layout |
|---|---|---|---|
| `a` | `[m, k]` | `torch.float8_e4m3fn` | row major, this rank's rows |
| `a_scale` | `[m, k/32]` | ue8m0 (`uint8` or `float8_e8m0fnu`) | row major |
| `w` | `[n, k]` | `torch.float8_e4m3fn` | `preshuffle_weight`, the same on every rank |
| `w_scale` | `[pad32(n), k/32]` | ue8m0 | `preshuffle_w_scale` |

The operands and preshuffles are `gemm_ar_gfx1250`'s. Shape rules (`shape_problem`):
world size 2, 4 or 8; `n` a multiple of `tile_n * W` (each destination's columns are whole
GEMM tiles); `m` a multiple of the M bucket's `tile_m * cluster_m` (`padded_m`); `k` a
multiple of 128, at least 512, with whole K-tile pairs.

## How it works

One call is two launches on the current stream:

1. **The GEMM** (`gemm_ar_gfx1250/_gemm.py`, its all-to-all epilogue, `epilogue=1`): each
   workgroup stages its C tile in LDS and copies it out with 16-byte vector stores straight
   into the receive buffer of the rank that owns the tile's column block — row `r` of the
   tile to row `rank * m + r` there — or into its own receive buffer for its own block.
   The kernel is the prefill op's vendored aiter mainloop; only the epilogue's address,
   the tile order and the credit differ, behind compile-time switches, so the all-reduce's
   kernel is unchanged.
2. **The completion barrier** (`kernels_done.py`, one block): a system-scope release
   (a kernel's end fences at agent scope only), a flag to every rank, a poll of every
   rank's flag, an acquire. After it every peer's tiles are in this rank's receive buffer.

**Tile order.** A tile's destination is its column block, so the natural order would send
whole waves of tiles to one rank. The kernel remaps its launch columns
(`layout.column_tile`): the peers' column tiles first, consecutive columns to different
peers, rotated by rank, and this rank's own block last (its tiles need no transfer).
The GEMM launches M tiles fastest, so the workgroups launched together share a launch
column and hence a destination; `skew=` shifts the column with the tile's M cluster
(a cluster's workgroups keep one column, so the multicast is unchanged): `1` shifts the
peers' launch columns and keeps the own block last, `2` rotates the destination over every
rank, this one included, cluster by cluster, in every wave, and `0` does not shift. The
default is `1`, the fastest of the three in our measurements.
`persistent=P` has each workgroup compute `P` column tiles one after another, so a tile's
stores drain while the next tile computes (`n / tile_n` must divide by `P`; default 1).
`own_front=F` (with `skew` 0 or 1) moves the first `F` of the rank's own column tiles to the
first `F` launch columns: those workgroups need no transfer and end early, so the clusters
after them start out of step, and the last launch columns stay the rank's own. Without it
every CU copies its tile out to the peers at the same moment, round after round, and the
copy-outs wait on each other. The default is 4 (`layout.DEFAULT_OWN_FRONT`, the faster of
2 and 4 at the model shape), at most the column tiles per destination - 1, and 0 with
`skew=2`; `own_front=0` turns it off.

**Receive-buffer reuse.** The result is the receive buffer, and the next call writes it.
The first workgroup of a call stores the call's number into its slot of every rank's
credit; one thread of each workgroup waits for its tile's destination's credit before the
workgroup stores there. A peer therefore writes into this rank's buffer only after this
rank has started the call, i.e. finished whatever read the previous call's result —
provided that reader is ordered before the call (the same stream, or an event). The call
counter, the flags and the credits start at zero and only grow (compared with a signed
distance, so they may wrap), which is what lets calls be captured in a graph.

**Loads that queue.** Coherent loads (volatile, agent- or system-scope) of one cache line
can be served one after another, so the kernels keep them few per line: the call number,
which only the previous call's completion kernel writes, is read with a plain load; the
credit is replicated over `CREDIT_LINES` cache lines (a rank posts into every line) and a
tile polls the line its coordinates pick, so the workgroups' polls spread over the lines.

**M buckets.** `layout.DEFAULT_CONFIGS` picks the GEMM build per M bucket: a 256x256 tile
with a cluster of 1x2 at M <= 2048 (measured fastest at 2048; below that unmeasured, with
a padding granule of 256 rows) and of 2x2 above (fastest from 4096 up); `configs=`
overrides it. Measure on the target before changing them.

## Tests

`tests/python/cco/test_gemm_a2a_gfx1250.py`. The host-only tests (the tile order, the
buckets, the window, the shape rules) need neither a GPU nor FlyDSL's gfx1250 support.
The GPU tests need gfx1250 and run `gemm_a2a_gfx1250_worker.py` under torchrun: several M
in both buckets with padded rows, the model shape, back-to-back calls switching buckets,
graph replays with new operands, calls across the counters' wrap, and the receive-buffer
race (a rank reading late while its peers run the next call) with the credit and, as the
negative control, without it; the model shape, graph replays and the race again with each
skewed launch map and with persistent workgroups. Every rank's result is compared with an fp32 reference
computed on the CPU for sampled rows: rel L2 at most 6e-3.
