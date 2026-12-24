# ag_gemm_gfx1250 — all-gather + mxfp8 GEMM for gfx1250

The gfx950 op's operation (`mori.ops.ag_gemm`, `AgGemmOp`) on gfx1250, with an mxfp8 GEMM.
Under sequence parallelism rank `s` holds its own `m` tokens `A_s [m, k]`; the
column-parallel linear after it needs every rank's tokens times this rank's weight shard:

    C_r = concat_s(A_s) @ B_r.T     # [W*m, n] on rank r, rows [s*m, (s+1)*m) from rank s

Split, that is an all-gather of the rows (and of their scales) and a GEMM. Here the copy
engines move the rows while the GEMM runs, and the GEMM computes this rank's own row tiles
first, which do not travel.

```python
from mori.cco import Communicator
from mori.ops.ag_gemm_gfx1250 import AgGemmGfx1250Op
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight

wq, wsq = preshuffle_weight(w_fp8), preshuffle_w_scale(w_scale)   # this rank's [n, k] shard, once
with AgGemmGfx1250Op(comm, n=N, k=K, m_max=M_MAX) as op:
    m = op.padded_m(tokens_per_rank)            # the same m on every rank
    x = op.pad_rows(x, m)                       # zero rows up to m, before quantising
    a, a_scale = op.local_rows(m)               # views of the window
    quantise_into(x, a, a_scale)                # e4m3 + ue8m0 per 32 along K, in place
    c = op(a, a_scale, wq, wsq)                 # [W*m, N] bf16, the op's buffer for m
                                                # (rows op.row_pitch elements apart)
```

## Operands

| | shape | dtype | layout |
|---|---|---|---|
| `a` | `[m, k]` | `torch.float8_e4m3fn` | row major, this rank's tokens |
| `a_scale` | `[m, k/32]` | ue8m0 (`uint8` or `float8_e8m0fnu`) | row major (1x32 along K) |
| `w` | `[n, k]` | `torch.float8_e4m3fn` | `preshuffle_weight`, this rank's shard |
| `w_scale` | `[pad32(n), k/32]` | ue8m0 | `preshuffle_w_scale` |
| result | `[W*m, n]` | `torch.bfloat16` | rows `op.row_pitch` elements apart (below); the op's buffer per `m` (the next call with that `m` overwrites it), or `out=` |

Ordinary tensors work too: the call copies them into the window first (the copy is then
part of the call). Shape rules (`shape_problem`): world size 2, 4 or 8; `k` at least 512
and a multiple of 512 (whole 16-byte scale rows); `n` a multiple of 16 in whole clusters
of the bucket's column tiles (the shard goes in as is: the GEMM is bounded at `n`, its
last column tile partial, reading zeros past `n` and storing nothing there); `m` whole
`tile_m * cluster_m` row groups (`padded_m`); the gathered operand under 2 GiB.

**The result's rows.** The GEMM stores rows of `2n` bytes more slowly when they are not a
whole number of 256 bytes, so there (`n` not a multiple of 128, such as Kimi-K3's KDA
shard, 12576) the op's result buffer has a row pitch of `n` rounded up to whole column
tiles (12800) and the call returns a strided `[W*m, n]` view of it; the columns past `n`
are never written. Where `2n` bytes are a whole number of 256 (MLA's 7296) the result is
contiguous. `op.row_pitch` (`layout.row_pitch(n, buckets)`) is the pitch. `out=` must have
the same layout, `out.stride() == (op.row_pitch, 1)`: a contiguous `[W*m, n]` tensor where
the pitch is `n`, else a view such as
`torch.empty(W*m, op.row_pitch, dtype=torch.bfloat16, device=dev)[:, :n]`; any other
layout is refused.

## How it works

A call is three launches on the current stream:

1. **The puts** (`kernels.build_post`, one block): a system-scope release (the caller wrote
   its rows with an ordinary kernel, and the copy engines read memory), then one thread per
   peer `t` puts this rank's scale rows into the same rows of `t`'s gathered scales, then
   its rows into the same rows of `t`'s gathered `A` in bands of whole row tiles, each band
   with the copy engine's trailing signal on `t`'s counter for this rank. One queue, in
   order: a band's signal means the scales and the earlier bands have landed. The kernel
   ends without waiting.
2. **The GEMM** (`gemm_ar_gfx1250/_gemm.py` in its A-side mode `agg`) on the gathered
   `[W*m, k]` operand, a plain GEMM in everything but the order of its row tiles: the launch
   runs in z-slices of whole slices of `m` (`layout.call_run`), and its row tiles in launch
   order are this rank's own first, then the other sources' band-major (band, source
   rotated by rank, row tile). Before its first load a remote tile waits, in the waves that
   load A and its scales, until its source's signal counter has passed its band (against
   the count it stood at before the call). The output is written by upstream's TDM store,
   as aiter's kernel writes it, its rows `op.row_pitch` elements apart.
3. **The closing barrier** (`a2a_gemm_gfx1250`'s `build_done`, one block): drains this
   rank's puts, records where every source's counter now stands (the next call counts from
   there), then a system-scope release, a flag to every rank, a poll of its own flags, an
   acquire, and the call recorded as finished.

**Reuse: the epoch.** No rank starts a call before every rank has finished the previous
one, so no row is overwritten while a peer still reads it; no credit is needed. Every
counter starts at zero and only grows, compared with a signed distance, so calls capture in
graphs and run on across the counters' wrap.

**Buckets and bands.** `layout.default_buckets(n)` names the GEMM build per bucket of rows
a rank (`Bucket(hi, GemmConfig, band0, band, run)`): band 0 is `band0` row tiles (0: every
row, one band), each later band `band` row tiles, and `run` row tiles per launch z-slice
(0: per call). The defaults were measured on gfx1250 with Kimi-K3's shards; measure on
the target before changing them.

**Copy-engine queues and signals.** The op asks for a device communicator with
`SDMA_QUEUES` queues and refuses one with fewer (a put on a missing queue moves nothing).
The signal counters the op waits on are its own: they are in the signal pool of the device
communicator the op creates, so other ops on the same communicator (on the same queue too) do
not move them. The queues are the communicator's: the first device communicator that asks
for queues fixes their count, so on a communicator shared with `GemmAgGfx1250Op`'s `sdma` or
`split` transport, which needs more, build that op first. Build mori with `BUILD_CCO_SDMA=ON` and run with
`MORI_ENABLE_SDMA=1`; `self_test()` (a collective) checks that the rows arrive.

## Tests

`tests/python/cco/test_ag_gemm_gfx1250.py`. The host-only tests (the buckets, padding,
z-slices and bands, the window, the result's row pitch, the shape rules) need neither a
GPU nor FlyDSL's gfx1250 support. The GPU tests need gfx1250 and run
`ag_gemm_gfx1250_worker.py` under torchrun: the puts and the closing barrier without the
GEMM (a bounded probe of every source's signal counter must count exactly the call's
bands, and every source's rows must arrive as sent), `self_test`, the queue-count refusal,
several M per bucket with padded rows (the rows copied in, quantised into the window, or
the result written into the caller's tensor with guard elements after it that must stay
untouched), the model shapes (padded to whole tiles, and as they are: 12576 with its
padded row pitch, in the op's buffer and in the caller's tensor, every row's columns past
`n` and the elements after the last row guards that must stay untouched, and 7296; N =
1040 with a 16-column last tile), the refusal of an `out=` of another layout,
back-to-back calls switching buckets, graph replays with new rows, calls across the
counters' wrap, and back-to-back calls with no host sync and one rank held before each
call (one bucket, and alternating between two). Every rank's result is compared with an
fp32 reference computed on the CPU for sampled rows of every source: rel L2 at most 6e-3.
