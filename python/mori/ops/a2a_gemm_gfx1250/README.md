# a2a_gemm_gfx1250 — all-to-all + mxfp8 GEMM for gfx1250

The gfx950 op's operation (`mori.ops.a2a_gemm`, `A2aGemmOp`) on gfx1250, with an mxfp8
GEMM. Under Ulysses sequence parallelism attention ends with every rank holding all
`W * m` tokens for its own `k / W` head columns; the o-projection needs this rank's `m`
tokens over all of `k` times the replicated weight:

    C_d = concat_s(A_s[d*m:(d+1)*m]) @ W.T     # [m, n] on rank d

Split, that is an all-to-all of the head shards (and of their scales) and a GEMM. Here the
copy engines move the shards while the GEMM runs, and each tile of the GEMM computes this
rank's own K segment first, which does not travel.

```python
from mori.cco import Communicator
from mori.ops.a2a_gemm_gfx1250 import A2aGemmGfx1250Op
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight

wq, wsq = preshuffle_weight(w_fp8), preshuffle_w_scale(w_scale)   # [n, k], once, at load
with A2aGemmGfx1250Op(comm, n=N, k=K, m_max=M_MAX) as op:
    m = op.padded_m(tokens_per_rank)            # pad each destination's rows first
    a, a_scale = op.send_buffers(m)             # views of the window
    quantise_into(attn_out, a, a_scale)         # e4m3 + ue8m0 per 32 along K, in place
    c = op(a, a_scale, wq, wsq)                 # [m, N] bf16, a view of the window
```

## Operands

| | shape | dtype | layout |
|---|---|---|---|
| `a` | `[W*m, k/W]` | `torch.float8_e4m3fn` | row major: every token, this rank's head shard; rows `[d*m, (d+1)*m)` are rank `d`'s |
| `a_scale` | `[W*m, k/(32W)]` | ue8m0 (`uint8` or `float8_e8m0fnu`) | row major, each rank's own shard quantised 1x32 along K |
| `w` | `[n, k]` | `torch.float8_e4m3fn` | `preshuffle_weight`, the same on every rank |
| `w_scale` | `[pad32(n), k/32]` | ue8m0 | `preshuffle_w_scale` |

Ordinary tensors work too: the call copies them into the window first (the copy is then
part of the call). The 1x32 groups of a shard never straddle another shard, so the result
equals quantising the concatenated A. Shape rules (`shape_problem`): world size 2, 4 or 8;
a shard (`k / W` columns) of whole 256-wide K steps and whole 16-byte scale rows, at least
the GEMM's pipeline depth plus a multiple of it; `n` whole tiles and clusters; `m` as
`padded_m` makes it.

## How it works

A bucket's calls take one of two paths (`Bucket.path`). A call on the fused path is three
launches on the current stream:

1. **The puts** (`kernels.build_post`, one block): a system-scope release (the caller wrote
   the send slabs with an ordinary kernel, and the copy engines read memory), then one
   thread per peer `t` puts this rank's scale slab for `t` into `t`'s receive scales, then
   its data slab for `t` in bands of whole row tiles, each band with the copy engine's
   trailing signal on `t`'s counter for this rank. One queue, in order: a band's signal
   means the scales and the earlier bands have landed. The kernel ends without waiting.
2. **The GEMM** (`gemm_ar_gfx1250/_gemm.py` with its A-side mode, `a2ag`): A is the
   world's K segments, segment `s` from rank `s`. A tile walks K from this rank's own
   segment (its own send slab), then the other sources rotated by rank, and B and its
   scales walk K in the same order. Before the revolution of its pipeline that first
   loads a remote segment, the waves that load A and its scales wait until every source's
   band of the tile's rows has landed (that source's signal counter, against the count it
   stood at before the call). The tiles go band-major when the bucket asks for z-slices.
   The output is written by upstream's TDM store, as aiter's kernel writes it.
3. **The closing barrier** (`kernels.build_done`, one block): drains this rank's puts,
   records where every source's counter now stands (the next call counts from there),
   then a system-scope release, a flag to every rank, a poll of its own flags, an acquire,
   and the call recorded as finished.

A call on the split path (`path="split"`, for a bucket where fusion loses) is two:

1. **The push** (`kernels_push.build_push`, 256 blocks): every block stores 16-byte packs
   of this rank's send slabs straight into every rank's split operands, `A [m, k]` and its
   scales `[m, k/32]` (the window's `split` region), at this rank's columns, its own rows
   locally. Before storing into a peer it waits for that peer's credit (the peer has
   started this call, so its previous GEMM has finished reading); after its stores, a
   system-scope release and a flag to every rank's same block, then a poll of its own
   flags: when every block has passed, every pack bound for this rank has landed.
2. **The GEMM** in its plain mode on `A` and its scales, its output written as on the fused
   path.

**Reuse: the epoch.** On the fused path no rank starts a call before every rank has
finished the previous one, so a send slab or a receive slab is never written while a peer
still reads it; no credit is needed. The split path's operands have a region of their own
(sized for the largest M on the split path), which the copy engines never write, and the
push's credit keeps it from one split call to the next: calls switch paths in any order
without a barrier. Every counter starts at zero and only grows, compared with a signed
distance, so calls capture in graphs and run on across the counters' wrap.

**Buckets and bands.** `layout.DEFAULT_BUCKETS` names the GEMM build per M bucket
(`Bucket(hi, GemmConfig, path, band0, band, run)`): band 0 is `band0` row tiles (0: the
whole slab, one band), each later band `band` row tiles, and `run` row tiles per launch
z-slice. Up to 2048 rows the split path (every tile would wait for its rows at once);
above, the fused path, band 0 holding the rows the first round of workgroups needs.
Measure on the target before changing them.

**Copy-engine queues and signals.** The op asks for a device communicator with
`SDMA_QUEUES` queues and refuses one with fewer (a put on a missing queue moves nothing).
The signal counters the op waits on are its own: they are in the signal pool of the device
communicator the op creates, so other ops on the same communicator (on the same queue too) do
not move them. The queues are the communicator's: the first device communicator that asks
for queues fixes their count, so on a communicator shared with `GemmAgGfx1250Op`'s `sdma` or
`split` transport, which needs more, build that op first. Build mori with `BUILD_CCO_SDMA=ON` and run with
`MORI_ENABLE_SDMA=1`.

## Tests

`tests/python/cco/test_a2a_gemm_gfx1250.py`. The host-only tests (the buckets, padding and
bands, the window and its split region, the control offsets, the shape rules) need neither
a GPU nor FlyDSL's gfx1250 support. The GPU tests need gfx1250 and run
`a2a_gemm_gfx1250_worker.py` under torchrun: the puts and the closing barrier without the
GEMM (a bounded probe of every source's signal counter must count exactly the call's
bands, with one band and with several, and every receive slab must hold what its source
sent), several M per bucket with padded rows (the shards copied in, or quantised into the
send buffers), the model shape (with the buckets' own paths and bands, with other bands
and z-slices, and with every bucket on the split path), back-to-back calls switching
buckets, graph replays with new shards and calls across the counters' wrap (every bucket
fused, and every bucket split), and back-to-back calls with no host sync and one rank
held before each call (every bucket fused, and alternating between the paths). Every
rank's result is compared with an fp32 reference computed on the CPU for sampled rows:
rel L2 at most 6e-3.
