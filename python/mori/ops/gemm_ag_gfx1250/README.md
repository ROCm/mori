# gemm_ag_gfx1250 — fused mxfp8 GEMM + all-gather for gfx1250

The gfx950 op's operation (`mori.ops.gemm_ag`, `GemmAgOp`) on gfx1250: every rank holds
its own activation `a [m, k]` and the same weight `w [n, k]`, computes `c = a @ w.T`, and
gathers `c` along rows. Every rank gets back `[W * m, n]` bf16, source rank `r` at rows
`[r * m, (r + 1) * m)`.

```python
from mori.cco import Communicator
from mori.ops.gemm_ag_gfx1250 import GemmAgGfx1250Op
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight

wq, wsq = preshuffle_weight(w_fp8), preshuffle_w_scale(w_scale)   # once, at load
with GemmAgGfx1250Op(comm, n=N, k=K, m_max=M_MAX) as op:
    m = op.padded_m(rows)                       # pad before quantising
    x = op.pad_rows(x_bf16, m)
    a, a_scale = quantise(x)                    # e4m3 + ue8m0 per 32 along K
    out = op(a, a_scale, wq, wsq)               # [W*m, N] bf16, a view of the window
    c_all = out.view(W, m, N)[:, :rows]         # each source's rows, padding sliced off
```

## Operands

| | shape | dtype | layout |
|---|---|---|---|
| `a` | `[m, k]` | `torch.float8_e4m3fn` | row major, this rank's rows |
| `a_scale` | `[m, k/32]` | ue8m0 (`uint8` or `float8_e8m0fnu`) | row major |
| `w` | `[n, k]` | `torch.float8_e4m3fn` | `preshuffle_weight`, the same on every rank |
| `w_scale` | `[pad32(n), k/32]` | ue8m0 | `preshuffle_w_scale` |

The operands and preshuffles are `gemm_ar_gfx1250`'s. Shape rules (`shape_problem`):
world size 2, 4 or 8; `n` a multiple of `tile_n` with a multiple of `cluster_n` column
tiles; `m` as `padded_m` makes it; `k` a multiple of 128, at least 512, with whole K-tile
pairs.

## How it works

One call is two launches on the current stream:

1. **The GEMM** (`gemm_ar_gfx1250/_gemm.py`, the prefill op's vendored aiter mainloop with
   an all-gather epilogue): each workgroup stages its C tile in LDS and copies it out, row
   `r` of the tile to row `rank * m + r` of the receive buffer. Where the rows go, and how,
   depends on the M bucket's **path** (its transport):
   - `cu` (`epilogue=2`): the workgroup stores the tile into every rank's receive buffer
     itself with 16-byte vector stores, its own and the peers' (rotated by rank).
   - `sdma` (`epilogue=3`): the workgroup stores into this rank's own receive buffer only,
     with 16-byte vector stores.
     The grid runs in chunks of whole rows (a z-slice of at most `chunk_m_tiles` row
     tiles, about one round of workgroups on the device). A workgroup whose stores are
     done issues a system-scope release and counts itself into its chunk; the last one
     of a chunk posts one copy-engine put of the chunk's rows to each peer, on queue
     `chunk % SDMA_QUEUES`.
   - `split` (`epilogue=4`): the workgroup writes this rank's own rows only, by one TDM
     store a wave as aiter's kernel writes its output; nothing is fused.
2. **The completion barrier** (`kernels_done.py`, one block): with `sdma`, a wait until
   every put this rank posted has landed; then a system-scope release (a kernel's end
   fences at agent scope only), a flag to every rank, a poll of every rank's flag, an
   acquire. On `split` it is the **gather** (`kernels_gather.py`, one block): a release, the
   credit, one copy-engine put of this rank's rows to each peer, its drain, then the same
   barrier. After it every peer's rows are in this rank's receive buffer.

**M buckets.** `layout.DEFAULT_BUCKETS` names the GEMM build and the path per M bucket,
each with a cluster of 4x4, the fastest path measured at the bucket: a 128x128 tile with
`cu` at M <= 2048; a 128x256 tile with `split` at M <= 4096, where no fused path was
measured ahead of the unfused split; a 128x256 tile with `sdma` above, where the copy
engines move each finished round of rows while the next rounds compute. `buckets=`
overrides them; `transport=` puts every bucket on one path. Measure on the target before
changing them.

**Receive-buffer reuse.** The result is the receive buffer, and the next call writes it.
On the fused paths the first workgroup of a call stores the call's number into its slot of
every rank's credit (`CREDIT_LINES` cache lines, the all-to-all op's); a workgroup storing
into a peer (`cu`), or the thread posting a peer's put (`sdma`), waits for that peer's
credit first. On `split` the gather posts the credit into each peer's first line and waits
for the peer's before its put. A peer therefore writes into this rank's buffer only after this rank has started
the call, i.e. finished whatever read the previous call's result — provided that reader is
ordered before the call (the same stream, or an event). The call counter, the flags and the
credits start at zero and only grow (compared with a signed distance, so they may wrap);
the chunk counters return to zero within the call. That is what lets calls be captured in
a graph.

**Copy-engine queues.** The `sdma` and `split` transports ask the communicator for a device
communicator with `SDMA_QUEUES` queues per peer and refuses one that reports fewer: the first
device communicator on a communicator fixes the count, and a put on a queue past it moves
nothing. On a communicator shared with `A2aGemmGfx1250Op` or `AgGemmGfx1250Op` (one queue
each), build this op first. Build mori with `BUILD_CCO_SDMA=ON` and run with `MORI_ENABLE_SDMA=1`.

## Tests

`tests/python/cco/test_gemm_ag_gfx1250.py`. The host-only tests (the buckets, padding and
chunks, the window, the control offsets, the shape rules) need neither a GPU nor FlyDSL's
gfx1250 support. The GPU tests need gfx1250 and run `gemm_ag_gfx1250_worker.py` under
torchrun, on each transport: several M in both buckets with padded rows, the model shape,
back-to-back calls switching buckets, graph replays with new operands, calls across the
counters' wrap, and the receive-buffer race (a rank reading late while its peers run the
next call) with the credit and, as the negative control, without it. Every rank's result is
compared with an fp32 reference computed on the CPU for sampled rows: rel L2 at most 6e-3.
