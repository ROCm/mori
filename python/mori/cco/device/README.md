# CCO device API → FlyDSL and Triton integration

Lets FlyDSL and Triton kernels call the CCO GDA/LSA/SDMA device API through
extern-C wrappers compiled to bitcode and linked into the kernel. The C++
device implementation (`ccoGda<P, Mode>` / `ccoSdma`) is reused unchanged.

## The layers (top → bottom)

```
CCO_DEVICE_FUNCTIONS (one scalar ABI table)
  ├─ FlyDSL: cco.DevComm(h).gda(0).put(...)
  │    └─ link_extern(ffi(...), bitcode) + NIC parameters
  └─ Triton: mori.ir.triton.cco.gda_put_iw_inc(...)
       └─ core.extern_elementwise(..., bitcode) + NIC parameters
            └─ llvm.call @cco_gda_put__iw__inc
                 └─ ccoGda<P, Mode>::put<...>() / ccoSdma::put<...>()
```

## What to look at where

| Question | File |
|---|---|
| What device ops exist / the C++ wrapper | `src/cco/device/cco_device_wrapper.cpp` |
| The fused ops' protocol, the fusion hooks (keyword-only bindings, ABI version, candidate builds) | `src/cco/device/cco_fusion_hooks.hpp`, `python/mori/cco/device/fusion_abi.py`, `docs/fused-hooks.md` |
| The shared ABI metadata | `python/mori/cco/device/ops.py` (`CCO_DEVICE_FUNCTIONS`) |
| FlyDSL FFI objects | `python/mori/cco/device/flydsl/_bindings.py` |
| Triton extern wrappers | `python/mori/ir/triton/cco/ops.py` |
| OO API (`DevComm/Window/Gda`) | `python/mori/cco/device/flydsl/handles.py` |
| Enums (`CoopScope/SignalOp/ThreadMode/Team/GdaDoorbell/GdaFlags`) | `python/mori/cco/device/ops.py` |
| `_ffi` factory + `cco_struct` (handle keeps methods across `if`/`for`) | `flydsl/_internal.py` |
| Buffer load/store with a cache policy that holds on every FlyDSL version | `flydsl/buffer.py` |
| u32 signal-slot accessors (peer flags, rank-private epochs) | `flydsl/signals.py` |
| How the `.bc` and its NIC parameters are located | `python/mori/cco/device/bitcode.py` (`find_cco_link_libs`) |
| How the `.bc` is built (one per arch) | `bitcode.py::build_cco_bitcode`, on first use or ahead of time |
| How to build the `.bc` ahead of time | `python -m mori.cco.device.aot --arch ...` (from a checkout: `tools/build_cco_bitcode.sh`) |
| Runnable examples | `examples/cco/python/03..06_flydsl_*` |

## Key design points

- **Scalar handles.** FlyDSL FFI is scalar-only, so device objects cross as
  `uint64` intptrs (`ccoDevComm*`, `ccoWindow_t`); signal id/value cross as
  `int32`/`uint64`. Struct layout lives only in C++.
- **No dispatch overhead (monomorphization).** Each template axis
  (`Coop` × `ThreadMode` × `RemoteAction` × doorbell mode) is compiled into a
  *distinct* `extern "C"` symbol, name-mangled with a tag
  (`cco_gda_put__iw__inc__deferred` = indep warp + signal-inc on a DEFERRED
  handle). These are compile-time constants (Python enums), so `handles.py`
  picks the symbol by name at trace time and the kernel emits **one direct call
  to one instantiation**. The team, and put_value's width, ride in a constant
  `GdaFlags` word that folds once the wrapper is inlined. Passing a runtime DSL
  value for any axis is a `TypeError` (it can't select a symbol).
  `always_inline` (`CCO_DEV`) then inlines the thin forwarder into the kernel.
- **ThreadMode is selectable** (`ThreadMode.INDEPENDENT` / `AGGREGATE`); the
  data path carries it as part of its `(ThreadMode,Coop)` tag (`it/iw/ib/at`).
  `AGGREGATE` is only valid with `CoopScope.THREAD` (cco coalesces the warp's
  lanes itself — enforced in both the wrapper and `handles.py`).
- **Concrete status returns.** Side-effect wrappers return `int32` status 0.
  FlyDSL ignores it; Triton needs a concrete element return type for
  `extern_elementwise`, especially when an argument is a block value.
- **Provider and CCQE are link-time parameters.** The bitcode builds
  `ccoGda<P, Mode>` for every provider and leaves two constants undefined
  (`__mori_cco_gda_provider`, `__mori_ionic_ccqe`). A `nic_<name>.ll` linked
  after the bitcode defines them, and the kernel compiler folds the wrappers to
  that provider. One bitcode per GPU arch therefore serves every NIC.
- **OO handles** (`DevComm/Window/Gda`) are method-carrying `fx.struct`s
  (`cco_struct`): build once, reuse across control flow. `Gda.ctx` and
  `Gda.doorbell` are `Constexpr` so the handle carries a single IR value; an op
  that posts to or flushes a QP takes `ctx=` to use another context for that
  call, which may be a runtime value.

## LSA vs GDA — different models

- **LSA** (intra-node P2P): cco only exposes `cco_lsa_ptr` → the peer's
  load/store-accessible VA. **The kernel operates on that pointer directly**
  (`buffer_load`/`buffer_store`); cco does NOT move the data. See examples 04/05.
- **GDA** (RDMA): opaque network ops, so they ARE exposed as device ops —
  `gda.put / put_value / get / signal / wait_signal / flush / flush_peer /
  flush_async / wait`. `team` (`Team.WORLD`, or `Team.GDA` for a peer numbered
  in the GDA team, i.e. the node index on a RAIL connection) rides in a
  constant `GdaFlags` word. `gda.rank` / `gda.n_ranks` are this rank's index in
  that team and its size; `gda.world_peer(peer)` is a team peer's world rank.
  - **Remote action** (`signal_op`) of put / put_value / signal: `INC` / `ADD`
    add to the peer's signal slot `signal_id`, read there with `wait_signal` /
    `read_signal`. `WINDOW_ADD` adds `signal_val` to the 8 bytes at `signal_off`
    (8-byte aligned) in the peer's copy of `signal_win`, a window of the
    caller's, which the peer polls itself. On a put it shares the put's
    reservation and doorbell.
  - **`put_value(..., value_bytes=n)`** writes the low `n` bytes (1 to 8,
    default 8) of the value.
  - **Counters** are local slots (`gda_counter_count` of them).
    `gda.counter(id)` drains every GDA-team peer's QP on the context, as `flush`
    does, then adds one to slot `id`; `wait_counter(id, least)` blocks until the
    slot reaches `least`; `read_counter` / `reset_counter` read and zero it.
  - **Doorbell mode** belongs to the handle, `dc.gda(ctx,
    doorbell=GdaDoorbell.X)`, and is part of the symbol name. `IMMEDIATE`
    (default) posts ring for themselves. `DEFERRED` put / put_value / get post
    without ringing; the next ring that reaches them (an IMMEDIATE post or
    signal after them, a flush or flush_async) releases them. Worth it when one
    warp posts many WQEs to a QP and releases them once. `CALLER_ORDERED` posts
    also skip the ready mark, and only a CALLER_ORDERED flush releases them, for
    callers that already order every post before the flush (contract on
    `GdaDoorbell`); such a handle has no `signal`, so put with a `signal_op`.
  - **QPs are shared** by every handle on one `ctx` (taken modulo
    `gda_context_count`), whatever its mode. IMMEDIATE and DEFERRED mix freely;
    while CALLER_ORDERED posts are pending on a QP, only CALLER_ORDERED handles
    may post to or flush it. Nothing checks this, so give such traffic its own
    contexts.
  - **`flush_async` / `wait`**: `flush_async` returns a request for `wait`, so
    work can go between them. Call `wait` with the same coop (with `BLOCK` only
    thread 0 holds the request).
  - **Per-call `ctx=`** picks the QP context (`wait` needs none: the request
    names the QP). It may differ per lane only with coop `THREAD` on signal,
    flush_async, and put / put_value / get in `ThreadMode.INDEPENDENT`;
    `AGGREGATE`, `flush` and `flush_peer` need one `ctx` (and peer) across the
    warp.

  See examples 03/06.
- **SDMA** (intra-node copy engine): `sdma.put / get` (window + offset),
  `put_ptr / get_ptr` (resolved addresses) and their 2D forms `put2d / get2d`
  and `put2d_ptr / get2d_ptr` mirror `ccoSdma`'s, with its template
  arguments as compile-time keywords (`coop`, `local_signal`, `remote_signal`,
  `aggregate` + `commit`, `signal_per_copy`, `same_queue`). A signal bumps
  `signal_slot(<sender lsa rank>, qid)` -- ours for `local_signal`, the peer's
  for `remote_signal` -- which `wait_signal` polls; `quiet / quiet_queue` drain
  regardless. `kick_queue` rings a queue's last doorbell again, in case it was
  lost, for a caller that waits on a peer's signal rather than draining its own
  queue. See example 07.

## Build & run

Set up the environment with the `deploy-mori` skill (`.claude/skills/deploy-mori`),
then install MORI and the example runtime deps:

```bash
pip install .                          # builds + co-locates all libmori_*.so
pip install mpi4py "flydsl==0.5.5"     # mpi4py: bootstrap; flydsl: the device bindings
```

After `pip install .` no `PYTHONPATH` / `LD_LIBRARY_PATH` / `MORI_CCO_BC` is
needed — the libs are co-located in `site-packages/mori/` (RUNPATH `$ORIGIN`) and
the device bitcode is built on first use (cached in `~/.mori/jit`, per arch)
unless it was built ahead of time. The only run-time env var is the RDMA interface:

```bash
export MORI_SOCKET_IFNAME=<iface>      # e.g. enp159s0np0
export MORI_CCO_GDA_CONN=full          # required for GDA on a single node
mpirun -n 2 python examples/cco/python/03_flydsl_put/main.py
```

See [`examples/cco/README.md`](https://github.com/ROCm/mori/blob/main/examples/cco/README.md) for the full
run guide (Python + C++), including the two-node (`crossnode`) setup. To skip
the build on first use, run `python -m mori.cco.device.aot --arch <gfx...>` once
(no GPU needed), or override with `MORI_CCO_BC=/path/to/libmori_cco_device.bc`.

Triton passes CCO state explicitly:

```python
from mori.ir.triton import cco

kernel[(1,)](
    dc.ptr,
    win.handle,
    extern_libs=cco.get_extern_libs(),
)
```

No shmem `install_hook()` is used. Run the complete example with:

```bash
torchrun --standalone --nproc_per_node=2 \
  examples/cco/ir/test_triton_cco.py --transport lsa
```

## Adding a new device op (the path)

1. Add the `extern "C"` wrapper in `cco_device_wrapper.cpp`, as a call to the
   public device API (`ccoGda` / `ccoSdma` / ...), not its internals. Template
   axes cross the scalar FFI one of two ways, both with no runtime cost:
   - a tag in the symbol name (`cco_<op>__<tag>`), one symbol per value: the GDA
     ops via the `CCO_TC_LIST` / `CCO_COOP_LIST` X-macros and their doorbell
     mode (`__deferred` / `__caller_ordered`), the SDMA coop scope;
   - a `flags` argument the wrapper dispatches on (`SdmaWithFlags` for
     `cco_sdma_{put,get}_ptr__<coop>`, `GdaWithTeam` for the team bit of the
     GDA ops that take a peer). The wrapper is inlined, so a
     compile-time constant `flags` folds to one instantiation; the Python
     handles always pass one. Prefer this for an axis with many combinations.
   SDMA wrappers go inside `#if BUILD_CCO_SDMA`; the bitcode is always built
   with it on. JIT re-compiles automatically — the cache key includes
   `src/cco/device/` and the cco headers. A fusion hook goes in
   `cco_fusion_hooks.hpp` instead, and is registered with its parameter names
   (docs/fused-hooks.md, "Calling a hook").
2. Add the scalar signature once to `CCO_DEVICE_FUNCTIONS` in `ops.py`. Give an
   SDMA op a `family` starting with `sdma_`: tests that run a kernel use it to
   skip the op when the host library was built without SDMA queues.
   Triton exports the entry and FlyDSL binds it (`_bindings.ALL`) automatically.
3. Expose it as a method in both `flydsl/handles.py` and
   `mori/ir/triton/cco/handles.py`, with the keywords of the C++ template
   arguments, and add the method name to
   `test_triton_facades_match_flydsl_handle_names`.

`tests/python/cco/test_triton_bindings.py` checks that the cov5 bitcode defines
exactly the registered symbols (no more, no fewer) with the registered argument
and return types, and that FlyDSL binds the same set. It does not check step 3
beyond the method names.

## Examples

| Example | Shows |
|---|---|
| `03_flydsl_put` | GDA put + signal/wait (single-node FULL + 2-node CROSSNODE) |
| `04_flydsl_lsa_put` | LSA direct peer-pointer store in the kernel |
| `05_flydsl_lsa_allreduce` | LSA custom all-reduce: peer pointers + device signal barrier |
| `06_flydsl_gda_modes` | GDA template matrix: (thread_mode,coop) {indep×thread/warp/block, aggr×thread} × signal {inc,add}; deferred and caller-ordered puts + flush_async/wait per team |
| `examples/cco/ir/test_triton_cco.py` | Triton DevComm queries plus LSA, SDMA, and GDA |

## FlyDSL kernel-author gotchas

1. Handle args on the `@flyc.jit` launcher must be typed `fx.Int64`, else the
   64-bit pointer is truncated → GPU fault.
2. A multi-field `fx.struct` can't be scf.if carried state ("state variable is
   list"); keep handles single-IR-value (extra fields → `fx.Constexpr`).
3. Don't name a `@flyc.jit` launcher `launch` (collides with `.launch()` in
   co_names → cache-key self-recursion).
4. A constant-count inner loop is lowered to dynamic `scf.for`; use
   `range_constexpr(N)` to unroll (e.g. peer accumulation in the all-reduce).
