---
name: ep-intranode-hip-features
description: >-
  How the EPv2 HIP intranode backend on gfx942/gfx950 (dispatch_combine_v2) is
  put together, and what a feature added or ported to it has to touch and
  prove: EpRequest/EpCfg fields, MakeEpCfg and EpCfgIsValid, entry names and
  body selection, the kernel as a template over the Cfg, the local-kernel
  family, hip_backend's plan requests, gate and capabilities, the base-op
  seam, the rules that kept earlier ports correct, and the tests each port
  needs. The ep-kernel agent reads it in port mode; read it directly
  to review such a change. Speed, checks and the harness: ep-intranode-perf.
---

# Adding a feature to the EPv2 HIP intranode backend

The HIP backend renders a C++ Cfg into JIT source, so every feature is a
compile-time choice: a default-off Cfg field selects a template branch or a
template specialization, and kernels that do not set it render, compile and
cache exactly as before. Match FlyDSL's observable semantics (output shapes,
null encodings, counts, what a dropped or skipped slot contributes); you do not
have to match its internal order.

## Where the pieces go

C++ (`include/mori/ops/dispatch_combine_v2/`, `src/ops/dispatch_combine_v2/`):
1. **Request and Cfg fields.** Add the field to `EpRequest` (`ep_spec.hpp`) and
   `EpCfg` (`ep_cfg.hpp`), each with its `MORI_FIELD` line and the
   `MORI_JIT_ASSERT_FIELD_COUNT` bump. Render omits default values, so a
   default-off field leaves every existing kernel's source and cache key alone
   (the source directories' digest still changes once).
2. **Validation.** `MakeEpCfg` (`ep_spec.cpp`) turns the request into the Cfg
   and throws for what the body cannot do: the wrong kernel kind, gfx125x (its
   body is separate), an incompatible dtype or mode. Keep `EpCfgIsValid`
   (`ep_cfg.hpp`) consistent with it, and add layout helpers there (a new
   region tail, row bytes) next to the existing ones.
3. **Names and bodies.** Give the new binary its own `EntryName` suffix so
   profiles tell it apart, and pick its body in `RenderSource`.
4. **Kernel.** Branch with `if constexpr (kCfg.<field>)` inside the existing
   template body when the feature is a variant of it (token dropping, replay);
   write a policy template with specializations when two features share a
   skeleton (the scatter combine: `EpCombineScatterBody<kCfg, T>` over
   `EpScatterCodec<kCfg, T>`, quantized and unquantized). Share per-item code
   through a `__forceinline__` template helper for the routing and replay
   passes so two paths cannot drift. (This skill called that helper
   `EpPublishSlot<kCfg, T>`; no branch has that name, so read the kernel for
   the one it does have.)
5. **Local kernels.** Work that reads and writes only this rank's rows
   (`local_expert_count`, the StdMoE converts) belongs in the local-kernel
   family: `EpLocalCfg` / `EpLocalArgs` (`ep_local_cfg.hpp`), bodies in
   `ep_local_kernels.hpp`, plans registered next to `ep_combine`. No arena
   regions; no Args field named `window` or `off<Region>` (plan_api would bind
   it as one). Give them their own grid.

Python (`python/mori/ops/dispatch_combine_v2/`):
6. **Plan requests** in `hip_backend._plan_requests`: set the request field
   from the config, off gfx125x.
7. **The gate** in `hip_backend._unsupported`: refuse what the backend cannot
   serve, before the arena exists, with a message naming the arch. Scope the
   refusal to gfx125x when the portable body does serve it.
8. **Plans and capabilities.** Build every plan in `_build_kernels` (nothing
   compiles at call time, so a first call under graph capture is safe); hand
   the base op callables in `KernelSet`, and derive the capability string
   from whether the callable is there.
9. **The base op owns the method** (`local_expert_count()`, `convert_*`,
   `dispatch(..., routing=)`): buffers, zeroing, argument checks. A backend
   only returns a callable. When FlyDSL already defines the method, move it
   onto the same seam with its kernel unchanged.
10. **Tables.** If the feature has its own geometry, give it its own rows (a
    separate table rather than new keys in a table other tests iterate) keyed
    by device model.

## Rules that kept the ports correct

- **gfx125x refuses in two places**: the Python gate and `MakeEpCfg`. Relaxing
  a validator without the arch check exposes a body that was never written
  for it.
- **Null and drop semantics are shared.** A null slot in the dest map is
  `world_size * effective_max_recv`; every consumer (gather, scatter, LEC,
  converts, replay) skips it and every count covers rows `[0, total_recv)`.
- **Stage reads through the arena are peer-written.** Read them at system
  scope or after the kernel boundary, and drain a block's peer stores before
  it signals (`s_waitcnt 0` before the grid arrival).
- **Issue loads before using them** in new device loops (levers.md in
  ep-intranode-perf) -- write it that way the first time.
- **FlyDSL behaviour changes are deliberate**, stated in the PR, and covered
  by a test (an exception type, a capability that became conditional).

## Tests each port needs

- **CPU, through `describe()`** (`test_jit_binding.py`): the new Cfg fields,
  region sizes, the refusals (wrong kind, gfx125x, incompatible modes).
- **Gate unit tests** without a GPU: build the backend with
  `object.__new__(EpDispatchCombineOpHip)` and set `_arch` and `_is1250`.
- **`test_op.py`** with `MORI_V2_KERNEL_BACKEND=hip`, using the knobs in
  ep-intranode-perf's correctness gate; add a knob when the feature needs its
  own invariant, and make its expectation independent of the kernel's output.
- **The intranode pytest suite**: a `hip-...` case per mode (the case env sets
  `MORI_V2_KERNEL_BACKEND`), skipped on archs whose backend refuses it.
- **Both archs**, gfx942 and gfx950, before the PR; fp4 runs on gfx950 only.
- **Docs**: the package README backend bullet, `docs/MORI-EP-GUIDE.md` and
  `docs/ep_backends.rst` HIP rows, and `docs/MORI_JIT_V2_DESIGN.md`.
