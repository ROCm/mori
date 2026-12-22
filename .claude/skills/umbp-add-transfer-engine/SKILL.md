---
name: umbp-add-transfer-engine
description: >-
  Add or debug a UMBP transfer engine, including endpoint registration,
  size-dependent dispatch, rejected transfer plans and completion failures.
  Use for TransferEngine, TransferRef or CompositeTransferEngine changes.
---

# Add a UMBP transfer engine

Start with [TransferRef and TransferEngine](../../../src/umbp/include/umbp/distributed/transfer/transfer_engine.h).
Trace a failing item from its source and destination through selection, planning
and completion. For storage ownership or staging leases, use
[umbp-add-backend](../umbp-add-backend/SKILL.md).

## Choose the route

- Check both endpoints. A process-local `host_ptr` can point to GPU memory.
  Composite memory registration keeps the first memory descriptor alongside
  the local pointer and releases extra registrations. Check `IsFile()` before
  treating a ref without a pointer as remote. `PosixEngine` transfers between
  files and host memory. The optional `GdsEngine` reads into GPU memory.
- Register the engine in `RealPoolPlatform::CreateTransferEngine` in
  [pool_platform.cpp](../../../src/umbp/distributed/pool_platform.cpp). Order
  matters when engines overlap. For example, a registered host/GPU pair can
  use the copy engine for small items and local RDMA for large ones when
  loopback is available. Add new sources to `umbp_common` in
  [CMakeLists.txt](../../../src/umbp/CMakeLists.txt).
- Use `CanHandle` for pair capability and `CanHandleSized` for a size preference.
  [CompositeTransferEngine::PlanBuilder](../../../src/umbp/distributed/transfer/composite_transfer_engine.cpp)
  takes the first sized match. If all decline, it tries the first pair match.
  A size preference alone cannot enforce a hard transfer limit.
- For remote handshakes implement `PeerDirectory`. Scope cached descriptors to
  the peer and `(backend_id, buffer_index)`. Undo failed setup with `ForgetRemote`.

## Preserve ownership and failure reporting

1. Implement `CreatePlanBuilder`. Reuse [MakePairPlanBuilder](../../../src/umbp/include/umbp/distributed/transfer/plan_builder.h)
   for buffer-pair grouping. Planning may cache fabric registrations but must
   leave payload movement to submission. Reject unsupported or out-of-bounds
   items via `rejected_tags`. Keep the item's tag on every plan carrying its bytes.
2. Keep posted status addresses stable until all work settles. A null `Submit`
   result fails all submitted tags. For a shared bounce buffer, see how
   [MoriIoEngine](../../../src/umbp/distributed/transfer/mori_io_engine.cpp)
   completes the copy inside `Submit` to avoid holding a lock across submissions.
3. Drain every plan even after a failure. `Wait` reports each failed plan once,
   and early destruction must drain outstanding work. On `TransferCompletionUnknown`,
   keep buffers and registrations alive until the peer drains. A cache miss
   would let the caller reuse memory still in flight.
4. Account for concurrent submissions and restore the caller's HIP device on
   every exit. The composite already records per-engine transfer metrics.

## Test the decision and the bytes

Use the [transfer tests](../../../tests/cpp/umbp/distributed/test_transfer_engine.cpp)
to check selection and planning without a live transport. Test just below and
at the size threshold, mixed sizes in one batch, fallback when no sized match
exists, and rejection when no engine supports the pair. Check the actual
composite plan because the sized `SelectEngine` overload alone omits fallback.

Use `ExpectPlanContract` for tag coverage and byte totals. Exercise `Transfer`
with a byte-for-byte round trip on the intended transport. The
[local RDMA tests](../../../tests/cpp/umbp/distributed/test_local_rdma_copy.cpp)
check both directions and mixed sizes on real hardware. Use CTest's `-V` to
see hardware skips. Register new tests with `add_test` in the
[distributed test list](../../../tests/cpp/umbp/distributed/CMakeLists.txt).
From the repository root after building with `BUILD_UMBP=ON` and `BUILD_TESTS=ON`,
run the UMBP C++ suite as in the [CI job](../../../.github/workflows/ci.yml).

```bash
ctest --test-dir build/tests/cpp/umbp --output-on-failure --no-tests=error
```
