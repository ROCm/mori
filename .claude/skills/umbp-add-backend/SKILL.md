---
name: umbp-add-backend
description: >-
  Add or debug a UMBP storage backend, including page allocation, named backend
  registration, SSD staging, read leases and eviction. Use for MediumBackend,
  PageMemorySource or BackendRegistry changes in src/umbp/distributed.
---

# Add a UMBP storage backend

Start with the [MediumBackend contract and registry](../../../src/umbp/include/umbp/distributed/peer/backend/medium_backend.h).
A backend owns storage and publishes endpoints through `MemoryRegistrar`. It can
stage data internally. For a new way to move bytes between endpoints, use
[umbp-add-transfer-engine](../umbp-add-transfer-engine/SKILL.md).

## Choose the implementation

For another instance of an existing medium, start with the
[multi-backend policy](../../../examples/umbp/multi_backend_policy.json) and
[policy tests](../../../tests/cpp/umbp/distributed/test_backend_policy_config.cpp).
The two SSDs use different names and paths but share one implementation.

- **Page-addressable storage.** Implement [PageMemorySource](../../../src/umbp/include/umbp/distributed/peer/backend/page_backend.h)
  and reuse `PageBackend` for slots, leases and eviction. Follow the
  [HBM allocator](../../../src/umbp/distributed/peer/backend/hbm_backend.cpp).
  Report usable capacity, backing page size, location and device accurately.
  A wrong location can select the wrong copy engine even when registration succeeds.
  Unwind a failed allocation without changing the caller's output.
- **Storage with its own layout or I/O.** Implement `MediumBackend`. See
  [SsdBackend](../../../src/umbp/distributed/peer/backend/ssd_backend.cpp) for
  multi-page staging and direct file access. Only offer `TransferRef::File` to
  an in-process caller that opts in. Remote readers need registered memory.
  Release the staging lock before doing I/O.

## Connect an instance

1. Trace how [policy parsing](../../../src/umbp/distributed/pool/policy_config.cpp)
   populates [BackendInstanceConfig](../../../src/umbp/include/umbp/distributed/config.h).
   Check `EffectiveBackendConfigs` in [pool_client.cpp](../../../src/umbp/distributed/pool_client.cpp).
   A peer can host several named instances of the same tier. They share a page
   size. Identify buffers on that peer by `(backend_id, buffer_index)`.
2. For a new implementation, wire the factory into `RealPoolPlatform::CreateBackend` in
   [pool_platform.cpp](../../../src/umbp/distributed/pool_platform.cpp) and add
   new sources to `umbp_common` in [CMakeLists.txt](../../../src/umbp/CMakeLists.txt).
   Check [SimPoolPlatform](../../../src/umbp/sim/sim_pool_platform.cpp) separately
   for simulation support. Keep placement decisions in the pool policy.
3. Let `PoolClient::Init` wrap and register each instance. `InstrumentedBackend`
   already counts operations, bytes and latency. Reserve `SampleMetrics()` for
   internal state the wrapper cannot observe.

## Exercise the failure paths

- **Reads.** Use `Contains` for presence checks. Reserve `kMissing` for absent
  keys because it can exclude the peer. In the [SSD tests](../../../tests/cpp/umbp/distributed/test_ssd_backend.cpp),
  a remote batch that needs more pages than the entire arena gets `kFailed`.
  For temporary pressure, roll back new reservations and return `kBusy` so
  the caller retries the same peer. Local readers can take a batch in parts.
  Keep staging alive for local holds and remote leases.
- **Writes.** Return `kFailedNoSpace` for capacity pressure that another peer
  could relieve. Test commit, abort and clear with an in-flight copy.
  Keep owner-pull destinations reserved while completion is unknown.
  Deregister buffers before releasing them, including after partial initialization.
- **Heartbeats.** All instances contribute to one sequence. Snapshot owned keys
  and clear the outbox atomically during full sync. Keep allocations gated from
  `ClearLocal()` through `ClearFullSyncAcked()`. Check same-tier identity and
  event ordering in the [registry tests](../../../tests/cpp/umbp/distributed/test_backend_registry.cpp).

Verify a byte-for-byte round trip through the composite engine as well as
backend bookkeeping. Register new tests with `add_test` in the
[distributed test list](../../../tests/cpp/umbp/distributed/CMakeLists.txt).
From the repository root after building with `BUILD_UMBP=ON` and `BUILD_TESTS=ON`,
run the UMBP C++ suite as in the [CI job](../../../.github/workflows/ci.yml).

```bash
ctest --test-dir build/tests/cpp/umbp --output-on-failure --no-tests=error
```
