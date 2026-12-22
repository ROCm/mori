# L1 peer copies with batched SDMA

When L1 slots are recycled, consecutive keys may occupy nonconsecutive source
and destination slots. The direct L1 fetch path then issues many small copies.
Submitting each fragment separately can make API submission and stream waits
dominate the transfer, even when the byte count is unchanged.

The direct HIP L1 path can group these fragments by source GPU and submit them
through ROCr's SDMA batch-copy API. This reuses the helper used by HbmCopyEngine,
with an independent policy switch:

```bash
export UMBP_L1_HSA_BATCH=1
export HSA_SDMA_LINEAR_B2B=1  # gfx9; use 0 for gfx1250
export UMBP_L1_GATHER_COPY=0
```

Set `HSA_SDMA_LINEAR_B2B` before the process's first HIP call. The standalone
server sets it automatically, unless explicitly set by the caller, when either
the HbmCopyEngine switch requests batching, or the L1 switch does with
`UMBP_L1_GATHER_COPY=0`. A startup warning explains an L1 switch masked by
the gather engine. Embedded users must
set it themselves before initializing HIP. This path requires ROCr headers and
runtime with `hsa_amd_memory_async_batch_copy` support.

`UMBP_L1_HSA_BATCH` does not enable `UMBP_HBM_COPY_HSA`, change DRAM transfers, or
change the L1 write policy. `UMBP_HBM_COPY_HSA_FORCE` remains a HbmCopyEngine
option; it does not bypass the L1 eligibility checks. The L1 switch recognizes
the same disabled values as the HbmCopyEngine switch: unset, empty, `0`, `off`,
or `false`.

## Copy selection

For each source GPU, L1 uses HSA batching when:

- the source and destination are different GPUs;
- peer access can be enabled in both directions;
- there are at least two nonempty fragments and their average size is at least
  8 KiB;
- the HSA helper is available and has not latched an unknown completion.

Each ROCr submission contains at most 4,096 fragments, following the shared
helper's main-branch tuning. Completed descriptor arrays are reused by the
calling thread. Other groups, or a batch
that returns a failure with no outstanding writes, use per-fragment
`hipMemcpyAsync(..., hipMemcpyDeviceToDeviceNoCU, stream)` followed by a stream
wait. This fallback also applies when L1 HSA batching is disabled. Using NoCU
instead of ordinary D2D is an intentional change to the direct L1 copy path:
it avoids small-copy CU kernels competing with model kernels. The separate
gather-copy path and DRAM copy policy are unchanged.

For routing diagnostics, set `UMBP_L1_HSA_TRACE=1`. Each successful copy logs
the destination, total fragments, HSA fragments/source batches, NoCU fragments,
and elapsed microseconds. Leave tracing off for performance measurements.

## Completion and ownership

The caller must make source data ready before entering the raw HSA path; HSA
batches do not inherit HIP stream dependencies. PoolManager's existing settled
slot, pin, and writer rules provide this ordering for L1 fetches.

The helper uses one 30-second completion deadline for the entire batch. If
completion is unknown, it latches batching off and retains potentially live
descriptors and signals. `CopyBatchTracked` returns `drained=false`, preserving
PoolManager's source pins/destination writers and quarantine behavior. It must
not retry those writes through HIP: a HIP stream/device wait cannot establish
completion of raw HSA operations. The legacy bool API throws on this outcome. A HIP fallback whose stream wait
fails first tries a device-wide drain; only a failed device drain reports
unknown HIP completion. This cannot be used to drain raw HSA work.

## Validation

`test_l1_hsa_copy` checks complete destination bytes and untouched gaps for
fragmented copies spanning multiple operations and reused descriptor arrays, permuted slot
destinations, batching disabled, single/small-fragment fallback, same-device
fallback, and multiple source GPUs. It verifies both HSA completion counts and
the HIP copy kind used by fallbacks. Tests skip when the required devices or
ROCr batching support are unavailable. Existing L1 pool tests cover retained
ownership and quarantine for unknown completion.

```bash
cmake --build build --target test_l1_hsa_copy test_l1_hip_copy test_l1_pool
ctest --test-dir build --output-on-failure \
  -R '^(test_l1_hsa_copy|test_l1_hip_copy|umbp_l1_pool)$'
```
