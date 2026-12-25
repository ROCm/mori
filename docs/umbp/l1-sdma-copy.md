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
- there are at least two nonempty fragments;
- the HSA helper is available and has not latched an unknown completion.

Each ROCr submission contains at most 4,096 fragments. `HsaBatchCopyMany` posts
all eligible source groups before waiting, so independent engines can work
concurrently. Completed descriptor arrays are reused by the calling thread.
The direct path has no 8 KiB floor: that crossover was measured against the
gather kernel, while this path replaces one HIP call per fragment.

Other groups, or a batch that fails with no outstanding writes, use ordinary
`hipMemcpyAsync(..., hipMemcpyDeviceToDevice, stream)` followed by a stream
wait. This preserves the previous copy kind when batching is disabled, for
same-device copies, and for single fragments. NoCU is not used as a fallback:
cross-device NoCU still uses blit kernels before ROCm 10.0, and ROCm 10.0 has no
shader fallback when the recommended SDMA engine is disabled. Explicitly
setting `HSA_ENABLE_SDMA=0` or `HSA_ENABLE_SDMA_RECOMMENDED_ENG=0` disables the
HSA helper as well. Set these variables before the first HIP call.

On gfx9, B2B batches leaving one GPU share its source SDMA bandwidth. Several
readers of the same source can therefore be slower for large fragments even
when a single-reader batch wins. The review measured seven readers of about
256 MiB each on MI355X / ROCm 10.0: at 1 MiB per fragment, batching took 30.8 ms
against 5.3 ms for ordinary HIP; at about 42 KiB, 29.9 ms against 18.6 ms. At
16 KiB, batching won (31.5 ms against 49.9 ms). Treat this opt-in as a workload
choice and measure fan-out as well as a single reader.

The default `UMBP_L1_GATHER_COPY` path already supports SDMA batching through
`UMBP_HBM_COPY_HSA=1`. Compare this direct path against that configuration and
against ordinary HIP D2D. The historical 40.6x measurement against per-fragment
NoCU is not a comparison with the default gather/HSA path.

For routing diagnostics, set `UMBP_L1_HSA_TRACE=1`. Each successful copy logs
the destination, total fragments, HSA fragments/source batches, HIP fragments,
and elapsed microseconds. Leave tracing off for performance measurements.

## Completion and ownership

The caller must make source data ready before entering the raw HSA path; HSA
batches do not inherit HIP stream dependencies. PoolManager's existing settled
slot, pin, and writer rules provide this ordering for L1 fetches.

The helper preserves main's 30-second wait budget per submitted operation. If
completion is unknown, it latches batching off and retains potentially live
descriptors and signals. `CopyBatchTracked` returns `drained=false`, preserving
PoolManager's source pins/destination writers. Both the destination and every
source whose pins are retained are quarantined, so Clear and Detach fail
promptly without releasing their allocations. A queued copy checks the HSA
latch again after taking its destination lock. It must
not retry those writes through HIP: a HIP stream/device wait cannot establish
completion of raw HSA operations. The legacy bool API throws on this outcome. A HIP fallback whose stream wait
fails first tries a device-wide drain; only a failed device drain reports
unknown HIP completion. This cannot be used to drain raw HSA work.

## Validation

`test_l1_hsa_copy` checks complete destination bytes and untouched gaps for
fragmented copies spanning multiple operations and reused descriptor arrays, permuted slot
destinations, batching disabled, single-fragment fallback, small-fragment batching,
same-device fallback, and multiple source GPUs. It verifies both HSA completion counts and
the ordinary HIP copy kind used by fallbacks. CPU fault tests cover queued
copies after a timeout and source-pool cleanup with retained pins.
Tests skip when the required devices or
ROCr batching support are unavailable. Existing L1 pool tests cover retained
ownership and quarantine for unknown completion.

```bash
cmake --build build --target test_l1_hsa_copy test_l1_hip_copy test_l1_pool
ctest --test-dir build --output-on-failure \
  -R '^(test_l1_hsa_copy|test_l1_hip_copy|umbp_l1_pool)$'
```
