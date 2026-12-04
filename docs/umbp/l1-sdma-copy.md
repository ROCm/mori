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
export HSA_SDMA_LINEAR_B2B=1
export UMBP_L1_GATHER_COPY=0
```

Set `HSA_SDMA_LINEAR_B2B` before the process's first HIP call. The standalone
server sets it automatically, unless explicitly set by the caller, when either
the L1 or HbmCopyEngine batch-copy switch requests batching. Embedded users must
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

Each ROCr submission contains at most 4,096 fragments. Other groups, or a batch
that returns a failure with no outstanding writes, use per-fragment
`hipMemcpyAsync(..., hipMemcpyDeviceToDeviceNoCU, stream)` followed by a stream
wait. This fallback also applies when L1 HSA batching is disabled. Using NoCU
instead of ordinary D2D is an intentional change to the direct L1 copy path:
it avoids small-copy CU kernels competing with model kernels. The separate
gather-copy path and DRAM copy policy are unchanged.

For routing diagnostics, set `UMBP_L1_HSA_TRACE=1`. Each successful copy logs
the destination, total fragments, HSA fragments/source batches, relay paths,
NoCU fragments, and elapsed microseconds. Leave tracing off for performance
measurements.

## Static relay

A batch between two GPUs runs on the source's copy engine and uses one link.
With `UMBP_L1_HSA_RELAY`, a batch of at least `UMBP_L1_HSA_RELAY_MIN_BYTES`
(default 1 MiB) is shared out evenly, in order, over the source's engine and the
relay GPUs' engines. A relay's engine reads the source and writes the
destination through its own links, with no staging buffer. The split is static:
it does not look at what the other engines are doing.

```bash
export UMBP_L1_HSA_BATCH=1
export UMBP_L1_HSA_RELAY=all        # or pull, or a list such as 2,3 or pull,all
```

The value is a comma-separated list of `all` (every GPU except the source and
the destination), `pull` (the destination's own engine, put first) and HIP
device ordinals. Unset, empty, `0`, `off` and `false` mean no relays. Both
variables are read once. They use the same format as HbmCopyEngine's
`UMBP_HBM_COPY_HSA_RELAY`, but they are a separate switch: L1 relays do not turn
on HbmCopyEngine's relays, and HbmCopyEngine's relays do not apply to L1.

A relay GPU is used only if peer access can be enabled to and from both the
source and the destination. Without it, the relay's engine faults the GPU and
ROCr ends the process. The destination's own engine (`pull`) needs only the
peer access that the batch already has. Relays change only how one source
group is copied. Completion, the unknown-completion latch and the NoCU fallback
work as described above.

## Completion and ownership

The caller must make source data ready before entering the raw HSA path; HSA
batches do not inherit HIP stream dependencies. PoolManager's existing settled
slot, pin, and writer rules provide this ordering for L1 fetches.

The helper uses one 30-second completion deadline for the entire batch. If
completion is unknown, it latches batching off and retains potentially live
descriptors and signals. `CopyBatchTracked` returns `drained=false`, preserving
PoolManager's source pins/destination writers and quarantine behavior. It must
not retry those writes through HIP: a HIP stream/device wait cannot establish
completion of raw HSA operations. The legacy bool API throws on this outcome.

## Validation

`test_l1_hsa_copy` checks complete destination bytes and untouched gaps for
fragmented copies spanning multiple 1,024-entry operations, permuted slot
destinations, batching disabled, single/small-fragment fallback, same-device
fallback, and multiple source GPUs. It verifies both HSA completion counts and
the HIP copy kind used by fallbacks. Tests skip when the required devices or
ROCr batching support are unavailable. Existing L1 pool tests cover retained
ownership and quarantine for unknown completion.

`test_l1_hsa_copy_relay` (`UMBP_L1_HSA_RELAY=all`, needs three GPUs) and
`test_l1_hsa_copy_pull` (`UMBP_L1_HSA_RELAY=pull`) run the same binary with
relays on. They check that a fetch over the minimum goes over relays and lands
byte for byte, that a smaller one stays on the source's engine, and that L1
relays leave HbmCopyEngine's relays off.

```bash
cmake --build build --target test_l1_hsa_copy test_l1_hip_copy test_l1_pool
ctest --test-dir build --output-on-failure \
  -R '^(test_l1_hsa_copy(_relay|_pull)?|test_l1_hip_copy|umbp_l1_pool)$'
```
