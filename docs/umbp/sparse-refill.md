# Startup selection for sparse decode refill

Use `mori.umbp_sparse.refill_config.refill_factories` once per ordered worker.
Pass the physical layer sequence, rank, maximum page pairs per step, DRAM
copy grid and tile size. The returned map is keyed by arena index. Its
values accept one registered device view of the layer's PD backing.
An empty map preserves the native arena allocation path.

| Worker environment | Sealed misses | Mutable tail |
| --- | --- | --- |
| Unset or `MORI_UMBP_BACKEND=dram` | Original mapped DRAM | Mapped DRAM |
| `MORI_UMBP_BACKEND=ssd` and `MORI_UMBP_SSD_BACKEND=io_uring` | Private direct-I/O file | Mapped DRAM |
| `MORI_UMBP_BACKEND=ssd` and `MORI_UMBP_SSD_BACKEND=mflashkv` | Granted HIP DirectLink | Mapped DRAM |

The default SSD driver is `io_uring`. Unset the SSD selector when switching
back to DRAM. A worker restart is required. Invalid selectors, unavailable
providers and bad completions fail the worker. There is no fallback.
An explicit physical-layer map overrides environment selection as a whole.
For example, `{48: ("ssd", {"ssd_backend": "io_uring"})}` selects only
layer 48. Other layers retain their default DRAM constructors.

## Worker contract

* Use the same HBM hot slots, page generation counters and top-k planner for
  both media. The connector owns the registered DRAM landing view for the
  worker lifetime. This change does not reduce the reservation for PD.
* Give each layer a source of 16 KiB pages and a deduplicated plan of logical
  page and unique HBM slot pairs. Logical page 0 and slot 0 are reserved.
  For a compact span call `bind_span(first, logical_pages)` once. Supply
  `bind_mask4` per compact issue, with one nonzero 4-bit mask per valid pair.
  The full-page layout can omit masks. Only one slot per physical page is
  supported. Version counters start at 1 and increase on reuse or replacement.
* The compact planner registers its scratch via `prepare_planner` once at
  startup. A standalone layer opened with `page_refill.open_refill` uses
  `observe_tail(flags)` before each issue. Bit zero marks a mutable page.
  Invalidate sealed copies on tail observation. On a generation miss publish
  the entire sealed 16 KiB page as four 4 KiB blocks before reading selected
  tiles. Commit only after validated completion. Discard the entire step on
  a device fault. Never reset versions in place across worker lifetimes.
* Pair `issue(out, pairs, count, fault, versions)` with `finish(ticket)`.
  Keep buffers alive through graph destruction. On the prefetch path,
  reserve the capture stream in the worker guard. Fork after exact IDs and
  call `WorkerHistory.after_ep(next_index, main)` after the preceding EP,
  before the next front projection. Retire each ticket once, before tail
  copies and attention. The RC6-B S20 adapter installs those hooks. Standalone
  ordered callers can defer the join to `finish`. Never overlap graph replays.
  Drain and destroy graphs before closing the arena.

## Linux io_uring

Rebuild the shared library for the target ROCm GPU with HIP and liburing
development headers. The original host-only library lacks the prefetch ABI.
Set both paths in each decode worker before startup.

```sh
c++ -O3 -std=c++17 -fPIC -c examples/umbp/uring_refill.cpp -o uring_refill.o
hipcc -O3 -std=c++17 -fPIC -shared -pthread examples/umbp/uring_prefetch.hip \
  uring_refill.o -luring -o libmori_uring.so
export MORI_UMBP_URING_LIBRARY="$PWD/libmori_uring.so"
export MORI_UMBP_SSD_DIR=/path/to/private/ssd-directory
export MORI_UMBP_BACKEND=ssd MORI_UMBP_SSD_BACKEND=io_uring
export MORI_UMBP_SSD_PREFETCH=1 MORI_UMBP_URING_ROUTE=auto
```

The default `MORI_UMBP_SSD_PREFETCH=1` enables two outstanding history
tickets. Each has independent staging and a generation-tagged notification.
The Indexer stream records the original done event without waiting for SSD.
A history stream publishes the plan to the CPU. After the previous EP, the
GPU checks completion and scatters into HBM. The consumer waits for only
its own ready event. The EP guard, mutable tail and hot-slot policy stay in
the worker. DRAM and MFlashKV do not use this pipeline.

Each rank has one private preallocated O_DIRECT file, one dispatcher and
seven peer threads. The dispatcher processes one published plan at a time
across eight rings. Each ring has depth 64 and refills when at least 16
entries are free. The dispatcher checks all write completions before
starting reads. A plan snapshots page generations and rechecks them before
sealing. Invalid descriptors and I/O faults poison the pool. Discard the
output and restart the worker after a fault or timeout.
Allow `layers × source_pages × 16384` file bytes, two pinned buffers of
`max_requests × 16384` bytes each, descriptor and routing metadata, and
2 MiB of registered io_uring buffers per rank. Provision CPU time and
locked memory accordingly.

* `auto` uses FIEMAP and the eight-member md RAID0 geometry if the full
  private file maps to the first full-width zone. Otherwise it selects
  round-robin assignment. Check the startup log for the selected policy.
* `raid0` requires this mapping and fails startup if it cannot be verified.
  `round_robin` skips discovery. Both issue only private-file I/O. Assigning
  a ring per member does not rebalance file extents or guarantee equal load.
* Set `MORI_UMBP_SSD_PREFETCH=0` for the original synchronous single-ring
  host-node control. This switches scheduling and queue count together.

The immutable 16-layer benchmark does not measure the cost of live
publication. Validate with the same trace, a DRAM repeat, per-rank physical
read/write checks and separate clock instrumentation before comparing
timings.

## MFlashKV

Use the existing `mori_mflashkv_hip` bridge and an administrator-provisioned
exclusive writable range. Set `MORI_MFLASHKV_GRANTS` to the absolute resolved
path of the rank-private manifest. The token `{rank}` expands to the rank.
The file must belong to the worker, have mode 0400 or 0600 and be locked for
the lifetime of the queue. The controller owner is responsible for exclusive
grants across processes and machines.

Schema 1 contains `rank`, `device` (the worker's PyTorch device string),
`writable: true`, and `lanes` with one key `"0"` for this ordered queue.
The lane contains sorted physical `layers`, `target`, `target_index`,
`queue_id`, `first_block` and `block_count`. It must cover at least
`4 × source_pages × layers` 4 KiB blocks. No controller discovery, rebinding
or conversion from a mounted file to physical blocks occurs here.

**TODO** Validate MFlashKV on an isolated multi-drive host. Verify direct
staging, byte counts, data integrity, queue drain and P99 before making
any performance claim. Recheck the same native DRAM graph before and
after the SSD run, with the same trace, batch, layer interval and warmup.
