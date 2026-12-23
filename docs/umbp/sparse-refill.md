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
  Keep buffers alive through graph destruction. SSD layers share one ordered
  stream and scratch per worker and driver. The caller's stream joins before
  its existing ready marker. This preserves EP ordering. DRAM never creates
  this stream. Drain and destroy graphs before closing the arena.

## Linux io_uring

Build the host node with the target system's liburing development files.
Set both paths in the decode worker before startup.

```sh
c++ -O3 -std=c++17 -fPIC -shared examples/umbp/uring_refill.cpp -luring -o libmori_uring.so
export MORI_UMBP_URING_LIBRARY="$PWD/libmori_uring.so"
export MORI_UMBP_SSD_DIR=/path/to/private/ssd-directory
export MORI_UMBP_BACKEND=ssd MORI_UMBP_SSD_BACKEND=io_uring
```

The worker preallocates one private temporary file per rank on the selected
filesystem. Reserve `layers × source_pages × 16384` bytes per rank plus pinned
staging for at most `max_requests × 16384` bytes and metadata. The host
node submits batches of at most 64 blocks, checks every CQE and synchronizes
write completion before reads. This is a correctness path. The eight-lane
benchmark and its timings do not apply to this queue.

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
