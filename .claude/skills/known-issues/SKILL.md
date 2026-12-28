---
name: known-issues
description: >-
  Known environment issues (kernel, amdgpu, NIC firmware, HIP runtime) that make MORI slow,
  hang, fail or lose memory without a MORI bug. Read before debugging MORI when a problem
  shows on one machine, driver or ROCm version and not another, or when asked whether a
  problem is MORI's or the environment's. Covers: (1) EPv2/cco ~9x slow or hanging while EPv1
  is fine, a2a not scaling with peers (VMM peer memory pinned in host memory: kernel without
  CONFIG_DMABUF_MOVE_NOTIFY plus an amdgpu that checks it); (2) ROCm 7.0-7.2.x cco 2-node
  "hipMemSetAccess ... invalid argument"; (3) ROCm 7.2.x cco combine ~10-15 us slow; (4) OOM,
  HIP error 209 or a HIPStream segfault with VRAM free, or hipMemGetInfo above the card, after
  VRAM is registered with a NIC (MoRI-IO, UMBP, Mooncake); (5) MORI-IO/UMBP RDMA READ errors
  or wrong data on AINIC 1.117.5 firmware after a-45; (6) "recv hidden mismatch" or stale 256
  B runs after uncached memory is freed (MORI_FLUSH_L2_ON_UNCACHED_FREE); (7) SDMA with 2+
  queues per peer slow or stalling (MORI_SDMA_ALIGN_DEVICE_DOORBELL); (8) ROCm 7.14 shmem VMM
  heap losing memory, or hipMemSetAccess invalid argument on an import; (9) ROCm 10 shmem VMM
  heap import failing with hipError 1 at the open-file limit; (10) free memory low right after
  a VMM release (ROCm 7.2.x, kernel 5.15); (11) one AINIC fails every ibv_reg_mr with ENODEV
  though its port is ACTIVE, and its DCQCN reads Disabled; (12) HIP IPC between containers
  failing with invalid argument, device context or device pointer, e.g. an engine that cannot
  register its KV cache with umbp_standalone_server (pids, network namespace,
  HSA_ENABLE_IPC_MODE_LEGACY).
---

# MORI Known Issues

Environment-level problems that look like MORI bugs but are not. Check here **before**
debugging MORI itself when performance is unexpectedly bad on a specific machine.

---

## Issue 1 — VMM peer traffic falls off XGMI onto PCIe / host memory

**Affects:** `mori-cco` (EPv2, `dispatch_combine_v2`) and anything else built on the
HIP VMM API. **Does not affect** `mori-shmem` (EPv1), which uses IPC handles.

**Root cause:** two conditions, and a machine is affected only when **both** hold.

1. **The kernel was compiled without `CONFIG_DMABUF_MOVE_NOTIFY=y`** (and usually also
   without `CONFIG_PCI_P2PDMA=y`).
   - Known offenders: the stock Ubuntu 22.04 GA **5.15** kernel, and the Alibaba Cloud
     Linux 3 **5.10.134-\*.al8** kernels found on MI308X hosts.
   - It is a *kernel build configuration* problem, not a kernel version bug: a 5.15
     rebuilt with those options works fine, and the Ubuntu **6.8 HWE** kernel already
     has them.
2. **The loaded amdgpu driver refuses to pin a dma-buf in VRAM when that option is off.**
   - It does so with a compile-time check in `amdgpu_dma_buf_pin()` (see Mechanism).
   - amdgpu DKMS 6.16.13 has the check (verified on three hosts).
   - A pre-release amdgpu DKMS 7.2.0 build does not. An MI308X host running it on the
     same 5.10.134-al8 kernel was **not** affected.

So the verdict belongs to the pair (kernel config, amdgpu build), not to the kernel alone.
Detection below checks both.

**Impact: slow, or stuck. Nothing reports an error.**

- **Usually slow.** Correctness still passes; the a2a path is just ~9x slower (table
  below).
- **It can also stop EPv2 outright.**
  - [#917](https://github.com/ROCm/mori/issues/917) (8x MI355X, Ubuntu 5.15.0-70, DKMS
    6.16.13): after window registration, the KFD queues of all ranks were evicted in
    90–98% of runs, and vLLM never finished starting.
  - 8x MI308X, 5.10.134-al8, DKMS 6.16.13: `test_asyncll.py` at 8 ranks hangs, on main
    as well. The same test passes on a 5.10.134-al8 host whose amdgpu build keeps the
    buffer in VRAM. The two hosts also run different firmware, so treat this as a strong
    association, not an isolated cause.

### Symptoms

- EPv2 (AsyncLL in particular) hangs or crawls in its first rounds, or a serving engine
  never finishes starting, while EPv1 on the same box is fine.
- The same EPv2 job behaves differently on two hosts with the same kernel. Compare their
  amdgpu builds (Detection, step 3).
- EPv2 dispatch/combine bandwidth is a fraction of EPv1's on the same machine.
- Per-rank bandwidth plateaus at roughly a **single** XGMI link (~55 GB/s on MI355X),
  or below it — even though the box has 7 peers.
- Aggregate bandwidth **does not increase with the number of peers**: 1 peer and 7 peers
  give the same total.
- `rocm-smi --showtopotype` shows XGMI everywhere and TransferBench reports full
  aggregate bandwidth — because those use the non-VMM path and are unaffected.

Measured on an 8x MI355X box (`HIDDEN=7168 TOPK=8 EPR=32`, bf16, 4096 tok/rank, 8 ranks):

| | dispatch | combine |
|---|---|---|
| EPv1 (shmem / IPC handle) | 345 GB/s | 377 GB/s |
| EPv2 (cco / VMM) — **affected kernel** | **36 GB/s** | **54 GB/s** |
| EPv2 (cco / VMM) — after fixing the kernel | **340 GB/s** | **390 GB/s** |

### Detection

**The runtime probe (step 1) is the verdict.** Steps 2 and 3 explain the result and tell
you which side to fix; neither decides it alone. In particular, a kernel without
`CONFIG_DMABUF_MOVE_NOTIFY` does **not** by itself mean the machine is affected.

**Step 1: runtime probe.** It needs two GPUs and takes a few seconds.
`vmm_peer_probe.cpp` in this skill directory allocates VMM memory on one GPU, grants peer
access from another, and checks whether the memory stayed in VRAM:

```bash
hipcc -O3 --offload-arch=$(rocminfo | grep -m1 -o 'gfx[0-9a-f]*') \
      vmm_peer_probe.cpp -o vmm_peer_probe
./vmm_peer_probe            # defaults: owner=1 peer=0 size=8GB
./vmm_peer_probe 7 6 2      # owner=7 peer=6 size=2GB, e.g. on GPUs other jobs leave free
```

- `VERDICT: OK`: the memory stayed in VRAM, so the machine is fine.
- `VERDICT: AFFECTED`: granting peer access evicted the buffer out of VRAM. The probe's
  message then points at the kernel config only; steps 2 and 3 show which side to change.

**Step 2: kernel config.** No GPU needed.

```bash
grep -E 'CONFIG_(PCI_P2PDMA|DMABUF_MOVE_NOTIFY)=' /boot/config-$(uname -r)
```

- If both print `=y`, the kernel side is fine.
- If either is missing (`# CONFIG_... is not set`, or no output), the result depends on
  the amdgpu build (step 3).

**Step 3: the amdgpu build.** No GPU needed. On ROCm machines amdgpu normally comes from
DKMS, with its source under `/usr/src`. Print the pin function of the build that is
installed for the running kernel:

```bash
dkms status amdgpu                  # which version is installed for $(uname -r)
awk '/^static int amdgpu_dma_buf_pin\(/,/^}/' \
    /usr/src/amdgpu-<version>/amd/amdgpu/amdgpu_dma_buf.c
```

- **Pick the right tree.** Use the version that `dkms status` reports as installed for the
  running kernel. A host can carry several `/usr/src/amdgpu-*` trees, and
  `modinfo -F version amdgpu` may print the version in another format (`7.2.0.0` for an
  `amdgpu-7.2.0-...` tree).
- **Read the whole function**, not a single grep hit. DKMS sources can hold `#if` variants
  of it for different kernels.
- **No `/usr/src/amdgpu-*` at all** (the in-kernel amdgpu): rely on step 1.

What to look for in `amdgpu_dma_buf_pin()`:

| what the function does | seen in | kernel without the option | kernel with it |
|---|---|---|---|
| strips VRAM under `if (!IS_ENABLED(CONFIG_DMABUF_MOVE_NOTIFY))`, otherwise per attachment | DKMS 6.16.13 | **affected** | fine |
| strips VRAM only for attachments without `peer2peer`; no `IS_ENABLED` branch | pre-release DKMS 7.2.0 | fine | fine |
| anything else (e.g. pins straight to `AMDGPU_GEM_DOMAIN_GTT`) | — | rely on step 1 | rely on step 1 |

Hosts seen so far:

| host | kernel | amdgpu | probe |
|---|---|---|---|
| 8x MI308X (two hosts) | 5.10.134-al8, both options unset | DKMS 6.16.13 (has the check) | AFFECTED |
| 8x MI308X | 5.10.134-al8, both options unset | pre-release DKMS 7.2.0 (no check) | OK |
| 8x MI300X | Ubuntu 5.15.0-70 rebuilt with both options `=y` | DKMS 6.16.13 (has the check) | OK |

Also useful:

```bash
uname -r                                    # 5.15.0-*-generic (Ubuntu GA) and 5.10.134-*.al8 are known offenders
grep -E 'CONFIG_IOMMU_DEFAULT' /boot/config-$(uname -r)
```

### Mechanism (what actually happens)

1. `hipMemSetAccess()` → ROCr `hsa_amd_vmem_set_access()` imports the allocation into
   **each peer** as a **dma-buf** (`ImportMemoryHandle(DMABUF_FD)` → `hsaKmtHandleImport`
   → KFD `import_obj_create()` → `amdgpu_gem_prime_import()` →
   `dma_buf_dynamic_attach()`).
2. The dma-buf core then pins the exporter's buffer, calling `amdgpu_dma_buf_pin()`
   (`amd/amdgpu/amdgpu_dma_buf.c`):

   ```c
   u32 domains = bo->allowed_domains;              /* VRAM | GTT */
   if (!IS_ENABLED(CONFIG_DMABUF_MOVE_NOTIFY)) {
           domains &= ~AMDGPU_GEM_DOMAIN_VRAM;     /* <-- VRAM stripped */
   } else {
           list_for_each_entry(attach, &dmabuf->attachments, node)
                   if (!attach->peer2peer)
                           domains &= ~AMDGPU_GEM_DOMAIN_VRAM;
   }
   return amdgpu_bo_pin(bo, domains);              /* GTT = host system memory */
   ```

   `IS_ENABLED()` is a **compile-time** constant taken from the kernel's own
   `autoconf.h`. Without move-notify support the kernel cannot ask an importer to drop
   its mapping when a buffer must move, so amdgpu conservatively refuses to pin in VRAM.

   This is the code in the amdgpu builds that are affected. A build without the
   `IS_ENABLED` branch keeps only the per-attachment loop. A peer GPU's attachment has
   `peer2peer` set, so the buffer stays in VRAM even on a kernel without the option. That
   is why the kernel config alone cannot decide (Detection, step 3).

3. The buffer is therefore **pinned into host system memory**. Note this is stronger than
   "peer access falls back to PCIe": the data is not in peer VRAM at all. Every subsequent
   "peer" store is a write to host DRAM across the *writing* GPU's own PCIe link, which is
   why aggregate bandwidth is capped at ~one PCIe link no matter how many peers there are.

4. `amdgpu_dma_buf_map()` contains a `peer2peer`/VRAM placement check, but it is guarded
   by `if (!bo->tbo.pin_count)` and the pin already happened — that code never runs.

**Why EPv1 is immune:** `hsa_amd_agents_allow_access()` maps the *same* BO into every
GPU's page tables in one `hsaKmtMapMemoryToGPUNodes()` call. No dma-buf, no attach, no pin.

**Why there is no application-level workaround:** MORI runs one process per rank, so peer
memory must cross process boundaries, which requires exportable handles — and ROCr
unconditionally does the per-peer dma-buf import (it even lazily exports a dma-buf fd for
locally created handles). cco also cannot fall back to IPC handles because it needs a flat
symmetric VA at computed addresses, which only
`hipMemAddressReserve()` + `hipMemMap()` can provide.

### Fix

**Preferred — install a kernel that already has the options** (Ubuntu 22.04):

```bash
sudo apt install linux-generic-hwe-22.04       # 6.8; amdgpu DKMS rebuilds automatically
sudo reboot
```

**If the machine must stay on 5.15 — rebuild it with two options.** All their Kconfig
dependencies (`ZONE_DEVICE`, `MEMORY_HOTPLUG`, `SPARSEMEM_VMEMMAP`, `GENERIC_ALLOCATOR`,
`DMA_SHARED_BUFFER`, …) are already satisfied in the stock config:

```bash
sudo apt build-dep linux-image-unsigned-$(uname -r)
apt-get source linux-image-unsigned-$(uname -r)
cd linux-5.15.0-*/
cp /boot/config-$(uname -r) .config
scripts/config -e DMABUF_MOVE_NOTIFY -e PCI_P2PDMA
scripts/config -d DEBUG_INFO -d DEBUG_INFO_BTF     # much faster build, much smaller packages
make olddefconfig
grep -E 'CONFIG_(DMABUF_MOVE_NOTIFY|PCI_P2PDMA)=' .config   # verify before building
make -j$(nproc) bindeb-pkg
sudo dpkg -i ../linux-image-*.deb ../linux-headers-*.deb
sudo reboot                                         # amdgpu DKMS rebuilds for the new kernel
```

Check `mokutil --sb-state` first — with Secure Boot enabled a self-built kernel needs
signing. The old kernel stays in GRUB, so this is revertible. Note that a self-built
kernel leaves the distro's kernel maintenance path; prefer the HWE kernel for anything
long-lived.

`CONFIG_DMABUF_MOVE_NOTIFY` is the one that actually matters. `CONFIG_PCI_P2PDMA` is
enabled alongside it because upstream `HSA_AMD_P2P` depends on both and it costs nothing.

**Third option — one-line amdgpu DKMS patch, no kernel change.** Force the branch that
keeps VRAM (its per-attachment `peer2peer` check is already satisfied). This gives the
same behaviour as the amdgpu builds that have no check at all (Detection, step 3):

```bash
S=/usr/src/amdgpu-<version>/amd/amdgpu/amdgpu_dma_buf.c
sudo cp $S $S.orig
sudo sed -i 's|if (!IS_ENABLED(CONFIG_DMABUF_MOVE_NOTIFY)) {|if (0) { /* WAR: kernel lacks MOVE_NOTIFY */|' $S
sudo dkms build  amdgpu/<version> -k $(uname -r) --force
sudo dkms install amdgpu/<version> -k $(uname -r) --force
```

Then either reboot, or reload the module (`modprobe -r amdgpu && modprobe amdgpu`) if
nothing holds the GPUs (`lsmod | grep '^amdgpu'` must show `used_by=0` and
`rocm-smi --showpids` must show no KFD PIDs). Reloading invalidates every container's GPU
context, so it disturbs other users exactly as much as a reboot — it only saves time.
Roll back with `sudo cp $S.orig $S` and rebuild.

### Verification after the fix

```bash
./vmm_peer_probe                                                             # VERDICT: OK
grep -E 'CONFIG_(PCI_P2PDMA|DMABUF_MOVE_NOTIFY)=' /boot/config-$(uname -r)   # both =y,
# or the installed amdgpu_dma_buf_pin() no longer has the IS_ENABLED branch (Detection, step 3)
```

Then re-run the EPv2 kernel bench: per-rank bandwidth should be in the same range as EPv1,
and EPv2 tests that hung before should complete.

---

## About IOMMU — related but **not** the cause

`amd_iommu=on iommu=pt` does **not** fix Issue 1. This was tested directly: with
passthrough confirmed active (`dmesg` showing
`iommu: Default domain type: Passthrough`, and
`/sys/bus/pci/devices/<BDF>/iommu_group/type` reading `identity`), bandwidth and IOMMU
transaction counters were unchanged. The buffer is pinned into host memory before any
address-translation question arises.

The tempting but wrong theory: IOMMU passthrough sets `adev->ram_is_direct_mapped`, which
KFD's `reuse_dmamap()` uses to choose `KFD_MEM_ATT_SHARED` over `KFD_MEM_ATT_DMABUF`.
That choice really does flip with `iommu=pt` — but both attachment types share the same
scatter-gather BO, whose pages were already placed in host memory by the pin.
**Attachment type is not the physical route.**

**Still enable `iommu=pt` anyway.** It is the standard configuration for AMD GPU / HPC
nodes, amdgpu uses `ram_is_direct_mapped` elsewhere, and it removes IOMMU translation
overhead. Just do not let it stand in for the kernel config fix. Note that Ubuntu kernels
default to translated mode (`CONFIG_IOMMU_DEFAULT_DMA_LAZY=y`,
`CONFIG_IOMMU_DEFAULT_PASSTHROUGH` not set), so passthrough must be requested explicitly
on the kernel command line.

IOMMU is, however, an excellent **diagnostic instrument** for this issue, because host-DRAM
DMA is translated by the IOMMU while XGMI peer traffic never touches it:

```bash
EV=""; for i in 0 1 2 3 4 5 6 7; do EV="$EV -e amd_iommu_$i/mem_trans_total/"; done
sudo perf stat -a $EV -- sleep 8      # while an a2a / peer-write workload runs
```

On an affected machine one IOMMU counts billions of transactions during VMM peer traffic
(64 B each — multiply out and it matches the observed bandwidth exactly). After the fix
the same measurement drops by ~380x, down to the same noise level as non-VMM peer traffic.
`amd-smi metric --pcie` is a coarser cross-check: on an affected box exactly one card —
the one issuing the writes — shows sustained multi-GB/s PCIe traffic while all its peers
stay idle, which is itself the tell that the peers are not the destination.

---

## Also worth knowing

- **`CONFIG_HSA_AMD_P2P` cannot be relied on.** `amd/dkms/dkms-config.sh` tests for the
  misspelled `CONFIG_DMABUF_MOVENOTIFY` (missing underscore), so the amdgpu DKMS build
  derives `CONFIG_HSA_AMD_P2P=0` even on kernels where both real options are `=y`. Present
  in at least amdgpu DKMS 6.14.14 and 6.16.13. Do not use `CONFIG_HSA_AMD_P2P` as a health
  signal, and do not expect code under `#ifdef CONFIG_HSA_AMD_P2P` to be compiled in.

- **KFD may report `max_bandwidth=0` for XGMI io-links**
  (`/sys/class/kfd/kfd/topology/nodes/*/io_links/*/properties`) on some hosts while others
  report `64000`, with no functional difference. It is unexplained but unrelated to
  Issue 1 — `kfd_mem_attach()` never consults link bandwidth. Do not chase it.

- **Micro-benchmarking peer bandwidth is noisy.** Use ≥1024 blocks per stream and take the
  best of several repetitions. An under-parallelised harness produced a 1.5x spread between
  consecutive identical runs, which is more than enough to invent or hide a regression.

---

## Issue 2 — ROCm 7.0–7.2.x: `hipMemSetAccess` sub-buffer bug (cco 2-node cannot start)

**Affects:** `mori-cco` (EPv2) **multi-node**. A clr/HIP-runtime bug present in **all ROCm
7.0 → 7.2.x releases** (regression from 6.4.x; fixed on clr `develop` 2026-01-26 but not
back-ported to any 7.2.x release branch). ROCm **7.14+** already has the fix. `mori-shmem`
(EPv1) is unaffected.

**Symptom:** `ccoDevCommCreate` fails during window setup:

```
[shmem] [error] ccoMemAlloc: hipMemSetAccess failed after retries: 1 (invalid argument)
[shmem] [error] ccoDevCommCreate: resource window MemAlloc failed
RuntimeError: ccoDevCommCreate failed: -1
```

Single-node cco usually still passes; the failure shows up cross-node. **`CCO_GDR_CAPABLE=0`
does not help** — the trigger is sub-buffer geometry, not GPUDirect-RDMA.

**Root cause:** `hipMemSetAccess` validates coverage by walking the parent reservation's
sub-buffers **from sub-buffer 0, ignoring the `ptr` argument**, and returns `InvalidValue`
whenever `size` is not a prefix-sum of sub-buffer sizes starting at sub-buffer 0. cco
reserves one flat VA (`hipMemAddressReserve`) and maps several **different-sized** windows
(sub-buffers) into it, each with its own `hipMemSetAccess`, so every window after the first
fails. (SWDEV-568260 / ROCm/rocm-systems#2451, commit `be8bcd059`.)

**Fix — upgrade, or rebuild clr with the upstream fix and swap `libamdhip64.so`.**

Prefer **ROCm 7.14+**. If you must stay on 7.2.x, rebuild `clr` for your exact version and
cherry-pick the fix (this is what `docker/Dockerfile.cco` did before the 7.14 move —
`git log -S be8bcd059 -- docker/` for the original recipe):

```bash
V=$(cat /opt/rocm/.info/version | head -c5)          # e.g. 7.2.3
git clone --depth 1 --branch rocm-$V https://github.com/ROCm/clr.git /tmp/clr
git clone --depth 1 --branch rocm-$V https://github.com/ROCm/HIP.git /tmp/hip
cd /tmp/clr && git fetch origin develop && git cherry-pick be8bcd059     # clean on 7.2.x
cmake -B build -DHIP_COMMON_DIR=/tmp/hip -DCMAKE_PREFIX_PATH=/opt/rocm \
      -DCLR_BUILD_HIP=ON -DCLR_BUILD_OCL=OFF -DHIP_PLATFORM=amd \
      -D__HIP_ENABLE_RTC=OFF -D__HIP_ENABLE_PCH=OFF
make -C build amdhip64 -j$(nproc)
# back up and replace the real file behind the libamdhip64.so.7 symlink, keeping its name:
T=$(readlink -f /opt/rocm/lib/libamdhip64.so.7)
cp "$T" "$T.orig" && cp build/hipamd/lib/libamdhip64.so.*-* "$T"
```

The rebuilt lib links the system `libhsa-runtime64.so.1` (ROCR is not touched). Deploy by
replacing the file (or `LD_PRELOAD`) and restarting the process; it only works on the
**exact** matching ROCm version (soname must match, e.g. `libamdhip64.so.7.2.70203` for
7.2.3).

---

## Issue 3 — ROCm 7.2.x: uncached VMM allocations land in the coarse-grained pool (cco combine slow)

**Affects:** `mori-cco` (EPv2) **combine latency** on ROCm **7.2.x** (fixed on clr
`develop`, not in 7.2.x release; 7.14+ is fine). It usually rides along with Issue 2 on
the same 7.2.x box. Before ROCm/mori#1315 the FlyDSL intranode dispatch could also return
stale rows or expert ids, because cco's window stays cached.

**Symptom:** cco combine is ~10–15 µs slower than on ROCm 7.14 for the same shape, and
requesting uncached memory (the default) is **no faster than forcing cached**
(`CCO_UNCACHED_WINDOW=0` gives the same time). Example: v1_ll combine, tok16, hidden 6144,
fp8/bf16, EP16 → ~65 µs on 7.2.x vs ~54 µs on 7.14; dispatch is roughly unchanged.

**Root cause:** rocclr's VMM path (`deviceVmemAlloc`) always allocates from the
coarse-grained `gpuvm_segment_`, **ignoring `hipMemAllocationTypeUncached`**. cco's
symmetric window therefore stays cached, so a GPU spinning on an RDMA "done" flag hits a
dirty L2 line and waits for coarse-grained coherence. The non-VMM path (`deviceLocalAlloc`
/ `hipMalloc`, which mori-shmem uses via `hipDeviceMallocUncached`) already routes uncached
requests to the extended fine-grained pool; only the VMM path missed it.

**Fix — upgrade to ROCm 7.14+, or add the same routing to the clr rebuild from Issue 2**
(this is the upstream `develop` behavior): in `rocclr/device/rocm/rocmemory.cpp` propagate
the uncached flag into `deviceVmemAlloc` (it is hard-coded to `0`), and in
`rocclr/device/rocm/rocdevice.cpp` `Device::deviceVmemAlloc` select
`gpu_ext_fine_grained_segment_` when the uncached flag is set and that pool exists, else
fall back to `gpuvm_segment_` (unchanged for every non-uncached allocation). Both Issue 2
and Issue 3 ship in a single rebuilt `libamdhip64.so`.

---

## Issue 4 — amdgpu miscounts RDMA-registered VRAM: OOM while VRAM is free

**Affects:** anything that registers HIP VRAM with a NIC (MoRI-IO, UMBP, shmem / cco
proxy heaps, Mooncake) on every public amdgpu-dkms release (checked through 31.60, 7.1.9)
and on in-tree amdgpu without the upstream fix. Only the KFD free-VRAM count is wrong;
physical usage (`mem_info_vram_used`) is right. ROCm/mori#721.

**Symptoms**, after the first MoRI-IO transfer (it registers lazily) or after a KV cache is
registered:

- Later allocations, kernel loads or new streams fail although VRAM is free:
  `hipErrorOutOfMemory`, `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, Triton
  `HIP error 209: no kernel image is available`, or a segfault in
  `c10::hip::HIPStream::stream()` at the first new stream (ROCm 7.2).
- `hipMemGetInfo` drops by the registered size, or stays normal while allocations fail
  (31.10 – 31.60 with peer memory), or reports more free VRAM than the card has (several
  peer-memory MRs on one buffer).
- Once a GPU is past the limit, a process started afterwards may fail to initialize any
  GPU on the host, not only that one: `rocminfo` lists no GPU agents and
  `hipGetDeviceCount` returns `hipErrorNoDevice` (seen with 31.40 on MI355X VFs).

**Root cause:** KFD counts a `hipMalloc` buffer once as used (`kfd.vram_used`) and again
as pinned (`vram_pin_size`) once a NIC pins it. A credit, `kfd.vram_pinned`, is meant to
cancel the second count, but only the amdgpu peer-memory client (`ibv_reg_mr`, DKMS only)
adds it, once per MR; dma-buf pins (`ibv_reg_dmabuf_mr`) never do. On 31.10 – 31.60 the
allocation limit, `amdgpu_amdkfd_reserve_mem_limit()`, does not read the credit at all.

With S the size of the registered allocation (the whole `hipMalloc` buffer) and N the
number of peer-memory MRs on it:

| amdgpu | `hipMemGetInfo` | Allocation limit | Result |
|---|---|---|---|
| amdgpu-dkms 30.10 – 30.30.4 (6.14.14, 6.16.6, 6.16.13) | dma-buf −S; peer memory +(N−1)·S | Same as `hipMemGetInfo` | dma-buf: OOM. Peer memory: fine; N > 1 over-reports, harmless unless something sizes allocations from it |
| amdgpu-dkms 31.10 – 31.60 (6.18.4 – 7.1.9, incl. 6.19.14.31400000 / .31400100) | dma-buf −S; peer memory +(N−1)·S | −S for either path | OOM for either path; with peer memory `hipMemGetInfo` looks normal |
| In-tree amdgpu without the fix: mainline 6.9 – 7.3, and stable / longterm kernels without the backport | −S (dma-buf only; in-tree amdgpu has no peer-memory client) | −S | OOM |
| amdgpu-dkms rebuilt with 2/2; Linux 7.4-rc1+, 7.3.4+, 6.18.63+, 6.12.118+ | Exact | Exact | Fine |

**30.x vs 31.10 – 31.60:** `hipMemGetInfo` is computed the same way on both; the
allocation limit is what changed.

- **30.x:** the limit uses the same count as `hipMemGetInfo`, credit included. Only
  dma-buf registration breaks allocations, and `hipMemGetInfo` shows it. Registering
  through peer memory, or adding an anchor MR, avoids it.
- **31.10 – 31.60:** the limit no longer credits pins, so any registration breaks
  allocations, through peer memory as well. With peer memory, `hipMemGetInfo` still looks
  normal and hides the problem. Nothing on the registration side helps.

Measured:

- **6.16.6:** registering 32 GiB through dma-buf lowers `hipMemGetInfo` by 32 GiB, and a
  later 239 GiB allocation fails.
- **6.19.14.31400000** (MI355X VF, 308.9 GB of VRAM): allocations fail once used plus
  registered VRAM exceeds 308.9 GB. 161 GB used + 150 GB registered fails; 146 + 135 GB
  works.
- **6.19.14.31400100:** registering 40 GiB lowers the largest accepted allocation by
  80 GiB, through dma-buf and through peer memory alike (kvcache-ai/Mooncake#5583).

The other rows come from the driver sources.

Related, but not a driver-version issue: if a process is killed while its MRs pin a
buffer and the kernel logs `WARNING ... ttm_bo_release`, the BO was freed still pinned
and the counts stay wrong on that GPU until reboot (seen once on 6.16.13, ROCm/mori#721).

**Which path MoRI takes:** `RegisterRdmaMemoryRegionAuto` tries `ibv_reg_mr` (peer memory)
first and falls back to dma-buf; `MORI_ENABLE_DMABUF_REG=1` puts dma-buf first.

Peer memory needs two things:

- amdgpu-dkms, whose PeerDirect client registers itself with the kernel;
- a kernel that exports the peer-memory API, either through the NIC package's
  `ib_peer_mem` module or through MLNX OFED's `ib_uverbs` / `ib_core`.

With MLNX OFED 24.10 there is no `ib_peer_mem` module and no `/sys/kernel/mm/memory_peers`,
yet peer memory works. Check `grep ib_register_peer_memory_client /proc/kallsyms` instead of
`lsmod`.

VMM memory (`hipMemCreate`, e.g. vLLM sleep mode or PyTorch `expandable_segments`) cannot
be registered through peer memory (`ibv_reg_mr` fails with ENOMEM), so it always ends up
on dma-buf. With `MORI_APP_LOG_LEVEL=warn` a fallback shows as
`RegisterRdmaMemoryRegionAuto ibv_reg_mr registration failed`.

**Detection:** `cat /sys/module/amdgpu/version`. A DKMS rebuilt with 2/2 keeps its original
version string. Without that file the driver is in-tree; check `uname -r`.
Then compare `hipMemGetInfo` with `/sys/class/drm/card*/device/mem_info_vram_used` before
and after registration.

**Fix:** two upstream commits. amdgpu-dkms has carried 1/2 since at least 6.14, so a DKMS
build needs only 2/2.

- 1/2 [amdkfd: Fix memory availability double accounting of kfd pinned objects](https://github.com/torvalds/linux/commit/16df12d7158fb55f20d6e985abd1996cbabab9f8)
  adds the `kfd.vram_pinned` credit, to `hipMemGetInfo` only.
- 2/2 [drm/amdkfd: correct vram_available calculation](https://github.com/torvalds/linux/commit/9131cc85d0dedd8ba4cae60dbe5985d081551f30)
  makes the allocation limit use the same count, and credits each KFD BO once at its
  first pin, dma-buf included.

They were posted to amd-gfx as v6
[1/2](https://lists.freedesktop.org/archives/amd-gfx/2026-September/153709.html) and
[2/2](https://lists.freedesktop.org/archives/amd-gfx/2026-September/153710.html); the
archived mails are whitespace-damaged, so take the commits.

- **amdgpu-dkms:** no release has 2/2 (checked through 31.60). Rebuild it with 2/2 as a
  [patch from kernel.org](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/patch/?id=9131cc85d0dedd8ba4cae60dbe5985d081551f30).
  In the 31.40.1 and 31.60 DKMS sources it applies with `patch -p4 -l`: DKMS keeps `amd/`
  at the top and indents part of 1/2 with spaces. On 30.x the
  `amdgpu_amdkfd_reserve_mem_limit()` hunk fails and has to be ported by hand, since 30.x
  already credits pins there. Only the kernel driver changes; ROCm user space can stay.
  A self-built module is not supported by AMD.
- **In-tree:** mainline 7.4-rc1, stable 7.3.4, longterm 6.18.63 and 6.12.118 onwards. Not
  yet in 7.2.y or 6.6.y, which are still affected (as of 2026-11-18).

**Workarounds** without a fixed driver:

| Workaround | 30.x | 31.10 – 31.60 and in-tree | Notes |
|---|---|---|---|
| Register through peer memory, mori's default: leave `MORI_ENABLE_DMABUF_REG` unset and keep the KV cache in `hipMalloc` memory | Works | No help | Needs peer memory (see above); impossible for VMM memory |
| Run amdgpu-dkms 30.x (downgrade from 31.10 – 31.60, or instead of in-tree amdgpu) and register through peer memory | — | Works | Same conditions as the row above |
| A page-sized peer-memory "anchor" MR per allocation: Mooncake `MC_HIP_KFD_PIN_FIX` (kvcache-ai/Mooncake#4657, merged), mori `MORI_KFD_PIN_FIX=1` (ROCm/mori#869, not merged) | Fixes the dma-buf path; #869 also stops the over-report | Fixes only what `hipMemGetInfo` reports; allocations still fail | Needs peer memory and non-VMM memory |
| Leave headroom: non-KV usage + 2 × registered size ≤ VRAM | Works | Works | Costs about half of the KV capacity |
| Allocate the KV cache outside KFD, as an amdgpu GEM BO imported into HIP: `mori.io.HipGemAllocator` (SGLang: `SGLANG_MORI_CUSTOM_MEM_POOL=AMD_GEM`, isytwu/sglang `feat/mori-hip-gem-mem-pool`); Mooncake `HipGemAllocator` (kvcache-ai/Mooncake#5584) | Works | Works | Needs a NIC whose dma-buf MRs pin memory (ionic, bnxt_re; not mlx5). The buffers have no HIP IPC handle, so XGMI leaves them to RDMA; the UMBP standalone server maps them through their dma-buf (fd handoff) instead |

`mori.io.HipGemAllocator` is a torch pluggable allocator (`make_hip_gem_mem_pool(device)`
for a `MemPool` serving that device). Each buffer is pinned at allocation through a
one-page dma-buf MR (`MORI_HIP_GEM_PIN_DEVICE`, else the first device `MORI_RDMA_DEVICES`
selects, mlx5 last), so `hipMemGetInfo` covers it; KFD counts it once, and registering it
costs nothing. An mlx5 dma-buf MR attaches dynamically and pins nothing: the buffer then
stays evictable and outside `hipMemGetInfo`, and a warning says so. Measured with
DeepSeek-V4.1-Flash 1P1D over MoRI-IO (decode `--mem-fraction-static` 0.92): every decode
rank fails with HIP error 209 at the first request on 6.19.14.31400000 (TP8, peer memory)
and on 6.16.13 (Crusoe KVM guest, TP4, dma-buf only), and both work with the pool. At 0.5
on 31.40 the largest allocation a new process gets after registration is 43 – 50 GiB
without the pool and 125 – 134 GiB (all of `hipMemGetInfo`) with it, at the same
throughput and GSM8K accuracy. Whether a freed buffer's VRAM comes back before the process
exits depends on HIP and the driver (ROCm 7.2.4 on 31.40 keeps it), so use the allocator
for long-lived buffers.

Limits of `HipGemAllocator` beyond the NIC requirement:

- **ROCr.** Buffers are imported and mapped with HIP VMM on their own GPU (#1067). ROCr
  builds without ROCm/rocm-systems#11449 and #13990 crash on pointer queries and copies of
  imported VMM memory; this was seen with an older bundled ROCr 1.21.
  `tests/python/io/test_hip_gem_allocator.py` passes on the stock
  `lmsysorg/sglang-rocm:v0.5.23` ROCm 7.2.4 and 10.0 images; run it on any other runtime
  before relying on the allocator.
- **One GPU per buffer.** The mapping grants access to the buffer's own GPU only. A kernel
  or copy on another GPU in the same process cannot reach it; one rank per GPU, as SGLang
  and vLLM run, is unaffected.
- **MoRI-IO only, not cco.** `libmori_cco.so` absorbs its own copy of `mori_application`
  (`mori_application_static`, symbols hidden), so its allocator registry is a separate,
  empty one. It cannot recognize a GEM buffer, and registering one through cco (for
  example `Communicator.register_window`) takes the path for ordinary memory: the dma-buf
  export fails and aborts, or `ibv_reg_mr` oopses the kernel. Hand GEM buffers to MoRI-IO
  (and the UMBP standalone server) only.

`tests/cpp/application/test_kfd_vram_accounting` measures both registration paths and the
GEM allocator on one GPU and prints which row of the table above a host is in
(`MORI_KFD_EXPECT=30x|31x|fixed` turns that into an assertion).

**Warning:** never register memory that KFD did not allocate (e.g. a GEM BO imported with
`hipImportExternalMemory`) through `ibv_reg_mr` on a host with the amdgpu peer-memory
client. Its `amd_acquire()` (`kfd_peerdirect.c`, untouched by the fix) dereferences the BO's
`kfd_bo`, which is NULL for such BOs, and the kernel oopses. MoRI-IO registers buffers from
`HipGemAllocator` through their dma-buf only; it cannot tell memory imported by another
library, so do not hand it such memory. A probe that registered a GEM BO through dma-buf
and then through `ibv_reg_mr` on 6.16.6 + ionic crashed its node.

---

## Issue 5 — AINIC firmware: retransmitted RDMA READs lose data or fail the QP

**Affects:** MORI-IO RDMA READ transfers, and so UMBP remote reads, on AMD Pollara (AINIC)
1.117.5 firmware after a-45. Seen on 1.117.5-a-77 (bare metal) and 1.117.5-a-196 (KVM
guest, SR-IOV VF). Until a build with the fix is known, treat every later 1.117.5 build as
affected. A firmware bug: a libibverbs-only test reproduces it without MORI. On 1.117.5-a-45 it
was seen only when a connection between two live processes failed (`transport retry counter
exceeded`): READs on it then reported success with packets missing (measured through MORI-IO).

**Symptoms** (only while READs are being retransmitted, i.e. the reader is backpressured):

- A transfer fails with `Work Request Flushed Error`, the log has `CQ poll round summary:
  N flush errors` and no `[ROOT CAUSE]` line before it, and no async event arrives. The
  firmware disabled the QP itself: `sudo nicctl show rdma queue-pair --state error
  --detail -j` shows requester_rx `error_disabled_reason_bitmap` 512 (a-77).
- Byte mismatches with no error at all: whole 4 KiB packets of a READ never written
  (a-77), or the tail of a READ written up to ~2 s after it completed, occasionally after
  the buffer was reused for the next transfer (a-196).

**Detection:**

```bash
for d in /sys/class/infiniband/*; do echo "${d##*/} $(cat $d/fw_ver)"; done   # AINIC: 1.117.5-a-N, N > 45
grep . /sys/class/infiniband/*/ports/1/hw_counters/{tx_rdma_ack_timeout,req_rx_cqe_err} 2>/dev/null
```

Both counters grow while it can happen; without READ timeouts it does not. MORI-IO also
logs `Known issue: RDMA READ over AINIC firmware ...` once per process at the first READ
over such firmware.

**Workaround:** `MORI_IO_QP_MAX_RD_ATOMIC=1` (one READ in flight per QP). Effect and cost:
[Known Issues in the MORI-IO guide](https://github.com/ROCm/mori/blob/main/docs/MORI-IO-GUIDE.md#known-issues).

---

## Issue 6 — Freed uncached memory: a stale L2 write-back corrupts the next allocation

**Affects:** gfx942/gfx950 (MI300X, MI308X, MI325X, MI355X) on ROCm 7.14 or later, with
any amdgpu. Before 7.14, VMM uncached allocations were cached anyway (Issue 3). It hits the
memory mori allocates uncached: cco windows (the default), the shmem heap (the default
`MORI_SHMEM_HEAP_TYPE`), and the GPU-side RDMA rings. It shows up when a process destroys a
communicator, op or shmem heap and keeps running. Seen on every run on an SR-IOV VF, and in
about 1 run in 30 on bare metal. The driver and runtime never clean the L2 when this memory
is freed; MORI does not cause it.

**Symptoms:**

- `test_asyncll.py` back_to_back: `recv hidden mismatch in N rows from rank X` on every
  receiver, all from one sender. Only hidden is wrong; indices and weights are fine.
- In general, a tensor allocated after a communicator, op or heap was destroyed gets runs of
  256 B of old data when a kernel module is next loaded on that GPU (`hipModuleLoad`, e.g.
  the first launch of a JIT kernel), although it was written correctly before.
- `CCO_UNCACHED_WINDOW=0` makes it go away, and so does destroying nothing earlier in the
  process. Changing unrelated allocation sizes moves it or makes it disappear.

**Root cause:**

- `hipMemCreate(hipMemAllocationTypeUncached)` and `hipExtMallocWithFlags(hipDeviceMallocUncached)`
  come from ROCr's extended fine-grained pool, so KFD gets `COHERENT | EXT_COHERENT`.
  amdgpu maps such VRAM `MTYPE_CC` (cached in L2) on its own GPU and `MTYPE_UC` on peers
  (`gmc_v9_0_get_coherence_flags`).
- Nothing cleans that L2 when the memory is released:
  - clr only synchronizes streams;
  - the VMM unmap is a DRM `GEM_VA` unmap, which flushes the TLB only;
  - KFD removes the eviction fence before freeing, so no queue is preempted, and preempting a
    queue is when the CP writes the L2 back;
  - the wipe on release runs on SDMA, which does not go through the GC L2.
- Lines of the freed memory stay dirty in the owner's L2 and are written back the next time
  the whole L2 is flushed. ROCr does that on every code-object load (`InvalidateCodeCaches`:
  `ACQUIRE_MEM` with `TC_ACTION | TC_WB`), by which time the pages may belong to another
  allocation. `hipDeviceSynchronize` and a `__threadfence_system()` kernel do not clean them.
- Which access leaves the lines dirty is not identified. `MTYPE_CC` is documented as
  write-through, and single-GPU probes with stores, atomics or peer writes do not reproduce it.

**Workaround:**

- `MORI_FLUSH_L2_ON_UNCACHED_FREE=1`. Before MORI releases uncached memory, it loads a tiny
  code object on the owning GPU, which makes ROCr write back and invalidate the whole L2.
  - Covers cco windows, the shmem heaps and the GPU-side RDMA rings.
  - Not covered: `SymmMemManager::Free`, and partition modes where several GPUs share a
    memory partition.
  - Cost: about 0.13 ms per release, and each code object stays loaded (2 MB of VRAM). Past
    8 of them, each release also unloads the oldest, about 1.5 ms. Memory is released when
    ops and communicators are closed, so this is off the data path.
- Or `CCO_UNCACHED_WINDOW=0` (pinned window, `MTYPE_RW` on its own GPU). No stale lines, but
  cco then needs L2 write-backs on its data paths, so some of them are slower.
- Uncached memory that the application itself allocates and frees is covered by neither. Load
  and unload any code object on that GPU before freeing it.

**Fix:** belongs in the driver or runtime: write back the L2 when VRAM changes owner. No ROCm
release does this yet.

---

## Issue 7 — Odd SDMA engines: a kernel cannot ring the first four queues

**Affects:** gfx942/gfx950 (MI300X, MI325X, MI355X; not MI308X, whose odd engines are fused
off) on an amdgpu whose amdkfd lacks `ee1379e6d7da` *"drm/amdkfd: align SDMA doorbell base
for shader doorbell writes"*. amdgpu-dkms 6.16.x builds lack it. Which ROCm or amdgpu-dkms
release first carries it is not confirmed. It only hits queues that a GPU kernel posts to
(cco SDMA puts, the SDMA allgather, AsyncLL); a host ring always works.

**Symptoms:**

- With 2 or more SDMA queues per peer, a copy posted by a kernel on an odd engine never
  starts, and completes at once when the host rings the same doorbell. It is intermittent:
  the same slot gives anything from 0/5 to 5/5 runs, so it looks like an occasional stall.
- "Two queues per peer is slower than one": in the probe, an even+odd pair took 23628 us for
  a 4 KB copy, against 90 us with two even engines, because the odd half never ran.

**Root cause:**

- A doorbell written by a kernel is routed at 32 B granularity, to the engine that owns that
  32 B block. KFD gives the engines doorbell bases 10 indices apart, so an odd engine's base
  sits 16 B into a block of the previous engine.
- The first four queues of an odd engine (`qid` 0-3) land in that shared block, so a kernel
  rings the previous engine. Queues from the engine's first 32 B boundary on (`qid` 4-7)
  work. The fix moves the base to a block boundary.
- Every doorbell of engine `g` lies in the 0x50-byte range that starts at page offset
  `0x800 + 0x50 * g`, so whether a kernel can ring a queue follows from its doorbell address
  (`KernelCanRingSdmaDoorbell`, `sdma_doorbell.hpp`).

**What MORI does (gfx942/gfx950):**

- For a peer link with 2 or more channels, `connect()` adds the link's odd sibling engine.
  Channel 0 stays on the even engine; the next channel goes to the odd one.
- A channel keeps its queue on the odd engine only if the rule accepts it. On a driver with
  the fix that is every queue, so the odd engine is used with no env var. On a driver
  without it the channel stays on the even engine, as before.
- A doorbell outside the SDMA ranges, or in the range of an engine of the other parity, is
  not trusted: the channel stays on the even engine and MORI warns once.
- Odd engines that KFD itself lists for a link (an SR-IOV VF, a hive that is not 8 GPUs, a
  partition mode) go through the same check, so they are also kept off or parked.
- Callers that ask for one queue per peer (the default of `sdma_queue_count`) never reach the
  odd engine. AsyncLL asks for 8.

**Workaround on a driver without the fix:**

- `MORI_SDMA_ALIGN_DEVICE_DOORBELL=1`. A rejected queue is parked and the next one is
  requested, until KFD gives one a kernel can ring. The parked queues are held while
  `connect()` builds the link and freed when it is done, so the cost is up to 4 of the odd
  engine's 8 slots during `connect()`. A link that grows later parks again.
- Or one SDMA queue per peer.

**Detection:**

- `build/examples/sdma_odd_engine` (build with `BUILD_EXAMPLES=ON`) posts a copy on each queue
  from a kernel and prints the rule's verdict next to whether it ran. Run it with and
  without the env var. It exits non-zero if a queue the rule accepts does not run.
- `MORI_APP_INFO` lines: "parks N queue(s) ... until the link is up" (the env var is
  working); "this driver gives odd engines queues a kernel cannot ring" (it is off and the
  driver lacks the fix). A DEBUG line "channel N moves from engine X to engine Y" marks a
  channel that fell back to the even engine.

**Measured (8x MI355X, amdgpu 6.16.13):** two engines against one for device-posted copies:
1.85x at 512 B-2 KB, 1.44x at 4 KB, about 1.1x from 7 KB (the per-peer xGMI link, about
60 GB/s, is the limit). AsyncLL with the odd siblings on and off differs by -0.7% to +0.3%,
which is run-to-run noise. Not yet measured on a driver with the fix.

**Fix:** the driver: `ee1379e6d7da`.

---

## Issue 8 — ROCm 7.14: a VMM fd closed early leaks the memory or fails the import

**Affects:** HIP VMM memory shared between processes as POSIX fds
(`hipMemExportToShareableHandle` / `hipMemImportFromShareableHandle`), as the mori-shmem VMM
heap (`MORI_SHMEM_MODE=vmm_heap`) does, on the ROCm 7.14 HIP runtime. Seen on MI300X (gfx942)
and MI355X (gfx950). ROCm 7.2.4, 10.0 and 10.4 do not have it. The 7.14 runtime still needs
the fd after the call that took it:

- **Exporter:** an fd closed before `hipMemRelease` leaks the allocation. No call fails; the
  memory stays allocated until the process exits.
- **Importer:** an fd closed before `hipMemSetAccess` makes `hipMemSetAccess` fail with
  `invalid argument`, although `hipMemImportFromShareableHandle` and `hipMemMap` succeeded.

**Symptoms:**

- Code that closes the exported fd first loses free device memory with every release, until
  `hipMemCreate` fails with out of memory. With that order, `test_api.py` in VMM mode lost
  704 MiB per init/finalize and hit out of memory after about 3000 chunks.
- `hipMemSetAccess` on an imported allocation fails with `invalid argument` on 7.14 only.

**Detection:** `vmm_release_probe.cpp` in this skill directory (below) prints
`leak: exported fd closed before hipMemRelease: ... <-- LEAK` and
`import: received fd closed before hipMemSetAccess: invalid argument <-- FAILS`.

**What MORI does:** the VMM heap closes an exported fd only after `hipMemRelease`, and a
received fd only after `hipMemSetAccess` (`symmetric_memory.cpp`). Any code that shares VMM
memory by fd should keep that order; it works on every ROCm version.

---

## Issue 9 — ROCm 10: the runtime keeps an fd per imported VMM allocation

**Affects:** processes that import many VMM allocations by fd on ROCm 10 (seen on 10.0 and
10.4; 7.2.4 and 7.14 keep none). `hipMemImportFromShareableHandle` keeps an fd of its own for
each imported allocation until `hipMemRelease`, so closing the received fd does not lower the
count. In the mori-shmem VMM heap every PE then holds one fd per chunk of its own and one per
mapped chunk of each P2P peer: at 8 PEs, a full 16 GiB heap in 64 MiB chunks is 2048 fds per
PE, against a soft limit that is often 1024 in a container.

**Symptoms:**

- At the open-file limit, `hipMemImportFromShareableHandle` fails with `invalid argument`
  (`hipError: 1`); the real error, `EMFILE`, is not reported.
- In mori: `Failed to import shareable handle from PE N, chunk M, hipError: 1` on every rank
  for the same peer chunks. Small allocations work; a large one fails partway through (a
  15 GiB allocation on a 32 GiB heap failed on the last peer's chunks).

**Detection:** compare `ls /proc/<pid>/fd | wc -l` with the soft limit (`ulimit -n`).
`vmm_release_probe` prints `fds: peer holds 1.00 fds per imported chunk ... <-- KEPT`.

**What MORI does:**

- At VMM heap init it raises the soft `RLIMIT_NOFILE` to the number of chunks in its whole
  VA reservation (its own heap and the P2P peers') plus 1024, up to the hard limit, and warns
  when the hard limit is lower.
- It closes each received fd as soon as that chunk is mapped, so an import never costs two.
- Before mapping an allocation, every PE checks that the peer fds it is about to receive fit
  under its limit; if one PE's do not, the allocation fails on every PE with
  `cannot receive N peer fds under the open file limit; raise ulimit -n`.

**Workaround:** raise the hard limit (`docker run --ulimit nofile=65536:65536`, or the
systemd / `limits.conf` setting), or use larger chunks (`MORI_SHMEM_VMM_CHUNK_SIZE`).

---

## Issue 10 — Released VMM memory shows up as free late

**Affects:** anything that reads free device memory (`hipMemGetInfo`,
`torch.cuda.mem_get_info`) right after releasing VMM memory, such as a test that checks that
finalize returned everything. Two cases; neither is a leak.

- **ROCm 7.2.x:** memory released with `hipMemRelease` returns only once every process that
  mapped it has freed the VA reservation it was mapped in (`hipMemAddressFree`). Until then
  both `hipMemGetInfo` and the card's `mem_info_vram_used` count it; an allocation mapped at
  the same addresses reuses it, so usage does not grow. Seen with 7.2.4 on MI355X; 7.14, 10.0
  and 10.4 return it at once. The mori-shmem VMM heap keeps its VA (peers' ranges included)
  until `shmem_finalize`, so memory freed with `shmem_free` stays counted as used until then.
- **Kernel 5.15:** a released chunk can return up to about 20 ms later. On MI300X with ROCm
  7.14 and amdgpu DKMS 6.16.13, in 20 VMM heap init/finalize cycles at 8 ranks, a rank found
  64-512 MiB still missing right after finalize 11 times, all of it back at the next check
  20 ms later. The same DKMS on kernel 6.8 returned everything at once.

**Detection:** `vmm_release_probe` prints `free: ... <-- HELD` for the first case. It does
not show the second: on the same kernel 5.15 machine its two processes saw no delay in 20
rounds. Poll free memory after the release in the workload itself, e.g. an 8-rank
init/finalize loop.

**What MORI does:** nothing at run time. Tests that compare free memory before and after
(`_settled_free_memory` in `tests/python/shmem/test_api.py`) poll until it stops rising, for
at most 2 s.

---

## Issue 11 — AINIC: the driver gave up on a NIC whose port is still up

**Affects:** everything that uses RDMA on that NIC, for all users, until its RDMA device is
recreated. AMD Pollara (AINIC); the code is the same in the ionic drivers 25.11.1 and 26.03.3.

**Root cause:** the `ionic_rdma` driver sends commands such as "create a memory region" to the
NIC through admin queues. If one command takes longer than `admincmd_timeout` (2 s), the driver
shuts down all admin queues of that NIC. It opens them only when it creates the RDMA device, so
the NIC does not recover by itself. By itself this is no sign of broken hardware.

**Symptoms:**

- `ibv_reg_mr` fails at once with `ENODEV` (19, "No such device"), for any size, on this NIC only.
- The port is ACTIVE, the GID is there and `ibv_devices` lists the NIC.
- `nicctl show dcqcn` says `Disabled` for it, and its `hw_counters` cannot be read. `mori setup`
  does not help.

**Detection:**

```bash
mori check --json --only rdma.register    # registers 4 KB on each NIC; no root
sudo grep -H admin_state /sys/kernel/debug/ionic/*/lif0/rdma/info    # 0 active, 2 shut down
sudo dmesg -T | grep -E 'ionic.*(admin command timed out|admin timeout was set)'    # when
```

The kernel log also dumps the commands that were waiting. Match the time with the jobs then on
the host.

**Known trigger:** seen once, not reproduced. A job registered several regions of 1.81 GiB on
4 KiB pages at the same time: 475136 page entries each, while firmware before 1.117.5-a-190
translates only 2^18 (262144) per region. Those registrations were the commands that timed out.

**Fix:** by an admin, with no job on the host, as either affects it: unbind and bind the NIC's PCI
device from the `ionic` driver, or reboot. The rebind follows from the driver's source and was not
tried. Then repeat the detection and `mori check --json --only qos,dcqcn`.

**Workaround:**

- Until then, leave the NIC out: `MORI_RDMA_DEVICES=^ionic_7` on every host of the job.
- To avoid it, back large host buffers with hugepages, or register at most 1 GiB per region on
  4 KiB pages. For UMBP: `UMBP_DRAM_USE_HUGEPAGES`, or `UMBP_DRAM_MAX_MR_BYTES=1073741824`.

---

## Issue 12 — HIP IPC between containers: pids, network namespace, legacy mode

**Affects:** processes in different containers that share GPU memory through HIP IPC handles,
such as an engine and `umbp_standalone_server`. Within one container it works.

**Root cause:** ROCm tells processes apart by their pids, and every container counts its own.

- HIP takes an exporter with the importer's own pid for the importer itself.
- ROCr hands the memory over through an abstract Unix socket named after the exporter's pid
  (`@hsa<pid>` in `/proc/net/unix`). Such a socket is visible in its network namespace only,
  and there a second process with that pid cannot have one.
- With `HSA_ENABLE_IPC_MODE_LEGACY=1` ROCr goes through the driver instead of a socket.
  Neither mode can open a handle of the other. Some images set the variable, others do not.

Measured with a small exporter and importer in two containers (ROCm 7.2.4 and 10.0, amdgpu
6.14.14, MI355X):

| the two containers | default mode | `HSA_ENABLE_IPC_MODE_LEGACY=1` |
|---|---|---|
| one network namespace, different pids | works | works |
| ROCm 7.2.4 in one, 10.0 in the other | works | works |
| exporter and importer have the same pid | open: `invalid device context` | open: `invalid device context` |
| different network namespaces | open: `invalid device pointer` | works |
| a second exporter with the same pid in the network namespace | get: `invalid argument` | works |
| the variable is `1` in one of them only | open: `invalid device pointer` | |

"get" is `hipIpcGetMemHandle`, "open" is `hipIpcOpenMemHandle`.

**Symptoms:** an engine fails to register its KV cache with the standalone server and exits
while it starts. Its log has `[StandaloneProcessClient] hipIpcGetMemHandle failed for ptr=...`
or `GPU RegisterMemory failed: hipIpcOpenMemHandle failed: ...` with one of these errors. It
can depend on which engine starts first, and go away when another one ends.

**Detection:**

```bash
docker inspect -f '{{.Name}} net={{.HostConfig.NetworkMode}} pid={{.HostConfig.PidMode}}' <engine> <server>
docker exec <engine> printenv HSA_ENABLE_IPC_MODE_LEGACY   # the same in the server's container
grep -ao '@hsa[0-9]*' /proc/net/unix | sort | uniq -c       # who exports memory in this network namespace
```

**Workaround:** give all of them the host's network and pid namespaces (`docker run --network
host --pid host`; `hostNetwork: true` and `hostPID: true` in Kubernetes), or put them in one
pod with `shareProcessNamespace: true`, and set `HSA_ENABLE_IPC_MODE_LEGACY` to one value
everywhere.

---

## `vmm_release_probe`: Issues 8-10 on one machine

It needs two GPUs and takes a few seconds; on ROCm 7.2.x about 4 s more, because it waits
out a 2 s timeout before it frees each VA reservation (in the first round only). An owner
process exports VMM chunks as fds and a peer process imports and maps them, as the mori-shmem
VMM heap does.

```bash
hipcc -O2 vmm_release_probe.cpp -o vmm_release_probe
./vmm_release_probe              # owner GPU 0, peer GPU 1, 16 chunks of 64 MiB, 5 rounds
./vmm_release_probe 6 7 16 64 20 # other GPUs, 20 rounds
```

A line marked `<--` is one of the issues above. Results with an MI355X (MI300X with ROCm 7.14,
on kernels 5.15 and 6.8, gives the same as the 7.14 row):

| HIP runtime | `import` (Issue 8) | `fds` (Issue 9) | `leak` (Issue 8) | `free` (Issue 10) |
|---|---|---|---|---|
| ROCm 7.2.4 | works | 0 | none | HELD |
| ROCm 7.14 | **FAILS** | 0 | **LEAK** | at once |
| ROCm 10.0, 10.4 | works | **1 per chunk** | none | at once |
