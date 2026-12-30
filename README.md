<p align="center">
  <picture>
    <source type="image/svg+xml" srcset="https://raw.githubusercontent.com/ROCm/mori/main/docs/assets/mori-logo.svg">
    <img alt="MORI" src="https://raw.githubusercontent.com/ROCm/mori/main/docs/assets/mori-logo.png" width="420">
  </picture>
</p>

<p align="center">
  <a href="https://rocm.github.io/mori/"><img alt="Documentation" src="https://img.shields.io/badge/docs-rocm.github.io%2Fmori-C00000"></a>
  <a href="https://pypi.org/project/amd-mori/"><img alt="PyPI" src="https://img.shields.io/pypi/v/amd-mori?label=pypi"></a>
  <a href="https://pypi.org/project/amd-mori-nightly/"><img alt="PyPI nightly" src="https://img.shields.io/pypi/v/amd-mori-nightly?label=nightly"></a>
  <a href="https://github.com/ROCm/mori/actions/workflows/ci.yml?query=branch%3Amain+event%3Aschedule"><img alt="main CI" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FROCm%2Fmori%2Fbadges%2Fmain-ci.json"></a>
</p>

<p align="center">
  <a href="https://rocm.github.io/mori/"><b>Documentation</b></a> |
  <a href="https://rocm.github.io/mori/installation.html"><b>Installation</b></a> |
  <a href="https://rocm.github.io/mori/quickstart.html"><b>Quickstart</b></a> |
  <a href="https://rocm.github.io/mori/api/communication.html"><b>API reference</b></a>
</p>

## News

- **[2026/11]** 🔥 MoRI UMBP runs the agentic KV cache on NVMe alongside vLLM on AMD Instinct™ MI355X, staying within 1% of a DRAM-backed pool on Kimi-K3 AgentX traces at a lower cost ([blog](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier)).
- **[2026/10]** 🔥 MoRI UMBP Empowers AMD Instinct™ MI355X GPU to Demonstrate Token-per-Dollar TCO Leadership on the Public AgentX Leaderboard ([blog](https://www.amd.com/en/developer/resources/technical-articles/2026/mori-umbp-empowers-amd-instinct-gpus.html)).
- **[2026/07]** 🔥 MORI powers Kimi's agentic AI serving solution with UMBP, co-designed by AMD and Moonshot AI for AMD Instinct™ GPUs ([blog](https://www.amd.com/en/developer/resources/technical-articles/2026/rebuilding-agentic-ai-for-amd-gpu.html)).
- **[2026/05]** 🔥 MORI powers SGLang on AMD Instinct™ MI355X achieves competitive TCO for large-scale DeepSeek disaggregated inference ([blog](https://www.lmsys.org/blog/2026-05-28-mori/)).
- **[2026/05]** 🔥 MORI becomes the primary EP communication library for AMD platforms in Alibaba RTP-LLM ([MORI-EP PR](https://github.com/alibaba/rtp-llm/pull/977)).
- **[2026/05]** MORI's SDMA-based AllGather collective is integrated into DeepSpeed for ZeRO-3 optimization on AMD GPUs, delivering up to 10% end-to-end training speedup by offloading AllGather traffic to dedicated SDMA copy engines ([example](https://github.com/deepspeedai/DeepSpeed/blob/master/examples/sdma_allgather/README.md), [post](https://x.com/DeepSpeedAI/status/2056401598839140384)).
- **[2026/04]** 🔥 Tencent OpenUCL adopts the Mori ecosystem, using Mori's EP-style dispatch/combine pattern in AMD GPU deployments and leveraging MORI-SHMEM for GPU-initiated communication.
- **[2026/03]** 🔥 MORI-SHMEM powers ByteDance Triton-distributed EP dispatch/combine kernels as the backend, delivering seamless integration and high performance on AMD GPUs ([EP Kernels](https://github.com/ByteDance-Seed/Triton-distributed/pull/164), [MORI-SHMEM Integration](https://github.com/ByteDance-Seed/Triton-distributed/pull/145)).
- **[2026/02]** 🔥 MORI powers AMD's WideEP and PD disaggregation in SemiAnalysis InferenceX v2 benchmark ([PR](https://github.com/SemiAnalysisAI/InferenceX/pull/348), [InferenceX](https://inferencex.semianalysis.com/), [blog](https://newsletter.semianalysis.com/p/inferencex-v2-nvidia-blackwell-vs)).
- **[2026/01]** 🔥 MORI-EP and MORI-IO integrated into SGLang and vLLM for MoE Expert Parallelism and PD Disaggregation on AMD GPUs ([sglang & MORI-EP](https://github.com/sgl-project/sglang/pull/14797), [sglang & MORI-IO](https://github.com/sgl-project/sglang/pull/14626), [vllm & MORI-EP](https://github.com/vllm-project/vllm/pull/28664), [vllm & MORI-IO](https://github.com/vllm-project/vllm/pull/29304)).
- **[2025/12]** MORI adds support for AMD's AINIC (Pollara) with SOTA performance ([AINIC & MORI-EP](https://github.com/ROCm/mori/pull/119), [AINIC & MORI-IO](https://github.com/ROCm/mori/pull/113)).
- **[2025/09]** MORI-EP now seamlessly scales to 64 GPUs with SOTA performance ([multiple optimizations](https://github.com/ROCm/mori/pull/128), [multi-QP support](https://github.com/ROCm/mori/pull/108), [low-latency kernel](https://github.com/ROCm/mori/pull/105)).
- **[2025/09]** MORI adds Broadcom BNXT (Thor2) IBGDA support ([PR](https://github.com/ROCm/mori/pull/64)).

## Introduction

<img alt="MORI architecture" src="https://raw.githubusercontent.com/ROCm/mori/main/docs/mori_arch_20260422_v1.jpg">

**MORI** (**Mo**dular **R**DMA **I**nterface) is a **bottom-up, modular, and composable framework** for building high-performance communication applications with a strong focus on **RDMA + GPU integration**. Inspired by the role of MLIR in compiler infrastructure, MORI provides reusable and extensible building blocks that make it **easier for developers to adopt advanced techniques** such as IBGDA (Infiniband GPUDirect Async) and GDS (GPUDirect Storage).

To help developers get started quickly, MORI also includes a suite of optimized libraries—**MORI-EP** (MoE dispatch & combine kernels, in two generations: EPv1 on MORI-SHMEM and EPv2 on MORI-CCO), **MORI-IO** (p2p communication for KVCache transfer), **MORI-CCL** (collective communication), **MORI-CCO** (Next-Generation Collective Communication Object for GPUs) and **MORI-FUSED** (GEMMs fused with collectives, built on MORI-CCO)—that deliver out-of-the-box performance, with support for AMD `Pensando DSC`, Broadcom `Thor2`, and NVIDIA Mellanox `ConnectX-7` NICs.

## Features summary
- Applications
    - MORI-EP: intra and inter-node dispatch/combine kernels with SOTA performance. Two generations:
        - EPv1: built on MORI-SHMEM.
        - EPv2: built on MORI-CCO. Designed natively for gfx1250 and rack-scale EP.
    - MORI-FUSED: GEMMs fused with the all-reduce, reduce-scatter, all-to-all or all-gather next to them, overlapping the transfer with the GEMM over the SDMA copy engines
    - MORI-IO: point-to-point communication library with ultra-low overhead
    - MORI-CCL: lightweight and flexible collective communication library designed for highly customized use cases such as latency-sensitive or resource-constrained environment
    - MORI-UMBP: unified memory & bandwidth pool with tiered storage and distributed key-value access for scalable memory management
    - MORI-CCO: Next-Generation Collective Communication Object for GPUs. Natively designed for compute-communication fusion, with symmetric memory support.
- Framework
    - High-performance building blocks for IBGDA / P2P and more​
    - Modular & composable components for developing communication applications, such as transport management, topology detection and etc.
    - Open-Shmem-style APIs
    - C++ and Python level APIs

## Documentation

📖 **<https://rocm.github.io/mori/>** — the full documentation, with navigation and search.
It is built from [`docs/`](https://github.com/ROCm/mori/tree/main/docs) on every push to
`main`, so it describes the development tree; each page's title names the commit.

| **Topic** | **Description** | **Docs** |
|---|---|---|
| Getting started | Installation, fabric checks and first steps | [Installation](https://rocm.github.io/mori/installation.html) · [Quickstart](https://rocm.github.io/mori/quickstart.html) |
| MORI-EP (EPv1, EPv2) | EPv1 (built on SHMEM) and EPv2 (built on CCO) dispatch/combine: API, kernel types and backends, configuration, usage examples, how to choose | [EP Guide](https://rocm.github.io/mori/MORI-EP-GUIDE.html) · [Benchmark](https://rocm.github.io/mori/MORI-EP-BENCHMARK.html) · [RDMA bandwidth](https://rocm.github.io/mori/rdma_bandwidth_utilization.html) |
| MORI-FUSED | GEMMs fused with the all-reduce, reduce-scatter, all-to-all or all-gather next to them, built on MORI-CCO | [Guide](https://rocm.github.io/mori/MORI-CCO-FUSED-OPS-GUIDE.html) |
| MORI-CCO | Next-generation collective communication object: communicator, symmetric-memory windows, LSA / GDA / SDMA device APIs | [CCO Guide](https://rocm.github.io/mori/MORI-CCO-GUIDE.html) |
| MORI-IO | P2P communication concepts, engine/backend/session design | [IO Guide](https://rocm.github.io/mori/MORI-IO-GUIDE.html) · [Benchmark](https://rocm.github.io/mori/MORI-IO-BENCHMARK.html) |
| MORI-UMBP | Unified memory & bandwidth pool: tiered storage, distributed KV access, transfer simulation | [Simulation](https://rocm.github.io/mori/umbp-simulation.html) · [Calibration](https://rocm.github.io/mori/umbp-calibration.html) · [PD Benchmark](https://rocm.github.io/mori/MORI-UMBP-PD-BENCHMARK.html) · [Tier-Management Benchmark](https://rocm.github.io/mori/UMBP-TIER-MANAGEMENT-BENCHMARK.html) |
| MORI-VIZ | Warp-level kernel profiler with Perfetto integration | [Profiler](https://rocm.github.io/mori/PROFILER.html) |

## Benchmarks

### MORI-EP

Benchmark on DeepSeek V3 model configurations:

**Bandwidth** (4096 tokens, 7168 hidden, top-8 experts, FP8 dispatch + BF16 combine)

<table>
  <tr>
    <th>Hardware</th>
    <th>Kernels</th>
    <th>Dispatch XGMI</th>
    <th>Dispatch RDMA</th>
    <th>Combine XGMI</th>
    <th>Combine RDMA</th>
  </tr>
  <tr>
    <td rowspan="3">MI300X + CX7</td>
    <td>EP8</td>
    <td>307 GB/s</td><td>x</td><td>330 GB/s</td><td>x</td>
  </tr>
  <tr>
    <td>EP16-V1</td>
    <td>171 GB/s</td><td>52 GB/s</td><td>219 GB/s</td><td>67 GB/s</td>
  </tr>
  <tr>
    <td>EP32-V1</td>
    <td>103 GB/s*</td><td>57 GB/s*</td><td>91 GB/s*</td><td>50 GB/s*</td>
  </tr>
  <tr>
    <td rowspan="3">MI355X + AINIC</td>
    <td>EP8</td>
    <td>345 GB/s</td><td>x</td><td>420 GB/s</td><td>x</td>
  </tr>
  <tr>
    <td>EP16-V1</td>
    <td>179 GB/s</td><td>54 GB/s</td><td>234 GB/s</td><td>71 GB/s</td>
  </tr>
  <tr>
    <td>EP32-V1</td>
    <td>85 GB/s</td><td>46 GB/s</td><td>110 GB/s</td><td>61 GB/s</td>
  </tr>
</table>

**Latency** (128 tokens, 7168 hidden, top-8 experts, FP8 dispatch + BF16 combine)

<table>
  <tr>
    <th>Hardware</th>
    <th>Kernels</th>
    <th>Dispatch Latency</th>
    <th>Dispatch BW</th>
    <th>Combine Latency</th>
    <th>Combine BW</th>
  </tr>
  <tr>
    <td rowspan="3">MI300X + CX7</td>
    <td>EP8</td>
    <td>35 us</td><td>134 GB/s</td><td>47 us</td><td>204 GB/s</td>
  </tr>
  <tr>
    <td>EP16-V1-LL</td>
    <td>76 us</td><td>96 GB/s</td><td>122 us</td><td>121 GB/s</td>
  </tr>
  <tr>
    <td>EP32-V1-LL</td>
    <td>157 us*</td><td>48 GB/s*</td><td>280 us*</td><td>55 GB/s*</td>
  </tr>
  <tr>
    <td rowspan="3">MI355X + AINIC</td>
    <td>EP8</td>
    <td>31 us</td><td>142 GB/s</td><td>36 us</td><td>276 GB/s</td>
  </tr>
  <tr>
    <td>EP16-V1-LL</td>
    <td>84 us</td><td>87 GB/s</td><td>108 us</td><td>139 GB/s</td>
  </tr>
  <tr>
    <td>EP32-V1-LL</td>
    <td>152 us</td><td>45 GB/s</td><td>187 us</td><td>76 GB/s</td>
  </tr>
</table>

\* Stale data from previous kernel version; updated numbers pending re-benchmarking.

### MORI-FUSED

MORI-FUSED overlaps a collective with the GEMM next to it over the SDMA copy engines. The chart
compares GEMM + all-reduce (`GemmAllReduceOp`) with what a serving stack runs when nothing is fused:
the GEMM, then an RCCL all-reduce. The layer is DeepSeek-V4-Pro `wo_b` (`[M, 7168]`, K=2048, fp8
blockscale) at TP8 on 8x MI355X.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ROCm/mori/main/docs/assets/fused-gemm-ar-vs-rccl-dark.png">
    <img alt="Speedup of MORI's fused GEMM + all-reduce over GEMM + RCCL on DeepSeek-V4-Pro wo_b, 8x MI355X: 1.05x to 1.32x with the bf16 wire and 1.11x to 1.57x with the fp8 gather, for M from 1,024 to 16,384" src="https://raw.githubusercontent.com/ROCm/mori/main/docs/assets/fused-gemm-ar-vs-rccl.png" width="900">
  </picture>
</p>

<details>
<summary>Time per call (µs)</summary>

| M | GEMM + RCCL | MORI fused, bf16 wire | MORI fused, fp8 gather |
|---:|---:|---:|---:|
| 1,024 | 135.9 | 129.9 (1.05x) | 122.4 (1.11x) |
| 2,048 | 234.4 | 199.0 (1.18x) | 176.4 (1.33x) |
| 4,096 | 440.1 | 333.8 (1.32x) | 280.7 (1.57x) |
| 8,192 | 736.2 | 601.4 (1.22x) | 497.4 (1.48x) |
| 16,384 | 1454.1 | 1128.3 (1.29x) | 934.3 (1.56x) |

</details>

The other fused operators (GEMM + reduce-scatter, GEMM + all-to-all, GEMM + all-gather, all-gather +
GEMM and all-to-all + GEMM) are measured in the
[MORI-FUSED guide](https://rocm.github.io/mori/MORI-CCO-FUSED-OPS-GUIDE.html#performance-at-a-glance).

### MORI-IO

**NOTE:** This is the preview version of MORI-IO benchmark performance.

GPU Direct RDMA READ, pairwise, 128 consecutive transfers, 1 GPU, MI300X + Thor2:

```
+--------------------------------------------------------------------------------------------------------+
|                                            Initiator Rank 0                                            |
+-------------+-----------+----------------+---------------+---------------+--------------+--------------+
| MsgSize (B) | BatchSize | TotalSize (MB) | Max BW (GB/s) | Avg Bw (GB/s) | Min Lat (us) | Avg Lat (us) |
+-------------+-----------+----------------+---------------+---------------+--------------+--------------+
|      8      |    128    |      0.00      |      0.03     |      0.03     |    33.38     |    36.33     |
|      16     |    128    |      0.00      |      0.06     |      0.06     |    34.09     |    36.35     |
|      32     |    128    |      0.00      |      0.12     |      0.11     |    34.57     |    36.33     |
|      64     |    128    |      0.01      |      0.24     |      0.23     |    33.62     |    36.33     |
|     128     |    128    |      0.02      |      0.49     |      0.45     |    33.62     |    36.49     |
|     256     |    128    |      0.03      |      0.94     |      0.89     |    34.81     |    36.99     |
|     512     |    128    |      0.07      |      1.86     |      1.77     |    35.29     |    37.01     |
|     1024    |    128    |      0.13      |      3.84     |      3.53     |    34.09     |    37.09     |
|     2048    |    128    |      0.26      |      7.33     |      6.96     |    35.76     |    37.65     |
|     4096    |    128    |      0.52      |     12.94     |     12.46     |    40.53     |    42.09     |
|     8192    |    128    |      1.05      |     20.75     |     20.12     |    50.54     |    52.11     |
|    16384    |    128    |      2.10      |     29.03     |     28.33     |    72.24     |    74.02     |
|    32768    |    128    |      4.19      |     36.50     |     35.91     |    114.92    |    116.81    |
|    65536    |    128    |      8.39      |     41.74     |     41.39     |    200.99    |    202.70    |
|    131072   |    128    |     16.78      |     45.14     |     44.85     |    371.69    |    374.10    |
|    262144   |    128    |     33.55      |     46.93     |     46.76     |    715.02    |    717.56    |
|    524288   |    128    |     67.11      |     47.94     |     47.81     |   1399.99    |   1403.64    |
|   1048576   |    128    |     134.22     |     48.44     |     48.32     |   2770.90    |   2777.76    |
+-------------+-----------+----------------+---------------+---------------+--------------+--------------+
```

## Hardware Support Matrix

**GPU**

| | **MORI-EP** | **MORI-IO** | **MORI-SHMEM** | **MORI-CCO** |
|---|:---:|:---:|:---:|:---:|
| MI308X | ✅ | ✅ | ✅ | ✅ |
| MI300X | ✅ | ✅ | ✅ | ✅ |
| MI325X | ✅ | ✅ | ✅ | ✅ |
| MI355X | ✅ | ✅ | ✅ | ✅ |
| MI450X | 🚧 | 🚧 | 🚧 | 🚧 |

**NIC**

| | **MORI-EP** | **MORI-IO** | **MORI-SHMEM** | **MORI-CCO** |
|---|:---:|:---:|:---:|:---:|
| Pollara | ✅ | ✅ | ✅ | ✅ |
| CX7 | ✅ | ✅ | ✅ | ✅ |
| Thor2 | ✅ | ✅ | ✅ | ✅ |
| Volcano | 🚧 | 🚧 | 🚧 | 🚧 |

✅ Supported &emsp; 🚧 Under Development

<!-- mori-installation-start -->

## Installation

### Prerequisites

- ROCm >= 6.4 (hipcc needed at runtime for JIT kernel compilation, not at install time)
  - On RHEL/Rocky/AlmaLinux also install `gcc-c++`: that JIT needs the C++ standard headers, which ROCm's RPMs do not pull in. Without them every kernel compile fails with `Could not find standard C++ header 'cmath'`.
- System packages (required for `pip install`; not bundled in wheels). On Debian/Ubuntu install at least:
  - `libibverbs-dev`, `ibverbs-utils`
  See [docker/Dockerfile.dev](https://github.com/ROCm/mori/blob/main/docker/Dockerfile.dev) for the full apt list used in CI/dev images.
- Optional: `libopenmpi-dev`, `openmpi-bin` — only needed when building C++ examples (`BUILD_EXAMPLES=ON`) or enabling MPI bootstrap (`MORI_WITH_MPI=ON`)

Or build docker image with:
```bash
cd mori && docker build -t rocm/mori:dev -f docker/Dockerfile.dev .
```

**IBGDA NIC support** (optional, for GPU-direct RDMA — auto-detected, no manual configuration needed):

| NIC | User library |
|-----|-------------|
| AMD Pollara (AINIC) | `libionic.so` |
| Mellanox ConnectX | `libmlx5.so` (typically pre-installed) |
| Broadcom Thor2 | `libbnxt_re.so` |

> **Note**: IBGDA requires vendor-specific DV (Direct Verbs) libraries. Mellanox `libmlx5` is
> typically pre-installed with the kernel OFED stack. For Thor2 and Pollara, install the
> corresponding userspace library from your NIC vendor.

**Recommended NIC firmware/driver versions** (check with `mori check` or `tools/env_check.sh`):

| Vendor | Recommendation |
|--------|-----------------|
| AMD Pollara (AINIC) | `>= 1.117.5-a-45` (`1.117.1` major lacks IBGDA support); 1.117.5 builds after `a-45` can mishandle retransmitted RDMA READs, see [MORI-IO Known Issues](https://rocm.github.io/mori/MORI-IO-GUIDE.html#known-issues) |
| Broadcom (Thor2) | `237.1.137.x` / `235.2.86.x`; known bad: `231.x`, `232.x` |
| Mellanox (ConnectX, mlx5) | No known minimum; tested on `ConnectX-7` |

### Validate the environment

Before a cross-node run, check the fabric:

```bash
mori check <peer_ip>          # or: tools/env_check.sh <peer_ip>
```

Seven steps — kernel PCI P2PDMA support (`CONFIG_PCI_P2PDMA`, read from `/proc/kallsyms`; warns only), NIC firmware and driver, QoS/PFC, DCQCN, then intra-node,
inter-node bandwidth and latency meshes over every NIC pair, on host memory and
on GPU memory. Exits non-zero if any check failed, and reports the fabric
topology, which decides what can run on it.

This sends traffic that saturates the NICs for minutes, so it asks first; a script, which has
no terminal to answer on, passes `--yes` (`mori check <peer_ip> --yes`) or stops with exit
status 2. To check a host others are using, or to compare two hosts, use the
read-only checks (AINIC only; the peer needs ssh access and `python3`, not MoRI):

```bash
mori check --json             # this host (or: tools/env_check.sh --json). Prints JSON to a pipe; on a
                              # terminal, text, and the JSON to ./mori-check-<time>.json (-o FILE)
mori check <peer> --json      # both hosts compared, and which NICs reach each other (five 4 KB
                              # RDMA writes per NIC pair)
mori check a b --no-local --json   # two other hosts
mori check <peer> --json --traffic # also bandwidth, latency, atomics: loads the NICs, asks first
mori record <peer> -d 30s     # NIC counters of both hosts at once, summarized (asks first)
mori setup --dry-run          # what `mori setup` would write, what that changes, and to which
                              # NICs and ports; changes nothing
mori xgmi-netmon summary DIR  # XGMI bandwidth per GPU and link of a recording; --json
mori schema [COMMAND]         # options, output fields and errors as JSON, for agents
mori skills install           # copy the agent skills (mori-check, ...) to .claude/skills
```

### Install

MoRI can be installed in three ways: from PyPI (stable), nightly pre-built wheels (latest dev), or from source.

#### From PyPI (stable release)

```bash
pip install amd_mori
```

#### Nightly (pre-built, tested daily)

```bash
pip install --pre amd-mori-nightly
```

> **Deprecated**: the GitHub Pages nightly index
> (`https://rocm.github.io/mori/nightly/`) is being retired. Please install
> nightly builds from PyPI (`amd-mori-nightly`) as shown above.

> **Note**: `amd-mori` and `amd-mori-nightly` both provide the `mori` Python module.
> Do not install both at the same time — uninstall one before installing the other.

#### From source

```bash
git clone --recursive https://github.com/ROCm/mori.git
cd mori
pip install .
```

For a venv build, add `--no-build-isolation` — and install the build
dependencies first, because that flag is exactly what stops pip from reading
them out of `pyproject.toml`:

```bash
pip install -r requirements-build.txt
pip install . --no-build-isolation
```

Skipping the first line leaves the build without Cython, and it only *warns*
before dropping the `mori.cco.cco` extension, taking the flydsl EP backend with
it — on an install that otherwise reports success. `python
tools/verify_install.py` checks for exactly that.

No hipcc needed at install time — host code compiles with a standard
C++ compiler. GPU kernels are JIT-compiled on first use and cached to
`~/.mori/jit/`. If a GPU is detected during install, kernel precompilation
starts automatically in the background.

To manually precompile all kernels (e.g. in a Docker image build):
```bash
MORI_PRECOMPILE=1 python -c "import mori"
```

### Verify installation

```bash
python -c "import mori; print(mori.__version__)"
```

## Testing

### Test MORI-EP (dispatch / combine)

#### EPv2 (MORI-CCO)

```bash
cd /path/to/mori
export PYTHONPATH=/path/to/mori:$PYTHONPATH
python -c "import mori; print(mori.__file__)"

# Test correctness (8 GPUs, gfx942 or gfx950: on gfx125x the default HIP backend
# rejects some of the cases these run, such as scatter combine and StdMoE)
pytest tests/python/ops/dispatch_combine_v2/test_dispatch_combine_v2_intranode.py -q
torchrun --standalone --nproc_per_node=8 tests/python/ops/dispatch_combine_v2/test_ep_backend_parity.py

# Benchmark performance
torchrun --standalone --nproc_per_node=8 tests/python/ops/dispatch_combine_v2/bench_ep.py
```

Two-node runs and their restrictions: see the [EP Guide](https://rocm.github.io/mori/MORI-EP-GUIDE.html#epv2-restrictions).

#### EPv1 (MORI-SHMEM)

```bash
cd /path/to/mori
export PYTHONPATH=/path/to/mori:$PYTHONPATH
python -c "import mori; print(mori.__file__)"

# Test correctness (8 GPUs)
pytest tests/python/ops/test_dispatch_combine_intranode.py -q
pytest tests/python/ops/test_dispatch_combine_async_ll.py -q
pytest tests/python/ops/test_dispatch_combine_internode_v1.py -q

# Benchmark performance
python tests/python/ops/bench_dispatch_combine.py
```

### Test MORI-IO

```bash
cd /path/to/mori
export PYTHONPATH=/path/to/mori:$PYTHONPATH

# Correctness tests
pytest tests/python/io/

# Benchmark performance (two nodes). The runner defaults to the native C++
# benchmark (tests/cpp/io/bench_engine); pass --engine python for the torchrun path.
tools/run_internode_io_benchmark.sh --rank 0 --master-addr "<master_ip>" --ifname ens14np0 \
  -- --op write --enable-batch-transfer --enable-sess --buffer-size 32768 --transfer-batch-size 128
# (run the same command on the second node with --rank 1)
```

See the [MORI-IO benchmark guide](https://rocm.github.io/mori/MORI-IO-BENCHMARK.html) for both engines and tuning.

## Contribution Guide

Welcome to MORI! We appreciate your interest in contributing. Whether you're fixing bugs, adding features, improving documentation, or sharing feedback, your contributions help make MORI better for everyone.

### Code Quality

MORI uses pre-commit hooks to maintain code quality. After cloning the repository:

```bash
pip install pre-commit
cd /path/to/mori
pre-commit install

# Run on all files (first time)
pre-commit run --all-files
```

Pre-commit automatically checks code formatting, linting, license headers, and other quality checks on commit. To skip checks when necessary: `git commit --no-verify`

### Code Review

Every pull request is reviewed by Claude first and by a maintainer second. Please settle Claude's findings before you ask a maintainer to look.

1. **Claude reviews the PR.** For a PR from a branch of this repository, the review starts by itself when the PR is opened or marked ready for review. Draft PRs are not reviewed. For a PR from a fork, a maintainer starts the review with a `/claude-review` comment after a first look.
2. **Read what it posts.** Findings arrive as inline comments on the lines concerned. They come from two passes, one that knows MORI's contracts and a general code review; a finding the general pass could not confirm says so. Each finding starts with its level: **important** should be fixed before merging, because the change adds the problem or makes it worse; **nit** is worth fixing, but not blocking; **pre-existing** is a real bug that the PR did not introduce. One comment at the top of the PR summarizes the change, lists the risks and where to look first, and suggests how much human review the PR needs; the PR gets the matching `review-effort-low`, `-medium` or `-high` label.
3. **Resolve every finding.** Either push a fix, or reply in the thread to say why the finding does not apply, and then resolve the thread. Claude reads the code without building or running it and can be wrong, so a reasoned reply is a fine answer.
4. **Ask for a re-review after you push.** A push alone does not start one. Comment `/claude-review` on the PR (this needs write access; from a fork, ask a maintainer). The re-review closes the threads you fixed and reports only what is new.
5. **Request a maintainer's review** once no finding is left open. Claude's review is advisory: a maintainer still approves the PR.
