MORI Documentation
==================

**MORI** (**Mo**\dular **R**\DMA **I**\nterface) is a bottom-up, modular, and composable framework for building high-performance communication applications with a strong focus on RDMA + GPU integration.

New to MORI? :doc:`Install it <installation>`, then work through the :doc:`quickstart`.

.. image:: mori_arch_20260422_v1.jpg
   :alt: MORI architecture

.. toctree::
   :hidden:
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :hidden:
   :caption: MORI-EP

   User guide <MORI-EP-GUIDE>
   Choosing an API and backend <ep_backends>
   Benchmark <MORI-EP-BENCHMARK>
   V1 vs V2 inter-node performance <EPv2_PERF>
   RDMA bandwidth in the kernels <rdma_bandwidth_utilization>

.. toctree::
   :hidden:
   :caption: MORI-FUSED

   Overview <MORI-CCO-FUSED-OPS-GUIDE>
   GEMM + all-reduce <fused-gemm-ar>
   GEMM + reduce-scatter <fused-gemm-rs>
   GEMM + all-to-all <fused-gemm-a2a>
   GEMM + all-gather <fused-gemm-ag>
   All-gather + GEMM <fused-ag-gemm>
   All-to-all + GEMM <fused-a2a-gemm>
   Dispatch + MoE + combine <fused-mega-moe>
   Attaching your own GEMM <fused-hooks>
   Tests and benchmarks <fused-tests-and-benchmarks>

.. toctree::
   :hidden:
   :caption: MORI-SHMEM

   SHMEM guide <MORI-SHMEM-GUIDE>

.. toctree::
   :hidden:
   :caption: MORI-CCO

   CCO guide <MORI-CCO-GUIDE>
   Device API for FlyDSL and Triton <cco-device-api>
   Examples <cco-examples>
   Benchmarks <cco-benchmarks>

.. toctree::
   :hidden:
   :caption: MORI-IO

   IO guide <MORI-IO-GUIDE>
   FABRIC prefill-to-decode counters <MORI-IO-PD-CAPTURE>
   Benchmark <MORI-IO-BENCHMARK>

.. toctree::
   :hidden:
   :caption: MORI-UMBP

   Overview <umbp-overview>
   Configuration and environment variables <umbp-configuration>
   Pure-SSD mode and multi-drive tiers <umbp-pure-ssd-mode>
   NUMA placement for a DRAM tier <umbp-numa-tier-placement>
   UALink fabric <umbp-ualink-fabric>
   Native L1 cross-tray sharing <umbp/native-l1-cross-tray>
   Multipart FABRIC DRAM pools <umbp/multipart-fabric-dram>
   L1 writeback reservations <umbp/l1-writeback-reservations>
   L1 peer copies with batched SDMA <umbp/l1-sdma-copy>
   Pool rules: per-pool management policy <umbp-pool-rules>
   Tuning pool rules <umbp-pool-rules-tuning>
   KV indexer export <umbp-kv-indexer-export>
   Monitoring <umbp-monitoring>
   KV traffic capture and replay <umbp-kv-flow-replay>
   PD disaggregation benchmark <MORI-UMBP-PD-BENCHMARK>
   Tier-management benchmark <UMBP-TIER-MANAGEMENT-BENCHMARK>
   Simulation <umbp-simulation>
   Calibration <umbp-calibration>

.. toctree::
   :hidden:
   :caption: Tools

   MORI-VIZ kernel profiler <PROFILER>

.. toctree::
   :hidden:
   :caption: API Reference

   Communication APIs <api/communication>
   Profiler API <api/profiler>
   UMBP master client <api/umbp>

.. toctree::
   :hidden:
   :caption: Developer Guides

   JIT compilation framework <MORI_JIT_ARCHITECTURE>
   JIT v2 (in Chinese) <MORI_JIT_V2_DESIGN>

Components
----------

.. list-table::
   :header-rows: 1
   :widths: 15 45 40

   * - Component
     - What it is
     - Start here
   * - **MORI-EP**
     - Intra and inter-node dispatch/combine kernels for MoE Expert Parallelism
     - :doc:`MORI-EP-GUIDE` (EPv1 on MORI-SHMEM, EPv2 on MORI-CCO, and how to choose), then :doc:`ep_backends`
   * - **MORI-FUSED**
     - GEMMs fused with the all-reduce, reduce-scatter, all-to-all or all-gather next to them, and an EP MoE layer with its dispatch and combine in one launch, overlapping the transfer with the GEMM over the SDMA copy engines; built on MORI-CCO
     - :doc:`MORI-CCO-FUSED-OPS-GUIDE`
   * - **MORI-SHMEM**
     - OpenSHMEM-style symmetric memory APIs for GPU memory and RDMA
     - :doc:`MORI-SHMEM-GUIDE`
   * - **MORI-CCO**
     - Next-Generation Collective Communication Object for GPUs: symmetric memory, natively designed for compute-communication fusion (LSA / GDA / SDMA)
     - :doc:`MORI-CCO-GUIDE`
   * - **MORI-IO**
     - Point-to-point communication library for KVCache transfer via RDMA/XGMI
     - :doc:`MORI-IO-GUIDE`
   * - **MORI-UMBP**
     - Unified memory and bandwidth pool with tiered storage and distributed KV access
     - :doc:`umbp-overview`
   * - **MORI-VIZ**
     - Warp-level kernel profiler with Perfetto integration
     - :doc:`PROFILER`

Supported Hardware
------------------

**GPUs:** MI308X, MI300X, MI325X, MI355X

**NICs:** AMD Pollara (AINIC), Mellanox ConnectX-7, Broadcom Thor2 (Volcano under development)

Documentation versions
----------------------

The page title identifies an exact release tag or a development source commit.
Development documentation can describe features that are not in the latest
stable package. Check the `release notes <https://github.com/ROCm/mori/releases>`_
and the backend restrictions before choosing a deployment configuration.

Quick Links
-----------

* **GitHub**: https://github.com/ROCm/mori
* **Issues**: https://github.com/ROCm/mori/issues

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
