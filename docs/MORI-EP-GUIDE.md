# MORI-EP User Guide

MORI-EP provides high-performance MoE (Mixture of Experts) dispatch and combine kernels for Expert Parallelism. It supports both intra-node (XGMI) and inter-node (RDMA) communication, delivering state-of-the-art bandwidth for token routing in models like DeepSeek V3.

MORI-EP has two generations, EPv1 and EPv2. [Section 1](#1-choosing-a-generation) helps you choose one. [Section 2](#2-epv2) covers EPv2; its package guide is [here](https://github.com/ROCm/mori/blob/main/python/mori/ops/dispatch_combine_v2/README.md). **Sections 3–14 describe EPv1** (`mori.ops`, built on MORI-SHMEM).

## Table of Contents

- [Quick Reference](#quick-reference)
  - [EPv2 quick start (8 GPUs, one node)](#epv2-quick-start-8-gpus-one-node)
  - [EPv1 quick start](#epv1-quick-start)
- [1. Choosing a Generation](#1-choosing-a-generation)
- [2. EPv2](#2-epv2)
  - [EPv2 paths](#epv2-paths)
  - [EPv2 restrictions](#epv2-restrictions)
  - [Validation before tuning](#validation-before-tuning)
- [3. Kernel Types](#3-kernel-types)
- [4. Configuration](#4-configuration)
- [5. Operator API](#5-operator-api)
  - [dispatch()](#dispatch)
  - [combine()](#combine)
  - [Split dispatch/combine (send + recv)](#split-dispatchcombine-send--recv)
  - [reset()](#reset)
  - [get_dispatch_src_token_pos()](#get_dispatch_src_token_pos)
  - [get_registered_combine_input_buffer()](#get_registered_combine_input_buffer)
- [6. Standard MoE Compatibility (DeepEP)](#6-standard-moe-compatibility-deepep)
- [7. Initialization](#7-initialization)
- [8. Launch Configuration](#8-launch-configuration)
- [9. Complete Example](#9-complete-example)
- [10. Environment Variables](#10-environment-variables)
- [11. Benchmarking](#11-benchmarking)
- [12. Tuning](#12-tuning)
- [13. Profiling with MORI-VIZ](#13-profiling-with-mori-viz)
- [14. Framework Integration](#14-framework-integration)
- [15. Build Options](#15-build-options)
- [16. Source Files](#16-source-files)

## Quick Reference

### EPv2 quick start (8 GPUs, one node)

```python
from mori.cco import Communicator
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp

# Rank 0 creates the unique id; broadcast it out-of-band (torch.distributed, MPI)
uid = Communicator.get_unique_id() if rank == 0 else None
uid = broadcast(uid)

with Communicator.init(world_size, rank, uid, per_rank_vmm=per_rank_bytes) as comm:
    config = EpDispatchCombineConfig(
        rank=rank,
        world_size=world_size,
        hidden_dim=7168,
        max_num_inp_token_per_rank=4096,
        num_experts_per_rank=32,
        num_experts_per_token=8,
        data_type=torch.bfloat16,
        kernel_backend="hip",   # or "flydsl"; the default is HIP on gfx125x, FlyDSL elsewhere
    )
    op = EpDispatchCombineOp(config, comm)
    recv_x, recv_w, recv_s, recv_i, total_recv, routing = op.dispatch(
        input, weights, scales, indices, return_routing=True)
    # ... run expert computation on recv_x ...
    # No weights: passing them asks for the weight fold, which is for training
    # backward and costs more than the token payload on gfx1250.
    out, _ = op.combine(expert_output, routing=routing)
```

For the full configuration, see the [EPv2 package guide](https://github.com/ROCm/mori/blob/main/python/mori/ops/dispatch_combine_v2/README.md).

### EPv1 quick start

```python
import mori

# 1. Initialize shmem (required before any EP operations)
mori.shmem.shmem_torch_process_group_init("default")

# 2. Configure
config = mori.ops.EpDispatchCombineConfig(
    data_type=torch.bfloat16,
    rank=rank,
    world_size=world_size,
    hidden_dim=7168,
    scale_dim=0,
    scale_type_size=torch.tensor([], dtype=torch.float8_e4m3fnuz).element_size(),
    max_token_type_size=torch.tensor([], dtype=torch.float32).element_size(),
    max_num_inp_token_per_rank=4096,
    num_experts_per_rank=32,
    num_experts_per_token=8,
    kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
)

# 3. Create operator and run
op = mori.ops.EpDispatchCombineOp(config)
dispatch_output, dispatch_weights, dispatch_scales, dispatch_indices, recv_num_token = \
    op.dispatch(input, weights, scales, indices)
# ... run expert computation on dispatched tokens ...
combine_output, combine_weights = op.combine(expert_output, dispatch_weights, indices)
op.reset()
```

**Imports:**

| What | Import |
|------|--------|
| Config | `from mori.ops import EpDispatchCombineConfig` |
| Operator | `from mori.ops import EpDispatchCombineOp` |
| Kernel types | `from mori.ops import EpDispatchCombineKernelType` |
| Shmem init | `import mori.shmem` |

---

## 1. Choosing a Generation

| | EPv1 | EPv2 |
|---|---|---|
| Built on | MORI-SHMEM (process-global init) | MORI-CCO (explicit `Communicator`) |
| Import | `mori.ops` | `mori.ops.dispatch_combine_v2` |
| Kernel selection | `EpDispatchCombineKernelType` (`IntraNode`, `InterNode`, `InterNodeV1`, ...) | `config.kernel_backend`: `"flydsl"` or `"hip"` (default: HIP on gfx125x, FlyDSL elsewhere). Internode is selected by `gpu_per_node < world_size` |
| Intra-node | Yes | Yes |
| Inter-node | Yes | HIP backend only, preview |
| GPUs | gfx942, gfx950 | gfx942, gfx950, **gfx1250** |
| Design target | Node-scale and multi-node EP | Native design for gfx1250 and rack-scale EP |

**Which one to use:**

- **gfx1250: use EPv2.** gfx1250 supports EPv2 only: EPv1 runs on wave64 GPUs and refuses to start on a wave32 one.
- **gfx942 / gfx950 in production: keep the API you have tested.** EPv1 has the full set of inter-node kernels and tuning tables. Move to EPv2 only after you evaluate it.
- **New work for rack-scale or gfx1250: start with EPv2.**

The EPv1 and EPv2 paths use different configuration objects and different initialization. EPv1 needs SHMEM initialization ([Section 7](#7-initialization)). EPv2 needs an explicit CCO communicator ([CCO Guide](MORI-CCO-GUIDE.md)). EPv2 does not use the process-global SHMEM bootstrap.

This guide describes the development source. Not all paths are in every published wheel. Check the installed release and its [release notes](https://github.com/ROCm/mori/releases).

---

## 2. EPv2

EPv2 (`mori.ops.dispatch_combine_v2`) is built on MORI-CCO. This section lists its paths, its restrictions and the checks to run before tuning. The [EPv2 package guide](https://github.com/ROCm/mori/blob/main/python/mori/ops/dispatch_combine_v2/README.md) is the full reference, and the [Quick Reference](#epv2-quick-start-8-gpus-one-node) has a minimal example.

### EPv2 paths

| Path | Selection | Topology | Scope and restrictions |
|---|---|---|---|
| EPv2, FlyDSL | `kernel_backend="flydsl"` | Intra-node only | Gather/scatter combine, quantization, standard-MoE conversion and routing replay, subject to the dtype and architecture restrictions below. |
| EPv2, HIP | `kernel_backend="hip"` | Intra-node | Gather combine in BF16/FP32. With a `quant_type`, a scatter combine of quantized rows, always with `combine_mode="scatter"` and a BF16 combine: on gfx942 and gfx950, `fp8_blockwise_1x32` and `fp8_blockwise_1x128` (gfx950 adds `fp4_blockwise_1x32` and `fp4_blockwise_1x128`) with a `hidden_dim` that is a multiple of 128; on gfx125x, a push combine with `fp8_blockwise_1x32` or FP4 quantization and a `hidden_dim` that is a multiple of 1024. On gfx942/gfx950, also the `max_total_recv_tokens` cap (token dropping), routing replay, and an unquantized BF16/FP32 scatter combine. On gfx1250, a BF16 combine without quantization can also push for the shapes in its push table, picked per call (`MORI_EP_BF16_PUSH=0` turns this off). Dispatch can carry already-quantized FP8/FP4 payloads. On gfx942/gfx950, `local_expert_count()` and BF16 standard-MoE conversion too. Does not need FlyDSL. |
| EPv2, HIP internode (preview) | HIP backend with `gpu_per_node < world_size` | Multiple physical nodes over CCO/GDA | BF16/FP32/FP8 dispatch, plus packed FP4 dispatch with a BF16 or FP32 combine (not with `async_ll`). No FP4 combine, quantization, standard-MoE conversion or scatter combine. The node grouping of the communicator must match the config. |
| EPv2, HIP v2_sdma | `v2_sdma=True` (HIP backend) | Intra-node, gfx942/gfx950 | Every byte between ranks moved by the SDMA copy engines, into the same recv views as the HIP intranode path. Gather combine in BF16/FP32, no quantization or standard-MoE conversion; routing replay of the last dispatch. Needs `MORI_ENABLE_SDMA=1` (process-wide). Pass `max_num_inp_token_across_ranks`, the same on every rank. |

Select the backend with `config.kernel_backend` or `MORI_V2_KERNEL_BACKEND`. The default is the HIP backend on gfx125x and the FlyDSL backend elsewhere. Importing the package does not load a backend. Construction loads the selected one.

### EPv2 restrictions

- FP4 conversion kernels need gfx950 or gfx1250. gfx942 has no conversion intrinsics. The two targets use different instructions (gfx950: the `cvt_scalef32_pk_*_fp4` pair-at-a-time family; gfx1250: pack-of-8). This is a per-target port, not one shared path.
- FP8 format depends on the target: OCP E4M3 on gfx950, E4M3FNUZ on gfx942.
- On the internode path, `quant_type` must be `"none"`, because the internode combine is unquantized. The config rejects anything else when `world_size > gpu_per_node`, for any backend. HIP is the only backend with an internode path today.
- `gpu_per_node` sets the physical node grouping. One host cannot emulate the two-node internode test by changing `world_size` alone.
- For internode, `internode_kernel` is `"v2"`, `"v2_ll"` or `"auto"`. `"auto"` chooses by the token count of the current call, not by the buffer capacity.

### Validation before tuning

Run the allocated-node checks in the [Quickstart](quickstart.rst) before you measure performance. The source package also has:

- `tests/python/ops/dispatch_combine_v2/test_ep_backend_parity.py`: compare HIP and FlyDSL on the same inputs.
- `tests/python/ops/dispatch_combine_v2/test_graph_capture.py`: graph replay.
- `tests/python/ops/dispatch_combine_v2/test_dispatch_combine_v2_internode.py`: real two-node correctness, benchmark, tuning and stress runs.
- `tests/python/ops/dispatch_combine_v2/bench_ep.py`: benchmark points with an identity-expert correctness check by default (not for the gfx942/gfx950 scatter combines, which `test_op.py` checks).

Record the MORI and FlyDSL revisions, backend, GPU, NIC, transport, dtype, quantization mode, shape and graph mode with your results. A successful intranode benchmark does not validate an internode configuration.

---

## 3. Kernel Types

MORI-EP provides six kernel types optimized for different network topologies and latency requirements:

| Kernel Type | Value | Topology | Transport | Use Case |
|-------------|-------|----------|-----------|----------|
| `IntraNode` | 0 | Single node | XGMI (P2P) | EP within a node (e.g., EP8 on 8-GPU node) |
| `InterNode` | 1 | Multi-node | XGMI + RDMA | EP across nodes, baseline inter-node kernel |
| `InterNodeV1` | 2 | Multi-node | XGMI + RDMA | Optimized inter-node with higher bandwidth |
| `InterNodeV1LL` | 3 | Multi-node | XGMI + RDMA | Low-latency variant of InterNodeV1 |
| `AsyncLL` | 4 | Multi-node | XGMI + RDMA | Async low-latency with pipelined transfers |
| `IntraNodeLL` | 5 | Single node | XGMI (P2P) | Low-latency `IntraNode` variant for small token counts |

**How to choose:**

```
Is EP within a single node?
├─ Yes → IntraNode
└─ No (multi-node EP)
   ├─ Throughput priority (large batches) → InterNodeV1
   ├─ Latency priority (small batches)   → InterNodeV1LL or AsyncLL
   └─ Baseline / debugging              → InterNode
```

**Kernel naming in benchmarks:**

| Benchmark Name | Kernel Type | World Size | Notes |
|----------------|-------------|------------|-------|
| EP8 | IntraNode | 8 | Single node, 8 GPUs |
| EP16-V0 | InterNode | 16 | 2 nodes, baseline |
| EP16-V1 | InterNodeV1 | 16 | 2 nodes, optimized |
| EP32-V1-LL | InterNodeV1LL | 32 | 4 nodes, low-latency |

---

## 4. Configuration

### EpDispatchCombineConfig

All configuration is specified through the `EpDispatchCombineConfig` dataclass:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `data_type` | `torch.dtype` | *(required)* | Token data type (`torch.bfloat16`, `torch.float8_e4m3fnuz`, etc.) |
| `rank` | `int` | *(required)* | Current process rank |
| `world_size` | `int` | *(required)* | Total number of EP ranks |
| `hidden_dim` | `int` | *(required)* | Hidden dimension of token embeddings |
| `scale_dim` | `int` | *(required)* | Scale dimension for quantization (0 if no quantization scales) |
| `scale_type_size` | `int` | *(required)* | Element size of scale data type in bytes |
| `max_token_type_size` | `int` | *(required)* | Element size of the max token data type in bytes (typically `float32`) |
| `max_num_inp_token_per_rank` | `int` | *(required)* | Maximum number of input tokens per rank |
| `num_experts_per_rank` | `int` | *(required)* | Number of experts hosted on each rank |
| `num_experts_per_token` | `int` | *(required)* | Top-K: number of experts selected per token |
| `warp_num_per_block` | `int` | `8` | Warps per GPU thread block |
| `block_num` | `int` | `80` | Number of GPU thread blocks |
| `use_external_inp_buf` | `bool` | `True` | Use external input buffer for combine (vs. zero-copy registered buffer) |
| `kernel_type` | `EpDispatchCombineKernelType` | `IntraNode` | Kernel type selection |
| `gpu_per_node` | `int` | `8` | GPUs per node (for inter-node rank mapping) |
| `rdma_block_num` | `int` | `0` | Thread blocks dedicated to RDMA transfers (inter-node only) |
| `num_qp_per_pe` | `int` | `1` | RDMA queue pairs per PE |

**DeepSeek V3 example** (256 experts, top-8, 8 GPUs):

```python
config = mori.ops.EpDispatchCombineConfig(
    data_type=torch.bfloat16,
    rank=rank,
    world_size=8,
    hidden_dim=7168,           # DeepSeek V3 hidden dim
    scale_dim=0,               # No quantization scales
    scale_type_size=torch.tensor([], dtype=torch.float8_e4m3fnuz).element_size(),
    max_token_type_size=torch.tensor([], dtype=torch.float32).element_size(),
    max_num_inp_token_per_rank=4096,
    num_experts_per_rank=32,   # 256 experts / 8 GPUs
    num_experts_per_token=8,   # Top-8 routing
    kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
)
```

**Inter-node example** (16 GPUs across 2 nodes):

```python
config = mori.ops.EpDispatchCombineConfig(
    data_type=torch.bfloat16,
    rank=rank,
    world_size=16,
    hidden_dim=7168,
    scale_dim=0,
    scale_type_size=torch.tensor([], dtype=torch.float8_e4m3fnuz).element_size(),
    max_token_type_size=torch.tensor([], dtype=torch.float32).element_size(),
    max_num_inp_token_per_rank=4096,
    num_experts_per_rank=16,   # 256 experts / 16 GPUs
    num_experts_per_token=8,
    kernel_type=mori.ops.EpDispatchCombineKernelType.InterNodeV1,
    gpu_per_node=8,
    rdma_block_num=64,         # Blocks dedicated to RDMA
    block_num=96,              # Total blocks
    warp_num_per_block=8,
)
```

---

## 5. Operator API

### EpDispatchCombineOp

Create the operator with a config:

```python
op = mori.ops.EpDispatchCombineOp(config)
```

### dispatch()

Route input tokens to their assigned expert ranks.

```python
dispatch_output, dispatch_weights, dispatch_scales, dispatch_indices, recv_num_token = \
    op.dispatch(input, weights, scales, indices,
                block_num=-1, rdma_block_num=-1, warp_per_block=-1)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | `torch.Tensor` | Input tokens `[num_tokens, hidden_dim]` |
| `weights` | `torch.Tensor` | Expert weights `[num_tokens, num_experts_per_token]` |
| `scales` | `torch.Tensor` | Quantization scales `[num_tokens, scale_dim]` (pass empty tensor if `scale_dim=0`) |
| `indices` | `torch.Tensor` | Top-K expert indices `[num_tokens, num_experts_per_token]`, dtype `int32` |
| `block_num` | `int` | Override `config.block_num` if > 0 |
| `rdma_block_num` | `int` | Override `config.rdma_block_num` if > 0 |
| `warp_per_block` | `int` | Override `config.warp_num_per_block` if > 0 |

**Returns:** Tuple of 5 tensors:
- `dispatch_output` — Received tokens for this rank's experts `[recv_tokens, hidden_dim]`
- `dispatch_weights` — Corresponding weights `[recv_tokens, num_experts_per_token]`
- `dispatch_scales` — Corresponding scales `[recv_tokens, scale_dim]`
- `dispatch_indices` — Corresponding expert indices `[recv_tokens, num_experts_per_token]`
- `recv_num_token` — Number of tokens received (1-element tensor)

### combine()

Collect expert outputs and route them back to their original ranks.

```python
combine_output, combine_weights = op.combine(
    input, weights, indices,
    block_num=-1, rdma_block_num=-1, warp_per_block=-1,
    use_external_inp_buf=-1, call_reset=False)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | `torch.Tensor` | Expert output tokens |
| `weights` | `torch.Tensor` | The weights `dispatch()` returned for the received tokens, or `None` |
| `indices` | `torch.Tensor` | Top-K expert indices (same as dispatch) |
| `use_external_inp_buf` | `int` | Override `config.use_external_inp_buf`: 0=zero-copy, 1=external buffer |
| `call_reset` | `bool` | Call `reset()` automatically after combine |

**Returns:** Tuple of 2 tensors:
- `combine_output` — Reconstructed tokens at original positions `[num_tokens, hidden_dim]`
- `combine_weights` — Reconstructed weights `[num_tokens, num_experts_per_token]`

### Split dispatch/combine (send + recv)

For overlapping communication with computation, dispatch and combine can be split into separate send and receive phases:

```python
# Dispatch: send phase returns the same 5 values as dispatch()
dispatch_output, dispatch_weights, dispatch_scales, dispatch_indices, recv_num_token = \
    op.dispatch_send(input, weights, scales, indices)
# Receive phase (completes the receive-side processing, returns None)
op.dispatch_recv()

# Combine: send phase returns the same 2 values as combine()
combine_output, combine_weights = op.combine_send(expert_output, weights, indices)
# Receive phase (completes the receive-side processing, returns None)
op.combine_recv()
```

> **Note:** `dispatch_send()` delegates to `dispatch()` internally. `dispatch_recv()` and `combine_recv()` perform receive-side processing and return `None`.

### reset()

Reset internal state. Must be called between iterations (unless `call_reset=True` was passed to `combine()`).

```python
op.reset()
```

### get_dispatch_src_token_pos()

Get the source position of each dispatched token (for correctness verification).

```python
torch.cuda.synchronize()
src_token_pos = op.get_dispatch_src_token_pos()
# Encoding: src_token_pos[i] = src_rank * (world_size * max_num_inp_token_per_rank) + src_token_id
# Use op.decode_send_flat_idx(pos) -> (src_rank, src_token_id) to decode safely.
```

### get_registered_combine_input_buffer()

Get the pre-registered combine input buffer for zero-copy mode (`use_external_inp_buf=False`).

```python
combine_buf = op.get_registered_combine_input_buffer(dtype)
combine_buf[:recv_num_token, :].copy_(expert_output[:recv_num_token, :])
```

---

## 6. Standard MoE Compatibility (DeepEP)

MORI-EP provides DeepEP-compatible APIs for frameworks that use standard 3D MoE tensor layouts. These require building with `ENABLE_STANDARD_MOE_ADAPT=ON`:

```bash
ENABLE_STANDARD_MOE_ADAPT=ON pip install -e .
```

### dispatch_standard_moe()

Combined dispatch + format conversion in a single launch:

```python
result = op.dispatch_standard_moe(input, weights, scales, indices)
```

### combine_standard_moe()

Combined combine with standard MoE input format:

```python
output = op.combine_standard_moe(input, weights, indices, call_reset=False)
```

### convert_dispatch_output()

Convert MORI's 2D dispatch output to standard 3D MoE layout:

```python
packed_recv_x, packed_recv_count, packed_recv_src_info, packed_recv_layout_range = \
    op.convert_dispatch_output(dispatch_out_x, dispatch_out_topk_idx)
```

### convert_combine_input()

Prepare standard MoE inputs for MORI combine:

```python
converted = op.convert_combine_input(packed_recv_x, packed_recv_src_info, packed_recv_layout_range)
```

> **Note:** If these methods raise `RuntimeError`, rebuild MORI with `ENABLE_STANDARD_MOE_ADAPT=ON`.

---

## 7. Initialization

MORI-EP requires symmetric memory (shmem) initialization before creating any `EpDispatchCombineOp`. There are two initialization methods:

### Method 1: PyTorch Process Group (Recommended)

```python
import os
import torch
import torch.distributed as dist
import mori

os.environ["MORI_SHMEM_HEAP_SIZE"] = "6G"

# Initialize PyTorch distributed
torch.cuda.set_device(rank)
dist.init_process_group(backend="cpu:gloo,cuda:nccl", rank=rank, world_size=world_size)

# Register process group and initialize shmem
world_group = dist.group.WORLD
torch._C._distributed_c10d._register_process_group("default", world_group)
mori.shmem.shmem_torch_process_group_init("default")

# ... use MORI-EP ...

# Cleanup
mori.shmem.shmem_finalize()
dist.destroy_process_group()
```

### Method 2: Unique ID (No PyTorch Distributed)

```python
import mori

# Rank 0 generates unique ID and broadcasts to all ranks
if rank == 0:
    unique_id = mori.shmem.shmem_get_unique_id()
    # broadcast unique_id to all ranks (e.g., via MPI, TCP, file)

# All ranks initialize with the unique ID
mori.shmem.shmem_init_attr(
    mori.shmem.MORI_SHMEM_INIT_WITH_UNIQUEID,
    rank, world_size, unique_id
)
```

---

## 8. Launch Configuration

### Manual Mode (Default)

Launch parameters are taken from `EpDispatchCombineConfig` defaults or per-call overrides:

```python
# No launch arguments: the config's block_num=80 and warp_num_per_block=8, except
# IntraNode, which has per-kernel defaults (dispatch: 256x16)
op.dispatch(input, weights, scales, indices)

# Override per call
op.dispatch(input, weights, scales, indices, block_num=128, warp_per_block=16)
```

### Auto Mode

Set `MORI_EP_LAUNCH_CONFIG_MODE=AUTO` to use pre-tuned launch parameters:

```bash
export MORI_EP_LAUNCH_CONFIG_MODE=AUTO
```

Auto mode uses the tuned launch rules shipped for the GPU, kernel type and world
size where there are some, and otherwise falls back by kernel type:

| Kernel Type | block_num | rdma_block_num | warp_per_block |
|-------------|-----------|----------------|----------------|
| InterNodeV1 | 96 | 64 | 8 |
| InterNodeV1LL | 256 | 128 | 8 |
| All others | 128 | 0 | 16 |

When auto mode is active, per-call `block_num`/`rdma_block_num`/`warp_per_block` arguments are ignored.

---

## 9. Complete Example

```python
import os
import time
import torch
import torch.distributed as dist
import mori

os.environ["MORI_SHMEM_HEAP_SIZE"] = "4G"

def run_ep(rank, world_size):
    # Setup
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        rank=rank, world_size=world_size,
        device_id=device,
    )
    world_group = dist.group.WORLD
    torch._C._distributed_c10d._register_process_group("default", world_group)
    mori.shmem.shmem_torch_process_group_init("default")

    # Configuration
    config = mori.ops.EpDispatchCombineConfig(
        data_type=torch.bfloat16,
        rank=rank,
        world_size=world_size,
        hidden_dim=7168,
        scale_dim=0,
        scale_type_size=torch.tensor([], dtype=torch.float8_e4m3fnuz).element_size(),
        max_token_type_size=torch.tensor([], dtype=torch.float32).element_size(),
        max_num_inp_token_per_rank=4096,
        num_experts_per_rank=32,
        num_experts_per_token=8,
        use_external_inp_buf=False,
    )

    op = mori.ops.EpDispatchCombineOp(config)

    # Generate test data
    num_tokens = 128
    input_data = torch.randn(num_tokens, config.hidden_dim,
                             dtype=torch.bfloat16, device=device)
    weights = torch.rand(num_tokens, config.num_experts_per_token,
                         dtype=torch.float32, device=device)
    scales = torch.empty(num_tokens, 0, dtype=torch.float8_e4m3fnuz, device=device)

    # Random top-K expert selection
    indices = torch.stack([
        torch.randperm(config.num_experts_per_rank * world_size, device=device)
        [:config.num_experts_per_token]
        for _ in range(num_tokens)
    ]).to(torch.int32)

    # Dispatch tokens to experts
    dispatch_out, dispatch_w, dispatch_s, dispatch_idx, recv_count = \
        op.dispatch(input_data, weights, scales, indices,
                    block_num=80, warp_per_block=16)
    torch.cuda.synchronize()

    total_recv = recv_count[0].item()
    print(f"Rank {rank}: sent {num_tokens} tokens, received {total_recv}")

    # Simulate expert computation (identity for testing)
    expert_output = dispatch_out[:total_recv].to(torch.bfloat16)

    # Combine results back
    combine_out, combine_w = op.combine(
        expert_output, dispatch_w, indices,
        block_num=80, warp_per_block=8,
        call_reset=True,  # reset automatically
    )
    torch.cuda.synchronize()

    # Cleanup
    del op
    mori.shmem.shmem_finalize()
    dist.destroy_process_group()

if __name__ == "__main__":
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    world_size = 8
    torch.multiprocessing.spawn(run_ep, args=(world_size,), nprocs=world_size, join=True)
```

---

## 10. Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MORI_SHMEM_HEAP_SIZE` | — | Symmetric heap size (e.g., `"6G"`, `"2G"`). Must be set before shmem init. |
| `MORI_RDMA_DEVICES` | all available | RDMA NIC selection. Include: `mlx5_0,mlx5_1`. Exclude: `^mlx5_2,mlx5_3` |
| `MORI_RDMA_TC` / `MORI_RDMA_SL` | device default / `0` (`1` on bnxt) | Traffic class (the IP TOS byte, DSCP × 4) and service level of EP's RDMA QPs. `mori setup` configures the NICs' QoS and, when sourced, exports its lossless class. MORI-IO, and EP / shmem / CCO over the ibverbs path, use them too unless `MORI_IO_TC` / `MORI_IO_SL` are set. When KV transfers share the NICs, see [Sharing NICs with MoRI EP](MORI-IO-GUIDE.md#sharing-nics-with-mori-ep). |
| `MORI_EP_LAUNCH_CONFIG_MODE` | `"MANUAL"` | Launch config mode: `"MANUAL"` or `"AUTO"` |
| `ENABLE_PROFILER` | `""` (disabled) | Enable kernel profiler for JIT-compiled kernels. Set to `ON`, `1`, `true`, or `yes` to enable. Must also build with `ENABLE_PROFILER=ON`. |
| `GLOO_SOCKET_IFNAME` | — | TCP interface for torch distributed (e.g., `enp81s0f1`) |
| `MASTER_ADDR` | — | Torch distributed master address |
| `MASTER_PORT` | — | Torch distributed master port |
| `MORI_EP_SIM_ENABLE` | `0` | `1`: run the EP ops GPU-free on a simulated HIP runtime: one that executes no kernel and exports `mori_sim_runtime()` (`include/mori/ops/dispatch_combine/sim_runtime.h`). The op is built and launched as on a GPU, eagerly or in CUDA graphs, with the same output shapes (`EpDispatchCombineOp`; `dispatch_combine_v2` with the flydsl backend). The runtime calls mori's host handlers for the dispatch, combine and local-expert-count kernels at every launch and graph replay: each dispatch draws this rank's routing from `MORI_EP_SIM_ROUTING` into the caller's top-k, and `total_recv`, `out_indices`, the token maps and `local_expert_count` are written as the IntraNode kernel writes them. The runtime times the op from the rows each rank sends to each other rank. Not simulated: routing replay, the `hip` backend of `dispatch_combine_v2`. Without such a runtime the op raises at construction. |
| `MORI_EP_SIM_ROUTING` | uniform | Expert distribution per MoE layer, in the order the layers dispatch; dispatch calls cycle through the layers. A YAML file: one entry per layer, `alpha` (expert popularity ~ 1 / rank^alpha, 0 = uniform) and optional `shuffle_seed` (which experts are hot; omitted = expert 0 is hottest), e.g. `- alpha: 1.2` / `  shuffle_seed: 7`. A `.json` file: recorded hit counts, `{"layers": [[hits of expert 0, ..., E-1], ...]}`. `input`: the caller's top-k as it is. |
| `MORI_EP_SIM_GPUS_PER_NODE` | the op's `gpu_per_node` | Ranks per node for the time of an op. The op itself is still built for one node, so the ranks of one host can stand for several nodes, e.g. 16 ranks with `8`: EP16 on two nodes. |
| `MORI_EP_SIM_GROUP` | — | Name of an op's all-to-all group when `torch.distributed` is not initialized: the same on every rank, unique per job. |
| `MORI_EP_SIM_SEED` | `0` | Seed of the routing draws. |
| `MORI_EP_SIM_STATS_DIR` / `MORI_EP_SIM_LOG_DIR` | — | Per-process op counters (`ep_sim.<pid>.json`, kept current) / one line per dispatch (`seq phase tokens received_rows lag_us sent_rows`). |

---

## 11. Benchmarking

### Intra-node

```bash
cd /path/to/mori
python3 tests/python/ops/bench_dispatch_combine.py
```

### Inter-node

Run on each node (replace `node_rank` and `master_addr`):

```bash
export GLOO_SOCKET_IFNAME=enp81s0f1
export MORI_RDMA_DEVICES=^mlx5_0,mlx5_1  # Optional: exclude specific NICs

torchrun --nnodes=2 --node_rank=0 --nproc_per_node=1 \
    --master_addr="<master_ip>" --master_port=1234 \
    examples/ops/dispatch_combine/test_dispatch_combine_internode.py --cmd bench
```

`torchrun` starts one process per node; the script starts the node's 8 ranks
(`GPU_PER_NODE`) itself.

The benchmark output reports total tokens received, RDMA token count, and total bandwidth (XGMI + RDMA). To calculate RDMA-only bandwidth:

```
RDMA BW = Total BW × (RDMA tokens / Total tokens)
```

### Reference Performance (DeepSeek V3 config)

4096 tokens, 7168 hidden, top-8, FP8 dispatch + BF16 combine:

| Kernel | CUs | Dispatch XGMI | Dispatch RDMA | Combine XGMI | Combine RDMA |
|--------|-----|---------------|---------------|--------------|--------------|
| EP8 (IntraNode) | 80 | 307 GB/s | — | 330 GB/s | — |
| EP16-V1 (InterNodeV1) | 80 | 208 GB/s | 63 GB/s | 161 GB/s | 49 GB/s |
| EP32-V1-LL (InterNodeV1LL) | 32 | 103 GB/s | 57 GB/s | 91 GB/s | 50 GB/s |

---

## 12. Tuning

Tuning searches for the optimal GPU launch parameters (`block_num`, `warp_per_block`, `rdma_block_num`) for each kernel/dtype/token-count combination. Results are saved to JSON config files that the auto-mode launch configuration reads at runtime.

### Overview

**What gets tuned:** For each combination of (kernel_type, dtype, num_tokens, hidden_dim), the tuner sweeps candidate values and picks the configuration that maximises bandwidth on the bottleneck rank.

**Two-phase approach:**

1. **Calibrate** — Run a small number of representative token counts (e.g. 128 and 4096) with `full` scope to explore the complete search space (~75 configs). This confirms whether the `quick` search space (~9-12 configs) covers the optimal region.
2. **Quick sweep** — Run all token counts with `quick` scope. This is 6× faster and usually finds the same optimum because the best configs tend to cluster around the same block/warp values.

The tuning scope is controlled by the `MORI_TUNING_SCOPE` environment variable (or `--tuning-scope` in the batch scripts).

### Tuning Config Files

Generated JSON files follow this naming convention:

```
python/mori/ops/tuning_configs/{arch}_{model}_{kernel}_ep{n}_{phase}.json
```

For example: `gfx942_mi308x_InterNodeV1_ep16_dispatch.json`

Each file contains rules sorted by (dtype, hidden_dim, num_tokens):

```json
{
  "version": "1.0",
  "gpu_arch": "gfx942",
  "gpu_model": "mi308x",
  "kernel_type": "InterNodeV1",
  "ep_size": 16,
  "phase": "dispatch",
  "rules": [
    {
      "dtype": "fp4",
      "num_tokens": 128,
      "hidden_dim": 3584,
      "block_num": 64,
      "rdma_block_num": 32,
      "warp_per_block": 8,
      "bandwidth_gbps": 4.13,
      "avg_rdma_bandwidth_gbps": 4.13,
      "avg_xgmi_bandwidth_gbps": 13.2,
      "avg_ll_bandwidth_gbps": 16.5,
      "avg_latency_us": 128.4,
      "bandwidth_metric": "grand_mean"
    }
  ]
}
```

- `bandwidth_gbps` — The bandwidth that matters for this kernel (RDMA BW for v1, LL BW for v1_ll/async_ll), recorded for readers. Nothing reads it at runtime: only `block_num` / `rdma_block_num` / `warp_per_block` are.
- `avg_rdma_bandwidth_gbps` / `avg_xgmi_bandwidth_gbps` / `avg_ll_bandwidth_gbps` — All three BW types recorded for analysis (inter-node only).
- `avg_latency_us` — Grand-mean latency, the quantity the inter-node tuner selects on. The intra-node tuner writes this as `latency_us`.

New tuning results replace the matching rule unconditionally, printing the old and new config and their latency/bandwidth delta. Two tuning runs come from different hosts, ROCm versions and machine load, so no numeric rule can reliably decide whether a new result is worth keeping — the JSON's git diff is where that call gets made. Re-run tuning if a printed delta looks wrong.

> Inter-node `bandwidth_gbps` is the grand mean across ranks and rounds, matching the "Average" row of the table `--cmd bench` prints, so a saved rule can be checked against a bench run directly. Rules carry `bandwidth_metric` recording this; rules written before it existed hold the slowest-rank mean and have no such field, and a re-tune that replaces one prints both bandwidths without a percentage rather than comparing across the two definitions.

### Intra-node Tuning

Intra-node tuning runs on a single node. No SSH or multi-node setup required.

**Tuning matrix** (EP2 / EP4 / EP8, 4 dtype/zero-copy combos each = 12 groups):

| EP | Dispatch dtype | Combine dtype | Zero-copy |
|----|---------------|---------------|-----------|
| 2, 4, 8 | fp4 | bf16 | yes |
| 2, 4, 8 | fp4 | bf16 | no |
| 2, 4, 8 | fp8_e4m3_fnuz | bf16 | yes |
| 2, 4, 8 | fp8_e4m3_fnuz | bf16 | no |

**Step 1: Calibrate** (optional but recommended on a new platform)

Run full-scope tuning on 128 and 4096 tokens to verify quick mode covers the optimum:

```bash
# Full scope on 2 representative token counts
bash tools/batch_intranode_tuning.sh \
    --world-size 8 --dtype fp4 --combine-dtype bf16 \
    --tokens-list "128,4096" --tuning-scope full
```

Compare the best config from full mode with a quick run on the same tokens. If they match (same block_num/warp), quick mode is safe for the full sweep.

**Step 2: Quick sweep**

```bash
# Single group
bash tools/batch_intranode_tuning.sh \
    --world-size 8 --dtype fp4 --combine-dtype bf16 --tuning-scope quick

# All 12 groups at once
bash tools/run_all_intranode_tuning.sh --tuning-scope quick
```

**Scripts:**

| Script | Purpose |
|--------|---------|
| `tools/batch_intranode_tuning.sh` | Sweep one (EP, dtype, quant, zero_copy) group across all token sizes |
| `tools/run_all_intranode_tuning.sh` | Run all 12 intra-node groups sequentially |

### Inter-node Tuning

Inter-node tuning requires two nodes with passwordless SSH between them.

**Prerequisites:**

- Passwordless SSH from driver node (rank 0) to peer node (rank 1)
- Same repo path on both nodes, or specify `--remote-repo-root`
- Network interface name (`--ifname`, e.g. `bond0`, `ens50f1np1`)
- If running inside containers: `--docker <CONTAINER>` and `--ssh-key <PATH>`
- Kill any residual GPU processes before starting (`pkill -9 -f torchrun`)

**Tuning matrix** (3 kernel types × 2 dtype combos = 6 groups):

| Kernel | Dispatch dtype | Combine dtype | BW metric for selection |
|--------|---------------|---------------|------------------------|
| v1 | fp4 | bf16 | RDMA BW |
| v1 | fp8_e4m3_fnuz | bf16 | RDMA BW |
| v1_ll | fp4 | bf16 | LL BW |
| v1_ll | fp8_e4m3_fnuz | bf16 | LL BW |
| async_ll | fp4 | bf16 | LL BW |
| async_ll | fp8_e4m3_fnuz | bf16 | LL BW |

**Step 1: Calibrate** (on a new platform)

```bash
bash tools/batch_internode_tuning.sh \
    --master-addr <HOST0> --peer-host <USER>@<HOST1> --ifname <IFNAME> \
    --kernel-type v1 --num-qp 2 --dtype fp4 --combine-dtype bf16 \
    --tokens-list "128,4096" --tuning-scope full
```

**Step 2: Sweep**

```bash
# Single group
bash tools/batch_internode_tuning.sh \
    --master-addr <HOST0> --peer-host <USER>@<HOST1> --ifname <IFNAME> \
    --kernel-type v1 --num-qp 2 --dtype fp4 --combine-dtype bf16

# All 6 groups at once
bash tools/run_all_internode_tuning.sh \
    --master-addr <HOST0> --peer-host <USER>@<HOST1> --ifname <IFNAME>
```

Both default to `--tuning-scope full`. `quick` sweeps a reduced candidate
grid — 3 `warp_per_block` values against full's 5, plus a narrower
`rdma_block_num` set — so its winner is not a result worth committing, and
combining it with a config output is rejected rather than silently accepted.
Use it for exploration only, with saving turned off:

```bash
bash tools/run_all_internode_tuning.sh \
    --master-addr <HOST0> --peer-host <USER>@<HOST1> --ifname <IFNAME> \
    --tuning-scope quick --config-output ''
```

For docker environments, add `--docker <PEER_CONTAINER>`. If the driver node
also runs mori inside a container, add `--local-docker <RANK0_CONTAINER>`
rather than invoking the script from inside that container — the peer is
reached over SSH, so a containerised driver would need its own SSH key to the
other node. `--ssh-key <KEY>` is only needed when the driver's default key is
not the right one. Set the RDMA traffic class with `--rdma-tc <TC>` (and the
service level with `--rdma-sl <SL>`); these are passed through to both ranks,
which do **not** inherit the caller's environment.

**Step 3: Verify what was written**

The sweep only times each candidate — `run_bench_once` never compares output,
so nothing in tuning itself confirms the winning geometry is correct. Check the
JSON before committing it:

```bash
bash tools/verify_tuned_config.sh \
    --master-addr <HOST0> --peer-host <USER>@<HOST1> --ifname <IFNAME> \
    --local-docker <RANK0_CONTAINER> --docker <PEER_CONTAINER> \
    --kernel-type v1_ll --num-qp 1 --dtype fp8_e4m3_fnuz \
    --combine-dtype bf16 --quant-type none \
    --tokens-list "4,8,16,32" --hidden-dims "6144"
```

It re-runs each shape under `MORI_EP_LAUNCH_CONFIG_MODE=AUTO` with `--cmd test`,
so every op is built from whatever the JSON now holds and 500 rounds of
dispatch/combine output are compared against expected values. Exit status is
non-zero if any shape crashes, hangs, or produces wrong output.

**Scripts:**

| Script | Purpose |
|--------|---------|
| `tools/batch_internode_tuning.sh` | Sweep one (kernel, dtype) group across all token sizes |
| `tools/run_all_internode_tuning.sh` | Run all 6 inter-node groups sequentially |
| `tools/verify_tuned_config.sh` | Correctness-check the saved configs before committing them |

### Tuning on a New GPU Platform

To tune MORI-EP on a previously unseen GPU (new arch/model):

1. Build and install MORI: `pip install . --no-build-isolation`
2. Run calibration (full scope, 128+4096 tokens) for one representative config per topology (intra-node and inter-node if applicable)
3. Verify that quick scope produces the same best config as full scope
4. Run the full quick sweep to generate all JSON files
5. The generated files appear under `python/mori/ops/tuning_configs/` and are automatically loaded when `MORI_EP_LAUNCH_CONFIG_MODE=AUTO`

**Expected output files** (for a gfx942 MI308X platform with EP8 intra + EP16 inter):

```
python/mori/ops/tuning_configs/
  gfx942_mi308x_IntraNode_ep2_dispatch.json
  gfx942_mi308x_IntraNode_ep2_combine.json
  gfx942_mi308x_IntraNode_ep4_dispatch.json
  gfx942_mi308x_IntraNode_ep4_combine.json
  gfx942_mi308x_IntraNode_ep8_dispatch.json
  gfx942_mi308x_IntraNode_ep8_combine.json
  gfx942_mi308x_InterNodeV1_ep16_dispatch.json
  gfx942_mi308x_InterNodeV1_ep16_combine.json
  gfx942_mi308x_InterNodeV1LL_ep16_dispatch.json
  gfx942_mi308x_InterNodeV1LL_ep16_combine.json
  gfx942_mi308x_AsyncLL_ep16_dispatch.json
  gfx942_mi308x_AsyncLL_ep16_combine.json
```

---

## 13. Profiling with MORI-VIZ

Build with profiling enabled, and keep `ENABLE_PROFILER=ON` set when you run:
the JIT compiles the instrumented kernels only then.

```bash
ENABLE_PROFILER=ON pip install -e .
```

Capture and export a trace:

```python
import mori
from mori.kernel_profiler import export_to_perfetto

# Run dispatch/combine, then:
if hasattr(mori.cpp, "get_debug_time_buf"):
    trace_buffer = op.get_debug_time_buf()
    export_to_perfetto(trace_buffer, "ep_trace.json")
```

Visualize at [ui.perfetto.dev](https://ui.perfetto.dev/). See [PROFILER.md](PROFILER.md) for full profiler documentation.

---

## 14. Framework Integration

MORI-EP is integrated in several LLM inference frameworks:

| Framework | Integration Point | Notes |
|-----------|------------------|-------|
| [AITER](https://github.com/ROCm/aiter) | `aiter/moe_op/mori_all2all.py` | MoriAll2AllManager wraps dispatch/combine for FusedMoE |
| [ATOM](https://github.com/ROCm/ATOM) | `atom/model_ops/fused_moe/moe.py` | Expert parallelism with FusedMoEParallelConfig |
| [vLLM](https://github.com/vllm-project/vllm) | MoE expert parallelism | Dispatch/combine for distributed MoE |
| [SGLang](https://github.com/sgl-project/sglang) | MoE expert parallelism | Dispatch/combine for distributed MoE |

---

## 15. Build Options

| CMake Option | Default | Description |
|-------------|---------|-------------|
| `BUILD_OPS` | `ON` | Build MORI-EP dispatch/combine kernels |
| `BUILD_SHMEM` | `ON` | Build symmetric memory library |
| `BUILD_IO` | `ON` | Build MORI-IO library |
| `BUILD_PYBINDS` | `ON` | Build Python bindings |
| `ENABLE_PROFILER` | `OFF` | Enable MORI-VIZ kernel profiler |
| `ENABLE_STANDARD_MOE_ADAPT` | `OFF` | Enable DeepEP-compatible standard MoE APIs |
| `ENABLE_DEBUG_PRINTF` | `OFF` | Enable debug printf in device kernels |
| `USE_ROCM` | `ON` | Build for ROCm/HIP (vs. CUDA) |
| `USE_BNXT` | auto-detected | Broadcom Thor2 NIC support (enabled automatically if `libbnxt_re.so` and headers are found) |
| `USE_IONIC` | auto-detected | AMD Pollara (AINIC) NIC support (enabled automatically if `libionic.so` is found) |

---

## 16. Source Files

| File | Description |
|------|-------------|
| `python/mori/ops/dispatch_combine.py` | Python API: `EpDispatchCombineConfig`, `EpDispatchCombineOp` |
| `python/mori/ops/__init__.py` | Public exports |
| `python/mori/shmem/api.py` | Shmem Python API |
| `include/mori/ops/dispatch_combine/dispatch_combine.hpp` | C++ header: config, handle, kernel args |
| `src/ops/dispatch_combine/dispatch_combine.cpp` | Core dispatch/combine implementation |
| `src/ops/dispatch_combine/internode_v1.cpp` | InterNodeV1/V1LL kernels |
| `src/ops/dispatch_combine/low_latency_async.cpp` | AsyncLL kernels |
| `src/pybind/mori.cpp` | Python module entry point (`libmori_pybinds`) |
| `src/pybind/pybind_ops.cpp` | Ops binding registration (`RegisterMoriOps`) |
| `examples/ops/dispatch_combine/test_dispatch_combine.py` | Complete Python example |
| `examples/ops/dispatch_combine/test_dispatch_combine_internode.py` | Inter-node example |
| `tests/python/ops/test_dispatch_combine_*.py` | Correctness tests (intra-node, inter-node V1, AsyncLL, ...) |
| `tests/python/ops/bench_dispatch_combine.py` | Performance benchmarks |
