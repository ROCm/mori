# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""Small-token EP dispatch/combine (flat InterNodeV1LL layout) behind the EpDispatchCombineOp API.

``SmallLLEpOp`` runs the one-kernel flat dispatch/combine of src/ops/kernels/ep_small_ll.hip for
batches of at most ``max_tokens`` tokens per rank and hands larger batches to a regular
``EpDispatchCombineOp`` (``fallback``). Outputs follow the fallback's contract: dispatch returns
(tokens, weights, scales, indices, total_recv) in flat per-(token, destination GPU) rows, and
combine returns (output, None) with the rows of every destination GPU summed (callers apply the
top-k weights before combine, as vLLM does with weights=None).

Every rank must take the same path in a step, so the choice uses a batch size all ranks agree on:
vLLM's forward-context maximum across data-parallel ranks when it is available, else the local
token count (correct when callers pad to a common size). Dispatch tokens may be bf16/fp16, or fp8
with per-token fp32 scales; combine is bf16.
"""

import os

import torch
import torch.distributed as dist

from mori.ops._jit_loader import ensure_compiled, load_hip_module
from mori.shmem.tensor_utils import mori_shmem_create_tensor

_KERNEL_FILE = "ep_small_ll"
_DESC_BYTES = 128  # per peer; SmallPostDesc is 72 bytes


def _agreed_num_tokens(local: int) -> int:
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if is_forward_context_available():
            dp = get_forward_context().dp_metadata
            if dp is not None:
                return int(dp.num_tokens_across_dp_cpu.max())
    except Exception:
        pass
    return local


class SmallLLEpOp:
    def __init__(self, fallback, *, rank, world_size, hidden_dim, data_type, scale_dim,
                 scale_type_size, num_experts_per_rank, num_experts_per_token, gpu_per_node,
                 max_tokens=None):
        self.fallback = fallback
        self.rank, self.world = rank, world_size
        self.gpn = gpu_per_node
        self.n_nodes = world_size // gpu_per_node
        self.H, self.K, self.LE = hidden_dim, num_experts_per_token, num_experts_per_rank
        self.T = int(max_tokens or os.environ.get("MORI_SMALL_LL_MAX_TOKENS", "32"))
        if self.K > 8 or self.T > 256 or (hidden_dim * 2) % (16 * 16) != 0:
            raise ValueError("SmallLLEpOp needs topk <= 8, max_tokens <= 256, hidden % 128 == 0")
        self.data_type = data_type
        self.tok_bytes = hidden_dim * torch.empty((), dtype=data_type).element_size()
        self.scale_dim = scale_dim
        self.scale_bytes = scale_dim * scale_type_size if scale_dim > 0 else 0
        if self.scale_bytes % 4:
            raise ValueError("SmallLLEpOp copies scales in 4-byte words")
        self.scale_dtype = {4: torch.float32, 1: torch.uint8}.get(scale_type_size, torch.float32)
        row = self.tok_bytes + self.scale_bytes + self.K * 8
        T, H, nn = self.T, self.H, self.n_nodes
        self.max_recv = world_size * T

        ensure_compiled(_KERNEL_FILE)
        module = load_hip_module(_KERNEL_FILE, init_shmem=True)
        self._disp = module.get_function("SmallLLDispatchFlat")
        self._comb = module.get_function("SmallLLCombineFlat")
        desc_init = module.get_function("SmallLLPostDescInit")

        # Symmetric buffers: every rank allocates the same sequence.
        self.send_tab = mori_shmem_create_tensor((2, T, row), torch.uint8)
        self.rail_recv = mori_shmem_create_tensor((2, nn, T, row), torch.uint8)
        self.send_flag = mori_shmem_create_tensor((2,), torch.int64)
        self.rail_flag = mori_shmem_create_tensor((2 * nn,), torch.int64)
        self.pos_push = mori_shmem_create_tensor((self.gpn * world_size * T,), torch.int32)
        self.comb_in = mori_shmem_create_tensor((self.max_recv, H), torch.bfloat16)
        self.ready_flag = mori_shmem_create_tensor((2,), torch.int64)
        self.comb_send = mori_shmem_create_tensor((2, nn, T, H), torch.float32)
        self.comb_recv = mori_shmem_create_tensor((2, nn, T, H), torch.float32)
        self.comb_flag = mori_shmem_create_tensor((2 * nn,), torch.int64)
        for t in (self.send_tab, self.rail_recv, self.send_flag, self.rail_flag, self.pos_push,
                  self.comb_in, self.ready_flag, self.comb_send, self.comb_recv, self.comb_flag):
            t.zero_()
        dev = "cuda"
        self.out_x = torch.zeros((self.max_recv, self.tok_bytes), dtype=torch.uint8, device=dev)
        self.out_scales = torch.zeros((self.max_recv, max(self.scale_bytes, 4)), dtype=torch.uint8,
                                      device=dev)
        self.out_ids = torch.zeros((self.max_recv, self.K), dtype=torch.int32, device=dev)
        self.out_w = torch.zeros((self.max_recv, self.K), dtype=torch.float32, device=dev)
        self.out_src = torch.zeros(self.max_recv, dtype=torch.int32, device=dev)
        self.row_cnt = torch.zeros(2, dtype=torch.int32, device=dev)
        self.total = torch.zeros(1, dtype=torch.int32, device=dev)
        self.disp_round = torch.zeros(2, dtype=torch.int32, device=dev)
        self.out = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        self.send_cnt = torch.zeros(2 * nn, dtype=torch.int32, device=dev)
        self.comb_round = torch.zeros(2, dtype=torch.int32, device=dev)
        self.stage_cnt = torch.zeros(2, dtype=torch.int32, device=dev)
        self.row_list = torch.zeros(world_size * T, dtype=torch.int32, device=dev)
        self.row_ready = torch.zeros(world_size, dtype=torch.int64, device=dev)
        self.post_descs = torch.zeros(world_size * _DESC_BYTES, dtype=torch.uint8, device=dev)
        desc_init.launch((1,), (64,), 0, torch.cuda.current_stream().cuda_stream,
                         self.post_descs.data_ptr(), rank, world_size, gpu_per_node)
        # The symmetric buffers above are zeroed after the last (collective) allocation, and a
        # peer's first dispatch writes into them: without a barrier a rank still zeroing wipes a
        # faster peer's table / flag and hangs the round (the race EpDispatchCombineOp.__init__
        # closes the same way). The sync finishes our zeroing, the barrier makes peers wait for it.
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
        self._small = False
        self._n = 0
        if rank == 0:
            print(f"[mori] SmallLLEpOp active: up to {self.T} tokens/rank on the small-token kernels, "
                  f"{type(fallback).__name__} above (world {world_size}, hidden {hidden_dim}, "
                  f"{data_type}, scale_dim {scale_dim})", flush=True)

    def __getattr__(self, name):
        # Everything else (buffers, config, helpers) comes from the fallback op.
        return getattr(self.__dict__["fallback"], name)

    @staticmethod
    def _blocks_per_src(n):
        return 1 if n <= 16 else min(8, n // 16)

    def dispatch(self, input, weights, scales, indices, *args, **kwargs):
        n = int(input.size(0))
        self._small = _agreed_num_tokens(n) <= self.T and input.dtype == self.data_type
        if not self._small:
            return self.fallback.dispatch(input, weights, scales, indices, *args, **kwargs)
        self._n = n
        # The dispatch kernel packs these into its send table itself; keep them alive until then.
        self._inputs = (
            input.contiguous(),
            scales.contiguous() if self.scale_bytes else None,
            indices.to(torch.int32).contiguous(),
            weights.to(torch.float32).contiguous(),
        )
        x, s, ids, w = self._inputs
        b = self._blocks_per_src(n)
        self._disp.launch(
            (self.world * b,), (1024,), 0, torch.cuda.current_stream().cuda_stream,
            self.send_tab.data_ptr(), self.rail_recv.data_ptr(), self.send_flag.data_ptr(),
            self.rail_flag.data_ptr(), self.out_x.data_ptr(), self.out_scales.data_ptr(),
            self.out_ids.data_ptr(), self.out_w.data_ptr(), self.out_src.data_ptr(),
            self.pos_push.data_ptr(), self.row_cnt.data_ptr(), self.total.data_ptr(),
            self.disp_round.data_ptr(), n, self.rank, self.world, self.gpn, self.T,
            self.tok_bytes, self.scale_bytes, self.K, self.LE, 0, self.post_descs.data_ptr(), b,
            self.row_list.data_ptr(), self.row_ready.data_ptr(), x.data_ptr(),
            s.data_ptr() if s is not None else 0, ids.data_ptr(), w.data_ptr())
        out = self.out_x.view(self.data_type).view(self.max_recv, self.H)
        out_scales = None
        if self.scale_bytes:
            out_scales = self.out_scales.view(self.scale_dtype).view(self.max_recv, -1)
        return out, self.out_w, out_scales, self.out_ids, self.total

    def combine(self, input, weights, indices, *args, **kwargs):
        if not self._small:
            return self.fallback.combine(input, weights, indices, *args, **kwargs)
        # The combine kernel stages this round's rows (total_recv of them) into comb_in itself.
        self._comb_input = input.to(torch.bfloat16).contiguous()
        self._comb.launch(
            (self.n_nodes * self.T,), (1024,), 0, torch.cuda.current_stream().cuda_stream,
            self.send_tab.data_ptr(), self.rail_recv.data_ptr(), self.send_flag.data_ptr(),
            self.rail_flag.data_ptr(), self.pos_push.data_ptr(), self.comb_in.data_ptr(),
            self.ready_flag.data_ptr(), self.comb_send.data_ptr(), self.comb_recv.data_ptr(),
            self.comb_flag.data_ptr(), self.out.data_ptr(), self.send_cnt.data_ptr(),
            self.comb_round.data_ptr(), self.rank, self.world, self.gpn, self.T, self.H, self.K,
            self.LE, 0, self.post_descs.data_ptr(), self.tok_bytes, self.scale_bytes,
            self._comb_input.data_ptr(), self.total.data_ptr(), self.stage_cnt.data_ptr())
        return self.out, None


def small_ll_op_factory(op_cls):
    """Wraps an EpDispatchCombineOp class so that constructing it returns a SmallLLEpOp around the
    real op for single-node IntraNode configs (what vLLM picks on one node), and the plain op
    otherwise. mori.ops installs it when MORI_SMALL_LL=1, so frameworks that build their handle
    with mori.ops.EpDispatchCombineOp(config) need no change."""
    from mori.ops.dispatch_combine import EpDispatchCombineKernelType

    class SmallLLOpFactory(op_cls):
        def __new__(cls, config, *args, **kwargs):
            op = op_cls(config, *args, **kwargs)
            single_node = config.world_size <= config.gpu_per_node
            if config.kernel_type != EpDispatchCombineKernelType.IntraNode or not single_node:
                return op
            return SmallLLEpOp(
                op, rank=config.rank, world_size=config.world_size,
                hidden_dim=config.hidden_dim, data_type=config.data_type,
                scale_dim=config.scale_dim, scale_type_size=config.scale_type_size,
                num_experts_per_rank=config.num_experts_per_rank,
                num_experts_per_token=config.num_experts_per_token,
                gpu_per_node=config.gpu_per_node)

    SmallLLOpFactory.__name__ = op_cls.__name__
    return SmallLLOpFactory