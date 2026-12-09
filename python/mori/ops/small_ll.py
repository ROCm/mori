# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""Small-token EP dispatch/combine (flat InterNodeV1LL layout) behind the EpDispatchCombineOp API.

``SmallLLEpOp`` is a mixed op for more than one node: it runs the one-kernel flat dispatch/combine
of src/ops/kernels/ep_small_ll.hip for batches of at most ``max_tokens`` tokens per rank and hands
larger batches to an InterNodeV1LL ``EpDispatchCombineOp`` (``fallback``). On one node MORI's
IntraNode / IntraNodeLL kernels are as fast or faster, so the factory does not wrap them. Outputs follow the fallback's contract: dispatch returns (tokens,
weights, scales, indices, total_recv) in flat per-(token, destination GPU) rows, and combine
returns (output, None) with the rows of every destination GPU summed (callers apply the top-k
weights before combine, as vLLM does with weights=None).

Every rank must take the same path in a step, and ranks usually hold different token counts, so
the choice uses the largest token count of any rank in the step: pass it as
``dispatch(..., max_tokens_across_ranks=n)`` (vLLM: the max of num_tokens_across_dp). Callers that
pad every rank to one size may set ``uniform_tokens=True`` (MORI_SMALL_LL_UNIFORM_TOKENS=1) and
omit it; otherwise a missing hint is an error, since a local count can send ranks down different
paths and hang. Under CUDA graphs the path is fixed at capture, by the captured size.

``max_tokens`` defaults to the crossover against the fallback measured with MORI's EP benches
(_DEFAULT_MAX_TOKENS); MORI_SMALL_LL_MAX_TOKENS overrides it, 0 disables the small kernels.
Dispatch tokens may be bf16/fp16, fp8 with per-token fp32 scales, or MXFP4 (float4_e2m1fn_x2
packed [n, hidden / 2] with e8m0 scales [n, hidden / 32]; config hidden_dim is the unpacked
width, as for the fallback). Combine reduces in bf16; an input of another dtype (fp16, fp32, fp8)
is converted in and the output converted back to it. With the fallback's zero-copy combine
(use_external_inp_buf off, input = get_registered_combine_input_buffer(bf16)) the small path
reads the expert outputs straight from that registered buffer instead of staging them.
"""

import ctypes
import os

import torch
import torch.distributed as dist

from mori.jit.hip_driver import _check, _get_hip_lib
from mori.ops._jit_loader import ensure_compiled, load_hip_module
from mori.ops.dispatch_combine import TOPK_IDX_DTYPE
from mori.shmem.tensor_utils import mori_shmem_create_tensor

_KERNEL_FILE = "ep_small_ll"
_DESC_BYTES = 128  # per (QP, peer); SmallPostDesc is 72 bytes
_MAX_QP = 8


def _ll_row_bytes(nbytes):
    # A row as LL lines: 56 data bytes + an 8-byte tag per 64-byte line (LLRowBytes).
    return (nbytes // 8 + 6) // 7 * 64


# Largest per-rank batch that runs on the small kernels by default, keyed by (fp8 dispatch,
# hidden >= 4096): the crossover against InterNodeV1LL on 2 x 8 MI355X (DeepSeek-V3 shape; the
# hidden < 4096 entries are not measured yet).
_DEFAULT_MAX_TOKENS = {
    (True, True): 96,
    (False, True): 64,
    (True, False): 32,
    (False, False): 32,
}


# Combine inputs the small path accepts: it reduces in bf16 and converts back.
_COMBINE_DTYPES = tuple(d for d in (torch.bfloat16, torch.float16, torch.float32,
                                     getattr(torch, "float8_e4m3fn", None),
                                     getattr(torch, "float8_e4m3fnuz", None)) if d is not None)


class _CachedLaunch:
    """hipModuleLaunchKernel with one persistent argument array. HipFunction.launch builds a fresh
    ctypes array (several objects per argument) on every call, which with ~35 arguments costs tens
    of us of host time per eager launch; here each call only copies the values in."""

    def __init__(self, fn):
        self._fn = fn._func
        self._hip = _get_hip_lib()
        self._name = fn._name
        self._vals = None

    def __call__(self, grid, stream, *args):
        if self._vals is None:  # sized by the first call; every call passes the same arguments
            self._vals = (ctypes.c_uint64 * len(args))()
            base = ctypes.addressof(self._vals)
            self._ptrs = (ctypes.c_void_p * len(args))(*[base + 8 * i for i in range(len(args))])
            self._argv = ctypes.cast(self._ptrs, ctypes.POINTER(ctypes.c_void_p))
        self._vals[:] = args
        err = self._hip.hipModuleLaunchKernel(
            self._fn, ctypes.c_uint(grid), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(1024), ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(0),
            ctypes.c_void_p(stream), self._argv, ctypes.c_void_p(0))
        _check(err, f"hipModuleLaunchKernel({self._name})")


def _is_fp4x2(dtype):
    return dtype == getattr(torch, "float4_e2m1fn_x2", None)


def unsupported_reason(*, num_experts_per_token, gpu_per_node, hidden_dim, data_type,
                       scale_dim=0, scale_type_size=0):
    """Why the small-token kernels cannot run this config, or None. Top-k is bounded by one warp
    (a lane per expert id when resolving owners); combine pulls from at most one row per GPU of
    the node, kSmallMaxTopk (8) slots."""
    if not 1 <= num_experts_per_token <= 64:
        return f"topk {num_experts_per_token} is not in 1..64"
    if gpu_per_node > 8:
        return f"gpu_per_node {gpu_per_node} > 8"
    if hidden_dim % 128:
        return f"hidden_dim {hidden_dim} is not a multiple of 128"
    tok_bytes = (hidden_dim // 2 if _is_fp4x2(data_type) else hidden_dim) * data_type.itemsize
    if tok_bytes % 256:
        return f"dispatch token bytes {tok_bytes} are not a multiple of 256"
    scale_bytes = scale_dim * scale_type_size if scale_dim > 0 else 0
    if scale_bytes % 4 or (tok_bytes + scale_bytes + num_experts_per_token * 8) % 8:
        return "scales are not whole 4-byte words / dispatch rows not a multiple of 8 bytes"
    return None


def default_max_tokens(data_type, hidden_dim):
    # fp8 and MXFP4 dispatch share the narrow-dispatch row (MXFP4 is not measured separately yet).
    narrow = data_type.itemsize == 1
    return _DEFAULT_MAX_TOKENS[(narrow, hidden_dim >= 4096)]


class SmallLLEpOp:
    # dispatch() takes max_tokens_across_ranks.
    accepts_max_tokens_hint = True

    def __init__(self, fallback, *, rank, world_size, hidden_dim, data_type, scale_dim,
                 scale_type_size, num_experts_per_rank, num_experts_per_token, gpu_per_node,
                 max_tokens=None, uniform_tokens=None, dispatch_chunk=None, combine_chunk=None,
                 num_qp=None, blocks_per_src=None, combine_blocks=None):
        self.fallback = fallback
        self.rank, self.world = rank, world_size
        self.gpn = gpu_per_node
        self.n_nodes = world_size // gpu_per_node
        self.H, self.K, self.LE = hidden_dim, num_experts_per_token, num_experts_per_rank
        env = os.environ.get
        if max_tokens is None:
            max_tokens = int(env("MORI_SMALL_LL_MAX_TOKENS") or
                             default_max_tokens(data_type, hidden_dim))
        self.T = int(max_tokens)
        if uniform_tokens is None:
            uniform_tokens = env("MORI_SMALL_LL_UNIFORM_TOKENS", "0").lower() in ("1", "true", "on")
        self.uniform_tokens = bool(uniform_tokens)
        why = unsupported_reason(num_experts_per_token=num_experts_per_token,
                                 gpu_per_node=gpu_per_node, hidden_dim=hidden_dim,
                                 data_type=data_type, scale_dim=scale_dim,
                                 scale_type_size=scale_type_size)
        if why or not 1 <= self.T <= 256:
            raise ValueError(f"SmallLLEpOp cannot run this config: {why or 'max_tokens not in 1..256'}")
        self.data_type = data_type
        # Dispatched elements per token: MXFP4 packs two values per byte (hidden_dim is unpacked).
        self.disp_elems = hidden_dim // 2 if _is_fp4x2(data_type) else hidden_dim
        self.tok_bytes = self.disp_elems * data_type.itemsize
        self.scale_dim = scale_dim
        self.scale_bytes = scale_dim * scale_type_size if scale_dim > 0 else 0
        # Tuning (constructor argument, else environment, else default). The rail tables and the
        # combine partials go over RDMA in chunks of *_chunk tokens, spread over num_qp of the shmem
        # QPs to each peer (MORI_NUM_QP_PER_PE, 4 by default, caps it); blocks_per_src overrides how
        # many dispatch blocks copy each source's rows (default: grows with the token count);
        # combine_blocks is the combine grid (default by token count), each block looping over its
        # (node, token) items.
        # Both kernels' blocks wait on each other's progress across GPUs, so keep each grid well
        # under the CU count: a block that is not resident stalls the whole round.
        self.disp_chunk = int(dispatch_chunk or env("MORI_SMALL_LL_DISPATCH_CHUNK", "8"))
        self.comb_chunk = int(combine_chunk or env("MORI_SMALL_LL_COMBINE_CHUNK", "16"))
        num_qp = int(num_qp or env("MORI_SMALL_LL_NUM_QP", "4"))
        bps = blocks_per_src or env("MORI_SMALL_LL_BLOCKS_PER_SRC")
        self.blocks_per_src = int(bps) if bps else None
        cb = combine_blocks or env("MORI_SMALL_LL_COMBINE_BLOCKS")
        self.comb_blocks = int(cb) if cb else None
        if self.disp_chunk < 1 or self.comb_chunk < 1 or not 1 <= num_qp <= _MAX_QP:
            raise ValueError(f"SmallLLEpOp needs chunks >= 1 and 1 <= num_qp <= {_MAX_QP}")
        row = self.tok_bytes + self.scale_bytes + self.K * 8
        T, H, nn = self.T, self.H, self.n_nodes
        ll_row, ll_comb = _ll_row_bytes(row), _ll_row_bytes(H * 2)
        self.max_recv = world_size * T

        ensure_compiled(_KERNEL_FILE)
        module = load_hip_module(_KERNEL_FILE, init_shmem=True)
        # One node takes no RDMA path: its dispatch kernel is built without it (starts faster).
        self._disp = _CachedLaunch(module.get_function(
            "SmallLLDispatchFlat" if self.n_nodes > 1 else "SmallLLDispatchFlat1N"))
        self._comb = _CachedLaunch(module.get_function("SmallLLCombineFlat"))
        desc_init = module.get_function("SmallLLPostDescInitQp")

        # Symmetric buffers: every rank allocates the same sequence.
        self.send_tab = mori_shmem_create_tensor((2, T, row), torch.uint8)
        self.send_flag = mori_shmem_create_tensor((2,), torch.int64)
        self.pos_push = mori_shmem_create_tensor((self.gpn * world_size * T,), torch.int32)
        self.comb_in = mori_shmem_create_tensor((self.max_recv, H), torch.bfloat16)
        self.ready_flag = mori_shmem_create_tensor((2,), torch.int64)
        # RDMA payloads travel as tagged LL rows (see LLRowBytes in the kernel) and readers poll the
        # line tags; rail_sig / comb_flag only receive the signal WRITEs that keep each QP's
        # completion accounting going.
        self.comb_send = mori_shmem_create_tensor((2, nn, T, ll_comb), torch.uint8)
        self.comb_recv = mori_shmem_create_tensor((2, nn, T, ll_comb), torch.uint8)
        self.comb_flag = mori_shmem_create_tensor((2 * nn * T,), torch.int64)
        self.rail_send_ll = mori_shmem_create_tensor((2, T, ll_row), torch.uint8)
        self.rail_recv_ll = mori_shmem_create_tensor((2, nn, T, ll_row), torch.uint8)
        self.rail_sig = mori_shmem_create_tensor((2 * nn * T,), torch.int64)
        for t in (self.send_tab, self.send_flag, self.pos_push,
                  self.comb_in, self.ready_flag, self.comb_send, self.comb_recv, self.comb_flag,
                  self.rail_send_ll, self.rail_recv_ll, self.rail_sig):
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
        self.send_cnt = torch.zeros(2 * nn * T, dtype=torch.int32, device=dev)
        self.pack_cnt = torch.zeros(2, dtype=torch.int32, device=dev)
        self.comb_round = torch.zeros(2, dtype=torch.int32, device=dev)
        self.stage_cnt = torch.zeros(2, dtype=torch.int32, device=dev)
        self.row_list = torch.zeros(world_size * T, dtype=torch.int32, device=dev)
        self.row_ready = torch.zeros(world_size, dtype=torch.int64, device=dev)
        self.post_descs = torch.zeros(_MAX_QP * world_size * _DESC_BYTES, dtype=torch.uint8,
                                      device=dev)
        nq = torch.zeros(1, dtype=torch.int32, device=dev)
        desc_init.launch((1,), (256,), 0, torch.cuda.current_stream().cuda_stream,
                         self.post_descs.data_ptr(), rank, world_size, gpu_per_node, num_qp,
                         nq.data_ptr())
        # The symmetric buffers above are zeroed after the last (collective) allocation, and a
        # peer's first dispatch writes into them: without a barrier a rank still zeroing wipes a
        # faster peer's table / flag and hangs the round (the race EpDispatchCombineOp.__init__
        # closes the same way). The sync finishes our zeroing, the barrier makes peers wait for it.
        torch.cuda.synchronize()
        self.num_qp = int(nq.item())
        if dist.is_initialized():
            dist.barrier()
        # MORI_SMALL_LL_TS=1: per-block wall_clock64 stamps, [64 rounds][1024 blocks][8 events].
        self.ts_disp = self.ts_comb = None
        if os.environ.get("MORI_SMALL_LL_TS") == "1":
            self.ts_disp = torch.zeros(64 * 1024 * 8, dtype=torch.int64, device=dev)
            self.ts_comb = torch.zeros(64 * 1024 * 8, dtype=torch.int64, device=dev)
        self._small = False
        self._n = 0
        self._stride = fallback.max_num_tokens_to_send()
        self._registered = None
        if rank == 0:
            print(f"[mori] SmallLLEpOp active: up to {self.T} tokens/rank on the small-token kernels, "
                  f"{type(fallback).__name__} above (world {world_size}, hidden {hidden_dim}, "
                  f"{data_type}, scale_dim {scale_dim})", flush=True)

    def __getattr__(self, name):
        # Everything else (buffers, config, helpers) comes from the fallback op.
        return getattr(self.__dict__["fallback"], name)

    @staticmethod
    def _ts(buf):
        return buf.data_ptr() if buf is not None else 0

    def _combine_blocks(self, n):
        # Swept on 2 x 8 MI355X, DSV3 shape: 64 up to 32 tokens, 32 above (16 and 128 lose).
        return self.comb_blocks or (64 if n <= 32 else 32)

    def _blocks_per_src(self, n):
        if self.blocks_per_src:
            return self.blocks_per_src
        # Swept on 2 x 8 MI355X, DSV3 shape: 4 up to ~32 tokens, 6 around 48, 8 from 64; the
        # grid (world x this) stays at or under 128 blocks.
        return max(1, min(max(4, min(8, n // 8)), 128 // self.world))

    def dispatch(self, input, weights, scales, indices, *args, max_tokens_across_ranks=None,
                 **kwargs):
        n = int(input.size(0))
        if max_tokens_across_ranks is None:
            if not self.uniform_tokens:
                raise ValueError(
                    "SmallLLEpOp.dispatch needs max_tokens_across_ranks (the largest token count "
                    "of any rank this step) so every rank takes the same path; pass it, or "
                    "construct with uniform_tokens=True / MORI_SMALL_LL_UNIFORM_TOKENS=1 if every "
                    "rank is padded to the same size")
            max_tokens_across_ranks = n
        if n > max_tokens_across_ranks:
            raise ValueError(f"local token count {n} exceeds max_tokens_across_ranks "
                             f"{max_tokens_across_ranks}")
        self._small = max_tokens_across_ranks <= self.T and input.dtype == self.data_type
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
        self._disp(
            self.world * b, torch.cuda.current_stream().cuda_stream,
            self.send_tab.data_ptr(), self.rail_recv_ll.data_ptr(), self.send_flag.data_ptr(),
            self.rail_sig.data_ptr(), self.out_x.data_ptr(), self.out_scales.data_ptr(),
            self.out_ids.data_ptr(), self.out_w.data_ptr(), self.out_src.data_ptr(),
            self.pos_push.data_ptr(), self.row_cnt.data_ptr(), self.total.data_ptr(),
            self.disp_round.data_ptr(), n, self.rank, self.world, self.gpn, self.T,
            self.tok_bytes, self.scale_bytes, self.K, self.LE, self._ts(self.ts_disp),
            self.post_descs.data_ptr(), b,
            self.row_list.data_ptr(), self.row_ready.data_ptr(), x.data_ptr(),
            s.data_ptr() if s is not None else 0, ids.data_ptr(), w.data_ptr(), self.disp_chunk,
            self.num_qp, self.pack_cnt.data_ptr(), self.rail_send_ll.data_ptr())
        out = self.out_x.view(self.data_type).view(self.max_recv, self.disp_elems)
        out_scales = None
        if self.scale_bytes:
            # Same dtype as the caller's scales (fp32, or e8m0 / uint8 for MXFP4), as the fallback.
            out_scales = self.out_scales[:, : self.scale_bytes].view(scales.dtype).view(
                self.max_recv, self.scale_dim)
        return out, self.out_w, out_scales, self.out_ids, self.total

    def get_dispatch_src_token_pos(self):
        """Flat send index (source rank * max_num_tokens_to_send() + token) of each row of the last
        dispatch, as the fallback reports it."""
        if not self._small:
            return self.fallback.get_dispatch_src_token_pos()
        torch.cuda.synchronize()
        src = self.out_src[: int(self.total[0])].to(torch.int64)
        return ((src // self.T) * self._stride + src % self.T).to(TOPK_IDX_DTYPE)

    def _zero_copy_input(self, input, use_external_inp_buf):
        """True when combine's input is the fallback's registered (symmetric) bf16 buffer in
        zero-copy mode: peers can then read the expert outputs from it directly."""
        ext = (use_external_inp_buf if use_external_inp_buf >= 0
               else int(self.fallback.config.use_external_inp_buf))
        if ext or input.dtype != torch.bfloat16:
            return False
        if self._registered is None:
            self._registered = self.fallback.get_registered_combine_input_buffer(
                torch.bfloat16, hidden_dim=self.H)
        reg = self._registered
        if input.data_ptr() != reg.data_ptr() or input.stride() != reg.stride():
            raise ValueError("zero-copy combine needs get_registered_combine_input_buffer("
                             "torch.bfloat16) as its input")
        return True

    def combine(self, input, weights, indices, *args, use_external_inp_buf=-1, **kwargs):
        if not self._small:
            return self.fallback.combine(input, weights, indices, *args,
                                         use_external_inp_buf=use_external_inp_buf, **kwargs)
        if input.dtype not in _COMBINE_DTYPES:
            raise ValueError(f"SmallLLEpOp combines bf16, fp16, fp32 or fp8, not {input.dtype}")
        if self._zero_copy_input(input, use_external_inp_buf):
            # Owners' rows stay where the caller wrote them; the kernel only publishes them.
            comb_in, staged = input.data_ptr(), 0
            self._comb_input = None
        else:
            # The kernel stages this round's rows (total_recv of them) into comb_in itself.
            self._comb_input = input.to(torch.bfloat16).contiguous()
            comb_in, staged = self.comb_in.data_ptr(), self._comb_input.data_ptr()
        self._comb(
            min(self.n_nodes * self.T, self._combine_blocks(self._n)),
            torch.cuda.current_stream().cuda_stream,
            self.send_tab.data_ptr(), self.rail_recv_ll.data_ptr(), self.send_flag.data_ptr(),
            self.pos_push.data_ptr(), comb_in,
            self.ready_flag.data_ptr(), self.comb_send.data_ptr(), self.comb_recv.data_ptr(),
            self.comb_flag.data_ptr(), self.out.data_ptr(), self.send_cnt.data_ptr(),
            self.comb_round.data_ptr(), self.rank, self.world, self.gpn, self.T, self.H, self.K,
            self.LE, self._ts(self.ts_comb), self.post_descs.data_ptr(), self.tok_bytes,
            self.scale_bytes, staged, self.total.data_ptr(),
            self.stage_cnt.data_ptr(), self.comb_chunk, self.num_qp)
        # Reduced in bf16; like the fallback, return the combine input's dtype.
        if input.dtype != torch.bfloat16:
            return self.out.to(input.dtype), None
        return self.out, None


def small_ll_op_factory(op_cls):
    """Wraps an EpDispatchCombineOp class so that constructing an InterNodeV1LL op over more than
    one node returns a SmallLLEpOp around it (small-token kernels up to max_tokens, InterNodeV1LL
    above), and the plain op otherwise. mori.ops installs it when MORI_SMALL_LL=1, so frameworks
    that build their handle with mori.ops.EpDispatchCombineOp(config) only have to pass
    max_tokens_across_ranks to dispatch."""
    from mori.ops.dispatch_combine import EpDispatchCombineKernelType as KT

    class SmallLLOpFactory(op_cls):
        def __new__(cls, config, *args, **kwargs):
            op = op_cls(config, *args, **kwargs)
            if config.kernel_type != KT.InterNodeV1LL or config.world_size <= config.gpu_per_node:
                return op
            env = os.environ.get("MORI_SMALL_LL_MAX_TOKENS")
            cap = int(env) if env else default_max_tokens(config.data_type, config.hidden_dim)
            cap = min(cap, config.max_num_inp_token_per_rank, 256)
            why = unsupported_reason(
                num_experts_per_token=config.num_experts_per_token,
                gpu_per_node=config.gpu_per_node, hidden_dim=config.hidden_dim,
                data_type=config.data_type, scale_dim=config.scale_dim,
                scale_type_size=config.scale_type_size)
            if cap < 1 or why:
                if why and config.rank == 0:
                    print(f"[mori] MORI_SMALL_LL: keeping plain InterNodeV1LL ({why})", flush=True)
                return op
            return SmallLLEpOp(
                op, rank=config.rank, world_size=config.world_size,
                hidden_dim=config.hidden_dim, data_type=config.data_type,
                scale_dim=config.scale_dim, scale_type_size=config.scale_type_size,
                num_experts_per_rank=config.num_experts_per_rank,
                num_experts_per_token=config.num_experts_per_token,
                gpu_per_node=config.gpu_per_node, max_tokens=cap)

    SmallLLOpFactory.__name__ = op_cls.__name__
    return SmallLLOpFactory