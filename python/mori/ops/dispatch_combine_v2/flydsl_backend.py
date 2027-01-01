# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""mori-parity host op-layer for the cco-LSA intranode dispatch/combine kernels.

One SymmArena window holds the symmetric staging; per-rank metadata are plain
device tensors surfaced to the caller via from_gpu_ptr.
"""

import hashlib
import itertools

import torch

import flydsl.expr as fx
from mori.jit.core import _target_arch
from mori.tensor_utils import from_gpu_ptr

from .intranode_kernels import (
    xdb_flag_slots,
    make_dispatch,
    make_combine,
    make_combine_scatter,
    make_convert_dispatch_output,
    make_convert_combine_input,
    make_local_expert_count,
)
from .dispatch_combine_op import (  # noqa: F401
    _DT,
    _FP4_QUANT_TYPES,
    _FP8_DTYPES,
    _QUANT_TYPES,
    EpDispatchCombineConfig,
    EpDispatchCombineOp,
    EpDispatchRoutingHandle,
    KernelSet,
)
from .quant_types import is_gfx125x_arch
from .symm_arena import SymmArena  # noqa: F401


class EpDispatchCombineOpFlyDSL(EpDispatchCombineOp, backend="flydsl"):
    """FlyDSL-kernel EP op. The full v2 feature set: gather + scatter combine,
    fp8/fp4, quant, StdMoE, per-token scales, routing replay."""

    @classmethod
    def _quant_formats(cls, arch):
        # The scatter combine's fp8 codec is wave64-only.
        if is_gfx125x_arch(arch):
            return ()
        return ("fp8_blockwise_1x32", "fp8_blockwise_1x128")

    def _unsupported(self, cfg) -> tuple[str, ...]:
        """This backend has no cross-node path.

        Without this the default backend would silently build INTRANODE kernels
        for a config whose world spans nodes, and the run would produce wrong
        results rather than fail: nothing else here reads gpu_per_node.
        """
        if getattr(cfg, "v2_sdma", False):
            return (
                "v2_sdma is a hip backend family; pass kernel_backend='hip' or leave "
                "it unset",
            )
        if cfg.is_internode:
            return (
                f"gpu_per_node={cfg.gpu_per_node} < world_size={cfg.world_size} "
                "selects the internode path, which only the 'hip' backend "
                "implements; pass kernel_backend='hip'",
            )
        refused = self._quant_refusal(cfg, _target_arch())
        if refused:
            return refused
        # The fp8 codec reads and writes bf16 rows.
        if cfg.fp8_blockwise and cfg.combine_dtype != torch.bfloat16:
            return (
                f"quant_type={cfg.quant_type!r} with combine dtype {cfg.combine_dtype} "
                "(bf16 only)",
            )
        # The fp8 codec quantizes a token in 128-element chunks, one per wave load.
        if cfg.fp8_blockwise and cfg.hidden_dim % 128:
            return (
                f"quant_type={cfg.quant_type!r} needs hidden_dim % 128 == 0 on the "
                f"flydsl backend, got hidden_dim={cfg.hidden_dim}",
            )
        # The config lets an asymmetric dtype through with a quantized combine
        # for the hip push combine; this backend's quantized scatter has no such path.
        if cfg.is_asymmetric_dtype and cfg.quant_type != "none":
            return (
                f"quant_type={cfg.quant_type!r} with an asymmetric dtype is the hip "
                "backend's gfx125x push combine; pass kernel_backend='hip'",
            )
        # Only the hip backend compiles the AsyncLL kernel family. Without this
        # the op built ordinary kernels and ran them, reporting backend=flydsl
        # and "passed", so async_ll=True meant something other than what it said
        # -- only the split dispatch_send/dispatch_recv API raised, and a caller
        # using plain dispatch()/combine() never found out.
        if cfg.async_ll:
            return (
                "async_ll=True selects the AsyncLL kernel family, which only the "
                "'hip' backend implements; pass kernel_backend='hip' (or set "
                "MORI_V2_KERNEL_BACKEND=hip)",
            )
        return ()

    def __init__(self, cfg: EpDispatchCombineConfig, comm):
        self.cfg = cfg
        self.comm = comm
        device = torch.device("cuda", torch.cuda.current_device())
        self.dev = device
        elem_size = cfg.elem_size
        is_fp4 = cfg.is_fp4
        is_fp8 = cfg.is_fp8
        token_nbytes = cfg.token_nbytes  # per-token transport bytes (fp4 = hidden/2)
        if (is_fp4 or is_fp8) and cfg.is_scatter:
            raise ValueError(
                "plain fp4/fp8 token dtype is gather-only "
                "(fp8 quant uses quant_type=fp8_blockwise, not data_type)"
            )
        topk = cfg.num_experts_per_token
        hidden_dim = cfg.hidden_dim
        max_tok_per_rank = cfg.max_num_inp_token_per_rank
        recv_cap = cfg.effective_max_recv  # recv-slot cap (== ws*M unless capped)
        self._recv_cap = recv_cap

        self._scale_bytes = cfg.scale_dim * cfg.scale_type_size
        self._scale_num_i32 = (self._scale_bytes + 3) // 4
        self._enable_scales = self._scale_bytes > 0

        regions = [
            ("tok_off", 4),
            ("recv_num", cfg.world_size * 4),
            ("recv_to_src_token", recv_cap * 4),
            ("out_idx", recv_cap * topk * 4),
            ("out_wts", recv_cap * topk * 4),
            # disp_out: dispatch scatter dest / expert-GEMM input (recv_x). Kept
            # separate from out_tok so combine's copy-in never clobbers the
            # dispatched tokens the expert still reads — callers can skip .clone().
            ("disp_out", recv_cap * token_nbytes),
            # out_tok: combine staging (post-expert results that peers gather).
            ("out_tok", recv_cap * cfg.combine_token_nbytes),
            ("cross_device_barrier", cfg.world_size * 8),
        ]
        if self._enable_scales:
            regions.append(("out_scales", recv_cap * self._scale_num_i32 * 4))
        if cfg.peer_wait_timeout_ms:
            regions.append(("fault_mask", cfg.world_size * 4))
        # scatter combine needs its own staging regions
        if cfg.is_scatter:
            wire_elem_size = cfg.wire_elem_size
            regions.append(
                (
                    "comb_inp",
                    cfg.world_size * max_tok_per_rank * hidden_dim * wire_elem_size,
                )
            )
            regions.append(("comb_wts", cfg.world_size * max_tok_per_rank * topk * 4))
            if cfg.fp8_blockwise:
                regions.append(
                    (
                        "comb_scales",
                        cfg.world_size * max_tok_per_rank * cfg.combine_scale_bytes,
                    )
                )
        # Gate FIRST, as the hip backend does: rejecting after taking the
        # symmetric window would leak it. The _unsupported hook is not called by
        # the base -- the only thing that reads it is a KernelSet handed to
        # _gate -- so a hook that is merely defined never fires.
        self._gate(
            KernelSet(dispatch={}, combine={}, unsupported=self._unsupported(cfg))
        )
        self._warn_unused_low_latency()

        self.arena = SymmArena(comm, regions)
        self.arena.zero()

        self.token_dest_map = torch.full(
            (max_tok_per_rank * topk,), -1, dtype=torch.int32, device=device
        )
        self._null_flat = cfg.world_size * cfg.effective_max_recv
        self.routing_dest_map = torch.full_like(self.token_dest_map, self._null_flat)
        self.dest_pe_counter = torch.zeros(
            cfg.world_size, dtype=torch.int32, device=device
        )
        self.dispatch_barrier = torch.zeros(1, dtype=torch.int32, device=device)
        self.total_recv = torch.zeros(1, dtype=torch.int32, device=device)
        self.combine_barrier = torch.zeros(1, dtype=torch.int32, device=device)
        # Per-block xdb flag counters for the gather combine entry barrier: one
        # i64 per block, fixed at xdb_flag_slots (combine block_num is clamped
        # to it, see tuning_configs._MAX_COMBINE_BLOCKS). Every block owns a
        # private counter and block 0 fills the unused tail so all stay in
        # lockstep across calls with different block_num.
        self.cross_device_flag = torch.ones(
            xdb_flag_slots, dtype=torch.int64, device=device
        )
        c_dt = cfg.combine_dtype  # combine output dtype
        c_elem = cfg.combine_elem_size
        if c_dt == torch.float4_e2m1fn_x2:  # fp4 combine outputs fp4 (hidden/2 B/token)
            self.combine_out = torch.zeros(
                max_tok_per_rank * (hidden_dim // 2), dtype=torch.int8, device=device
            )
        elif c_dt in _FP8_DTYPES:  # fp8 combine outputs fp8 (1 byte/elem)
            self.combine_out = torch.zeros(
                max_tok_per_rank * hidden_dim, dtype=torch.int8, device=device
            )
        else:
            self.combine_out = torch.zeros(
                max_tok_per_rank * hidden_dim,
                dtype=torch.int16 if c_elem == 2 else torch.int32,
                device=device,
            )
        self.combine_out_weights = torch.zeros(
            max_tok_per_rank * topk, dtype=torch.float32, device=device
        )

        arena = self.arena
        # Peer-wait deadline in steady-counter ticks (the device's wall clock
        # rate in kHz is ticks per ms), and the mask the kernels keep in the
        # arena; both absent when the waits are unbounded.
        fault_kwargs = {}
        if cfg.peer_wait_timeout_ms:
            from mori import cpp as mori_cpp

            self.peer_fault_mask = from_gpu_ptr(
                arena.local_ptr("fault_mask"), (cfg.world_size,), torch.int32
            )
            fault_kwargs = dict(
                peer_wait_ticks=int(cfg.peer_wait_timeout_ms)
                * mori_cpp.wall_clock_rate_khz(),
                off_fault_mask=arena.offset("fault_mask"),
            )
        # Distinct (block, warp) variants to precompile. With a per-token schedule
        # the op picks the best (block, warp) at runtime from cur_rank_num_token;
        # otherwise it is single-shot. Scatter combine is not schedule-tuned.
        dispatch_specs, combine_specs = self._specs_from(cfg)
        self._dispatch_specs = dispatch_specs
        self._combine_specs = combine_specs

        self._dispatch_kwargs = dict(
            rank=cfg.rank,
            npes=cfg.world_size,
            experts_per_rank=cfg.num_experts_per_rank,
            experts_per_token=topk,
            hidden_dim=hidden_dim,
            hidden_elem_size=elem_size,
            max_tok_per_rank=max_tok_per_rank,
            max_recv=recv_cap,
            off_tok_off=arena.offset("tok_off"),
            off_recv_num=arena.offset("recv_num"),
            off_tis=arena.offset("recv_to_src_token"),
            off_out_idx=arena.offset("out_idx"),
            off_out_wts=arena.offset("out_wts"),
            off_out_tok=arena.offset("disp_out"),
            off_out_scales=arena.offset("out_scales") if self._enable_scales else 0,
            scale_dim=cfg.scale_dim,
            scale_type_size=cfg.scale_type_size,
            fp4=is_fp4,
            **fault_kwargs,
        )
        # (block, warp) -> compiled dispatch / combine kernel.
        self._dispatch_variants = {
            (b, w): make_dispatch(
                block_num=b, warp_num_per_block=w, **self._dispatch_kwargs
            )
            for (b, w) in dispatch_specs
        }
        self._dispatch_replay_variants_raw = {}  # lazily compiled per (block, warp)
        if cfg.is_scatter:
            self._combine_variants = {
                (b, w): make_combine_scatter(
                    rank=cfg.rank,
                    npes=cfg.world_size,
                    experts_per_token=topk,
                    hidden_dim=hidden_dim,
                    hidden_elem_size=elem_size,
                    max_tok_per_rank=max_tok_per_rank,
                    max_recv=recv_cap,
                    block_num=b,
                    warp_num_per_block=w,
                    off_out_tok=arena.offset("out_tok"),
                    off_comb_inp=arena.offset("comb_inp"),
                    off_tis=arena.offset("recv_to_src_token"),
                    off_xdb_mem=arena.offset("cross_device_barrier"),
                    off_out_wts=arena.offset("out_wts"),
                    off_comb_wts=arena.offset("comb_wts"),
                    off_comb_scales=(
                        arena.offset("comb_scales") if cfg.fp8_blockwise else 0
                    ),
                    fp8_blockwise=cfg.fp8_blockwise,
                    quant_group=cfg.quant_group,
                    **fault_kwargs,
                )
                for (b, w) in combine_specs
            }
        else:
            self._combine_variants = {
                (b, w): make_combine(
                    rank=cfg.rank,
                    npes=cfg.world_size,
                    experts_per_token=topk,
                    hidden_dim=hidden_dim,
                    hidden_elem_size=cfg.combine_elem_size,
                    max_tok_per_rank=max_tok_per_rank,
                    max_recv=recv_cap,
                    block_num=b,
                    warp_num_per_block=w,
                    off_out_tok=arena.offset("out_tok"),
                    off_xdb_mem=arena.offset("cross_device_barrier"),
                    off_out_wts=arena.offset("out_wts"),
                    fp4=(cfg.combine_dtype == torch.float4_e2m1fn_x2),
                    **fault_kwargs,
                )
                for (b, w) in combine_specs
            }

        if cfg.enable_std_moe:
            # before the packed buffers are sized in the configured dtype
            assert elem_size == 2, "StdMoE convert path is bf16-only"
        self._alloc_local_buffers(cfg)
        self._local_expert_count = make_local_expert_count(
            rank=cfg.rank,
            experts_per_rank=cfg.num_experts_per_rank,
            experts_per_token=topk,
            block_num=cfg.dispatch_block_num,
            warp_num_per_block=cfg.warp_num_per_block,
        )

        if cfg.enable_std_moe:
            experts_per_rank = cfg.num_experts_per_rank
            max_tok_per_expert = self._max_tok_per_expert
            self._convert_dispatch = make_convert_dispatch_output(
                rank=cfg.rank,
                experts_per_rank=experts_per_rank,
                experts_per_token=topk,
                hidden_dim=hidden_dim,
                hidden_elem_size=elem_size,
                max_tok_per_expert=max_tok_per_expert,
                block_num=cfg.dispatch_block_num,
                warp_num_per_block=cfg.warp_num_per_block,
            )
            self._convert_combine = make_convert_combine_input(
                rank=cfg.rank,
                experts_per_rank=experts_per_rank,
                experts_per_token=topk,
                hidden_dim=hidden_dim,
                hidden_elem_size=elem_size,
                max_tok_per_expert=max_tok_per_expert,
                block_num=cfg.combine_block_num,
                warp_num_per_block=cfg.combine_warp_num_per_block,
            )
        self._kernels = KernelSet(
            dispatch={
                k: self._wrap_dispatch(k, replay=False) for k in self._dispatch_variants
            },
            combine={k: self._wrap_combine(k) for k in self._combine_variants},
            # Lazily compiled: building every replay variant eagerly would cost
            # each op a compile it usually never uses.
            dispatch_replay={
                k: self._wrap_dispatch(k, replay=True) for k in self._dispatch_variants
            },
            local_expert_count=self._run_local_expert_count,
            convert_dispatch=self._run_convert_dispatch if cfg.enable_std_moe else None,
            convert_combine=self._run_convert_combine if cfg.enable_std_moe else None,
            # FlyDSL stages combine's input on the host (see combine()).
            stages_in_kernel=False,
            capabilities=frozenset(
                {
                    "gather",
                    "scatter",
                    "quant",
                    "scales",
                    "replay",
                    "asymmetric_dtype",
                    "recv_cap",
                }
            ),
        )
        self._gate(self._kernels)
        self._closed = False
        self._sim_register()

    def _sim_register(self):
        """MORI_EP_SIM_ENABLE on a simulated runtime: its handlers for this op's kernels find it by
        these buffers and write its receive-side outputs."""
        from mori.ops.dispatch_combine import ep_sim_active

        self._sim_rt = ep_sim_active()
        if not self._sim_rt:
            return
        from mori import cpp as mori_cpp

        cfg = self.cfg
        # The ranks of a communicator create their ops in the same order.
        n = self.comm.__dict__.setdefault("_ep_sim_ops", itertools.count())
        mori_cpp.ep_sim_register_v2(
            f"v2.{hashlib.sha1(self.comm._uid).hexdigest()[:16]}.{next(n)}",
            cfg.rank,
            cfg.world_size,
            int(cfg.gpu_per_node or cfg.world_size),
            cfg.max_num_inp_token_per_rank,
            cfg.num_experts_per_token,
            cfg.num_experts_per_rank,
            self._recv_cap,
            self.arena.local_ptr("out_idx"),
            self.arena.local_ptr("recv_to_src_token"),
            [
                self.dispatch_barrier.data_ptr(),
                self.combine_barrier.data_ptr(),
                self.total_recv.data_ptr(),
                self.arena.local_ptr("out_idx"),
            ],
            float(cfg.dispatch_wire_nbytes),
            float(cfg.combine_wire_nbytes),
        )

    def recv_tokens(self):
        """Arena disp_out [max_recv, hidden] (dispatch dest / expert-GEMM input).
        Separate from out_tok, so combine's copy-in never overwrites it — the
        expert can read this in place without a defensive .clone().
        fp4 packs 2 e2m1 per float4_e2m1fn_x2 element -> last dim is hidden/2."""
        cols = self.cfg.hidden_dim // 2 if self.cfg.is_fp4 else self.cfg.hidden_dim
        return from_gpu_ptr(
            self.arena.local_ptr("disp_out"),
            (self._recv_cap, cols),
            self.cfg.dispatch_dtype,
        )

    def combine_in_view(self):
        """Symmetric buffer [max_recv, hidden] that gather-mode combine reads
        from via P2P.  Scatter mode uses a different staging layout (comb_inp)
        and cannot use this buffer.

        To skip the d2d copy inside combine(), write expert output directly
        into this view (e.g. point the GEMM output pointer here), then pass
        it as the ``input`` argument to combine().  combine() detects the
        matching data_ptr and elides the copy."""
        cdt = self.cfg.combine_dtype
        cols = (
            self.cfg.hidden_dim // 2
            if cdt == torch.float4_e2m1fn_x2
            else self.cfg.hidden_dim
        )
        return from_gpu_ptr(
            self.arena.local_ptr("out_tok"), (self._recv_cap, cols), cdt
        )

    def _run_convert_dispatch(self, *, total_recv):
        arena = self.arena
        self._convert_dispatch(
            arena.local_ptr("disp_out"),
            arena.local_ptr("out_idx"),
            arena.local_ptr("recv_to_src_token"),
            total_recv.data_ptr(),
            self.packed_x.data_ptr(),
            self.packed_count.data_ptr(),
            self.packed_src.data_ptr(),
            self.slot_map.data_ptr(),
            fx.Stream(torch.cuda.current_stream()),
        )

    def _run_convert_combine(self, *, total_recv):
        arena = self.arena
        self._convert_combine(
            arena.local_ptr("out_tok"),
            arena.local_ptr("out_wts"),
            total_recv.data_ptr(),
            self.packed_x.data_ptr(),
            self.slot_map.data_ptr(),
            fx.Stream(torch.cuda.current_stream()),
        )

    def recv_weights(self):
        """Arena out_wts as [max_recv, topk] f32 (forwarded per-token weights)."""
        return from_gpu_ptr(
            self.arena.local_ptr("out_wts"),
            (self._recv_cap, self.cfg.num_experts_per_token),
            torch.float32,
        )

    def recv_indices(self):
        """Arena out_idx as [max_recv, topk] i32 (forwarded expert indices)."""
        return from_gpu_ptr(
            self.arena.local_ptr("out_idx"),
            (self._recv_cap, self.cfg.num_experts_per_token),
            torch.int32,
        )

    def recv_scales(self):
        """Forwarded per-token scales as opaque i32 dwords [max_recv, scale_num_i32],
        or None if built without scales."""
        if not self._enable_scales:
            return None
        return from_gpu_ptr(
            self.arena.local_ptr("out_scales"),
            (self._recv_cap, self._scale_num_i32),
            torch.int32,
        )

    # -- kernel adapters: FlyDSL's positional convention -> the base's named one --

    def _wrap_dispatch(self, spec, *, replay):
        """One dispatch variant, callable the way ep_backend expects.

        Everything the base does not know about -- the window handle, the
        counters, the barrier, rank, the stream -- is captured here.
        """

        def run(*, input, indices, weights, scales, dest_map, num_tokens):
            if replay:
                kern = self._dispatch_replay_variants_raw.get(spec)
                if kern is None:
                    kern = self._dispatch_replay_variants_raw[spec] = make_dispatch(
                        replay=True,
                        block_num=spec[0],
                        warp_num_per_block=spec[1],
                        **self._dispatch_kwargs,
                    )
            else:
                kern = self._dispatch_variants[spec]
            kern(
                self.arena.handle,
                input.data_ptr(),
                indices.data_ptr(),
                weights.data_ptr() if weights is not None else 0,
                dest_map.data_ptr(),
                self.dest_pe_counter.data_ptr(),
                self.dispatch_barrier.data_ptr(),
                self.total_recv.data_ptr(),
                (
                    scales.data_ptr()
                    if (scales is not None and self._enable_scales)
                    else 0
                ),
                self.cfg.rank,
                num_tokens,
                fx.Stream(torch.cuda.current_stream()),
            )

        return run

    def _wrap_combine(self, spec):
        # want_weights is accepted and ignored: the FlyDSL combine kernels take
        # out_weights unconditionally with no null gate, so the fold always runs.
        # The base still returns None when it was not asked for.
        def run(*, input, dest_map, total_recv, num_tokens, want_weights=False):
            self._combine_variants[spec](
                self.arena.handle,
                dest_map.data_ptr(),
                self.combine_barrier.data_ptr(),
                self.cross_device_flag.data_ptr(),
                total_recv.data_ptr(),
                self.combine_out.data_ptr(),
                self.combine_out_weights.data_ptr(),
                self.cfg.rank,
                num_tokens,
                fx.Stream(torch.cuda.current_stream()),
            )

        return run

    def _run_local_expert_count(self, *, total_recv, out):
        self._local_expert_count(
            self.arena.local_ptr("out_idx"),
            total_recv.data_ptr(),
            out.data_ptr(),
            fx.Stream(torch.cuda.current_stream()),
        )
