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
"""``MegaMoeOp``: an expert-parallel MoE layer (dispatch, GEMM1 + SiLU, GEMM2, combine) in one
persistent kernel launch over cco SDMA, gfx950.

Every rank owns ``experts / world_size`` experts. A call takes this rank's tokens, sends each
one (quantised once to 1x32 MX fp8) to the ranks of its top-k experts with the copy engines,
runs GEMM1 (+SiLU, fp8 quant) and GEMM2 on the rows that land here, sends each row back to its
token's rank, and returns the top-k weighted sum. The phases overlap inside the one launch:
GEMM1 tiles start as their rows land, GEMM2 starts on the row tiles GEMM1 has finished, and the
return puts leave while GEMM2 still computes. See ``README.md``.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.tensor_utils import from_gpu_ptr

from . import dispatch as _dispatch
from . import fused as _fused
from . import gemm1 as _gemm1
from . import gemm2 as _gemm2
from . import lever2 as _lever2
from ._vendor.tensor_shim import _run_compiled
from .dispatch import Arena, Stage1SdmaPrepare, sched_lds_words
from .stage2 import CDONE_STRIDE, MIN_SBM, WAVE, ArenaLayout, _align, build_combine
from .route_state import (
    ROUTE_LUT_SLOTS,
    ROUTE_STATE_HDR,
    LplbPolicy,
    make_route_state as _make_route_state,
    set_lplb_policy as _set_lplb_policy,
)
from .telemetry import (
    DEFAULT_TEL_RING,
    AsyncTelemetryReporter,
    CallTelemetry,
    drain_ring_buffer,
    tel_buffer_words,
)
from .weights import MegaMoeWeights

#: GEMM1 tile loop changes of example 13's ``--tile-opt``, per sort block (rows per M tile)
_TILE_OPT = dict(
    hoist_prologue=True, kpipe=1, a_dbuf=1, xcd_order=True, xcd_steal=2, fin_off=True
)
#: at 128 rows an expert's tail tile runs 32 or 64 rows of MFMAs when the rest is padding (aiter's short and
#: mid tails): -40 to -60 us at 4096 tokens per rank, -40 us of GEMM1 at 8192
_TILE_OPT_SBM = {
    128: dict(sa_pack=True, epi_remat=1, short_rows=32, mid_rows=64),
    64: dict(kunroll=2),
}

#: rows of one stage1 put, and how many of each run the prepare puts before GEMM1 starts
_CHUNK_ROWS = 256
_EARLY_CHUNKS = 2
#: sort tiles per stage2 return put
_CHUNK_TILES = 16
#: the compact receive capacity's padding unit (aiter's ``capacity_tile_m``)
_UNIT = 128
#: GEMM1's columns per tile
_TILE_N = 512
_FP8_ROW_GROUP = 32
#: per-rank VMM an instance needs besides its two windows: the two device communicators' resource windows and
#: the rounding of every allocation to the VMM granularity (``vmm_bytes_for``)
_VMM_EXTRA = 512 << 20


def _sort_block_m_for(tokens: int) -> int:
    """GEMM1's rows per M tile (and GEMM2's sort tile) for a call of ``tokens`` per rank: 64 up to
    1024, 128 above. With the short tail tiles (``_TILE_OPT_SBM``) 128 pays from 2048 (-20 us
    there); at 1024 it is 30 us slower."""
    return 64 if tokens <= 1024 else 128


def _pad_skip_for(tokens: int) -> bool:
    """Whether GEMM2 skips the MFMAs of a tile's padding rows (``pad_skip``): it slows a full tile by
    ~5%, so it pays where many 256-row tiles are mostly padding (up to 2048 tokens per rank).
    """
    return tokens <= 2048


def _inv_pipe_for(tokens: int) -> bool:
    """Whether GEMM2's comm waves push the peers' inv entries between the return puts (pays where
    the return transfer bounds the call: measured at 8192 tokens per rank)."""
    return tokens > 4096


class _Stage1Tables(NamedTuple):
    """The receiver's expert-major tables the layout writes, GEMM1 reads and GEMM2 reads back."""

    nvm: int
    sorted_expert_ids: torch.Tensor
    tile_row_base: torch.Tensor
    tile_input_base: torch.Tensor
    num_valid: torch.Tensor
    srcmap: torch.Tensor
    wts: torch.Tensor
    expert_tile_end: torch.Tensor
    max_expert_tiles: torch.Tensor
    out: torch.Tensor
    out_scale: torch.Tensor


def _receive_rows(world_size: int, max_tok: int, topk: int, epr: int) -> int:
    """Expert-major rows a rank can receive in one call: every (source token, k) plus the padding
    that rounds each expert's section up to a sort block."""
    return world_size * max_tok * topk + (epr + 2) * _UNIT


def _stage1_tables(world_size, max_tok, topk, epr, inter, device) -> _Stage1Tables:
    nvm = _receive_rows(world_size, max_tok, topk, epr)
    blocks = -(-nvm // 32)
    i32 = dict(dtype=torch.int32, device=device)
    prows = -(-nvm // 256) * 256
    pcols = -(-(inter // 32) // 8) * 8
    return _Stage1Tables(
        nvm=nvm,
        sorted_expert_ids=torch.zeros(blocks, **i32),
        tile_row_base=torch.zeros(blocks, **i32),
        tile_input_base=torch.zeros(blocks, **i32),
        num_valid=torch.zeros(2, **i32),
        srcmap=torch.zeros(nvm, **i32),
        wts=torch.zeros(nvm, dtype=torch.float32, device=device),
        expert_tile_end=torch.zeros(epr, **i32),
        max_expert_tiles=torch.zeros(1, **i32),
        out=torch.zeros((nvm, inter), dtype=torch.float8_e4m3fn, device=device),
        out_scale=torch.zeros(prows * pcols + inter, dtype=torch.uint8, device=device),
    )


def _stage2_layout(
    world_size, max_tok, topk, hidden, send_slack
) -> tuple[ArenaLayout, int]:
    """The return window ``[ S | R | inv | sig | flags | done | counter ]`` and the byte offset of
    ``comb_inp`` behind it (the rows past the end of ``S``)."""
    row_bytes = hidden + hidden // _FP8_ROW_GROUP
    slot_cap = max_tok * topk
    recv_rows = _align(slot_cap)
    fit = ((1 << 31) - 1 - recv_rows * row_bytes) // row_bytes // 128 * 128
    send_rows = min(_align(int(slot_cap * send_slack)), fit)
    if send_rows < 128:
        raise ValueError(f"max_tok={max_tok} leaves no room for the send buffer")
    lay = ArenaLayout(world_size, send_rows, recv_rows, row_bytes, slot_cap)
    lay.check()
    return lay, -(-lay.total_bytes // 256) * 256


def _stage1_arena(world_size, max_tok, hidden, topk, epr, head_rows) -> Arena:
    return Arena(
        world_size,
        max_tok,
        hidden,
        _CHUNK_ROWS,
        topk,
        epr,
        _EARLY_CHUNKS,
        head_rows=head_rows,
    )


def _sbm_fits(arena: Arena, sbm: int) -> bool:
    """Whether GEMM1's ready-first scheduler fits at ``sbm``: it keeps one word per M tile of the
    receive capacity in the comm workgroup's LDS pool (``gemm1.pool_bytes``)."""
    tiles = -(-arena.max_routes // sbm)
    return 4 * sched_lds_words(tiles, _TILE_OPT["xcd_order"]) <= _gemm1.pool_bytes(
        sbm, _TILE_N
    )


def _default_head_rows(max_tok: int) -> int:
    """Rows of the first put of each run: 128 pays at 2048 tokens per rank (the first GEMM1 tiles
    start sooner); at 1024 the later tiles wait on data, at 4096 and up the data lands before the
    layout ends."""
    return 128 if max_tok == 2048 else 0


@functools.cache
def _build_probe(rank: int, world_size: int):
    """Self-test kernel: wave ``p`` puts 64 bytes from this rank's window to peer ``p``'s, at
    ``dst + 64 * rank``, and waits for the copy (no signal)."""
    import mori.cco.device.flydsl as cco

    @flyc.kernel(
        name=f"mega_moe_probe_p{world_size}_r{rank}", known_block_size=[512, 1, 1]
    )
    def probe(dev_comm: fx.Int64, win: fx.Int64, src: fx.Int64, dst: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        if (
            (wave < fx.Int32(world_size))
            & (wave != fx.Int32(rank))
            & (lane == fx.Int32(0))
        ):
            sdma = cco.DevComm(dev_comm).sdma()
            sdma.put(
                wave,
                win,
                dst + fx.Int64(64 * rank),
                win,
                src,
                fx.Int64(64),
                0,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
            )
            sdma.quiet(wave)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stream: fx.Stream,
    ):
        probe(dev_comm, win, src, dst).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch


class _Build(NamedTuple):
    fused: object
    g1_kwargs: dict


class MegaMoeOp:
    """An EP MoE layer in one launch: SDMA dispatch, GEMM1 (+SiLU), GEMM2 and SDMA combine.

    Weights are MX fp4 (1x32 e8m0 scales), activations are quantised to 1x32 MX fp8 inside
    the layer (a8w4); the output is bf16. One instance serves any token count from 0 to ``m_max``
    per rank, and every MoE layer of a shape: the weights can be bound at construction or passed per
    call. It owns two cco windows, which cannot grow.

    Collective: every rank constructs it with the same shape and calls it the same number of
    times, in the same order, with the same layer's ``expert_weights`` in a given call (a
    mismatch gives wrong output, silently). Every rank needs its own token count only (it may
    differ per rank, and may be 0). Without ``out=`` the result aliases the operator's buffer and
    the next call overwrites it.

    Experts: ids are physical expert slots. Rank ``r`` owns ``[r * experts / world, (r + 1) *
    experts / world)``, and its weights hold exactly those, in order. With EPLB or redundant
    experts, the caller maps logical ids to physical slots before the call, and ``experts`` is
    the physical count.

    Concurrency: calls on one instance must not overlap, and neither may calls of two instances
    on different streams (each call is a persistent grid that waits for the peers' grids), so
    two-batch overlap of two layer calls is not possible. A kernel that waits on this one must
    not run at the same time either.

    Failure: the kernel waits for its peers without a time limit. If a rank raises before its
    launch (a refused input, an OOM) or dies, the other ranks wait in the kernel for good, and
    nothing recovers the communicator: treat an exception from a call as fatal for the
    communicator. There is no peer-wait timeout yet.

    SDMA queues: the op creates two device communicators that ask for one SDMA queue per peer.
    A communicator's queue count is fixed by the first device communicator that asks for
    queues, so an op that needs more queues on the same communicator must be created first.
    """

    # fmt: off
    def __init__(self, comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 expert_weights: MegaMoeWeights | None = None, swiglu_limit: float | None = None,
                 send_slack: float = 4.0, telemetry: bool = False,
                 telemetry_ring: int = DEFAULT_TEL_RING, _head_rows: int | None = None):
        # fmt: on
        """``m_max``: the most tokens a rank passes in one call, a power of two up to 32768 (the
        windows are sized for it; token indices are packed with ``log2(m_max)`` bits). ``expert_weights``: this
        rank's experts (global ids ``rank * epr ...``) as :func:`mori.ops.mega_moe.preshuffle_weights`
        returns them, bound to the instance; ``None`` binds none and every call passes its layer's
        ``expert_weights=``. ``swiglu_limit``: ``None`` for plain SwiGLU, ``L > 0`` clamps the
        SwiGLU inputs (DeepSeek V4); it is compiled into the kernels, so one instance serves the
        layers of one limit. ``send_slack``: the return send buffer holds this many times
        ``m_max * topk`` rows; rows past it take a slower path (CU stores into the token rank's
        window). ``_head_rows`` (tuning, not API): rows of the first dispatch put of each run."""
        self._closed = True  # a failed constructor leaves close() a no-op
        self.prep = None
        self.mem = self.win = self.dev_comm = None
        self._builds: dict[tuple, _Build] = {}
        self._route_update = {}

        world, rank = comm.nranks, comm.rank
        if not 2 <= world <= 8:
            raise ValueError(f"MegaMoeOp needs 2-8 ranks in one node, got {world}")
        if experts % world:
            raise ValueError(f"experts={experts} must divide evenly over {world} ranks")
        epr = experts // world
        if epr > 64:
            raise ValueError(f"at most 64 experts per rank, got {epr}")
        if not 1 <= topk <= 16:
            raise ValueError(f"topk must be in [1, 16], got {topk}")
        if hidden % 256 or inter % 256:
            raise ValueError(f"hidden={hidden} and inter={inter} must be multiples of 256")
        if m_max < 1 or m_max & (m_max - 1):
            raise ValueError(f"m_max must be a power of two, got {m_max}")
        if m_max > 1 << 15:
            raise ValueError(f"m_max must be at most {1 << 15}, got {m_max}")
        if swiglu_limit is not None and not swiglu_limit > 0:
            raise ValueError(f"swiglu_limit must be None (no clamp) or > 0, got {swiglu_limit}")
        self.comm, self.rank, self.world_size = comm, rank, world
        self.experts, self.epr, self.topk = experts, epr, topk
        self.hidden, self.inter = hidden, inter
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.telemetry_enabled = bool(telemetry)
        self._tel_ring = int(telemetry_ring) if self.telemetry_enabled else 0
        self._tel_ring_mask = (self._tel_ring - 1) if self.telemetry_enabled else 0
        if self.telemetry_enabled:
            tel_buffer_words(self._tel_ring)
        self._tel_buf: torch.Tensor | None = None
        self._tel_reporter: AsyncTelemetryReporter | None = None
        # Token indices are packed with ``log2(max_tok)`` bits; the windows hold at least 16 rows.
        self.m_max = m_max
        self.max_tok = max(16, m_max)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_cu = torch.cuda.get_device_properties(self.device).multi_processor_count
        if self.num_cu > 256:
            raise ValueError(f"at most 256 CUs, got {self.num_cu}")
        self._weights = None if expert_weights is None else self._bind(expert_weights)
        head_rows = _default_head_rows(self.max_tok) if _head_rows is None else int(_head_rows)
        arena = _stage1_arena(world, self.max_tok, hidden, topk, epr, head_rows)
        if not _sbm_fits(arena, 128):
            raise ValueError(
                f"m_max={m_max} is too large for topk={topk}, hidden={hidden} on {world} ranks: "
                "GEMM1's tile table does not fit in LDS"
            )
        # Small calls use 64-row tiles, unless the capacity has too many tiles for them.
        self._sbm64 = _sbm_fits(arena, 64)

        try:
            # Stage1: dispatch window, counters and the receiver's tables.
            self.prep = Stage1SdmaPrepare(
                comm, experts=experts, topk=topk, hidden=hidden, max_tok=self.max_tok,
                chunk_rows=_CHUNK_ROWS, early_chunks=_EARLY_CHUNKS, head_rows=head_rows,
                num_cu=self.num_cu,
            )
            a = self.prep.arena
            self.window = from_gpu_ptr(self.prep.mem.ptr, (2 * a.n_rows, a.row_bytes), torch.uint8)
            self.tables = _stage1_tables(world, self.max_tok, topk, epr, inter, self.device)

            # Stage2: the return window (with comb_inp behind it) and its own device communicator,
            # so its SDMA signal counters are not the dispatch's.
            self.layout, self.off_comb = _stage2_layout(world, self.max_tok, topk, hidden, send_slack)
            self.comb_bytes = self.layout.slot_cap * self.layout.row_bytes
            self.mem = comm.alloc_mem(self.off_comb + self.comb_bytes)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            from_gpu_ptr(self.mem.ptr, (self.mem.size,), torch.uint8).zero_()
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = 1
            self.dev_comm = comm.create_dev_comm(reqs)
            for dc in (self.prep.dev_comm, self.dev_comm):
                if getattr(dc, "sdma_num_queue", 1) < 1:
                    raise RuntimeError(
                        "MegaMoeOp needs an SDMA queue per peer but the communicator has none: "
                        "build mori with BUILD_CCO_SDMA=ON and set MORI_ENABLE_SDMA=1"
                    )
                if dc.lsa_size != world:
                    raise RuntimeError(
                        f"MegaMoeOp needs every rank in one LSA domain (one node); "
                        f"lsa_size={dc.lsa_size}, world_size={world}"
                    )
            i32 = dict(dtype=torch.int32, device=self.device)
            lay = self.layout
            # -1: no row for this slot; the combine puts it back after reading.
            self.inv = from_gpu_ptr(self.mem.ptr + lay.off_inv, (lay.slot_cap,), torch.int32)
            self.inv.fill_(-1)
            # Each peer's comb_inp, by LSA rank (GEMM2 stores rows past the end of S there).
            dc = self.dev_comm
            self.p2p_comb = torch.tensor(
                [self.mem.ptr + self.off_comb + (p - dc.lsa_rank) * dc.per_rank_size for p in range(world)],
                dtype=torch.int64, device=self.device,
            )
            # Each peer's 4-slot physical-expert count ring buffer in Stage1 symmetric memory.
            dc_prep = self.prep.dev_comm
            self.p2p_phys_cnt = torch.tensor(
                [self.prep.mem.ptr + a.off_phys_cnt + (p - dc_prep.lsa_rank) * dc_prep.per_rank_size for p in range(world)],
                dtype=torch.int64, device=self.device,
            )
            max_tiles = self.tables.nvm // MIN_SBM + 2
            self.cdone = torch.zeros((max_tiles + 1) * CDONE_STRIDE, **i32)
            # [rows past the end of S, rows outside their closed-form run], read by stats()
            self.pf_counters = torch.zeros(4, **i32)
            self.combine_fin = torch.zeros(1, **i32)
            # No fanout pairs: GEMM2's pair config and the stage1 parity that selects an entry.
            self.pair_cfg = torch.zeros(2 * world, **i32)
            self.parity = torch.zeros(1, **i32)
            self.out = torch.empty(self.max_tok * hidden, dtype=torch.bfloat16, device=self.device)
            self.total_segments = world * epr + world
            self.comb_blocks = 2 * self.num_cu
            opt = -(-self.max_tok // self.comb_blocks) * topk <= 2 * WAVE
            self._combine = build_combine(
                layout=lay, rank=rank, hidden=hidden, topk=topk, quant="fp8_blockwise_1x32",
                signal_mode="remote", p2p_fallback=True, opt=opt,
                tel_ring_mask=self._tel_ring_mask,
            )
            # GEMM2 in GEMM1's tail: per-row-tile ready counters, zeroed by every call.
            # GEMM2's row tiles are over the rows this rank RECEIVES (a token with several experts here is
            # several rows): sized like the stage1 tables, not by the source tokens
            self.l2_bmx = _lever2.l2_bmx(self.tables.nvm, epr)
            self.l2_state = torch.zeros(_lever2.l2_words(self.l2_bmx), **i32)
            self.hbar = torch.zeros(_fused.hbar_words(self.num_cu), **i32)
            self.stamps = torch.zeros(self.num_cu * _fused.STAMP_W, dtype=torch.int64, device=self.device)
            if self.telemetry_enabled:
                self._tel_buf = torch.zeros(
                    tel_buffer_words(self._tel_ring), dtype=torch.int64, device=self.device
                )
                self._tel_buf[1] = self._tel_ring_mask
            self._tab = self._make_table()
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    # --- sizing -------------------------------------------------------------------------------

    @staticmethod
    def window_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int,
                         send_slack: float = 4.0, _head_rows: int | None = None) -> int:
        """Bytes of the two windows the constructor allocates. To size the communicator, use
        :meth:`vmm_bytes_for`, which adds the device communicators' resources."""
        if m_max < 1 or m_max & (m_max - 1):
            raise ValueError(f"m_max must be a power of two, got {m_max}")
        max_tok = max(16, m_max)
        head = _default_head_rows(max_tok) if _head_rows is None else int(_head_rows)
        epr = experts // world_size
        a = _stage1_arena(world_size, max_tok, hidden, topk, epr, head)
        lay, off_comb = _stage2_layout(world_size, max_tok, topk, hidden, send_slack)
        return a.total_bytes + off_comb + lay.slot_cap * lay.row_bytes

    @staticmethod
    def vmm_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int,
                      send_slack: float = 4.0, _head_rows: int | None = None) -> int:
        """The ``per_rank_vmm`` for ``Communicator.init`` that one instance needs: its two windows
        (:meth:`window_bytes_for`) plus its two device communicators' resource windows and the
        rounding of each allocation to the VMM granularity. Add the needs of every other operator
        alive on the same communicator."""
        return MegaMoeOp.window_bytes_for(
            world_size, experts=experts, topk=topk, hidden=hidden, m_max=m_max,
            send_slack=send_slack, _head_rows=_head_rows,
        ) + _VMM_EXTRA

    # --- builds -------------------------------------------------------------------------------

    def _g1_kwargs(self, sbm: int, route_lut_slots: int = 0) -> dict:
        kw = dict(
            model_dim=self.hidden, inter_dim=self.inter, expert_offset=self.rank * self.epr,
            sort_block_m=sbm, tile_n=_TILE_N, tile_k=256, num_waves=8, pipe_weights=True,
            mfma_amajor=True, swizzle_a=True, async_a_copy=True, use_tile_resource=True,
            waves_per_eu_hint=2, b_cache_modifier=0, swiglu_limit=self.swiglu_limit or 0.0,
            num_cu=self.num_cu, ready_first=True, device_arm=True,
            l2_state=self.l2_state.data_ptr(), l2_bmx=self.l2_bmx,
            tel_ring_mask=self._tel_ring_mask,
            prep_route_lut_slots=route_lut_slots,
        )
        kw.update(_TILE_OPT)
        kw.update(_TILE_OPT_SBM[sbm])
        return kw

    def _gemm1_args(self, x, ids, wts, w: MegaMoeWeights, kw, route_state=None):
        t, prep = self.tables, self.prep
        fuse = prep.fused_layout_args(t)
        fuse["prepare"] = prep.fused_prepare_args(x, ids, wts, route_state=route_state)
        return _gemm1.run_gemm1_sdma(
            t.out, self.window.view(torch.float8_e4m3fn), w.w1, w.w1_scale, t.tile_row_base,
            t.tile_input_base, t.sorted_expert_ids, t.num_valid, t.out_scale, prep.rowmap, t.nvm,
            None, prep=prep, fuse=fuse, collect=True, tel_buf=self._tel_buf, **kw,
        )

    def _key(self, tokens: int, route_lut_slots: int = 0) -> tuple[int, bool, bool, int]:
        """The build a call of ``tokens`` uses: (sbm, ``inv_pipe``, ``pad_skip``, ``route_lut_slots``)."""
        return self._sort_block_m(tokens), _inv_pipe_for(tokens), _pad_skip_for(tokens), int(route_lut_slots)

    def _build(self, key: tuple[int, bool, bool, int], x, ids, wts, w, route_state=None) -> _Build:
        b = self._builds.get(key)
        if b is not None:
            return b
        sbm, inv_pipe, pad_skip, rlut_slots = key
        kw = self._g1_kwargs(sbm, route_lut_slots=rlut_slots)
        info1, _ = self._gemm1_args(x, ids, wts, w, kw, route_state=route_state)
        g2 = _gemm2.compile_gemm2_8wave_sdma(
            K=self.inter, N=self.hidden, experts=self.epr, topk=self.topk, npes=self.world_size,
            max_tok=self.max_tok, recv_cap=self.world_size * self.max_tok, SBM=sbm, rank=self.rank,
            layout=self.layout, chunk_tiles=_CHUNK_TILES, grid_ctas=self.num_cu,
            comb_bytes=self.comb_bytes, plan_free=True, total_segments=self.total_segments,
            inv_pipe=inv_pipe, pad_skip=pad_skip, a_skip=True, l2_state=self.l2_state.data_ptr(),
            l2_bmx=self.l2_bmx,
        )
        info2 = _gemm2.BUILT[id(g2)]
        launch = _fused.compile_fused(
            info1, info2, _fused.kernel_of(self._combine), num_cu=self.num_cu,
            l2=dict(state=self.l2_state.data_ptr(), words=self.l2_state.numel()), rank=self.rank,
            tel_ring_mask=self._tel_ring_mask,
            route_lut_slots=rlut_slots,
        )
        b = self._builds[key] = _Build(launch, kw)
        return b

    def _make_table(self) -> torch.Tensor:
        """GEMM2's and the combine's scalars, the int64 table the kernel reads after its stage1
        phase (``fused.G2_TAB`` order). Built once: the kernel writes the two per-call entries
        (``c_out``, ``c_tokens``) from its arguments."""
        t, lay = self.tables, self.layout
        vals = dict(
            c_m=(t.nvm + 255) // 256 * 256, tile_end=t.expert_tile_end.data_ptr(),
            stids=t.srcmap.data_ptr(), sweights=t.wts.data_ptr(), trb=t.tile_row_base.data_ptr(),
            num_valid=t.num_valid.data_ptr(), out_row=self.prep.pf.data_ptr(),
            send_base=self.mem.ptr + lay.off_s, dev_comm=self.dev_comm.ptr, win=self.win.handle,
            cdone=self.cdone.data_ptr(), tile_base=self.pair_cfg.data_ptr(),
            cursor=self.parity.data_ptr(), idx_send=self.pf_counters.data_ptr(),
            c_win=self.win.handle, c_inv=self.inv.data_ptr(), c_out=0,
            c_comb_inp=self.mem.ptr + self.off_comb, c_fin=self.combine_fin.data_ptr(),
            c_dev_comm=self.dev_comm.ptr, c_nblocks=self.comb_blocks, c_tokens=0,
            stamp=self.stamps.data_ptr(),
            tel=self._tel_buf.data_ptr() if self._tel_buf is not None else 0,
        )
        return torch.tensor([int(vals[k]) for k in _fused.G2_TAB], dtype=torch.int64, device=self.device)

    # --- the call -----------------------------------------------------------------------------

    def make_route_state(
        self,
        log2phy: torch.Tensor,
        replica_count: torch.Tensor,
        *,
        policy: LplbPolicy | None = None,
        **policy_kwargs,
    ) -> torch.Tensor:
        """Create a static per-layer ``route_state`` buffer with embedded runtime LPLB policy."""
        return _make_route_state(
            log2phy.to(self.device),
            replica_count.to(self.device),
            world_size=self.world_size,
            policy=policy,
            **policy_kwargs,
        )

    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, *,
                 expert_weights: MegaMoeWeights | None = None, out: torch.Tensor | None = None,
                 route_state: torch.Tensor | None = None,
                 route_mode: str | None = None,
                 stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        """``x`` bf16 ``[T, hidden]``, ``topk_weights`` fp32 ``[T, topk]`` and ``topk_ids`` int32
        ``[T, topk]`` (global expert ids; ``-1`` = no expert: the slot adds nothing, a token of only
        ``-1`` gets zeros; ids >= ``experts`` are undefined), ``0 <= T <= m_max``, all on the
        instance's device, which must be the current device. Returns bf16 ``[T, hidden]``: the
        top-k weighted sum of the experts' outputs (a ``routed_scaling_factor`` must be folded into
        ``topk_weights``).

        ``expert_weights``: this call's layer (:func:`preshuffle_weights`), instead of the bound
        one; every rank passes the same layer. ``out``: a caller-owned contiguous bf16
        ``[T, hidden]`` to write; without it the result is a view of the instance's buffer,
        overwritten by the next call. ``stream``: where to issue (default: the device's current
        stream). The first call in a range of T compiles a kernel variant: call :meth:`warmup`
        first, at load time and before capturing a CUDA graph. Then any T and ``out`` can be
        captured."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(
                f"the current device is cuda:{torch.cuda.current_device()}, this MegaMoeOp is on {self.device}"
            )
        w = self._weights if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        tokens = self._check_inputs(x, topk_ids, topk_weights)
        if out is None:
            out_view = self.out[: tokens * self.hidden].view(tokens, self.hidden)
        else:
            if out.dtype != torch.bfloat16 or tuple(out.shape) != (tokens, self.hidden) or not out.is_contiguous():
                raise ValueError(f"out must be a contiguous bf16 [{tokens}, {self.hidden}]")
            if out.device != self.device:
                raise ValueError(f"out must be on {self.device}, got {out.device}")
            out_view = out
        rlut_slots = 0
        if route_state is not None:
            if route_state.dtype != torch.int32 or route_state.ndim != 1 or not route_state.is_contiguous():
                raise ValueError("route_state must be a contiguous 1D int32 tensor from make_route_state()")
            if route_state.numel() < ROUTE_STATE_HDR or route_state.device != self.device:
                raise ValueError(f"route_state must be on {self.device} with >= {ROUTE_STATE_HDR} elements")
            rlut_slots = ROUTE_LUT_SLOTS
        b = self._build(self._key(tokens, rlut_slots), x, topk_ids, topk_weights, w, route_state=route_state)
        _, args1 = self._gemm1_args(x, topk_ids, topk_weights, w, b.g1_kwargs, route_state=route_state)
        out_ptr = self.out.data_ptr() if out is None else out.data_ptr()
        args2 = [
            self.tables.out.view(torch.uint8).view(-1), w.w2.view(-1), self.tables.out_scale,
            w.w2_scale.view(-1), fx.Int64(self.p2p_comb.data_ptr()), fx.Int64(self._tab.data_ptr()),
        ]
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        _run_compiled(
            b.fused, *args1, *args2, fx.Int64(self.hbar.data_ptr()), fx.Int64(out_ptr | tokens << 48),
            fx.Stream(st.cuda_stream),
        )
        if route_state is not None:
            if route_mode is not None:
                rmode = ("decode" if tokens <= 128 else "prefill") if route_mode == "auto" else route_mode
                _set_lplb_policy(route_state, algo=rmode, sbm=self._sort_block_m(tokens))
            ru = self._route_update.get("runtime")
            if ru is None:
                ru = _dispatch.compile_route_state_update(
                    npes=self.world_size,
                    epr=self.epr,
                    phys_cnt_stride=self.prep.arena.phys_cnt_stride,
                    num_slots=ROUTE_LUT_SLOTS,
                    mode="runtime",
                )
                self._route_update["runtime"] = ru
            _run_compiled(
                ru,
                fx.Int64(route_state.data_ptr()),
                fx.Int64(self.p2p_phys_cnt.data_ptr()),
                fx.Int64(self.prep.expected.data_ptr()),
                fx.Stream(st.cuda_stream),
            )
        if self._tel_reporter is not None:
            self._tel_reporter.maybe_snapshot(st)
        return out_view

    def _sort_block_m(self, tokens: int) -> int:
        """Rows per GEMM1 M tile for a call of ``tokens``: :func:`_sort_block_m_for`, but 128 when
        64-row tiles of this instance's capacity do not fit GEMM1's LDS table (a large
        ``m_max``)."""
        sbm = _sort_block_m_for(tokens)
        return 128 if sbm == 64 and not self._sbm64 else sbm

    def warmup(self, *, expert_weights: MegaMoeWeights | None = None, use_route_state: bool = False) -> None:
        """Compile every kernel variant a call of this instance can use (up to four, by token
        count), so that no call compiles while serving or inside a CUDA graph capture. Collective:
        it makes one call per variant, with every id ``-1`` (nothing routed), so every rank calls it
        at the same point. Uses ``expert_weights`` or the bound weights."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        w = self._weights if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        first: dict[tuple, int] = {}
        rlut_slots = ROUTE_LUT_SLOTS if use_route_state else 0
        dummy_state = (
            self.make_route_state(
                torch.zeros((1, 1), dtype=torch.int32, device=self.device),
                torch.ones((1,), dtype=torch.int32, device=self.device),
            )
            if use_route_state
            else None
        )
        for tokens in range(1, self.m_max + 1):
            first.setdefault(self._key(tokens, rlut_slots), tokens)
        for tokens in first.values():
            x = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            ids = torch.full((tokens, self.topk), -1, dtype=torch.int32, device=self.device)
            wts = torch.zeros((tokens, self.topk), dtype=torch.float32, device=self.device)
            self(x, wts, ids, expert_weights=w, route_state=dummy_state)
        torch.cuda.synchronize(self.device)

    def stats(self, reset: bool = True) -> dict[str, int]:
        """Counters over the calls since the last reset (every layer this instance served). Waits
        for the device.

        ``p2p_rows``: expert rows that went past the end of the return send buffer and took the
        CU-store path. Nothing is dropped; a large count means ``send_slack`` is small for the
        routing. ``misplaced_rows``: rows outside the run their closed form placed them in. It is
        0 unless the layout has a bug (the tests check it)."""
        torch.cuda.synchronize(self.device)
        rows, bad = (int(v) for v in self.pf_counters[:2].tolist())
        if reset:
            self.pf_counters.zero_()
        return {"p2p_rows": rows, "misplaced_rows": bad}

    def attach_telemetry_reporter(self, **kwargs) -> AsyncTelemetryReporter:
        """Create, attach, and return an :class:`AsyncTelemetryReporter` for this instance.

        When attached, each call schedules a non-blocking D2H snapshot on a dedicated side stream
        (skipped during CUDA graph capture or while a previous snapshot is still in flight)."""
        if not self.telemetry_enabled or self._tel_buf is None:
            raise RuntimeError("telemetry is disabled: construct MegaMoeOp(..., telemetry=True)")
        if self._tel_reporter is not None:
            self._tel_reporter.stop()
        self._tel_reporter = AsyncTelemetryReporter(
            self._tel_buf, rank=self.rank, world_size=self.world_size, **kwargs
        )
        return self._tel_reporter

    def read_telemetry(self, last_seq: int = 0) -> tuple[list[CallTelemetry], int]:
        """Synchronously drain newly committed telemetry records (for tests or diagnostics)."""
        if not self.telemetry_enabled or self._tel_buf is None:
            raise RuntimeError("telemetry is disabled: construct MegaMoeOp(..., telemetry=True)")
        torch.cuda.synchronize(self.device)
        return drain_ring_buffer(
            self._tel_buf.cpu(), last_seq, rank=self.rank, world_size=self.world_size
        )

    # --- checks and lifetime --------------------------------------------------------------------

    def _bind(self, weights) -> MegaMoeWeights:
        """``weights`` checked and viewed as the kernel's bytes."""
        if not isinstance(weights, MegaMoeWeights):
            raise TypeError(
                "expert_weights must be a MegaMoeWeights (preshuffle_weights, or MegaMoeWeights.from_aiter), "
                f"got {type(weights).__name__}"
            )
        e, h, i = self.epr, self.hidden, self.inter
        want = {
            "w1": e * 2 * i * h // 2,
            "w2": e * h * i // 2,
            "w1_scale": e * 2 * i * h // 32,
            "w2_scale": e * h * i // 32,
        }
        for name, numel in want.items():
            t = getattr(weights, name)
            nbytes = t.numel() * t.element_size()
            if nbytes != numel:
                raise ValueError(f"{name} must hold {numel} bytes, got {nbytes}")
            if t.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        return MegaMoeWeights(*(t.contiguous().view(torch.uint8) for t in weights))

    def _check_inputs(self, x, ids, wts) -> int:
        tokens = int(x.shape[0])
        if not 0 <= tokens <= self.m_max:
            raise ValueError(f"tokens={tokens} must be in [0, {self.m_max}]")
        for name, t in (("x", x), ("topk_ids", ids), ("topk_weights", wts)):
            if t.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, self.hidden) or not x.is_contiguous():
            raise ValueError(f"x must be a contiguous bf16 [{tokens}, {self.hidden}], got {x.dtype} {tuple(x.shape)}")
        if ids.dtype != torch.int32 or tuple(ids.shape) != (tokens, self.topk) or not ids.is_contiguous():
            raise ValueError(f"topk_ids must be a contiguous int32 [{tokens}, {self.topk}]")
        if wts.dtype != torch.float32 or tuple(wts.shape) != (tokens, self.topk) or not wts.is_contiguous():
            raise ValueError(f"topk_weights must be a contiguous float32 [{tokens}, {self.topk}]")
        return tokens

    def self_test(self) -> None:
        """Verify that the copy engines move bytes between every pair of ranks; raise if they do
        not. Collective. A mori built with ``BUILD_CCO_SDMA=OFF``, or run without
        ``MORI_ENABLE_SDMA=1``, has no queues and the constructor refuses it; this also catches a
        queue that exists but moves nothing."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        a, ws = self.prep.arena, self.world_size
        src = from_gpu_ptr(self.prep.mem.ptr, (64,), torch.uint8)
        dst = from_gpu_ptr(self.prep.mem.ptr + a.off_r, (ws, 64), torch.uint8)
        src.fill_(self.rank + 1)
        dst.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()
        _run_compiled(
            _build_probe(self.rank, ws), fx.Int64(self.prep.dev_comm.ptr), fx.Int64(self.prep.win.handle),
            fx.Int64(0), fx.Int64(a.off_r), fx.Stream(torch.cuda.current_stream().cuda_stream),
        )
        torch.cuda.synchronize()
        self.comm.barrier()
        for p in range(ws):
            if p != self.rank and not bool((dst[p] == p + 1).all()):
                raise RuntimeError(
                    f"mega_moe self-test failed: the bytes from rank {p} did not arrive. Check that "
                    "mori was built with BUILD_CCO_SDMA=ON and that MORI_ENABLE_SDMA=1 is set."
                )
        src.zero_()
        dst.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()

    def close(self) -> None:
        """Release the windows and their memory. Idempotent; synchronise first if a call may still
        be in flight. The device communicators are left to the communicator."""
        if self._closed:
            return
        self._closed = True
        if self._tel_reporter is not None:
            self._tel_reporter.stop()
            self._tel_reporter = None
        self._builds.clear()
        if self.prep is not None:
            self.prep.close()
            self.prep = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> MegaMoeOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["MegaMoeOp"]
