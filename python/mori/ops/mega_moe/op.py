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
from mori.cco import cco as _cco
from mori.tensor_utils import from_gpu_ptr

from . import fused as _fused
from . import gemm1 as _gemm1
from . import gemm2 as _gemm2
from . import lever2 as _lever2
from ._vendor import router_tiles as _router
from ._vendor.tensor_shim import _run_compiled
from .dispatch import Arena, Stage1SdmaPrepare, sched_lds_words
from .stage2 import CDONE_STRIDE, MIN_SBM, WAVE, ArenaLayout, _align, build_combine

#: GEMM1 tile loop changes of example 13's ``--tile-opt``, per sort block (rows per M tile)
_TILE_OPT = dict(
    hoist_prologue=True, kpipe=1, a_dbuf=1, xcd_order=True, xcd_steal=2, fin_off=True
)
_TILE_OPT_SBM = {128: dict(sa_pack=True, epi_remat=1), 64: dict(kunroll=2)}

#: rows of one stage1 put, and how many of each run the prepare puts before GEMM1 starts
_CHUNK_ROWS = 256
_EARLY_CHUNKS = 2
#: sort tiles per stage2 return put
_CHUNK_TILES = 16
#: the compact receive capacity's padding unit (aiter's ``capacity_tile_m``)
_UNIT = 128
_FP8_ROW_GROUP = 32


def sort_block_m_for(tokens: int) -> int:
    """GEMM1's rows per M tile (and GEMM2's sort tile) for a call of ``tokens`` per rank: aiter's
    a8w4 choice for the token bucket (64 up to 2048, 128 above)."""
    return 64 if tokens <= 2048 else 128


def inv_pipe_for(tokens: int) -> bool:
    """Whether GEMM2's comm waves push the peers' inv entries between the return puts (pays where
    the return transfer bounds the call: measured at 8192 tokens per rank)."""
    return tokens > 4096


def direct_puts_for(tokens: int) -> int:
    """Workgroups that put the rows of a direct dispatch of ``tokens`` per rank (a wave posts ~15 rows a
    microsecond to one rank)."""
    return 1 if tokens <= 128 else 2 if tokens <= 512 else 4


def direct_tile_n_for(tokens: int) -> int:
    """GEMM1's columns per work item with the direct dispatch: 256 up to 128 tokens per rank (a workgroup that
    joins the tiles late takes a smaller item: GEMM1's last items end ~14 us sooner at 64 tokens), else 512."""
    return 256 if tokens <= 128 else 512


def shared_plan_for(tokens: int, sbm: int, direct: bool = False) -> tuple[int, int, int, int]:
    """The in-kernel shared expert's plan for a call of ``tokens`` per rank: (service workers, m-tile rows,
    GEMM1 unit columns, GEMM2 unit columns). The service workgroups (the comm workgroup and the service
    workers) run the prepare and the layout; the others take the shared expert's units meanwhile. Larger
    m-tiles read the shared weights fewer times; an m-tile's LDS must fit GEMM1's pool, which grows with its
    tile height ``sbm``."""
    dev = __import__("os").environ.get("MEGA_DEV_SH_PLAN")  # DEV-ONLY: "NS,bm,g1,g2"
    if dev:
        return tuple(int(v) for v in dev.split(","))
    if direct:
        # the service workgroups only stage the routes and run the layout; up to 128 tokens GEMM1's work items
        # are 256 columns (``direct_tile_n_for``), whose LDS pool holds 32-row shared m-tiles
        return (15, 32, 128, 256) if tokens <= 128 else (15, 64, 128, 256)
    if tokens <= 256:
        return 31, 32, 128, 256
    if sbm < 128:
        return 63, 64, 128, 256
    return 127, 128, 128, 256


def _dev_int(name: str) -> int:
    """DEV-ONLY: an integer environment switch (0 when unset). Remove before any commit."""
    return int(__import__("os").environ.get(name, "0") or 0)


def _next_pow2(v: int) -> int:
    return 1 << (int(v) - 1).bit_length()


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


def _sbm_fits(arena: Arena, hidden: int, sbm: int) -> bool:
    """Whether GEMM1's ready-first scheduler fits at ``sbm``: it keeps one word per M tile of the
    receive capacity in the A-scale LDS (``sbm * hidden / 32`` bytes)."""
    tiles = -(-arena.max_routes // sbm)
    return 4 * sched_lds_words(tiles, _TILE_OPT["xcd_order"]) <= sbm * (
        hidden // _FP8_ROW_GROUP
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


class _SplitBuild(NamedTuple):
    """The two launches of a split call: the front is ``gemm1``'s own launch (``front_kwargs``), the back the
    fused kernel over a ``part="back"`` GEMM1 (``back_kwargs``; ``MegaMoeOp._back_launch``)."""

    front_kwargs: dict
    back_kwargs: dict


class MegaMoeOp:
    """An EP MoE layer in one launch: SDMA dispatch, GEMM1 (+SiLU), GEMM2 and SDMA combine.

    Weights are MX fp4 (1x32 e8m0 scales), activations are quantised to 1x32 MX fp8 inside
    the layer (a8w4); the output is bf16. One instance serves any token count up to ``m_max``
    per rank; it owns two cco windows, which cannot grow.

    Collective: every rank constructs it with the same shape and calls it the same number of
    times, in the same order. Every rank needs its own token count only (it may differ per
    rank). The result aliases the operator's buffer and the next call overwrites it.
    """

    # fmt: off
    def __init__(self, comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
                 swiglu_limit: float = 0.0, send_slack: float = 4.0, head_rows: int | None = None,
                 row_dispatch: bool = False, shared_w1: torch.Tensor | None = None,
                 shared_w1_scale: torch.Tensor | None = None, shared_w2: torch.Tensor | None = None,
                 shared_w2_scale: torch.Tensor | None = None, shared_ksplit: int = 1,
                 router_w: torch.Tensor | None = None, router_bias: torch.Tensor | None = None,
                 router_scale: float = 1.0, router_split: int = 10, router_wpw: int = 1,
                 dispatch_queues: int = 1):
        # fmt: on
        """``w1`` ``[epr, 2 * inter, hidden // 2]`` and ``w2`` ``[epr, hidden, inter // 2]`` are this
        rank's experts (global ids ``rank * epr ...``) in MX fp4, and ``w1_scale`` / ``w2_scale``
        their e8m0 scales, all four through :func:`mori.ops.mega_moe.preshuffle_weights`.
        ``w1``'s rows are ``[gate | up]``. ``swiglu_limit`` > 0 clamps the SwiGLU inputs (DeepSeek
        V4). ``send_slack``: the return send buffer holds this many times ``max_tok * topk`` rows;
        rows past it take a slower path (CU stores into the token rank's window). ``head_rows``:
        rows of the first dispatch put of each run (``None``: the measured default).

        ``shared_w1`` ``[2 * inter, hidden]`` (rows ``[gate | up]``) and ``shared_w2`` ``[hidden, inter]``:
        the shared expert's MXFP8 weights (E4M3 in the (16, 16) preshuffle), with their 32x32-block e8m0
        scales ``shared_w1_scale`` ``[2 * inter / 32, hidden / 32]`` and ``shared_w2_scale``
        ``[hidden / 32, inter / 32]`` (DeepSeek-V4.1-Flash). With them, and while ``fuse_shared`` is set, a
        call computes the shared expert inside its launch and returns the routed output plus the shared
        one (the bits of the dense shared expert added to the routed output as bf16 tensors);
        ``shared_ksplit`` is the K split (1 or 2) of the dense GEMM whose bits GEMM1 reproduces. It needs
        ``swiglu_limit`` > 0."""
        self._closed = True  # a failed constructor leaves close() a no-op
        self._ph = None
        self.prep = None
        self.mem = self.win = self.dev_comm = None
        self._builds: dict[tuple, _Build] = {}
        self._split_builds: dict[tuple, _SplitBuild] = {}
        self._back_launches: dict[tuple, object] = {}
        self._pending = None  # (tokens, build) between dispatch() and finish()
        #: one SDMA put per row from a token-major send buffer (a token is quantised once), instead of
        #: one put per 256-row chunk of a send buffer grouped by destination. May be set between calls.
        self.row_dispatch = bool(row_dispatch)
        #: compute the shared expert inside the launch (needs the shared weights). May be set between calls.
        self.fuse_shared = shared_w1 is not None
        #: the most tokens per rank whose shared expert a call computes inside its launch. Up to here the
        #: workgroups that wait in the prepare and the layout have the time for it (measured: the MoE block
        #: is 9 to 17 % faster); above, every workgroup is busy and the shared expert in the launch costs
        #: more than the dense one before it (+41 % at 2048 and 4096): pass ``shared_add`` there.
        self.fuse_shared_max = 1024
        self.shared_ksplit = int(shared_ksplit)
        #: the direct dispatch (up to ``fuse_shared_max`` tokens): the comm workgroup sorts the routes per
        #: destination and puts the token rows as they are, one signal per destination; the receiver merges
        #: the sorted routes and GEMM1 starts when the runs have landed. May be set between calls.
        self.direct_dispatch = False
        #: the direct dispatch's largest call: one wave sorts a destination's routes, which is slower than the
        #: grid's plan for many tokens
        self.direct_max = 1024
        #: SDMA queues per peer of the dispatch (``dispatch_queues``): with 2, the direct dispatch's put
        #: workgroups alternate between them (two copy engines per link where the driver lets a kernel ring
        #: the odd one; else ``MORI_SDMA_ALIGN_DEVICE_DOORBELL=1``)
        self.dispatch_queues = int(dispatch_queues)
        #: the direct dispatch's layout by one workgroup with unsorted routes, up to ``small_max`` tokens
        self.small_layout = True
        self.small_max = 128
        #: with ``small_layout``: every token's workgroup stages its own routes (else a workgroup per destination)
        self.token_stage = True
        #: with ``small_layout``: the layout's workgroup publishes the tiles (no handoff to the comm workgroup)
        self.sched_layout = False   # (session 27: wrong output; the comm workgroup went on before the layout)
        #: with ``token_stage``: a token's wave places its row packets with no doorbell (SDMA aggregate) and
        #: each destination's queue is rung once for the whole run
        self.agg_rows = False   # (measured 2026-12-15: 2-8 us slower than the put workgroup)
        #: the in-kernel shared expert's GEMM2 units after a workgroup's routed GEMM2 (not beside the routed GEMM1)
        self.sh_g2_late = True
        #: ordered landing (the direct dispatch above ``small_max`` tokens): a source posts each destination's
        #: rows in the order its GEMM1 uses them (by the token's lowest local expert there), 64 rows a put call
        #: with a remote signal each, and GEMM1 starts an expert's tiles when the chunks with its rows have
        #: landed, not the whole run. It needs an uncached window (see ``ordered_in_launch``). May be set
        #: between calls.
        self.ordered_landing = False
        #: the tile scheduler with a short round (``dispatch.scheduler_fast``): the signal levels read in parallel
        #: lanes, the ready queue written before the wait when every tile waits for every signal, a wave scan
        #: and an LDS copy of ``need`` when tiles are released chunk by chunk. May be set between calls.
        self.sched_fast = False
        #: the combine with a short landing check and one wait for memory per token
        #: (``stage2.build_combine(fast=3)``): lane p reads peer p's flag and signal level together (one acquire,
        #: a block with no token waits for nothing), and a token's loads (all chunks, all rows) are issued before
        #: its first wait. Same output bits. No effect when a combine block can hold more than 64 inv slots. May
        #: be set between calls.
        self.combine_fast = False
        self._dev_cf = 0  # DEV-ONLY: ``build_combine``'s ``fast`` in place of 3 (1: phase A only, 2: phase B only)
        #: GEMM2's next work item is claimed after the current one, not when it starts (``gemm2``'s
        #: ``late_claim``). A ticket claimed ahead waits for its workgroup while others are idle: with fewer items
        #: than workgroups (1 token per rank) one rank ran a second round and every rank waited for it. Same
        #: output bits. One-launch calls only. May be set between calls.
        self.fc2_late_claim = False
        #: GEMM1's work items on one ticket list (``gemm1`` without ``xcd_order``) for calls of up to
        #: ``fc1_one_list_max`` tokens per rank. With the per-XCD lists a rank's GEMM1 ends later the more experts
        #: it has, and GEMM2 (which takes the experts in order) starts later. Measured with the list at every size:
        #: a gain up to 448 tokens per rank, under 1 % at 512, a loss from 640 (the lists keep an expert slice in
        #: one XCD's L2). At 1 token use it with ``fc2_late_claim`` (alone: no gain). Same output bits. One-launch
        #: calls only. May be set between calls.
        self.fc1_one_list = False
        self.fc1_one_list_max = 448
        #: a GEMM2 work item whose tile has at most 128 valid rows runs the K pipeline of one A half (``gemm2``'s
        #: ``half_tile``; chosen per item, 64-row sort tiles only). Same output bits. One-launch calls only. May be
        #: set between calls.
        self.fc2_half_tile = False
        #: with ``fc1_one_list``, for calls of up to ``fc1_late_claim_max`` tokens per rank: GEMM1 claims its next
        #: work item after the current K loop and holds none ahead (``gemm1``'s ``late_claim``). A ticket held
        #: ahead kept a workgroup on a second item while others were idle. Over redrawn routings: -2.3 to -2.8 us
        #: at 1 token (21 of 23 routings lower), no gain at 2 and 4 tokens (the claim's round trips are then on
        #: every item's path). Same output bits. One-launch calls only. May be set between calls.
        self.fc1_late_claim = False
        self.fc1_late_claim_max = 1
        #: the router inside the launch (``router_w``): ``op(x)`` with no ids, up to ``router_max`` tokens,
        #: with the direct dispatch. The routing it used is in ``rt_ids`` / ``rt_wts`` after the call.
        self.fuse_router = True
        self.router_max = 128
        self._rt = None
        self._sh_tab = None
        self._win_uncached = bool(_cco.window_uncached())
        self._svc_state: dict[int, dict] = {}
        #: two launches: whether the front launch also builds this rank's receive layout (it then waits for
        #: every rank's routes), or the back launch does (the front then waits for no other rank). May be
        #: set between calls.
        self.front_layout = True
        self._tabs: dict[int, torch.Tensor] = {}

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
        if m_max < 1:
            raise ValueError(f"m_max must be >= 1, got {m_max}")
        self.comm, self.rank, self.world_size = comm, rank, world
        self.experts, self.epr, self.topk = experts, epr, topk
        self.hidden, self.inter = hidden, inter
        self.swiglu_limit = float(swiglu_limit)
        # Token indices are packed with ``log2(max_tok)`` bits, so the capacity is a power of two.
        self.max_tok = max(16, _next_pow2(m_max))
        self.m_max = self.max_tok
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_cu = torch.cuda.get_device_properties(self.device).multi_processor_count
        self._check_weights(w1, w1_scale, w2, w2_scale)
        self.w1 = w1.contiguous().view(torch.uint8)
        self.w1_scale = w1_scale.contiguous().view(torch.uint8)
        self.w2 = w2.contiguous().view(torch.uint8)
        self.w2_scale = w2_scale.contiguous().view(torch.uint8)
        head_rows = _default_head_rows(self.max_tok) if head_rows is None else int(head_rows)
        arena = _stage1_arena(world, self.max_tok, hidden, topk, epr, head_rows)
        if not _sbm_fits(arena, hidden, 128):
            raise ValueError(
                f"m_max={m_max} is too large for topk={topk}, hidden={hidden} on {world} ranks: "
                "GEMM1's tile table does not fit in LDS"
            )
        # Small calls use 64-row tiles, unless the capacity has too many tiles for them.
        self._sbm64 = _sbm_fits(arena, hidden, 64)

        try:
            # Stage1: dispatch window, counters and the receiver's tables.
            self.prep = Stage1SdmaPrepare(
                comm, experts=experts, topk=topk, hidden=hidden, max_tok=self.max_tok,
                chunk_rows=_CHUNK_ROWS, early_chunks=_EARLY_CHUNKS, head_rows=head_rows,
                num_cu=self.num_cu, sdma_queues=self.dispatch_queues,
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
                if dc.sdma_num_queue < 1:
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
            max_tiles = self.tables.nvm // MIN_SBM + 2
            self.cdone = torch.zeros((max_tiles + 1) * CDONE_STRIDE, **i32)
            # [rows past the end of S, rows outside their closed-form run], read by take_overflow_rows
            self.pf_counters = torch.zeros(4, **i32)
            self.combine_fin = torch.zeros(1, **i32)
            # No fanout pairs: GEMM2's pair config and the stage1 parity that selects an entry.
            self.pair_cfg = torch.zeros(2 * world, **i32)
            self.parity = torch.zeros(1, **i32)
            self.out = torch.empty(self.max_tok * hidden, dtype=torch.bfloat16, device=self.device)
            self.total_segments = world * epr + world
            self.comb_blocks = 2 * self.num_cu
            opt = -(-self.max_tok // self.comb_blocks) * topk <= 2 * WAVE
            self._combine_kw = dict(
                layout=lay, rank=rank, hidden=hidden, topk=topk, quant="fp8_blockwise_1x32",
                signal_mode="remote", p2p_fallback=True, opt=opt,
            )
            self._combine = build_combine(**self._combine_kw)
            self._combine_shared = None  # built by the first call with ``shared_add``
            # ``combine_fast``: its builds by (shared_add, fast); the slot reset of a block must fit one wave
            self._combine_fast = {}
            self._cf_ok = opt and -(-self.max_tok // self.comb_blocks) * topk <= WAVE
            # GEMM2 in GEMM1's tail: per-row-tile ready counters, zeroed by every call.
            self.l2_bmx = _lever2.l2_bmx(world * self.max_tok, epr)
            self.l2_state = torch.zeros(_lever2.l2_words(self.l2_bmx), **i32)
            self.hbar = torch.zeros(_fused.hbar_words(self.num_cu), **i32)
            self.stamps = torch.zeros(self.num_cu * _fused.STAMP_W, dtype=torch.int64, device=self.device)
            # the roles' sync words (``gemm1.SH_*``), zero between calls
            self.sh_sync = torch.zeros(_gemm1.sh_sync_words(self.max_tok, 32), **i32)
            if shared_w1 is not None:
                self._init_shared(shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)
            if router_w is not None:
                self._init_router(router_w, router_bias, router_scale, router_split, router_wpw)
            # DEV-ONLY (MEGA_DEV_PH=1): gemm1's phase stamps, 8 int64 per workgroup, then its tile records
            self._ph = (torch.zeros(_gemm1.DEV_P1_OFF + _gemm1.DEV_P1_WORDS, dtype=torch.int64, device=self.device)
                        if __import__("os").environ.get("MEGA_DEV_PH") else None)
            # DEV-ONLY (MEGA_DEV_M5=1, round 5): gemm2's trace build (its per-item records)
            self._g2tr = (torch.zeros(_gemm2.G2_TR_TK0 + _gemm2.G2_TR_TK_MAX * _gemm2.G2_TR_TK_F, dtype=torch.int64,
                                      device=self.device) if _dev_int("MEGA_DEV_M5") else None)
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
                         send_slack: float = 4.0, head_rows: int | None = None) -> int:
        """Bytes of the two windows the constructor allocates, for sizing the communicator's VMM
        before the op exists (add room for the two device communicators' resource windows)."""
        max_tok = max(16, _next_pow2(m_max))
        head = _default_head_rows(max_tok) if head_rows is None else int(head_rows)
        epr = experts // world_size
        a = _stage1_arena(world_size, max_tok, hidden, topk, epr, head)
        lay, off_comb = _stage2_layout(world_size, max_tok, topk, hidden, send_slack)
        return a.total_bytes + off_comb + lay.slot_cap * lay.row_bytes

    # --- builds -------------------------------------------------------------------------------

    def _init_shared(self, w1, w1_scale, w2, w2_scale) -> None:
        """The in-kernel shared expert's state: its weights, the activation between its two GEMMs, its bf16
        output rows, the sync words and the address table the kernel reads."""
        h, i = self.hidden, self.inter
        if self.swiglu_limit <= 0:
            raise ValueError("the in-kernel shared expert needs swiglu_limit > 0")
        if self.shared_ksplit not in (1, 2):
            raise ValueError(f"shared_ksplit must be 1 or 2, got {self.shared_ksplit}")
        want = {"shared_w1": (w1, 2 * i * h), "shared_w1_scale": (w1_scale, 2 * i * h // 1024),
                "shared_w2": (w2, h * i), "shared_w2_scale": (w2_scale, h * i // 1024)}
        for name, (t, nbytes) in want.items():
            if t is None or t.device.type != "cuda" or t.numel() * t.element_size() != nbytes:
                raise ValueError(f"{name} must hold {nbytes} bytes on the GPU")
        self.sh_w = [t.contiguous().view(torch.uint8).view(-1) for t in (w1, w1_scale, w2, w2_scale)]
        rows = -(-self.max_tok // 128) * 128   # whole m-tiles of the largest height
        self.sh_act = torch.zeros(rows * i, dtype=torch.uint8, device=self.device)
        self.sh_act_scale = torch.zeros(rows * i // 32, dtype=torch.uint8, device=self.device)
        self.sh_out = torch.zeros((self.max_tok, h), dtype=torch.bfloat16, device=self.device)
        ptrs = [*self.sh_w, self.sh_act, self.sh_act_scale, self.sh_out]
        assert len(ptrs) == len(_gemm1.SH_TAB)
        self._sh_tab = torch.tensor([t.data_ptr() for t in ptrs], dtype=torch.int64, device=self.device)

    def _init_router(self, w, bias, scale, split, wpw) -> None:
        """The in-kernel router's state: the gate weight bf16 ``[experts, hidden]``, the bias fp32
        ``[experts]``, the split-K partials, and the routing it writes. ``split`` K splits (10 of a 5120
        hidden: the bits of SGLang's decode router), ``wpw`` GEMV waves a workgroup (fewer: more compute
        units share the weight's 3.9 MB)."""
        e, h = self.experts, self.hidden
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (e, h) or not w.is_contiguous() or not w.is_cuda:
            raise ValueError(f"router_w must be a contiguous bf16 [{e}, {h}] on the GPU")
        if (bias is None or bias.dtype != torch.float32 or tuple(bias.shape) != (e,)
                or not bias.is_contiguous() or not bias.is_cuda):
            raise ValueError(f"router_bias must be a contiguous float32 [{e}] on the GPU")
        if h % (32 * split) or (e, self.topk) != (384, 6):
            raise ValueError("the in-kernel router is the 384-expert top-6 one, hidden a multiple of 32 * split")
        self.rt_w, self.rt_bias = w, bias
        self.rt_part = torch.zeros(_router.router_partial_words(self.router_max, e, split),
                                   dtype=torch.float32, device=self.device)
        self.rt_ids = torch.zeros((self.max_tok, self.topk), dtype=torch.int32, device=self.device)
        self.rt_wts = torch.zeros((self.max_tok, self.topk), dtype=torch.float32, device=self.device)
        bits = int.from_bytes(__import__("struct").pack("<f", float(scale)), "little")
        self._rt = (w.data_ptr(), bias.data_ptr(), self.rt_part.data_ptr(), int(split), bits, self.router_max,
                    int(wpw))

    def router_in_launch(self, tokens: int) -> bool:
        """Whether ``op(x)`` (no ids) can route a call of ``tokens`` per rank inside its launch."""
        return bool(self.fuse_router and self._rt is not None and self._direct(tokens)
                    and tokens <= self.router_max)

    def shared_in_launch(self, tokens: int) -> bool:
        """Whether a call of ``tokens`` per rank computes the shared expert inside its launch (its result
        then includes it). When not, compute the shared expert before the call and pass ``shared_add``."""
        return bool(self.fuse_shared and self._sh_tab is not None and tokens <= self.fuse_shared_max)

    def ordered_in_launch(self, tokens: int) -> bool:
        """Whether a call of ``tokens`` per rank lands its rows in order (``ordered_landing``): the direct
        dispatch with the grid layout, above ``small_max`` tokens (below, a run lands in a few microseconds),
        and an uncached window (the rows keep their token-indexed places, so a row that has landed shares a
        128 B line with rows still in flight: a cached window could serve the old line)."""
        d = self._direct(tokens)
        return bool(d and d[2] & 16)

    def _direct(self, tokens: int) -> tuple:
        """``gemm1``'s ``direct`` for a call of ``tokens`` per rank: (put workgroups, SDMA queues they use,
        one-workgroup layout); empty: not the direct dispatch."""
        if not (self.direct_dispatch and tokens <= min(self.direct_max, self.fuse_shared_max)):
            return ()
        puts = direct_puts_for(tokens)
        small = self.small_layout and tokens <= self.small_max and self.sort_block_m(tokens) <= 64
        # (a token a workgroup: the tokens must fit the workgroups below the put ones)
        mode = (2 if self.token_stage and tokens <= 128 else 1) if small else 0
        mode |= 4 if small and self.sched_layout else 0
        mode |= 8 if (mode & 3) == 2 and self.agg_rows else 0
        if self.ordered_landing and mode == 0 and tokens > self.small_max and self._win_uncached:
            # ordered landing: ONE workgroup posts (a wave per destination, in order), on one queue
            return 1, 1, mode | 16, direct_tile_n_for(tokens)
        return puts, min(self.dispatch_queues, puts), mode, direct_tile_n_for(tokens)

    def _sh(self, tokens: int, sbm: int) -> tuple:
        """``gemm1``'s ``sh`` for a call of ``tokens``: the workgroups' roles, with the shared expert's table
        when it is in the launch (empty: every worker prepares, as before)."""
        fused = self.shared_in_launch(tokens)
        if not (fused or self._direct(tokens)):
            return ()
        return (self._sh_tab.data_ptr() if fused else 0, self.sh_sync.data_ptr(),
                *shared_plan_for(tokens, sbm, bool(self._direct(tokens))), self.shared_ksplit)

    def _svc(self, ns: int) -> dict:
        """The barrier counters of a prepare and a layout that ``ns`` service workers run (never reset: a
        counter's launch number is ``old // size``, so every size has its own)."""
        st = self._svc_state.get(ns)
        if st is None:
            p = self.prep
            st = self._svc_state[ns] = dict(
                bar=torch.zeros_like(p.bar), done=torch.zeros_like(p.done), qdone=torch.zeros_like(p.qdone),
                lbar=torch.zeros_like(p.fbar))
        return st

    def _g1_kwargs(self, sbm: int, part: str = "all", rows: bool = False, sh: tuple = (),
                   direct: tuple = (), router: tuple = (), one_list: int = 0) -> dict:
        kw = dict(
            model_dim=self.hidden, inter_dim=self.inter, expert_offset=self.rank * self.epr,
            sort_block_m=sbm, tile_n=512, tile_k=256, num_waves=8, pipe_weights=True,
            mfma_amajor=True, swizzle_a=True, async_a_copy=True, use_tile_resource=True,
            waves_per_eu_hint=2, b_cache_modifier=0, swiglu_limit=self.swiglu_limit,
            num_cu=self.num_cu, ready_first=True, device_arm=True,
            l2_state=self.l2_state.data_ptr(), l2_bmx=self.l2_bmx,
        )
        kw.update(_TILE_OPT)
        kw.update(_TILE_OPT_SBM.get(sbm, _TILE_OPT_SBM[64]))
        if _dev_int("MEGA_DEV_TILE_N"):  # DEV-ONLY: GEMM1's columns per work item
            kw["tile_n"] = _dev_int("MEGA_DEV_TILE_N")
        if one_list:  # ``fc1_one_list``
            kw["xcd_order"], kw["xcd_steal"] = False, 1
            if one_list > 1:  # ``fc1_late_claim``
                kw["late_claim"] = True
        if self._ph is not None:  # DEV-ONLY: per-workgroup phase stamps (gemm1's ``ph_addr``)
            kw["ph_addr"] = self._ph.data_ptr()
            if _dev_int("MEGA_DEV_SIG"):  # DEV-ONLY: the signal path's stamps (gemm1's ``dev_sig``)
                kw["dev_sig"] = True
            if _dev_int("MEGA_DEV_P1"):  # DEV-ONLY: the shared expert's unit counts and times (``dev_p1``)
                kw["dev_p1"] = True
        if _dev_int("MEGA_DEV_ORD_NOGATE"):  # DEV-ONLY: ordered landing's negative control (no gate)
            kw["dev_ord_nogate"] = True
        if self.sched_fast:
            kw["sched_fast"] = True
        if part != "all":
            kw["part"] = part
        if part == "back":
            kw["device_arm"] = False  # the front launch arms the call
        elif part != "lback" and (rows or sh):
            kw["row_puts"] = True   # the shared units read the token-major send rows
        if sh:
            kw["sh"] = tuple(sh)
        if direct:
            kw["direct"] = tuple(direct[:3])
            if not _dev_int("MEGA_DEV_TILE_N"):
                kw["tile_n"] = int(direct[3])
        if router and part in ("all", "front", "prep"):
            kw["router"] = tuple(router)
        if sh and sh[0] and self.sh_g2_late:
            kw["sh_g2_late"] = True
        return kw

    def _gemm1_args(self, x, ids, wts, kw, stream=None):
        """The stage1 build and its arguments (``stream`` None), or its launch on ``stream``. ``x`` None: no
        prepare (a ``part="back"`` build)."""
        t, prep = self.tables, self.prep
        fuse = prep.fused_layout_args(t)
        svc = self._svc(kw["sh"][2]) if kw.get("sh") else None
        if svc is not None:
            fuse["lbar"] = svc["lbar"].data_ptr()
        if x is not None:
            fuse["prepare"] = prep.fused_prepare_args(x, ids, wts)
            if svc is not None:
                fuse["prepare"].update(bar=svc["bar"].data_ptr(), done=svc["done"].data_ptr(),
                                       qdone=svc["qdone"].data_ptr())
        return _gemm1.run_gemm1_sdma(
            t.out, self.window.view(torch.float8_e4m3fn), self.w1, self.w1_scale, t.tile_row_base,
            t.tile_input_base, t.sorted_expert_ids, t.num_valid, t.out_scale, prep.rowmap, t.nvm,
            stream, prep=prep, fuse=fuse, collect=stream is None, **kw,
        )

    def _fused_launch(self, sbm: int, inv_pipe: bool, info1, back=False, shared: bool = False, sh: tuple = (),
                      g2_opt: tuple = (False, False)):
        # ``g2_opt`` = (``fc2_late_claim``, ``fc2_half_tile``); ``half_tile`` needs ``pad_skip``
        late_claim, half_tile = bool(g2_opt[0]), bool(g2_opt[1] and sbm == 64)
        g2 = _gemm2.compile_gemm2_8wave_sdma(
            K=self.inter, N=self.hidden, experts=self.epr, topk=self.topk, npes=self.world_size,
            max_tok=self.max_tok, recv_cap=self.world_size * self.max_tok, SBM=sbm, rank=self.rank,
            layout=self.layout, chunk_tiles=_CHUNK_TILES, grid_ctas=self.num_cu,
            comb_bytes=self.comb_bytes, plan_free=True, total_segments=self.total_segments,
            inv_pipe=inv_pipe, pad_skip=(sbm == 64), l2_state=self.l2_state.data_ptr(),
            l2_bmx=self.l2_bmx,
            # DEV-ONLY (MEGA_DEV_P1; 2: with the poller wave): the return's stamps
            dev_ret=(self._ph.data_ptr() + 8 * (_gemm1.DEV_P1_OFF + _gemm1.DEV_P1_RET)
                     if self._ph is not None and _dev_int("MEGA_DEV_P1") else 0),
            dev_ret_poll=_dev_int("MEGA_DEV_P1") == 2,
            late_claim=late_claim, half_tile=half_tile,
            # DEV-ONLY (MEGA_DEV_M5): the item records
            trace_addr=self._g2tr.data_ptr() if self._g2tr is not None else 0,
        )
        info2 = _gemm2.BUILT[id(g2)]
        combine = self._combine
        # DEV-ONLY (MEGA_DEV_P1): the combine's stamps
        dev_cmb = (self._ph.data_ptr() + 8 * (_gemm1.DEV_P1_OFF + _gemm1.DEV_P1_CMB)
                   if self._ph is not None and _dev_int("MEGA_DEV_P1") else 0)
        cf = self._cf()
        if cf:
            if (shared, cf) not in self._combine_fast:
                self._combine_fast[(shared, cf)] = build_combine(
                    shared_add=shared, fast=cf, dev_addr=dev_cmb, **self._combine_kw)
            combine = self._combine_fast[(shared, cf)]
        elif shared:
            if self._combine_shared is None:
                self._combine_shared = build_combine(shared_add=True, dev_addr=dev_cmb, **self._combine_kw)
            combine = self._combine_shared
        return _fused.compile_fused(
            info1, info2, _fused.kernel_of(combine), num_cu=self.num_cu,
            l2=dict(state=self.l2_state.data_ptr(), words=self.l2_state.numel()), rank=self.rank,
            back=back, shared=shared,
            sh_sync=(self.sh_sync.data_ptr(), self.sh_sync.numel()) if sh else (0, 0),
            sh_late=((sh[0], sh[3], sh[4], sh[5], self.hidden, self.inter)
                     if sh and sh[0] and self.sh_g2_late else ()),
            dev_p1=(self._ph.data_ptr() + 8 * _gemm1.DEV_P1_OFF
                    if self._ph is not None and _dev_int("MEGA_DEV_P1") else 0),
            dev_m3=(self.layout.off_flags, self.layout.off_counter, self.world_size, self.rank),
            comb_fast=cf,
            g2_key=int(late_claim) + 2 * int(half_tile) + 4 * int(self._g2tr is not None),
        )

    def _one_list(self, tokens: int) -> int:
        """GEMM1's ticket list for a call of ``tokens``: 0 = the per-XCD lists, 1 = one list (``fc1_one_list``),
        2 = one list and the late claim (``fc1_late_claim``)."""
        if not (self.fc1_one_list and tokens <= self.fc1_one_list_max):
            return 0
        return 2 if self.fc1_late_claim and tokens <= self.fc1_late_claim_max else 1

    def _cf(self) -> int:
        """``build_combine``'s ``fast`` for the next build (0: the combine as it was)."""
        if not (self.combine_fast and self._cf_ok):
            return 0
        return self._dev_cf or 3

    def _build(self, sbm: int, inv_pipe: bool, x, ids, wts, shared: bool = False, sh: tuple = (),
               direct: tuple = (), router: tuple = (), one_list: int = 0) -> _Build:
        g2 = (bool(self.fc2_late_claim), bool(self.fc2_half_tile))
        key = (sbm, inv_pipe, self.row_dispatch, shared, sh, direct, router, self.sh_g2_late, self.sched_fast,
               self._cf(), one_list, g2)
        b = self._builds.get(key)
        if b is not None:
            return b
        kw = self._g1_kwargs(sbm, rows=self.row_dispatch, sh=sh, direct=direct, router=router, one_list=one_list)
        info1, _ = self._gemm1_args(x, ids, wts, kw)
        b = self._builds[key] = _Build(self._fused_launch(sbm, inv_pipe, info1, shared=shared, sh=sh, g2_opt=g2), kw)
        return b

    def _build_split(self, sbm: int, inv_pipe: bool, sh: tuple = (), direct: tuple = (),
                     router: tuple = ()) -> _SplitBuild:
        key = (sbm, inv_pipe, self.row_dispatch, self.front_layout, sh, direct, router, self.sh_g2_late,
               self.sched_fast)
        b = self._split_builds.get(key)
        if b is None:
            front, back = ("front", "back") if self.front_layout else ("prep", "lback")
            b = self._split_builds[key] = _SplitBuild(
                self._g1_kwargs(sbm, front, rows=self.row_dispatch, sh=sh, direct=direct, router=router),
                self._g1_kwargs(sbm, back, sh=sh, direct=direct),
            )
        return b

    def _back_launch(self, sbm: int, inv_pipe: bool, b: _SplitBuild, shared: bool):
        """The back launch: it does not depend on how the front dispatches (but on its service workers)."""
        sh = b.back_kwargs.get("sh", ())
        key = (sbm, inv_pipe, shared, b.back_kwargs["part"], sh, tuple(b.back_kwargs.get("direct", ())),
               b.back_kwargs["tile_n"], bool(b.back_kwargs.get("sh_g2_late")),
               bool(b.back_kwargs.get("sched_fast")), self._cf())
        back = self._back_launches.get(key)
        if back is None:
            info1, _ = self._gemm1_args(None, None, None, b.back_kwargs)
            back = self._back_launches[key] = self._fused_launch(
                sbm, inv_pipe, info1, back=b.back_kwargs["part"], shared=shared, sh=sh)
        return back

    def _table(self, tokens: int) -> torch.Tensor:
        """GEMM2's and the combine's scalars, the int64 table the kernel reads after its stage1
        phase (``fused.G2_TAB`` order). Built once per token count, eagerly: a host copy cannot be
        captured in a CUDA graph."""
        tab = self._tabs.get(tokens)
        if tab is not None:
            return tab
        t, lay = self.tables, self.layout
        vals = dict(
            c_m=(t.nvm + 255) // 256 * 256, tile_end=t.expert_tile_end.data_ptr(),
            stids=t.srcmap.data_ptr(), sweights=t.wts.data_ptr(), trb=t.tile_row_base.data_ptr(),
            num_valid=t.num_valid.data_ptr(), out_row=self.prep.pf.data_ptr(),
            send_base=self.mem.ptr + lay.off_s, dev_comm=self.dev_comm.ptr, win=self.win.handle,
            cdone=self.cdone.data_ptr(), tile_base=self.pair_cfg.data_ptr(),
            cursor=self.parity.data_ptr(), idx_send=self.pf_counters.data_ptr(),
            c_win=self.win.handle, c_inv=self.inv.data_ptr(), c_out=self.out.data_ptr(),
            c_comb_inp=self.mem.ptr + self.off_comb, c_fin=self.combine_fin.data_ptr(),
            c_dev_comm=self.dev_comm.ptr, c_nblocks=self.comb_blocks, c_tokens=tokens,
        )
        tab = torch.tensor([int(vals[k]) for k in _fused.G2_TAB], dtype=torch.int64, device=self.device)
        self._tabs[tokens] = tab
        return tab

    # --- the call -----------------------------------------------------------------------------

    def _routing(self, x, topk_ids, topk_weights):
        """(tokens, ids, weights, gemm1's ``router``): the caller's routing, or with no ids the in-kernel
        router's buffers (the launch fills them)."""
        if topk_ids is not None:
            return self._check_inputs(x, topk_ids, topk_weights), topk_ids, topk_weights, ()
        tokens = int(x.shape[0])
        if not (0 < tokens <= self.max_tok and self.router_in_launch(tokens)):
            raise ValueError(f"no in-kernel router for a call of {tokens} tokens: pass topk_ids / topk_weights")
        ids, wts = self.rt_ids[:tokens], self.rt_wts[:tokens]
        return self._check_inputs(x, ids, wts), ids, wts, self._rt

    def __call__(self, x: torch.Tensor, topk_ids: torch.Tensor | None = None,
                 topk_weights: torch.Tensor | None = None,
                 shared_add: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` bf16 ``[T, hidden]``, ``topk_ids`` int32 ``[T, topk]`` (global expert ids) and
        ``topk_weights`` fp32 ``[T, topk]``, ``T <= m_max``. Returns bf16 ``[T, hidden]``: the
        top-k weighted sum of the experts' outputs. Issued on the current stream.

        ``shared_add``: a bf16 ``[T, hidden]`` (the shared expert's output) the combine adds to the
        result; the bits are those of ``op(x, ids, w) + shared_add`` on bf16 tensors."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        tokens, topk_ids, topk_weights, router = self._routing(x, topk_ids, topk_weights)
        sbm, inv_pipe = self.sort_block_m(tokens), inv_pipe_for(tokens)
        sh = self._sh(tokens, sbm)
        shared_ptr = self._shared_rows(shared_add, tokens, sh)
        b = self._build(sbm, inv_pipe, x, topk_ids, topk_weights, shared=bool(shared_ptr), sh=sh,
                        direct=self._direct(tokens), router=router,
                        one_list=self._one_list(tokens))
        _, args1 = self._gemm1_args(x, topk_ids, topk_weights, b.g1_kwargs)
        args2 = [
            self.tables.out.view(torch.uint8).view(-1), self.w2.view(-1), self.tables.out_scale,
            self.w2_scale.view(-1), fx.Int64(self.p2p_comb.data_ptr()),
            fx.Int64(self._table(tokens).data_ptr()),
        ]
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        _run_compiled(
            b.fused, *args1, *args2, fx.Int64(self.hbar.data_ptr()), fx.Int64(self.stamps.data_ptr()),
            fx.Int64(shared_ptr), stream,
        )
        return self.out[: tokens * self.hidden].view(tokens, self.hidden)

    # --- the call in two launches ---------------------------------------------------------------

    def dispatch(self, x: torch.Tensor, topk_ids: torch.Tensor | None = None,
                 topk_weights: torch.Tensor | None = None) -> None:
        """The front launch of a call in two launches (arguments as :meth:`__call__`): it quantises the
        tokens, posts every dispatch put and builds this rank's receive layout. It does not wait for the
        copies: the copy engines go on after the launch ends, so kernels issued on this stream between
        ``dispatch`` and :meth:`finish` (the shared expert, for one) run while the tokens are in flight.
        Every ``dispatch`` needs its ``finish`` before the next call on this instance."""
        if self.prep is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        if self._pending is not None:
            raise RuntimeError("finish() the last dispatch() first")
        tokens, topk_ids, topk_weights, router = self._routing(x, topk_ids, topk_weights)
        sbm, inv_pipe = self.sort_block_m(tokens), inv_pipe_for(tokens)
        sh = self._sh(tokens, sbm)
        b = self._build_split(sbm, inv_pipe, sh, self._direct(tokens), router)
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        self._gemm1_args(x, topk_ids, topk_weights, b.front_kwargs, stream)
        self._pending = (tokens, sbm, inv_pipe, b, sh)

    def finish(self, shared_add: torch.Tensor | None = None) -> torch.Tensor:
        """The back launch of a call in two launches: GEMM1 on the rows as they land, GEMM2, the return
        and the combine. Returns what :meth:`__call__` returns (``shared_add`` as there)."""
        if self._pending is None:
            raise RuntimeError("finish() needs a dispatch()")
        tokens, sbm, inv_pipe, b, sh = self._pending
        self._pending = None
        shared_ptr = self._shared_rows(shared_add, tokens, sh)
        back = self._back_launch(sbm, inv_pipe, b, bool(shared_ptr))
        _, args1 = self._gemm1_args(None, None, None, b.back_kwargs)
        args2 = [
            self.tables.out.view(torch.uint8).view(-1), self.w2.view(-1), self.tables.out_scale,
            self.w2_scale.view(-1), fx.Int64(self.p2p_comb.data_ptr()),
            fx.Int64(self._table(tokens).data_ptr()),
        ]
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        _run_compiled(
            back, *args1, *args2, fx.Int64(self.hbar.data_ptr()), fx.Int64(self.stamps.data_ptr()),
            fx.Int64(shared_ptr), stream,
        )
        return self.out[: tokens * self.hidden].view(tokens, self.hidden)

    def sort_block_m(self, tokens: int) -> int:
        """Rows per GEMM1 M tile for a call of ``tokens``: :func:`sort_block_m_for`, but 128 when
        64-row tiles of this instance's capacity do not fit GEMM1's LDS table (a large
        ``m_max``)."""
        if _dev_int("MEGA_DEV_SBM"):  # DEV-ONLY
            return _dev_int("MEGA_DEV_SBM")
        sbm = sort_block_m_for(tokens)
        return 128 if sbm == 64 and not self._sbm64 else sbm

    def take_overflow_rows(self) -> int:
        """Rows that went past the end of the return send buffer since the last check (they took
        the CU-store path; nothing is dropped). Syncs the device. Raises if a row fell outside
        the run its closed form placed it in, which would mean a wrong layout."""
        torch.cuda.synchronize()
        rows, bad = (int(v) for v in self.pf_counters[:2].tolist())
        self.pf_counters.zero_()
        if bad:
            raise RuntimeError(f"rank {self.rank}: {bad} rows lie outside their closed-form run")
        return rows

    # --- checks and lifetime --------------------------------------------------------------------

    def _check_weights(self, w1, w1_scale, w2, w2_scale):
        e, h, i = self.epr, self.hidden, self.inter
        want = {
            "w1": (w1, e * 2 * i * h // 2),
            "w2": (w2, e * h * i // 2),
            "w1_scale": (w1_scale, e * 2 * i * h // 32),
            "w2_scale": (w2_scale, e * h * i // 32),
        }
        for name, (t, numel) in want.items():
            nbytes = t.numel() * t.element_size()
            if nbytes != numel:
                raise ValueError(f"{name} must hold {numel} bytes, got {nbytes}")
            if t.device.type != "cuda":
                raise ValueError(f"{name} must be on a GPU, got {t.device}")

    def _check_inputs(self, x, ids, wts) -> int:
        tokens = int(x.shape[0])
        if not 0 < tokens <= self.max_tok:
            raise ValueError(f"tokens={tokens} must be in [1, {self.max_tok}]")
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, self.hidden) or not x.is_contiguous():
            raise ValueError(f"x must be a contiguous bf16 [{tokens}, {self.hidden}], got {x.dtype} {tuple(x.shape)}")
        if ids.dtype != torch.int32 or tuple(ids.shape) != (tokens, self.topk) or not ids.is_contiguous():
            raise ValueError(f"topk_ids must be a contiguous int32 [{tokens}, {self.topk}]")
        if wts.dtype != torch.float32 or tuple(wts.shape) != (tokens, self.topk) or not wts.is_contiguous():
            raise ValueError(f"topk_weights must be a contiguous float32 [{tokens}, {self.topk}]")
        return tokens

    def _shared_rows(self, shared_add, tokens: int, sh: tuple) -> int:
        """The address of the bf16 rows the combine adds: the in-kernel shared expert's (``sh``), else
        ``shared_add``'s (0 for None)."""
        if sh and sh[0]:
            if shared_add is not None:
                raise ValueError("shared_add and the in-kernel shared expert (fuse_shared) exclude each other")
            return self.sh_out.data_ptr()
        return self._check_shared(shared_add, tokens)

    def _check_shared(self, shared_add, tokens: int) -> int:
        """``shared_add``'s address (0 for None)."""
        if shared_add is None:
            return 0
        if (shared_add.dtype != torch.bfloat16 or tuple(shared_add.shape) != (tokens, self.hidden)
                or not shared_add.is_contiguous() or shared_add.device.type != "cuda"):
            raise ValueError(f"shared_add must be a contiguous bf16 [{tokens}, {self.hidden}] on the GPU")
        return shared_add.data_ptr()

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
        self._builds.clear()
        self._split_builds.clear()
        self._back_launches.clear()
        self._pending = None
        self._tabs.clear()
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


__all__ = ["MegaMoeOp", "inv_pipe_for", "sort_block_m_for"]
