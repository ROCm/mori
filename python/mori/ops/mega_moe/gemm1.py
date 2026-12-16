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
# SPDX-License-Identifier: Apache-2.0
"""MegaMoEV2 GEMM1 whose A rows come from the cco window ``[S | R]`` through ``rowmap``.

Same compute as aiter's ``compile_gemm1`` (``do_tile``, the epilogue, the B loaders are
aiter's own, so the output is bit for bit the same); only where A comes from differs.
aiter's dispatch copies every routed row into an expert-major ``rx``. Here the rows are
where ``prepare`` and the peers' puts left them, once per (token, rank), and a tile finds
its rows through ``rowmap`` (``sdma_dispatch.Arena``)::

    row r of a tile (an expert-major row)  ->  rowmap[r]  ->  row of the window

A row of the window is ``K`` fp8 bytes then ``K / 32`` e8m0 scales, ``row_bytes`` apart, so
one index gives both the A row and its scale.

Phase 1c: the gated kernel always builds the receive layout itself (no separate layout kernel,
no start gate of its own); local_first, sched_layout, layout_blocks, arrival_order,
sched_cache_need, pair_k and the ``S1_NO_URP`` switch are gone.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.gemm1 import _LdsF32View, do_tile
from ._vendor.gemm_util import (
    AS2RLoader,
    AScaleLoader,
    ATileLoader,
    BScaleLoader,
    BWeightLoader,
    MfmaScaleGU,
    SiluQuantEpilogue,
    TileScheduler,
    _load_row_map_subgroup,
    wait_lds_barrier,
)
from ._vendor.tensor_shim import (
    _run_compiled,
    buf_copy_load,
    ptr_buf_tensor,
)

from .dispatch import (
    direct_arm,
    direct_lds_bytes,
    direct_order_lds_bytes,
    direct_publish,
    direct_put_ordered,
    direct_put_rows,
    direct_token_rows,
    direct_token_stage,
    layout_small,
    layout_small_lds_words,
    make_direct_sort,
    quant_token_rows,
    BAR_GROUP,
    PHASES_VER,
    SCH_HEAD,
    SCH_LDONE,
    SCH_RQ,
    SCH_TAIL,
    SCH_XHEAD,
    SCH_XLISTS,
    SCH_XTAIL,
    Arena,
    layout_lds_words,
    layout_phase,
    make_prepare_phase,
    memrealtime,
    memtime,
    post_rest_chunks,
    sched_fast_lds_words,
    sched_lds_words,
    sched_xcd_base,
    sched_xcd_cap,
    scheduler_fast,
    scheduler_phase,
)
from .lever2 import _a as l2a
from .lever2 import l2_add, l2_lds, l2_row_tile, l2_table, store_quant_wt
from .lever2 import off_done as l2_off_done
from .lever2 import off_q as l2_off_q
from .lever2 import off_tail as l2_off_tail
from ._vendor.dispatch import _wave_inclusive_scan_i32
from ._vendor import router_tiles as _router
from ._vendor import shared_tiles as _shared_tiles
from ._vendor.shared_tiles import (
    make_v41_shared_gemm1,
    make_v41_shared_gemm2,
    v41_shared_lds_bytes,
    v41_shared_units,
)
from .tile_hoist import (
    HoistATileLoader,
    do_tile_split,
    epi_stage_c,
    sa_pack_issue,
    sa_pack_rows,
    sa_pack_store,
    stage_issue,
    stage_store,
    store_quant_remat,
    tile_main,
)

#: ``trace``: int64 slots per workgroup, and work items recorded per workgroup (8 + 3 * items).
TRACE_STRIDE = 2048
TRACE_SLOTS = (
    5  # per item: gate start, gate passed, done (100 MHz); passed, done (s_memtime)
)
TRACE_ITEMS = (TRACE_STRIDE - 8) // TRACE_SLOTS
RF_TILE, RF_NEXT = 0, 1  # ``ready_first``: words of the ``rf`` LDS array
#: ``hoist_prologue``: words of ``rf``. HA_*: the NEXT tile (ticket, m-tile, its table entries),
#: written by thread 0, read by all after a barrier. HB_*: the ticket after it, its m-tile and
#: whether its ready-queue slot was read (thread 0 only).
HA_T, HA_M, HA_TRB, HA_TIB, HA_EXP, HB_T, HB_M, HB_OK = range(8)
#: lever 2's LDS words after the 3 x 64 table: the current tile (m-tile, expert), then the pending one
L2_CUR, L2_PREV = 192, 194
#: ``xcd_order``: word of ``rf`` = the XCD list this workgroup claims from (thread 0)
HX_Q = 8
#: ``xcd_steal`` 2: word of ``rf`` = 1 once thread 0 has seen the whole ready queue published
HX_F = 9
#: in the kernel name and closure of a ``hoist_prologue`` build: bump when ``tile_hoist`` changes
HOIST_VER = 9
#: F6 (addendum, pipeline pricing; phase-stamp builds with lever 2): past the per-workgroup stamps, per ready-queue
#: position q < G1_RQ_MAX [G1_RQ0 + 2 q] = when the row tile was published, [+1] = the row tile; per workgroup b and
#: tile i < G1_T_MAX [G1_T0 + G1_T_MAX b + i] = when tile i's K loop was done (after its vmcnt(0) + barrier)
G1_RQ0, G1_RQ_MAX = 8192, 2048
G1_T0, G1_T_MAX = G1_RQ0 + 2 * G1_RQ_MAX, 64
#: DEV (``dev_sig``; phase-stamp builds): ``DEV_WORDS`` int64 past the tile records. [DEV_SCH0 + SCH_TR_*] the
#: scheduler wave's trace slots; [DEV_PUT0 + 16 k + d] wave d of the first put workgroup at step k (0 rows
#: quantised, 1 last row put returned, 2 signal put returned, 3 ordered: sort done); [DEV_SIG0 + 16 s + c] the
#: comm workgroup's poller lane saw signal c (the last slot: every later one) of source s
DEV_B0, DEV_WORDS = G1_T0 + 256 * G1_T_MAX, 256
DEV_SCH0, DEV_PUT0, DEV_SIG0 = DEV_B0, DEV_B0 + 64, DEV_B0 + 128
#: DEV (``dev_p1``: the shared expert's units and the tail of the launch), int64 words from DEV_P1_OFF:
#: per workgroup b [8 b + 0] its late GEMM2 loop starts (``fused``), [+ 1] it arrives at handoff B, [+ 2] its last
#: late GEMM2 unit ends, [+ 3] GEMM1 units it ran, [+ 4] every return has landed (its combine can start), [+ 5] /
#: [+ 6] its two combine blocks end; per late GEMM2 unit u [DEV_P1_G2 + 2 u] start, [+ 1] end; per GEMM1 unit u
#: [DEV_P1_G1 + 2 u] start, [+ 1] end; [DEV_P1_M3 + 8 + s] / [+ 16 + s] workgroup 0 sees source s's return flag /
#: signal after handoff B; the return's sender side (``gemm2``'s comm waves), per destination p [DEV_P1_RET + 8 p +
#: 0] the peer has read the call before, [+ 1] first put issued, [+ 2] last chunk complete, [+ 3] last put issued,
#: [+ 4] flag published, [+ 5] rows, [+ 6] chunks, [+ 7] the last chunk's put is about to be issued; and (the
#: poller, ``dev_ret_poll``) [DEV_P1_RET + 64 + s] /
#: [+ 72 + s] the comm workgroup's spare wave sees source s's flag / signal, whatever handoff B does; the combine
#: (``stage2.build_combine(dev_addr=)``), per combine block v [DEV_P1_CMB + 8 v + 0] its wait for the peers is over
#: (phase A), [+ 1] its tokens are summed (phase B), [+ 2] its ``fin`` atomic is done, [+ 3] (the last block out)
#: ``counter`` and every peer's ``done`` are stored, and for its first token [+ 4] the first row load is issued,
#: [+ 5] the first chunk is stored, [+ 6] the last chunk is stored ([+ 7]: spare, written by the other threads)
DEV_P1_OFF, DEV_P1_WORDS = DEV_B0 + DEV_WORDS, 8 * 256 + 1024 + 1024 + 256 + 8 * 512
DEV_P1_G2, DEV_P1_G1, DEV_P1_M3, DEV_P1_RET, DEV_P1_CMB = 2048, 3072, 4096, 4160, 4352

#: The shared expert's sync words (``compile_gemm1_sdma(sh=)``; i32, a 128 B line each): the workgroups whose
#: token rows are in memory / the GEMM1 unit tickets / the GEMM2 unit tickets / the finished GEMM1 units.
#: All zero between calls (``fused`` puts them back after handoff B).
SH_READY, SH_HEAD1, SH_HEAD2, SH_DONE1 = 0, 32, 64, 96
#: ... and (``direct``) the call is armed
SH_ARMED = 128
#: the direct dispatch: per destination rank, put workgroups (past the first) that have posted their rows
SH_PUTD = 160
#: the in-kernel router: workgroups whose GEMV waves are in memory / gate workgroups whose rows are
SH_RG, SH_ROUTED = 192, 224
#: token-level staging: this rank's route cursor per destination rank (one i32 each)
SH_CUR = 256
#: SDMA aggregate rows: tokens whose row packets are placed
SH_PLACED = 288
#: Entries of the shared expert's int64 address table, in this order.
SH_TAB = ("gate_up", "gate_up_scale", "down", "down_scale", "act", "act_scale", "out")
#: in the kernel name: bump when the shared units' code (here or in ``_vendor.shared_tiles``) changes
SH_VER = 20


def sh_sync_words(max_tok: int, bm: int) -> int:
    """i32 words of the shared expert's sync area."""
    return SH_PLACED + 32


class WindowAScaleLoader(AScaleLoader):
    """``AScaleLoader`` for scales that sit at the end of a window row.

    aiter's loader finds the scales of source row ``s`` at ``s * n_scale``; here they are at
    ``s * row_bytes + K``. Always gathers through ``rowmap`` (aiter's does so only from
    ``sort_block_m`` 128 up).
    """

    def __init__(self, *, row_bytes, **kw):
        super().__init__(indexed_input=True, **kw)
        self._row_groups = row_bytes // 16  # window row stride, in 16 B units
        self._first_group = (
            self._n_scale * 32
        ) // 16  # the scales start after the K payload bytes

    def stage(self, lds_ascale, tile_row_base_i32):
        groups_per_row = self._n_scale // 16
        padded_groups_per_row = max(16, groups_per_row)
        slots = self._sort_block_m * padded_groups_per_row

        @flyc.jit
        def copy_slot(slot: fx.Int32):
            if slot < fx.Int32(slots):
                row = slot // fx.Int32(padded_groups_per_row)
                group = slot % fx.Int32(padded_groups_per_row)
                if group < fx.Int32(groups_per_row):
                    lane = self._tx & fx.Int32(63)
                    packed = _load_row_map_subgroup(
                        self._row_map_rsrc,
                        tile_row_base_i32 + row,
                        lane,
                        padded_groups_per_row,
                    )
                    source_row = packed & fx.Int32(0xFFFFFF)
                    v = buf_copy_load(
                        self._rsrc,
                        source_row * fx.Int32(self._row_groups)
                        + fx.Int32(self._first_group)
                        + group,
                        fx.Int32,
                        unit_elems=4,
                    )
                    lin = row * fx.Int32(groups_per_row) + group
                    dst = fx.make_view(
                        fx.add_offset(
                            fx.recast_iter(fx.Int32, lds_ascale.ptr), lin * fx.Int32(4)
                        ),
                        fx.make_layout(4, 1),
                    )
                    fragment = fx.make_rmem_tensor(4, fx.Int32)
                    fragment.store(v)
                    fx.copy(
                        fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32),
                        fragment,
                        dst,
                    )

        for c in range_constexpr(0, slots, self._total_threads):
            copy_slot(fx.Int32(c) + fx.Int32(self._tx))


class PackedWindowAScaleLoader(WindowAScaleLoader):
    """``sa_pack``: the A scales in LDS as ``tile_hoist.sa_pack_store`` writes them, one 16-byte
    record per (k-step, lane // 16, lane % 16) holding the packed word of each scale group, so
    ``load_step`` is one ``ds_read_b128`` instead of 16 ``ds_read_u8`` (same words)."""

    def load_step(self, lds_ascale, kstep_i32):
        rec = (kstep_i32 * fx.Int32(4) + fx.Int32(self._lane // 16)) * fx.Int32(
            16
        ) + fx.Int32(self._lane % 16)
        ptr = fx.add_offset(lds_ascale.ptr, fx.make_int_tuple(rec * fx.Int32(16)))
        v = Vec(
            fx.make_view(fx.recast_iter(fx.Uint8, ptr), fx.make_layout(16, 1)).load()
        ).bitcast(fx.Int32)
        return [fx.Int32(v[g]) for g in range(self._n_groups)]


#: F3: per built launch (``id(launch)``; the builder is cached), its kernel function, LDS struct and launch
#: attributes, for the single-launch kernel (``fused``), which calls this kernel's body as its stage1 phase
BUILT = {}


# fmt: off
@functools.cache
def compile_gemm1_sdma(
    *, model_dim: int, inter_dim: int, row_bytes: int, source_rows: int, expert_offset: int = 0,
    sort_block_m: int = 128, tile_n: int = 512, tile_k: int = 256, num_waves: int = 8,
    pipe_weights: bool = True, mfma_amajor: bool = True, swizzle_a: bool = True,
    async_a_copy: bool = True, use_tile_resource: bool = True, waves_per_eu_hint: int = 2,
    b_cache_modifier: int = 0, swiglu_limit: float = 0.0, num_cu: int = 256,
    gate_arena: Arena | None = None, gate_rank: int = 0, trace: bool = False,
    fuse_prepare: bool = False, prep_trace: bool = False, prep_split: int = 3,
    prep_unroll: int = 1, ready_first: bool = False, no_plan: bool = False,
    hoist_prologue: bool = False, kpipe: int = 0, kunroll: int = 1, xcd_order: bool = False,
    xcd_steal: int = 1, fin_off: bool = False, sa_pack: bool = False, a_dbuf: int = 0,
    epi_remat: int = 0, device_arm: bool = False, ph_addr: int = 0, l2_state: int = 0, l2_bmx: int = 0,
    part: str = "all", row_puts: bool = False, sh: tuple = (), direct: tuple = (), router: tuple = (),
    sh_g2_late: bool = False, dev_sig: bool = False, dev_ord_nogate: bool = False, sched_fast: bool = False,
    dev_p1: bool = False, late_claim: bool = False,
):
    # fmt: on
    """Persistent GEMM1, one workgroup per CU, flat (m tile, n tile) work item per step.

    With ``gate_arena`` (the ``Arena`` of the prepare) the kernel does the receiving side
    itself instead of leaving it to a ``wait`` kernel:

    * workgroup 0 is the comm workgroup: it puts the chunks of my runs that ``prepare`` did
      not (``post_rest_chunks``; ``prepare`` put the first ``early_chunks``), and the other
      workgroups compute;
    * the compute workgroups first build the receiver's layout (``layout_phase``): it waits
      for every source's route flag, does the one acquire, and ends in a rendezvous that
      releases the tables it wrote; only then is ``num_valid`` read to size the tile loop;
    * then, before each tile, a workgroup waits for the chunks of every peer's run that the
      tile's expert needs (``need``, and the SDMA signal counters, which count from
      ``sig_base``). A tile whose chunks have landed starts at once, so the GEMM runs while
      later chunks are in flight. There is no fence per tile: see the comment there.

    Without ``gate_arena`` it is the plain static loop over tables built beforehand.

    ``fuse_prepare`` (with ``gate_arena``): the prepare (``prepare_phase``: plan, route staging,
    quant, the early puts) runs first in the same kernel, so a call is ONE launch. Workgroup 0
    puts the early chunks inside it, then waits for every worker to have quantised its rows
    (``qdone``, one-way arrivals) before it puts the rest; the workers go on to the layout.
    The prepare's LDS (plan + quant store swizzle) is lent out of the pool.
    ``part`` (with ``ready_first``): ``"all"`` is the whole kernel. ``"front"`` (with ``fuse_prepare``) stops
    after the prepare, the puts of every chunk and the receiver's layout: no tile runs, and the kernel does not
    wait for the copies, which the engines go on with after it ends. ``"back"`` (without ``fuse_prepare``)
    starts at the tile scheduler and the tile loop, on the tables and counters a ``"front"`` launch of the same
    call left (the launch boundary is the release and the acquire of those tables). ``"prep"`` / ``"lback"``
    cut one step earlier: ``"prep"`` is the prepare and the puts only (it waits for no other rank), and
    ``"lback"`` starts at the layout.

    ``row_puts`` (with ``fuse_prepare``): the prepare quantises a token once and puts every chunk itself, a
    row per SDMA packet (``make_prepare_phase``); the comm workgroup then posts no rest chunks.

    ``sh`` = (table address, sync address, service workers NS, m-tile rows, GEMM1 unit columns, GEMM2 unit
    columns, GEMM1 K split): the shared expert (``_vendor.shared_tiles``: MXFP8, DeepSeek-V4.1-Flash) inside the
    kernel. Workgroups ``0 .. NS`` are the service workgroups: they alone run the prepare and the layout (their
    grid barriers count ``NS + 1`` / ``NS`` workgroups, on counters of their own). The other workgroups take the
    shared expert's units by ticket while the service workgroups wait on each other and on the other ranks:
    GEMM1 units (an m-tile of this rank's tokens x a column block; input: the token-major send rows, so
    ``row_puts``), then GEMM2 units, each after its m-tile's GEMM1 units; then they wait for the layout and join
    the tile loop. The int64 table holds the addresses of gate_up, its scales, down, its scales, the activation,
    its scales and the bf16 output rows; the i32 sync words (``SH_*``) are left at zero by the launch that ends
    the call (``fused``). In a ``"back"`` / ``"lback"`` build ``sh`` only gives ``NS``. A table address of 0: no
    shared expert, only the roles (the other workgroups quantise, then wait for the layout).

    ``direct`` (with ``sh``): the direct dispatch in place of the prepare, with no plan over the grid, no
    ``need`` and no ``qdone``. The last workgroup puts the token rows as they are, as soon as they are quantised:
    a row per SDMA packet to the same row of the destination's run, ONE signal per destination
    (``dispatch.direct_put_rows``). Meanwhile service workgroup ``1 + d`` stages this rank's routes for rank
    ``d`` sorted by expert (``dispatch.make_direct_sort``), and the comm workgroup arms the call. The service
    workgroups then run the receiver's layout, which merges the sources' sorted routes (one grid rendezvous),
    and take shared units that are left; the tile scheduler publishes a tile when every source's run has landed
    (``full_wait``). Mode bit 16 (with mode 0; "ordered landing"): ONE put workgroup posts every destination's
    rows in the order its GEMM1 uses them, 64 rows a put call with a remote signal each
    (``dispatch.direct_put_ordered``), and the scheduler publishes an expert's tiles when the chunks that hold
    its rows have landed (``need``), not the whole run.

    ``sched_fast`` (with ``ready_first``): the tile scheduler with a short round (``dispatch.scheduler_fast``).

    ``dev_sig`` (DEV, with ``ph_addr`` and ``direct``): stamps of the signal path (``DEV_*``).
    ``dev_ord_nogate`` (DEV, negative control of ordered landing): the scheduler waits for no chunk.
    ``dev_p1`` (DEV, with ``ph_addr``): a workgroup records the shared GEMM1 units it ran (``DEV_P1_OFF``).

    ``ready_first`` (with ``gate_arena``): the per-tile SDMA gate is gone. One wave of the comm
    workgroup is a TILE SCHEDULER (``scheduler_phase``): it watches the SDMA signal levels and
    appends m-tiles to a ready queue (``Stage1SdmaPrepare.sched``) in the order they become
    ready. A worker takes a ticket (``atomic_add`` on ``head``), q = ticket // n_tiles, waits
    for ``rq_tail > q`` (one lane, ``s_sleep``), reads ``rq[q]`` = the m-tile and runs its
    (n_tile = ticket % n_tiles) work item. It exits when its ticket is past the last m-tile.
    No worker reads a signal or ``need``. ``arm`` must zero ``sched`` (``sched=True``).

    ``no_plan`` (the prepare's): no ``need`` exists, so a tile (or the scheduler) waits for ALL
    of every source's chunks of this call (``expected``).

    ``tile_opt`` (``run_stage1.py --tile-opt``) is the set of switches below that pays at each
    sort_block_m: all but ``kunroll`` 2 at 128, all but ``sa_pack`` / ``epi_remat`` at 64.

    ``hoist_prologue`` (with ``ready_first``): the next tile's ready-slot read and prologue run inside
    the current tile (``tile_hoist``), each step issued one window before its result is used (windows:
    the K loop, the two halves of the epilogue). Thread 0: after the K loop it claims the ticket after
    next and reads the tail; between the epilogue halves it reads that ticket's ready-queue slot; at the
    next K-loop start (after its first loads) it reads the next tile's table entries (tile_row_base,
    tile_input_base, expert). All lanes: after the K loop the next tile's rowmap words; between the
    epilogue halves A k-step 0 and the A scales, global -> registers; after the epilogue's closing
    barrier both to LDS (the same bytes and places as ``do_tile``). The next tile then starts with an
    LDS barrier only. A ready-queue slot not yet published when it is read is read the old way,
    blocking, after the next K loop. Same LDS.

    ``kpipe`` (with ``hoist_prologue``; 0 = off): 1 = the K loop of ``tile_main`` loads the next A
    k-step through registers instead of ``buffer_load ... lds`` (``tile_hoist``'s ``KPIPE``).

    ``kunroll`` (with ``kpipe`` 1; 1 = off): 2 = the K loop body is two k-steps with two B register sets
    that alternate (``tile_hoist``), so no loop-carried B copies. Same arithmetic.

    ``xcd_order`` (with ``hoist_prologue``): XCD-affine tile order. The scheduler also appends each
    published m-tile's work items to 8 per-XCD lists (n-tile n of expert e to list (e * N + n) mod 8,
    ``scheduler_phase``), and workgroup ``bid`` (on XCD ``bid % 8``) claims ONE work item at a time
    from list ``bid & 7``, so slice (e, n) always runs on one XCD and its weights are fetched into
    that XCD's L2 only. A claim is a ticket ``j * 8 + list``; it resolves when the list's tail passes
    j (the ready-queue semantics: only published m-tiles are listed). When the whole queue is
    published and the list is exhausted, thread 0 steals from another list.

    ``xcd_steal`` (with ``xcd_order``): 1 = once the whole queue is published, the next lists in turn
    (y + 1, y + 2, ...: one round trip each), resolved after the next K loop, in front of that tile's
    epilogue. 2 = one round trip reads all 8 heads and tails and claims from the list with the most
    left (``xsteal``); the claim after the K loop also reads the ready-queue tail, so a ticket found
    dead (the queue published, its list exhausted) is stolen for (or found to be the end) after the
    epilogue it was read in, not after the next K loop. A ticket still unresolved after the next K
    loop (rare: the queue was published in between) takes the path of 1. (``xsteal`` at that second
    place too costs 7 SGPRs, which reschedule the K loop.)

    ``fin_off`` (with ``ready_first``; same results, off = False): the final k-step's A buffer parity
    is opaque to LLVM (``tile_hoist.tile_main``'s ``FINOFF``), so its A ``ds_read`` addresses are not
    folded into constants hoisted out of the tile loop (at sort_block_m 128 they spill and are reloaded
    every tile). With ``hoist_prologue`` in ``tile_main``; without, the ready-first tile loop runs
    ``tile_hoist.do_tile_split`` (aiter's ``do_tile`` in pieces) with it instead of aiter's ``do_tile``.

    ``sa_pack`` (with ``hoist_prologue``, sort_block_m 128; same results, off = False): the A scales go
    to LDS packed (``tile_hoist.sa_pack_store``), one 16-byte record per (k-step, lane) holding the
    packed word of each scale group, so a k-step reads its A scales with one ``ds_read_b128``
    (``PackedWindowAScaleLoader``) instead of 16 ``ds_read_u8`` with a wait after each pair.

    ``a_dbuf`` (with ``kpipe`` 1; same results, off = 0): 1 = the K loop's A operand is
    double-buffered in registers: MFMA group g + 1's A ``ds_read`` pair is issued before group g's
    MFMAs, which are fenced with ``sched_barrier`` (``tile_hoist._pipe_am_dbuf``).

    ``epi_remat`` (with ``hoist_prologue``; same results, off = 0): 1 = the lane constants of the
    sa-pack writer (with ``sa_pack``: rowmap words, A-scale loads, packed LDS records) and of the store
    pass come from ``tile_hoist.opaque_lane``, so they are recomputed in the epilogue. Otherwise LLVM
    hoists them out of the tile loop, spills them, and reloads them each tile: each reload's ``vmcnt``
    wait also waits for the hoisted loads and the output stores in flight (8 serialised waits in the
    sa-pack writer).

    ``trace`` (with ``gate_arena``): thread 0 of each workgroup writes the clock (100 MHz) to
    ``trace[bid * TRACE_STRIDE + ...]``: ``[0]`` kernel start, ``[1]`` layout done, ``[2]``
    end, ``[3]`` its number of work items, and from ``[8]`` per item ``(gate start, gate
    passed, item done)``, up to ``TRACE_ITEMS`` items. Workgroup 0 (comm): start and end only
    (and, with ``ready_first``, the scheduler's ``SCH_TR_*`` slots).
    """
    # FlyDSL's cache key holds a closure's scalars only, not ``gate_arena``: its repr has to be
    # one, or a kernel compiled for another chunk_rows / early_chunks is reused.
    GATE_KEY = repr(gate_arena)
    gate_npes = gate_arena.npes if gate_arena else 0
    gate_epr = gate_arena.experts_per_rank if gate_arena else 0
    assert tile_k == 256 and model_dim % tile_k == 0 and tile_n % num_waves == 0
    assert (2 * inter_dim) % tile_n == 0
    n_per_wave = tile_n // num_waves
    n_tiles = (2 * inter_dim) // tile_n
    m_repeat = sort_block_m // 16
    num_acc_n = n_per_wave // 16
    assert num_acc_n % 2 == 0 and m_repeat % 2 == 0
    a_k_step_bytes = tile_k
    k_iters = model_dim // tile_k
    total_threads = num_waves * 64
    a_lds_size = sort_block_m * a_k_step_bytes
    a_lds_i32 = a_lds_size // 4
    lds_pool_bytes = max(2 * a_lds_size, sort_block_m * (tile_n // 2) * 4)
    n_scale_bytes = sort_block_m * (model_dim // 32)
    if source_rows * row_bytes >= 1 << 32:
        raise ValueError("the window exceeds the 32-bit buffer-resource range")
    if ready_first and not gate_arena:
        raise ValueError("ready_first needs gate_arena")
    sched_words = 0
    if ready_first:
        sched_words = sched_lds_words((gate_arena.max_routes + sort_block_m - 1) // sort_block_m,
                                      xcd_order)
        if sched_fast:
            sched_words = sched_fast_lds_words((gate_arena.max_routes + sort_block_m - 1) // sort_block_m, gate_arena)
        if sched_words * 4 > n_scale_bytes:
            raise ValueError(
                f"ready_first: the scheduler's per-tile table ({sched_words} words) does not fit "
                f"the A-scale LDS ({n_scale_bytes // 4} words) at sort_block_m={sort_block_m}")
        if gate_npes > 8 or gate_epr >= 65536:
            raise ValueError("ready_first: npes <= 8 and fewer than 65536 experts per rank")
    n_rounds = sort_block_m * (a_k_step_bytes // 16) // total_threads   # A k-step copy rounds
    if hoist_prologue:
        if not ready_first:
            raise ValueError("hoist_prologue needs ready_first")
        if not (pipe_weights and async_a_copy and mfma_amajor):
            raise ValueError("hoist_prologue: only pipe_weights + async_a_copy + mfma_amajor")
        if sort_block_m * (a_k_step_bytes // 16) % total_threads or not 1 <= n_rounds <= 4:
            raise ValueError("hoist_prologue: the A k-step must be 1..4 whole copy rounds")
        if max(16, model_dim // 32 // 16) != a_k_step_bytes // 16:
            raise ValueError("hoist_prologue: the A-scale rounds must be the A copy rounds")
    if kpipe and not hoist_prologue:
        raise ValueError("kpipe needs hoist_prologue")
    if xcd_order and not hoist_prologue:
        raise ValueError("xcd_order needs hoist_prologue")
    if xcd_steal not in (1, 2) or (xcd_steal != 1 and not xcd_order):
        raise ValueError("xcd_steal: 1, or 2 with xcd_order")
    if fin_off and not ready_first:
        raise ValueError("fin_off needs ready_first")
    if sa_pack and not (hoist_prologue and sort_block_m == 128 and num_waves * 64 == 512
                        and model_dim % 512 == 0 and model_dim <= 8192):
        raise ValueError("sa_pack: hoist_prologue, sort_block_m 128, 512 threads, model_dim a multiple "
                         "of 512 up to 8192")
    if fin_off and not (pipe_weights and async_a_copy and mfma_amajor):
        raise ValueError("fin_off: only pipe_weights + async_a_copy + mfma_amajor")
    if xcd_order and n_tiles > 32:
        raise ValueError("xcd_order: the XCD lists hold up to 4 n-tiles of an m-tile (N <= 32)")
    if epi_remat not in (0, 1) or (epi_remat and not hoist_prologue):
        raise ValueError("epi_remat: 0 / 1, with hoist_prologue")
    if kpipe not in (0, 1):
        raise ValueError("kpipe: 0 / 1")
    if a_dbuf not in (0, 1) or (a_dbuf and kpipe != 1):
        raise ValueError("a_dbuf: 0, or 1 with kpipe 1")
    if kunroll not in (1, 2) or (kunroll != 1 and kpipe != 1):
        raise ValueError("kunroll: 1, or 2 with kpipe 1")
    # the tile split (``do_tile_split``) only covers this config; aiter turns it off at small batches
    split_ok = bool(pipe_weights and async_a_copy and mfma_amajor)
    if gate_arena:
        if lds_pool_bytes < layout_lds_words(gate_arena) * 4:
            raise ValueError("the LDS pool is too small to lend the layout its words")
    PARTS = ("all", "front", "back", "prep", "lback")
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    if part != "all" and not (ready_first and gate_arena):
        raise ValueError("a part of the kernel needs ready_first and gate_arena")
    # what this build runs: the prepare and the puts / the receiver's layout / the scheduler and the tiles
    DO_PREP = part in ("all", "front", "prep")
    DO_LAYOUT = part in ("all", "front", "lback")
    DO_TILES = part in ("all", "back", "lback")
    if part != "all" and DO_PREP != bool(fuse_prepare):
        raise ValueError("parts front / prep need fuse_prepare; parts back / lback run no prepare")
    PART_KEY = PARTS.index(part)
    if row_puts and not fuse_prepare:
        raise ValueError("row_puts is the fused prepare's")
    ROWS = bool(row_puts)
    SH = bool(sh)
    NWK = num_cu - 1   # workers that run the prepare and the layout
    SH_TAB_ADDR = SH_SYNC = SH_NS = SH_BM = SH_G1 = SH_G2 = SH_KSPLIT = SH_N1 = SH_N2 = 0
    sh_g1 = sh_g2 = None
    if SH:
        SH_TAB_ADDR, SH_SYNC, SH_NS, SH_BM, SH_G1, SH_G2, SH_KSPLIT = (int(v) for v in sh)
        if not (ready_first and gate_arena):
            raise ValueError("sh needs the ready-first kernel")
        if fuse_prepare and not ROWS:
            raise ValueError("sh needs row_puts: the token rows are quantised once, token-major")
        if not 0 < SH_NS < num_cu - 1:
            raise ValueError(f"sh: 0 < NS < {num_cu - 1} service workers, got NS={SH_NS}")
        NWK = SH_NS
        if SH_TAB_ADDR:
            SH_N1, SH_N2 = v41_shared_units(model_dim, inter_dim, SH_G1, SH_G2)
            need = v41_shared_lds_bytes(model_dim=model_dim, inter_dim=inter_dim, bm=SH_BM, g1_cols=SH_G1,
                                        nw=num_waves)
            if need > lds_pool_bytes:
                raise ValueError(f"sh: the shared tiles need {need} LDS bytes, the pool has {lds_pool_bytes}")
            sh_g1 = make_v41_shared_gemm1(
                model_dim=model_dim, inter_dim=inter_dim, ksplit=SH_KSPLIT, swiglu_limit=swiglu_limit, bm=SH_BM,
                g1_cols=SH_G1, out_cm=1 | 16, nw=num_waves, x_pitch=row_bytes, xs_pitch=row_bytes)
            sh_g2 = make_v41_shared_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=SH_BM, g2_cols=SH_G2,
                                          nw=num_waves)
    # ``sh_g2_late``: the shared expert's GEMM2 units are not run here (``fused`` runs them after a workgroup's
    # routed GEMM2, before handoff B: they then do not take compute units away from the routed GEMM1)
    SH_G2_LATE = bool(sh_g2_late) and bool(SH_TAB_ADDR)
    SH_KEY = SH_TAB_ADDR + SH_SYNC + SH_NS + SH_BM + SH_G1 + SH_G2 + SH_KSPLIT + (1 << 20) * int(SH_G2_LATE)
    DIRECT = bool(direct)
    if DIRECT and not SH:
        raise ValueError("direct needs sh (the service workers and the sync words)")
    # ``direct``: (workgroups -- the last ones -- that put the rows, SDMA queues per peer they use, the
    # one-workgroup layout with unsorted routes)
    # (mode: 0 routes sorted per destination + the grid layout; 1 unsorted, a workgroup per destination + the
    # one-workgroup layout; 2 as 1, but every token's workgroup stages its own routes)
    # (+ 4: the layout's workgroup publishes the tiles itself, with no handoff to the comm workgroup's scheduler)
    SH_NP, DIRECT_Q, DMODE = (int(v) for v in direct) if DIRECT else (0, 1, 0)
    SCHED_LAYOUT = bool(DMODE & 4) and bool(DMODE & 3) and DO_LAYOUT and DO_TILES
    # (+ 8, with mode 2: the token's wave places its row packets with no doorbell; one ring per destination)
    AGG_ROWS = bool(DMODE & 8) and (DMODE & 3) == 2
    # (+ 16, with mode 0: ordered landing -- the rows posted in the order GEMM1 uses them, a signal per 64 rows)
    ORDERED = bool(DMODE & 16) and (DMODE & 3) == 0 and DIRECT
    DMODE &= 3
    SMALL, STAGE_TOK = int(DMODE >= 1), DMODE == 2
    if SMALL and sort_block_m > 64:
        raise ValueError("direct: the one-workgroup layout has tiles of at most 64 rows")
    if ORDERED and (SH_NP != 1 or DIRECT_Q != 1):
        raise ValueError("ordered landing: one put workgroup and one queue per peer")
    # DEV: the signal path's stamps; the ordered scheduler without its gate (the shift leaves no chunk count)
    DEV_SIG = bool(dev_sig) and bool(ph_addr) and DIRECT
    ORD_SHIFT = (31 if dev_ord_nogate else 16) if ORDERED else 0
    DIRECT_KEY = (SH_NP + 16 * DIRECT_Q + 256 * DMODE + 1024 * int(SCHED_LAYOUT) + 2048 * int(AGG_ROWS)
                  + 4096 * int(ORDERED) + 8192 * int(DEV_SIG) + 16384 * ORD_SHIFT)
    SCHED_FAST = bool(sched_fast) and bool(ready_first)
    SCHED_FAST_KEY = int(SCHED_FAST) + 2 * int(bool(dev_p1) and bool(ph_addr))
    DEV_P1 = bool(dev_p1) and bool(ph_addr)
    # workgroups whose ``ldone`` says the layout's tables are in memory
    LD_NB = 1 if SMALL else NWK
    # the workgroups that quantise the tokens: not the service ones, and not the ones that put the rows (DIRECT)
    SH_QW = num_cu - 1 - SH_NS - SH_NP
    if DIRECT and SH_QW < 1:
        raise ValueError("direct: no workgroup is left to quantise the tokens")
    # ``router`` (the launch that prepares; DIRECT): (gate weight bf16 [experts, hidden], bias fp32 [experts],
    # partials fp32, K splits, the routed scaling factor's fp32 bits, the largest token count)
    ROUTER = bool(router) and bool(fuse_prepare)
    RT_W = RT_BIAS = RT_PART = RT_SPLIT = RT_SCALE = RT_MAX = RT_WPW = RT_GW = RT_RPW = rt_experts = 0
    if ROUTER:
        if not DIRECT:
            raise ValueError("router needs the direct dispatch")
        if ORDERED:
            raise ValueError("ordered landing sorts the caller's ids: not with the in-kernel router")
        RT_W, RT_BIAS, RT_PART, RT_SPLIT, RT_SCALE, RT_MAX, RT_WPW = (int(v) for v in router)
        rt_experts = gate_npes * gate_epr
        RT_GW = _router.router_gw(rt_experts, RT_SPLIT, RT_WPW)
        # rows a GEMV workgroup gates (on waves 0, 8 / RT_RPW, ...)
        RT_RPW = next(r for r in (1, 2, 4, 8) if RT_GW * r >= RT_MAX)
        if RT_GW > num_cu - 1 - SH_NP - gate_npes or 8 % RT_WPW:
            raise ValueError("router: the GEMV workgroups must leave the comm, staging and put workgroups free")
        if lds_pool_bytes < _router.router_lds_bytes(rt_experts):
            raise ValueError("the LDS pool is too small for the router's gate")
    RT_KEY = RT_W + RT_BIAS + RT_PART + RT_SPLIT + RT_SCALE + RT_MAX + RT_WPW
    prepare_phase = direct_sort = None
    if DIRECT and SH_NS < gate_npes:
        raise ValueError("direct: one service workgroup per rank sorts the routes for it")
    if fuse_prepare and DIRECT:
        if lds_pool_bytes < max(direct_lds_bytes(gate_arena), direct_order_lds_bytes(gate_arena)):
            raise ValueError("the LDS pool is too small for the direct dispatch")
        direct_sort = make_direct_sort(rank=gate_rank, arena=gate_arena, epr=gate_epr, sort=not SMALL,
                                       ordered=ORDERED)
    elif fuse_prepare:
        if not gate_arena:
            raise ValueError("fuse_prepare needs gate_arena")
        prepare_phase, pcfg = make_prepare_phase(
            rank=gate_rank, arena=gate_arena, epr=gate_epr, quant_blocks=NWK,
            trace=prep_trace, split=prep_split, unroll=prep_unroll, prep_block=total_threads,
            fused=True, no_plan=no_plan, row_puts=row_puts,
            ready_addr=(SH_SYNC + 4 * SH_READY) if SH else 0,
            ready_count=SH_QW if SH else 0,
        )
        if pcfg.nblocks != NWK + 1 or pcfg.PB != total_threads:
            raise ValueError("the prepare's grid must be the GEMM1's grid")
        if lds_pool_bytes < pcfg.lds_bytes:
            # the quant store swizzle adds QLS_STRIDE (2304 B) per wave to the plan's LDS: 8
            # waves put pcfg.lds_bytes at ~6 KB + 18 KB. The pool is sort_block_m * tile_n / 2 *
            # 4 bytes (128 KB at 128x512), so there is room; a small tile_n / sort_block_m could
            # run out.
            raise ValueError(
                f"the LDS pool ({lds_pool_bytes} B) is too small to lend the prepare its "
                f"{pcfg.lds_bytes} bytes (quant store staging included)")

    ALoader = HoistATileLoader if hoist_prologue else ATileLoader
    HOIST_KEY = HOIST_VER  # a closure scalar, so the JIT cache key sees a tile_hoist change
    KPIPE_KEY = kpipe
    KUNROLL_KEY = kunroll
    XCD_KEY = int(xcd_order)
    XS2 = bool(xcd_order and xcd_steal == 2)
    XSTEAL_KEY = int(XS2)
    # ``late_claim`` (with ``hoist_prologue`` and one ticket list): the next ticket is claimed after the K loop, when
    # the next tile's front is needed, and none is held ahead (else one is, and a second from the K loop's end on)
    LATE1 = bool(late_claim and hoist_prologue and ready_first and not xcd_order)
    LATE1_KEY = int(LATE1)
    FINOFF_KEY = int(fin_off)
    SAPACK_KEY = int(sa_pack)
    ADBUF_KEY = int(a_dbuf)
    ER_KEY = int(epi_remat)
    XB = sched_xcd_base(gate_arena) if xcd_order else 0    # words of ``sched``
    # F2-A2: ``Stage1SdmaPrepare.arm`` inside the kernel (the fused prepare's start + the layout), so a
    # stage1 call needs no host-side routing counts and no arm kernels
    if device_arm and not ((fuse_prepare or part == "lback") and ready_first):
        raise ValueError("device_arm needs fuse_prepare (or the layout of part lback) and ready_first")
    DEVARM_KEY = int(device_arm)
    # F4 (U10): light per-workgroup phase stamps at a fixed address (a closure scalar, so in the key):
    # [8 * bid + 0] body entry, [+1] layout done (workers), [+2] tile loop / comm role end, [+3] tiles run,
    # F5: [+4] prepare done, [+5] first tile ready (hoisted loop), [+6] layout: routes seen, [+7] layout: counted
    PH_ADDR = int(ph_addr)
    # F4 lever 2 (``lever2``; only inside the one-launch kernel): the epilogue's stores written through, and each
    # tile published (one tile late) on its GEMM2 row tile's counter / ready queue at ``l2_state``
    L2_STATE, L2_BMX = int(l2_state), int(l2_bmx)
    if L2_STATE and not (ready_first and hoist_prologue and gate_arena is not None):
        raise ValueError("lever 2 is built for the ready-first, hoisted tile loop")
    if L2_STATE:
        assert gate_arena.experts_per_rank <= 64
    XCAP = sched_xcd_cap(gate_arena) if xcd_order else 0
    rf_bytes = 48 if xcd_order else 32
    if ready_first and L2_STATE:
        @fx.struct
        class SharedStorage:
            pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
            A_scale: fx.Array[fx.Int8, n_scale_bytes, 16]
            rf: fx.Array[fx.Int8, rf_bytes, 16]
            # lever 2: per local expert (first m-tile, m-tiles, first row tile) and the pending tile (cur, prev)
            l2t: fx.Array[fx.Int8, 4 * 200, 16]
    elif ready_first:
        @fx.struct
        class SharedStorage:
            pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
            A_scale: fx.Array[fx.Int8, n_scale_bytes, 16]
            # survives ``do_tile`` (which owns the pool): the chosen m-tile and the next ticket
            rf: fx.Array[fx.Int8, rf_bytes, 16]
    else:
        @fx.struct
        class SharedStorage:
            pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
            A_scale: fx.Array[fx.Int8, n_scale_bytes, 16]

    # fmt: off
    @flyc.kernel(name=f"mega_moe_gemm1_t{sort_block_m}x{tile_n}_rb{row_bytes}_r{expert_offset}_tr{int(trace)}"
                      f"_g{int(bool(gate_npes))}_fp{int(fuse_prepare)}_ps{prep_split}u{prep_unroll}"
                      f"pt{int(prep_trace)}_rf{int(ready_first)}np{int(no_plan)}_pv{PHASES_VER}"
                      + (f"_hp{HOIST_VER}" if hoist_prologue else "")
                      + (f"_kp{kpipe}" if kpipe else "")
                      + (f"_ku{kunroll}" if kunroll != 1 else "")
                      + ("_xo1" if xcd_order else "")
                      + ("_xs2" if XS2 else "")
                      + ("_lc1" if LATE1 else "")
                      + ("_fo1" if fin_off else "")
                      + ("_sp1" if sa_pack else "")
                      + (f"_ad{a_dbuf}" if a_dbuf else "")
                      + (f"_er{epi_remat}" if epi_remat else "")
                      + ("_da1" if device_arm else "")
                      + ("_ph" if ph_addr else "")
                      + ("_l2" if l2_state else "")
                      + ("" if part == "all" else f"_p{part}")
                      + ("_rw" if row_puts else "")
                      + (f"_sh{SH_NS}m{SH_BM}n{SH_G1}x{SH_G2}k{SH_KSPLIT}v{SH_VER}" if SH else "")
                      + ("_g2l" if SH_G2_LATE else "")
                      + (f"_dir{SH_NP}q{DIRECT_Q}m{DMODE}{'l' if SCHED_LAYOUT else ''}{'a' if AGG_ROWS else ''}"
                         f"{'o' if ORDERED else ''}{'n' if ORD_SHIFT == 31 else ''}{'d' if DEV_SIG else ''}"
                         if DIRECT else "")
                      + ("_sf" if SCHED_FAST else "")
                      + (f"_rt{RT_SPLIT}m{RT_MAX}w{RT_WPW}v{_router.ROUTER_VER}" if ROUTER else ""),
                 known_block_size=[total_threads, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_w: fx.Tensor, tile_row_base: fx.Tensor,
        tile_input_base: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor,
        out_scale: fx.Tensor, rowmap: fx.Tensor, nvm: fx.Int32, arg_dev_comm: fx.Int64,
        arg_win: fx.Int64, arg_sig_base: fx.Int64, arg_expected: fx.Int64, arg_win_handle: fx.Int64,
        arg_cnt: fx.Int64, arg_trace: fx.Int64,
        arg_hist: fx.Int64, arg_cursor: fx.Int64, arg_lbar: fx.Int64, arg_srcmap: fx.Int64,
        arg_wts: fx.Int64, arg_eids: fx.Int64, arg_trb: fx.Int64, arg_tib: fx.Int64,
        arg_nv: fx.Int64, arg_met: fx.Int64, arg_ete: fx.Int64, arg_sched: fx.Int64,
        p_ids: fx.Int64, p_x: fx.Int64, p_row_tok: fx.Int64, p_rowpos: fx.Int64, p_cum: fx.Int64,
        p_hist: fx.Int64, p_cursor: fx.Int64, p_bar: fx.Int64, p_wts: fx.Int64,
        p_trace: fx.Int64, p_done: fx.Int64, p_qdone: fx.Int64, p_tokens: fx.Int32,
    ):
    # fmt: on
        _ = GATE_KEY
        _ = DEVARM_KEY
        _ = PART_KEY
        _ = SH_KEY
        _ = DIRECT_KEY
        _ = SCHED_FAST_KEY
        _ = RT_KEY
        _ = PH_ADDR
        _ = L2_STATE
        _ = L2_BMX
        _ = FINOFF_KEY
        _ = SAPACK_KEY
        _ = ADBUF_KEY
        _ = ER_KEY
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        if const_expr(hoist_prologue):
            _ = HOIST_KEY
            _ = KPIPE_KEY
            _ = KUNROLL_KEY
            _ = XCD_KEY
            _ = XSTEAL_KEY
            _ = LATE1_KEY
        a_buf = lds.pool
        a_scale_lds = lds.A_scale
        pool_addr = fx.Int64(fx.ptrtoint(lds.pool.ptr))
        c_tile = _LdsF32View(fx.recast_iter(fx.Float32, lds.pool.ptr))

        w_rsrc = ptr_buf_tensor(fx.get_iter(w), fx.Int32, unit_elems=4)
        sx_rsrc = ptr_buf_tensor(fx.get_iter(x), fx.Int32, unit_elems=4)
        sw_rsrc = ptr_buf_tensor(fx.get_iter(scale_w), fx.Int32)
        trb_rsrc = ptr_buf_tensor(fx.get_iter(tile_row_base), fx.Int32)
        tib_rsrc = ptr_buf_tensor(fx.get_iter(tile_input_base), fx.Int32)
        expert_rsrc = ptr_buf_tensor(fx.get_iter(expert_ids), fx.Int32)
        nv_rsrc = ptr_buf_tensor(fx.get_iter(num_valid_ids), fx.Int32)
        row_map_rsrc = ptr_buf_tensor(fx.get_iter(rowmap), fx.Int32)
        scale_cols = (inter_dim // 32 + 7) // 8 * 8
        os_rsrc = ptr_buf_tensor(
            fx.get_iter(out_scale), fx.Int8, num_records_bytes=nvm * fx.Int32(scale_cols) + fx.Int32(8192)
        )
        wave_id = fx.thread_idx.x // 64

        sched = TileScheduler(expert_rsrc=expert_rsrc, inter_dim=inter_dim, expert_offset=expert_offset)
        n_wave_base = wave_id * fx.Int32(n_per_wave)
        a_gather = ALoader(
            row_bytes=row_bytes, sort_block_m=sort_block_m, k_step_bytes=a_k_step_bytes,
            total_threads=total_threads, swizzle=swizzle_a, x_tensor=x, async_copy=async_a_copy,
            indexed_input=True, row_map_rsrc=row_map_rsrc, source_rows=source_rows,
        )
        a_s2r = AS2RLoader(k_step_bytes=a_k_step_bytes, swizzle=swizzle_a)
        b_loader = BWeightLoader(
            w_rsrc=w_rsrc, num_acc_n=num_acc_n, model_dim=model_dim, cache_modifier=b_cache_modifier
        )
        b_scale = BScaleLoader(scale_rsrc=sw_rsrc, num_acc_n=num_acc_n, model_dim=model_dim)
        a_scale = (PackedWindowAScaleLoader if sa_pack else WindowAScaleLoader)(
            row_bytes=row_bytes, scale_rsrc=sx_rsrc, m_repeat=m_repeat, model_dim=model_dim,
            sort_block_m=sort_block_m, total_threads=total_threads, row_map_rsrc=row_map_rsrc,
        )
        mfma = MfmaScaleGU(m_repeat=m_repeat, num_acc_n=num_acc_n)
        epi = SiluQuantEpilogue(
            out_rsrc=None, out_scale_rsrc=os_rsrc, sorted_rsrc=trb_rsrc, tokens=0, inter_dim=inter_dim,
            m_repeat=m_repeat, num_acc_n=num_acc_n, sort_block_m=sort_block_m, tile_n=tile_n,
            num_waves=num_waves, lds_out=c_tile, swiglu_limit=swiglu_limit, always_valid=True,
            out_tensor=out, evec=8,
        )

        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        def work_items():
            """Tile loop size, read when it is needed: with ``gate_arena`` it is written by
            the layout at the front of this very kernel."""
            num_valid = nv_rsrc[fx.Int32(0)]
            return ((num_valid + fx.Int32(sort_block_m - 1)) // fx.Int32(sort_block_m)) * fx.Int32(n_tiles)

        trace_buf = ptr_buf_tensor(arg_trace, fx.Int64)

        def stamp(buf, slot):
            """``buf[bid * TRACE_STRIDE + slot]`` = the clock, written by thread 0."""
            if const_expr(trace and gate_npes):
                if tid == fx.Int32(0):
                    buf[bid * fx.Int32(TRACE_STRIDE) + slot] = memrealtime()

        def stamp_mt(buf, slot):
            """``buf[bid * TRACE_STRIDE + slot]`` = the shader clock (thread 0)."""
            if const_expr(trace and gate_npes):
                if tid == fx.Int32(0):
                    buf[bid * fx.Int32(TRACE_STRIDE) + slot] = memtime()

        def stamp_at(buf, idx):
            """``buf[idx]`` = the 100 MHz clock, by whichever lane runs this."""
            buf[idx] = memrealtime()

        def stamp_i64(buf, slot, v):
            """``buf[bid * TRACE_STRIDE + slot]`` = ``v`` (thread 0); a count, not a time."""
            if const_expr(trace and gate_npes):
                if tid == fx.Int32(0):
                    buf[bid * fx.Int32(TRACE_STRIDE) + slot] = v

        def ph_store(buf, idx, v):
            if tid == fx.Int32(0):
                buf[idx] = v

        def ph(slot, v=None):
            """F4: ``[8 * bid + slot]`` of the phase-stamp buffer = the clock (or ``v``), thread 0."""
            if const_expr(PH_ADDR):
                if const_expr(v is None):
                    v = memrealtime()
                ph_store(ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64), bid * fx.Int32(8) + fx.Int32(slot), v)

        def dev_put(k, d):
            """DEV (``dev_sig``): lane 0 of wave ``d`` of the first put workgroup: the clock at step ``k``."""
            if (tid % fx.Int32(64) == fx.Int32(0)) & (bid == fx.Int32(num_cu - SH_NP)):
                ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)[fx.Int32(DEV_PUT0 + 16 * k) + d] = memrealtime()

        def dev_poll():
            """DEV (``dev_sig``): wave ``rank + 1`` of the comm workgroup, lane s: when it sees each signal of
            source s of this call (after s's flag, which says how many come), whatever the scheduler does."""
            pl = tid - fx.Int32(64 * ((gate_rank + 1) % 8))
            if (pl >= fx.Int32(0)) & (pl < fx.Int32(gate_npes)) & (pl != fx.Int32(gate_rank)):
                dv = ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)
                comm_ops.spin_until_ge_i32_system(
                    fx.Int64(arg_win) + fx.Int64(gate_arena.off_flags) + fx.Int64(pl) * fx.Int64(4),
                    fx.Int32(comm_ops.load_i32_global_system(
                        fx.Int64(arg_expected) + fx.Int64(fx.Int32(gate_npes) + pl) * fx.Int64(4))))
                pn = fx.Int32(comm_ops.load_i32_global_system(
                    fx.Int64(arg_win) + fx.Int64(gate_arena.off_nchunks) + fx.Int64(pl) * fx.Int64(4)))
                pb = fx.Int32(comm_ops.load_i32_global_system(fx.Int64(arg_sig_base) + fx.Int64(pl) * fx.Int64(4)))
                p_slot = fx.Int64(cco.DevComm(arg_dev_comm).sdma().signal_slot(pl, 0))
                pc = fx.Int32(0)
                while pc < pn:
                    p_hit = fx.Int64(comm_ops.load_i64_acquire(p_slot)) >= fx.Int64(pb + pc + fx.Int32(1))
                    if p_hit:
                        dv[fx.Int32(DEV_SIG0) + pl * fx.Int32(16) + (pc < fx.Int32(15)).select(pc, fx.Int32(15))] = (
                            memrealtime())
                    pc = pc + p_hit.select(fx.Int32(1), fx.Int32(0))

        def rq_rec(pos, bm):
            """F6 (addendum): ready-queue position ``pos`` got row tile ``bm`` now (thread 0)."""
            if const_expr(PH_ADDR and L2_STATE):
                q = (pos < fx.Int32(G1_RQ_MAX)).select(pos, fx.Int32(G1_RQ_MAX - 1))
                buf = ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)
                ph_store(buf, fx.Int32(G1_RQ0) + q * fx.Int32(2), memrealtime())
                ph_store(buf, fx.Int32(G1_RQ0 + 1) + q * fx.Int32(2), fx.Int64(bm))

        def tile_rec(i):
            """F6 (addendum): this workgroup's tile ``i`` has its K loop done (thread 0)."""
            if const_expr(PH_ADDR and L2_STATE):
                if tid == fx.Int32(0):
                    c = (i < fx.Int32(G1_T_MAX)).select(i, fx.Int32(G1_T_MAX - 1))
                    buf = ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)
                    buf[fx.Int32(G1_T0) + bid * fx.Int32(G1_T_MAX) + c] = memrealtime()

        ph(0)
        stamp(trace_buf, fx.Int32(0))
        if const_expr(gate_npes):
            import mori.cco.device.flydsl as cco

            sig_base = ptr_buf_tensor(arg_sig_base, fx.Int32)
            expected = ptr_buf_tensor(arg_expected, fx.Int32)

        def run_tile_rf(m_tile, n_tile, item):
            """``ready_first``: m-tile ``m_tile`` (from the ready queue) is ready, nothing to
            wait for. The trace build runs the same tile split (``tile_hoist.do_tile_split``):
            per item ``[0]`` start, ``[1]`` K loop starts, ``[3]`` K loop done, ``[2]`` done.
            A config the split does not cover (``split_ok`` false) traces the item's start twice
            around aiter's ``do_tile``."""
            slot0 = (item < fx.Int32(TRACE_ITEMS)).select(fx.Int32(8) + item * fx.Int32(TRACE_SLOTS), fx.Int32(TRACE_STRIDE - TRACE_SLOTS))
            stamp(trace_buf, slot0)
            if const_expr(trace and split_ok):
                do_tile_split(
                    m_tile, n_wave_base + n_tile * fx.Int32(tile_n), sched.expert_of(m_tile), sched,
                    a_gather, a_s2r, b_loader, b_scale, a_scale, mfma, epi, a_buf, a_scale_lds,
                    a_lds_i32, k_iters, m_repeat, num_acc_n, a_k_step_bytes, trb_rsrc, tib_rsrc,
                    trace_buf, bid * fx.Int32(TRACE_STRIDE) + slot0, True, FINOFF_KEY,
                )
            elif const_expr(fin_off):
                # aiter's do_tile in pieces, the final k-step's A offset opaque (no trace stamps)
                do_tile_split(
                    m_tile, n_wave_base + n_tile * fx.Int32(tile_n), sched.expert_of(m_tile), sched,
                    a_gather, a_s2r, b_loader, b_scale, a_scale, mfma, epi, a_buf, a_scale_lds,
                    a_lds_i32, k_iters, m_repeat, num_acc_n, a_k_step_bytes, trb_rsrc, tib_rsrc,
                    trace_buf, fx.Int32(0), False, 1,
                )
            else:
                stamp(trace_buf, slot0 + fx.Int32(1))
                stamp_mt(trace_buf, slot0 + fx.Int32(3))
                do_tile(
                    m_tile, n_wave_base + n_tile * fx.Int32(tile_n), sched.expert_of(m_tile), sched,
                    a_gather, a_s2r, b_loader, b_scale, a_scale, mfma, epi, a_buf, a_scale_lds,
                    a_lds_i32, k_iters, m_repeat, num_acc_n, a_k_step_bytes, pipe_weights,
                    mfma_amajor, async_a_copy, trb_rsrc, tib_rsrc, True, False,  # indirect, pair_k
                )
            stamp(trace_buf, slot0 + fx.Int32(2))
            stamp_mt(trace_buf, slot0 + fx.Int32(4))

        def run_tile(flat):
            m_tile = flat // fx.Int32(n_tiles)
            n_tile = flat - m_tile * fx.Int32(n_tiles)
            # item number of this work item in this workgroup (the loop below is a static stride)
            item = (flat - (bid - fx.Int32(1))) // fx.Int32(num_cu - 1)
            slot0 = (item < fx.Int32(TRACE_ITEMS)).select(fx.Int32(8) + item * fx.Int32(TRACE_SLOTS), fx.Int32(TRACE_STRIDE - TRACE_SLOTS))
            if const_expr(gate_npes):
                stamp(trace_buf, slot0)
                e_local = sched.expert_of(m_tile)
                if (tid < fx.Int32(gate_npes)) & (tid != fx.Int32(gate_rank)):
                    # RELAXED on purpose: an acquire load emits ``buffer_inv sc0 sc1`` -- a
                    # whole-L2 invalidate -- and this runs once per TILE, with the weights in
                    # that L2. ``need`` is published by the source before it bumps its flag,
                    # and the kernel already did one system acquire after waiting for the
                    # flags, so every ``need`` is visible by the time any tile runs. The load
                    # itself is system-scope (``sc0 sc1``), so it does not hit a stale line.
                    if const_expr(no_plan):
                        # the prepare wrote no ``need`` (no counting sort): an expert's rows can be
                        # anywhere in a source's run, so wait for all of its chunks of this call
                        cco.DevComm(arg_dev_comm).sdma().wait_signal(
                            tid, 0, fx.Int64(expected[tid])
                        )
                    else:
                        need = fx.Int32(
                            comm_ops.load_i32_global_system(
                                fx.Int64(arg_win) + fx.Int64(gate_arena.off_need)
                                + fx.Int64(tid * fx.Int32(gate_epr) + e_local) * fx.Int64(4),
                            )
                        )
                        cco.DevComm(arg_dev_comm).sdma().wait_signal(
                            tid, 0, fx.Int64(sig_base[tid] + need)
                        )
                fx.barrier()
                stamp(trace_buf, slot0 + fx.Int32(1))
                stamp_mt(trace_buf, slot0 + fx.Int32(3))
            do_tile(
                m_tile, n_wave_base + n_tile * fx.Int32(tile_n), sched.expert_of(m_tile), sched,
                a_gather, a_s2r, b_loader, b_scale, a_scale, mfma, epi, a_buf, a_scale_lds,
                a_lds_i32, k_iters, m_repeat, num_acc_n, a_k_step_bytes, pipe_weights,
                mfma_amajor, async_a_copy, trb_rsrc, tib_rsrc, True, False,  # indirect, pair_k
            )
            if const_expr(gate_npes):
                stamp(trace_buf, slot0 + fx.Int32(2))
                stamp_mt(trace_buf, slot0 + fx.Int32(4))

        # ``hoist_prologue``: every call that touches a Python object (loader, epilogue, scheduler)
        # lives here at kernel scope. FlyDSL carries an object whose method is called inside a
        # dynamic if / while as that region's state, and a loader or scheduler cannot be an IR value.
        def hp_rows(tib):
            return a_gather.rows_raw(tib)

        def hp_sa_rows(tib):
            # ``sa_pack``: the rowmap words of this lane's A-scale rows (none without it)
            if const_expr(sa_pack):
                return sa_pack_rows(a_gather, tib, bool(epi_remat))
            return []

        def hp_issue(raw, sar):
            if const_expr(sa_pack):
                a_regs, _ = stage_issue(a_gather, a_scale, raw, scales=False)
                return a_regs, sa_pack_issue(a_scale, sar, bool(epi_remat))
            return stage_issue(a_gather, a_scale, raw)

        def hp_stage_store(sv):
            if const_expr(sa_pack):
                a_gather.store(a_buf, sv[0], 0)
                sa_pack_store(a_scale_lds, sv[1], bool(epi_remat))
            else:
                stage_store(a_gather, a_buf, a_scale_lds, sv)

        def hp_expert(m):
            return fx.Int32(sched.expert_of(m))

        def hp_b_row(e, n_base):
            return sched.gate_base_row(e) + n_base

        def hp_tile(b_row, r0, r1, r2, r3, slot0, hook):
            a_gather.set_rows([r0, r1, r2, r3][:n_rounds])
            return tile_main(
                b_row, a_gather, a_s2r, b_loader, b_scale, a_scale, mfma, a_buf, a_scale_lds,
                a_lds_i32, k_iters, m_repeat, num_acc_n, a_k_step_bytes, 63, trace_buf,
                bid * fx.Int32(TRACE_STRIDE) + slot0, trace, hook, kpipe, kunroll, FINOFF_KEY, ADBUF_KEY,
            )

        def hp_epi_c(acc):
            return epi_stage_c(epi, acc)

        def hp_store_quant(hm, trb, n_base, ce):
            if const_expr(L2_STATE):
                store_quant_wt(epi, hm, trb, n_base, ce[0], ce[1], ce[2], bool(epi_remat))
            elif const_expr(epi_remat):
                store_quant_remat(epi, hm, trb, n_base, ce[0], ce[1], ce[2])
            else:
                epi._store_quant_vec8(hm, trb, n_base, ce[0], ce[1], ce[2])

        def ready_target():
            """``SH_READY`` when every token row is in memory. DIRECT: one count per workgroup that has a token
            (workgroup ``w`` of the quant ones has tokens ``w, w + SH_QW, ...``); else every quant workgroup."""
            if const_expr(DIRECT):
                return (p_tokens < fx.Int32(SH_QW)).select(p_tokens, fx.Int32(SH_QW))
            return fx.Int32(SH_QW)

        def run_router():
            """the in-kernel router. The last ``RT_GW`` workgroups below the put ones run the gate GEMV's waves
            (a unit per ``8 / RT_WPW`` waves, which share its 16-token blocks). When every partial is in memory,
            the first ``ceil(tokens / RT_RPW)`` of them run the gate of their rows, a wave a token. The
            workgroups that stage the routes (and the put ones) wait for every row (``SH_ROUTED``)."""
            wave = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            rr = fx.Int32(num_cu - 1 - SH_NP) - bid
            # wave = (the workgroup's unit, the unit's token-block slot)
            has, nb, ks = _router.router_unit(
                rr * fx.Int32(RT_WPW) + wave // fx.Int32(8 // RT_WPW), rt_experts, RT_SPLIT)
            gate_wgs = (p_tokens + fx.Int32(RT_RPW - 1)) // fx.Int32(RT_RPW)
            if (rr >= fx.Int32(0)) & (rr < fx.Int32(RT_GW)):
                if has:
                    _router.router_gemv_wave(
                        lane=lane, nb=nb, s=ks, tokens=p_tokens, x_addr=p_x, w_addr=fx.Int64(RT_W),
                        p_addr=fx.Int64(RT_PART), hidden=model_dim, experts=rt_experts, split_k=RT_SPLIT,
                        tb0=wave % fx.Int32(8 // RT_WPW), tb_step=8 // RT_WPW)
                # the partials are written through: retired = in memory
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    comm_ops.atomic_add_agent(sh_word(SH_RG), fx.Int32(1))
                ph(2048 + 3)   # DEV: this workgroup's GEMV waves are in memory
                if rr < gate_wgs:
                    # this workgroup has rows to gate: every partial first
                    if tid == fx.Int32(0):
                        comm_ops.spin_until_ge_i32_system(sh_word(SH_RG), fx.Int32(RT_GW))
                    fx.barrier()
                    _shared_tiles.invalidate_l1()
                    ph(2048 + 7)   # DEV: every partial is in memory (seen by this gate workgroup)
                    # (wave slot of the row: RT_RPW rows a workgroup, on waves 0, 8 / RT_RPW, ...)
                    row = rr * fx.Int32(RT_RPW) + wave // fx.Int32(8 // RT_RPW)
                    if (row < p_tokens) & (wave % fx.Int32(8 // RT_RPW) == fx.Int32(0)):
                        _router.router_gate_mode(True)
                        wbits, oid, at = _router.router_gate_wave(
                            lane=lane, row=row, p_addr=fx.Int64(RT_PART), bias_addr=fx.Int64(RT_BIAS),
                            sc_addr=pool_addr + fx.Int64(wave) * fx.Int64(rt_experts * 4), experts=rt_experts,
                            topk=gate_arena.topk, split_k=RT_SPLIT, scale=fx.Int32(RT_SCALE).bitcast(fx.Float32))
                        _router.router_gate_mode(False)
                        if lane < fx.Int32(gate_arena.topk):
                            comm_ops.store_i32_global_system_monotonic(fx.Int64(p_wts) + at, wbits)
                            comm_ops.store_i32_global_system_monotonic(fx.Int64(p_ids) + at, oid)
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    fx.barrier()
                    ph(2048 + 5)   # DEV: this workgroup's rows are routed (in memory)
                    if tid == fx.Int32(0):
                        comm_ops.atomic_add_agent(sh_word(SH_ROUTED), fx.Int32(1))
            if (bid >= fx.Int32(1)) & (bid <= fx.Int32(gate_npes)):
                # the workgroups that stage the routes: every row is routed (they read no id before)
                if tid == fx.Int32(0):
                    comm_ops.spin_until_ge_i32_system(sh_word(SH_ROUTED), gate_wgs)
                fx.barrier()
                ph(2048 + 7)   # DEV: every row is routed

        def run_tokens():
            """token-level staging (STAGE_TOK). The last workgroups below the put ones each own a token (wave 0):
            its routing comes from the in-kernel router (ROUTER: the gate GEMV's waves on the last ``RT_GW``
            workgroups first, then the gate when every partial is in memory) or from the caller's ids; the wave
            stages the token's routes at their destinations itself. Service workgroup ``1 + d`` publishes the
            count for rank ``d`` when every token is staged (``SH_ROUTED``)."""
            wave = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            rr = fx.Int32(num_cu - 1 - SH_NP) - bid
            if const_expr(ROUTER):
                has, nb, ks = _router.router_unit(
                    rr * fx.Int32(RT_WPW) + wave // fx.Int32(8 // RT_WPW), rt_experts, RT_SPLIT)
                if (rr >= fx.Int32(0)) & (rr < fx.Int32(RT_GW)):
                    if has:
                        _router.router_gemv_wave(
                            lane=lane, nb=nb, s=ks, tokens=p_tokens, x_addr=p_x, w_addr=fx.Int64(RT_W),
                            p_addr=fx.Int64(RT_PART), hidden=model_dim, experts=rt_experts, split_k=RT_SPLIT,
                            tb0=wave % fx.Int32(8 // RT_WPW), tb_step=8 // RT_WPW)
                    # the partials are written through: retired = in memory
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                    if tid == fx.Int32(0):
                        comm_ops.atomic_add_system(sh_word(SH_RG), fx.Int32(1))
                    ph(2048 + 3)   # DEV: this workgroup's GEMV waves are in memory
            if (rr >= fx.Int32(0)) & (rr < p_tokens):
                if const_expr(ROUTER):
                    if tid == fx.Int32(0):
                        comm_ops.spin_until_ge_i32_system(sh_word(SH_RG), fx.Int32(RT_GW))
                    fx.barrier()
                    _shared_tiles.invalidate_l1()
                    ph(2048 + 7)   # DEV: every partial is in memory (seen by this token's workgroup)
                if tid < fx.Int32(64):
                    kq = (lane < fx.Int32(gate_arena.topk)).select(lane, fx.Int32(0))
                    if const_expr(ROUTER):
                        _router.router_gate_mode(True)
                        wbits, oid, at = _router.router_gate_wave(
                            lane=lane, row=rr, p_addr=fx.Int64(RT_PART), bias_addr=fx.Int64(RT_BIAS),
                            sc_addr=pool_addr, experts=rt_experts, topk=gate_arena.topk, split_k=RT_SPLIT,
                            scale=fx.Int32(RT_SCALE).bitcast(fx.Float32))
                        _router.router_gate_mode(False)
                        if lane < fx.Int32(gate_arena.topk):
                            comm_ops.store_i32_global_system_monotonic(fx.Int64(p_wts) + at, wbits)
                            comm_ops.store_i32_global_system_monotonic(fx.Int64(p_ids) + at, oid)
                    else:
                        oid = ptr_buf_tensor(p_ids, fx.Int32)[rr * fx.Int32(gate_arena.topk) + kq]
                        wbits = ptr_buf_tensor(p_wts, fx.Int32)[rr * fx.Int32(gate_arena.topk) + kq]
                    direct_token_stage(
                        lane=lane, row=rr, oid=oid, wbits=wbits, cur_addr=SH_SYNC + 4 * SH_CUR,
                        arg_win=arg_win_handle, rank=gate_rank, arena=gate_arena, epr=gate_epr)
                # the routes (and the routing) are written through: retired = in memory
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                fx.barrier()
                ph(2048 + 5)   # DEV: this token is routed and staged
                if tid == fx.Int32(0):
                    comm_ops.atomic_add_system(sh_word(SH_ROUTED), fx.Int32(1))
                if const_expr(AGG_ROWS):
                    # after the routes (the layout waits for them): the token's row packets, with no doorbell
                    if tid < fx.Int32(64):
                        ka = (lane < fx.Int32(gate_arena.topk)).select(lane, fx.Int32(0))
                        direct_token_rows(
                            lane=lane, row=rr,
                            oid=ptr_buf_tensor(p_ids, fx.Int32)[rr * fx.Int32(gate_arena.topk) + ka],
                            arg_dev_comm=arg_dev_comm, arg_win=arg_win_handle, rank=gate_rank, arena=gate_arena,
                            epr=gate_epr)
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    fx.barrier()
                    if tid == fx.Int32(0):
                        comm_ops.atomic_add_system(sh_word(SH_PLACED), fx.Int32(1))
            if (bid >= fx.Int32(1)) & (bid <= fx.Int32(gate_npes)):
                direct_publish(
                    tid=tid, d=bid - fx.Int32(1), cur_addr=SH_SYNC + 4 * SH_CUR,
                    done_addr=SH_SYNC + 4 * SH_ROUTED, done_count=p_tokens, arg_win=arg_win_handle,
                    rank=gate_rank, arena=gate_arena, epr=gate_epr,
                    arg_dev_comm=arg_dev_comm if AGG_ROWS else None,
                    ready_addr=SH_SYNC + 4 * SH_READY, ready_count=ready_target(),
                    placed_addr=SH_SYNC + 4 * SH_PLACED)
                ph(2048 + 7)   # DEV: this destination's routes are published

        def run_direct():
            """the direct dispatch's front: the comm workgroup arms the call; service workgroup ``1 + d`` stages
            this rank's routes for rank ``d``, sorted by expert"""
            if const_expr(STAGE_TOK):
                run_tokens()
            elif const_expr(ROUTER):
                run_router()
            if bid == fx.Int32(0):
                direct_arm(
                    tid=tid, npes=gate_npes, epr=gate_epr, armed_addr=SH_SYNC + 4 * SH_ARMED,
                    arm=(fx.Int64(arg_sig_base), fx.Int64(arg_expected), fx.Int64(arg_sched),
                         XB if xcd_order else -1),
                )
            if const_expr(not STAGE_TOK):
                if (bid >= fx.Int32(1)) & (bid <= fx.Int32(gate_npes)):
                    direct_sort(tid=tid, d=bid - fx.Int32(1), tokens=p_tokens, arg_ids=p_ids, arg_wts=p_wts,
                                arg_win=arg_win_handle, L=pool_addr)

        def sh_service_units():
            """a service workgroup of the direct dispatch, its layout done and the rows in flight: the shared
            expert's units that are left (the token rows are quantised first)"""
            s_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
            s_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)
            s_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
            box = fx.Int64(fx.ptrtoint(lds.rf.ptr))
            x_addr = fx.Int64(arg_win) + fx.Int64(gate_arena.off_s)
            m_tiles = (p_tokens + fx.Int32(SH_BM - 1)) // fx.Int32(SH_BM)
            if tid == fx.Int32(0):
                comm_ops.spin_until_ge_i32_system(sh_word(SH_READY), ready_target())
            fx.barrier()
            sh_shared_units(s_base, s_i8, s_f32, box, x_addr, m_tiles)

        def sh_quant(x_addr):
            """a workgroup that quantises: its tokens, each once, into the token-major send rows the puts and
            the shared units read; then it counts itself in ``SH_READY`` and waits for the others"""
            quant_token_rows(tid=tid, w=bid - fx.Int32(SH_NS + 1), nw=SH_QW, tokens=p_tokens,
                             arg_x=p_x, arg_s=x_addr, L=pool_addr, arena=gate_arena, split=prep_split)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                if const_expr(DIRECT):
                    # (a workgroup with no token is not counted: it may be late, with the router's GEMV)
                    if bid - fx.Int32(SH_NS + 1) < p_tokens:
                        comm_ops.atomic_add_agent(sh_word(SH_READY), fx.Int32(1))
                else:
                    comm_ops.atomic_add_agent(sh_word(SH_READY), fx.Int32(1))
                # every token row is in memory
                comm_ops.spin_until_ge_i32_system(sh_word(SH_READY), ready_target())
            fx.barrier()

        def sh_put(x_addr):
            """the last workgroups (DIRECT): the rows go straight out, as soon as they are quantised"""
            if const_expr(AGG_ROWS):
                # the tokens' waves placed the rows; this workgroup's shared units still need every token row
                if tid == fx.Int32(0):
                    comm_ops.spin_until_ge_i32_system(sh_word(SH_READY), ready_target())
            else:
                sh_put_rows()
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()

        def sh_put_rows():
            if const_expr(ORDERED):
                # (the order's scratch: the row puts' token table, which the direct dispatch does not use)
                direct_put_ordered(
                    tid=tid, tokens=p_tokens, arg_ids=p_ids, arg_dev_comm=arg_dev_comm, arg_win=arg_win_handle,
                    arg_order=p_row_tok, L=pool_addr, rank=gate_rank, arena=gate_arena, epr=gate_epr,
                    ready_addr=SH_SYNC + 4 * SH_READY, ready_count=ready_target(),
                    dev=dev_put if DEV_SIG else None)
            else:
                direct_put_rows(
                    tid=tid, tokens=p_tokens, arg_ids=p_ids, arg_dev_comm=arg_dev_comm, arg_win=arg_win_handle,
                    rank=gate_rank, arena=gate_arena, epr=gate_epr, ready_addr=SH_SYNC + 4 * SH_READY,
                    ready_count=ready_target(), np_total=SH_NP, np_idx=bid - fx.Int32(num_cu - SH_NP),
                    putd_addr=SH_SYNC + 4 * SH_PUTD, routed_addr=(SH_SYNC + 4 * SH_ROUTED) if ROUTER else 0,
                    routed_count=(p_tokens if STAGE_TOK
                                  else (p_tokens + fx.Int32(max(RT_RPW, 1) - 1)) // fx.Int32(max(RT_RPW, 1))),
                    nq=DIRECT_Q, dev=dev_put if DEV_SIG else None)

        def run_prepare():
            return prepare_phase(
                tid=tid, bid=bid, tokens=p_tokens, arg_ids=p_ids, arg_x=p_x,
                arg_row_tok=p_row_tok, arg_rowpos=p_rowpos, arg_cnt=arg_cnt, arg_cum=p_cum,
                arg_hist=p_hist, arg_cursor=p_cursor, arg_bar=p_bar,
                arg_s=fx.Int64(arg_win) + fx.Int64(gate_arena.off_s),
                arg_dev_comm=arg_dev_comm, arg_win=arg_win_handle, arg_wts=p_wts,
                arg_trace=p_trace, arg_done=p_done, arg_qdone=p_qdone,
                L=pool_addr,
                arm=((fx.Int64(arg_sig_base), fx.Int64(arg_expected), fx.Int64(arg_sched),
                      XB if xcd_order else -1) if device_arm else None),
            )

        def run_layout():
            layout_phase(
                rank=gate_rank, arena=gate_arena, sbm=sort_block_m, max_tok=gate_arena.cap,
                nb=NWK, tid=tid, lbid=bid - fx.Int32(1), tpb=total_threads,
                L=pool_addr, win=fx.Int64(arg_win),
                arg_expected=arg_expected, arg_hist=arg_hist, arg_cursor=arg_cursor,
                arg_bar=arg_lbar, arg_srcmap=arg_srcmap, arg_wts=arg_wts,
                arg_eids=arg_eids, arg_trb=arg_trb, arg_tib=arg_tib, arg_nv=arg_nv,
                arg_met=arg_met, arg_ete=arg_ete, final_release=True,
                signal_done=ready_first,
                arg_ldone=fx.Int64(arg_sched) + fx.Int64(SCH_LDONE * 4),
                device_arm=device_arm, ph=ph, sorted_routes=DIRECT,
                need_mask=0xFFFF if ORDERED else 0,
            )

        def run_layout_small():
            layout_small(
                rank=gate_rank, arena=gate_arena, sbm=sort_block_m, max_tok=gate_arena.cap, tid=tid,
                tpb=total_threads, L=pool_addr, win=fx.Int64(arg_win), arg_expected=arg_expected,
                arg_hist=arg_hist, arg_srcmap=arg_srcmap, arg_wts=arg_wts, arg_eids=arg_eids, arg_trb=arg_trb,
                arg_tib=arg_tib, arg_nv=arg_nv, arg_met=arg_met, arg_ete=arg_ete,
                arg_ldone=fx.Int64(arg_sched) + fx.Int64(SCH_LDONE * 4), device_arm=device_arm, ph=ph,
            )

        def run_sched_layout():
            """the layout's workgroup publishes the tiles itself: its wave 0 is the tile scheduler, right after
            its tables are in memory (no handoff to the comm workgroup); the other waves wait for it"""
            if tid == fx.Int32(0):
                # a tile reads this rank's own rows in place: none is published before they are quantised
                comm_ops.spin_until_ge_i32_system(sh_word(SH_READY), ready_target())
            if tid < fx.Int32(64):
                scheduler_phase(
                    rank=gate_rank, arena=gate_arena, sbm=sort_block_m, nb=1,
                    max_tiles=(gate_arena.max_routes + sort_block_m - 1) // sort_block_m,
                    lane=tid, L=fx.Int64(fx.ptrtoint(lds.A_scale.ptr)), win=fx.Int64(arg_win),
                    sdma=cco.DevComm(arg_dev_comm).sdma(), arg_sched=arg_sched,
                    nv_rsrc=nv_rsrc, expert_of=sched.expert_of, sig_base=sig_base,
                    trace=trace, trace_buf=trace_buf, trace_base=bid * fx.Int32(TRACE_STRIDE),
                    full_wait=True, expected=expected,
                    xcd_n=n_tiles if xcd_order else 0, xcd_base=XB, xcd_cap=XCAP,
                )
            fx.barrier()

        def sh_word(i):
            """the address of sync word ``i`` of the shared expert (``SH_*``)"""
            return fx.Int64(SH_SYNC) + fx.Int64(i) * fx.Int64(4)

        def sh_ptr(i):
            """entry ``i`` of the shared expert's address table, wave-uniform"""
            v = fx.Int64(ptr_buf_tensor(fx.Int64(SH_TAB_ADDR), fx.Int64)[fx.Int32(i)])
            lo = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v & fx.Int64(0xFFFFFFFF))))
            hi = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v >> fx.Int64(32))))
            return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))

        def sh_dbg(k, v=None):
            """DEV-ONLY (with ``ph_addr``): thread 0 stamps debug word ``k`` of this workgroup's shared units."""
            if const_expr(PH_ADDR):
                # written through: a dump of a hung launch reads memory, not this XCD's L2
                if tid == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(PH_ADDR) + fx.Int64(fx.Int32(2048) + bid * fx.Int32(8) + fx.Int32(k)) * fx.Int64(8),
                        fx.Int32(1))

        def sh_dbg_wave(v):
            """DEV-ONLY (with ``ph_addr``): lane 0 of every wave records ``v`` + 1 (what the wave read as its unit)."""
            if const_expr(PH_ADDR):
                if tid % fx.Int32(64) == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(PH_ADDR) + fx.Int64(fx.Int32(4096) + bid * fx.Int32(8) + tid // fx.Int32(64))
                        * fx.Int64(8), v + fx.Int32(1))

        def sh_ring_dbg(code):
            """DEV-ONLY (with ``ph_addr``): lane 0 of every wave records how far its ring K loop is."""
            if const_expr(PH_ADDR):
                if tid % fx.Int32(64) == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(PH_ADDR) + fx.Int64(fx.Int32(6144) + bid * fx.Int32(8) + tid // fx.Int32(64))
                        * fx.Int64(8), fx.Int32(code))

        def sh_units():
            """A workgroup that is not a service workgroup: the shared expert's units, by ticket (the sequence of
            aiter's large-input kernel). GEMM1 units first (m-tile x column block of the activation); when every
            GEMM1 unit of the call is in memory, GEMM2 units (m-tile x hidden column block). A claimed unit is
            made wave-uniform before it is branched on: every wave runs a unit's barriers or none does."""
            s_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
            s_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)
            s_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
            box = fx.Int64(fx.ptrtoint(lds.rf.ptr))   # the claimed unit, thread 0 to the workgroup
            x_addr = fx.Int64(arg_win) + fx.Int64(gate_arena.off_s)
            m_tiles = (p_tokens + fx.Int32(SH_BM - 1)) // fx.Int32(SH_BM)
            # these workgroups quantise the call's tokens (the service workgroups plan meanwhile); DIRECT: the
            # last one puts the rows instead
            if const_expr(DIRECT):
                if bid >= fx.Int32(num_cu - SH_NP):
                    sh_put(x_addr)
                else:
                    sh_quant(x_addr)
            else:
                sh_quant(x_addr)
            ph(6)
            if const_expr(SH_TAB_ADDR):
                sh_shared_units(s_base, s_i8, s_f32, box, x_addr, m_tiles)
            ph(7)

        def sh_shared_units(s_base, s_i8, s_f32, box, x_addr, m_tiles):
            """the shared expert's GEMM1 units, then its GEMM2 units (``sh_units``)"""
            go = fx.Int32(1)
            did = fx.Int32(0)   # GEMM1 units this workgroup ran (the same in every wave)
            while go != fx.Int32(0):
                if tid == fx.Int32(0):
                    comm_ops.store_i32_lds(
                        box, fx.Int32(comm_ops.atomic_add_agent(sh_word(SH_HEAD1), fx.Int32(1))))
                rocdl.s_waitcnt(lgkmcnt=0)
                fx.barrier()
                u1 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(comm_ops.load_i32_lds(box))))
                if u1 < m_tiles * fx.Int32(SH_N1):
                    did = did + fx.Int32(1)
                    m1 = u1 // fx.Int32(SH_N1)
                    n1 = u1 - m1 * fx.Int32(SH_N1)
                    sh_dbg(0)
                    if const_expr(DEV_P1):
                        if tid == fx.Int32(0):
                            ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)[
                                fx.Int32(DEV_P1_OFF + DEV_P1_G1) + u1 * fx.Int32(2)] = memrealtime()
                    sh_g1(lds_base=s_base, lds_i8=s_i8, lds_f32=s_f32, x=x_addr,
                          xs=x_addr + fx.Int64(model_dim), w=sh_ptr(0), sw=sh_ptr(1), q=sh_ptr(4), qs=sh_ptr(5),
                          m_tile=m1, n_tile=n1, rows=p_tokens)
                    # the unit's activation is written through: retired = in memory
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if tid == fx.Int32(0):
                        comm_ops.atomic_add_agent(sh_word(SH_DONE1), fx.Int32(1))
                    if const_expr(DEV_P1):
                        if tid == fx.Int32(0):
                            ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)[
                                fx.Int32(DEV_P1_OFF + DEV_P1_G1 + 1) + u1 * fx.Int32(2)] = memrealtime()
                    sh_dbg(1)
                else:
                    go = fx.Int32(0)
                fx.barrier()
            # A workgroup that got no GEMM1 unit (few tokens: fewer units than workgroups) is done here and goes to
            # the routed tiles; the GEMM2 units (never more than the GEMM1 units) are the others'.
            if const_expr(DEV_P1):
                # DEV: the GEMM1 units this workgroup ran
                if tid == fx.Int32(0):
                    ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64)[fx.Int32(DEV_P1_OFF + 3) + bid * fx.Int32(8)] = (
                        fx.Int64(did))
            if const_expr(SH_G2_LATE):
                did = fx.Int32(0)   # the GEMM2 units: later, in the fused launch
            if did > fx.Int32(0):
                # every GEMM1 unit of the call is in memory (one wait here, none between the GEMM2 units)
                if tid == fx.Int32(0):
                    comm_ops.spin_until_ge_i32_system(sh_word(SH_DONE1), m_tiles * fx.Int32(SH_N1))
                fx.barrier()
                sh_dbg(2)
                # the activation was written by other CUs: no line of it may come from this CU's L1
                _shared_tiles.invalidate_l1()
                go2 = fx.Int32(1)
                while go2 != fx.Int32(0):
                    if tid == fx.Int32(0):
                        comm_ops.store_i32_lds(
                            box, fx.Int32(comm_ops.atomic_add_agent(sh_word(SH_HEAD2), fx.Int32(1))))
                    rocdl.s_waitcnt(lgkmcnt=0)
                    fx.barrier()
                    u2 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(comm_ops.load_i32_lds(box))))
                    sh_dbg_wave(u2 + fx.Int32(1000))
                    if u2 < m_tiles * fx.Int32(SH_N2):
                        m2 = u2 // fx.Int32(SH_N2)
                        n2 = u2 - m2 * fx.Int32(SH_N2)
                        sh_dbg(4)
                        if const_expr(PH_ADDR):
                            _shared_tiles.DEBUG_HOOK = sh_ring_dbg
                        sh_g2(lds_base=s_base, lds_i8=s_i8, q=sh_ptr(4), qs=sh_ptr(5), w=sh_ptr(2), sw=sh_ptr(3),
                              out=sh_ptr(6), m_tile=m2, n_tile=n2, rows=p_tokens)
                        _shared_tiles.DEBUG_HOOK = None
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        sh_dbg(6)
                    else:
                        go2 = fx.Int32(0)
                    fx.barrier()

        q0 = fx.Int32(0)
        if const_expr(fuse_prepare):
            if const_expr(DIRECT):
                run_direct()
            elif const_expr(SH):
                if bid <= fx.Int32(SH_NS):
                    q0 = run_prepare()
            else:
                q0 = run_prepare()
            stamp(trace_buf, fx.Int32(4))   # trace: this block's prepare_phase is done
            ph(4)

        if const_expr(gate_npes):
            if bid == fx.Int32(0):
                if const_expr(fuse_prepare and not DIRECT):
                    # every worker has quantised its rows (they are in memory): the rest of the
                    # chunks can go. The workers do not wait for this.
                    comm_ops.spin_until_ge_i32_agent(
                        fx.Int64(p_qdone), q0 + fx.Int32(NWK)
                    )
                    stamp(trace_buf, fx.Int32(5))   # trace: qdone reached (every quant row retired)
                if const_expr(DO_PREP and not ROWS):
                    # (``back``: the front launch of this call posted every chunk; ``row_puts``: the prepare did)
                    post_rest_chunks(
                        cco.DevComm(arg_dev_comm).sdma(), arg_win_handle, tid // fx.Int32(64),
                        tid % fx.Int32(64), ptr_buf_tensor(arg_cnt, fx.Int32),
                        rank=gate_rank, arena=gate_arena, cco=cco,
                    )
                stamp(trace_buf, fx.Int32(2))
                if const_expr(trace):
                    # trace: every comm wave's own "rest chunks posted" time, at ``trace[16 + wave]``
                    if tid % fx.Int32(64) == fx.Int32(0):
                        stamp_at(trace_buf, fx.Int32(16) + tid // fx.Int32(64))
                if const_expr(trace and not ready_first):
                    # trace only: when the last chunk from each peer has landed (WG0 is idle
                    # here): ``trace[8 + peer]``. Not with ``ready_first``: this wait would hold
                    # the scheduler wave (wave 0) until EVERY chunk has landed.
                    if (tid < fx.Int32(gate_npes)) & (tid != fx.Int32(gate_rank)):
                        cco.DevComm(arg_dev_comm).sdma().wait_signal(tid, 0, fx.Int64(expected[tid]))
                        stamp_at(trace_buf, fx.Int32(8) + tid)
                if const_expr(DEV_SIG and DO_PREP and DO_TILES):
                    dev_poll()
                if const_expr(SH and DO_TILES):
                    # a tile reads this rank's own rows in place: none is published before they are quantised
                    if tid == fx.Int32(64 * gate_rank):
                        comm_ops.spin_until_ge_i32_system(sh_word(SH_READY), ready_target())
                if const_expr(SCHED_LAYOUT):
                    # the layout's workgroup schedules the tiles. This workgroup still goes on only when the
                    # layout's tables are in memory (as its own scheduler wave ensured): the phases after stage 1
                    # read them (GEMM2's closed form), and without this wait they read the last call's.
                    if tid == fx.Int32(0):
                        comm_ops.spin_until_ge_i32_agent(
                            fx.Int64(arg_sched) + fx.Int64(SCH_LDONE * 4), fx.Int32(1))
                    fx.barrier()
                    comm_ops.fence_system_acquire()
                if const_expr(ready_first and DO_TILES and not SCHED_LAYOUT):
                    # wave ``rank`` of the comm workgroup is the tile scheduler: it serves no peer, so it
                    # posts no rest chunks above and starts as soon as the layout is done (F11: wave 0 posted
                    # peer 0's chunks first, ~26 us at 8192). Its tile table lives in the ``A_scale`` LDS of
                    # this block: only ``do_tile`` uses that, and workgroup 0 runs no tile.
                    if (tid >= fx.Int32(64 * gate_rank)) & (tid < fx.Int32(64 * gate_rank + 64)):
                        (scheduler_fast if SCHED_FAST else scheduler_phase)(
                            rank=gate_rank, arena=gate_arena, sbm=sort_block_m, nb=LD_NB,
                            max_tiles=(gate_arena.max_routes + sort_block_m - 1) // sort_block_m,
                            lane=tid - fx.Int32(64 * gate_rank), L=fx.Int64(fx.ptrtoint(lds.A_scale.ptr)),
                            win=fx.Int64(arg_win),
                            sdma=cco.DevComm(arg_dev_comm).sdma(), arg_sched=arg_sched,
                            nv_rsrc=nv_rsrc, expert_of=sched.expert_of, sig_base=sig_base,
                            # (DEV ``dev_sig``: the trace slots go to the phase-stamp buffer)
                            trace=trace or DEV_SIG,
                            trace_buf=ptr_buf_tensor(fx.Int64(PH_ADDR), fx.Int64) if DEV_SIG else trace_buf,
                            trace_base=fx.Int32(DEV_SCH0) if DEV_SIG else bid * fx.Int32(TRACE_STRIDE),
                            full_wait=(no_plan or (DIRECT and not ORDERED)), expected=expected,
                            xcd_n=n_tiles if xcd_order else 0, xcd_base=XB, xcd_cap=XCAP,
                            need_shift=ORD_SHIFT,
                        )
                ph(2)
            else:
                # the front of the workers IS the layout: it waits for the route flags and does
                # the one acquire, and its last rendezvous releases the tables the tiles below
                # read from other workgroups (and, ready_first, tells the scheduler). A tile does
                # no cache invalidation after it has seen its chunks land (the SDMA signal is a
                # relaxed load): SDMA writes memory without touching this GPU's L2, lines of
                # earlier calls are gone by now, and a line of this call is only read after its
                # chunk has landed, because a chunk starts on a 128 B line (``Arena.check``).
                # Measured: an acquire per tile cost ~90 us of 0.96 ms (it invalidates L2, with
                # the weights in it).
                if const_expr(SH and DO_PREP):
                    # not a service workgroup: the shared expert, while the service workgroups rendezvous
                    if bid > fx.Int32(SH_NS):
                        sh_units()
                if const_expr(DO_LAYOUT):
                    if const_expr(SH):
                        if bid <= fx.Int32(SH_NS):
                            if const_expr(DIRECT and DO_PREP):
                                # the comm workgroup arms the call in this launch: its flag totals first
                                if tid == fx.Int32(0):
                                    comm_ops.spin_until_ge_i32_system(sh_word(SH_ARMED), fx.Int32(1))
                                fx.barrier()
                            if const_expr(SMALL):
                                # one workgroup builds the tables, in LDS, with no grid rendezvous
                                if bid == fx.Int32(1):
                                    run_layout_small()
                                    if const_expr(SCHED_LAYOUT):
                                        run_sched_layout()
                            else:
                                run_layout()
                            if const_expr(DIRECT and DO_PREP and SH_TAB_ADDR):
                                sh_service_units()
                            if const_expr(SMALL and DO_TILES):
                                if tid == fx.Int32(0):
                                    comm_ops.spin_until_ge_i32_agent(
                                        fx.Int64(arg_sched) + fx.Int64(SCH_LDONE * 4), fx.Int32(1))
                                fx.barrier()
                        else:
                            if const_expr(DO_TILES):
                                # the service workgroups' tables are released (and their XCD's L2 acquired)
                                # before ``ldone`` counts them
                                if tid == fx.Int32(0):
                                    if const_expr(DIRECT and DO_PREP):
                                        # ``ldone`` is the last call's until the comm workgroup has armed this one
                                        comm_ops.spin_until_ge_i32_system(sh_word(SH_ARMED), fx.Int32(1))
                                    comm_ops.spin_until_ge_i32_agent(
                                        fx.Int64(arg_sched) + fx.Int64(SCH_LDONE * 4), fx.Int32(LD_NB))
                                fx.barrier()
                    else:
                        run_layout()
                stamp(trace_buf, fx.Int32(1))
                ph(1)
                if const_expr(DO_TILES):
                    if const_expr(L2_STATE):
                        # lever 2: the row-tile table of this call's layout (acquired above), no tile pending yet
                        l2t_addr = fx.Int64(fx.ptrtoint(lds.l2t.ptr))
                        if tid < fx.Int32(64):
                            l2_table(arg_ete, fx.Int32(tid), l2t_addr, _wave_inclusive_scan_i32, sbm=sort_block_m,
                                     experts=gate_epr)
                        if tid == fx.Int32(0):
                            comm_ops.store_i32_lds(l2a(l2t_addr, L2_PREV), fx.Int32(-1))
                        fx.barrier()
                    total_work = work_items()
                    if const_expr(ready_first):
                        # tickets over work items (q = ticket // n_tiles is the ready-queue index,
                        # so a m-tile's n-tiles are consecutive); the m-tile comes from the queue
                        rf_lds = fx.Int64(fx.ptrtoint(lds.rf.ptr))
                        head_addr = fx.Int64(arg_sched) + fx.Int64(SCH_HEAD * 4)
                        tail_addr = fx.Int64(arg_sched) + fx.Int64(SCH_TAIL * 4)
                        rq_addr = fx.Int64(arg_sched) + fx.Int64(SCH_RQ * 4)

                        def rfw(i):
                            return rf_lds + fx.Int64(i) * fx.Int64(4)

                        def claim():
                            return fx.Int32(comm_ops.atomic_add_agent(head_addr, fx.Int32(1)))

                        if const_expr(not hoist_prologue):
                            if tid == fx.Int32(0):
                                comm_ops.store_i32_lds(rfw(RF_NEXT), claim())
                            fx.barrier()
                            tk = fx.Int32(comm_ops.load_i32_lds(rfw(RF_NEXT)))
                            item = fx.Int32(0)
                            wacc = fx.Int64(0)
                            wfirst = fx.Int64(0)
                            tacc = fx.Int64(0)
                            while tk < total_work:
                                q = tk // fx.Int32(n_tiles)
                                n_tile = tk - q * fx.Int32(n_tiles)
                                nxt = fx.Int32(0)
                                if tid == fx.Int32(0):
                                    # ONE lane waits for the scheduler to have published slot q. The
                                    # entry was stored (write-through) before the tail that covers
                                    # it; both are read with system-scope loads.
                                    if const_expr(trace):
                                        tw0 = memrealtime()
                                    tl = fx.Int32(comm_ops.load_i32_global_system(tail_addr))
                                    while tl <= q:
                                        rocdl.s_sleep(1)
                                        tl = fx.Int32(comm_ops.load_i32_global_system(tail_addr))
                                    comm_ops.store_i32_lds(rfw(RF_TILE), fx.Int32(
                                        comm_ops.load_i32_global_system(rq_addr + fx.Int64(q) * fx.Int64(4))))
                                    # the next ticket is claimed now, its latency hidden by the tile
                                    nxt = claim()
                                    if const_expr(trace):
                                        dw = memrealtime() - tw0
                                        wacc = wacc + (item > fx.Int32(0)).select(dw, fx.Int64(0))
                                        wfirst = (item == fx.Int32(0)).select(dw, wfirst)
                                fx.barrier()
                                m_tile = fx.Int32(comm_ops.load_i32_lds(rfw(RF_TILE)))
                                if const_expr(trace):
                                    ta = memrealtime()
                                run_tile_rf(m_tile, n_tile, item)
                                if const_expr(trace):
                                    tacc = tacc + (memrealtime() - ta)
                                if tid == fx.Int32(0):
                                    comm_ops.store_i32_lds(rfw(RF_NEXT), nxt)
                                fx.barrier()
                                tk = fx.Int32(comm_ops.load_i32_lds(rfw(RF_NEXT)))
                                item = item + fx.Int32(1)
                            stamp(trace_buf, fx.Int32(2))
                            ph(2)
                            ph(3, fx.Int64(item))
                            stamp_i64(trace_buf, fx.Int32(5), wacc)
                            stamp_i64(trace_buf, fx.Int32(6), wfirst)
                            stamp_i64(trace_buf, fx.Int32(7), tacc)
                            if const_expr(trace):
                                if tid == fx.Int32(0):
                                    trace_buf[bid * fx.Int32(TRACE_STRIDE) + fx.Int32(3)] = fx.Int64(item)
                        else:
                            # ``tile_hoist``: each step of the next tile's front runs one window ahead of its use
                            # (docstring). Thread 0 keeps the ticket state in ``rf`` (HA_*, HB_*).
                            def rd(i):
                                return fx.Int32(comm_ops.load_i32_lds(rfw(i)))

                            def wr(i, v):
                                comm_ops.store_i32_lds(rfw(i), v)

                            def resolve(t):
                                """thread 0: ticket ``t``'s m-tile, after waiting for its ready-queue slot
                                (as the plain loop does); 0 past the last work item."""
                                m = fx.Int32(0)
                                if t < total_work:
                                    q = t // fx.Int32(n_tiles)
                                    tl = fx.Int32(comm_ops.load_i32_global_system(tail_addr))
                                    while tl <= q:
                                        rocdl.s_sleep(1)
                                        tl = fx.Int32(comm_ops.load_i32_global_system(tail_addr))
                                    m = fx.Int32(comm_ops.load_i32_global_system(rq_addr + fx.Int64(q) * fx.Int64(4)))
                                return m

                            # ``xcd_order``: the 8 lists' words (``sched_xcd_base``). The offset is 32-bit math on
                            # a dynamic y, so no ``arg_sched + constant`` pair is hoisted into SGPRs live across
                            # the K loop (the kp1 kernel is at 95 SGPRs: 3 more pairs spill and change the K loop).
                            def xhead(y):
                                return fx.Int64(arg_sched) + fx.Int64((fx.Int32(XB + SCH_XHEAD) + y * fx.Int32(32)) * fx.Int32(4))

                            def xtail(y):
                                return fx.Int64(arg_sched) + fx.Int64((fx.Int32(XB + SCH_XTAIL) + y * fx.Int32(32)) * fx.Int32(4))

                            def xentry(y, j):
                                return fx.Int64(arg_sched) + fx.Int64((fx.Int32(XB + SCH_XLISTS) + y * fx.Int32(XCAP) + j) * fx.Int32(4))

                            def xclaim():
                                """thread 0: a ticket j * 8 + y from list y = ``rf[HX_Q]``"""
                                y = rd(HX_Q)
                                return fx.Int32(comm_ops.atomic_add_agent(xhead(y), fx.Int32(1))) * fx.Int32(8) + y

                            def xldm(base, words):
                                """thread 0 (``xcd_steal`` 2): a monotonic, NOT volatile load of word ``words``
                                past ``base``: a volatile load is waited for before the next one is issued, these
                                are in flight together"""
                                return fx.Int32(fx.generic_load(
                                    comm_ops._to_ptr_global(base + fx.Int64(words * 4)), volatile=False,
                                    memory_order=fx.AtomicOrdering.Monotonic, syncscope=fx.rocdl.SyncScope.OneAs))

                            def xdz(seed):
                                """thread 0: 0 as a value the compiler must treat as divergent (mbcnt_lo(seed, 0) =
                                the set bits of ``seed`` below this lane: none for lane 0), so the addresses, loads
                                and selection built on it stay in VGPRs; ``seed`` (a value of this tile) keeps it
                                from being hoisted out of the tile loop, live across the K loop."""
                                return fx.Int32(rocdl.mbcnt_lo(T.i32, fx.Int32(seed).ir_value(), fx.Int32(0).ir_value()))

                            def xbase(seed):
                                """``sched`` + 4 * the lists' base word, divergent (``xdz``): the loads and the
                                selection on them stay in VGPRs"""
                                return fx.Int64(arg_sched) + fx.Int64(fx.Int32(XB * 4) + xdz(seed))

                            def xprobe(y):
                                """thread 0 (``xcd_steal`` 2, the whole queue published: the tails are final): ONE
                                round trip reads the 8 heads and tails (one base, immediate offsets) and list y's
                                tail. Returns key = max over lists i of ((tail - head) << 3 | i), so the list with the
                                most items left is key & 7 and has one iff key >= 8; and list y's tail. (A max, no
                                selects: a select chain kept 16 compare masks in SGPR pairs, and they spilled.)"""
                                base = xbase(y)
                                hs = [xldm(base, SCH_XHEAD + i * 32) for i in range_constexpr(8)]
                                ts = [xldm(base, SCH_XTAIL + i * 32) for i in range_constexpr(8)]
                                ty = xldm(base + fx.Int64(y * fx.Int32(128)), SCH_XTAIL)
                                key = fx.Int32(0)
                                for i in range_constexpr(8):
                                    ki = (ts[i] - hs[i]) * fx.Int32(8) + fx.Int32(i)
                                    key = (ki > key).select(ki, key)   # a max (v_max_i32)
                                return key, ty

                            def xsteal(raw):
                                """thread 0 (``xcd_steal`` 2, the whole queue published): ticket ``raw`` (j * 8 + y)'s
                                work item if list y's final tail passes j; else one claimed from the list with the
                                most left (``xprobe``; the claim and that list's tail in one round trip; probe again
                                if the claim loses a race), which becomes this workgroup's list (``rf[HX_Q]``);
                                ``total_work`` when no list has one left (one round trip to learn it)."""
                                y = raw % fx.Int32(8)
                                j = raw // fx.Int32(8)
                                w = total_work
                                go = fx.Int32(1)
                                key = fx.Int32(0)
                                ty = fx.Int32(0)
                                while go != fx.Int32(0):
                                    key, ty = xprobe(y)
                                    if ty > j:
                                        w = fx.Int32(comm_ops.load_i32_global_system(xentry(y, j)))
                                        go = fx.Int32(0)
                                    elif key < fx.Int32(8):
                                        go = fx.Int32(0)
                                    else:
                                        b = key & fx.Int32(7)
                                        jb = fx.Int32(comm_ops.atomic_add_agent(xhead(b), fx.Int32(1)))
                                        bt = fx.Int32(comm_ops.load_i32_global_system(xtail(b)))
                                        if jb < bt:
                                            w = fx.Int32(comm_ops.load_i32_global_system(xentry(b, jb)))
                                            wr(HX_Q, b)
                                            go = fx.Int32(0)
                                return w

                            def xresolve(raw):
                                """thread 0: ticket ``raw``'s work item (m_tile * N + n), waiting for the list's
                                tail; ``total_work`` once every list is exhausted. Once the whole ready queue is
                                published (``fin``: the list tails are final) and list y is exhausted, steal: the
                                next list (y + 1, y + 2, ...; an atomic and its tail per step, in parallel), and go
                                on claiming from it (``rf[HX_Q]``); back at this XCD's own list = done. (A scan of
                                the 8 lists for the fullest costs 10 SGPRs, spills and changes the K loop.)"""
                                total_q = total_work // fx.Int32(n_tiles)
                                y = raw % fx.Int32(8)
                                j = raw // fx.Int32(8)
                                w = total_work
                                go = fx.Int32(1)
                                fin = fx.Int32(0)
                                if const_expr(XS2):
                                    fin = rd(HX_F)
                                tl = fx.Int32(comm_ops.load_i32_global_system(xtail(y)))
                                while go != fx.Int32(0):
                                    if tl > j:
                                        w = fx.Int32(comm_ops.load_i32_global_system(xentry(y, j)))
                                        go = fx.Int32(0)
                                    elif fin == fx.Int32(0):
                                        gt = fx.Int32(comm_ops.load_i32_global_system(tail_addr))
                                        tl = fx.Int32(comm_ops.load_i32_global_system(xtail(y)))
                                        if gt >= total_q:
                                            # tl may predate gt: read it again (issued after gt returned)
                                            fin = fx.Int32(1)
                                            tl = fx.Int32(comm_ops.load_i32_global_system(xtail(y)))
                                            if const_expr(XS2):
                                                wr(HX_F, fx.Int32(1))
                                        else:
                                            rocdl.s_sleep(1)
                                    else:
                                        y = (y + fx.Int32(1)) & fx.Int32(7)
                                        if y == (bid & fx.Int32(7)):
                                            go = fx.Int32(0)
                                        else:
                                            j = fx.Int32(comm_ops.atomic_add_agent(xhead(y), fx.Int32(1)))
                                            tl = fx.Int32(comm_ops.load_i32_global_system(xtail(y)))
                                            wr(HX_Q, y)
                                return w

                            def publish(t, m):
                                """thread 0: ticket ``t`` (m-tile ``m``) is the next tile: HA_* = it and its
                                table entries."""
                                wr(HA_T, t)
                                wr(HA_M, m)
                                wr(HA_TRB, fx.Int32(trb_rsrc[m]))
                                wr(HA_TIB, fx.Int32(tib_rsrc[m]))
                                wr(HA_EXP, hp_expert(m))

                            def take(t):
                                """thread 0: ticket ``t`` is the next tile (blocking)"""
                                if const_expr(xcd_order):
                                    w = xresolve(t)
                                    publish(w, (w < total_work).select(w // fx.Int32(n_tiles), fx.Int32(0)))
                                else:
                                    publish(t, resolve(t))

                            def claim_t():
                                if const_expr(xcd_order):
                                    return xclaim()
                                return claim()

                            def hook():
                                """In ``tile_main``, after the K loop's first loads: the next tile's table
                                entries, if its ready-queue slot was read in the last epilogue."""
                                if tid == fx.Int32(0):
                                    if rd(HB_OK) != fx.Int32(0):
                                        publish(rd(HB_T), rd(HB_M))

                            # first tile: ticket, slot and front blocking, as the plain loop; the ticket after it
                            # is claimed now and its slot read after the first K loop
                            if tid == fx.Int32(0):
                                if const_expr(xcd_order):
                                    wr(HX_Q, bid & fx.Int32(7))
                                if const_expr(XS2):
                                    wr(HX_F, fx.Int32(0))
                                take(claim_t())
                                if const_expr(LATE1):
                                    wr(HB_T, fx.Int32(0))   # ``late_claim``: no ticket is held ahead
                                else:
                                    wr(HB_T, claim_t())
                                wr(HB_M, fx.Int32(0))
                                wr(HB_OK, fx.Int32(0))
                            fx.barrier()
                            ph(5)
                            tk = rd(HA_T)
                            r0 = fx.Int32(0)
                            r1 = fx.Int32(0)
                            r2 = fx.Int32(0)
                            r3 = fx.Int32(0)
                            # a dead first ticket (``tk >= total_work``): ``resolve()`` returned the m-tile 0
                            # placeholder without waiting for the ready queue, so m-tile 0's window rows may
                            # not have landed (or may not exist). The loop below does not run: gather nothing.
                            if tk < total_work:
                                raw0 = hp_rows(rd(HA_TIB))
                                hp_stage_store(hp_issue(raw0, hp_sa_rows(rd(HA_TIB))))
                                raw0 = raw0 + [fx.Int32(0)] * (4 - n_rounds)
                                r0 = raw0[0]
                                r1 = raw0[1]
                                r2 = raw0[2]
                                r3 = raw0[3]
                            item = fx.Int32(0)
                            tacc = fx.Int64(0)
                            while tk < total_work:
                                # this tile: its ticket tk, the HA_* words (read before tile_main's first barrier,
                                # thread 0 rewrites them after it), its rowmap words r0..r3; A k-step 0 and its A
                                # scales are in LDS (written in the last epilogue)
                                hm = rd(HA_M)
                                trb = rd(HA_TRB)
                                if const_expr(L2_STATE):
                                    if tid == fx.Int32(0):
                                        comm_ops.store_i32_lds(l2a(l2t_addr, L2_CUR), hm)
                                        comm_ops.store_i32_lds(l2a(l2t_addr, L2_CUR + 1), rd(HA_EXP))
                                hn = tk - (tk // fx.Int32(n_tiles)) * fx.Int32(n_tiles)
                                n_base = n_wave_base + hn * fx.Int32(tile_n)
                                b_row = hp_b_row(rd(HA_EXP), n_base)
                                slot0 = (item < fx.Int32(TRACE_ITEMS)).select(fx.Int32(8) + item * fx.Int32(TRACE_SLOTS), fx.Int32(TRACE_STRIDE - TRACE_SLOTS))
                                if const_expr(trace):
                                    # no running tile-time sum here (``tacc``, slot 7 stays 0): its four
                                    # SGPRs, live across the K loop, spilled an SGPR into a VGPR lane and
                                    # re-scheduled the K loop (an A ds_read pair serialised)
                                    stamp(trace_buf, slot0)
                                acc = hp_tile(b_row, r0, r1, r2, r3, slot0, hook)
                                if const_expr(L2_STATE):
                                    # lever 2: every wave's stores of the last tile have retired (written through):
                                    # publish it; this tile becomes the pending one
                                    rocdl.s_waitcnt(vmcnt=0)
                                    fx.barrier()
                                    if tid == fx.Int32(0):
                                        pm = l2_lds(l2t_addr, L2_PREV)
                                        if pm >= fx.Int32(0):
                                            bm_, tgt_ = l2_row_tile(pm, l2_lds(l2t_addr, L2_PREV + 1), l2t_addr,
                                                                    sbm=sort_block_m, n_tiles=n_tiles)
                                            old_ = l2_add(L2_STATE, bm_, 1)
                                            if old_ == tgt_ - fx.Int32(1):
                                                pos_ = l2_add(L2_STATE, l2_off_tail(L2_BMX), 1)
                                                l2_add(L2_STATE, fx.Int32(l2_off_q(L2_BMX)) + pos_, bm_ + fx.Int32(1))
                                                # F7: the row tile's done word (GEMM2 takes its tickets in row order)
                                                l2_add(L2_STATE, fx.Int32(l2_off_done(L2_BMX)) + bm_, 1)
                                                rq_rec(pos_, bm_)
                                        comm_ops.store_i32_lds(l2a(l2t_addr, L2_PREV), l2_lds(l2t_addr, L2_CUR))
                                        comm_ops.store_i32_lds(l2a(l2t_addr, L2_PREV + 1), l2_lds(l2t_addr, L2_CUR + 1))
                                    tile_rec(item)
                                # K loop done. Thread 0: the next tile's slot if the hook could not read it
                                # (blocking, the plain loop's wait); then claim the ticket after next and read
                                # the tail, both landing during the first epilogue half.
                                ct = fx.Int32(0)
                                tl2 = fx.Int32(0)
                                gt2 = fx.Int32(0)
                                if tid == fx.Int32(0):
                                    if const_expr(LATE1):
                                        # ``late_claim``: the next ticket now, blocking (the plain loop's wait); ct
                                        # and tl2 stay 0, so the slot read below finds nothing (HB_OK = 0)
                                        take(claim_t())
                                    else:
                                        if rd(HB_OK) == fx.Int32(0):
                                            take(rd(HB_T))
                                        ct = claim_t()
                                        if const_expr(XS2):
                                            # the ready-queue tail too (not volatile: in flight with the two others)
                                            gt2 = xldm(fx.Int64(arg_sched) + fx.Int64(xdz(ct)), SCH_TAIL)
                                        if const_expr(xcd_order):
                                            tl2 = fx.Int32(comm_ops.load_i32_global_system(xtail(rd(HX_Q))))
                                        else:
                                            tl2 = fx.Int32(comm_ops.load_i32_global_system(tail_addr))
                                # every wave is past its last A read (``do_tile``'s barrier); HA_* = the next tile
                                wait_lds_barrier()
                                tk_n = rd(HA_T)
                                raw_n = hp_rows(rd(HA_TIB))
                                sar_n = hp_sa_rows(rd(HA_TIB))
                                ce = hp_epi_c(acc)
                                # between the epilogue halves. Thread 0: the slot of the ticket after next if the
                                # tail already covers it. All: the next tile's A k-step 0 and A scales -> registers.
                                rqv = fx.Int32(0)
                                ok = fx.Int32(1)
                                if tid == fx.Int32(0):
                                    if const_expr(xcd_order):
                                        # ct = j * 8 + y; a resolved ticket becomes its work item
                                        if tl2 > ct // fx.Int32(8):
                                            rqv = fx.Int32(comm_ops.load_i32_global_system(
                                                xentry(ct % fx.Int32(8), ct // fx.Int32(8))))
                                        else:
                                            ok = fx.Int32(0)
                                    else:
                                        q2 = ct // fx.Int32(n_tiles)
                                        if ct < total_work:
                                            if tl2 > q2:
                                                rqv = fx.Int32(comm_ops.load_i32_global_system(rq_addr + fx.Int64(q2) * fx.Int64(4)))
                                            else:
                                                ok = fx.Int32(0)
                                sv = hp_issue(raw_n, sar_n)
                                hp_store_quant(hm, trb, n_base, ce)
                                # after the epilogue's closing barrier (the C tile is read): the next tile's A
                                # k-step 0 and A scales to LDS; thread 0 keeps the ticket after next for the hook
                                hp_stage_store(sv)
                                if tid == fx.Int32(0):
                                    if const_expr(XS2):
                                        # not resolved and the whole queue published: the ticket's list is (or
                                        # will be) exhausted, steal now (or learn it is the end), not after the
                                        # next K loop. Here, after the epilogue, few registers are live.
                                        if ok == fx.Int32(0):
                                            if gt2 >= total_work // fx.Int32(n_tiles):
                                                wr(HX_F, fx.Int32(1))
                                                rqv = xsteal(ct)
                                                ok = fx.Int32(1)
                                        wr(HB_T, (ok != fx.Int32(0)).select(rqv, ct))
                                        wr(HB_M, (rqv < total_work).select(rqv // fx.Int32(n_tiles), fx.Int32(0)))
                                    elif const_expr(xcd_order):
                                        # resolved: HB_T = the work item, HB_M = its m-tile; else the raw ticket
                                        wr(HB_T, (ok != fx.Int32(0)).select(rqv, ct))
                                        wr(HB_M, rqv // fx.Int32(n_tiles))
                                    else:
                                        wr(HB_T, ct)
                                        wr(HB_M, rqv)
                                    wr(HB_OK, ok)
                                if const_expr(trace):
                                    stamp(trace_buf, slot0 + fx.Int32(2))
                                    stamp_mt(trace_buf, slot0 + fx.Int32(4))
                                raw_n = raw_n + [fx.Int32(0)] * (4 - n_rounds)
                                r0 = raw_n[0]
                                r1 = raw_n[1]
                                r2 = raw_n[2]
                                r3 = raw_n[3]
                                tk = tk_n
                                item = item + fx.Int32(1)
                            if const_expr(L2_STATE):
                                # lever 2: the last tile's stores retire, then it is published
                                rocdl.s_waitcnt(vmcnt=0)
                                fx.barrier()
                                if tid == fx.Int32(0):
                                    pm2 = l2_lds(l2t_addr, L2_PREV)
                                    if pm2 >= fx.Int32(0):
                                        bm2, tgt2 = l2_row_tile(pm2, l2_lds(l2t_addr, L2_PREV + 1), l2t_addr,
                                                                sbm=sort_block_m, n_tiles=n_tiles)
                                        old2 = l2_add(L2_STATE, bm2, 1)
                                        if old2 == tgt2 - fx.Int32(1):
                                            pos2 = l2_add(L2_STATE, l2_off_tail(L2_BMX), 1)
                                            l2_add(L2_STATE, fx.Int32(l2_off_q(L2_BMX)) + pos2, bm2 + fx.Int32(1))
                                            l2_add(L2_STATE, fx.Int32(l2_off_done(L2_BMX)) + bm2, 1)
                                            rq_rec(pos2, bm2)
                            stamp(trace_buf, fx.Int32(2))
                            ph(2)
                            ph(3, fx.Int64(item))
                            stamp_i64(trace_buf, fx.Int32(7), tacc)
                            if const_expr(trace):
                                if tid == fx.Int32(0):
                                    trace_buf[bid * fx.Int32(TRACE_STRIDE) + fx.Int32(3)] = fx.Int64(item)
                    else:
                        for flat in range(bid - fx.Int32(1), total_work, fx.Int32(num_cu - 1)):
                            run_tile(flat)
                        stamp(trace_buf, fx.Int32(2))
                        if const_expr(trace):
                            if tid == fx.Int32(0):
                                n_items = (total_work - (bid - fx.Int32(1)) + fx.Int32(num_cu - 2)) // fx.Int32(num_cu - 1)
                                trace_buf[bid * fx.Int32(TRACE_STRIDE) + fx.Int32(3)] = fx.Int64(n_items)
        else:
            total_work = work_items()
            for flat in range(bid, total_work, fx.Int32(num_cu)):
                run_tile(flat)

    # fmt: off
    @flyc.jit
    def launch(out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_w: fx.Tensor,
               tile_row_base: fx.Tensor, tile_input_base: fx.Tensor, expert_ids: fx.Tensor,
               num_valid_ids: fx.Tensor, out_scale: fx.Tensor, rowmap: fx.Tensor, nvm: fx.Int32,
               arg_dev_comm: fx.Int64, arg_win: fx.Int64, arg_sig_base: fx.Int64,
               arg_expected: fx.Int64, arg_win_handle: fx.Int64, arg_cnt: fx.Int64,
               arg_trace: fx.Int64, arg_hist: fx.Int64, arg_cursor: fx.Int64, arg_lbar: fx.Int64,
               arg_srcmap: fx.Int64, arg_wts: fx.Int64, arg_eids: fx.Int64, arg_trb: fx.Int64,
               arg_tib: fx.Int64, arg_nv: fx.Int64, arg_met: fx.Int64, arg_ete: fx.Int64,
               arg_sched: fx.Int64,
               p_ids: fx.Int64, p_x: fx.Int64, p_row_tok: fx.Int64, p_rowpos: fx.Int64,
               p_cum: fx.Int64, p_hist: fx.Int64, p_cursor: fx.Int64, p_bar: fx.Int64,
               p_wts: fx.Int64, p_trace: fx.Int64, p_done: fx.Int64, p_qdone: fx.Int64,
               p_tokens: fx.Int32, stream: fx.Stream):
    # fmt: on
        kernel(out, x, w, scale_w, tile_row_base, tile_input_base, expert_ids, num_valid_ids,
               out_scale, rowmap, nvm, arg_dev_comm, arg_win, arg_sig_base, arg_expected,
               arg_win_handle, arg_cnt, arg_trace, arg_hist, arg_cursor, arg_lbar, arg_srcmap,
               arg_wts, arg_eids, arg_trb, arg_tib, arg_nv, arg_met, arg_ete, arg_sched,
               p_ids, p_x, p_row_tok, p_rowpos, p_cum, p_hist, p_cursor, p_bar, p_wts, p_trace,
               p_done, p_qdone, p_tokens,
               value_attrs={
                   "rocdl.waves_per_eu": waves_per_eu_hint,
                   "rocdl.flat_work_group_size": f"{total_threads},{total_threads}",
               }).launch(grid=(num_cu, 1, 1), block=(total_threads, 1, 1), stream=stream)

    BUILT[id(launch)] = dict(kernel=kernel, storage=SharedStorage, waves_per_eu=waves_per_eu_hint,
                             threads=total_threads, num_cu=num_cu)
    return launch


def run_gemm1_sdma(out, window, w, scale_w, tile_row_base, tile_input_base, expert_ids,
                   num_valid, out_scale, rowmap, nvm, stream, prep=None, trace=None, fuse=None,
                   collect=False, **kwargs):
    """``window`` is ``[S | R]`` as fp8 ``[2 * n_rows, row_bytes]``; the others are the
    operator's stage1 tensors (``op._Stage1Tables``).

    With ``prep`` (the ``Stage1SdmaPrepare``) the kernel waits for the data AND builds the
    receive layout itself: ``fuse`` must be ``prep.fused_layout_args(tables)`` (plus, for
    ``fuse_prepare``, ``fuse["prepare"] = prep.fused_prepare_args(x, ids, wts)``). Without
    ``prep`` it is the plain static loop over tables built beforehand. ``collect``: return the
    build (``BUILT``) and the argument list instead of launching (the one-launch kernel traces
    this build as its stage1 phase)."""
    gate = {}
    dev_comm = win = sig_base = expected = win_handle = cnt = 0
    if prep is not None:
        if fuse is None:
            raise ValueError("the gated GEMM1 builds the layout itself: pass "
                             "fuse=prep.fused_layout_args(tables)")
        gate = dict(gate_arena=prep.arena, gate_rank=prep.rank, no_plan=bool(prep.no_plan))
        dev_comm, win, win_handle = prep.dev_comm.ptr, prep.mem.ptr, prep.win.handle
        sig_base, expected, cnt = prep.sig_base.data_ptr(), prep.expected.data_ptr(), prep.cnt.data_ptr()
    if fuse is not None and prep is None:
        raise ValueError("fuse needs prep")
    if prep is None:
        # no gate, no scheduler: the plain static loop whatever the flags say
        kwargs.pop("ready_first", None)
        kwargs.pop("hoist_prologue", None)
        kwargs.pop("kpipe", None)
        kwargs.pop("kunroll", None)
        kwargs.pop("xcd_order", None)
        kwargs.pop("xcd_steal", None)
        kwargs.pop("fin_off", None)
        kwargs.pop("sa_pack", None)
        kwargs.pop("a_dbuf", None)
        kwargs.pop("epi_remat", None)
    elif kwargs.get("ready_first") and not prep.sched_on:
        raise ValueError("ready_first needs Stage1SdmaPrepare(sched=True) (arm zeroes its counters)")
    elif kwargs.get("xcd_order") and not prep.xcd_on:
        raise ValueError("xcd_order needs Stage1SdmaPrepare(sched=True, xcd_order=True) (the XCD lists)")
    fz = dict(fuse or {})
    if prep is not None:
        fz.setdefault("sched", prep.sched.data_ptr())
    pz = fz.get("prepare")
    pre = {}
    if pz is not None:
        pre = dict(fuse_prepare=True, prep_trace=bool(prep.trace), prep_split=int(prep.split),
                   prep_unroll=int(prep.unroll))
    launch = compile_gemm1_sdma(
        row_bytes=int(window.shape[1]), source_rows=int(window.shape[0]), trace=trace is not None,
        **pre, **gate, **kwargs,
    )
    fuse_ptrs = [fx.Int64(fz.get(k, 0)) for k in (
        "hist", "cursor", "lbar", "srcmap", "wts", "eids", "trb", "tib", "nv", "met", "ete",
        "sched")]
    pz = pz or {}
    fuse_ptrs += [fx.Int64(pz.get(k, 0)) for k in (
        "ids", "x", "row_tok", "rowpos", "cum", "hist", "cursor", "bar", "wts", "trace", "done",
        "qdone")]
    fuse_ptrs.append(fx.Int32(int(pz.get("tokens", 0))))
    args = [out, window, w, scale_w, tile_row_base, tile_input_base, expert_ids, num_valid,
            out_scale, rowmap, fx.Int32(nvm), fx.Int64(dev_comm), fx.Int64(win), fx.Int64(sig_base),
            fx.Int64(expected), fx.Int64(win_handle), fx.Int64(cnt),
            fx.Int64(trace.data_ptr() if trace is not None else 0), *fuse_ptrs]
    if collect:  # F3: the single launch takes this build's kernel and these arguments
        return dict(BUILT[id(launch)]), args
    _run_compiled(launch, *args, stream)
