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
"""The kernel's first phase: the dispatch, the receiver's layout and GEMM1 (+ activation, fp8 quantisation).

Workgroup 0 takes part in the prepare, puts the rest of the dispatch's chunks and runs the tile scheduler in one wave; the
others quantise, build the layout, and then run GEMM1 tiles until none is left; with ``Build.early`` some of them leave
sooner.

A tile is one work item: ``tile_m`` rows of one expert (an m-tile) by ``tile_n`` columns of its W1. Its rows are read where
the dispatch left them: ``rowmap[r]`` is the window row of expert-major row ``r``. The scheduler lists an m-tile's work
items once its rows have landed, on 8 lists, one per XCD, so that a slice of W1 is always read by the same XCD
(``receive``). No tile waits for a chunk or invalidates a cache: the copy engines write memory, and a line of a landed
row cannot be in L2 from before, since the layout's one acquire and chunks start on cache lines.

The front of a tile runs inside the one before it, each step one window ahead of its use: thread 0 claims the next ticket
and looks it up around the epilogue, all lanes load the next tile's A step 0 and scales between its halves (``gemm1_tile``).
"""

from types import SimpleNamespace

import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from mori.tensor_utils import from_gpu_ptr

from ..dispatch_combine_v2 import _call_record_fx as CR
from ._vendor import comm_ops
from ._vendor.gemm_util import GatedAct, wait_lds_barrier
from ._vendor.tensor_shim import ptr_buf_tensor
from .device import (
    BAR_STRIDE,
    TABLE_WORDS,
    WAVES,
    bar_groups,
    off_done,
    row_tile_of,
    state_add,
    store_table,
    word_addr,
)
from .dispatch import Arena, PrepareLds, post_rest_chunks, prepare_phase
from .gemm1_tile import FOLD_POOL, FOLD_ROWS, Tile, pool_bytes
from .receive import (
    ENTRY_EXPERT,
    ENTRY_KIND,
    FULL,
    LAYOUT_DONE,
    LIST_HEADS,
    LIST_TAILS,
    LISTS,
    MID,
    QUEUED,
    SHORT,
    WITH_FOLD,
    layout_phase,
    layout_words,
    lds_words,
    list_words,
    places_base,
    return_table_words,
    sched_words,
    scheduler_phase,
)
from .tuning import MERGE_ROWS, Build

#: thread 0's LDS words. The next tile: its work item, m-tile, expert and kind (``receive.FULL`` ..)
NX_ITEM, NX_M, NX_EXPERT, NX_KIND = 0, 1, 2, 3
#: the ticket after it, or its list entry once AF_FOUND
AF_TICKET, AF_FOUND = 4, 5
#: the list this workgroup claims from; whether every list is complete
OWN_LIST, LISTS_DONE = 6, 7
LDS_WORDS = 8
#: words behind the row tiles' table: (m-tile, expert | fold tail << 16) of the current tile and of the one whose row tile
#: does not count it yet
CUR, PENDING = TABLE_WORDS, TABLE_WORDS + 2
#: "claimed nothing" as a list position
NO_CLAIM = 1 << 24


def build(arena: Arena, b: Build, *, rank, inter, num_cu, act: GatedAct, row_tiles, merge, return_chunk):  # fmt: skip
    """The phase of build ``b``: ``phase``, traced code to call with the kernel's arguments, and ``storage``, its LDS struct,
    for a grid of ``num_cu`` workgroups of 512 threads. ``phase`` takes ``lds``, a peeked ``storage``, and may take ``front``, a
    function every worker calls with its workgroup between the layout and its first tile.

    ``row_tiles``: (state address, row tiles at most) (``device``); ``merge``: the layout's ``MergeRule``, or None;
    ``return_chunk``: the m-tiles a completion counter of the return covers.
    """
    npes, epr, hidden = arena.npes, arena.experts_per_rank, arena.hidden
    tile_m, tile_n = b.tile_m, 256 if b.narrow else 512
    n_tiles = 2 * inter // tile_n
    row_tile_m = 128 if b.wide else 256
    workers = num_cu - 1
    short, mid = b.tail_rows
    early_wgs, early_frac = b.early
    pool_size = pool_bytes(tile_m, tile_n)
    max_tiles = (arena.max_routes + tile_m - 1) // tile_m
    # thread 0's claims, their look-ups and the row tiles' counters off the tile's critical path; the lists' entries then
    # hold what it needs of a tile
    ahead = tile_m == 128 and not b.short_runs
    if 2 * inter % tile_n or n_tiles > 32:
        raise ValueError(
            f"inter={inter}: the lists hold up to 4 column tiles of an m-tile"
        )
    if epr > 64 and max_tiles + epr >= 1 << 16:
        raise ValueError(
            f"{max_tiles} m-tiles: the row tiles' table holds 16-bit indices"
        )
    if b.fold and not (ahead and pool_size >= FOLD_POOL and hidden <= 8192):
        raise ValueError("fold tiles: 128 rows, hidden <= 8192")
    if early_frac and not (ahead and 0 < early_frac < 16):
        raise ValueError(f"early={b.early}: 1 to 15 sixteenths, with 128-row tiles")
    # the pool is the prepare's, the layout's and, in workgroup 0, the scheduler's LDS before it is the tiles'
    lent = max(
        PrepareLds(arena, workers).size,
        4 * layout_words(arena, merge is not None, b.spread),
        4 * lds_words(max_tiles, npes * epr, b.spread),
    )
    if lent > pool_size:
        raise ValueError(f"{lent} B of tables do not fit the LDS pool ({pool_size} B)")
    # the top counter of the layout's first rendezvous, where the scheduler starts
    counted_at = bar_groups(workers) * BAR_STRIDE * 4
    c = SimpleNamespace(
        arena=arena, workers=workers, n_tiles=n_tiles, tile_m=tile_m, tile_n=tile_n, ahead=ahead, short=short, mid=mid,
        fold=b.fold, publish=b.publish or b.short_runs, early_from=num_cu - early_wgs, early_wgs=early_wgs,
        early_frac=early_frac, row_tiles=row_tiles, list_words=list_words(arena),
        tile_of=dict(experts=epr, tile_m=tile_m, row_tile_m=row_tile_m),
    )  # fmt: skip

    @fx.struct
    class Storage:
        pool: fx.Array[fx.Int8, pool_size, 16]
        A_scale: fx.Array[fx.Int8, tile_m * (hidden // 32), 16]
        words: fx.Array[fx.Int8, 4 * LDS_WORDS, 16]
        row_tiles: fx.Array[fx.Int8, 4 * (TABLE_WORDS + 8), 16]

    # fmt: off
    @comm_ops.traced
    def phase(*, lds, out, window, w, scale_w, out_scale, rowmap, nvm,
              arg_dev_comm, arg_win, arg_sig_base, arg_expected, arg_win_handle, arg_cnt, arg_hist, arg_cursor,
              arg_lbar, arg_srcmap, arg_wts, arg_eids, arg_nv, arg_ete, arg_sched, p_ids, p_x,
              p_rowpos, p_hist, p_cursor, p_bar, p_wts, p_done, p_qdone, p_tokens, front=None, record=None):
    # fmt: on
        import mori.cco.device.flydsl as cco

        tid, bid = fx.thread_idx.x, fx.block_idx.x
        pool_addr = fx.Int64(fx.ptrtoint(lds.pool.ptr))
        window_i32 = ptr_buf_tensor(fx.get_iter(window), fx.Int32, unit_elems=4)
        experts = ptr_buf_tensor(arg_eids, fx.Int32)
        num_valid = ptr_buf_tensor(arg_nv, fx.Int32)
        scale_cols = (inter // 32 + 7) // 8 * 8
        tile = Tile(
            window=window, window_i32=window_i32, rowmap=ptr_buf_tensor(fx.get_iter(rowmap), fx.Int32),
            w=ptr_buf_tensor(fx.get_iter(w), fx.Int32, unit_elems=4), w_scale=ptr_buf_tensor(fx.get_iter(scale_w), fx.Int32),
            out=out,
            out_scale=ptr_buf_tensor(
                fx.get_iter(out_scale), fx.Int8, num_records_bytes=nvm * fx.Int32(scale_cols) + fx.Int32(8192)
            ),
            pool=lds.pool, a_scales=lds.A_scale, hidden=hidden, inter=inter, tile_m=tile_m, tile_n=tile_n,
            row_bytes=arena.row_bytes, window_rows=2 * arena.n_rows, w_cache_modifier=3 if b.stream_weights else 0,
            fold=b.fold, act=act,
        )  # fmt: skip
        layout_done = fx.Int64(arg_sched) + fx.Int64(LAYOUT_DONE * 4)

        def expert_of(m):
            """m-tile ``m``'s local expert."""
            return fx.Int32(experts[m] - fx.Int32(rank * epr))

        counted = fx.Int64(0)
        if const_expr(not b.one_wg_layout):
            # the counter before this call moves it: the layout's blocks pass the prepare first, which needs this one
            if bid == fx.Int32(0):
                counted = fx.Int64(
                    comm_ops.load_i64_global_agent(fx.Int64(arg_lbar) + fx.Int64(counted_at))
                )
        q0 = prepare_phase(
            arena=arena, rank=rank, workers=workers, short_runs=b.short_runs, merge_rows=b.merge, in_order=b.spread, tid=tid,
            bid=bid, tokens=p_tokens, lds=pool_addr, win=arg_win_handle,
            at=SimpleNamespace(
                ids=p_ids, x=p_x, wts=p_wts, rowpos=p_rowpos, cnt=arg_cnt, hist=p_hist,
                cursor=p_cursor, bar=p_bar, done=p_done, qdone=p_qdone, send=fx.Int64(arg_win),
                dev_comm=arg_dev_comm, sig_base=arg_sig_base, expected=arg_expected, sched=arg_sched,
                zero=((0, LIST_TAILS), (LIST_TAILS, LISTS - LIST_TAILS)),
            ),
        )  # fmt: skip
        if bid == fx.Int32(0):
            # every wave is out of the prepare: the scheduler's table takes its LDS
            fx.barrier()
            # every worker's rows are quantised and in memory: the rest of the chunks can go
            comm_ops.spin_until_ge_i32_agent(fx.Int64(p_qdone), q0 + fx.Int32(workers))
            sdma = cco.DevComm(arg_dev_comm).sdma()
            post_rest_chunks(sdma, arg_win_handle, tid, ptr_buf_tensor(arg_cnt, fx.Int32), rank=rank, arena=arena)
            # the wave that serves no peer is the scheduler
            if (tid >= fx.Int32(64 * rank)) & (tid < fx.Int32(64 * rank + 64)):
                scheduler_phase(
                    arena=arena, rank=rank, sdma=sdma, tile_m=tile_m, n_tiles=n_tiles, max_tiles=max_tiles, workers=workers,
                    lane=tid - fx.Int32(64 * rank), lds=pool_addr, win=fx.Int64(arg_win), sched=fx.Int64(arg_sched),
                    sig_base=ptr_buf_tensor(arg_sig_base, fx.Int32), hist=fx.Int64(arg_hist),
                    counted=(fx.Int64(arg_lbar) + fx.Int64(counted_at), counted + fx.Int64(bar_groups(workers))),
                    m_tiles=lambda: num_valid[fx.Int32(0)] // fx.Int32(tile_m), expert_of=expert_of, tokens=p_tokens,
                    short_runs=b.short_runs, one_wg=b.one_wg_layout, entry_kinds=(short, mid) if ahead else None,
                    fold_rows=FOLD_ROWS if b.fold else 0, one_xcd=b.one_xcd,
                    spread=return_chunk if b.spread else 0, merge=merge,
                )  # fmt: skip
        else:
            layout = dict(
                arena=arena, rank=rank, tile_m=tile_m, tid=tid, lds=pool_addr, win=fx.Int64(arg_win),
                at=SimpleNamespace(
                    expected=arg_expected, hist=arg_hist, cursor=arg_cursor, bar=arg_lbar, srcmap=arg_srcmap,
                    wts=arg_wts, expert_ids=arg_eids, num_valid=arg_nv,
                    expert_end=arg_ete, done=layout_done,
                ),
            )  # fmt: skip
            if const_expr(b.one_wg_layout):
                if bid == fx.Int32(1):
                    layout_phase(nb=1, block=fx.Int32(0), one_wg=workers, **layout)
                if tid == fx.Int32(0):
                    comm_ops.spin_until_ge_i32_agent(layout_done, fx.Int32(workers))
                    comm_ops.fence_agent_acquire()
                fx.barrier()
            else:
                layout_phase(
                    nb=workers, block=bid - fx.Int32(1), merge=merge, tokens=p_tokens, in_order=b.spread, **layout
                )
            if const_expr(front is not None):
                front(bid)
            table = fx.Int64(fx.ptrtoint(lds.row_tiles.ptr))
            if const_expr(record is not None):
                # the last call, from the counts it left in its window, by a wave that waits for wave 0 here
                (at, world, samples), t0, layer = record
                if (bid == fx.Int32(num_cu - 1)) & (tid >= fx.Int32(448)):
                    epoch = fx.Int32(ptr_buf_tensor(arg_expected, fx.Int32)[fx.Int32(npes)]) // fx.Int32(epr)
                    slot = epoch & fx.Int32(15)
                    counts_at = fx.Int64(arg_win) + fx.Int64(arena.off_phys_cnt) + fx.Int64(slot * fx.Int32(arena.phys_cnt_stride))
                    CR.report(fx.Int64(at), world, 0, p_tokens, layer, fx.Int32(0), tid & fx.Int32(63), t0, samples, arena.topk,
                              p_ids, (counts_at, epr))
            if tid < fx.Int32(64):
                store_table(arg_ete, fx.Int32(tid), table, **c.tile_of)
            if tid == fx.Int32(0):
                comm_ops.store_i32_lds(word_addr(table, PENDING), fx.Int32(-1))
            fx.barrier()
            n_items = (num_valid[fx.Int32(0)] + fx.Int32(tile_m - 1)) // fx.Int32(tile_m) * fx.Int32(n_tiles)
            _tile_loop(
                c, tile, n_items, tid=tid, bid=bid, words=fx.Int64(fx.ptrtoint(lds.words.ptr)), table=table,
                sched=fx.Int64(arg_sched), expert_of=expert_of, srcmap=ptr_buf_tensor(arg_srcmap, fx.Int32),
            )  # fmt: skip

    return SimpleNamespace(phase=phase, storage=Storage)


@comm_ops.traced
def _tile_loop(c, tile, n_items, *, tid, bid, words, table, sched, expert_of, srcmap):  # fmt: skip
    """A worker's GEMM1 tiles. A list ticket is ``j * 8 + y``: place ``j`` of list ``y``. ``n_items``: this call's work items."""
    # local names: an object whose method is called in the loop would become the loop's state
    tile_rows, scale_rows = tile.rows, tile.scale_rows
    issue, stage = tile.issue, tile.stage
    run, run_rows, run_fold, zeros = tile.run, tile.run_rows, tile.run_fold, tile.zeros
    activate, write = tile.activate, tile.write
    fold_rows = fold_issue = fold_stage = None
    if const_expr(c.fold):
        t = tile.tail
        fold_rows, fold_issue, fold_stage = t.rows, t.issue, t.stage
    rounds, tail_acc = tile.a.rounds, tile.columns
    n_tiles, state, max_row_tiles = c.n_tiles, *c.row_tiles

    def rd(i):
        return fx.Int32(comm_ops.load_i32_lds(word_addr(words, i)))

    def wr(i, v):
        comm_ops.store_i32_lds(word_addr(words, i), v)

    def rd_tile(i):
        return fx.Int32(comm_ops.load_i32_lds(word_addr(table, i)))

    def wr_tile(i, v):
        comm_ops.store_i32_lds(word_addr(table, i), v)

    def load(addr):
        return fx.Int32(comm_ops.load_i32_global_system(addr))

    # --- the lists (``receive``). Their addresses are 32-bit math on y: a pair of SGPRs a constant offset would be live
    # across the K loop

    def head(y):
        return sched + fx.Int64((fx.Int32(LIST_HEADS) + y * fx.Int32(32)) * fx.Int32(4))

    def tail(y):
        return sched + fx.Int64((fx.Int32(LIST_TAILS) + y * fx.Int32(32)) * fx.Int32(4))

    def entry(y, j):
        at = fx.Int32(LISTS) + y * fx.Int32(c.list_words) + j
        return sched + fx.Int64(at * fx.Int32(4))

    def claim_from(y):
        return fx.Int32(comm_ops.atomic_add_agent(head(y), fx.Int32(1)))

    def claim():
        y = rd(OWN_LIST)
        return claim_from(y) * fx.Int32(8) + y

    def lane_zero(seed):
        """0 in lane 0 as a value LLVM takes for divergent: what is built on it stays in VGPRs. ``seed``: a value of this
        tile, so it is not hoisted out of the loop."""
        return fx.Int32(
            rocdl.mbcnt_lo(T.i32, fx.Int32(seed).ir_value(), fx.Int32(0).ir_value())
        )

    def load_async(base, word):
        """A load that is not waited for before the next one is issued (monotonic, not volatile)."""
        ptr = comm_ops._to_ptr_global(base + fx.Int64(word * 4))
        return fx.Int32(
            fx.generic_load(ptr, volatile=False, memory_order=fx.AtomicOrdering.Monotonic,
                            syncscope=fx.rocdl.SyncScope.OneAs)
        )  # fmt: skip

    def queued(seed):
        """The m-tiles the scheduler has listed (in flight with the loads around it)."""
        return load_async(sched + fx.Int64(lane_zero(seed)), QUEUED)

    def fullest(y):
        """The lists are complete: (most items left in a list << 3 | that list, list ``y``'s tail) in one round trip. A max,
        no selects: their masks would spill."""
        base = sched + fx.Int64(lane_zero(y))
        heads = [load_async(base, LIST_HEADS + i * 32) for i in range(8)]
        tails = [load_async(base, LIST_TAILS + i * 32) for i in range(8)]
        tail_y = load_async(base + fx.Int64(y * fx.Int32(128)), LIST_TAILS)
        key = fx.Int32(0)
        for i in range_constexpr(8):
            k = (tails[i] - heads[i]) * fx.Int32(8) + fx.Int32(i)
            key = (k > key).select(k, key)
        return key, tail_y

    def steal(ticket):
        """The lists are complete: ``ticket``'s item, or one claimed from the fullest list, which becomes this workgroup's;
        ``n_items`` when none is left."""
        y, j = ticket % fx.Int32(8), ticket // fx.Int32(8)
        w, go = n_items, fx.Int32(1)
        key, tail_y = fx.Int32(0), fx.Int32(0)
        while go != fx.Int32(0):
            key, tail_y = fullest(y)
            if tail_y > j:
                w = load(entry(y, j))
                go = fx.Int32(0)
            elif key < fx.Int32(8):
                go = fx.Int32(0)
            else:
                z = key & fx.Int32(7)
                jz = claim_from(z)
                tail_z = load(tail(z))
                if jz < tail_z:
                    w = load(entry(z, jz))
                    wr(OWN_LIST, z)
                    go = fx.Int32(0)
        return w

    def wait_for(ticket):
        """``ticket``'s item, waiting for its list to reach it; once the lists are complete and its list is exhausted, one
        from the next lists in turn; ``n_items`` when none is left."""
        n_m = n_items // fx.Int32(n_tiles)
        y, j = ticket % fx.Int32(8), ticket // fx.Int32(8)
        w, go = n_items, fx.Int32(1)
        done = rd(LISTS_DONE)
        tl = load(tail(y))
        while go != fx.Int32(0):
            if tl > j:
                w = load(entry(y, j))
                go = fx.Int32(0)
            elif done == fx.Int32(0):
                listed = load(sched + fx.Int64(QUEUED * 4))
                tl = load(tail(y))
                if listed >= n_m:
                    # tl may be older than ``listed``
                    done = fx.Int32(1)
                    tl = load(tail(y))
                    wr(LISTS_DONE, fx.Int32(1))
                else:
                    rocdl.s_sleep(1)
            else:
                y = (y + fx.Int32(1)) & fx.Int32(7)
                if y == (bid & fx.Int32(7)):
                    go = fx.Int32(0)
                else:
                    j = claim_from(y)
                    tl = load(tail(y))
                    wr(OWN_LIST, y)
        return w

    # --- the next tile

    def set_next(w):
        """Thread 0: list entry ``w`` (``n_items``: none) is the next tile. ``ahead``: the entry holds its expert and kind."""
        item = w & fx.Int32((1 << ENTRY_EXPERT) - 1) if c.ahead else w
        m = (item < n_items).select(item // fx.Int32(n_tiles), fx.Int32(0))
        wr(NX_ITEM, item)
        wr(NX_M, m)
        if const_expr(c.ahead):
            wr(NX_EXPERT, (w >> fx.Int32(ENTRY_EXPERT)) & fx.Int32(127))
            wr(NX_KIND, (w >> fx.Int32(ENTRY_KIND)) & fx.Int32(3))
        else:
            wr(NX_EXPERT, expert_of(m))
            if const_expr(c.short):

                def is_pad(i):
                    # an expert's padding is behind its rows
                    at = m * fx.Int32(c.tile_m) + fx.Int32(i)
                    s = fx.Int32(srcmap[at]) & fx.Int32(0xFFFFFF)
                    return s >= fx.Int32(c.arena.npes * c.arena.cap)

                kind = is_pad(c.short).select(fx.Int32(SHORT), fx.Int32(FULL))
                if const_expr(c.mid):
                    mid = is_pad(c.mid) & (kind == fx.Int32(FULL))
                    kind = mid.select(fx.Int32(MID), kind)
                wr(NX_KIND, kind)

    def hook():
        """Under a tile's first loads, thread 0: the next tile, if its item is known; under the first tile, the second ticket
        (claimed at once, a workgroup would take two neighbours of its list before the others took one).
        """
        if tid == fx.Int32(0):
            if rd(AF_FOUND) != fx.Int32(0):
                set_next(rd(AF_TICKET))
            elif rd(AF_TICKET) < fx.Int32(0):
                wr(AF_TICKET, claim())

    def next_rows():
        """The next tile's first row."""
        return rd(NX_M) * fx.Int32(c.tile_m)

    # --- the row tiles' counters. A fold tile completes two m-tiles: of one row tile (one add of 2) or of two

    def pending_row_tiles(m, e):
        """((row tile, its target, what to add), (the tail's row tile, its target)) of tile (``m``, expert word ``e``)."""
        if const_expr(not c.fold):
            at, target = row_tile_of(m, e, table, n_tiles=n_tiles, **c.tile_of)
            return (at, target, fx.Int32(1)), None
        expert, folds = e & fx.Int32(0xFFFF), e >> fx.Int32(16)
        at, target = row_tile_of(m, expert, table, n_tiles=n_tiles, **c.tile_of)
        at2, target2 = row_tile_of(
            m + folds, expert, table, n_tiles=n_tiles, **c.tile_of
        )
        add = (at2 == at).select(fx.Int32(1) + folds, fx.Int32(1))
        return (at, target, add), (at2, target2)

    def count(first, second):
        """Adds them; the counters' values before."""
        old = state_add(state, first[0], first[2])
        old2 = fx.Int32(0)
        if const_expr(second is not None):
            if second[0] != first[0]:
                old2 = state_add(state, second[0], 1)
        return old, old2

    def complete(at):
        state_add(state, fx.Int32(off_done(max_row_tiles)) + at, 1)

    def complete_if_last(first, second, old, old2):
        if old == first[1] - first[2]:
            complete(first[0])
        if const_expr(second is not None):
            if (second[0] != first[0]) & (old2 == second[1] - fx.Int32(1)):
                complete(second[0])

    def publish_pending():
        """Thread 0, once the pending tile's stores have retired."""
        m = rd_tile(PENDING)
        if m >= fx.Int32(0):
            first, second = pending_row_tiles(m, rd_tile(PENDING + 1))
            old, old2 = count(first, second)
            complete_if_last(first, second, old, old2)

    def cur_to_pending():
        wr_tile(PENDING, rd_tile(CUR))
        wr_tile(PENDING + 1, rd_tile(CUR + 1))

    # --- the first tile: blocking
    if tid == fx.Int32(0):
        wr(OWN_LIST, bid & fx.Int32(7))
        wr(LISTS_DONE, fx.Int32(0))
        if const_expr(c.early_wgs and not c.early_frac):
            # an early workgroup goes on to GEMM2 at once
            if bid >= fx.Int32(c.early_from):
                wr(NX_ITEM, n_items)
            else:
                set_next(wait_for(claim()))
                wr(AF_TICKET, fx.Int32(-1))
        else:
            set_next(wait_for(claim()))
            wr(AF_TICKET, fx.Int32(-1))
        wr(AF_FOUND, fx.Int32(0))
    fx.barrier()
    item = rd(NX_ITEM)
    # the tile's rowmap words, one a copy round
    r0, r1, r2, r3 = fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)
    if item < n_items:
        rows = tile_rows(next_rows())
        if const_expr(c.fold):
            fold_words = fold_rows(next_rows(), rd(NX_KIND) == fx.Int32(WITH_FOLD))
        stage(issue(rows, scale_rows(next_rows())))
        if const_expr(c.fold):
            fold_stage(fold_issue(fold_words))
        rows = rows + [fx.Int32(0)] * (4 - rounds)
        r0, r1, r2, r3 = rows[0], rows[1], rows[2], rows[3]
    while item < n_items:
        # this tile's words are read before its first barrier: thread 0 then writes the next one's
        m = rd(NX_M)
        if tid == fx.Int32(0):
            wr_tile(CUR, m)
            if const_expr(c.fold):
                expert = rd(NX_EXPERT)
                folds = (rd(NX_KIND) == fx.Int32(WITH_FOLD)).select(
                    fx.Int32(1 << 16), fx.Int32(0)
                )
                wr_tile(CUR + 1, expert + folds)
            else:
                wr_tile(CUR + 1, rd(NX_EXPERT))
        n = item - item // fx.Int32(n_tiles) * fx.Int32(n_tiles)
        n_base = tid // 64 * fx.Int32(c.tile_n // WAVES) + n * fx.Int32(c.tile_n)
        b_row = rd(NX_EXPERT) * fx.Int32(n_tiles * c.tile_n) + n_base
        words_a = [r0, r1, r2, r3]
        none = zeros(1) if c.fold else []
        acc = zeros(c.tile_m // 16) + none
        kind = rd(NX_KIND) if c.short else None
        if const_expr(not c.short):
            acc = run(b_row, words_a, hook)
        elif kind == fx.Int32(SHORT):
            acc = run_rows(c.short, b_row, words_a, hook) + none
        elif const_expr(not c.mid):
            acc = run(b_row, words_a, hook)
        elif kind == fx.Int32(MID):
            acc = run_rows(c.mid, b_row, words_a, hook) + none
        elif const_expr(not c.fold):
            acc = run(b_row, words_a, hook)
        elif kind == fx.Int32(WITH_FOLD):
            acc = run_fold(b_row, words_a, hook)
        else:
            acc = run(b_row, words_a, hook) + none
        ticket, seen, listed, leave = fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)
        place, old, old2 = fx.Int32(0), fx.Int32(0), fx.Int32(0)
        if const_expr(c.ahead):
            if tid == fx.Int32(0):
                if rd(AF_FOUND) == fx.Int32(0):
                    set_next(wait_for(rd(AF_TICKET)))
            # every wave's stores of the last tile have retired
            wait_lds_barrier(0)
            # thread 0: a claim from its list, the list's tail, the last tile's count: used between the epilogue's halves
            if tid == fx.Int32(0):
                y = rd(OWN_LIST)
                if const_expr(c.early_frac):
                    if bid >= fx.Int32(c.early_from):
                        claimed = load(head(y))
                        leave = (
                            claimed * fx.Int32(128) >= fx.Int32(c.early_frac) * n_items
                        ).select(fx.Int32(1), fx.Int32(0))
                    place = fx.Int32(NO_CLAIM)
                    if leave == fx.Int32(0):
                        place = claim_from(y)
                else:
                    place = claim_from(y)
                seen = load(tail(y))
                pend = rd_tile(PENDING)
                if pend >= fx.Int32(0):
                    first, second = pending_row_tiles(pend, rd_tile(PENDING + 1))
                    old, old2 = count(first, second)
        else:
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                publish_pending()
                cur_to_pending()
                if rd(AF_FOUND) == fx.Int32(0):
                    set_next(wait_for(rd(AF_TICKET)))
                ticket = claim()
                listed = queued(ticket)
                seen = load(tail(rd(OWN_LIST)))
            # every wave is past its last A read: the pool is the output tile's
            wait_lds_barrier()
        if const_expr(c.fold):
            tail_out = acc[-tail_acc:]
            acc = acc[:-tail_acc]
            if kind == fx.Int32(WITH_FOLD):
                write(m + fx.Int32(1), n_base, activate(tail_out), FOLD_ROWS)
        item_n = rd(NX_ITEM)
        rows_n = tile_rows(next_rows())
        scales_n = scale_rows(next_rows())
        if const_expr(c.fold):
            fold_n = fold_rows(next_rows(), rd(NX_KIND) == fx.Int32(WITH_FOLD))
        col0 = activate(acc)
        found, ok = fx.Int32(0), fx.Int32(1)
        if const_expr(c.ahead):
            front_n = issue(rows_n, scales_n)
            if const_expr(c.fold):
                fold_front = fold_issue(fold_n)
            if tid == fx.Int32(0):
                pend = rd_tile(PENDING)
                if pend >= fx.Int32(0):
                    first, second = pending_row_tiles(pend, rd_tile(PENDING + 1))
                    complete_if_last(first, second, old, old2)
                cur_to_pending()
                ticket = place * fx.Int32(8) + rd(OWN_LIST)
                listed = queued(ticket)
        if tid == fx.Int32(0):
            if seen > ticket // fx.Int32(8):
                found = load(entry(ticket % fx.Int32(8), ticket // fx.Int32(8)))
            else:
                ok = fx.Int32(0)
        if const_expr(not c.ahead):
            front_n = issue(rows_n, scales_n)
        write(m, n_base, col0)
        # the output tile has left the pool
        stage(front_n)
        if const_expr(c.fold):
            fold_stage(fold_front)
        if const_expr(c.publish):
            # this tile at once: the last one of a workgroup would otherwise wait for its next claim and the steals
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                publish_pending()
                wr_tile(PENDING, fx.Int32(-1))
        if tid == fx.Int32(0):
            if const_expr(c.early_frac):
                if leave != fx.Int32(0):
                    found = n_items
                    ok = fx.Int32(1)
            if ok == fx.Int32(0):
                # its list ends before the ticket: steal here, where few registers are live
                if listed >= n_items // fx.Int32(n_tiles):
                    wr(LISTS_DONE, fx.Int32(1))
                    found = steal(ticket)
                    ok = fx.Int32(1)
            wr(AF_TICKET, (ok != fx.Int32(0)).select(found, ticket))
            wr(AF_FOUND, ok)
        rows_n = rows_n + [fx.Int32(0)] * (4 - rounds)
        r0, r1, r2, r3 = rows_n[0], rows_n[1], rows_n[2], rows_n[3]
        item = item_n
    rocdl.s_waitcnt(vmcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        publish_pending()


class State:
    """The phase's state on this rank: the dispatch window ``[ S | R | tables ]`` (:class:`.dispatch.Arena`) and the counters
    and barriers of the prepare, the layout and the scheduler. A call leaves its counters at zero, but for the scheduler's
    words, which the next one's prepare zeroes; the barriers' and the running totals are never reset. Collective
    constructor."""

    def __init__(self, comm, dev_comm, arena: Arena, num_cu: int, device):
        arena.check()
        self.arena, self.dev_comm = arena, dev_comm
        self.mem = self.win = None
        try:
            self._allocate(comm, num_cu, device)
        except Exception:
            self.close()
            raise

    def _allocate(self, comm, num_cu: int, device) -> None:
        arena = self.arena
        workers, npes, epr = num_cu - 1, arena.npes, arena.experts_per_rank
        cells = npes * epr
        self.mem = comm.alloc_mem(arena.total_bytes)
        self.win = comm.register_window(self.mem.ptr, self.mem.size)
        # the peers bump and fill some of it before this rank's first call
        from_gpu_ptr(self.mem.ptr, (self.mem.size,), torch.uint8).zero_()
        self.rowmap = from_gpu_ptr(
            self.mem.ptr + arena.off_rowmap, (arena.max_routes,), torch.int32
        )

        def words(n):
            return torch.zeros(n, dtype=torch.int32, device=device)

        # the prepare: the tokens' rows, the runs' lengths, the counting sort's cells
        self.rowpos, self.cnt = words(npes * arena.cap), words(npes)
        self.hist, self.cursor = words(cells), words(cells + npes)
        self.bar = words(2 * (bar_groups(num_cu) + 1) * BAR_STRIDE)
        # blocks that have staged their routes; workers that have quantised their rows
        self.done = words((bar_groups(workers) + 1) * BAR_STRIDE)
        self.qdone = words(BAR_STRIDE)
        # chunk totals of every source and its flag's target; the chunk totals before the call, the calls so far
        self.expected, self.sig_base = words(2 * npes), words(npes + 1)
        # the layout: the cells' counts, then what GEMM2 reads (``return_table_words``)
        n, self.deferred_at, self.link_at = return_table_words(
            epr, npes, arena.cap, MERGE_ROWS
        )
        self.layout_hist = words(2 * cells + n)
        self.return_table = self.layout_hist[2 * cells :]
        self.layout_cursor = words(cells)
        self.layout_bar = words(2 * (bar_groups(workers) + 1) * BAR_STRIDE)
        self.sched = words(sched_words(arena))
        torch.cuda.synchronize()
        comm.barrier()

    def places_at(self, early: bool) -> tuple[int, int]:
        """The addresses of the m-tiles by place and, with ``early`` workgroups (else 0), of the count of listed m-tiles."""
        at = self.sched.data_ptr()
        return at + 4 * places_base(self.arena), at + 4 * QUEUED if early else 0

    def close(self) -> None:
        """Release the window and its memory; the device communicator is left to the communicator."""
        for part in (self.win, self.mem):
            if part is not None:
                part.close()


def launch_args(s: State, tables, window, w, x, ids, wts, tag: int = 0) -> list:
    """The kernel arguments of ``build``'s phase, in the kernel's order. ``tables``: ``op._ReceiveTables``; ``window``: ``S``
    and ``R`` as fp8 rows; ``w``: the call's ``MegaMoeWeights``."""
    t = tables
    pointers = (
        s.layout_hist, s.layout_cursor, s.layout_bar, t.srcmap, t.wts, t.tile_expert, t.num_valid,
        t.expert_tile_end, s.sched, ids, x, s.rowpos, s.hist, s.cursor, s.bar, wts, s.done, s.qdone,
    )  # fmt: skip
    return [
        t.out.view(-1),  # flat: GEMM2 indexes it by byte
        window, w.w1, w.w1_scale, t.out_scale,
        s.rowmap, fx.Int32(t.nvm), fx.Int64(s.dev_comm.ptr), fx.Int64(s.mem.ptr), fx.Int64(s.sig_base.data_ptr()),
        fx.Int64(s.expected.data_ptr()), fx.Int64(s.win.handle), fx.Int64(s.cnt.data_ptr()),
        *(fx.Int64(p.data_ptr()) for p in pointers), fx.Int32(int(x.shape[0]) | tag << 16),
    ]  # fmt: skip
