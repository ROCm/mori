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
"""The receiver's side before GEMM1: the expert-major tables of the rows that land here (:func:`layout_phase`), and the tile
scheduler that lists GEMM1's work items as the rows land (:func:`scheduler_phase`).

**The layout.** From the routes every rank staged here to the tables GEMM1 and GEMM2 read.

An expert's rows are contiguous, ordered by source rank, and padded to a multiple of ``tile_m``. For every row ``r``:
``rowmap[r]``, the window row it reads; ``srcmap[r]``, whose it is (source * max_tok + token | k << 24, and the merge mark);
``wts[r]``, its routing weight. Per m-tile its expert, and per expert the end of its m-tiles.

The routes are counted per cell (local expert, source), in every block's LDS and then in ``hist``; each block takes its share
of a cell with one atomic on ``cursor`` and places its routes there. The order inside a cell is the atomics' (not
defined), or with ``in_order`` the order the rows land in.

**The scheduler.** One wave of the comm workgroup builds the table of the call's m-tiles from the layout's counts, watches
the sources' ready words and end signals, and appends the work items of every m-tile whose rows have landed to 8 lists, one
per XCD: column tile ``n`` of expert ``e`` goes to list ``(e * n_tiles + n) % 8``, so a slice of W1 is read by one XCD.
Entries are in memory before the tail that covers them. The workers claim places of a list with atomics on its head and wait
for its tail (``gemm1``).

``sched`` (int32 words): two counters on lines of their own, the lists' heads and tails, the lists, then the places
(``spread``).
"""

from types import SimpleNamespace
from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.tensor_shim import ptr_buf_tensor
from ._vendor.waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .device import (
    BAR_STRIDE,
    THREADS,
    bar_groups,
    lane_value,
    row_scan_i32,
    tree_barrier,
    uniform_i32,
    uniform_i64,
)
from .dispatch import NEED_CHUNKS, NEED_ROWS, chunks_for_rows, landed_addr

# --- the layout -------------------------------------------------------------------------------------


#: a cell's count with merged return rows: returned rows in the low bits, deferred ones from DEFERRED_SHIFT on; so a merging
#: call has at most MERGE_MAX_TOKENS tokens a rank
DEFERRED_SHIFT = 17
RETURNED_MASK = (1 << DEFERRED_SHIFT) - 1
MERGE_MAX_TOKENS = 1 << 14
#: the time until a call's first return rows, in 1/64 of the rank's rows
MERGE_IDLE = 8


def all_rows(count, merge=True):
    """The rows of a cell, deferred ones included, from its ``count`` in a build with merged return rows (``merge``) or not."""
    if not merge:
        return count
    return (count & fx.Int32(RETURNED_MASK)) + count.shrui(fx.Int32(DEFERRED_SHIFT))


class MergeRule(NamedTuple):
    """Merged return rows: a token's rows to one other rank leave as fewer: the row of its highest expert there (the final
    row) adds up to ``rows`` others (deferred rows), which stay here.

    With a ``share`` a rank merges only where its busiest link carries at least ``share`` / 64 of its rows, behind its own
    dispatch on that link (``to_one`` / 64 rows a token) or the time until the first rows are ready, or where it has at
    least ``all_rows`` rows (0: no such bound).
    """

    rows: int
    #: rows of the send buffer S; the places of S a deferred row takes (it leaves GEMM2 as bf16)
    send_rows: int
    places: int
    #: words of the return table: the cells' deferred S bases, the links (``return_table_words``)
    deferred_at: int
    link_at: int
    share: int = 0
    all_rows: int = 0
    to_one: int = 0


def return_table_words(
    epr: int, npes: int, max_tok: int, merge_rows: int
) -> tuple[int, int, int]:
    """The return table, which GEMM2 reads: ``[s][e]`` row counts, ``land_off[p]``, the cells' deferred S bases, then
    ``link[(s * max_tok + t) * merge_rows + j]`` = (S row, m-tile) of a token's deferred row ``j``, 8-byte aligned. Returns
    (its words, the word of the first base, of the first link)."""
    cells = epr * npes
    deferred = cells + npes
    link = (deferred + cells + 1) // 2 * 2
    return link + npes * max_tok * merge_rows * 2, deferred, link


def merges(by_source, rank, tokens, m: MergeRule):
    """Whether this rank merges in this call (0 / 1), from its rows of each source."""
    most, rows = fx.Int32(0), fx.Int32(0)
    for s in range_constexpr(len(by_source)):
        n = by_source[s]
        rows = rows + n
        most = ((fx.Int32(s) != fx.Int32(rank)) & (n > most)).select(n, most)
    before = fx.Int32(tokens) * fx.Int32(m.to_one)
    idle = rows * fx.Int32(MERGE_IDLE)
    before = (before > idle).select(before, idle)
    enough = most * fx.Int32(64) + before >= rows * fx.Int32(m.share)
    enough = enough | (rows >= fx.Int32(m.all_rows or 1 << 30))
    return enough.select(fx.Int32(1), fx.Int32(0))


class _Words:
    """The layout's LDS words by name."""

    def __init__(self, npes: int, epr: int, merge: bool, in_order: bool):
        cells = npes * epr
        fields = [
            ("before", npes + 1),  # by source: the routes of the sources before it
            ("count", cells),  # this block's routes of the cell
            ("slot", cells),  # the ones it has placed
            ("base", cells),  # its share's first row
            ("ahead", cells),  # the expert's rows of the sources before it
            ("section", epr),  # the expert's first row
            ("rows", epr),
            ("total", 1),
        ]
        if merge:
            fields += [
                ("deferred", cells),  # its share's first deferred row
                ("staged", cells),  # its place in S, -1: not staged
                ("cell_staged", cells),  # the cell's
                ("of_source", npes),
            ]
        if in_order:
            fields += [("unplaced", cells)]  # this block's routes without a place
        self.size = 0
        for name, n in fields:
            setattr(self, name, self.size)
            self.size += n


def layout_words(arena, merge: bool, in_order: bool) -> int:
    """LDS words :func:`layout_phase` needs."""
    return _Words(arena.npes, arena.experts_per_rank, merge, in_order).size


@comm_ops.traced
def layout_phase(*, arena, rank, tile_m, nb, block, tid, lds, win, at, merge=None, tokens=0, in_order=False,
                 one_wg=0):  # fmt: skip
    """The layout, as code of ``nb`` blocks (this one: ``block``) of ``THREADS`` threads. Ends with ``at.done`` at ``nb``: every
    table is released, and this block has acquired them.

    ``lds``: address of ``layout_words`` words; ``win``: of this rank's window; ``at``: the addresses of the counters and
    tables (``gemm1.build``). ``merge``: a :class:`MergeRule` or None. ``in_order``: a route's place in its expert's group of
    the run (``dispatch``) decides its row, so an expert's rows of one source are in the order they land.

    ``one_wg`` (the workers, with ``nb`` 1): one block builds it all from its own counts and writes the tables through:
    ``at.done`` is 1 once the m-tile tables are in memory and ``one_wg`` once everything is; the caller waits and acquires.
    """
    npes, epr = arena.npes, arena.experts_per_rank
    cells = npes * epr
    words = _Words(npes, epr, merge is not None, in_order)
    thread, all_threads = block * fx.Int32(THREADS) + tid, nb * THREADS
    returned, deferred_one = fx.Int32(RETURNED_MASK), fx.Int32(1 << DEFERRED_SHIFT)
    shift = fx.Int32(DEFERRED_SHIFT)

    def lw(i):
        return lds + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    def cell_at(name, c):
        return fx.Int32(getattr(words, name)) + c

    def put(base, i, v):
        """A word of a table: a plain store, or written through (``one_wg``)."""
        if const_expr(one_wg):
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(base) + fx.Int64(i) * fx.Int64(4), fx.Int32(v)
            )
        else:
            t = ptr_buf_tensor(base, fx.Int32)
            t[i] = v

    stage = ptr_buf_tensor(win + fx.Int64(arena.off_stage), fx.Int32)
    returns = fx.Int64(at.hist) + fx.Int64(2 * cells * 4)

    # 1. every source's routes are here: one wave polls and runs the block's one acquire
    expected = ptr_buf_tensor(at.expected, fx.Int32)
    if tid < fx.Int32(64):
        if tid < fx.Int32(npes):
            comm_ops.spin_until_ge_i32_system(
                win + fx.Int64(arena.off_flags) + fx.Int64(tid) * fx.Int64(4),
                expected[fx.Int32(npes) + tid],
            )
        comm_ops.fence_system_acquire()
        rocdl.s_waitcnt(vmcnt=0)
    fx.barrier()
    # the sources' chunk counts, for the next call's ``sig_base``
    if (block == fx.Int32(0)) & (tid < fx.Int32(npes)):
        chunks = ptr_buf_tensor(win + fx.Int64(arena.off_nchunks), fx.Int32)
        t = ptr_buf_tensor(at.expected, fx.Int32)
        t[tid] = t[tid] + chunks[tid]
    counts = ptr_buf_tensor(win + fx.Int64(arena.off_scount), fx.Int32)
    if tid == fx.Int32(0):
        run = fx.Int32(0)
        for s in range_constexpr(npes):
            n = counts[fx.Int32(s)]
            lst(words.before + s, run)
            run = run + n
        lst(words.before + npes, run)
    for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
        c = fx.Int32(c)
        lst(cell_at("count", c), fx.Int32(0))
        lst(cell_at("slot", c), fx.Int32(0))
        if const_expr(in_order):
            lst(cell_at("unplaced", c), fx.Int32(0))
    if const_expr(merge is not None and merge.share):
        if tid < fx.Int32(npes):
            lst(cell_at("of_source", tid), fx.Int32(0))
    fx.barrier()
    n_routes = lld(words.before + npes)

    def route(i):
        """(first word in ``stage``, source) of route ``i``, counted over the sources in turn."""
        src = fx.Int32(0)
        for s in range_constexpr(1, npes):
            src = (i >= lld(words.before + s)).select(fx.Int32(s), src)
        j = i - lld(cell_at("before", src))
        return (src * fx.Int32(arena.stage_routes) + j) * fx.Int32(4), src

    # 2. the routes of each cell: in LDS, then over the blocks
    for i in range(thread, n_routes, fx.Int32(all_threads)):
        w, src = route(fx.Int32(i))
        e = stage[w]
        if const_expr(in_order):
            if e < fx.Int32(256):
                comm_ops.atomic_add_lds(
                    lw(cell_at("unplaced", e * fx.Int32(npes)) + src), fx.Int32(1)
                )
        e = e & fx.Int32(255)
        one = fx.Int32(1)
        if const_expr(merge is not None):
            one = (stage[w + fx.Int32(3)] < fx.Int32(0)).select(deferred_one, one)
        comm_ops.atomic_add_lds(lw(cell_at("count", e * fx.Int32(npes)) + src), one)
    fx.barrier()
    if const_expr(not one_wg):
        for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
            c = fx.Int32(c)
            v = lld(cell_at("count", c))
            # (a packed count may have bit 31 set)
            if (v > fx.Int32(0)) if merge is None else (v != fx.Int32(0)):
                comm_ops.atomic_add_agent(
                    fx.Int64(at.hist) + fx.Int64(c) * fx.Int64(4), v
                )
        # atomics, read with system-scope loads: nothing to release or acquire
        tree_barrier(fx.Int64(at.bar), fx.Int32(nb), tid, block)
        # the counts of all blocks, into ``base`` until the shares below
        for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
            c = fx.Int32(c)
            hist = fx.Int64(at.hist) + fx.Int64(c) * fx.Int64(4)
            lst(cell_at("base", c), fx.Int32(comm_ops.load_i32_global_system(hist)))
        fx.barrier()
    merging = fx.Int32(1)
    if const_expr(merge is not None and merge.share):
        # every block takes the same decision from the call's counts; without merging the marks are dropped
        for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
            c = fx.Int32(c)
            v = lld(cell_at("base", c))
            comm_ops.atomic_add_lds(lw(cell_at("of_source", c % fx.Int32(npes))), all_rows(v))  # fmt: skip
        fx.barrier()
        by_source = [lld(words.of_source + s) for s in range_constexpr(npes)]
        merging = merges(by_source, rank, tokens, merge)
        for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
            c = fx.Int32(c)
            for name in range_constexpr(2):
                i = cell_at(("base", "count")[name], c)
                v = lld(i)
                lst(i, (merging != fx.Int32(0)).select(v, all_rows(v)))
        fx.barrier()

    # 3. every block the same: the rows of an expert by source, its section, the deferred rows' places in S
    if tid < fx.Int32(epr):
        run = fx.Int32(0)
        for s in range_constexpr(npes):
            v = lld(
                cell_at("count" if one_wg else "base", tid * fx.Int32(npes))
                + fx.Int32(s)
            )
            lst(cell_at("ahead", tid * fx.Int32(npes)) + fx.Int32(s), run)
            if block == fx.Int32(0):
                put(returns, fx.Int32(s * epr) + tid, v)
            run = run + all_rows(v, merge is not None)
        lst(cell_at("rows", tid), run)
    if (block == fx.Int32(0)) & (tid < fx.Int32(npes)):
        land_off = ptr_buf_tensor(win + fx.Int64(arena.off_landoff), fx.Int32)
        put(returns, fx.Int32(cells) + tid, land_off[tid])
    fx.barrier()
    if tid == fx.Int32(0):
        run = fx.Int32(0)
        for e in range_constexpr(epr):
            n = lld(words.rows + e)
            lst(words.section + e, run)
            tiles = (n + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
            run = run + tiles * fx.Int32(tile_m)
        lst(words.total, run)
    if const_expr(merge is not None):
        # wave 1: behind every returned row, the cells in (expert, source) order; one that does not fit whole is not
        # staged: its rows go alone
        if (tid >= fx.Int32(64)) & (tid < fx.Int32(128)):
            lane = tid - fx.Int32(64)
            per_lane = (cells + 63) // 64
            n_r, n_d = fx.Int32(0), fx.Int32(0)
            for q in range_constexpr(per_lane):
                c = lane * fx.Int32(per_lane) + fx.Int32(q)
                ok = c < fx.Int32(cells)
                v = ok.select(
                    lld(cell_at("base", ok.select(c, fx.Int32(0)))), fx.Int32(0)
                )
                n_r = n_r + (v & returned)
                n_d = n_d + v.shrui(shift) * fx.Int32(merge.places)
            upto_r = row_scan_i32(n_r)
            upto_d = row_scan_i32(n_d)
            run = lane_value(upto_r, 63) + upto_d - n_d
            for q in range_constexpr(per_lane):
                c = lane * fx.Int32(per_lane) + fx.Int32(q)
                ok = c < fx.Int32(cells)
                cc = ok.select(c, fx.Int32(0))
                n = ok.select(
                    lld(cell_at("base", cc)).shrui(shift) * fx.Int32(merge.places),
                    fx.Int32(0),
                )
                first = (run + n <= fx.Int32(merge.send_rows)).select(run, fx.Int32(-1))
                if ok:
                    lst(cell_at("cell_staged", cc), first)
                    if block == fx.Int32(0):
                        e, s = cc // fx.Int32(npes), cc % fx.Int32(npes)
                        put(
                            returns,
                            fx.Int32(merge.deferred_at) + s * fx.Int32(epr) + e,
                            first,
                        )
                run = run + n
    fx.barrier()

    # 4. this block's share of every cell: returned rows from the cell's start, deferred ones behind all of them.
    # ``in_order`` (not merging): a route with a place takes it, the others the cell's end downwards
    placed = fx.Int32(1) == fx.Int32(1) if merge is None else merging == fx.Int32(0)
    for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
        c = fx.Int32(c)
        v = lld(cell_at("count", c))
        # (the tracer needs a name of the loop's own)
        by_place = placed & (c >= fx.Int32(0))
        if const_expr(in_order):
            v = by_place.select(lld(cell_at("unplaced", c)), v)
        taken = fx.Int32(0)
        if const_expr(not one_wg):
            if (v > fx.Int32(0)) if merge is None else (v != fx.Int32(0)):
                taken = fx.Int32(
                    comm_ops.atomic_add_agent(
                        fx.Int64(at.cursor) + fx.Int64(c) * fx.Int64(4), v
                    )
                )
        start = lld(cell_at("section", c // fx.Int32(npes))) + lld(cell_at("ahead", c))
        first = start + taken
        if const_expr(merge is not None):
            before = taken.shrui(shift)
            rows = lld(cell_at("base", c)) & returned
            lst(cell_at("deferred", c), start + rows + before)
            staged = lld(cell_at("cell_staged", c))
            staged = (staged >= fx.Int32(0)).select(
                staged + before * fx.Int32(merge.places), fx.Int32(-1)
            )
            lst(cell_at("staged", c), staged)
            first = start + (taken & returned)
        if const_expr(in_order):
            last = start + lld(cell_at("base", c)) - fx.Int32(1) - taken
            first = last if merge is None else by_place.select(last, first)
        lst(cell_at("base", c), first)
    fx.barrier()

    rowmap = win + fx.Int64(arena.off_rowmap)

    def place_routes():
        for i in range(thread, n_routes, fx.Int32(all_threads)):
            w, src = route(fx.Int32(i))
            e = stage[w]
            place = e.shrui(fx.Int32(8))  # + 1; 0: none
            e = e & fx.Int32(255)
            cell = e * fx.Int32(npes) + src
            own = place > fx.Int32(0)
            one, source, by_place = fx.Int32(1), None, None
            if const_expr(merge is not None):
                source = stage[w + fx.Int32(3)]
                if const_expr(merge.share):
                    source = (merging != fx.Int32(0)).select(
                        source, source & fx.Int32(0x0FFFFFFF)
                    )
                deferred = source < fx.Int32(0)
                one = deferred.select(deferred_one, one)
                by_place = placed & (w >= fx.Int32(0))
                own = by_place & own
            if const_expr(in_order):
                one = own.select(fx.Int32(0), one)
            slot = fx.Int32(comm_ops.atomic_add_lds(lw(cell_at("slot", cell)), one))

            def row_of_place():
                first = lld(cell_at("section", e)) + lld(cell_at("ahead", cell))
                return first + place - fx.Int32(1)

            if const_expr(merge is not None):
                r = deferred.select(
                    lld(cell_at("deferred", cell)) + slot.shrui(shift),
                    lld(cell_at("base", cell)) + (slot & returned),
                )
                if const_expr(in_order):
                    r = by_place.select(lld(cell_at("base", cell)) - slot, r)
                    r = own.select(row_of_place(), r)
            elif const_expr(in_order):
                r = own.select(row_of_place(), lld(cell_at("base", cell)) - slot)
            else:
                r = lld(cell_at("base", cell)) + slot
            put(rowmap, r, stage[w + fx.Int32(1)])
            put(at.wts, r, stage[w + fx.Int32(2)])
            put(at.srcmap, r, stage[w + fx.Int32(3)] if source is None else source)
            if const_expr(merge is not None):
                if deferred:
                    link = returns + fx.Int64(merge.link_at * 4)
                    staged = lld(cell_at("staged", cell))
                    j = source.shrui(fx.Int32(28)) & fx.Int32(7)
                    li = (source & fx.Int32(0x00FFFFFF)) * fx.Int32(merge.rows) + j
                    li = li * fx.Int32(2)
                    staged = (staged >= fx.Int32(0)).select(
                        staged + slot.shrui(shift) * fx.Int32(merge.places),
                        fx.Int32(-1),
                    )
                    put(link, li, staged)
                    put(link, li + fx.Int32(1), r // fx.Int32(tile_m))

    def pad_and_tabulate():
        """The padding rows (``srcmap`` past every token) and the m-tile tables, an expert a block in turn."""
        for e in range(block, fx.Int32(epr), fx.Int32(nb)):
            e = fx.Int32(e)
            first = lld(cell_at("section", e))
            rows = lld(cell_at("rows", e))
            padded = (
                (rows + fx.Int32(tile_m - 1)) // fx.Int32(tile_m) * fx.Int32(tile_m)
            )
            for r in range(first + rows + tid, first + padded, fx.Int32(THREADS)):
                r = fx.Int32(r)
                put(at.srcmap, r, fx.Int32(npes * arena.cap))
                put(at.wts, r, fx.Int32(0))
                put(rowmap, r, fx.Int32(0))
            end = (first + padded) // fx.Int32(tile_m)
            for m in range(first // fx.Int32(tile_m) + tid, end, fx.Int32(THREADS)):
                m = fx.Int32(m)
                put(at.expert_ids, m, fx.Int32(rank * epr) + e)
            if tid == fx.Int32(0):
                put(at.expert_end, e, end)
                pc_epoch = expected[fx.Int32(npes)] // fx.Int32(epr)
                pc_slot = pc_epoch & fx.Int32(15)
                comm_ops.store_i64_global_system_monotonic(
                    win
                    + fx.Int64(arena.off_phys_cnt)
                    + fx.Int64(pc_slot * fx.Int32(arena.phys_cnt_stride))
                    + fx.Int64(e) * fx.Int64(8),
                    (fx.Int64(pc_epoch) << fx.Int64(32))
                    | (fx.Int64(rows) & fx.Int64(0xFFFFFFFF)),
                )
        if (block == fx.Int32(0)) & (tid == fx.Int32(0)):
            put(at.num_valid, fx.Int32(0), lld(words.total))

    def step_done(n):
        """What the block wrote through is in memory: ``at.done`` += ``n``."""
        rocdl.s_waitcnt(0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm_ops.atomic_add_agent(fx.Int64(at.done), fx.Int32(n))

    # 5. the tables
    if const_expr(one_wg):
        pad_and_tabulate()
        step_done(1)
        place_routes()
        step_done(one_wg - 1)
    else:
        place_routes()
        pad_and_tabulate()
        # a block that stored something writes its L2 back
        wrote = (
            (block == fx.Int32(0))
            | (block < fx.Int32(epr))
            | (block * fx.Int32(THREADS) < n_routes)
        )
        second = (bar_groups(nb) + 1) * BAR_STRIDE * 4
        tree_barrier(
            fx.Int64(at.bar) + fx.Int64(second),
            fx.Int32(nb),
            tid,
            block,
            release=wrote,
            acquire=True,
        )
        if (block == fx.Int32(0)) & (tid == fx.Int32(0)):
            comm_ops.atomic_add_agent(fx.Int64(at.done), fx.Int32(nb))
        if block == fx.Int32(0):
            # zero for the next call (the scheduler zeroes ``hist``, which it reads early)
            cursor = ptr_buf_tensor(at.cursor, fx.Int32)
            for c in range(tid, fx.Int32(cells), fx.Int32(THREADS)):
                cursor[fx.Int32(c)] = fx.Int32(0)

# --- the tile scheduler -----------------------------------------------------------------------------


#: words of ``sched``: the m-tiles listed so far, the layout's done counter; the lists' heads (claims) and tails (entries), a
#: line each; the lists. The prepare zeroes what is before the lists
QUEUED, LAYOUT_DONE = 32, 64
LIST_HEADS, LIST_TAILS, LISTS = 96, 352, 608
#: an entry: the work item (m-tile * n_tiles + n); from ENTRY_EXPERT on (7 bits) the m-tile's expert, from ENTRY_KIND its kind
ENTRY_EXPERT, ENTRY_KIND = 18, 25
#: an m-tile's kinds: full; its rows past the short / mid tail's are padding; with the next m-tile's rows as a fold tail
FULL, SHORT, MID, WITH_FOLD = 0, 1, 2, 3
#: the scheduler's table word of an m-tile: its expert (16 bits), flags, its kind
_FOLDED, _ALONE, _KIND, _LISTED = 1 << 20, 1 << 21, 22, 1 << 30
#: a word beside a place of the table (``spread``): m-tile; what it waits for (0: every source, s + 1: source s alone, s + _TWO:
#: s and all of s - 1's rows); source s's chunks
_AT_SOURCE, _AT_CHUNKS, _TWO = 14, 18, 8
_LANES = 64
#: a hot expert has at least these many m-tiles, and three times the average expert's
HOT_TILES = 8
#: ``spread``: entries of a list past GEMM1's claims while rows of the call are still to land
LEAD = 16


def hot_expert(tiles, total, experts):
    """Whether an expert with ``tiles`` of its rank's ``total`` m-tiles is hot."""
    return (tiles >= fx.Int32(HOT_TILES)) & (
        tiles * fx.Int32(experts) >= total * fx.Int32(3)
    )


def lds_words(max_tiles: int, need_words: int = 0, places: bool = False) -> int:
    """LDS words of :func:`scheduler_phase`: a word an m-tile, one a list, the ``need`` table and, with ``places``, a word a
    place."""
    return max_tiles + 8 + need_words + (max_tiles if places else 0)


def _most_tiles(arena) -> int:
    """The most m-tiles of a call, of any height."""
    return (arena.max_routes + 15) // 16 + arena.experts_per_rank


def list_words(arena) -> int:
    """Words of a list: an m-tile's column tiles over the lists, or all in one."""
    return 4 * _most_tiles(arena)


def places_base(arena) -> int:
    """``spread``: the m-tile at each place, GEMM2's order too."""
    return LISTS + 8 * list_words(arena)


def sched_words(arena) -> int:
    return places_base(arena) + _most_tiles(arena)


@comm_ops.traced
def scheduler_phase(*, arena, rank, sdma, tile_m, n_tiles, max_tiles, workers, lane, lds, win, sched, sig_base, counted, hist,
                    m_tiles, expert_of, tokens, short_runs, one_wg, entry_kinds, fold_rows, one_xcd, spread, merge):  # fmt: skip
    """The scheduler, as code of one wave (``lane``).

    ``lds``: address of ``lds_words`` words; ``win``: of this rank's window; ``sched``: of its words; ``sig_base``: the
    sources' chunk totals before this call, then the call's number; ``sdma``: the dispatch's, whose signal slots count the
    runs that are in. It starts where the layout has counted the routes in ``hist``: ``counted`` = (address, value) of that
    rendezvous' counter; with ``one_wg`` (the one-workgroup layout) at the layout's first step, from its tables
    (``m_tiles()``, ``expert_of(m)``).

    ``short_runs``: a source's run has no order: an m-tile waits for all of its chunks, else for those that hold its
    expert's rows (``need``). ``entry_kinds``: (short, mid) rows: entries hold the m-tile's expert and kind. ``fold_rows``: an
    expert's last m-tile of at most that many rows runs in the one before it and has no work items. ``one_xcd``: the work
    items of an expert's only m-tile go to one list, so its rows are read once.

    ``spread`` (the return's m-tiles a chunk; 0: off): a hot expert's m-tiles take its places in the table one of each source
    in turn, so the rows of every token owner come at the same pace; GEMM2 follows the places. One with rows of one or two
    sources waits only for the chunks that hold them (the layout's ``in_order``). GEMM1 takes m-tiles as they were listed:
    until every row has landed the lists stay ``LEAD`` entries past its claims, or late m-tiles would queue behind all others.
    """
    npes, epr = arena.npes, arena.experts_per_rank
    cells = npes * epr
    # lane l takes expert l, and 64 + l with more than 64
    halves = 1 if epr <= _LANES else 2
    # LDS: the table, the lists' entries, ``need``, the words beside the places
    w_list, w_need, w_at = max_tiles, max_tiles + 8, max_tiles + 8 + cells

    def lw(i):
        return lds + fx.Int64(i) * fx.Int64(4)

    def lld(i):
        return fx.Int32(comm_ops.load_i32_lds(lw(i)))

    def lst(i, v):
        comm_ops.store_i32_lds(lw(i), v)

    def load(addr):
        return fx.Int32(comm_ops.load_i32_global_system(addr))

    def store(base, i, v, words=1):
        """Word ``base + i * words`` of ``sched``."""
        addr = sched + fx.Int64(base * 4) + fx.Int64(i) * fx.Int64(4 * words)
        comm_ops.store_i32_global_system_monotonic(addr, v)

    def need_word(s, e):
        return fx.Int32(w_need + s * epr) + e

    def load_cells(addr):
        """The ``cells`` int32 words at ``addr``: by pass, a word a lane."""
        words = []
        for first in range_constexpr(0, cells, _LANES):
            i = lane + fx.Int32(first)
            i = (i < fx.Int32(cells)).select(i, fx.Int32(0))
            words.append(load(addr + fx.Int64(i) * fx.Int64(4)))
        return words

    def store_cells(words):
        """:func:`load_cells`' words, to ``need``."""
        for k in range_constexpr(len(words)):
            if lane + fx.Int32(_LANES * k) < fx.Int32(cells):
                lst(fx.Int32(w_need + _LANES * k) + lane, words[k])

    # --- the table: an m-tile's word

    def tiles_of(e, by_source):
        """Expert ``e`` with ``by_source`` rows of each source: also its m-tiles, the last one's rows, and that one's flag if it
        is a fold tail."""
        rows = fx.Int32(0)
        for s in range_constexpr(npes):
            rows = rows + by_source[s]
        tiles = (rows + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
        last = rows - (tiles - fx.Int32(1)) * fx.Int32(tile_m)
        folded = fx.Int32(0)
        if const_expr(fold_rows):
            folded = ((tiles > fx.Int32(1)) & (last <= fx.Int32(fold_rows))).select(
                fx.Int32(_FOLDED), fx.Int32(0)
            )
        return SimpleNamespace(
            e=e, by_source=by_source, tiles=tiles, last=last, folded=folded
        )

    def table_word(x, m):
        """m-tile ``m`` of expert ``x`` (:func:`tiles_of`, and ``end``: past its last m-tile)."""
        w = x.e
        if const_expr(fold_rows):
            w = w + (m == x.end - fx.Int32(1)).select(x.folded, fx.Int32(0))
        if const_expr(entry_kinds is not None):
            short, mid = entry_kinds
            kind_last = (x.last <= fx.Int32(short)).select(
                fx.Int32(SHORT),
                (x.last <= fx.Int32(mid)).select(fx.Int32(MID), fx.Int32(FULL)),
            )
            before_fold = (m == x.end - fx.Int32(2)) & (x.folded != fx.Int32(0))
            kind = before_fold.select(fx.Int32(WITH_FOLD), fx.Int32(FULL))
            kind = (m == x.end - fx.Int32(1)).select(kind_last, kind)
            w = w + kind * fx.Int32(1 << _KIND)
        if const_expr(one_xcd):
            alone = (x.tiles == fx.Int32(1)) | (
                (x.tiles == fx.Int32(2)) & (x.folded != fx.Int32(0))
            )
            w = w + alone.select(fx.Int32(_ALONE), fx.Int32(0))
        return w

    def runs_in_order(experts):
        """``spread``: whether the rows of a cell land in their order in R. A merging rank orders them by kind."""
        always, never = fx.Int32(0) == fx.Int32(0), fx.Int32(0) != fx.Int32(0)
        if const_expr(merge is None):
            in_order = always
        elif const_expr(not merge.share):
            in_order = never
        else:
            by_source = []
            for s in range_constexpr(npes):
                n = fx.Int32(0)
                for c in range_constexpr(halves):
                    upto = _wave_inclusive_scan_i32(experts[c].by_source[s], lane)
                    n = n + lane_value(upto, 63)
                by_source.append(n)
            in_order = merges(by_source, rank, tokens, merge) == fx.Int32(0)
        return in_order

    def take_turns(half, x, left, in_order):
        """``spread``: the table's words of the hot experts, those of the lanes ``left`` (lane l: expert 64 ``half`` + l,
        ``x``), and the words beside them. An expert's rows of source s start in the m-tile ``at[s]``; the places take
        m-tile i of every source in turn."""
        while left != fx.Int64(0):
            hot = fx.Int32(fx.math.ctpop((left & (fx.Int64(0) - left)) - fx.Int64(1)))
            left = left & (left - fx.Int64(1))
            e = hot + fx.Int32(_LANES * half)
            end, tiles = lane_value(x.end, hot), lane_value(x.tiles, hot)
            last, folded = lane_value(x.last, hot), lane_value(x.folded, hot)
            h = SimpleNamespace(e=e, end=end, tiles=tiles, last=last, folded=folded)
            n = [lane_value(x.by_source[s], hot) for s in range_constexpr(npes)]
            first = end - tiles
            # by source: the run's rows before the expert's group and in it, the chunks to its end; the expert's rows before
            before, group, chunks, start, at = [], [], [], [], []
            run = fx.Int32(0)
            for s in range_constexpr(npes):
                w1 = lld(need_word(s, e))
                w0 = lld(need_word(s, (e > fx.Int32(0)).select(e - fx.Int32(1), e)))
                lo = (e > fx.Int32(0)).select(
                    w0.shrui(fx.Int32(NEED_ROWS)), fx.Int32(0)
                )
                before.append(lo)
                group.append(w1.shrui(fx.Int32(NEED_ROWS)) - lo)
                chunks.append(w1 & fx.Int32(NEED_CHUNKS))
                start.append(run)
                m = (first + run // fx.Int32(tile_m)) & fx.Int32(-spread)
                at.append((m > first).select(m, first))
                run = run + n[s]
            at.append(end)
            for j in range(first + lane, end, fx.Int32(_LANES)):
                m = fx.Int32(j)
                i, own = fx.Int32(0), fx.Int32(0)  # m-tile ``i`` of source ``own``
                for s in range_constexpr(npes):
                    past = m >= at[s]
                    i = past.select(m - at[s], i)
                    own = past.select(fx.Int32(s), own)
                place = first
                for s in range_constexpr(npes):
                    n_s = at[s + 1] - at[s]
                    more = (n_s > i) & (fx.Int32(s) < own)
                    place = place + (n_s < i).select(n_s, i)
                    place = place + more.select(fx.Int32(1), fx.Int32(0))
                # the m-tile with a fold tail runs its rows too: it waits for all
                single = in_order & ((folded == fx.Int32(0)) | (m < end - fx.Int32(2)))
                a = (m - first) * fx.Int32(tile_m)
                b = a + fx.Int32(tile_m)
                w = m
                for s in range_constexpr(npes):
                    upto = b - start[s]
                    c = (upto <= group[s]).select(
                        chunks_for_rows(before[s] + upto, arena), chunks[s]
                    )
                    at_c = m | (c << fx.Int32(_AT_CHUNKS))
                    ends = single & (b <= start[s] + n[s])
                    one = ends & (a >= start[s])
                    w = one.select(at_c | fx.Int32((s + 1) << _AT_SOURCE), w)
                    if const_expr(s):
                        two = (
                            ends & (a >= start[s - 1]) & (a < start[s]) & (b > start[s])
                        )
                        w = two.select(at_c | fx.Int32((s + _TWO) << _AT_SOURCE), w)
                lst(place, table_word(h, m))
                lst(fx.Int32(w_at) + place, w)

    def build_table():
        """The table from the layout's counts, and ``need`` (its chunks). Returns the m-tiles and, with ``spread``, whether this
        rank has a hot expert: if so the places are in memory, for GEMM2."""
        counts = load_cells(fx.Int64(hist))
        needs = []
        if const_expr(not short_runs):
            needs = load_cells(win + fx.Int64(arena.off_need))
        # the counts pass through the words of ``need``
        store_cells(counts)
        comm_ops.wait_lds_wave()
        experts, total = [], fx.Int32(0)
        for c in range_constexpr(halves):
            e = lane + fx.Int32(_LANES * c)
            ok = e < fx.Int32(epr)
            at = fx.Int32(w_need) + ok.select(e, fx.Int32(0)) * fx.Int32(npes)
            by_source = []
            for s in range_constexpr(npes):
                n = all_rows(lld(at + fx.Int32(s)), merge is not None)
                by_source.append(ok.select(n, fx.Int32(0)))
            x = tiles_of(e, by_source)
            x.end = _wave_inclusive_scan_i32(x.tiles, lane) + total
            total = lane_value(x.end, 63)
            experts.append(x)
        comm_ops.wait_lds_wave()
        hot_lanes, any_hot = [], fx.Int32(0)
        for c in range_constexpr(halves):
            x = experts[c]
            first = x.end - x.tiles
            if const_expr(spread):
                hot = hot_expert(x.tiles, total, epr)
                hot_lanes.append(fx.Int64(rocdl.ballot(T.i64, hot)))
                any_hot = (hot_lanes[c] != fx.Int64(0)).select(fx.Int32(1), any_hot)
                first = hot.select(x.end, first)
            for m in range(first, x.end, fx.Int32(1)):
                m = fx.Int32(m)
                lst(m, table_word(x, m))
                if const_expr(spread):
                    lst(fx.Int32(w_at) + m, m)
        if const_expr(spread):
            if any_hot != fx.Int32(0):
                store_cells(needs)
                comm_ops.wait_lds_wave()
                in_order = runs_in_order(experts)
                for c in range_constexpr(halves):
                    take_turns(c, experts[c], hot_lanes[c], in_order)
                comm_ops.wait_lds_wave()
                for m in range(lane, total, fx.Int32(_LANES)):
                    m = fx.Int32(m)
                    w = lld(fx.Int32(w_at) + m)
                    store(places_base(arena), m, w & fx.Int32((1 << _AT_SOURCE) - 1))
                rocdl.s_waitcnt(vmcnt=0)
            comm_ops.wait_lds_wave()
        store_cells([n & fx.Int32(NEED_CHUNKS) for n in needs])
        return total, any_hot

    any_hot = fx.Int32(0)
    if const_expr(one_wg):
        comm_ops.spin_until_ge_i32_agent(sched + fx.Int64(LAYOUT_DONE * 4), fx.Int32(1))
        comm_ops.fence_system_acquire()
        total = m_tiles()
        for m in range(lane, total, fx.Int32(_LANES)):
            lst(fx.Int32(m), expert_of(fx.Int32(m)))
    else:
        comm_ops.spin_until_ge_i64_agent(fx.Int64(counted[0]), fx.Int64(counted[1]))
        total, any_hot = build_table()
    # by source: its chunk total before this call, and its run's chunks where an m-tile waits for all of them
    before, run_chunks = [None] * npes, [None] * npes
    # by source: the count of its end signals
    ends, call = [None] * npes, sig_base[fx.Int32(npes)]
    for s in range_constexpr(npes):
        if const_expr(s != rank):
            before[s] = sig_base[fx.Int32(s)]
            ends[s] = uniform_i64(sdma.signal_slot(fx.Int32(s), 0))
            if const_expr(short_runs):
                at = win + fx.Int64(arena.off_nchunks) + fx.Int64(s * 4)
                run_chunks[s] = load(at)
    if lane < fx.Int32(8):
        lst(fx.Int32(w_list) + lane, fx.Int32(0))
    rocdl.s_waitcnt(0)

    # --- the lists

    def has_items(w):
        if const_expr(not fold_rows):
            return True
        return (w & fx.Int32(_FOLDED)) == fx.Int32(0)

    def is_alone(w):
        return (w & fx.Int32(_ALONE)) != fx.Int32(0)

    def places_in_lists(m, e, w, new):
        """The lane's first place in each list: its count plus the lanes before; ``new``: 1 if the lane adds its m-tile."""
        if const_expr(fold_rows):
            new = has_items(w).select(new, fx.Int32(0))
        at = []
        for y in range_constexpr(8):
            # its column tiles r, r + 8, .. go to list y
            r = (fx.Int32(y) - e * fx.Int32(n_tiles)) & fx.Int32(7)
            n = new * ((fx.Int32(n_tiles + 7) - r) // fx.Int32(8))
            if const_expr(one_xcd):
                every = (m % fx.Int32(8) == fx.Int32(y)).select(
                    new * fx.Int32(n_tiles), fx.Int32(0)
                )
                n = is_alone(w).select(every, n)
            upto = row_scan_i32(n)
            base = lld(w_list + y)
            at.append(base + upto - n)
            total_y = lane_value(upto, 63)
            if lane == fx.Int32(0):
                lst(w_list + y, base + total_y)
        return at

    def list_items(m, e, w, at):
        for n in range_constexpr(n_tiles):
            y = (e * fx.Int32(n_tiles) + fx.Int32(n)) % fx.Int32(8)
            place = fx.Int32(n // 8)
            if const_expr(one_xcd):
                y = is_alone(w).select(m % fx.Int32(8), y)
                place = is_alone(w).select(fx.Int32(n), place)
            for z in range_constexpr(8):
                place = place + (y == fx.Int32(z)).select(at[z], fx.Int32(0))
            entry = m * fx.Int32(n_tiles) + fx.Int32(n)
            if const_expr(entry_kinds is not None):
                kind = (w >> fx.Int32(_KIND)) & fx.Int32(3)
                entry = entry | ((w & fx.Int32(127)) << fx.Int32(ENTRY_EXPERT))
                entry = entry | (kind << fx.Int32(ENTRY_KIND))
            store(LISTS, y * fx.Int32(list_words(arena)) + place, entry)

    def publish_lists():
        """The lists' tails, their entries in memory before, and in memory after."""
        rocdl.s_waitcnt(0)
        if lane < fx.Int32(8):
            store(LIST_TAILS, lane, lld(fx.Int32(w_list) + lane), words=32)
        rocdl.s_waitcnt(vmcnt=0)

    def room():
        """``spread``: the m-tiles to list before a list is ``LEAD`` entries past GEMM1's claims."""
        y = lane % fx.Int32(8)
        head = sched + fx.Int64(LIST_HEADS * 4)
        n = load(head + fx.Int64(y) * fx.Int64(128)) + fx.Int32(LEAD)
        n = n - lld(fx.Int32(w_list) + y)
        n = (n > fx.Int32(0)).select(n, fx.Int32(0))
        return uniform_i32(_wave_reduce_max_i32(n, lane))

    # rounds over the table until every m-tile is listed: readiness only grows
    slices = (total + fx.Int32(_LANES - 1)) // fx.Int32(_LANES)
    queued = fx.Int32(0)
    while queued < total:
        # this call's chunks of each source that have landed; behind its end signal: every one
        landed = [None] * npes
        for s in range_constexpr(npes):
            if const_expr(s != rank):
                n = load(landed_addr(win, s, arena)) - before[s]
                n = (n > fx.Int32(0)).select(n, fx.Int32(0))
                ended = (load(ends[s]) - call) >= fx.Int32(0)
                landed[s] = ended.select(fx.Int32(1 << 30), n)
        pos, limit = queued, total
        if const_expr(spread):
            if any_hot != fx.Int32(0):
                late = fx.Int32(0)
                for s in range_constexpr(npes):
                    if const_expr(s != rank):
                        run = lld(need_word(s, fx.Int32(epr - 1)))
                        late = (landed[s] < run).select(fx.Int32(1), late)
                if late != fx.Int32(0):
                    limit = queued + room()
        for j in range(fx.Int32(0), slices, fx.Int32(1)):
            t = fx.Int32(j) * fx.Int32(_LANES) + lane
            w = fx.Int32(0)
            if t < total:
                w = lld(t)
            pending = (t < total) & (w < fx.Int32(_LISTED))
            e = w % fx.Int32(65536)
            ready, m, source = fx.Int32(1), t, fx.Int32(0)
            if const_expr(spread):
                if any_hot != fx.Int32(0):
                    at_w = lld(fx.Int32(w_at) + pending.select(t, fx.Int32(0)))
                    m = at_w & fx.Int32((1 << _AT_SOURCE) - 1)
                    source = (at_w >> fx.Int32(_AT_SOURCE)) & fx.Int32(15)
                    chunks = at_w >> fx.Int32(_AT_CHUNKS)
                    for s in range_constexpr(npes):
                        if const_expr(s != rank):
                            of_s = source == fx.Int32(s + 1)
                            if const_expr(s):
                                of_s = of_s | (source == fx.Int32(s + _TWO))
                            wait = of_s & (landed[s] < chunks)
                            # the first of two sources: all of the expert's rows
                            first_of = source == fx.Int32(s + 1 + _TWO)
                            wait = wait | (
                                first_of & (landed[s] < lld(need_word(s, e)))
                            )
                            ready = wait.select(fx.Int32(0), ready)
            waits_all = pending & (source == fx.Int32(0))
            for s in range_constexpr(npes):
                if const_expr(s != rank):
                    if waits_all:
                        need = run_chunks[s] if short_runs else lld(need_word(s, e))
                        ready = (landed[s] >= need).select(ready, fx.Int32(0))
            new = (pending & (ready != fx.Int32(0))).select(fx.Int32(1), fx.Int32(0))
            upto = _wave_inclusive_scan_i32(new, lane)
            n_new = lane_value(upto, 63)
            if const_expr(spread):
                new = (pos + upto <= limit).select(new, fx.Int32(0))
                n_new = (pos + n_new < limit).select(n_new, limit - pos)
            if n_new > fx.Int32(0):
                at = places_in_lists(m, e, w, new)
                if new > fx.Int32(0):
                    lst(t, w + fx.Int32(_LISTED))
                    if has_items(w):
                        list_items(m, e, w, at)
                publish_lists()
                if lane == fx.Int32(0):
                    store(QUEUED, 0, pos + n_new)
            pos = pos + n_new
        if pos == queued:
            rocdl.s_sleep(2)
        queued = pos

    # every layout block has read ``hist`` and released its tables: zero it for the next call; GEMM2's comm role in this
    # workgroup reads the tables with plain loads
    comm_ops.spin_until_ge_i32_agent(
        sched + fx.Int64(LAYOUT_DONE * 4), fx.Int32(workers)
    )
    if const_expr(one_wg):
        comm_ops.fence_system_acquire()
    else:
        comm_ops.fence_agent_acquire()
        for i in range(lane, fx.Int32(cells), fx.Int32(_LANES)):
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(hist) + fx.Int64(fx.Int32(i)) * fx.Int64(4), fx.Int32(0)
            )
        rocdl.s_waitcnt(vmcnt=0)
