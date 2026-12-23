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
"""The receiver's layout: from the routes every rank staged here to the expert-major tables GEMM1 and GEMM2 read.

An expert's rows are contiguous, ordered by source rank, and padded to a multiple of ``tile_m``. For every row ``r``:
``rowmap[r]``, the window row it reads; ``srcmap[r]``, whose it is (source * max_tok + token | k << 24, and the merge mark);
``wts[r]``, its routing weight. Per m-tile its expert, and per expert the end of its m-tiles.

The routes are counted per cell (local expert, source), in every block's LDS and then in ``hist``; each block takes its share
of a cell with one atomic on ``cursor`` and places its routes there. The order inside a cell is the atomics' (not
defined), or with ``in_order`` the order the rows land in.
"""

from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl

from ._vendor import comm_ops
from ._vendor.tensor_shim import ptr_buf_tensor
from .device import (
    BAR_STRIDE,
    THREADS,
    bar_groups,
    lane_value,
    row_scan_i32,
    tree_barrier,
)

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
