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
"""The tile scheduler: one wave of the comm workgroup that lists GEMM1's work items as their rows land.

It builds the table of the call's m-tiles from the layout's counts, watches the sources' ready words, and appends the work
items of every m-tile whose rows have landed to 8 lists, one per XCD: column tile ``n`` of expert ``e`` goes to list
``(e * n_tiles + n) % 8``, so a slice of W1 is read by one XCD. Entries are in memory before the tail that covers them. The
workers claim places of a list with atomics on its head and wait for its tail (``gemm1``).

``sched`` (int32 words): two counters on lines of their own, the lists' heads and tails, the lists, then the places
(``spread``).
"""

from types import SimpleNamespace

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .device import lane_value, row_scan_i32, uniform_i32
from .dispatch import NEED_CHUNKS, NEED_ROWS, chunks_for_rows, landed_addr
from .receive_layout import all_rows, merges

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
def scheduler_phase(*, arena, rank, tile_m, n_tiles, max_tiles, workers, lane, lds, win, sched, sig_base, counted, hist,
                    m_tiles, expert_of, tokens, short_runs, one_wg, entry_kinds, fold_rows, one_xcd, spread, merge):  # fmt: skip
    """The scheduler, as code of one wave (``lane``).

    ``lds``: address of ``lds_words`` words; ``win``: of this rank's window; ``sched``: of its words; ``sig_base``: the
    sources' chunk totals before this call. It starts where the layout has counted the routes in ``hist``: ``counted`` =
    (address, value) of that rendezvous' counter; with ``one_wg`` (the one-workgroup layout) at the layout's first step, from
    its tables (``m_tiles()``, ``expert_of(m)``).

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
    for s in range_constexpr(npes):
        if const_expr(s != rank):
            before[s] = sig_base[fx.Int32(s)]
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
        # this call's chunks of each source that have landed
        landed = [None] * npes
        for s in range_constexpr(npes):
            if const_expr(s != rank):
                landed[s] = load(landed_addr(win, s, arena)) - before[s]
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
