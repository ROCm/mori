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
"""GEMM2's tables, built in LDS by every workgroup from the receive layout's counts:

- :class:`RowTiles`: the row tiles (``BLOCK_M`` rows of one expert, never of two), found by number;
- :class:`Cells`: the rows by (expert, token rank), which give every row its place in the send buffer ``S``: a rank's run
  has the rows in the layout's order. No row carries its place.

An expert's rows are padded to whole m-tiles of ``TILE_M`` rows. The tables have a word an expert; with 65 to 128 experts a
lane holds two, l and 64 + l (``HALVES`` 2)."""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr
from ._vendor.waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .device import lane_value, uniform_i32
from .gemm2_common import (
    DIRECT,
    K_MASK,
    K_SHIFT,
    PE_W,
    REC_W,
    TOK_MASK,
    Part,
    ld_lds_v4,
    st_lds_i32,
)
from .receive_layout import DEFERRED_SHIFT, RETURNED_MASK, all_rows
from .scheduler import hot_expert


class RowTiles(Part):
    """The row-tile table ``E_tab``: rows of ``TAB_W`` words by expert: its first m-tile, its rows with the padding, its row
    tiles, the row tiles up to and with it; ``WIDE``: whether its last row tile is a half item; ``LATE``: the last round's
    row tiles in run order."""

    def open(self):
        self.tab = self.lds("E_tab")

    def _table(self):
        return lds_typed_ptr(self.tab, T.i32)

    def count(self, lane_id):
        """The table's first four rows as this lane holds them (each a value a half), and the row tiles of the call."""
        cf = self.cf
        bm = cf.BLOCK_M
        ends = global_typed_ptr(self.ka.tile_end, T.i32)  # m-tiles, cumulative
        vals, carry = [], fx.Int32(0)
        for h in range(cf.HALVES):
            e = lane_id + fx.Int32(64 * h)
            ok = e < fx.Int32(cf.experts)
            li = ok.select(e, fx.Int32(0))
            end_l = ends[li]
            prev_l = (ok & (e > fx.Int32(0))).select(
                ends[(li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))],
                fx.Int32(0),
            )
            seg_l = ok.select((end_l - prev_l) * fx.Int32(cf.TILE_M), fx.Int32(0))
            tiles_l = (seg_l + fx.Int32(bm - 1)) >> fx.Int32(bm.bit_length() - 1)
            cum_l = _wave_inclusive_scan_i32(tiles_l, lane_id) + carry
            carry = lane_value(cum_l, 63)
            vals.append((prev_l, seg_l, tiles_l, cum_l))
        return list(zip(*vals)), carry

    def to_lds(self, values, lane_id):
        """:meth:`count`'s rows into LDS (every wave writes the same): the item loop keeps no VGPRs for them."""
        p = self._table()
        for r, halves in enumerate(values):
            for h, v in enumerate(halves):
                p[fx.Int32(r * self.cf.TAB_W + 64 * h) + lane_id] = v

    def half_flags(self, values, lane_id):
        """``WIDE``: the fifth row: 1 where the expert's last row tile has no real row in its second half: its m-tiles end
        there, or that half's first row is a padding entry of the source map."""
        cf = self.cf
        for h in range(cf.HALVES):
            prev_l, seg_l, tiles_l = values[0][h], values[1][h], values[2][h]
            e_l = lane_id + fx.Int32(64 * h)
            ok = (e_l < fx.Int32(cf.experts)) & (tiles_l > fx.Int32(0))
            last = ok.select(tiles_l - fx.Int32(1), fx.Int32(0))
            left = seg_l - last * fx.Int32(cf.BLOCK_M)
            probe = ok & (left > fx.Int32(cf.HALF_M))
            row = probe.select(
                prev_l * fx.Int32(cf.TILE_M)
                + last * fx.Int32(cf.BLOCK_M)
                + fx.Int32(cf.HALF_M),
                fx.Int32(0),
            )
            packed = fx.Int32(global_typed_ptr(self.ka.srcmap, T.i32)[row])
            t = packed & fx.Int32(TOK_MASK)
            k = packed.shrui(fx.Int32(K_SHIFT)) & fx.Int32(K_MASK)
            real = (
                (t < fx.Int32(cf.recv_cap))
                & (k < fx.Int32(cf.topk))
                & ((t >> fx.Int32(cf.LOG2_TOK)) < fx.Int32(cf.npes))
            )
            flag = ok.select(
                probe.select(real.select(fx.Int32(0), fx.Int32(1)), fx.Int32(1)),
                fx.Int32(0),
            )
            st_lds_i32(self.tab, fx.Int32(4 * cf.TAB_W + 64 * h) + lane_id, flag)

    def find(self, j, lane_id):
        """Row tile ``j``: (its first row, its expert, its rows up to the end of the expert's m-tiles). LDS and wave ops
        only."""
        row_base, e, left, _ = self._find(j, lane_id)
        return row_base, e, self._rows(left)

    def find_item(self, j, lane_id):
        """``WIDE``: :meth:`find`, and whether the row tile takes the half item: no row, or no real one, in its second
        half."""
        cf = self.cf
        row_base, e, left, at = self._find(j, lane_id)
        rows = self._rows(left)
        half = (rows <= fx.Int32(cf.HALF_M)) | (
            (left <= fx.Int32(cf.BLOCK_M)) & (at(lambda row: row(4)) != fx.Int32(0))
        )
        return row_base, e, rows, half

    def _rows(self, left):
        bm = fx.Int32(self.cf.BLOCK_M)
        return (left > bm).select(bm, (left > fx.Int32(0)).select(left, fx.Int32(0)))

    def _find(self, j, lane_id):
        """(first row, expert, the expert's rows from there on, ``at(f)``: ``f`` of the expert's table words, uniform;
        ``f`` takes a function of the table row)."""
        cf = self.cf
        p = self._table()
        if cf.HALVES == 1:
            words = [
                fx.Int32(p[fx.Int32(r * 64) + lane_id]) for r in range(4 + cf.WIDE)
            ]
            ok = lane_id < fx.Int32(cf.experts)
            before = (ok & (words[3] <= j)).select(lane_id + fx.Int32(1), fx.Int32(0))
        else:
            before = fx.Int32(0)
            for h in range(2):
                e_l = lane_id + fx.Int32(64 * h)
                cum = fx.Int32(p[fx.Int32(3 * 128 + 64 * h) + lane_id])
                before = ((e_l < fx.Int32(cf.experts)) & (cum <= j)).select(
                    e_l + fx.Int32(1), before
                )
        e = uniform_i32(_wave_reduce_max_i32(before, lane_id))
        e = (e < fx.Int32(cf.experts)).select(e, fx.Int32(cf.experts - 1))

        def at(f):
            if cf.HALVES == 1:
                # from the lane that holds the expert
                v = rocdl.ds_bpermute(T.i32, e * fx.Int32(4), f(words.__getitem__))
                return uniform_i32(v)
            return f(lambda r: uniform_i32(p[fx.Int32(r * 128) + e]))

        t_in = j - at(lambda row: row(3) - row(2))
        row_base = at(lambda row: row(0) * fx.Int32(cf.TILE_M))
        row_base = row_base + t_in * fx.Int32(cf.BLOCK_M)
        return row_base, e, at(lambda row: row(1)) - t_in * fx.Int32(cf.BLOCK_M), at

    @comm_ops.traced
    def last_round(self, n_tiles, lane_id, hot):
        """``LATE``: the sixth row: the last ``TQ`` row tiles (one round of tickets) in run order, full items' first, then the
        half items'. ``hot``: :meth:`any_hot`'s, or None."""
        cf = self.cf
        p = self._table()
        qn = (n_tiles < fx.Int32(cf.TQ)).select(n_tiles, fx.Int32(cf.TQ))
        j = n_tiles - qn + lane_id
        if const_expr(cf.SPREAD):
            if hot & (lane_id < qn):
                j = self.placed(j)
        # row tile j's expert: a binary search of the cumulative counts
        lo, hi = fx.Int32(0), fx.Int32(cf.experts)
        for _ in range_constexpr(cf.experts.bit_length()):
            act = lo < hi
            mid = (lo + hi) >> fx.Int32(1)
            c = fx.Int32(p[fx.Int32(3 * cf.TAB_W) + act.select(mid, fx.Int32(0))])
            lo = (act & (c <= j)).select(mid + fx.Int32(1), lo)
            hi = (act & (c > j)).select(mid, hi)
        e = (lo < fx.Int32(cf.experts)).select(lo, fx.Int32(cf.experts - 1))
        seg_e, tiles_e, cum_e, flag_e = [
            fx.Int32(p[fx.Int32(r * cf.TAB_W) + e]) for r in (1, 2, 3, 4)
        ]
        left = seg_e - (tiles_e - fx.Int32(1)) * fx.Int32(cf.BLOCK_M)
        half = (
            (lane_id < qn)
            & (cum_e == j + fx.Int32(1))
            & ((left <= fx.Int32(cf.HALF_M)) | (flag_e != fx.Int32(0)))
        )
        hv = half.select(fx.Int32(1), fx.Int32(0))
        inc = _wave_inclusive_scan_i32(hv, lane_id)
        n_half = lane_value(inc, 63)
        below = inc - hv
        if lane_id < qn:
            at = half.select(qn - n_half + below, lane_id - below)
            p[fx.Int32(5 * cf.TAB_W) + at] = j

    def late(self, q):
        """``LATE``: the row tile at place ``q`` of the last round's order."""
        return fx.Int32(self._table()[fx.Int32(5 * self.cf.TAB_W) + q])

    def any_hot(self, values, total, lane):
        """``SPREAD``: whether this rank has a hot expert in this call, by the tile scheduler's rule; uniform."""
        cf = self.cf
        hot = fx.Int32(0) != fx.Int32(0)
        for h in range(cf.HALVES):
            here = lane + fx.Int32(64 * h) < fx.Int32(cf.experts)
            hot = hot | (here & hot_expert(values[2][h], total, cf.experts))
        return fx.Int64(rocdl.ballot(T.i64, hot)) != fx.Int64(0)

    @comm_ops.traced
    def placed(self, q):
        """``SPREAD``: the row tile at place ``q`` of the scheduler's order, in memory before the first tile is
        published."""
        cf = self.cf
        if const_expr(cf.LISTED):  # an early workgroup can come before it
            n_q = fx.Int32(comm_ops.load_i32_global_system(fx.Int64(cf.LISTED)))
            while n_q == fx.Int32(0):
                rocdl.s_sleep(1)
                n_q = fx.Int32(comm_ops.load_i32_global_system(fx.Int64(cf.LISTED)))
        return fx.Int32(global_typed_ptr(fx.Int64(cf.PLACES), T.i32)[q])

    def expert_at(self, row, lane_id):
        """(the expert whose rows hold row ``row``, its first row), by a ballot over the table; uniform."""
        cf = self.cf
        p = self._table()
        hits, starts = [], []
        for h in range(cf.HALVES):
            e_l = lane_id + fx.Int32(64 * h)
            start = fx.Int32(p[e_l]) * fx.Int32(cf.TILE_M)
            seg = fx.Int32(p[fx.Int32(cf.TAB_W) + e_l])
            hit = (e_l < fx.Int32(cf.experts)) & (start <= row) & (row < start + seg)
            hits.append(fx.Int64(rocdl.ballot(T.i64, hit)))
            starts.append(start)
        first = [fx.Int32(fx.math.ctpop(m - fx.Int64(1))) for m in hits]
        e = first[0]
        if cf.HALVES == 2:
            e = (hits[0] != fx.Int64(0)).select(e, fx.Int32(64) + first[1])
        e = (e < fx.Int32(cf.experts)).select(e, fx.Int32(0))
        if cf.HALVES == 2:
            row0 = uniform_i32(p[e])
            return e, row0 * fx.Int32(cf.TILE_M)
        row0 = fx.Int32(rocdl.ds_bpermute(T.i32, e * fx.Int32(4), starts[0]))
        return e, uniform_i32(row0)

    def m_tile_expert(self, t):
        """(the expert of m-tile ``t``, the expert's first m-tile); per lane."""
        e = last_at_most(self._table(), t, self.cf.experts)
        return e, fx.Int32(self._table()[e])


def last_at_most(p, v, n):
    """The last index below ``n`` whose word in ``p`` (ascending) is at most ``v``; per lane."""
    lo = fx.Int32(0)
    for step in (64, 32, 16, 8, 4, 2, 1):
        if step < n:
            cand = lo + fx.Int32(step)
            ok = cand < fx.Int32(n)
            w = fx.Int32(p[ok.select(cand, fx.Int32(0))])
            lo = (ok & (w <= v)).select(cand, lo)
    return lo


class Cells(Part):
    """The cells' table ``E_cells``, int32 words. Per (expert e, token rank p) a record: p's rows of the experts before e; e's
    rows of the ranks before p; the cell's rows; merging: the cell's first deferred place in ``S``, or -1. Per rank: the
    places of its run inside ``S``, the run's first place, its rows.

    A merging build's row counts hold the rows that return, and from bit ``DEFERRED_SHIFT`` the deferred ones, which lie behind
    them in the layout and behind every run in ``S``."""

    def __init__(self, cf, ka, tiles: RowTiles):
        super().__init__(cf, ka)
        self.tiles = tiles

    def ld(self, word):
        return fx.Int32(lds_typed_ptr(self.lds("E_cells"), T.i32)[word])

    def _st(self, word, v):
        st_lds_i32(self.lds("E_cells"), word, v)

    def _ld4(self, word):
        return ld_lds_v4(self.lds("E_cells"), word * fx.Int32(4))

    def rec(self, e, p):
        """The word of cell (e, p)'s record."""
        return (e * fx.Int32(self.cf.npes) + p) * fx.Int32(REC_W)

    # --- building it ---

    def issue(self):
        """The layout's counts, a rank a wave and an expert a lane, all loads in flight; for :meth:`write`."""
        cf = self.cf
        tid = fx.Int32(fx.thread_idx.x)
        wave = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)
        okp = wave < fx.Int32(cf.npes)
        pe = okp.select(wave, fx.Int32(0))
        counts = global_typed_ptr(self.ka.counts, T.i32)
        ok, cnt, db = [], [], []
        for h in range(cf.HALVES):
            e = lane + fx.Int32(64 * h)
            ok.append(okp & (e < fx.Int32(cf.experts)))
            at = pe * fx.Int32(cf.experts) + (e < fx.Int32(cf.experts)).select(
                e, fx.Int32(0)
            )
            cnt.append(fx.Int32(counts[at]))
            if cf.MERGE:
                db.append(fx.Int32(counts[fx.Int32(cf.DEFB_W) + at]))
        return wave, lane, ok, cnt, db

    @comm_ops.traced
    def write(self, issued):
        """:meth:`issue`'s counts and each rank's prefix over the experts. An LDS barrier before :meth:`prefix`."""
        cf = self.cf
        wave, lane, ok, cnt, db = issued
        tot = fx.Int32(0)
        for h in range_constexpr(cf.HALVES):
            n = ok[h].select(cnt[h], fx.Int32(0))
            ret = n & fx.Int32(RETURNED_MASK) if cf.MERGE else n
            incl = _wave_inclusive_scan_i32(ret, lane) + tot
            tot = lane_value(incl, 63)
            rec = self.rec(lane + fx.Int32(64 * h), wave)
            if ok[h]:
                self._st(rec, incl - ret)
                self._st(rec + fx.Int32(2), n)
                if const_expr(cf.MERGE):
                    self._st(rec + fx.Int32(3), db[h])
        if (wave < fx.Int32(cf.npes)) & (lane == fx.Int32(0)):
            self._st(self._run_at(wave) + fx.Int32(2), tot)

    @comm_ops.traced
    def prefix(self):
        """The prefixes over the ranks: an expert's cells, the runs in ``S``. An LDS barrier after it."""
        cf = self.cf
        tid = fx.Int32(fx.thread_idx.x)
        if tid < fx.Int32(cf.experts):
            rows = fx.Int32(0)
            for q in range_constexpr(cf.npes):
                rec = self.rec(tid, fx.Int32(q))
                n = all_rows(self.ld(rec + fx.Int32(2)), bool(cf.MERGE))
                self._st(rec + fx.Int32(1), rows)
                rows = rows + n
        if tid == fx.Int32(cf.TAB_W):
            start = fx.Int32(0)
            for q in range_constexpr(cf.npes):
                at = self._run_at(fx.Int32(q))
                n = self.ld(at + fx.Int32(2))
                room = fx.Int32(cf.layout.send_rows) - start
                room = (room > fx.Int32(0)).select(room, fx.Int32(0))
                self._st(at, (n < room).select(n, room))
                self._st(at + fx.Int32(1), start)
                start = start + n

    # --- reading it ---

    def place_of(self, packed, row, in_tile, row_base, lane_id):
        """The place in ``S`` of row ``row`` (``in_tile``: it is one; srcmap word ``packed``) of the row tile at
        ``row_base``: ``DIRECT`` past the end of ``S``, -1 for a padding row; and 1 for a real row outside its cell,
        which the layout rules out."""
        cf = self.cf
        e, row0 = self.tiles.expert_at(row_base, lane_id)
        t = packed & fx.Int32(TOK_MASK)
        k = packed.shrui(fx.Int32(K_SHIFT)) & fx.Int32(K_MASK)
        pe = t >> fx.Int32(cf.LOG2_TOK)
        real = (
            in_tile
            & (t < fx.Int32(cf.recv_cap))
            & (k < fx.Int32(cf.topk))
            & (pe < fx.Int32(cf.npes))
        )
        pe = real.select(pe, fx.Int32(0))
        rec = self._ld4(self.rec(e, pe))
        fit, start, _ = self.run(pe)
        before, others, n = fx.Int32(rec[0]), fx.Int32(rec[1]), fx.Int32(rec[2])
        off = row - row0 - others
        inside = real & (off >= fx.Int32(0)) & (off < all_rows(n, bool(cf.MERGE)))
        place = before + off
        out = (inside & (place < fit)).select(
            start + place, inside.select(fx.Int32(DIRECT), fx.Int32(-1))
        )
        if cf.MERGE:
            n_ret = n & fx.Int32(RETURNED_MASK)
            db = fx.Int32(rec[3])
            staged = db + (off - n_ret) * fx.Int32(cf.MRG_PLACES)
            out = (inside & (off >= n_ret)).select(
                (db >= fx.Int32(0)).select(staged, fx.Int32(DIRECT)), out
            )
        bad = real.select(inside.select(fx.Int32(0), fx.Int32(1)), fx.Int32(0))
        return out, bad

    def _run_at(self, p):
        """The word of rank ``p``'s run."""
        return fx.Int32(self.cf.PE_AT) + p * fx.Int32(PE_W)

    def run(self, p):
        """Rank ``p``'s run: (its places inside ``S``, its first place, its rows)."""
        v = self._ld4(self._run_at(p))
        return fx.Int32(v[0]), fx.Int32(v[1]), fx.Int32(v[2])

    def rows_before(self, t, p, total_tiles, run):
        """The rows of ``p``'s run (``run``) in the m-tiles before ``t``, inside ``S``; per lane."""
        cf = self.cf
        fit, _, n_run = run
        e, first = self.tiles.m_tile_expert(t)
        rec = self._ld4(self.rec(e, p))
        before, others, n = fx.Int32(rec[0]), fx.Int32(rec[1]), fx.Int32(rec[2])
        if cf.MERGE:
            n = n & fx.Int32(RETURNED_MASK)
        # of the cell's rows, those in the expert's m-tiles before t
        own = (t - first) * fx.Int32(cf.TILE_M) - others
        own = (own > fx.Int32(0)).select(own, fx.Int32(0))
        at = before + (own < n).select(own, n)
        at = (t >= total_tiles).select(n_run, at)
        return (at < fit).select(at, fit)

    def first_places(self, p, lane, at):
        """Each expert's first place in ``p``'s run, into LDS at ``at``, for :meth:`row_of`."""
        cf = self.cf
        for h in range(cf.HALVES):
            e = lane + fx.Int32(64 * h)
            ok = e < fx.Int32(cf.experts)
            before = self.ld(self.rec(ok.select(e, fx.Int32(0)), p))
            st_lds_i32(at, e, ok.select(before, fx.Int32(0x7FFFFFFF)))

    def row_of(self, place, p, first_places):
        """The row at ``place`` of ``p``'s run, the inverse of :meth:`place_of`; per lane."""
        cf = self.cf
        e = last_at_most(lds_typed_ptr(first_places, T.i32), place, cf.experts)
        row0 = fx.Int32(self.tiles._table()[e]) * fx.Int32(cf.TILE_M)
        rec = self._ld4(self.rec(e, p))
        return row0 + fx.Int32(rec[1]) + place - fx.Int32(rec[0])

    def chunk_holds(self, u, p, total_tiles):
        """1 where chunk ``u`` holds any row of ``p``'s tokens, merged and directly stored ones included; per lane."""
        cf = self.cf
        some = fx.Int32(0)
        for i in range(cf.CHUNK_TILES):
            t = u * fx.Int32(cf.CHUNK_TILES) + fx.Int32(i)
            ok = t < total_tiles
            t = ok.select(t, fx.Int32(0))
            e, first = self.tiles.m_tile_expert(t)
            rec = self._ld4(self.rec(e, p))
            others, n = fx.Int32(rec[1]), all_rows(fx.Int32(rec[2]), bool(cf.MERGE))
            r0 = (t - first) * fx.Int32(cf.TILE_M)
            r1 = r0 + fx.Int32(cf.TILE_M)
            holds = (r0 < others + n) & (r1 > others) & (n > fx.Int32(0))
            some = (ok & holds).select(fx.Int32(1), some)
        return some

    @comm_ops.traced
    def count_overflow(self, tid):
        """The rows that are stored straight into their token rank's ``comb_inp``, added to the statistics: past the end of
        ``S``, and the deferred rows of cells that are not staged."""
        cf, stats = self.cf, self.ka.stats
        if tid == fx.Int32(0):
            over = fx.Int32(0)
            for q in range_constexpr(cf.npes):
                fit, _, n = self.run(fx.Int32(q))
                d = n - fit
                over = over + (d > fx.Int32(0)).select(d, fx.Int32(0))
            if over > fx.Int32(0):
                comm_ops.atomic_add_agent(fx.Int64(stats), over)
        if const_expr(cf.MERGE):
            if tid < fx.Int32(cf.experts):
                over_d = fx.Int32(0)
                for q in range_constexpr(cf.npes):
                    rec = self.rec(tid, fx.Int32(q))
                    n_d = self.ld(rec + fx.Int32(2)).shrui(fx.Int32(DEFERRED_SHIFT))
                    over_d = over_d + (self.ld(rec + fx.Int32(3)) < fx.Int32(0)).select(
                        n_d, fx.Int32(0)
                    )
                if over_d > fx.Int32(0):
                    comm_ops.atomic_add_agent(fx.Int64(stats), over_d)

    def deferred_of(self, p, lane):
        """``MERGE``: the deferred rows of ``p``'s tokens on this rank, uniform."""
        cf = self.cf
        n = fx.Int32(0)
        for h in range(cf.HALVES):
            e = lane + fx.Int32(64 * h)
            ok = e < fx.Int32(cf.experts)
            v = self.ld(fx.Int32(2) + self.rec(ok.select(e, fx.Int32(0)), p))
            n = n + ok.select(v.shrui(fx.Int32(DEFERRED_SHIFT)), fx.Int32(0))
        return lane_value(_wave_inclusive_scan_i32(n, lane), 63)
