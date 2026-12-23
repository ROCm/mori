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
"""GEMM2's epilogue in the builds that merge return rows: a token's rows to one other rank leave as fewer rows.

The token's rank marks each route in its srcmap word (bits 28-31): n in 1..J: the final row of n deferred rows, 8 + j:
deferred row j. A deferred row goes to its staged place in ``S`` behind every run (its cell's deferred base; where the cell
is not staged, it goes alone); the final row gets ``f32(own) + f32(deferred 0) + ...``, rounded again, and only it returns.
The layout's link table names a token's deferred rows: (row of ``S``, m-tile).

An item stores its other rows first, waiting for nothing. One with final rows needs the MEMBER or POST bit of each deferred
row's item (the same columns); before it waits for one it sets its own MEMBER bit. It adds the rows and sets its POST bit,
which is what the comm workgroup waits for. A chunk's completion slot holds the two i64 masks, bit = m-tile in the chunk *
items a row tile + column block. Every item claims its next ticket after any wait, so no claimed ticket waits behind a
waiting item.

The receiver's early combine waits for every slot of a token: a deferred row's slot gets ``INV_MERGED``.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.buffer_ops import buffer_load
from ._vendor.mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ._vendor.mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr
from .combine import INV_MERGED
from .device import FROM_MEMORY, dpp_mov, opaque_i32, quad_max, uniform_i32
from .gemm2_common import (
    CDONE_STRIDE,
    MARK_SHIFT,
    TOK_MASK,
    ld_lds_v4,
    lds_barrier,
    load_or2,
    spin_bit2_from,
    st_lds_i32,
    st_lds_v4,
)
from .gemm2_epilogue import Epilogue, e8m0_of, maxnum, pack_fp8, store_at

#: a chunk's completion slot: the i64 of the items whose rows are in ``S``, of the finished ones
MEMBER, POST = 0, 1
#: two bf16 -0.0, the identity of the sum, as an i32
_NEG0_BF16X2 = -0x7FFF8000


class _MergingEpilogue(Epilogue):
    """What both row formats share. ``r.late``: when the item claims its next ticket: 1 here, 2 behind its wait for other
    items' rows (bf16: with final rows; fp8: with grouped ones), 0 already done."""

    def _links(self, packed):
        """(the token's first entry, the table's pointer): entry ``* 2`` holds a row of ``S``, ``* 2 + 1`` its m-tile."""
        first = (packed & fx.Int32(TOK_MASK)) * fx.Int32(self.cf.MERGE)
        at = fx.Int64(self.ka.counts) + fx.Int64(self.cf.LINK_W * 4)
        return first, global_typed_ptr(at, T.i32)

    @staticmethod
    def _rank_in(mask, lane):
        """The lanes set in ``mask`` below this one."""
        below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
        return fx.Int32(fx.math.ctpop(mask & below))

    def _wave_counts(self, first_word, wave):
        """Of the waves' counts from ``E_fcnt`` word ``first_word``: (their sum below ``wave``, their sum)."""
        cnt = lds_typed_ptr(self.lds("E_fcnt"), T.i32)
        below, total = fx.Int32(0), fx.Int32(0)
        for w in range(self.cf.BLOCK_M // 64):
            c = fx.Int32(cnt[fx.Int32(first_word + w)])
            below = below + (fx.Int32(w) < wave).select(c, fx.Int32(0))
            total = total + c
        return below, total

    def _mark_merged(self, packed):
        """``INV_MERGED`` in the slot of a deferred row at its token's rank."""
        import mori.cco.device.flydsl as cco

        pe, slot = self.owner_slot(packed)
        inv = cco.Window(self.ka.win).lsa_ptr(pe, self.cf.layout.off_inv)
        comm_ops.store_i32_global_system_monotonic(
            fx.Int64(inv) + fx.Int64(slot) * fx.Int64(4), fx.Int32(INV_MERGED)
        )

    def _bit(self, m_tile, block_n):
        """The item's bit in the slot of ``m_tile``'s chunk."""
        in_chunk = m_tile % fx.Int32(self.cf.CHUNK_TILES)
        return in_chunk * self.ka.n_blocks + block_n

    @comm_ops.traced
    def set_bits(self, item, word):
        """Thread 0: the item's bit for each of its m-tiles in mask ``word`` (``MEMBER``, ``POST``)."""
        cf = self.cf
        if fx.thread_idx.x == fx.Int32(0):
            tile0 = item.row_base // fx.Int32(cf.TILE_M)
            n = item.n_rows // fx.Int32(cf.TILE_M)
            for i in range_constexpr(cf.BLOCK_M // cf.TILE_M):
                if fx.Int32(i) < n:
                    t = tile0 + fx.Int32(i)
                    comm_ops.atomic_add_agent(
                        self.chunk_at(t) + fx.Int64(word) * fx.Int64(8),
                        fx.Int64(1) << fx.Int64(self._bit(t, item.block_n)),
                    )

    def _retired(self, r, ticket, late):
        """Every wave's stores have retired; a ticket claimed at ``late`` into LDS."""
        rocdl.s_waitcnt(vmcnt=0)
        self.tickets.keep(ticket, r.late, late)
        fx.barrier()

    def _look(self, item, n_fin):
        """Thread q < ``n_fin``: final row q's members: (needed, slot address, bit, a first reading of its bits) of each."""
        cf = self.cf
        tid = opaque_i32(fx.thread_idx.x)
        ok = tid < n_fin
        fin_p = lds_typed_ptr(self.lds("E_fin"), T.i32)
        row = ok.select(fx.Int32(fin_p[ok.select(tid, fx.Int32(0))]), fx.Int32(0))
        need, addr, bit, cur = [], [], [], []
        for j in range(cf.MERGE):
            at = fx.Int32(j * cf.BLOCK_M) + row
            staged = fx.Int32(lds_typed_ptr(self.lds("E_lnk"), T.i32)[at])
            need.append(ok & (staged != fx.Int32(cf.send_end)))
            slot = fx.Int32(lds_typed_ptr(self.lds("E_lkt"), T.i32)[at])
            slot = need[j].select(slot, fx.Int32(0))
            addr.append(
                fx.Int64(self.ka.cdone) + fx.Int64(slot & fx.Int32(-(CDONE_STRIDE * 4)))
            )
            bit.append((slot & fx.Int32(CDONE_STRIDE * 4 - 1)) + item.block_n)
            cur.append(load_or2(addr[j]))
        return need, addr, bit, cur

    def _load_members(self, item, r, q0, n_fin):
        """The deferred rows of final rows q0 .. from their staged places, 16 bytes a lane (a wave takes a row a step), a
        missing one zeros; and each step's tile row (-1: none)."""
        cf = self.cf
        tid = opaque_i32(fx.thread_idx.x)
        fin_p = lds_typed_ptr(self.lds("E_fin"), T.i32)
        lnk_p = lds_typed_ptr(self.lds("E_lnk"), T.i32)
        sub = tid // fx.Int32(cf.MRG_LANES)
        col_b = item.block_n * fx.Int32(2 * cf.BLOCK_N) + (
            tid % fx.Int32(cf.MRG_LANES)
        ) * fx.Int32(16)
        steps = range(cf.MRG_STEPS)
        oks = [q0 + fx.Int32(s * cf.MRG_ROWS) + sub < n_fin for s in steps]
        rows, places, members = [], [], []
        for s in steps:
            q = q0 + fx.Int32(s * cf.MRG_ROWS) + sub
            row = fx.Int32(fin_p[oks[s].select(q, fx.Int32(0))])
            rows.append(oks[s].select(row, fx.Int32(-1)))
        for s in steps:
            at = oks[s].select(rows[s], fx.Int32(0))
            for j in range(cf.MERGE):
                places.append(fx.Int32(lnk_p[fx.Int32(j * cf.BLOCK_M) + at]))
        for s in steps:
            for j in range(cf.MERGE):
                at = oks[s].select(
                    places[s * cf.MERGE + j] + col_b, fx.Int32(cf.send_end)
                )
                members.append(_load_v4(r.send, at.shrui(fx.Int32(2))))
        return members, rows


class MergeBf16Epilogue(_MergingEpilogue):
    """bf16 return rows. A row marked as final is held: its own copy waits in LDS, over the K loop's buffers (2 BLOCK_N bytes a
    row), and it is stored once, with its deferred rows added. ``E_lnk``: per tile row the byte offset in ``S`` of its deferred
    row j (``send_end``: none); ``E_lkt``: that row's completion slot (byte offset) + bit without the column block;
    ``E_fin``: the held rows, ``r.n_held`` of them; ``E_fcnt``: them by wave, then word 4: 1 = the item has to wait.
    """

    @comm_ops.traced
    def mark_rows(self, r):
        cf = self.cf
        r.held = self._holds(r.packed, r.place) & r.in_tile
        n = r.held.select(r.packed.shrui(fx.Int32(MARK_SHIFT)), fx.Int32(0))
        first, links = self._links(r.packed)
        r.links = []
        for j in range_constexpr(cf.MERGE):
            has = fx.Int32(j) < n
            at = has.select(first + fx.Int32(j), fx.Int32(0)) * fx.Int32(2)
            row, tile = fx.Int32(links[at]), fx.Int32(links[at + fx.Int32(1)])
            r.links.append((has, row, tile))
        mask = fx.Int64(rocdl.ballot(T.i64, r.held))
        r.held_at = self._rank_in(mask, r.lane)
        if (r.lane == fx.Int32(0)) & (r.tid < fx.Int32(cf.BLOCK_M)):
            st_lds_i32(self.lds("E_fcnt"), r.wave, fx.Int32(fx.math.ctpop(mask)))
        if r.tid == fx.Int32(0):
            st_lds_i32(self.lds("E_fcnt"), fx.Int32(4), fx.Int32(0))

    @staticmethod
    def _holds(packed, place):
        mark = packed.shrui(fx.Int32(MARK_SHIFT))
        return (mark >= fx.Int32(1)) & (mark <= fx.Int32(7)) & (place >= fx.Int32(0))

    @comm_ops.traced
    def claim(self, item, r):
        cf = self.cf
        if const_expr(cf.PROG_ROWS):
            # (behind the guard: the token's rank has read the last call's inv)
            deferred = r.in_tile & (r.packed < fx.Int32(0)) & (r.place >= fx.Int32(0))
            if (item.block_n == fx.Int32(0)) & deferred:
                self._mark_merged(r.packed)
        below, r.n_held = self._wave_counts(0, r.wave)
        if r.held:
            st_lds_i32(self.lds("E_fin"), below + r.held_at, r.row)
        r.late = (r.n_held > fx.Int32(0)).select(fx.Int32(2), fx.Int32(1))
        r.ticket = self.tickets.next(r.late, 1)

    def _is_held(self, row, place):
        packed = lds_typed_ptr(self.lds("E_src"), T.i32)[row]
        return self._holds(fx.Int32(packed), place)

    def stored_now(self, row, place):
        return (place >= fx.Int32(0)) & ~self._is_held(row, place)

    @comm_ops.traced
    def keep_own(self, row, place, chunks):
        if self._is_held(row, place):
            for v, at in chunks:
                own = row * fx.Int32(2 * self.cf.BLOCK_N) + at
                st_lds_v4(self.lds("A_lds_cur_0"), own, v)

    @comm_ops.traced
    def after_first_half(self, item, r):
        """The links have loaded under the first half: a first look at the members' bits, under the second one."""
        cf = self.cf
        if r.tid < fx.Int32(cf.BLOCK_M):
            for j in range_constexpr(cf.MERGE):
                has, row, tile = r.links[j]
                at = fx.Int32(j * cf.BLOCK_M) + r.row
                has = has & (row >= fx.Int32(0))
                row = has.select(row * fx.Int32(cf.row_bytes), fx.Int32(cf.send_end))
                st_lds_i32(self.lds("E_lnk"), at, row)
                slot = tile // fx.Int32(cf.CHUNK_TILES) * fx.Int32(CDONE_STRIDE * 4)
                st_lds_i32(
                    self.lds("E_lkt"),
                    at,
                    slot + tile % fx.Int32(cf.CHUNK_TILES) * self.ka.n_blocks,
                )
        lds_barrier()
        r.look = self._look(item, r.n_held)

    @comm_ops.traced
    def store_and_publish(self, item, r):
        cf = self.cf
        self.store_halves(item, r)
        need, at, bit, cur = r.look
        missing = fx.Int32(0) != fx.Int32(0)
        for j in range_constexpr(cf.MERGE):
            here = (cur[j] >> fx.Int64(bit[j])) & fx.Int64(1)
            missing = missing | (need[j] & (here == fx.Int64(0)))
        if missing:
            st_lds_i32(self.lds("E_fcnt"), fx.Int32(4), fx.Int32(1))
        lds_barrier()
        waits = lds_typed_ptr(self.lds("E_fcnt"), T.i32)[fx.Int32(4)]
        waits = uniform_i32(waits)
        if waits != fx.Int32(0):
            # MEMBER before the wait, so no two items wait for each other
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            self.set_bits(item, fx.Int32(MEMBER))
            for j in range_constexpr(cf.MERGE):
                if need[j]:
                    spin_bit2_from(at[j], cur[j], bit[j])
            fx.barrier()
        ticket = self.tickets.next(r.late, 2)
        q0 = fx.Int32(0)
        while q0 < r.n_held:
            members, rows = self._load_members(item, r, q0, r.n_held)
            self._sum(item, r, members, rows)
            q0 = q0 + fx.Int32(cf.MRG_STEPS * cf.MRG_ROWS)
        rocdl.s_waitcnt(vmcnt=0)
        self.tickets.keep(r.ticket, r.late, 1)
        self.tickets.keep(ticket, r.late, 2)
        fx.barrier()
        self.set_bits(item, fx.Int32(POST))

    def _sum(self, item, r, members, rows):
        """The held rows ``rows``: own copy + ``members`` in expert order (a missing one adds -0.0), rounded again, to their
        places."""
        cf = self.cf
        place_p = lds_typed_ptr(self.lds("E_place"), T.i32)
        lnk_p = lds_typed_ptr(self.lds("E_lnk"), T.i32)
        c = opaque_i32(fx.thread_idx.x) % fx.Int32(cf.MRG_LANES) * fx.Int32(16)
        col_b = item.block_n * fx.Int32(2 * cf.BLOCK_N) + c
        for s in range(cf.MRG_STEPS):
            ok = rows[s] >= fx.Int32(0)
            row = ok.select(rows[s], fx.Int32(0))
            own = ld_lds_v4(self.lds("A_lds_cur_0"), row * fx.Int32(2 * cf.BLOCK_N) + c)
            acc = own.bitcast(fx.BFloat16).to(fx.Float32)
            for j in range(cf.MERGE):
                v = members[s * cf.MERGE + j]
                has = fx.Int32(lnk_p[fx.Int32(j * cf.BLOCK_M) + row]) != fx.Int32(
                    cf.send_end
                )
                v = Vec.from_elements(
                    [
                        has.select(fx.Int32(v[i]), fx.Int32(_NEG0_BF16X2))
                        for i in range(4)
                    ],
                    fx.Int32,
                )
                acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
            at = fx.Int32(place_p[row]) * fx.Int32(cf.row_bytes) + col_b
            store_at(
                r.send,
                acc.to(fx.BFloat16).bitcast(fx.Int32),
                ok.select(at, fx.Int32(cf.send_end)),
            )


class MergeFp8Epilogue(_MergingEpilogue):
    """fp8 return rows. A final row with members is ``fp8_1x32(f32(bf16(own)) + f32(bf16(deferred 0)) + ...)``; every other
    row takes the plain fp8 path. A deferred row leaves as bf16 only, in two places of ``S``, from their first
    ``MRG_ALIGN``-byte line on; a final row's own bf16 copy stays in LDS, over the K loop's buffers.

    Grouped rows are the deferred and the possibly final ones (a mark: whether its members are staged is known from the
    links only). ``E_dst``: a row's returned place, a byte offset; ``E_sto``: a deferred row's staged one, -2: possibly
    final, -1: neither; ``E_lnk``: per tile row the staged byte offset of its deferred row j (``send_end``: none);
    ``E_lkt``: that row's completion slot (byte offset) + bit without the column block; ``E_fin``: the final rows;
    ``E_fcnt``: the grouped rows by wave, then from word 4 the final ones."""

    def _staged(self, place):
        align = self.cf.MRG_ALIGN
        return (place * fx.Int32(self.cf.row_bytes) + fx.Int32(align - 1)) & fx.Int32(
            -align
        )

    @comm_ops.traced
    def mark_rows(self, r):
        cf = self.cf
        r.mark = r.packed.shrui(fx.Int32(MARK_SHIFT))
        r.deferred = r.in_tile & (r.mark >= fx.Int32(8)) & (r.place >= fx.Int32(0))
        r.maybe_final = r.in_tile & (r.mark >= fx.Int32(1)) & (r.mark <= fx.Int32(7))
        mask = fx.Int64(rocdl.ballot(T.i64, r.deferred | r.maybe_final))
        # (outside the if: a method call on a field of ``r`` in there would make FlyDSL carry a copy of ``r`` out of it)
        staged = r.maybe_final.select(fx.Int32(-2), fx.Int32(-1))
        staged = r.deferred.select(self._staged(r.place), staged)
        if r.tid < fx.Int32(cf.BLOCK_M):
            st_lds_i32(self.lds("E_dst"), r.row, r.place * fx.Int32(cf.row_bytes))
            st_lds_i32(self.lds("E_sto"), r.row, staged)
            if r.lane == fx.Int32(0):
                st_lds_i32(self.lds("E_fcnt"), r.wave, fx.Int32(fx.math.ctpop(mask)))
        r.place = r.deferred.select(fx.Int32(-1), r.place)

    def claim(self, item, r):
        _, r.n_grouped = self._wave_counts(0, r.wave)
        r.late = (r.n_grouped > fx.Int32(0)).select(fx.Int32(2), item.late)
        r.ticket = self.tickets.next(r.late, 1)

    @comm_ops.traced
    def store_and_publish(self, item, r):
        if r.n_grouped > fx.Int32(0):
            self._grouped(item, r)
        else:
            self.store_halves(item, r)
            self._retired(r, r.ticket, 1)
            self.set_bits(item, fx.Int32(POST))

    @comm_ops.traced
    def _grouped(self, item, r):
        """The epilogue of an item with grouped rows, each wait under other work: the bf16 copies while the links load, the
        first half's quant, MEMBER, a first look at the members' bits, the first half's stores, the wait, the members'
        loads, the second half, the final rows' sums, POST."""
        cf = self.cf
        half_item = item.frags[1] is None
        first, links = self._links(r.packed)
        n_m = r.maybe_final.select(r.mark, fx.Int32(0))
        l_row, l_tile = [], []
        for j in range_constexpr(cf.MERGE):
            at = (fx.Int32(j) < n_m).select(first + fx.Int32(j), fx.Int32(0))
            at = at * fx.Int32(2)
            l_row.append(fx.Int32(links[at]))
            l_tile.append(fx.Int32(links[at + fx.Int32(1)]))
        self._bf16_copies(item, r, 0, to_s=True, to_lds=True)
        if const_expr(not half_item):
            self._bf16_copies(item, r, 1, to_s=True, to_lds=False)
        has = [
            (fx.Int32(j) < n_m) & (l_row[j] >= fx.Int32(0))
            for j in range_constexpr(cf.MERGE)
        ]
        fin = has[0]
        for j in range_constexpr(1, cf.MERGE):
            fin = fin | has[j]
        mask = fx.Int64(rocdl.ballot(T.i64, fin))
        fin_at = self._rank_in(mask, r.lane)
        if r.tid < fx.Int32(cf.BLOCK_M):
            if r.lane == fx.Int32(0):
                # (words of their own: another wave may still read the grouped rows' counts)
                st_lds_i32(
                    self.lds("E_fcnt"),
                    r.wave + fx.Int32(4),
                    fx.Int32(fx.math.ctpop(mask)),
                )
            for j in range_constexpr(cf.MERGE):
                at = fx.Int32(j * cf.BLOCK_M) + r.row
                st_lds_i32(
                    self.lds("E_lnk"),
                    at,
                    has[j].select(self._staged(l_row[j]), fx.Int32(cf.send_end)),
                )
                slot = l_tile[j] // fx.Int32(cf.CHUNK_TILES)
                st_lds_i32(
                    self.lds("E_lkt"),
                    at,
                    slot * fx.Int32(CDONE_STRIDE * 4)
                    + l_tile[j] % fx.Int32(cf.CHUNK_TILES) * self.ka.n_blocks,
                )
            if fin:
                st_lds_i32(self.lds("E_place"), r.row, fx.Int32(-1))
        lds_barrier()
        below, n_fin = self._wave_counts(4, r.wave)
        if fin:
            st_lds_i32(self.lds("E_fin"), below + fin_at, r.row)
        self.quant_fp8(item, r, 0)
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        self.set_bits(item, fx.Int32(MEMBER))
        if const_expr(cf.PROG_ROWS):
            if r.deferred & (item.block_n == fx.Int32(0)):
                self._mark_merged(r.packed)
        need, at, bit, cur = self._look(item, n_fin)
        self.copy_fp8(item, r, 0)
        for j in range_constexpr(cf.MERGE):
            if need[j]:
                spin_bit2_from(at[j], cur[j], bit[j])
        lds_barrier()
        ticket = self.tickets.next(r.late, 2)
        members, rows = self._load_members(item, r, fx.Int32(0), n_fin)
        if const_expr(not half_item):
            self.quant_fp8(item, r, 1)
            lds_barrier()
            self.copy_fp8(item, r, 1)
            lds_barrier()  # the stage is read: the second half's own copies go over it
            self._bf16_copies(item, r, 1, to_s=False, to_lds=True)
        lds_barrier()
        if n_fin > fx.Int32(0):
            self._sum(item, r, members, rows)
            q0 = fx.Int32(cf.MRG_STEPS * cf.MRG_ROWS)
            while q0 < n_fin:
                members_q, rows_q = self._load_members(item, r, q0, n_fin)
                self._sum(item, r, members_q, rows_q)
                q0 = q0 + fx.Int32(cf.MRG_STEPS * cf.MRG_ROWS)
        self._retired(r, ticket, 2)
        self.set_bits(item, fx.Int32(POST))

    @comm_ops.traced
    def _bf16_copies(self, item, r, h, to_s, to_lds):
        """Half ``h``'s grouped rows as ``bf16(f32(acc) * f32(weight))``, 16 bytes a lane and column pair: a deferred row to
        its staged place in ``S`` (``to_s``), a possibly final one to LDS (``to_lds``: 2 BLOCK_N bytes a row). Unit u of a
        row = (N-half, wave, column pair, lane // 16): columns 16 j + 4 (u % 4) + 0..3, j = 0, 1, of its 32-column group
        u // 4."""
        cf = self.cf
        frags = item.frags[h]
        wt_p = lds_typed_ptr(self.lds("E_wts"), T.f32)
        sto_p = lds_typed_ptr(self.lds("E_sto"), T.i32)
        own_lds = self.lds("A_lds_cur_0")
        u_l = r.wave_n * fx.Int32(2 * cf.N_TILES_B) + r.lane // fx.Int32(16)
        r_l = r.wave_m * fx.Int32(cf.N_TILES_A * 16) + r.lane % fx.Int32(16)
        rows = [
            fx.Int32(h * cf.HALF_M + ti * 16) + r_l
            for ti in range_constexpr(cf.N_TILES_A)
        ]
        ws, sts = [], []
        for row in rows:
            ws.append(fx.Float32(wt_p[row]))
            sts.append(fx.Int32(sto_p[row]))
        for ti in range_constexpr(cf.N_TILES_A):
            row, w, st = rows[ti], ws[ti], sts[ti]
            units = []
            for n in range_constexpr(2):
                for jp in range_constexpr(cf.N_TILES_B // 2):
                    v0 = Vec(frags[n][cf.acc(ti, 2 * jp)])
                    v1 = Vec(frags[n][cf.acc(ti, 2 * jp + 1)])
                    v8 = Vec.from_elements(
                        [v[k] * w for v in (v0, v1) for k in range_constexpr(4)],
                        fx.Float32,
                    )
                    at = 16 * (n * (cf.BLOCK_N // 16) + jp * 4)
                    units.append((at, v8.to(fx.BFloat16).bitcast(fx.Int32)))
            if const_expr(to_s):
                if st >= fx.Int32(0):
                    base = (
                        st
                        + item.block_n * fx.Int32(2 * cf.BLOCK_N)
                        + u_l * fx.Int32(16)
                    )
                    for k in range_constexpr(len(units)):
                        store_at(r.send, units[k][1], base + fx.Int32(units[k][0]))
            if const_expr(to_lds):
                if st == fx.Int32(-2):
                    base = row * fx.Int32(2 * cf.BLOCK_N) + u_l * fx.Int32(16)
                    for k in range_constexpr(len(units)):
                        st_lds_v4(own_lds, base + fx.Int32(units[k][0]), units[k][1])

    @comm_ops.traced
    def _sum(self, item, r, members, rows):
        """The final rows ``rows``: own bf16 copy + ``members`` in expert order, quantised to fp8 1x32, to their returned
        places."""
        cf = self.cf
        tid = opaque_i32(fx.thread_idx.x)
        dst_p = lds_typed_ptr(self.lds("E_dst"), T.i32)
        own_lds = self.lds("A_lds_cur_0")
        c = tid % fx.Int32(cf.MRG_LANES)
        col_b = item.block_n * fx.Int32(cf.BLOCK_N) + c * fx.Int32(8)
        scale_b = fx.Int32(cf.N) + item.block_n * fx.Int32(cf.SCALES) + c // fx.Int32(4)
        lead = (c % fx.Int32(4)) == fx.Int32(0)
        hi = (c % fx.Int32(4)) >= fx.Int32(2)
        own, bases = [], []
        for s in range_constexpr(cf.MRG_STEPS):
            at = (rows[s] >= fx.Int32(0)).select(rows[s], fx.Int32(0))
            bases.append(fx.Int32(dst_p[at]))
            at = at * fx.Int32(2 * cf.BLOCK_N) + c * fx.Int32(16)
            own.append(ld_lds_v4(own_lds, at))
        for s in range_constexpr(cf.MRG_STEPS):
            if rows[s] >= fx.Int32(0):
                base = bases[s]
                acc = own[s].bitcast(fx.BFloat16).to(fx.Float32)
                for j in range_constexpr(cf.MERGE):
                    v = members[s * cf.MERGE + j]
                    acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
                # the group: 8 values a lane, four lanes
                a = fabs_f32(acc[0])
                for k in range_constexpr(1, 8):
                    a = maxnum(a, fabs_f32(acc[k]))
                a = quad_max(a)
                e8m0 = e8m0_of(a)
                scale = (e8m0 << 23).bitcast(fx.Float32)
                dw = [
                    pack_fp8([acc[4 * i + k] for k in range(4)], scale)
                    for i in range_constexpr(2)
                ]
                # lane u % 4 has dwords u % 4 and 4 + u % 4 of the group's eight; it stores 2 (u % 4) and the next
                d0 = hi.select(dpp_mov(dw[1], 0x88), dpp_mov(dw[0], 0x88))
                d1 = hi.select(dpp_mov(dw[1], 0xDD), dpp_mov(dw[0], 0xDD))
                store_at(r.send, Vec.from_elements([d0, d1], fx.Int32), base + col_b)
                store_at(
                    r.send,
                    e8m0.to(fx.Int8),
                    lead.select(base + scale_b, fx.Int32(cf.send_end)),
                )


def _load_v4(rsrc, at):
    """16 bytes of ``S`` at dword ``at``, from memory: no acquire follows the wait for a member."""
    v = buffer_load(rsrc, at, vec_width=4, dtype=T.i32, cache_modifier=FROM_MEMORY)
    return Vec(v)
