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
"""GEMM2 of the big path, a phase of its kernel (``fused``): ``rows = act @ w2[expert].T``, weighted, rounded and sent back.

One workgroup per CU. Workgroup 0 sends (``gemm2_return``); the others take items by ticket: ticket t is column block
``t % n`` of row tile ``t // n``, in row order, so chunks finish in order. An item waits until GEMM1 has published its row
tile (``row_tiles``), computes it, and stores its rows (``gemm2_epilogue``, ``gemm2_merge``).

Rows are numbered as the layout has them (``receive_layout``): expert by expert, padded to m-tiles.

Inputs: A, GEMM1's output, fp8 ``[rows, K]`` with its e8m0 scales (``shuffle_scale`` layout, rows padded to
256); W2, fp4 in ``shuffle_weight_a16w4``'s layout: a contiguous 1 KB block per 16 rows and 128-K step, ``[4 k lanes][16
rows][16 B]``, copied to LDS as it is; its scales in ``shuffle_scale_a16w4``'s.

The K loop: 2 x 4 waves, 128 K a step, A and W2 through LDS in halves with a buffer for the even and the odd steps; the row
group 1 runs one barrier behind group 0, so one group's MFMAs overlap the other's loads. The MFMAs take W2 as their A
operand: an accumulator then holds the transposed tile (a lane: one row, 4 columns), which is what the epilogue wants.
"""

from types import SimpleNamespace

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float4E2M1FN, T
from flydsl.expr.typing import Vector as Vec

from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    S2RLoader,
    compute_global_swizzle,
    make_fp8_buffer_tensor,
    wait_barrier,
)
from ._vendor import comm_ops
from .device import lane_ids, opaque_i32, uniform_i32
from .gemm2_common import BLOCK_K, REC_W, Config, Part, lds_barrier
from .gemm2_epilogue import Epilogue
from .gemm2_merge import MergeBf16Epilogue, MergeFp8Epilogue
from .gemm2_return import Return
from .gemm2_tables import Cells, RowTiles
from .receive_layout import DEFERRED_SHIFT
from .row_tiles import off_done, off_head, state_add, state_load

#: bytes of a K step of 16 W2 rows
_B_K_STEP = 1024
#: cache modifier nt | sc0
_NON_TEMPORAL = 3


class _W2StreamLoader(G2SLoader):
    """``G2SLoader`` with non-temporal loads: weights that are read once push nothing out of L2."""

    def __init__(self, rsrc, gl_offsets, n_load_steps, lds_dtype, wave_id):
        super().__init__(None, gl_offsets, n_load_steps, lds_dtype, wave_id)
        self.rsrc = rsrc
        self.lds_i8_t = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)

    def load(self, lds_dst, k_offset):
        for step in range(self.n_load_steps):
            step_off = self.wave_id * 1024 + step * (self.n_waves * 1024)
            lds_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr)) + fx.Int32(step_off)
            rocdl.raw_ptr_buffer_load_lds(
                self.rsrc,
                fx.to_llvm_ptr(fx.inttoptr(self.lds_i8_t, fx.Int64(lds_i32))),
                size=16,
                voffset=fx.Int32(self.gl_offsets[step]),
                soffset=fx.Int32(k_offset),
                offset=0,
                aux=_NON_TEMPORAL,
            )


class _ScaleReader:
    """e8m0 scales in the ``shuffle_scale`` layout, read into registers: a word serves two 16-row tiles and two K steps."""

    def __init__(self, scale_arg, rows, K, n_tiles, lane):
        assert n_tiles % 2 == 0
        self.n_pairs = n_tiles // 2
        self.k1_stride = K // 256  # i32 groups of 64 per 32-row super-row
        # the super-row past the last one: a load there costs no memory access
        self.end = rows // 32
        self.lane = lane
        t_i8 = fx.rocdl.make_buffer_tensor(
            scale_arg,
            max_size=False,
            num_records_bytes=fx.Int64(rows) * fx.Int64(K // 32),
        )
        i32_ptr = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=rocdl.TargetAddressSpace.BufferDesc,
            alignment=4,
        )
        iter_i32 = fx.recast_iter(i32_ptr, fx.get_iter(t_i8))
        n_i32 = fx.Int32(rows) * fx.Int32(K // 128)
        self.g_div = fx.logical_divide(
            fx.Tensor(fx.make_view(iter_i32, fx.make_layout(n_i32, 1))),
            fx.make_layout(1, 1),
        )
        self.atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        # two register sets: the next K pair loads while the current one feeds MFMAs
        self.regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                for _ in range(self.n_pairs)
            ]
            for _ in range(2)
        ]

    def read(self, row_base16, k, left=None):
        """The words of the tiles from 16-row tile ``row_base16`` (even) on, for K steps ``k`` (even) and ``k + 1``: the byte
        is ``2 * (k % 2) + tile parity``. ``left``: the rows from there on that may be read, None: all.
        """
        k1 = k // 2
        regs = self.regs[k1 % 2]
        words = []
        for p in range(self.n_pairs):
            n1 = row_base16 // 2 + p
            if left is not None:
                n1 = (left > fx.Int32(32 * p)).select(n1, fx.Int32(self.end))
            base = uniform_i32((n1 * self.k1_stride + k1) * 64)
            fx.copy(
                self.atom,
                fx.slice(self.g_div, (None, base + self.lane)),
                regs[p],
            )
            w = fx.Int32(regs[p].load()[0])
            words += [w, w]
        return words


class _W2Reader:
    """W2 operands from LDS: lane (g, n) of a 16-row group reads its 16 bytes (32 K of fp4), free of bank conflicts."""

    def __init__(self, wave_idx, n_tiles, lane):
        self.wave_idx, self.n_tiles, self.lane = wave_idx, n_tiles, lane

    def load(self, lds_src):
        frag = []
        for i in range(self.n_tiles):
            group = self.wave_idx * self.n_tiles + i
            offset = group * 1024 + (self.lane // 16) * 256 + (self.lane % 16) * 16
            ptr_off = fx.add_offset(lds_src.ptr, fx.make_int_tuple(offset))
            view = fx.make_view(
                fx.recast_iter(fx.Uint8, ptr_off), fx.make_layout(16, 1)
            )
            frag.append(view.load().bitcast(fx.Int32))
        return frag


class _Mfma:
    """The scaled 16 x 16 x 128 MFMAs of a wave's fp8 activation tiles and fp4 W2 tiles."""

    def __init__(self, cf: Config):
        def atom(a, b):  # the scale bytes of the activation and of W2
            return fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, Float4E2M1FN, fx.Float8E4M3FN, opsel_a=b, opsel_b=a
                )
            )

        self.atoms = {(a, b): atom(a, b) for a in range(4) for b in range(4)}
        self.cf = cf
        self.zero = [fx.full(4, 0.0, fx.Float32)] * cf.N_ACCUMS

    @staticmethod
    def _frag(value, n, dtype):
        frag = fx.make_rmem_tensor(n, dtype)
        frag.store(Vec(value))
        return frag

    def __call__(self, a, b, c, sa, sb, k, alone=True):
        """The accumulators ``c`` plus K step ``k``'s products; ``alone``: at raised priority, then a barrier."""
        cf = self.cf
        a = [self._frag(v, 8, fx.Int32) for v in a]
        b = [self._frag(v, 4, fx.Int32) for v in b]
        c = [self._frag(v, 4, fx.Float32) for v in c]
        if alone:
            rocdl.s_setprio(1)
        for i in range(cf.N_TILES_A):
            for j in range(cf.N_TILES_B):
                acc = c[cf.acc(i, j)]
                atom = self.atoms[(k % 2 * 2 + i % 2, k % 2 * 2 + j % 2)]
                fx.gemm(atom, acc, b[j], a[i], acc, scale_a=sb[j], scale_b=sa[i])
        if alone:
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [acc.load().ir_value() for acc in c]


def _k_waits(k_iters, n_a, n_w):
    """The full item's vmcnt counts from its issue order: (behind the prologue, [(section 1, section 2) of step k]). Section 1
    drains A half 1 of step k, section 2 the first tiles (A half 0, the W2 halves) of step k + 1.
    """
    order = [("sc", 6), ("f0", n_a + 2 * n_w), ("a0", n_a)]

    def behind(what):
        i = [name for name, _ in order].index(what)
        return sum(n for _, n in order[i + 1 :])

    first, waits = behind("f0"), []
    order.append(("f1", n_a + 2 * n_w))
    for k in range(k_iters):
        if k % 2 and k + 1 < k_iters:
            order.append(("sc", 6))
        if k + 1 < k_iters:
            order.append((f"a{k + 1}", n_a))
        one = behind(f"a{k}")
        if k + 2 < k_iters:
            order.append((f"f{k + 2}", n_a + 2 * n_w))
        waits.append((one, behind(f"f{k + 1}") if k + 1 < k_iters else None))
    return first, waits


class Tickets(Part):
    """The items' ticket counter, behind the row tiles' state, and the workgroup's words in ``E_ticket``: [its next ticket, the
    row tile of the current one, merged fp8 rows: whether the call defers any].

    An item claims the next ticket in its prologue, under its first loads (``when`` 0), in its epilogue (1) or, merging,
    behind its wait (2); ``late`` says which, None: always here."""

    def open(self):
        self.words = fx.Int64(fx.ptrtoint(self.ka.lds.E_ticket.ptr))

    @comm_ops.traced
    def next(self, late=None, when=0):
        """Thread 0's claim; :meth:`keep` it after the next wait for loads."""
        cf = self.cf
        ticket = fx.Int32(0)
        go = fx.Int32(fx.thread_idx.x) == fx.Int32(0)
        if const_expr(late is not None):
            go = go & (late == fx.Int32(when))
        if go:
            # (an opaque address keeps LLVM's atomic optimizer off: its readfirstlane would wait at once)
            head = fx.Int64(cf.ROW_TILES) + fx.Int64(
                off_head(cf.MAX_ROW_TILES)
            ) * fx.Int64(4)
            ticket = fx.Int32(
                comm_ops.atomic_add_agent(
                    head + fx.Int64(opaque_i32(fx.Int32(0))), fx.Int32(1)
                )
            )
        return ticket

    @comm_ops.traced
    def keep(self, ticket, late=None, when=0):
        go = fx.Int32(fx.thread_idx.x) == fx.Int32(0)
        if const_expr(late is not None):
            go = go & (late == fx.Int32(when))
        if go:
            comm_ops.store_i32_lds(self.words, ticket)


class Items(Part):
    """A compute workgroup's role."""

    def __init__(self, cf, ka, tiles, cells):
        super().__init__(cf, ka)
        self.tiles, self.cells, self.tickets = tiles, cells, Tickets(cf, ka)
        kind = Epilogue
        if cf.MERGE:
            kind = MergeFp8Epilogue if cf.MERGE_FP8 else MergeBf16Epilogue
        self.epilogue = kind(cf, ka, cells, self.tickets)

    @comm_ops.traced
    def run(self):
        cf = self.cf
        self.tiles.open()
        lane = fx.thread_idx.x % fx.Int32(64)
        issued = self.cells.issue()
        values, n_tiles = self.tiles.count(lane)
        self.tiles.to_lds(values, lane)
        if const_expr(cf.WIDE):
            self.tiles.half_flags(values, lane)
        self.cells.write(issued)
        self.tickets.open()
        if const_expr(cf.MERGE_PRO):
            if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                comm_ops.store_i32_lds(self.tickets.words + fx.Int64(8), fx.Int32(0))
        lds_barrier()
        if const_expr(cf.MERGE_PRO):
            self._count_deferred()
        hot = self.tiles.any_hot(values, n_tiles, lane) if cf.SPREAD else None
        if const_expr(cf.LATE):
            self.tiles.last_round(n_tiles, lane, hot)
        self.cells.prefix()
        lds_barrier()
        n_items = n_tiles * self.ka.n_blocks
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            comm_ops.store_i32_lds(
                self.tickets.words,
                state_add(cf.ROW_TILES, off_head(cf.MAX_ROW_TILES), 1),
            )
        fx.barrier()
        t = fx.Int32(comm_ops.load_i32_lds(self.tickets.words))
        # a merging item claims its next ticket in the epilogue; ``MERGE_PRO``: unless the rank defers nothing in the call
        late = fx.Int32(1) if cf.MERGE else None
        if const_expr(cf.MERGE_PRO):
            late = (
                fx.Int32(comm_ops.load_i32_lds(self.tickets.words + fx.Int64(8)))
                != fx.Int32(0)
            ).select(fx.Int32(1), fx.Int32(0))
        while t < n_items:
            fx.barrier()
            if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                row_tile = self._row_tile(t, n_tiles, hot)
                comm_ops.store_i32_lds(self.tickets.words + fx.Int64(4), row_tile)
            fx.barrier()
            row_tile = fx.Int32(comm_ops.load_i32_lds(self.tickets.words + fx.Int64(4)))
            when = late
            if const_expr(cf.LATE):
                when = (t >= n_items - fx.Int32(cf.LATE_T)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            self._item(row_tile, t % self.ka.n_blocks, when)
            t = fx.Int32(comm_ops.load_i32_lds(self.tickets.words))

    @comm_ops.traced
    def _count_deferred(self):
        """``MERGE_PRO``: the call's deferred rows, summed into the tickets' third word."""
        cf = self.cf
        n_cells = cf.experts * cf.npes
        tid = fx.Int32(fx.thread_idx.x)
        for i in range_constexpr(-(-n_cells // 512)):
            cell = tid + fx.Int32(512 * i)
            if cell < fx.Int32(n_cells):
                n = self.cells.ld(fx.Int32(2) + cell * fx.Int32(REC_W))
                n = (n >> fx.Int32(DEFERRED_SHIFT)) & fx.Int32(
                    (1 << (32 - DEFERRED_SHIFT)) - 1
                )
                comm_ops.atomic_add_lds(self.tickets.words + fx.Int64(8), n)

    @comm_ops.traced
    def _row_tile(self, t, n_tiles, hot):
        """Thread 0: ticket ``t``'s row tile, once GEMM1 has published it. No bound on the wait: giving up would compute on
        rows that are not there."""
        cf = self.cf
        row_tile = t // self.ka.n_blocks
        placed = hot
        if const_expr(cf.LATE):
            # the last round's row tiles in the table's order
            first = n_tiles - (n_tiles < fx.Int32(cf.TQ)).select(
                n_tiles, fx.Int32(cf.TQ)
            )
            q = row_tile - first
            in_q = q >= fx.Int32(0)
            row_tile = in_q.select(
                self.tiles.late(in_q.select(q, fx.Int32(0))), row_tile
            )
            if const_expr(cf.SPREAD):
                placed = hot & ~in_q
        if const_expr(cf.SPREAD):
            if placed:
                row_tile = self.tiles.placed(row_tile)
        word = fx.Int32(off_done(cf.MAX_ROW_TILES)) + row_tile
        v = state_load(cf.ROW_TILES, word)
        while v < fx.Int32(1):
            rocdl.s_sleep(1)
            v = state_load(cf.ROW_TILES, word)
        return row_tile

    @comm_ops.traced
    def _item(self, row_tile, block_n, late):
        """Item (``row_tile``, ``block_n``); ``WIDE``: one with no real row in its second half computes the first alone. (The
        item keeps the row tile's rows: its padding rows have no place in ``S``.)"""
        if const_expr(self.cf.WIDE):
            lane = opaque_i32(fx.thread_idx.x) % fx.Int32(64)
            *tile, half = self.tiles.find_item(row_tile, lane)
            kind = half.select(fx.Int32(1), fx.Int32(2))
            if kind == fx.Int32(1):
                self._half_item(tile, block_n, late)
            if kind == fx.Int32(2):
                self._full_item(row_tile, block_n, late)
        else:
            self._full_item(row_tile, block_n, late)

    def _open(self, tile, block_n, ids, halves):
        """The item's operands: ``load_a(h, k)`` / ``load_w(h, k)`` bring K step k of a half into its LDS buffer (the even or
        the odd steps'), ``read_a`` / ``read_w`` into registers; ``scales(k)`` the words of step k (loaded a pair of steps at
        a time, at its even step's :meth:`prefetch`)."""
        cf, ka = self.cf, self.ka
        row_base, expert, n_rows = tile
        _, lane, wave, wave_m, wave_n = ids
        lds, f8 = ka.lds, fx.Float8E4M3FN.ir_type
        w_block = expert * ka.n_blocks + block_n

        # a lane whose row is past the item's reads past A's end, which costs no memory access
        a_div = fx.logical_divide(
            make_fp8_buffer_tensor(ka.A, f8), fx.make_layout(1, 1)
        )
        gl_a = compute_global_swizzle(
            lane, wave, cf.K, max(cf.A_LOADS, cf.B_LOADS), preshuffled=False
        )
        far = fx.Int32(0x7FFFFF00)
        a_loader = []
        for h in range(halves):
            offs = []
            for i in range(cf.A_LOADS):
                row = lane // 8 + wave * 8 + i * 64
                row = row + fx.Int32(h * cf.HALF_M)
                offs.append((row < n_rows).select(gl_a[i], far))
            a_loader.append(G2SLoader(a_div, offs, cf.A_LOADS, f8, wave))
        # wave w copies 16-row groups w, 8 + w of a W2 half, 1 KB each
        gl_w = [
            (wave + fx.Int32(8 * i)) * (16 * (cf.K // 2)) + lane * 16
            for i in range(cf.B_LOADS)
        ]
        if cf.STREAM_W2:
            rsrc = fx.rocdl.get_buffer_rsrc(
                fx.get_iter(fx.rocdl.make_buffer_tensor(ka.B_T, max_size=False))
            )
            w_loader = _W2StreamLoader(rsrc, gl_w, cf.B_LOADS, f8, wave)
        else:
            w_div = fx.logical_divide(
                make_fp8_buffer_tensor(ka.B_T, f8), fx.make_layout(1, 1)
            )
            w_loader = G2SLoader(w_div, gl_w, cf.B_LOADS, f8, wave)
        a_reader, w_reader = S2RLoader(wave_m, cf.N_TILES_A), _W2Reader(
            wave_n, cf.N_TILES_B, lane
        )
        a_reader.lane_id = lane
        a_buf = (
            (lds.A_lds_cur_0, lds.A_lds_next_0),
            (lds.A_lds_cur_1, lds.A_lds_next_1),
        )
        w_buf = (
            (lds.B_lds_cur_0, lds.B_lds_next_0),
            (lds.B_lds_cur_1, lds.B_lds_next_1),
        )
        a_off = [(row_base + h * cf.HALF_M) * cf.K for h in range(2)]
        w_off = [(w_block * cf.BLOCK_N + h * cf.HALF_N) * (cf.K // 2) for h in range(2)]
        a_scale = _ScaleReader(ka.A_scale, cf.out_rows, cf.K, cf.N_TILES_A, lane)
        w_scale = _ScaleReader(ka.B_scale, cf.experts * cf.N, cf.K, cf.N_TILES_B, lane)
        a_tile = [
            (row_base + h * cf.HALF_M + wave_m * cf.A_GRP_ROWS) // 16
            for h in range(halves)
        ]
        # the rows past the item's are another row tile's, maybe not written yet: a load would leave their old scales in this
        # XCD's L2, for that row tile's items. (``WIDE``: an item has all the rows it reads.)
        a_left = [
            None if cf.WIDE else n_rows - (h * cf.HALF_M + wave_m * cf.A_GRP_ROWS)
            for h in range(halves)
        ]
        w_tile = [
            (w_block * cf.BLOCK_N + h * cf.HALF_N + wave_n * cf.B_GRP_ROWS) // 16
            for h in range(2)
        ]
        words = {}

        def prefetch(k):
            if k < cf.K_ITERS:
                words[k // 2] = (
                    [a_scale.read(t, k, n) for t, n in zip(a_tile, a_left)],
                    [w_scale.read(t, k) for t in w_tile],
                )

        return SimpleNamespace(
            load_a=lambda h, k: a_loader[h].load(
                a_buf[h][k % 2], a_off[h] + k * BLOCK_K
            ),
            load_w=lambda h, k: w_loader.load(
                w_buf[h][k % 2], w_off[h] + k * _B_K_STEP
            ),
            read_a=lambda h, k: a_reader.load(a_buf[h][k % 2]),
            read_w=lambda h, k: w_reader.load(w_buf[h][k % 2]),
            scales=lambda k: words[k // 2],
            prefetch=prefetch,
        )

    @comm_ops.traced
    def _full_item(self, row_tile, block_n, late):
        cf = self.cf
        ids = lane_ids()
        _, lane, _, wave_m, _ = ids
        tile = self.tiles.find(row_tile, lane)
        row_base, _, n_rows = tile
        o = self._open(tile, block_n, ids, 2)
        load_a, load_w, read_a, read_w = o.load_a, o.load_w, o.read_a, o.read_w
        first, waits = _k_waits(cf.K_ITERS, cf.A_LOADS, cf.B_LOADS)
        assert cf.N_TILES_A + cf.N_TILES_B == 6  # scale words a pair of steps
        mfma = _Mfma(cf)
        # the accumulators of A half 0 and 1, by W2 half
        top = bottom = (mfma.zero, mfma.zero)
        LAST = cf.K_ITERS - 1
        # ``PAD_SKIP``: a wave whose rows of a half are all past the item's skips its MFMAs on that half; its loads, LDS
        # reads and barriers stay, so the wait counts hold. (The branches slow a full item.)
        act0 = act1 = None
        if const_expr(cf.PAD_SKIP):
            r0 = uniform_i32(wave_m * fx.Int32(cf.A_GRP_ROWS))
            act0 = r0 < n_rows
            act1 = r0 + fx.Int32(cf.HALF_M) < n_rows

        def mma(act, a, w, c, h, k):
            """Step ``k``'s MFMAs of A half ``h`` and both W2 halves, then a barrier."""
            sa, sw = o.scales(k)
            c0, c1 = c
            rocdl.s_setprio(1)
            if const_expr(not cf.PAD_SKIP):
                c0 = mfma(a, w[0], c0, sa[h], sw[0], k, alone=False)
                c1 = mfma(a, w[1], c1, sa[h], sw[1], k, alone=False)
            elif act:
                c0 = mfma(a, w[0], c0, sa[h], sw[0], k, alone=False)
                c1 = mfma(a, w[1], c1, sa[h], sw[1], k, alone=False)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            return c0, c1

        def load_first(k):
            load_w(0, k)
            load_a(0, k)
            load_w(1, k)

        # A step: A half 0 and the W2 halves into registers | 16 MFMAs | A half 1 | 16 MFMAs, a barrier behind each. The groups
        # are one barrier apart, so one's MFMAs run under the other's reads. A buffer is loaded for two steps on in the first
        # section behind both groups' reads of it, and each section drains what the next one reads (``_k_waits``).
        ticket = self.tickets.next(late)
        o.prefetch(0)
        load_first(0)
        load_a(1, 0)
        wait_barrier(first)
        self.tickets.keep(ticket, late)
        load_first(1)
        if wave_m == 1:
            rocdl.s_barrier()  # one barrier behind the other group from here on
        desc = None
        for k in range_constexpr(cf.K_ITERS):
            w = read_w(0, k), read_w(1, k)
            a = read_a(0, k)
            if const_expr(k % 2 == 1):
                o.prefetch(k + 1)
            if const_expr(k < LAST):
                load_a(1, k + 1)
            wait_barrier(waits[k][0])
            if const_expr(k == LAST):
                desc = self.epilogue.descriptors(row_base, n_rows)
            top = mma(act0, a, w, top, 0, k)
            a = read_a(1, k)
            if const_expr(k + 2 <= LAST):
                load_first(k + 2)
            if const_expr(k < LAST):
                wait_barrier(waits[k][1])
            else:
                rocdl.s_barrier()
            bottom = mma(act1, a, w, bottom, 1, k)
        if wave_m == 0:
            rocdl.s_barrier()  # even the groups' barrier counts again
        self.epilogue.run(
            SimpleNamespace(
                frags=(top, bottom),
                row_base=row_base,
                n_rows=n_rows,
                block_n=block_n,
                desc=desc,
                late=late,
            )
        )

    @comm_ops.traced
    def _half_item(self, tile, block_n, late):
        """``WIDE``: the first half of a row tile. A step reads its three tiles, then runs c00 and c01 with a barrier behind
        each, the row groups' MFMAs alternating as in the full item; the tiles of step k + 2 go into the buffers just read,
        behind a barrier both groups passed after their reads."""
        cf = self.cf
        ids = lane_ids()
        wave_m = ids[3]
        row_base, _, n_rows = tile
        o = self._open(tile, block_n, ids, 1)
        load_a, load_w, read_a, read_w = o.load_a, o.load_w, o.read_a, o.read_w
        K_ITERS = cf.K_ITERS
        mfma = _Mfma(cf)
        c00 = c01 = mfma.zero

        def mma(a, w, c, n, k):
            sa, sw = o.scales(k)
            return mfma(a, w, c, sa[0], sw[n], k)

        ticket = self.tickets.next(late)
        o.prefetch(0)
        load_w(0, 0)
        load_a(0, 0)
        load_w(1, 0)
        if wave_m == 1:
            rocdl.s_barrier()  # one barrier behind the other group from here on
        wait_barrier(0)
        self.tickets.keep(ticket, late)
        load_w(0, 1)
        load_a(0, 1)
        load_w(1, 1)
        rocdl.s_barrier()
        for k in range_constexpr(K_ITERS):
            if const_expr(k % 2 == 1):
                o.prefetch(k + 1)
            w0 = read_w(0, k)
            a0 = read_a(0, k)
            w1 = read_w(1, k)
            rocdl.s_barrier()
            c00 = mma(a0, w0, c00, 0, k)
            if const_expr(k + 2 < K_ITERS):
                load_w(0, k + 2)
                load_a(0, k + 2)
                load_w(1, k + 2)
                # all but this step's loads: step k + 1's tiles, and an odd step's scale words, are in
                wait_barrier(cf.A_LOADS + 2 * cf.B_LOADS)
            elif const_expr(k + 2 == K_ITERS):
                wait_barrier(0)  # the last step's tiles
            else:
                rocdl.s_barrier()
                desc = self.epilogue.descriptors(row_base, n_rows)
            c01 = mma(a0, w1, c01, 1, k)
        if wave_m == 0:
            rocdl.s_barrier()  # even the groups' barrier counts again
        self.epilogue.run(
            SimpleNamespace(
                frags=((c00, c01), None),
                row_base=row_base,
                n_rows=n_rows,
                block_n=block_n,
                desc=desc,
                late=late,
            )
        )


def build(cf: Config):
    """GEMM2 and the return: ``phase``, traced code to call with the kernel's arguments, and its LDS: the structs ``storage``
    and ``row_tables`` (``ROW_TABLES``). ``phase`` takes both peeked, as ``lds`` and ``rows``.
    """
    M = cf.BLOCK_M

    def lds_bytes(n):
        return fx.Array[fx.Float8E4M3FN, n, 16]

    @fx.struct
    class Storage:
        # the K loop's buffers: a half of A / W2 for the even and for the odd steps
        A_lds_cur_0: lds_bytes(cf.A_LDS)
        A_lds_cur_1: lds_bytes(cf.A_LDS)
        A_lds_next_0: lds_bytes(cf.A_LDS)
        A_lds_next_1: lds_bytes(cf.A_LDS)
        B_lds_cur_0: lds_bytes(cf.B_LDS)
        B_lds_cur_1: lds_bytes(cf.B_LDS)
        B_lds_next_0: lds_bytes(cf.B_LDS)
        B_lds_next_1: lds_bytes(cf.B_LDS)
        # the epilogue: a half's staged fp8 rows and e8m0 bytes
        if cf.STAGE:
            E_stage: lds_bytes(cf.STAGE)
        if not cf.B16:
            E_scale: lds_bytes(128 * 8)
        # the row tiles' and the cells' tables, the tickets' words
        E_tab: lds_bytes(cf.TAB_ROWS * cf.TAB_W * 4)
        E_cells: lds_bytes(cf.cells_bytes)
        E_ticket: lds_bytes(16)
        if cf.MERGE:
            E_lnk: lds_bytes(cf.MERGE * M * 4)
            E_fin: lds_bytes(M * 4)
            E_fcnt: lds_bytes(32)
            E_lkt: lds_bytes(cf.MERGE * M * 4)
        if cf.MERGE_FP8:
            E_dst: lds_bytes(M * 4)
            E_sto: lds_bytes(M * 4)

    @fx.struct
    class RowTables:
        E_place: lds_bytes(256 * 4)
        E_src: lds_bytes(256 * 4)
        E_wts: lds_bytes(256 * 4)

    @comm_ops.traced
    def phase(*, lds, rows, A, B_T, A_scale, B_scale, tile_end, srcmap, weights, p2p, num_valid, counts, send_base,
              dev_comm, win, cdone, stats):  # fmt: skip
        """``tile_end``: the experts' m-tiles, cumulative; ``srcmap``, ``weights``: by row; ``p2p``: the ranks' ``comb_inp``;
        ``num_valid``: the call's rows with padding; ``counts``: the receive layout's ``[rank][expert]`` rows, then where my
        runs land, the deferred bases and the links; ``send_base``: ``S``; ``cdone``: the chunks' counters; ``stats``: [rows
        past the end of ``S``, rows outside their cell]."""
        ka = SimpleNamespace(
            A=A, B_T=B_T, A_scale=A_scale, B_scale=B_scale, tile_end=tile_end, srcmap=srcmap, weights=weights,
            p2p=p2p, num_valid=num_valid, counts=counts, send_base=send_base, dev_comm=dev_comm, win=win,
            cdone=cdone, stats=stats, n_blocks=fx.Int32(cf.N // cf.BLOCK_N),
            lds=lds, rows=rows,
        )  # fmt: skip
        tiles = RowTiles(cf, ka)
        cells = Cells(cf, ka, tiles)
        roles = Return(cf, ka, tiles, cells).run, Items(cf, ka, tiles, cells).run
        if fx.Int32(fx.block_idx.x) == fx.Int32(0):
            roles[0]()
        else:
            roles[1]()

    return SimpleNamespace(phase=phase, storage=Storage, row_tables=RowTables)
