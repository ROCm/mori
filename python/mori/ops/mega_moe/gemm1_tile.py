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
#
# Parts of this file are from aiter, where they carry the notice below. It is
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors

"""One GEMM1 tile: ``tile_m`` rows of one expert by ``tile_n`` columns of its W1 (gate and up rows interleaved), over all
of K: from aiter's ``mega_moe/gemm1.py`` ``do_tile`` (849f711d3), with its MFMAs in the same order.

A workgroup's 8 waves share a tile. A K step is 256 values: its A rows are in LDS, double-buffered, its B rows in
registers; the next step's are loaded under this step's MFMAs. The accumulators then go through the activation into an
LDS tile, and rows of 32 columns are quantised to fp8 with one E8M0 scale each.

The front of the next tile runs inside the current one, so that a tile starts with an LDS barrier only: :meth:`Tile.rows`
(the rowmap words of its rows), :meth:`Tile.issue` (step 0 of A and the scales into registers) and :meth:`Tile.stage`
(both into LDS, once the current tile's output has left it).

Two shapes of the K loop, by ``tile_m``:

* 128 rows: A by LDS DMA, in two halves, each half a step before its use; the scales packed, one 16-byte record a lane and
  step. The scales' lane constants, with fold tiles the rows' too, are recomputed per tile (``opaque_i32``).
* 64 rows: A through registers, the loop unrolled by two, so its two sets of B registers alternate without copies.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.buffer_ops import buffer_store, create_buffer_resource_from_addr
from ._vendor.gemm_util import (
    _PACK,
    BScaleLoader,
    BWeightLoader,
    MfmaScaleGU,
    _e8m0_scale,
    _group_absmax,
    wait_lds_barrier,
)
from ._vendor.mxfp4_gemm_common import _fabs_f32
from ._vendor.tensor_shim import buf_copy_load, ptr_buf_tensor
from .device import (
    THREADS,
    WAVES,
    WRITE_THROUGH,
    maxnum,
    opaque_i32,
    opaque_uniform,
    quad_max,
    uniform_i32,
)

#: bytes of a row's K step, and the 16-byte chunks of it
STEP_BYTES, STEP_CHUNKS = 256, 16
#: the row number in a rowmap word
ROW_MASK = 0xFFFFFF


def pool_bytes(tile_m: int, tile_n: int) -> int:
    """Bytes of the workgroup's LDS pool: the double-buffered A step or the output tile, whichever is larger."""
    return max(2 * tile_m * STEP_BYTES, tile_m * (tile_n // 2) * 4)


# --- A rows and scales: window -> registers -> LDS ------------------------------------------------------------------


def _lds_i8():
    return fx.PointerType.get(T.i8, fx.AddressSpace.Shared)


def _dma_16b(rsrc, lds_addr, voffset, soffset, scopes):
    """``buffer_load ... lds`` of 16 bytes a lane, a wave's 1 KiB at ``lds_addr``."""
    dma, read = scopes
    rocdl.raw_ptr_buffer_load_lds(
        rsrc,
        fx.to_llvm_ptr(fx.inttoptr(_lds_i8(), fx.Int64(lds_addr))),
        size=16,
        voffset=voffset,
        soffset=fx.Int32(soffset),
        offset=0,
        aux=0,
        alias_scopes=dma,
        noalias_scopes=read,
    )


def _alias_scopes():
    """(DMA, read) alias scopes: without them every A read waits for the DMA of the other buffer."""
    dom = '#llvm.alias_scope_domain<id = distinct[1]<>, description = "mm_a">'
    arr = ir.ArrayAttr(
        ir.Attribute.parse(
            f'[#llvm.alias_scope<id = distinct[0]<>, domain = {dom}, description = "dma">, '
            f'#llvm.alias_scope<id = distinct[2]<>, domain = {dom}, description = "read">]'
        )
    )
    return ir.ArrayAttr.get([arr[0]]), ir.ArrayAttr.get([arr[1]])


class ARows:
    """The A rows of a tile, gathered from the window through ``rowmap``, a K step at a time.

    A lane copies 16 bytes a round, ``tile_m / 32`` rounds a step. In LDS a row's chunk ``c`` is at ``c ^ (row & 15)``:
    the reads of a lane row hit different banks.
    """

    def __init__(self, *, window, rowmap, tile_m, row_bytes, window_rows, remat):
        self.window, self.rowmap = window, rowmap
        self.tile_m, self.row_bytes, self.window_rows = tile_m, row_bytes, window_rows
        self.remat = remat
        self.tx = fx.thread_idx.x
        self.wave = self.tx // 64
        self.lane = self.tx % 64
        self.rounds = tile_m * STEP_CHUNKS // THREADS

    def fresh(self):
        """Lane constants per use, not held across the K loops."""
        if self.remat:
            self.tx = opaque_i32(fx.thread_idx.x)

    def _lin(self, r):
        return fx.Int32(r * THREADS) + fx.Int32(self.tx)

    def rows(self, base):
        """The rowmap words of the tile at rowmap place ``base``, one a round."""
        return [
            fx.Int32(self.rowmap[base + self._lin(r) // fx.Int32(STEP_CHUNKS)])
            for r in range(self.rounds)
        ]

    def set_rows(self, words):
        """Takes the tile of rowmap ``words``: per round (LDS byte, window byte of the row, chunk) of the lane."""
        nbytes = self.window_rows * self.row_bytes
        view = fx.Tensor(
            fx.make_view(fx.get_iter(self.window), fx.make_layout(nbytes, 1))
        )
        self.rsrc = ptr_buf_tensor(
            fx.get_iter(view), fx.Int32, unit_elems=4, num_records_bytes=nbytes
        )
        self.chunks = []
        for r in range(self.rounds):
            lin = self._lin(r)
            row = lin // fx.Int32(STEP_CHUNKS)
            chunk = lin % fx.Int32(STEP_CHUNKS)
            row_byte = (words[r] & fx.Int32(ROW_MASK)) * fx.Int32(self.row_bytes)
            col, swizzle = chunk * 4, (row & 15) << 2
            at = row * fx.Int32(STEP_BYTES // 4) + (col ^ swizzle)
            self.chunks.append((at * fx.Int32(4), row_byte + chunk * 16))

    def load(self, k_byte):
        """The step at byte ``k_byte`` of the rows into registers."""
        return [
            (
                at,
                buf_copy_load(
                    self.rsrc,
                    (src + fx.Int32(k_byte)) // fx.Int32(16),
                    fx.Int32,
                    unit_elems=4,
                ),
            )
            for at, src in self.chunks
        ]

    def store(self, lds, regs, base_i32=0):
        """``load``'s registers into the LDS buffer at word ``base_i32``."""
        base = fx.Int32(base_i32) * 4
        for at, v in regs:
            _store_128b(lds, (base + at) // fx.Int32(4), Vec(v))

    def dma(self, k_byte, lds, base_i32, rounds, scopes):
        """``load`` and ``store`` of ``rounds`` in one LDS DMA each."""
        rsrc = create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(fx.get_iter(self.window))).ir_value(),
            num_records_bytes=self.window_rows * self.row_bytes,
        )
        lds0 = fx.Int32(fx.ptrtoint(lds.ptr)) + fx.Int32(base_i32) * fx.Int32(4)
        for r in rounds:
            at = self._lin(r)
            row = at // fx.Int32(STEP_CHUNKS)
            chunk = (at % fx.Int32(STEP_CHUNKS)) ^ (row & fx.Int32(15))
            source = self.chunks[r][1] // fx.Int32(self.row_bytes)
            byte = source * fx.Int32(self.row_bytes) + chunk * fx.Int32(16)
            to = lds0 + fx.Int32(r * THREADS * 16) + self.wave * fx.Int32(64 * 16)
            _dma_16b(rsrc, to, byte, k_byte, scopes)

    def operand(self, lds, group, half, base_i32, scopes=None):
        """The lane's A operand of the MFMAs of row group ``group`` (16 rows), K half ``half`` (128 values)."""
        row = fx.Int32(group * 16) + fx.Int32(self.lane % 16)
        at = row * fx.Int32(STEP_BYTES // 4) + fx.Int32(base_i32)
        col = fx.Int32(self.lane // 16) * 4 + fx.Int32(half * 32)
        lo = _load_128b(lds, at + (col ^ ((row & 15) << 2)), scopes)
        hi = _load_128b(lds, at + ((col + 16) ^ ((row & 15) << 2)), scopes)
        return Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int64).bitcast(
            fx.Int32
        )


def _store_128b(lds, word, v):
    dst = fx.make_view(
        fx.add_offset(fx.recast_iter(fx.Int32, lds.ptr), word), fx.make_layout(4, 1)
    )
    fragment = fx.make_rmem_tensor(4, fx.Int32)
    fragment.store(v)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), fragment, dst)


def _load_128b(lds, word, scopes=None):
    """Two i64 at LDS word ``word``; with the read alias scope of ``scopes``."""
    if scopes is None:
        ptr = fx.add_offset(lds.ptr, fx.make_int_tuple(word * fx.Int32(4)))
        v = fx.make_view(fx.recast_iter(fx.Uint8, ptr), fx.make_layout(16, 1)).load()
        return Vec(v).bitcast(fx.Int32).bitcast(fx.Int64)
    dma, read = scopes
    addr = fx.Int32(fx.ptrtoint(lds.ptr)) + word * fx.Int32(4)
    p = fx.to_llvm_ptr(fx.inttoptr(_lds_i8(), fx.Int64(addr)))
    ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    v = llvm.load(ty, p, alignment=16, alias_scopes=read, noalias_scopes=dma)
    return Vec(v).bitcast(fx.Int64)


class AScales:
    """The E8M0 scales of a tile's rows (behind each window row's values): all of K into LDS once a tile.

    A K step reads one word a lane and scale group (32 rows): its scales of two rows and two K halves.
    """

    def __init__(self, *, rsrc, rowmap, tile_m, hidden, row_bytes):
        self.rsrc, self.rowmap, self.tile_m = rsrc, rowmap, tile_m
        self.lane = fx.thread_idx.x % 64
        self.tx = fx.thread_idx.x
        self.n_scale = hidden // 32
        self.row_units = self.n_scale // 16  # 16-byte units of a row's scales
        self.stride, self.first = row_bytes // 16, hidden // 16

    def _load(self, word, unit, active):
        """16 scales of the row of rowmap ``word`` (a lane that is not ``active``: its first ones, unused)."""
        row = word & fx.Int32(ROW_MASK)
        at = row * fx.Int32(self.stride) + fx.Int32(self.first)
        at = at + active.select(unit, fx.Int32(0))
        return buf_copy_load(self.rsrc, at, fx.Int32, unit_elems=4)


class AScalesByRow(AScales):
    """In LDS as in the window: row by row."""

    def rows(self, base):
        return []  # ``ARows.rows`` are its rows too

    def issue(self, a_words, _):
        """The scales into registers: a lane one 16-byte unit a round."""
        out = []
        for r, word in enumerate(a_words):
            slot = fx.Int32(r * THREADS) + fx.Int32(self.tx)
            row = slot // fx.Int32(STEP_CHUNKS)
            unit = slot % fx.Int32(STEP_CHUNKS)
            active = unit < fx.Int32(self.row_units)
            v = self._load(word, unit, active)
            out.append((row * fx.Int32(self.row_units) + unit, active, v))
        return out

    def stage(self, lds, issued):
        for at, active, v in issued:
            _store_units(lds, at, active, v)

    def step(self, lds, k):
        lane_row = self.lane % 16
        col = k * 8 + self.lane // 16
        out = []
        for g in range_constexpr(self.tile_m // 32):
            r0 = fx.Int32(g * 32) + lane_row
            b = [
                self._read(lds, r, col + half * 4)
                for half in range(_PACK)
                for r in (r0, r0 + fx.Int32(16))
            ]
            out.append(
                b[0]
                | (b[1] << fx.Int32(8))
                | (b[2] << fx.Int32(16))
                | (b[3] << fx.Int32(24))
            )
        return out

    def _read(self, lds, row, col):
        at = row * fx.Int32(self.n_scale) + col
        ptr = fx.recast_iter(fx.Uint8, fx.add_offset(lds.ptr, fx.make_int_tuple(at)))
        v = fx.make_view(ptr, fx.make_layout(1, 1)).load()
        return Vec(v, dtype=fx.Uint8)[0].to(fx.Int32)


class AScalesByStep(AScales):
    """In LDS as they are read: a 16-byte record (the words of 4 scale groups) a K step, lane // 16 and lane % 16, so a
    step is one ``ds_read_b128``. 128 rows, 512 threads."""

    def rows(self, base):
        """The rowmap words of the lane's 4 scale rows: ``32 g + {0, 16} + l`` for the groups g = 2 (lane // 256) + {0, 1},
        l = (lane // 16) % 16."""
        lane = opaque_i32(fx.thread_idx.x)
        lrow = (lane // fx.Int32(16)) % fx.Int32(16)
        half = lane // fx.Int32(256)
        return [
            fx.Int32(self.rowmap[base + half * fx.Int32(64) + fx.Int32(r) + lrow])
            for r in (0, 16, 32, 48)
        ]

    def issue(self, _, words):
        """16 scales of each of the lane's rows into registers: those of K steps 2 q and 2 q + 1, q = lane % 16."""
        q = opaque_i32(fx.thread_idx.x) % fx.Int32(16)
        active = q < fx.Int32(self.row_units)
        return active, [self._load(w, q, active) for w in words]

    def stage(self, lds, issued):
        active, vs = issued
        lane = opaque_i32(fx.thread_idx.x)
        q = lane % fx.Int32(16)
        lrow = (lane // fx.Int32(16)) % fx.Int32(16)
        half = lane // fx.Int32(256)
        d = [[Vec(v) for v in vs[2 * g : 2 * g + 2]] for g in range(2)]
        for s in range_constexpr(2):
            for j in range_constexpr(4):
                w = []
                for lo, hi in d:
                    w.append(
                        _byte(lo[2 * s], j)
                        | (_byte(hi[2 * s], j) << fx.Int32(8))
                        | (_byte(lo[2 * s + 1], j) << fx.Int32(16))
                        | (_byte(hi[2 * s + 1], j) << fx.Int32(24))
                    )
                rec = (
                    (q * fx.Int32(2) + fx.Int32(s)) * fx.Int32(4) + fx.Int32(j)
                ) * fx.Int32(16) + lrow
                _store_pair(lds, rec * fx.Int32(2) + half, active, w[0], w[1])

    def step(self, lds, k):
        rec = (k * fx.Int32(4) + fx.Int32(self.lane // 16)) * fx.Int32(16) + fx.Int32(
            self.lane % 16
        )
        ptr = fx.add_offset(lds.ptr, fx.make_int_tuple(rec * fx.Int32(16)))
        v = fx.make_view(fx.recast_iter(fx.Uint8, ptr), fx.make_layout(16, 1)).load()
        v = Vec(v).bitcast(fx.Int32)
        return [fx.Int32(v[g]) for g in range(4)]


def _byte(x, j):
    return (fx.Int32(x) >> fx.Int32(8 * j)) & fx.Int32(0xFF)


@flyc.jit
def _store_units(lds, unit, active, v):
    if active:
        _store_128b(lds, unit * fx.Int32(4), v)


@flyc.jit
def _store_pair(lds, at, active, w0, w1):
    if active:
        dst = fx.make_view(
            fx.add_offset(fx.recast_iter(fx.Int32, lds.ptr), at * fx.Int32(2)),
            fx.make_layout(2, 1),
        )
        fragment = fx.make_rmem_tensor(2, fx.Int32)
        fragment.store(Vec.from_elements([w0, w1], fx.Int32))
        fx.copy(fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32), fragment, dst)


# --- the fold tail: 16 rows of the next m-tile ------------------------------------------------------------------------

#: bytes in the pool past the A double buffer: A step s at FOLD_A + (s & 1) * 8192 (waves 0-3 write rows 0-15 as in an A
#: buffer, waves 4-7 the same bytes 4 KiB on), the scale words at FOLD_S (up to 32 K steps), each lane's DMA source at
#: FOLD_R
FOLD_ROWS = 16
FOLD_A, FOLD_S, FOLD_R = 65536, 81920, 90112
FOLD_POOL = FOLD_R + THREADS * 4


class FoldTail:
    """The first 16 rows of the next m-tile, computed in this tile as one more row group: an expert's last m-tile then
    needs no tile of its own."""

    def __init__(self, a: ARows, scales: AScalesByStep, pool):
        self.a, self.scales, self.pool = a, scales, pool

    def _pool(self, byte):
        return fx.Int64(fx.ptrtoint(self.pool.ptr)) + fx.Int64(byte)

    def rows(self, base, on):
        """The rowmap words of the lane's tail row and scale row of the tile at ``base``; unless ``on``, of its own first
        rows (in range, unused)."""
        tx = opaque_i32(fx.thread_idx.x)
        units = self.scales.row_units
        base = base + on.select(fx.Int32(self.a.tile_m), fx.Int32(0))
        rs = tx // fx.Int32(units)
        rs = (rs < fx.Int32(FOLD_ROWS)).select(rs, fx.Int32(FOLD_ROWS - 1))
        return [
            fx.Int32(self.a.rowmap[base + (tx % fx.Int32(256)) // fx.Int32(16)]),
            fx.Int32(self.a.rowmap[base + rs]),
        ]

    def issue(self, words):
        """(the lane's DMA source byte, its chunk of step 0, 16 of its row's scales): the last two into registers."""
        tx = opaque_i32(fx.thread_idx.x)
        row = (tx % fx.Int32(256)) // fx.Int32(16)
        chunk = (tx % fx.Int32(16)) ^ (row & fx.Int32(15))
        src = words[0] & fx.Int32(ROW_MASK)
        source = src * fx.Int32(self.a.row_bytes) + chunk * fx.Int32(16)
        at = src * fx.Int32(self.a.row_bytes // 16) + chunk
        va = buf_copy_load(self.a.rsrc, at, fx.Int32, unit_elems=4)
        s = self.scales
        q = tx % fx.Int32(s.row_units)
        at = (words[1] & fx.Int32(ROW_MASK)) * fx.Int32(s.stride) + fx.Int32(s.first)
        vs = buf_copy_load(s.rsrc, at + q, fx.Int32, unit_elems=4)
        return source, va, vs

    def stage(self, issued):
        """``issue``'s registers into LDS."""
        source, va, vs = issued
        tx = opaque_i32(fx.thread_idx.x)
        self.a.store(self.pool, [(fx.Int32(FOLD_A) + tx * fx.Int32(16), va)])
        units = self.scales.row_units
        q, row = tx % fx.Int32(units), tx // fx.Int32(units)
        active = tx < fx.Int32(FOLD_ROWS * units)
        v = Vec(vs)
        base = self._pool(0)
        words = [
            _byte(v[2 * s], j) | (_byte(v[2 * s + 1], j) << fx.Int32(16))
            for s in range(2)
            for j in range(4)
        ]
        # word (s, j) is record ((2 q + s) * 4 + j) * 16 + row
        rec = q * fx.Int32(128) + row
        _store_records(
            base + fx.Int64(fx.Int32(FOLD_S) + rec * fx.Int32(4)), active, words
        )
        at = base + fx.Int64(fx.Int32(FOLD_R) + tx * fx.Int32(4))
        comm_ops.store_i32_lds(at, source)

    def begin(self):
        """Per tile, before its K loop."""
        at = fx.Int32(FOLD_R) + opaque_i32(fx.thread_idx.x) * fx.Int32(4)
        self.source = fx.Int32(comm_ops.load_i32_lds(self._pool(at)))
        self.lane = opaque_i32(fx.thread_idx.x) % fx.Int32(64)

    def dma(self, k_byte, parity, scopes):
        """The step at byte ``k_byte`` into buffer ``parity``."""
        rsrc = create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(fx.get_iter(self.a.window))).ir_value(),
            num_records_bytes=self.a.window_rows * self.a.row_bytes,
        )
        lds0 = fx.Int32(fx.ptrtoint(self.pool.ptr))
        to = lds0 + fx.Int32(FOLD_A) + parity * fx.Int32(8192)
        to = to + self.a.wave * fx.Int32(1024)
        _dma_16b(rsrc, to, self.source, k_byte, scopes)

    def scale(self, k):
        """The scale word of K step ``k``."""
        rec = fx.Int32(k) * fx.Int32(64) + self.lane
        at = fx.Int32(FOLD_S) + rec * fx.Int32(4)
        return fx.Int32(comm_ops.load_i32_lds(self._pool(at)))


@flyc.jit
def _store_records(addr, active, words):
    if active:
        for i in range_constexpr(len(words)):
            comm_ops.store_i32_lds(addr + fx.Int64(64 * i), words[i])


# --- the K loop ----------------------------------------------------------------------------------------------------


def _mfmas(mfma, acc, a_op, b, sa, sb, group, half):
    """The MFMAs of row group ``group``, K half ``half``, between scheduling barriers: the next A operand's reads, issued
    before them, finish under them."""
    rocdl.sched_barrier(0)
    for n in range(mfma._num_acc_n):
        at = mfma.idx(group, n)
        acc[at] = mfma._mfma(
            a_op, b[n][half], acc[at], sa[group // _PACK], sb[n // _PACK], half,
            group % _PACK, n % _PACK,
        )  # fmt: skip
    rocdl.sched_barrier(0)


def _step_rows_first(mfma, a_load, b, acc, sa, sb, next_b=None):
    """A K step, row group by row group (both K halves of each); ``next_b(n)``: the next step's B column group, spread over
    the groups."""
    groups, columns = len(acc) // mfma._num_acc_n, mfma._num_acc_n
    order = [(g, half) for g in range(groups) for half in range(_PACK)]
    b_next = []
    a_cur = a_load(*order[0])
    for i, at in enumerate(order):
        a_next = a_load(*order[i + 1]) if i + 1 < len(order) else None
        while next_b is not None and len(b_next) < (i + 1) * columns // len(order):
            b_next.append(next_b(len(b_next)))
        _mfmas(mfma, acc, a_cur, b, sa, sb, *at)
        a_cur = a_next
    return acc, b_next


def _step_halves_first(mfma, a_load, b, acc, sa, sb, next_a=None, next_b=None):
    """A K step, K half 0 of every row group, then K half 1: the same sums in the same order. ``next_a(h)``: half ``h`` of the
    next step's A copies; ``next_b(n, half)``: B column group ``n`` of the next step, issued into the registers of a half
    this step is done with."""
    groups, columns = len(acc) // mfma._num_acc_n, mfma._num_acc_n
    order = [(g, half) for half in range(_PACK) for g in range(groups)]
    b_next = [[None] * _PACK for _ in range(columns)]
    if next_a is not None:
        next_a(0)
    a_cur = a_load(*order[0])
    for i, at in enumerate(order):
        a_next = a_load(*order[i + 1]) if i + 1 < len(order) else None
        _mfmas(mfma, acc, a_cur, b, sa, sb, *at)
        a_cur = a_next
        if i == groups - 1:
            if next_a is not None:
                next_a(1)
                # only B loads follow the copies, so the step's last vmcnt wait can count them
                rocdl.sched_barrier(0)
            if next_b is not None:
                for n in range(columns):
                    b_next[n][0] = next_b(n, 0)
            rocdl.sched_barrier(0)
    if next_b is not None:
        for n in range(columns):
            b_next[n][1] = next_b(n, 1)
    return acc, b_next


@flyc.jit
def _k_loop(t, b_row, mfma, groups, hook, tail):
    """All K steps of a tile of ``groups`` row groups (``tail``: the last one is the :class:`FoldTail`'s), its step 0 of A
    and its scales in LDS. Returns the accumulators. ``hook()`` runs once, under step 0's loads.
    """
    a, scales, pool, a_scales = t.a, t.scales, t.pool, t.a_scales
    b_loader, b_scale = t.b, t.b_scale
    columns, by_halves = t.columns, t.by_halves
    steps, buf_i32 = t.steps, t.tile_m * STEP_BYTES // 4
    n_acc, n_b, n_sb = groups * columns, columns * _PACK, columns // _PACK
    scopes = _alias_scopes() if by_halves else None
    wait_lds_barrier()
    init = [mfma.zero_value for _ in range(n_acc)]
    b0 = b_loader.load_step(b_row, fx.Int32(0))
    init += [h for column in b0 for h in column]
    init += b_scale.load_step(b_row, fx.Int32(0))
    init += scales.step(a_scales, fx.Int32(0))
    if const_expr(tail is not None):
        init += [tail.scale(fx.Int32(0))]
    hook()

    def unpack(state):
        acc = [Vec(v) for v in state[:n_acc]]
        b = [
            [Vec(state[n_acc + n * _PACK + half]) for half in range(_PACK)]
            for n in range(columns)
        ]
        words = [fx.Int32(v) for v in state[n_acc + n_b :]]
        return acc, b, words[n_sb:], words[:n_sb]

    def a_loader(parity, base, scopes):
        def load(group, half):
            if const_expr(tail is not None and group == groups - 1):
                at = fx.Int32(FOLD_A // 4) + parity * fx.Int32(2048)
                return a.operand(pool, 0, half, at, scopes)
            return a.operand(pool, group, half, base, scopes)

        return load

    def k_step(k, state, parity=None):
        """``parity``: the step's A buffer where it is known."""
        k = fx.Int32(k)
        acc, b, sa, sb = unpack(state)
        if const_expr(parity is None):
            this, other = (k & 1) * fx.Int32(buf_i32), ((k + 1) & 1) * fx.Int32(buf_i32)
        else:
            this, other = fx.Int32(parity * buf_i32), fx.Int32((1 - parity) * buf_i32)
        k_next = k + 1
        load = a_loader(k & 1, this, scopes)
        rocdl.sched_barrier(0)
        a_next = None
        if const_expr(not by_halves):
            a_next = a.load(k_next * fx.Int32(STEP_BYTES))
        rocdl.sched_barrier(0)
        sb_next = b_scale.load_step(b_row, k_next)
        sa_next = scales.step(a_scales, k_next)
        if const_expr(tail is not None):
            sa_next = sa_next + [tail.scale(k_next)]

        def copy_a(h):
            n = a.rounds // 2
            a.dma(k_next * fx.Int32(STEP_BYTES), pool, other, range(h * n, (h + 1) * n), scopes)  # fmt: skip
            if const_expr(tail is not None and h == 0):
                tail.dma(k_next * fx.Int32(STEP_BYTES), k_next & 1, scopes)

        def b_half(n, half):
            return b_loader._load_pack(b_row, n, k_next, half)

        def b_column(n):
            return b_loader.load_ni(b_row, n, k_next)

        if const_expr(by_halves):
            acc, b_next = _step_halves_first(mfma, load, b, acc, sa, sb, copy_a, b_half)
            # the A copies' last half is older than these B loads
            wait_lds_barrier(n_b)
        else:
            acc, b_next = _step_rows_first(mfma, load, b, acc, sa, sb, b_column)
            # the other A buffer was last read before the previous step's barrier
            rocdl.sched_barrier(0)
            a.store(pool, a_next, other)
            wait_lds_barrier()
        return acc + [h for column in b_next for h in column] + sb_next + sa_next

    if const_expr(by_halves):
        for k, state in range(0, steps - 1, 1, init=init):
            state = yield k_step(k, state)
    else:
        pairs = (steps - 1) // 2
        for k, state in range(0, 2 * pairs, 2, init=init):
            mid = k_step(k, state, 0)
            state = yield k_step(fx.Int32(k) + fx.Int32(1), mid, 1)
        if const_expr((steps - 1) % 2):
            state = k_step(steps - 2, state, (steps - 2) % 2)
    acc, b, sa, sb = unpack(state)
    # opaque: a constant parity would fold into the last step's A addresses, which LLVM then keeps (spilled) across tiles
    parity = opaque_uniform(fx.Int32(steps - 1) & 1)
    load = a_loader(parity, parity * fx.Int32(buf_i32), None)
    step = _step_halves_first if by_halves else _step_rows_first
    return step(mfma, load, b, acc, sa, sb)[0]


# --- the epilogue --------------------------------------------------------------------------------------------------


def _quad_absmax(vals):
    """``_group_absmax(vals, (1, 2))`` with DPP moves instead of LDS: the same bits, but a NaN does not reach
    the group's scale."""
    m = _fabs_f32(vals[0])
    for v in vals[1:]:
        m = maxnum(m, _fabs_f32(v))
    return quad_max(m)


class Tile:
    """The tile of a build: its loaders, its LDS (``pool``: the A buffers, then the output tile; ``a_scales``), and its
    steps. Its methods are called from inside the workgroup's tile loop through local names: FlyDSL would carry an object
    whose method is called there as the loop's state."""

    def __init__(self, *, window, window_i32, rowmap, w, w_scale, out, out_scale, pool, a_scales, hidden, inter, tile_m,
                 tile_n, row_bytes, window_rows, w_cache_modifier, fold, act):  # fmt: skip
        self.pool, self.a_scales = pool, a_scales
        self.out, self.out_scale, self.inter = out, out_scale, inter
        self.tile_m, self.tile_n = tile_m, tile_n
        self.steps = hidden // STEP_BYTES
        #: 16-column accumulators a wave and row group; the A copies of a step in two halves (128 rows)
        self.columns, self.by_halves = tile_n // WAVES // 16, tile_m == 128
        self.act = act
        self.a = ARows(window=window, rowmap=rowmap, tile_m=tile_m, row_bytes=row_bytes, window_rows=window_rows,
                       remat=fold)  # fmt: skip
        kw = dict(num_acc_n=self.columns, model_dim=hidden)
        self.b = BWeightLoader(w_rsrc=w, cache_modifier=w_cache_modifier, **kw)
        self.b_scale = BScaleLoader(scale_rsrc=w_scale, **kw)
        scales = AScalesByStep if self.by_halves else AScalesByRow
        self.scales = scales(
            rsrc=window_i32,
            rowmap=rowmap,
            tile_m=tile_m,
            hidden=hidden,
            row_bytes=row_bytes,
        )
        self.mfma = MfmaScaleGU(num_acc_n=self.columns)
        self.tail = FoldTail(self.a, self.scales, pool) if fold else None

    # the next tile's front

    def rows(self, base):
        self.a.fresh()
        return self.a.rows(base)

    def scale_rows(self, base):
        return self.scales.rows(base)

    def issue(self, a_words, scale_words):
        self.a.fresh()
        self.a.set_rows(a_words)
        return self.a.load(fx.Int32(0)), self.scales.issue(a_words, scale_words)

    def stage(self, issued):
        self.a.store(self.pool, issued[0], 0)
        self.scales.stage(self.a_scales, issued[1])

    # the K loop

    def _run(self, b_row, a_words, groups, hook, tail=None):
        self.a.fresh()
        self.a.set_rows(a_words[: self.a.rounds])
        if tail is not None:
            tail.begin()
        return _k_loop(self, b_row, self.mfma, groups, hook, tail)

    def zeros(self, groups):
        return [self.mfma.zero_value for _ in range(groups * self.columns)]

    def run(self, b_row, a_words, hook):
        """The accumulators of the tile."""
        return self._run(b_row, a_words, self.tile_m // 16, hook)

    def run_rows(self, rows, b_row, a_words, hook):
        """The same where only the first ``rows`` rows are not padding: zeros for the rest."""
        acc = self._run(b_row, a_words, rows // 16, hook)
        return acc + self.zeros((self.tile_m - rows) // 16)

    def run_fold(self, b_row, a_words, hook):
        """The same with the fold tail's accumulators behind them."""
        return self._run(b_row, a_words, self.tile_m // 16 + 1, hook, self.tail)

    # the epilogue

    def activate(self, acc):
        """act(gate) * up of the accumulators into the pool; ends in a workgroup barrier."""
        out = self.act(acc)
        n = self.columns // _PACK
        tx = fx.thread_idx.x
        wave = tx // fx.Int32(64)
        lane = tx % fx.Int32(64)
        l16 = lane % fx.Int32(16)
        ld4 = (lane // fx.Int32(16)) * fx.Int32(4)
        col0 = wave * fx.Int32(self.tile_n // 2 // WAVES)
        for i, v in enumerate(out):
            v4 = Vec(v)
            col = col0 + fx.Int32(i % n * 16) + l16
            for j in range_constexpr(4):
                row = fx.Int32(i // n * 16) + ld4 + fx.Int32(j)
                at = row * fx.Int32(self.tile_n // 2) + col
                ptr = fx.add_offset(self._pool_f32(), fx.make_int_tuple(at))
                fx.ptr_store(Vec.from_elements([v4[j]], fx.Float32), ptr)
        gpu.barrier()
        return col0

    def _pool_f32(self):
        return fx.recast_iter(fx.Float32, self.pool.ptr)

    def write(self, m_tile, n_base, col0, rows=None):
        """The pool's first ``rows`` rows (all) quantised to fp8 1x32, written through to m-tile ``m_tile``'s rows of the
        output and its scales; ends in a workgroup barrier. ``n_base``: the wave's first W1 row of the tile, ``col0``:
        :meth:`activate`'s."""
        columns = self.tile_n // 2
        lanes = columns // 8  # 8 values a lane
        rows_per_iter = THREADS // lanes
        lean = self.by_halves
        tx = opaque_i32(fx.thread_idx.x) if lean else fx.Int32(fx.thread_idx.x)
        if lean:
            m_tile = uniform_i32(m_tile)
        scale_cols = (self.inter // 32 + 7) // 8 * 8
        n32 = fx.Int32(scale_cols * 32)
        mlane, nlane = tx // fx.Int32(lanes), tx % fx.Int32(lanes)
        first_col = n_base // fx.Int32(2) - col0
        nbytes = self.tile_m * self.inter
        at = fx.add_offset(fx.get_iter(self.out), fx.Int64(m_tile) * fx.Int64(nbytes))
        view = fx.Tensor(fx.make_view(at, fx.make_layout(1, 1)))
        view = ptr_buf_tensor(
            fx.get_iter(view), fx.Int32, unit_elems=2, num_records_bytes=nbytes
        )
        out_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(view))
        scale_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(self.out_scale))
        tile_col = nlane * fx.Int32(8)
        col = first_col + tile_col
        is_writer = (nlane & fx.Int32(3)) == fx.Int32(0)
        group = col >> fx.Int32(5)
        d3 = group >> fx.Int32(3)
        d4 = (group >> fx.Int32(2)) & fx.Int32(1)
        d5 = group & fx.Int32(3)
        for i in range_constexpr((rows or self.tile_m) // rows_per_iter):
            row = fx.Int32(i * rows_per_iter) + mlane
            out_row = m_tile * fx.Int32(self.tile_m) + row
            row_byte = row * fx.Int32(self.inter)
            at = row * fx.Int32(columns) + tile_col
            ptr = fx.add_offset(self._pool_f32(), fx.make_int_tuple(at))
            frag = fx.make_view(
                fx.recast_iter(fx.Float32, ptr), fx.make_layout(8, 1)
            ).load()
            vals = [frag[j] for j in range_constexpr(8)]
            amax = (
                _quad_absmax(vals)
                if lean
                else _group_absmax(vals, (1, 2), fx.Int32(64))
            )
            e8m0, quant_scale = _e8m0_scale(amax)
            words = []
            for w in range_constexpr(2):
                sc = [vals[w * 4 + j] * quant_scale for j in range_constexpr(4)]
                # the second pack overwrites the high word: any seed gives the same word
                seed = sc[0].bitcast(fx.Int32) if lean else fx.Int32(0)
                packed = rocdl.cvt_pk_fp8_f32(T.i32, sc[0], sc[1], seed, 0)
                packed = rocdl.cvt_pk_fp8_f32(T.i32, sc[2], sc[3], packed, 1)
                words.append(fx.Int32(packed))
            d0 = out_row >> fx.Int32(5)
            d1 = (out_row >> fx.Int32(4)) & fx.Int32(1)
            d2 = out_row & fx.Int32(15)
            scale_at = (
                d0 * n32
                + d3 * fx.Int32(256)
                + d5 * fx.Int32(64)
                + d2 * fx.Int32(4)
                + d4 * fx.Int32(2)
                + d1
            )
            # one lane a group writes the scale: the others' store is out of range
            scale_at = is_writer.select(scale_at, fx.Int32(0x40000000))
            wt = dict(cache_modifier=WRITE_THROUGH, offset_is_bytes=True)
            byte = ((row_byte + col) // fx.Int32(8)) * fx.Int32(8)
            buffer_store(Vec.from_elements(words, fx.Int32), out_rsrc, byte, **wt)
            buffer_store(e8m0.to(fx.Int8), scale_rsrc, scale_at, **wt)
        wait_lds_barrier()
