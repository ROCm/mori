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
"""GEMM2's constants, the marks and strides both sides of a table agree on, and its tables, built in LDS by every workgroup
from the receive layout's counts:

- :class:`RowTiles`: the row tiles (``BLOCK_M`` rows of one expert, never of two), found by number;
- :class:`Cells`: the rows by (expert, token rank), which give every row its place in the send buffer ``S``: a rank's run
  has the rows in the layout's order. No row carries its place.

An expert's rows are padded to whole m-tiles of ``TILE_M`` rows. The tables have a word an expert; with 65 to 128 experts a
lane holds two, l and 64 + l (``HALVES`` 2)."""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr, lds_vec_load
from ._vendor.waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .combine import RET_PROG_ROWS
from .device import lane_value, uniform_i32
from .dispatch import READY_MARGIN
from .receive import (
    DEFERRED_SHIFT,
    MERGE_MAX_TOKENS,
    RETURNED_MASK,
    all_rows,
    hot_expert,
)
from .tuning import Build, Layout

#: K of one MFMA step
BLOCK_K = 128
LDS_LIMIT_BYTES = 160 * 1024
#: int32 words between two chunks' completion counters: every item adds to one, and packed ones would share a cache line
CDONE_STRIDE = 32
#: the place of a row past the end of ``S``: it goes straight into its token rank's ``comb_inp``
DIRECT = -2
#: the srcmap word of a row: token (with its rank above ``log2(max_tok)``) in bits 0-23, k in 24-27, the merging mark above
TOK_MASK, K_SHIFT, K_MASK, MARK_SHIFT = 0x00FFFFFF, 24, 0xF, 28
#: ``late_claims``: the items of this many last rounds of tickets claim their next one in the epilogue
LATE_ROUNDS = 3
#: the fewest packets of its queue that a progress word trails
PROG_LAG = 8
#: the LDS tables of a tile's rows, globals of their own (``fused``): a row's place in ``S``, its srcmap word, its weight
ROW_TABLES = ("E_place", "E_src", "E_wts")
#: the cells' LDS table, int32 words (``gemm2_tables.Cells``): a record per (expert, rank), then one per rank
REC_W, PE_W = 4, 4


def cdone_words(rows: int) -> int:
    """int32 words of the chunk completion counters for a receive capacity of ``rows``."""
    return (rows // 16 + 3) * CDONE_STRIDE


class Config:
    """The constants of build ``b`` for a layer of ``shape``.

    An item is one GEMM2 tile: ``BLOCK_M`` rows of one expert (a row tile) by ``BLOCK_N`` columns, 256 x 256 or, ``b.wide``,
    128 x 512: the same MFMAs and LDS bytes. Its rows and columns are computed in two halves each.

    ``max_tok``: tokens a rank of a pass; ``out_rows``: rows of GEMM1's output buffer; ``layout``: the return window's
    (``combine.ReturnLayout``); ``b16``: bf16 return rows, else fp8 1x32; ``row_tiles``: (address, row tiles at most) of the
    row tiles' state (``device``); ``chunk_tiles``: m-tiles a completion counter. ``pkt_rows``: rows of a return
    packet; ``prog_rows``: rows of a run between two progress words, 0: none; ``dual``: packets alternate over both SDMA
    engines of a peer's link; ``queues``: the return's queues a peer.

    ``merge``: the layout's ``MergeRule`` or None; ``prologue_claims`` (fp8 rows): a rank that defers nothing in a call claims
    its tickets in the prologue. ``places`` (``b.spread``): the addresses of the scheduler's places and, with workgroups that
    leave GEMM1 early (else 0), of its count of listed m-tiles.
    """

    def __init__(self, shape: Layout, b: Build, *, rank, num_cu, max_tok, out_rows, layout, b16, row_tiles, chunk_tiles,
                 pkt_rows, prog_rows, dual, queues, merge, prologue_claims, places):  # fmt: skip
        self.npes, self.experts, self.N, self.K, self.topk = shape
        self.rank, self.layout = rank, layout
        self.max_tok, self.recv_cap, self.out_rows = (
            max_tok,
            self.npes * max_tok,
            out_rows,
        )
        self.LOG2_TOK = max_tok.bit_length() - 1
        self.TILE_M, self.CHUNK_TILES = b.tile_m, chunk_tiles
        self.B16, self.WIDE, self.PAD_SKIP = b16, b.wide, b.pad_skip
        self.STREAM_W2, self.LATE = b.stream_weights, b.late_claims
        self.EPI_CLAIMS = b.epilogue_claims
        self.ROW_TILES, self.MAX_ROW_TILES = row_tiles
        self.BLOCK_M, self.BLOCK_N = (128, 512) if b.wide else (256, 256)
        N = self.N
        assert self.K % 256 == 0 and N % self.BLOCK_N == 0
        assert layout.row_bytes == (2 * N if b16 else N + N // 32)
        assert not b.late_claims or (b.wide and not b.epilogue_claims)
        self.row_bytes = layout.row_bytes
        self.send_bytes = layout.send_rows * layout.row_bytes
        # S's end as an i32 of the same bits (byte offsets into S are unsigned: bf16 rows pass 2 GiB): no row's place
        self.send_end = self.send_bytes - ((self.send_bytes >> 31) << 32)
        self.comb_bytes = layout.slot_cap * layout.row_bytes
        #: 64-expert halves of the per-expert LDS rows: lane l holds expert l, and 64 + l with two
        self.HALVES = 1 if self.experts <= 64 else 2
        self.TAB_W = 64 * self.HALVES
        self._k_loop()
        self._epilogue()
        self._return(pkt_rows, prog_rows, dual, queues)
        self._merge(merge, prologue_claims)
        # a hot expert's row tiles go in the scheduler's order
        self.SPREAD = b.spread
        self.PLACES, self.LISTED = places
        assert not b.spread or self.BLOCK_M == b.tile_m
        # late claims: the row tiles of one round of tickets, and the tickets of the last rounds
        self.TQ = -(-(num_cu - 1) // (N // self.BLOCK_N))
        self.LATE_T = LATE_ROUNDS * (num_cu - 1)
        assert not self.LATE or self.TQ <= 64
        self._lds()

    def _k_loop(self):
        M, N, K = self.BLOCK_M, self.BLOCK_N, self.K
        self.K_ITERS = K // BLOCK_K
        # 16-row MFMA tiles of a wave, in an A half and in a W2 half; an accumulator each pair
        self.N_TILES_A, self.N_TILES_B = M // 64, N // 128
        self.N_ACCUMS = self.N_TILES_A * self.N_TILES_B
        # rows and columns of a half, and the rows of it a wave computes
        self.HALF_M, self.HALF_N = M // 2, N // 2
        self.A_GRP_ROWS, self.B_GRP_ROWS = self.N_TILES_A * 16, self.N_TILES_B * 16
        # LDS loads of a K step: 16 bytes a lane; fp4 weights are 64 bytes a row
        self.A_LOADS = self.HALF_M // 64
        self.B_LOADS = self.HALF_N * (BLOCK_K // 2) // (8 * 1024)
        self.A_LDS = self.HALF_M * BLOCK_K
        self.B_LDS = self.HALF_N * (BLOCK_K // 2)
        assert self.B_LOADS == (2 if self.WIDE else 1)

    def _epilogue(self):
        M, N = self.HALF_M, self.BLOCK_N
        # copy-out: a row is N / 16 lanes of 16 bytes, so a store has 4 or 2 rows; a wave copies M / 8 rows of a half
        self.ROW_LANES = N // 16
        self.ROWS_STORE = 64 // self.ROW_LANES
        self.WAVE_ROWS = M // 8
        self.STORES = self.WAVE_ROWS // self.ROWS_STORE
        self.SCALES = N // 32  # e8m0 bytes of an item's row
        # the stage holds a half's fp8 rows, 16 bytes further apart: the quant's ds_write_b32 hit different banks and the
        # rows stay 16-byte aligned
        self.STAGE_ROW = N + 16
        self.STAGE = 0 if self.B16 else M * self.STAGE_ROW
        assert self.STORES == 4 and M * N == 128 * 256
        # the quant's block-scale scratch: 256 bytes a wave and group pair, in B_lds_next_1
        assert self.B16 or 8 * 256 * (self.N_TILES_B // 2) <= self.B_LDS

    def _return(self, pkt_rows, prog_rows, dual, queues):
        # rows of a return packet; of a run between two progress words (0: none); queues, words of a step; queues with an
        # end signal: those any rank's kernel may use
        self.PKT_ROWS, self.PROG_ROWS, self.DUAL = pkt_rows, prog_rows, int(dual)
        self.NQ = self.NW = 1 + self.DUAL
        self.QUEUES = queues
        self.LAG = max(PROG_LAG, -(-READY_MARGIN // (pkt_rows * self.row_bytes)))
        assert dual < queues
        if prog_rows:
            assert prog_rows % pkt_rows == 0 and prog_rows >= RET_PROG_ROWS
            # no word below 0
            assert self.layout.send_rows >= pkt_rows * self.NW * self.LAG

    def _merge(self, rule, prologue):
        # J: deferred rows a final row takes, 0: no merging
        J = 0
        if rule is not None:
            J, self.DEFB_W, self.LINK_W = rule.rows, rule.deferred_at, rule.link_at
        self.MERGE, self.MERGE_FP8 = J, bool(J and not self.B16)
        bits = self.CHUNK_TILES * (self.N // self.BLOCK_N)
        # the lanes of a merged row (16 B each), rows a step, steps a round (a round's loads in flight at once)
        self.MRG_LANES = self.BLOCK_N // 8
        self.MRG_ROWS = 512 // self.MRG_LANES
        self.MRG_STEPS = max(1, 24 // (J + 1)) if J else 0
        # a deferred row leaves as bf16: with fp8 rows in two places of S, from their first MRG_ALIGN-byte line on
        self.MRG_PLACES = 2 if self.MERGE_FP8 else 1
        self.MRG_ALIGN = 256 if 2 * self.row_bytes >= 2 * self.N + 255 else 128
        # a rank that merges nothing in a call claims its tickets at the prologue
        self.MERGE_PRO = bool(self.MERGE_FP8 and prologue)
        if J:
            assert J <= 7 and not self.LATE and bits <= 63
            if self.topk * min(self.max_tok, MERGE_MAX_TOKENS) > RETURNED_MASK:
                raise ValueError(
                    f"merged return rows: a layout cell counts up to {RETURNED_MASK} rows, topk={self.topk} with "
                    f"{self.max_tok} tokens"
                )
            assert bits < CDONE_STRIDE * 4  # E_lkt: slot offset + bit
            if self.B16:
                # what the final rows' own copies need past the K loop's buffers
                own = self.BLOCK_M * 2 * self.BLOCK_N
                self.STAGE = max(0, own - 4 * (self.A_LDS + self.B_LDS))
        if self.MERGE_FP8:
            assert 2 * self.row_bytes >= 2 * self.N + self.MRG_ALIGN - 1

    def _lds(self):
        n_cells = self.experts * self.npes
        #: the cells' table: records at 0, then the ranks'
        self.PE_AT = n_cells * REC_W
        self.cells_bytes = (self.PE_AT + self.npes * PE_W) * 4
        #: rows of the row-tile table: 4, the half items' flags, the last round's order
        self.TAB_ROWS = 4 + int(self.WIDE) + int(self.LATE)
        J, M = self.MERGE, self.BLOCK_M
        used = (
            4 * (self.A_LDS + self.B_LDS)
            + self.STAGE
            + (0 if self.B16 else 128 * 8)
            + 3 * 256 * 4
            + self.TAB_ROWS * self.TAB_W * 4
            + ((2 * J + 1) * M * 4 + 32 if J else 0)
            + (2 * M * 4 if self.MERGE_FP8 else 0)
            + self.cells_bytes
            + 16  # E_ticket
        )
        assert used <= LDS_LIMIT_BYTES
        # merged fp8 rows: the final rows' own bf16 copies lie over the K loop's buffers and the stage, a half's behind its
        # copy-out; the first half's stay below the quant's scratch
        assert not self.MERGE_FP8 or (
            4 * (self.A_LDS + self.B_LDS) + self.STAGE >= M * 2 * self.BLOCK_N
            and self.HALF_M * 2 * self.BLOCK_N <= 4 * self.A_LDS + 3 * self.B_LDS
        )
        # the comm workgroup keeps an array of the experts' first places per wave in a K-loop buffer it never uses
        assert 8 * self.TAB_W * 4 <= self.A_LDS

    def acc(self, i, j):
        """The accumulator of row tile ``i`` and column tile ``j`` of a wave (16 x 16 each)."""
        return i * self.N_TILES_B + j


class Part:
    """A part of the phase: ``cf`` its :class:`Config`, ``ka`` the phase's arguments and ``n_blocks`` (items a row tile).

    FlyDSL's rewriter carries the base object of a method call made inside a dynamic ``if`` or loop as state, except
    ``self``; a namespace carried that way comes back as a copy. So parts reach each other through ``self``, and a call on
    a field of another object (``r.x.select(..)``) stays outside."""

    def __init__(self, cf: Config, ka: SimpleNamespace):
        self.cf, self.ka = cf, ka

    def lds(self, field):
        """The LDS address (i32) of a field."""
        struct = self.ka.rows if field in ROW_TABLES else self.ka.lds
        return fx.Int32(fx.ptrtoint(getattr(struct, field).ptr))


def lds_barrier():
    """Workgroup barrier for LDS only: unlike ``fx.barrier`` it never waits on vmcnt."""
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


# Stores go through these: a subscript store whose target names a variable of an enclosing function inside control flow
# makes FlyDSL's rewriter take that name for a local.


def st_i32(addr_i64, idx, v):
    """``((int32*)addr_i64)[idx] = v``"""
    global_typed_ptr(addr_i64, T.i32)[idx] = fx.Int32(v)


def st_i64(addr_i64, idx, v):
    """``((int64*)addr_i64)[idx] = v``"""
    global_typed_ptr(addr_i64, T.i64, 8)[idx] = fx.Int64(v)


def st_lds_i32(base_i32, idx, v):
    lds_typed_ptr(base_i32, T.i32)[idx] = fx.Int32(v)


def st_lds_v4(base_i32, byte_off, v):
    """Four i32 to LDS at ``byte_off`` (16-byte aligned) from ``base_i32``."""
    fx.ptr_store(v, lds_typed_ptr(base_i32, T.i32, align=16, byte_offset=byte_off))


def ld_lds_v4(base_i32, byte_off, dtype=fx.Int32, n=4):
    """``n`` 4-byte values from LDS at ``byte_off`` (aligned to their size) from ``base_i32``."""
    return Vec(
        lds_vec_load(base_i32, byte_off, Vec.make_type(n, dtype), dtype, align=4 * n)
    )


@flyc.jit
def spin_ge_from(addr_i64, cur0, val):
    """Spin until the i32 at ``addr_i64`` reaches ``val`` (a signed difference: call numbers wrap), from a first reading
    ``cur0``. System-scope relaxed loads: an acquire would invalidate the whole L2."""
    cur = fx.Int32(cur0)
    while (cur - fx.Int32(val)) < fx.Int32(0):
        rocdl.s_sleep(1)
        cur = fx.Int32(comm_ops.load_i32_global_system(addr_i64))
    return cur


def load_or2(a):
    """The i64 at ``a`` | the i64 behind it (agent scope)."""
    return fx.Int64(comm_ops.load_i64_global_agent(a)) | fx.Int64(
        comm_ops.load_i64_global_agent(a + fx.Int64(8))
    )


@flyc.jit
def spin_bit2_from(addr_i64, cur0, bit):
    """Spin until bit ``bit`` of :func:`load_or2` at ``addr_i64`` is set, from a first reading ``cur0``."""
    a = fx.Int64(addr_i64)
    cur = fx.Int64(cur0)
    while ((cur >> fx.Int64(bit)) & fx.Int64(1)) == fx.Int64(0):
        rocdl.s_sleep(1)
        cur = load_or2(a)
    return cur


def wait_consumed(w, peer, call, *, layout, rank):
    """Block until ``peer`` has finished reading the previous call's data from my sends."""
    comm_ops.spin_until_ge_i32_system(
        fx.Int64(w.lsa_ptr(rank, layout.off_done)) + fx.Int64(peer) * fx.Int64(4),
        call - fx.Int32(1),
        acquire=True,
    )


# --- the tables -------------------------------------------------------------------------------------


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
