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
"""What the parts of the GEMM2 phase (``gemm2``) share: the build's constants, the marks and strides both sides of a table
agree on, and small device helpers."""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)
from .combine import RET_PKT_ROWS, RET_PROG_ROWS
from .dispatch import READY_MARGIN
from .layouts import Layout
from .receive_layout import MERGE_MAX_TOKENS, RETURNED_MASK
from .tuning import Build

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
#: the fewest packets of its queue that a progress word trails and a completion packet follows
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
    row tiles' state (:mod:`.row_tiles`); ``chunk_tiles``: m-tiles a completion counter. ``pkt_rows``: rows of a return
    packet; ``prog_rows``: rows of a run between two progress words, 0: none; ``dual``: packets alternate over both SDMA
    engines of a peer's link.

    ``merge``: the layout's ``MergeRule`` or None; ``prologue_claims`` (fp8 rows): a rank that defers nothing in a call claims
    its tickets in the prologue. ``places`` (``b.spread``): the addresses of the scheduler's places and, with workgroups that
    leave GEMM1 early (else 0), of its count of listed m-tiles.
    """

    def __init__(self, shape: Layout, b: Build, *, rank, num_cu, max_tok, out_rows, layout, b16, row_tiles, chunk_tiles,
                 pkt_rows, prog_rows, dual, merge, prologue_claims, places):  # fmt: skip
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
        self.ROW_TILES, self.MAX_ROW_TILES = row_tiles
        self.BLOCK_M, self.BLOCK_N = (128, 512) if b.wide else (256, 256)
        N = self.N
        assert self.K % 256 == 0 and N % self.BLOCK_N == 0
        assert layout.row_bytes == (2 * N if b16 else N + N // 32)
        assert not b.late_claims or b.wide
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
        self._return(pkt_rows, prog_rows, dual)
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

    def _return(self, pkt_rows, prog_rows, dual):
        # rows of a return packet; of a run between two progress words (0: none); queues, words of a step
        self.PKT_ROWS, self.PROG_ROWS, self.DUAL = pkt_rows, prog_rows, int(dual)
        self.NQ = self.NW = 1 + self.DUAL
        self.LAG = max(PROG_LAG, -(-READY_MARGIN // (pkt_rows * self.row_bytes)))
        assert 1 <= pkt_rows <= RET_PKT_ROWS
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
