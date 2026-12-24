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
"""The dispatch: each token's row, quantised once to fp8 1x32, to every rank that has one of its experts, by SDMA copies.

A row goes to a rank once, whatever the number of its experts there, into the run of that rank in the local send buffer
``S``; ``put_chunks`` copies the runs, chunk by chunk, to the same places of the peers' ``R``. A run is ordered by the
token's first expert on the rank (its smallest local id), so the rows expert ``e`` needs all lie in the prefix that ends
with ``e``'s group, and GEMM1 can start on the first experts while later chunks are in flight.

:func:`prepare_phase` is the sender: it places the tokens, stages the routes on their destinations, quantises the rows and
puts each run's first chunks; the comm workgroup puts the rest (:func:`post_rest_chunks`). A ready word, a 4-byte copy into
``landed[source]``, says how many chunks have landed.
"""

from dataclasses import dataclass

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T

from ._vendor import comm_ops
from ._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from ._vendor.tensor_shim import ptr_buf_tensor
from .device import (
    BAR_GROUP,
    BAR_STRIDE,
    THREADS,
    WAVES,
    WRITE_THROUGH,
    align,
    bar_groups,
    lane_value,
    row_scan_i32,
    tree_barrier,
    uniform_i64,
)

#: values an e8m0 scale covers; f32(1 / 448), fp8's largest value inverted
GROUP, _INV_FP8_MAX = 32, 0x3B124925
#: a ready word vouches only for bytes with at least this many bytes of its queue's copies behind them: part of a copy can
#: land after copies posted behind it (measured, not specified: README.md, "160 KB behind a word")
READY_MARGIN = 160 << 10
#: a ``need`` word: chunks in the low bits, from NEED_ROWS on the run's rows through the expert's group (``in_order``; else 0)
NEED_ROWS = 10
NEED_CHUNKS = (1 << NEED_ROWS) - 1


@dataclass(frozen=True)
class Arena:
    """Byte offsets inside the cco window ``[ S | R | tables ]``; identical on every rank.

    A row is ``hidden`` fp8 bytes and ``hidden / 32`` e8m0 scales, so one copy carries whole rows. ``S`` holds the rows I
    send, run ``d`` at ``S[d * cap]``; ``R`` the rows I receive, run ``s`` at ``R[s * cap]``: ``cap``, the most tokens of a
    rank, is the most rows of a run, so a sender writes at a fixed offset.
    """

    npes: int
    cap: int
    hidden: int
    chunk_rows: int
    topk: int
    experts_per_rank: int
    #: chunks of each run that the prepare puts itself
    early_chunks: int
    #: rows of a run's head chunks, before the ``chunk_rows`` ones: small, so the first experts' rows land early
    heads: tuple

    def bound(self, k):
        """First row of chunk ``k``."""
        hs = self.heads
        return sum(hs[:k]) + max(0, k - len(hs)) * self.chunk_rows

    @property
    def early_rows(self):
        """Rows of a run that must be quantised before its early chunks go."""
        return self.bound(self.early_chunks)

    def run_chunks(self, rows: int) -> int:
        """Chunks of a run of ``rows`` rows (in a kernel: ``chunks_for_rows``)."""
        heads = sum(1 for k in range(len(self.heads)) if rows > self.bound(k))
        return heads + max(0, -(-(rows - sum(self.heads)) // self.chunk_rows))

    @property
    def max_chunks(self):
        return self.run_chunks(self.cap)

    @property
    def row_bytes(self):
        return align(self.hidden + self.hidden // GROUP, 16)

    @property
    def n_rows(self):
        return self.npes * self.cap

    @property
    def off_r(self):
        return self.n_rows * self.row_bytes

    @property
    def max_routes(self):
        """Expert-major rows a rank can receive: one per (source token, k), and every expert's rows padded to an m-tile."""
        return self.n_rows * self.topk + self.experts_per_rank * 128

    @property
    def stage_routes(self):
        """The most routes of one source."""
        return self.cap * self.topk

    @property
    def off_rowmap(self):
        """``rowmap[r]``: the row of the window that expert-major row ``r`` reads (my own run in ``S``, the others' in
        ``R``). Written by the layout."""
        return self.off_r + self.n_rows * self.row_bytes

    @property
    def off_need(self):
        """``need[s * epr + e]``: the chunks of source ``s``'s run that hold the rows of my expert ``e``. Written by ``s``."""
        return self.off_rowmap + align(self.max_routes * 4, 128)

    @property
    def off_flags(self):
        """``flags[s]``: a running total, ``epr`` a call, once source ``s``'s routes and counts are here."""
        return self.off_need + align(self.npes * self.experts_per_rank * 4, 128)

    @property
    def off_stage(self):
        """``stage[s * stage_routes + j]``: source ``s``'s route ``j``, 4 words: local expert (from bit 8: its row's place in
        the expert's group + 1, ``in_order``), rowmap value, weight bits, srcmap."""
        return self.off_flags + align(self.npes * 4, 128)

    @property
    def off_scount(self):
        """``scount[s]``: source ``s``'s routes of this call."""
        return self.off_stage + self.npes * self.stage_routes * 16

    @property
    def off_landoff(self):
        """``landoff[p]``: where my return rows for rank ``p`` start in its return buffer: the routes it sends the ranks below
        me."""
        return self.off_scount + align(self.npes * 4, 128)

    @property
    def off_nchunks(self):
        """``nchunks[s]``: the chunks source ``s`` puts here in this call."""
        return self.off_landoff + align(self.npes * 4, 128)

    @property
    def off_landed(self):
        """``landed[s]``: the ready word: source ``s``'s chunks landed here, a running total."""
        return self.off_nchunks + align(self.npes * 4, 128)

    @property
    def off_sent(self):
        """``sent[d]``: my chunks put to rank ``d``, a running total."""
        return self.off_landed + align(self.npes * 4, 128)

    @property
    def off_vals(self):
        """``vals[d * max_chunks + c]``: the value of the ready word behind chunk ``c`` of my run for ``d``."""
        return self.off_sent + align(self.npes * 4, 128)

    @property
    def off_vbase(self):
        """``vbase[d]``: the ready word's value before this call's first chunk."""
        return self.off_vals + align(self.npes * self.max_chunks * 4, 128)

    @property
    def off_pad(self):
        """``pad``: every source's copy behind its run, before its last ready word; never read."""
        return self.off_vbase + align(self.npes * 4, 128)

    @property
    def total_bytes(self):
        return self.off_pad + READY_MARGIN

    @property
    def margin_rows(self):
        """Rows that hold ``READY_MARGIN`` bytes."""
        return -(-READY_MARGIN // self.row_bytes)

    @property
    def margin_cuts(self):
        """The most chunks whose ready word goes inside one chunk."""
        return -(-self.margin_rows // min(self.heads + (self.chunk_rows,)))

    def check(self):
        # GEMM1 reads ``S`` and ``R`` with signed 32-bit byte offsets
        if self.off_rowmap >= 1 << 31:
            raise ValueError("S and R take 2 GiB or more")
        if self.early_chunks < 1:
            raise ValueError("early_chunks must be positive")
        # a chunk starts on a cache line: a landed row's lines hold no byte of a chunk still in flight
        for h in (*self.heads, self.chunk_rows):
            if h <= 0 or h * self.row_bytes % 128:
                raise ValueError(f"{h} rows a chunk: must be a positive multiple of 8")


# --- the puts -------------------------------------------------------------------------------------------------------


def chunks_for_rows(n, arena):
    """The chunks a run of ``n`` rows is cut into."""
    CR, hs = arena.chunk_rows, arena.heads
    rest = n - fx.Int32(sum(hs))
    cnt = (rest > fx.Int32(0)).select(
        (rest + fx.Int32(CR - 1)) // fx.Int32(CR), fx.Int32(0)
    )
    for k in range_constexpr(len(hs)):
        cnt = cnt + (n > fx.Int32(arena.bound(k))).select(fx.Int32(1), fx.Int32(0))
    return cnt


def chunk_rows_of(c, n, arena):
    """Rows ``[lo, hi)`` of chunk ``c`` of a run of ``n`` rows."""
    CR, hs = arena.chunk_rows, arena.heads
    lo = fx.Int32(sum(hs)) + (c - fx.Int32(len(hs))) * fx.Int32(CR)
    end = lo + fx.Int32(CR)
    for k in range_constexpr(len(hs)):
        lo = (c == fx.Int32(k)).select(fx.Int32(arena.bound(k)), lo)
        end = (c == fx.Int32(k)).select(fx.Int32(arena.bound(k + 1)), end)
    return lo, (end < n).select(end, n)


def landed_addr(win, s, arena):
    """Address of ``landed[s]`` in my window (``win``: its address)."""
    return fx.Int64(win) + fx.Int64(arena.off_landed) + fx.Int64(s) * fx.Int64(4)


@comm_ops.traced
def put_chunks(sdma, win, peer, c0, c1, n, lane, *, rank, arena, ring=True):
    """One wave: copies chunks ``[c0, c1)`` of my run for ``peer`` (``n`` rows in all) and the ready words due among them.
    ``ring`` False: writes the packets only, ``commit`` rings the doorbell.

    Chunk ``k``'s ready word (4 bytes of ``vals`` into the peer's ``landed[rank]``) goes behind the first ``margin_rows`` rows
    past the chunk: the chunk with that row is put as two copies, the word between them. At most ``margin_cuts`` words go
    inside a chunk; the words due past the run's end give way to the last one, behind a copy of ``READY_MARGIN`` bytes into
    the peer's ``pad`` (a running total: it covers every chunk). Between two copies there is exactly one 4-byte copy, and none
    follows another: a chunk that ends in a copy is followed by the latest word again (``vbase`` before the first one), so
    every doorbell ends with one too.

    A chunk takes ``L`` lanes (piece, word, piece, .., the closing word), ``G`` chunks a group of one queue; the pad and the
    last word come behind the run's last chunk.
    """
    import mori.cco.device.flydsl as cco

    rb, cap = arena.row_bytes, arena.cap
    H, KC = arena.margin_rows, arena.margin_cuts
    L = 2 * KC + 2
    G = (64 - 2) // L
    n_ch = chunks_for_rows(n, arena)

    def word_at(k):
        """(the row behind which chunk ``k >= 0``'s word is due, the word's place in ``vals``)."""
        hi_k = chunk_rows_of(k, n, arena)[1]
        return hi_k + fx.Int32(H), fx.Int64(arena.off_vals) + (
            fx.Int64(peer) * fx.Int64(arena.max_chunks) + fx.Int64(k)
        ) * fx.Int64(4)

    for g in range(c0, c1, fx.Int32(G)):
        g = fx.Int32(g)
        g_end = (g + fx.Int32(G) < c1).select(g + fx.Int32(G), c1)
        c = g + lane // fx.Int32(L)
        sl = lane % fx.Int32(L)
        cc = (c < g_end).select(c, g)
        lo, hi = chunk_rows_of(cc, n, arena)
        # the pieces' bounds and the words that go inside chunk cc, earlier chunks first
        b = lo
        p_lo, p_hi, w_src = lo, hi, fx.Int64(0)
        act = (lane < fx.Int32(G * L)) & (c < g_end)
        oks, es = [], []
        for j in range_constexpr(KC):
            k = cc - fx.Int32(KC - j)
            q, ws = word_at((k >= fx.Int32(0)).select(k, fx.Int32(0)))
            ok = (k >= fx.Int32(0)) & (q > lo) & (q <= hi)
            # no piece of fewer than ``H`` rows behind a cut: the cut goes to the chunk's end
            q = (hi - q < fx.Int32(H)).select(hi, q)
            e = ok.select((q > b).select(q, b), b)
            oks.append(ok)
            es.append(e)
            # piece j (lane 2 j) ends at the cut; word j (lane 2 j + 1) behind it
            mine_p = sl == fx.Int32(2 * j)
            p_lo = mine_p.select(b, p_lo)
            p_hi = mine_p.select(e, p_hi)
            w_src = (sl == fx.Int32(2 * j + 1)).select(ws, w_src)
            b = e
        for j in range_constexpr(KC):
            # of two words at one place the later one
            keep = oks[j]
            if const_expr(j + 1 < KC):
                keep = keep & ~(oks[j + 1] & (es[j + 1] == es[j]))
            act = act & ((sl != fx.Int32(2 * j + 1)) | keep)
        last_p = sl == fx.Int32(2 * KC)
        p_lo = last_p.select(b, p_lo)
        # the closing word: the latest one posted by the chunk's end
        d_src = fx.Int64(arena.off_vbase) + fx.Int64(peer) * fx.Int64(4)
        for j in range_constexpr(KC + 1):
            k = cc - fx.Int32(KC + 1 - j)
            q, ws = word_at((k >= fx.Int32(0)).select(k, fx.Int32(0)))
            d_src = ((k >= fx.Int32(0)) & (q <= hi)).select(ws, d_src)
        is_dup = sl == fx.Int32(2 * KC + 1)
        w_src = is_dup.select(d_src, w_src)
        is_word = (sl % fx.Int32(2)) == fx.Int32(1)
        act = act & (is_dup.select(b < hi, is_word | (p_hi > p_lo)))
        t = lane - fx.Int32(G * L)
        tail = (g_end == n_ch) & (lane >= fx.Int32(G * L))
        is_pad = tail & (t == fx.Int32(0))
        _, wst = word_at(n_ch - fx.Int32(1))
        t_word = tail & (t == fx.Int32(1))
        word = (act & is_word) | t_word
        dst = word.select(
            fx.Int64(arena.off_landed + rank * 4),
            is_pad.select(
                fx.Int64(arena.off_pad),
                fx.Int64(arena.off_r + rank * cap * rb) + fx.Int64(p_lo) * fx.Int64(rb),
            ),
        )
        src = word.select(
            t_word.select(wst, w_src),
            is_pad.select(
                fx.Int64(0),
                (fx.Int64(peer) * fx.Int64(cap) + fx.Int64(p_lo)) * fx.Int64(rb),
            ),
        )
        nby = word.select(
            fx.Int64(4),
            is_pad.select(fx.Int64(READY_MARGIN), fx.Int64(p_hi - p_lo) * fx.Int64(rb)),
        )
        if act | t_word | is_pad:
            sdma.put(
                peer,
                win,
                dst,
                win,
                src,
                nby,
                0,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
                same_queue=True,
                aggregate=not ring,
            )


@comm_ops.traced
def post_rest_chunks(sdma, win, tid, cnt, *, rank, arena):
    """The comm workgroup, once every row is in ``S``: the chunks the prepare did not put, a wave a peer; ``cnt``: my runs'
    rows."""
    peer, lane = tid // fx.Int32(64), tid % fx.Int32(64)
    if (peer < fx.Int32(arena.npes)) & (peer != fx.Int32(rank)):
        n = cnt[peer]
        early, n_chunks = fx.Int32(arena.early_chunks), chunks_for_rows(n, arena)
        put_chunks(sdma, win, peer, early, n_chunks, n, lane, rank=rank, arena=arena)


# --- the quantisation -------------------------------------------------------------------------------------------------


def _load_group(x_rsrc, dword):
    """One group's 32 bf16 values: 4 loads of 16 bytes, not waited for."""
    return [
        buffer_load(x_rsrc, dword + fx.Int32(i * 4), vec_width=4, dtype=T.i32)
        for i in range(GROUP // 8)
    ]


def _quantize_group(loads):
    """The group of ``_load_group``'s ``loads``: its e8m0 scale and its 32 fp8 values (8 words)."""
    values, amax = [], fx.Float32(1e-10)
    for v in loads:
        v = fx.Vector(v).bitcast(fx.BFloat16).to(fx.Float32)
        amax = amax.maximumf(fmath.absf(v).reduce(ReductionOp.MAX))
        values += [v[i] for i in range(8)]
    # the smallest power of two that brings the largest value into fp8's range
    x = (amax * fx.Int32(_INV_FP8_MAX).bitcast(fx.Float32)).bitcast(fx.Int32)
    mantissa = x & fx.Int32(0x7FFFFF)
    exp = (x >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = (mantissa != fx.Int32(0)).select(exp + fx.Int32(1), exp)
    e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
    scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    scaled = [v * scale for v in values]
    words = []
    for i in range(0, GROUP, 4):
        packed = rocdl.cvt_pk_fp8_f32(T.i32, scaled[i], scaled[i + 1], fx.Int32(0), 0)
        packed = rocdl.cvt_pk_fp8_f32(T.i32, scaled[i + 2], scaled[i + 3], packed, 1)
        words.append(packed)
    return e8m0, words


#: a wave's LDS staging of one round, 64 groups of a row: the values (32 bytes a lane), then a word a lane with its scale
_ROUND_VALUES = 64 * GROUP
_ROUND_BYTES = _ROUND_VALUES + 64 * 4


def _swizzle_round(at, lane, e8m0, words):
    """A round's groups through LDS at ``at``, so that a store instruction of the wave covers 1024 consecutive bytes: lane
    ``l`` gets bytes ``16 l ..`` of each half of the round, and lanes below 16 the scales of groups ``4 l ..`` in a word.
    """
    scales = at + fx.Int64(_ROUND_VALUES)
    mine = at + fx.Int64(lane) * fx.Int64(GROUP)
    for i in range(8):
        comm_ops.store_i32_lds(mine + fx.Int64(i * 4), words[i])
    comm_ops.store_i32_lds(scales + fx.Int64(lane) * fx.Int64(4), e8m0)
    comm_ops.wait_lds_wave()

    def load(addr, i):
        return fx.Int32(comm_ops.load_i32_lds(addr + fx.Int64(i * 4)))

    pieces = []
    for half in range(2):
        piece = at + fx.Int64(half * 1024) + fx.Int64(lane) * fx.Int64(16)
        pieces.append(
            fx.Vector.from_elements([load(piece, i) for i in range(4)], fx.Int32)
        )
    # (lanes from 16 on: lane 0's scales, in range, unused)
    first = scales + fx.Int64(
        (lane < fx.Int32(16)).select(lane, fx.Int32(0))
    ) * fx.Int64(16)
    scale = fx.Int32(0)
    for i in range(4):
        scale = scale | ((load(first, i) & fx.Int32(0xFF)) << fx.Int32(8 * i))
    # the staging is reused by the next round
    comm_ops.wait_lds_wave()
    return pieces, scale


@comm_ops.traced
def _store_round(s_rsrc, pieces, scale, lane, value_byte, scale_byte, groups):
    """A swizzled round into ``S``, written through; ``groups``: those of it inside the row (a multiple of 8)."""
    wt = dict(cache_modifier=WRITE_THROUGH, offset_is_bytes=True)
    for half in range_constexpr(2):
        if (fx.Int32(half * 64) + lane) < groups * fx.Int32(2):
            at = value_byte + fx.Int32(half * 1024) + lane * fx.Int32(16)
            buffer_store(pieces[half], s_rsrc, at, **wt)
    if (lane < fx.Int32(16)) & (lane * fx.Int32(4) < groups):
        buffer_store(scale, s_rsrc, scale_byte + lane * fx.Int32(4), **wt)


# --- the prepare ----------------------------------------------------------------------------------------------------


class PrepareLds:
    """Byte offsets of the prepare's LDS. ``g``: a global expert, a counting-sort cell."""

    def __init__(self, arena: Arena, workers: int):
        experts = arena.npes * arena.experts_per_rank
        tokens = (arena.cap + workers - 1) // workers  # the most a worker owns
        self.max_tokens = tokens
        fields = (
            ("count", 4 * experts),  # this block's tokens of cell g
            ("base", 4 * experts),  # its share's first row
            ("placed", 4 * experts),  # its tokens placed
            ("cum", 4 * experts),  # the run's rows up to cell g
            ("last", 4),  # whether this block is the last to stage its routes
            ("rounds", WAVES * _ROUND_BYTES),  # ``_swizzle_round``, a wave each
            ("listed", 16),  # tokens in pass 1's and in pass 2's list
            # the lists: pass 1's from the front, pass 2's from the back
            ("tokens", 4 * tokens),
            ("rows", 4 * tokens * arena.npes),  # the tokens' rows by rank (-1: none)
            ("entries_at", 4 * arena.npes),  # the first entry for rank d
            ("entries", 16 * tokens * arena.topk),  # this block's routes, by rank
        )
        self.size = 0
        for name, n in fields:
            setattr(self, name, self.size)
            self.size += (
                n if name in ("count", "base", "placed", "cum") else align(n, 16)
            )


@comm_ops.traced
def prepare_phase(*, arena, rank, workers, short_runs, merge_rows, in_order, tid, bid, tokens, lds, win, at):  # fmt: skip
    """The sender's phase, as code of ``workers + 1`` blocks of 512 threads. Block 0 is the comm workgroup; worker ``w`` owns
    tokens ``w, w + workers, ..``. Returns ``at.qdone``'s value before this call (block 0): it grows by ``workers`` once every
    row is in ``S``.

    1. Placement, a counting sort by (rank, first expert there): the blocks count their tokens of each cell, meet, and each
       puts its tokens into its share of the cells. With ``short_runs`` every run goes as early chunks, in no order: no
       meeting, but the receiver waits for whole runs.
    2. Quantise pass 1, the tokens with a row in an early chunk; then the blocks meet, and block 0 puts the early chunks.
    3. Route staging: every route (token, k) to its destination's ``stage``, then ``need``; the last block writes the counts
       and raises the flags. The receiver's layout can start while this rank still quantises. ``short_runs``: ahead of 2.
    4. Quantise pass 2, the rest.

    A row is read and quantised once and stored into every run it is in, a round of 64 groups a work item.

    ``merge_rows`` (> 0: merged return rows, ``receive.MergeRule``): a route's srcmap word has a mark in bits 28-31:
    0 alone, n the final row of n deferred ones, 8 + j the deferred row j. ``in_order``: a route's first word has its row's
    place + 1 in the expert's group of the run, from bit 8, and ``need`` the run's rows through the group: the receiver
    orders an expert's rows as they land.

    ``lds``: address of ``PrepareLds`` bytes; ``win``: the window's handle; ``at``: the addresses of the inputs, counters and
    tables (``gemm1.build``). The counters ``hist`` and ``cursor`` are zero between calls; the barriers' are never reset.
    """
    import mori.cco.device.flydsl as cco

    npes, epr, cap, topk = arena.npes, arena.experts_per_rank, arena.cap, arena.topk
    experts = npes * epr
    L = PrepareLds(arena, workers)
    groups = arena.hidden // GROUP
    rounds = (groups + 63) // 64
    blocks = fx.Int32(workers + 1)
    second = (bar_groups(workers + 1) + 1) * BAR_STRIDE * 4
    first_bar, second_bar = fx.Int64(at.bar), fx.Int64(at.bar) + fx.Int64(second)
    wave, lane = tid // fx.Int32(64), tid % fx.Int32(64)

    def lw(field, i=0, stride=4):
        """Address of element ``i`` of an LDS field."""
        return (
            fx.Int64(lds) + fx.Int64(getattr(L, field)) + fx.Int64(i) * fx.Int64(stride)
        )

    def lld(addr):
        return fx.Int32(comm_ops.load_i32_lds(addr))

    def lst(addr, v):
        comm_ops.store_i32_lds(addr, v)

    def one_more(addr):
        return fx.Int32(comm_ops.atomic_add_lds(addr, fx.Int32(1)))

    def word(addr, i):
        return fx.Int64(addr) + fx.Int64(i) * fx.Int64(4)

    def reserve(addr, i, n):
        return fx.Int32(comm_ops.atomic_add_agent(word(addr, i), n))

    def store(addr, v):
        comm_ops.store_i32_global_system_monotonic(addr, v)

    # block 0 arms the call's counters: ``sig_base`` = the chunk totals so far, the flags' targets, the scheduler's words
    if bid == fx.Int32(0):
        expected = ptr_buf_tensor(at.expected, fx.Int32)
        if tid < fx.Int32(npes):
            store(word(at.sig_base, tid), fx.Int32(expected[tid]))
            i = fx.Int32(npes) + tid
            store(word(at.expected, i), fx.Int32(expected[i]) + fx.Int32(epr))
        for i in range_constexpr(len(at.zero)):
            first, n = at.zero[i]
            if tid < fx.Int32(n):
                store(word(at.sched, fx.Int32(first) + tid), fx.Int32(0))
    q0 = fx.Int32(0)
    if bid == fx.Int32(0):
        q0 = fx.Int32(comm_ops.load_i32_global_agent(fx.Int64(at.qdone)))

    ids = ptr_buf_tensor(at.ids, fx.Int32)
    rowpos = ptr_buf_tensor(at.rowpos, fx.Int32)
    cnt = ptr_buf_tensor(at.cnt, fx.Int32)
    hist = ptr_buf_tensor(at.hist, fx.Int32)
    cursor = ptr_buf_tensor(at.cursor, fx.Int32)

    # worker ``w`` owns tokens ``w + q * workers``, thread t of it those of q = t, t + 512, ..
    is_worker = bid != fx.Int32(0)
    worker = bid - fx.Int32(1)
    n_own = is_worker.select(
        (tokens - worker + fx.Int32(workers - 1)) // fx.Int32(workers), fx.Int32(0)
    )
    first_token = is_worker.select(worker + tid * fx.Int32(workers), tokens)
    token_step = fx.Int32(THREADS * workers)

    def token_of(q):
        return worker + q * fx.Int32(workers)

    def first_experts(t):
        """By rank: the smallest local expert of token ``t`` there, ``epr`` for none."""
        first = [fx.Int32(epr)] * npes
        for k in range_constexpr(topk):
            g = ids[t * fx.Int32(topk) + fx.Int32(k)]
            d = g // fx.Int32(epr)
            e = g - d * fx.Int32(epr)
            for r in range_constexpr(npes):
                hit = (g >= fx.Int32(0)) & (d == fx.Int32(r)) & (e < first[r])
                first[r] = hit.select(e, first[r])
        return first

    def cell(r, first):
        """The counting-sort cell of a row for rank ``r``; ``short_runs``: one a rank."""
        return fx.Int32(r * epr) + (fx.Int32(0) if short_runs else first)

    # --- 1. placement
    for g in range(tid, fx.Int32(experts), fx.Int32(THREADS)):
        lst(lw("count", g), fx.Int32(0))
        lst(lw("placed", g), fx.Int32(0))
    if tid < fx.Int32(2):
        lst(lw("listed", tid), fx.Int32(0))
    fx.barrier()
    for t in range(first_token, tokens, token_step):
        first = first_experts(t)
        for r in range_constexpr(npes):
            if first[r] < fx.Int32(epr):
                comm_ops.atomic_add_lds(lw("count", cell(r, first[r])), fx.Int32(1))
    fx.barrier()
    if const_expr(not short_runs):
        for g in range(tid, fx.Int32(experts), fx.Int32(THREADS)):
            # the counter's old value is this block's place in the cell
            n = lld(lw("count", g))
            taken = fx.Int32(0)
            if n > fx.Int32(0):
                taken = reserve(at.hist, g, n)
            lst(lw("base", g), taken)
        # atomics: nothing to release; nothing read after it can be in this L2 from before
        tree_barrier(first_bar, blocks, tid, bid)
        # wave r scans rank r's cells, one a lane
        if wave < fx.Int32(npes):
            run = fx.Int32(0)
            for c in range_constexpr((epr + 63) // 64):
                e = lane + fx.Int32(64 * c)
                g = wave * fx.Int32(epr) + e
                n = fx.Int32(0)
                if e < fx.Int32(epr):
                    n = hist[g]
                upto = row_scan_i32(n) + run
                if e < fx.Int32(epr):
                    lst(lw("base", g), upto - n + lld(lw("base", g)))
                    lst(lw("cum", g), upto)
                run = lane_value(upto, 63)
            if (bid == fx.Int32(0)) & (lane == fx.Int32(0)):
                cnt[wave] = run
        fx.barrier()
    else:
        for g in range(tid, fx.Int32(experts), fx.Int32(THREADS)):
            lst(lw("base", g), fx.Int32(0))
        fx.barrier()
        for g in range(tid, fx.Int32(experts), fx.Int32(THREADS)):
            n = lld(lw("count", g))
            if n > fx.Int32(0):
                taken = reserve(at.cursor, g, n)
                lst(lw("base", g), lld(lw("base", g)) + taken)
        fx.barrier()
    # every token's rows, and the token into the list of its quantise pass (one without a row into none)
    for t in range(first_token, tokens, token_step):
        first = first_experts(t)
        q = (fx.Int32(t) - worker) // fx.Int32(workers)
        n_rows, n_early = fx.Int32(0), fx.Int32(0)
        for r in range_constexpr(npes):
            pos = fx.Int32(-1)
            if first[r] < fx.Int32(epr):
                g = cell(r, first[r])
                slot = one_more(lw("placed", g))
                pos = lld(lw("base", g)) + slot
            rowpos[t * fx.Int32(npes) + fx.Int32(r)] = pos
            lst(lw("rows", q * fx.Int32(npes) + fx.Int32(r)), pos)
            n_rows = n_rows + (pos >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
            if const_expr(r != rank):
                early = (pos >= fx.Int32(0)) & (pos < fx.Int32(arena.early_rows))
                n_early = n_early + early.select(fx.Int32(1), fx.Int32(0))
        if n_rows > fx.Int32(0):
            early = n_early > fx.Int32(0)
            i = one_more(
                lw("listed") + fx.Int64(early.select(fx.Int32(0), fx.Int32(4)))
            )
            i = early.select(i, fx.Int32(L.max_tokens - 1) - i)
            lst(lw("tokens", i), q)
    # a block reads ``rowpos`` only from its own stores: no grid barrier
    rocdl.s_waitcnt(vmcnt=0)
    fx.barrier()

    # --- 2. and 4. quantise
    x_rsrc = create_buffer_resource_from_addr(fx.Int64(at.x))
    s_rsrc = create_buffer_resource_from_addr(
        fx.Int64(at.send), num_records_bytes=arena.n_rows * arena.row_bytes
    )

    def quantise(t, i, rows):
        """Round ``i`` of token ``t`` into its rows ``rows``."""
        g0 = fx.Int32(64) * i
        g = lane + g0
        # (past the last group: group 0, stored nowhere)
        g = (g < fx.Int32(groups)).select(g, fx.Int32(0))
        x_dword = t * fx.Int32(arena.hidden // 2) + g * fx.Int32(GROUP // 2)
        e8m0, words = _quantize_group(_load_group(x_rsrc, x_dword))
        staging = lw("rounds", wave, _ROUND_BYTES)
        pieces, scale = _swizzle_round(staging, lane, e8m0, words)
        for r in range_constexpr(npes):
            if rows[r] >= fx.Int32(0):
                row = (fx.Int32(r * cap) + rows[r]) * fx.Int32(arena.row_bytes)
                values = row + g0 * fx.Int32(GROUP)
                scales = row + fx.Int32(arena.hidden) + g0
                left = fx.Int32(groups) - g0
                _store_round(s_rsrc, pieces, scale, lane, values, scales, left)

    def quantise_pass(early):
        n = lld(lw("listed", 0 if early else 1))
        first = fx.Int32(0) if early else fx.Int32(L.max_tokens) - n
        n_items = n * fx.Int32(rounds)
        for i in range(wave, n_items, fx.Int32(WAVES)):
            i = fx.Int32(i)
            j = i // fx.Int32(rounds)
            q = lld(lw("tokens", first + j))
            rows = [
                lld(lw("rows", q * fx.Int32(npes) + fx.Int32(r)))
                for r in range_constexpr(npes)
            ]
            quantise(token_of(q), i - j * fx.Int32(rounds), rows)

    # --- 3. the routes

    def merge_mark(t, g):
        """The mark of token ``t``'s route to expert ``g``: of its routes to one other rank, by expert, the highest is final, the
        ``merge_rows`` below it are deferred, the rest go alone. A token that names an expert twice merges nothing.
        """
        gs = [ids[t * fx.Int32(topk) + fx.Int32(k)] for k in range_constexpr(topk)]
        dst = g // fx.Int32(epr)
        lower, higher, twice = fx.Int32(0), fx.Int32(0), fx.Int32(0)
        for a in range_constexpr(topk):
            same = (gs[a] >= fx.Int32(0)) & (gs[a] // fx.Int32(epr) == dst)
            lower = lower + (same & (gs[a] < g)).select(fx.Int32(1), fx.Int32(0))
            higher = higher + (same & (gs[a] > g)).select(fx.Int32(1), fx.Int32(0))
            for b in range_constexpr(a + 1, topk):
                equal = (gs[a] >= fx.Int32(0)) & (gs[a] == gs[b])
                twice = twice | equal.select(fx.Int32(1), fx.Int32(0))
        n = lower + higher
        n = (n < fx.Int32(merge_rows)).select(n, fx.Int32(merge_rows))
        ok = (dst != fx.Int32(rank)) & (twice == fx.Int32(0))
        final = ok & (higher == fx.Int32(0)) & (lower > fx.Int32(0))
        deferred = ok & (higher > fx.Int32(0)) & (higher <= fx.Int32(merge_rows))
        mark = deferred.select((fx.Int32(8) + n - higher) << fx.Int32(28), fx.Int32(0))
        return final.select(n << fx.Int32(28), mark)

    def place_mark(t, k, g):
        """``in_order``: the place + 1 of token ``t``'s row in expert ``g``'s group, from bit 8; 0: it is in an earlier expert's
        group, or the token names ``g`` twice."""
        d = g // fx.Int32(epr)
        before = lld(lw("cum", (g > fx.Int32(0)).select(g - fx.Int32(1), g)))
        before = (g == d * fx.Int32(epr)).select(fx.Int32(0), before)
        pos = rowpos[t * fx.Int32(npes) + d]
        twice = fx.Int32(0)
        for j in range_constexpr(topk):
            same = ids[t * fx.Int32(topk) + fx.Int32(j)] == g
            twice = twice | (same & (fx.Int32(j) < k)).select(fx.Int32(1), fx.Int32(0))
        own = (pos >= before) & (twice == fx.Int32(0))
        return own.select((pos - before + fx.Int32(1)) << fx.Int32(8), fx.Int32(0))

    def stage_routes():
        weights = ptr_buf_tensor(at.wts, fx.Float32)
        # read once, before any remote store: a load waits for the stores before it, a link round trip
        window = cco.CachedWindow(win)
        base, stride = window.base, window.stride

        def peer(p, off):
            return base + fx.Int64(p) * stride + fx.Int64(off)

        # this block's routes are numbered q * topk + k; per rank their count, first place and the ones taken, in the words
        # of ``count``
        n_routes = n_own * fx.Int32(topk)
        step = fx.Int32(THREADS)

        def count_at(d):
            return lw("count", d)

        def base_at(d):
            return lw("count") + fx.Int64(npes * 4) + fx.Int64(d) * fx.Int64(4)

        def slot_at(d):
            return lw("count") + fx.Int64(2 * npes * 4) + fx.Int64(d) * fx.Int64(4)

        if tid < fx.Int32(npes):
            lst(count_at(tid), fx.Int32(0))
            lst(slot_at(tid), fx.Int32(0))
        if tid == fx.Int32(0):
            lst(lw("last"), fx.Int32(0))
        fx.barrier()
        for r in range(tid, n_routes, step):
            r = fx.Int32(r)
            i = token_of(r // fx.Int32(topk)) * fx.Int32(topk) + r % fx.Int32(topk)
            g = ids[i]
            if g >= fx.Int32(0):
                comm_ops.atomic_add_lds(count_at(g // fx.Int32(epr)), fx.Int32(1))
        fx.barrier()
        # cursor[experts + d]: my routes for rank d in this call
        if tid < fx.Int32(npes):
            n = lld(count_at(tid))
            if n > fx.Int32(0):
                lst(base_at(tid), reserve(at.cursor, fx.Int32(experts) + tid, n))
            before = fx.Int32(0)
            for d in range_constexpr(npes - 1):
                before = before + (fx.Int32(d) < tid).select(
                    lld(count_at(d)), fx.Int32(0)
                )
            lst(lw("entries_at", tid), before)
        fx.barrier()
        for r in range(tid, n_routes, step):
            r = fx.Int32(r)
            i = token_of(r // fx.Int32(topk)) * fx.Int32(topk) + r % fx.Int32(topk)
            g = ids[i]
            if g >= fx.Int32(0):
                d = g // fx.Int32(epr)
                e = g - d * fx.Int32(epr)
                t = i // fx.Int32(topk)
                k = i - t * fx.Int32(topk)
                slot = one_more(slot_at(d))
                # my own rows are read from S, another rank's from its R
                run = (d == fx.Int32(rank)).select(
                    fx.Int32(rank * cap), fx.Int32(arena.n_rows + rank * cap)
                )
                weight = fx.Vector.from_elements([weights[i]], fx.Float32).bitcast(
                    fx.Int32
                )[0]
                source = (fx.Int32(rank * cap) + t) | (k << fx.Int32(24))
                if const_expr(merge_rows):
                    source = source | merge_mark(t, g)
                if const_expr(in_order):
                    e = e | place_mark(t, k, g)
                entry = lw("entries", lld(lw("entries_at", d)) + slot, 16)
                lst(entry, e)
                lst(entry + fx.Int64(4), run + rowpos[t * fx.Int32(npes) + d])
                lst(entry + fx.Int64(8), weight)
                lst(entry + fx.Int64(12), source)
        fx.barrier()
        # one 16-byte store an entry: a wave covers up to 1 KiB of consecutive bytes
        for d in range_constexpr(npes):
            n = lld(count_at(d))
            first = lld(lw("entries_at", d))
            place = lld(base_at(d))
            to = uniform_i64(peer(d, arena.off_stage + rank * arena.stage_routes * 16))
            rsrc = create_buffer_resource_from_addr(
                to, num_records_bytes=arena.stage_routes * 16
            )
            for j in range(tid, n, step):
                j = fx.Int32(j)
                entry = lw("entries", first + j, 16)
                v = [lld(entry + fx.Int64(c * 4)) for c in range_constexpr(4)]
                v = fx.Vector.from_elements(v, fx.Int32)
                buffer_store(
                    v,
                    rsrc,
                    (place + j) * fx.Int32(16),
                    cache_modifier=WRITE_THROUGH,
                    offset_is_bytes=True,
                )
        if const_expr(not short_runs):
            for g in range(worker, fx.Int32(experts), fx.Int32(workers)):
                g = fx.Int32(g)
                d = g // fx.Int32(epr)
                if tid == fx.Int32(0):
                    rows = lld(lw("cum", g))
                    need = chunks_for_rows(rows, arena)
                    if const_expr(in_order):
                        need = need | (rows << fx.Int32(NEED_ROWS))
                    e = g - d * fx.Int32(epr)
                    store(word(peer(d, arena.off_need), fx.Int32(rank * epr) + e), need)
        # written through: retired is in memory
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            # two levels of counters (``at.done``, never reset): the last block of the last group is the last block
            g = worker // fx.Int32(BAR_GROUP)
            n = fx.Int32(workers) - g * fx.Int32(BAR_GROUP)
            n = (n < fx.Int32(BAR_GROUP)).select(n, fx.Int32(BAR_GROUP))

            def arrive(line):
                addr = fx.Int64(at.done) + fx.Int64(line) * fx.Int64(BAR_STRIDE * 4)
                return fx.Int64(
                    comm_ops.atomic_add_agent(addr, fx.Int64(1))
                ) + fx.Int64(1)

            last = fx.Int32(0)
            if arrive(g) % fx.Int64(n) == fx.Int64(0):
                top = arrive(bar_groups(workers))
                last = (top % fx.Int64(bar_groups(workers)) == fx.Int64(0)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            lst(lw("last"), last)
        fx.barrier()
        if lld(lw("last")) > fx.Int32(0):
            publish(peer)

    def publish(peer):
        """The last block: the counts, then the flags, a lane a rank; what it needs is read before the first remote store."""
        if tid == fx.Int32(0):
            comm_ops.fence_agent_acquire()
        routes, rows = fx.Int32(0), fx.Int32(0)
        my_routes = fx.Int64(at.cursor) + fx.Int64(experts * 4)
        if tid < fx.Int32(npes):
            routes = reserve(my_routes, tid, fx.Int32(0))
            if const_expr(short_runs):
                rows = reserve(at.cursor, tid * fx.Int32(epr), fx.Int32(0))
            else:
                rows = lld(lw("cum", tid * fx.Int32(epr) + fx.Int32(epr - 1)))
        if const_expr(short_runs):
            # a receiver with a longer run of its own reads ``need``: my whole run, for each of its experts
            if tid < fx.Int32(64):
                for c in range_constexpr((experts + 63) // 64):
                    g = tid + fx.Int32(64 * c)
                    d = g // fx.Int32(epr)
                    d = (d < fx.Int32(npes)).select(d, fx.Int32(0))
                    n = fx.Int32(rocdl.ds_bpermute(T.i32, d * fx.Int32(4), rows))
                    if g < fx.Int32(experts):
                        e = fx.Int32(rank * epr) + g - d * fx.Int32(epr)
                        store(
                            word(peer(d, arena.off_need), e), chunks_for_rows(n, arena)
                        )
        if tid < fx.Int32(npes):
            d = tid
            # where my GEMM2 rows' owner d finds its own: my routes to the ranks below d other than me
            sent = (d != fx.Int32(rank)).select(routes, fx.Int32(0))
            land_off = fx.Int32(0)
            for p in range_constexpr(npes - 1):
                n = fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(p * 4), sent))
                land_off = land_off + (fx.Int32(p) < d).select(n, fx.Int32(0))
            store(peer(d, arena.off_scount) + fx.Int64(rank * 4), routes)
            store(peer(d, arena.off_landoff) + fx.Int64(rank * 4), land_off)
            n_chunks = (d != fx.Int32(rank)).select(
                chunks_for_rows(rows, arena), fx.Int32(0)
            )
            store(peer(d, arena.off_nchunks) + fx.Int64(rank * 4), n_chunks)
            store(word(my_routes, d), fx.Int32(0))
            # retired is a release: they were written through
            rocdl.s_waitcnt(vmcnt=0)
            comm_ops.atomic_add_system(
                peer(d, arena.off_flags) + fx.Int64(rank * 4), fx.Int32(epr)
            )

    # --- the early chunks

    def put_early(ring):
        """Comm wave p: this call's ready words for rank p, then its run's early chunks."""
        if (wave < fx.Int32(npes)) & (wave != fx.Int32(rank)):
            n = lld(lw("count", wave)) if short_runs else cnt[wave]
            n_chunks = chunks_for_rows(n, arena)
            early = fx.Int32(arena.early_chunks)
            early = (n_chunks < early).select(n_chunks, early)
            mine = fx.Int64(cco.Window(win).lsa_ptr(rank, 0))
            sent = word(mine + fx.Int64(arena.off_sent), wave)
            total = fx.Int32(comm_ops.load_i32_global_system(sent))
            for c in range(lane, n_chunks, fx.Int32(64)):
                c = fx.Int32(c)
                i = fx.Int64(wave) * fx.Int64(arena.max_chunks) + fx.Int64(c)
                store(word(mine + fx.Int64(arena.off_vals), i), total + c + fx.Int32(1))
            if lane == fx.Int32(0):
                store(sent, total + n_chunks)
                store(word(mine + fx.Int64(arena.off_vbase), wave), total)
            rocdl.s_waitcnt(vmcnt=0)
            sdma = cco.DevComm(at.dev_comm).sdma()
            put_chunks(
                sdma,
                win,
                wave,
                fx.Int32(0),
                early,
                n,
                lane,
                rank=rank,
                arena=arena,
                ring=ring,
            )

    if const_expr(short_runs):
        if bid != fx.Int32(0):
            stage_routes()
            quantise_pass(True)
        tree_barrier(second_bar, blocks, tid, bid)
    else:
        if bid != fx.Int32(0):
            quantise_pass(True)
            # the early rows are in memory: arrive, wait for nobody
            tree_barrier(second_bar, blocks, tid, bid, wait=False)
            stage_routes()
        else:
            # the packets now, the doorbells once every block has arrived
            put_early(False)
    if bid == fx.Int32(0):
        if const_expr(short_runs):
            # a run's rows: what the blocks reserved
            if tid < fx.Int32(npes):
                n = reserve(at.cursor, tid * fx.Int32(epr), fx.Int32(0))
                cnt[tid] = n
                lst(lw("count", tid), n)
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            put_early(True)
        else:
            tree_barrier(second_bar, blocks, tid, bid)
            if (
                (wave < fx.Int32(npes))
                & (wave != fx.Int32(rank))
                & (lane == fx.Int32(0))
            ):
                if cnt[wave] > fx.Int32(0):
                    cco.DevComm(at.dev_comm).sdma().commit(
                        wave, 0, coop=cco.CoopScope.THREAD
                    )
        # every block is done with them
        for g in range(tid, fx.Int32(experts), fx.Int32(THREADS)):
            hist[g] = fx.Int32(0)
            cursor[g] = fx.Int32(0)
    else:
        quantise_pass(False)
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm_ops.atomic_add_agent(fx.Int64(at.qdone), fx.Int32(1))
    return q0
