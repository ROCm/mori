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
"""The device side of include/mori/metrics/call_record.hpp for the FlyDSL kernels: the same
block and the same records. What each piece is for is said there.
"""
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr.rocdl import ds_bpermute, readlane

from mori.jit.config import detect_wave_size

from . import _call_record as R
from . import flydsl_prims as P
from .flydsl_compat import (
    T,
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)

WAVE = detect_wave_size()

traced = ASTRewriter.transform


def lo32(v):
    return fx.Int32(_llvm_d.TruncOp(P._I32(), arith.unwrap(v), P._NUW()).res)


def hi32(v):
    return lo32(fx.Int64(v) >> fx.Int64(32))


def wide(v):
    return fx.Int64(_llvm_d.ZExtOp(P._I64(), arith.unwrap(v)).res)


def pack64(lo, hi):
    return wide(lo) | (wide(hi) << fx.Int64(32))


def _lane64(v, lane):
    """`v` of `lane`, a Python int, in every lane."""
    return pack64(
        fx.Int32(readlane(T.i32(), arith.unwrap(lo32(v)), lane)),
        fx.Int32(readlane(T.i32(), arith.unwrap(hi32(v)), lane)),
    )


def _down64(v, lane, by):
    at = arith.unwrap(((lane + by) & (WAVE - 1)) * 4)
    return pack64(
        fx.Int32(ds_bpermute(T.i32(), at, arith.unwrap(lo32(v)))),
        fx.Int32(ds_bpermute(T.i32(), at, arith.unwrap(hi32(v)))),
    )


def _load64(rsrc, at):
    return fx.Int64(buffer_load(rsrc, at, vec_width=1, dtype=T.i64()))


def _load32(rsrc, at):
    return fx.Int32(buffer_load(rsrc, at, vec_width=1, dtype=T.i32()))


@traced
def report(
    addr,
    npes,
    op,
    tokens,
    tag,
    handle,
    lane,
    t0,
    samples=0,
    topk=1,
    ids=None,
    counts=None,
    early=None,
):
    """EpCall::Report(), by one warp of the grid.

    A dispatch calls it before its block arrives on the grid barrier, or later with what
    `before_counts` loaded, `early`. `t0`: P.realtime() at the start of the kernel. `counts`:
    where this call leaves its counts, (address, how many), 8 bytes each with the count in the
    low half, for the next report; None: in the block."""
    b = create_buffer_resource_from_addr(addr)
    two, row = 2 * npes, R.row(npes)
    zero = fx.Int64(0)
    # Every load first, none waiting for another: behind the payload one round trip takes 5 us
    # and more. The arrays are padded, so every lane has an index to load.
    mine = handle * row + R.open_at(0, npes)
    h = _load64(b, lane)
    ends = [
        [
            _load64(b, lane + (R.end_at(o, npes) + r))
            for r in range(0, R.END_SLOTS, WAVE)
        ]
        for o in range(2)
    ]
    rows = range(0, two, WAVE)
    open_word = wide(handle)
    if const_expr(early is not None):
        opened = [wide(early[0])]
    elif const_expr(counts is None):
        opened = [_load64(b, mine + (lane + r)) for r in rows]
    else:
        open_word = fx.Int64(counts[0])
        # another kernel of the op may have run the last call, with counts of its own
        left = _lane64(h, R.OPEN)
        c = create_buffer_resource_from_addr(arith.select(left != 0, left, counts[0]))
        opened = [
            arith.select(
                (lane + r) < counts[1], wide(_load32(c, (lane + r) * 2)), fx.Int64(0)
            )
            for r in rows
        ]
    back = [_load64(b, lane + (r + R.BACK)) for r in rows]
    totals = [
        [_load64(b, lane + (r + R.total_at(o, npes))) for r in rows] for o in range(2)
    ]
    swapped = []
    if const_expr(op == 1):
        swapped = [
            _load64(
                b,
                mine
                + arith.select(
                    (lane + r) < npes,
                    lane + r + npes,
                    arith.select((lane + r) < two, lane + r - npes, fx.Int32(0)),
                ),
            )
            for r in rows
        ]
    seen = [
        [
            _load32(b, lane + (r + R.seen_at(op_, npes)))
            for r in range(0, npes + 1, WAVE)
        ]
        for op_ in range(2)
    ]
    own = [_load32(b, fx.Int32(R.seen_at(op_, npes) + npes)) for op_ in range(2)]
    if const_expr(early is not None):
        seen[0] = [early[1]]
        own[0] = fx.Int32(readlane(T.i32(), arith.unwrap(early[1]), npes))
    waited = [
        [
            _load64(b, lane + (r + R.waited_at(op_, npes)))
            for r in range(0, npes + 1, WAVE)
        ]
        for op_ in range(2)
    ]

    seq, start = _lane64(h, R.SEQ), _lane64(h, R.START)
    was = lo32(_lane64(h, R.OP)) & 1
    prev = lo32(_lane64(h, R.OPEN))
    # The latest end before this call: a block of this one may be done already.
    last = zero
    if const_expr(early is not None):
        last = arith.select((was == 0) & (prev == handle), early[2], zero)
    for k in range_constexpr(len(ends[0])):
        e = arith.select(was != 0, ends[1][k], ends[0][k])
        last = arith.select((e < t0) & (e > last), e, last)
    for by in range_constexpr(WAVE.bit_length() - 1):
        x = _down64(last, lane, WAVE >> (by + 1))
        last = arith.select(x > last, x, last)
    last = _lane64(last, 0)
    took = arith.select(last > start, last - start, zero)

    # How long before the end `at` was, and whether that is in the call: noted, and not by this
    # one already. A block may see a signal a moment before the reporting one starts.
    def ahead(at):
        return wide(lo32(last) - at)

    def within(at):
        return (at != 0) & (took != 0) & (ahead(at) <= took + R.EARLY)

    mask, words = _lane64(h, R.MASK), _lane64(h, R.RECW)
    ring = _lane64(h, R.RING)
    m = create_buffer_resource_from_addr(_lane64(h, R.MIRROR))
    rec = create_buffer_resource_from_addr(
        ring + ((seq + mask) & mask) * words * fx.Int64(4)
    )
    total = was * row + R.total_at(0, npes)
    if lane == 0:
        buffer_store(seq + 1, m, R.START)
    for k in range_constexpr(len(opened)):
        i = lane + k * WAVE
        if i < two:
            got = arith.select(was != 0, back[k], opened[k])
            if const_expr(counts is None):
                if (was == 0) & (prev != handle):
                    got = _load64(b, prev * row + i + R.open_at(0, npes))
            if seq != 0:
                v = got + arith.select(was != 0, totals[1][k], totals[0][k])
                buffer_store(v, b, total + i)
                buffer_store(v, m, total + i)
                buffer_store(lo32(got), rec, i + R.REC_COUNTS)
            if const_expr(op == 1):
                buffer_store(swapped[k], b, i + R.BACK)
    if seq != 0:
        h = h + arith.select(lane == was + R.CALLS, fx.Int64(1), zero)
        h = h + arith.select(lane == was + R.TICKS, took, zero)
        if lane >= R.CALLS:
            if lane < R.TICKS + 2:
                buffer_store(h, b, lane)
                buffer_store(h, m, lane)
        ready = arith.select(was != 0, own[1], own[0])
        for k in range_constexpr(len(seen[0])):
            i = lane + k * WAVE
            at = arith.select(was != 0, seen[1][k], seen[0][k])
            noted = within(at)
            if i <= npes:
                buffer_store(
                    arith.select(noted, at, fx.Int32(0)),
                    rec,
                    i + (R.REC_COUNTS + two),
                )
            if (i < npes) & noted & within(ready) & (ahead(ready) > ahead(at)):
                late = ahead(ready) - ahead(at)
                v = arith.select(was != 0, waited[1][k], waited[0][k]) + late
                buffer_store(v, b, was * npes + i + R.waited_at(0, npes))
                buffer_store(v, m, was * npes + i + R.waited_at(0, npes))
        if lane < 2:
            buffer_store(arith.select(lane == 0, lo32(last), hi32(last)), rec, lane + 6)
    near = (last != 0) & ((t0 - last) < _lane64(h, R.GAP))
    begun = arith.select(near, last, t0)
    now = create_buffer_resource_from_addr(ring + (seq & mask) * words * fx.Int64(4))
    if lane < 6:
        v32 = arith.select(lane == 0, lo32(seq + 1), fx.Int32(op))
        v32 = arith.select(lane == 2, tokens, v32)
        v32 = arith.select(lane == 3, tag, v32)
        v32 = arith.select(lane == 4, lo32(begun), v32)
        v32 = arith.select(lane == 5, hi32(begun), v32)
        buffer_store(v32, now, lane)
    if lane < 3:
        v64 = arith.select(
            lane == 0, seq + 1, arith.select(lane == 1, begun, fx.Int64(op))
        )
        buffer_store(v64, b, lane)
    if lane == R.OPEN:
        buffer_store(open_word, b, lane)
    if const_expr(samples > 0):
        # Two ids a word. Every (tokens / samples)-th token from a start that moves with the
        # clock; 0xffff past the last.
        src = create_buffer_resource_from_addr(ids)
        step = tokens // samples
        step = arith.select(step > 0, step, fx.Int32(1))
        first = (lo32(t0) & 0xFFFFFF) % step
        for w in range(lane, (samples * topk + 1) // 2, WAVE):
            word = fx.Int32(0)
            for half in range_constexpr(2):
                i = w * 2 + half
                tok = first + (i // topk) * step
                v = fx.Int32(0xFFFF)
                if tok < tokens:
                    v = _load32(src, tok * topk + i % topk) & 0xFFFF
                word = word | (v << (16 * half))
            buffer_store(word, now, w + (R.REC_COUNTS + two + npes + 1))
    if lane == 0:
        buffer_store(seq + 1, m, R.SEQ)


def has_early(npes):
    return 2 * npes <= WAVE


@traced
def before_counts(addr, npes, handle, lane):
    """What this dispatch stores over behind the barrier: its handle's counts and end, and the
    arrivals."""
    b = create_buffer_resource_from_addr(addr)
    opened = _load32(b, (handle * R.row(npes) + lane + R.open_at(0, npes)) * 2)
    at = _load32(b, lane + R.seen_at(0, npes))
    return opened, at, _load64(b, handle + R.end_at(0, npes))


@traced
def counted(addr, npes, handle, index, tokens):
    """A dispatch's count: index = pe for sent, npes + pe for received."""
    b = create_buffer_resource_from_addr(addr)
    buffer_store(wide(tokens), b, handle * R.row(npes) + index + R.open_at(0, npes))


def arrived(addr, npes, op, pe, clock):
    """When the signal of `pe` was seen; pe = npes: when this rank's own went out."""
    b = create_buffer_resource_from_addr(addr)
    buffer_store(lo32(clock), b, pe + R.seen_at(op, npes))


@traced
def combine_arrived(addr, npes, rank, pe, clock):
    """A combine: the flag of `pe` was seen; this rank's own goes up once its part is out."""
    arrived(addr, npes, 1, pe, clock)
    if pe == rank:
        arrived(addr, npes, 1, npes, clock)


def left(addr, npes, op, slot):
    """The clock, into the slot of a block that is done."""
    b = create_buffer_resource_from_addr(addr)
    buffer_store(P.realtime(), b, (slot & (R.END_SLOTS - 1)) + R.end_at(op, npes))


@traced
def block_left(addr, npes, bid, tid, block_num, every=8):
    """EpCallEnd of a combine, at the end of the kernel body."""
    second, last = min(1, block_num - 1), block_num - 1
    if (bid % every == 0) | (bid == second) | (bid == last):
        fx.barrier()
        if tid == 0:
            slot = arith.select(bid == second, fx.Int32(R.END_SLOTS - 2), bid // every)
            left(
                addr,
                npes,
                1,
                arith.select(bid == last, fx.Int32(R.END_SLOTS - 1), slot),
            )


def over(addr, npes, handle):
    """By one thread of a dispatch once every count is stored: its end."""
    b = create_buffer_resource_from_addr(addr)
    now = P.realtime()
    buffer_store(now, b, handle + R.end_at(0, npes))
    buffer_store(now, b, R.OVER)
