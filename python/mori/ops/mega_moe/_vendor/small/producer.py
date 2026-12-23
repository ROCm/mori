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
# This file is vendored from aiter, where it carries the notice below. It is
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (its arrive part from b5d9d1bac9), the
# dispatch. mori's: Dispatch.split, a token's row quantized and sent by all four waves.
"""The dispatch of the small-path kernel: producer workgroups quantize their tokens' rows and send them to the ranks
of their experts, straight into each expert's fixed slots.

A rank's window holds one row per source rank and token (sent once per destination), and per expert ``world * cap``
slots: a route takes the next one with a fetch-add on the destination's expert counter and writes its weight and its
row's index (the srcmap). Counters, slots and source flags have two halves by launch parity. Every store to a window
is written through and drained before the word that announces it, so no release fence is needed.

Arrival words (layouts of at most 64 experts a rank): each source also sends its counts per expert at the kernel's
entry, as words ``count | (epoch & tag mask) << _HDR_COUNT_BITS`` (every word is rewritten in every launch of its
parity, so a stale one has another tag), and writes the launch's epoch at a route's slot once the route's row,
scales, weight and srcmap word have landed. The plan can then come from the headers and a GEMM1 unit can wait for
its own rows only.
"""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from .. import comm_ops
from ..addr_buffer import load_at
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import lds_typed_ptr
from ..tensor_shim import buf_copy_store, ptr_buf_tensor
from .gemm_ring import NUM_WAVES
from .scatter import _SC0_SC1_CACHE
from .table import PEER_BASE_SLOTS, DispatchSlot

_HDR_COUNT_BITS = 13
_HDR_TAG_MASK = (1 << (32 - _HDR_COUNT_BITS)) - 1
# At most this many tokens a rank: each producer's token goes over all its waves (route j: wave j % NUM_WAVES).
_SPREAD_MAX_TOKENS = 4
# What a launch adds to a source flag. With at most DIRECT_DONE producers at work each adds its share itself (all
# positive, so the flag equals the expected value only once all landed); else the last producer stores the value.
SOURCE_DONE_STEP = 64
_DIRECT_DONE = 8


# --- a row's MXFP8 quantization ----------------------------------------------------------------


def _e8m0_round_up(local_max):
    # aiter quant_utils.emit_mx_e8m0_scale(mode=RoundUp) for FP8 E4M3 (1 / 448).
    working = fx.Float32(local_max) * fx.Int32(0x3B124925).bitcast(fx.Float32)
    working_i32 = working.bitcast(fx.Int32)
    mantissa = working_i32 & 0x7FFFFF
    biased_exp = (working_i32 >> 23) & 0xFF
    exp_field = (mantissa != 0).select(biased_exp + 1, biased_exp)
    return fx.min(fx.max(exp_field, 0), 0xFF).ir_value()


def _row_chunks(dim):
    """(1024-value chunks of a row, the last one's lanes: 64, or 32 where the row ends with half a chunk)."""
    assert dim % 512 == 0, "rows must be whole or half 1024-value wave chunks"
    return ceildiv(dim, 1024), 64 if dim % 1024 == 0 else 32


def _row_loads(row, lane, dim):
    """The bf16 loads of a whole row: lane l has values [1024 c + 16 l, + 16) of chunk c, in two halves (past the
    row in a half last chunk: lane l - 32's)."""
    chunks, tail = _row_chunks(dim)
    return [
        load_at(
            row,
            (lane & fx.Int32(31) if tail < 64 and c == chunks - 1 else lane)
            * fx.Int32(8)
            + fx.Int32(c * 512 + h * 4),
            fx.Int32,
            4,
        )
        for c in range(chunks)
        for h in range(2)
    ]


def _quantize_row(raw, lane, chunk_ids=None):
    """MXFP8 (E4M3, 1x32 E8M0 scales) of the bf16 chunks ``raw`` (two loads each; chunks 0 .. n - 1, or
    ``chunk_ids``): ``(i32x4 of FP8 a chunk, packed scale word)``. A 32-value scale group is a lane pair; lane w
    returns scale word w (groups 4 w .. 4 w + 3)."""
    values = []
    e8m0s = []
    for c in range_constexpr(len(raw) // 2):
        halves = [
            fx.Vector(raw[2 * c + h]).bitcast(fx.BFloat16).to(fx.Float32)
            for h in range(2)
        ]
        vals = [halves[h][e] for h in range(2) for e in range(8)]
        local_max = fx.Float32(1e-10)
        for v in vals:
            local_max = local_max.maximumf(v.maximumf(fx.Float32(0.0) - v))
        group_max = local_max.maximumf(local_max.shuffle_xor(fx.Int32(1), fx.Int32(64)))
        e8m0 = fx.Int32(_e8m0_round_up(group_max))
        words = []
        quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
        scaled = [v * quant_scale for v in vals]
        for word in range_constexpr(4):
            v = scaled[word * 4 : word * 4 + 4]
            packed = rocdl.cvt_pk_fp8_f32(T.i32, v[0], v[1], fx.Int32(0), 0)
            words.append(rocdl.cvt_pk_fp8_f32(T.i32, v[2], v[3], packed, 1))
        values.append(fx.Vector.from_elements(words, fx.Int32))
        e8m0s.append(e8m0)
    # Scale word w: chunk w // 8, lane pairs 8 (w % 8) + 2 k.
    word_chunk = lane >> fx.Int32(3)
    scale = fx.Int32(0)
    for c in range_constexpr(len(e8m0s)):
        word = fx.Int32(0)
        for k in range_constexpr(4):
            source_lane = (lane & fx.Int32(7)) * fx.Int32(8) + fx.Int32(2 * k)
            byte = fx.Int32(
                rocdl.ds_bpermute(T.i32, source_lane * fx.Int32(4), e8m0s[c])
            )
            word = word | (byte << fx.Int32(8 * k))
        chunk = fx.Int32(c) if chunk_ids is None else chunk_ids[c]
        scale = (word_chunk == chunk).select(word, scale)
    return values, scale


# --- count headers and arrival words -----------------------------------------------------------


def _hdr_tag(epoch):
    return (fx.Int32(epoch) & fx.Int32(_HDR_TAG_MASK)) << fx.Int32(_HDR_COUNT_BITS)


def _consume(value):
    """The loads after this may not be served before ``value``'s load returned."""
    _llvm.InlineAsmOp(
        None,
        [fx.Int32(value).ir_value()],
        "s_waitcnt vmcnt(0)",
        "v,~{memory}",
        has_side_effects=True,
    )


@flyc.jit
def read_count_headers(a_hdr, half, lane, npes, epr, epoch):
    """Lane e < epr: expert e's routes of this launch over all sources, once every header has the launch's tag (0 for
    the other lanes)."""
    tag = _hdr_tag(epoch)
    valid = lane < epr
    base = fx.Int64(a_hdr) + fx.Int64(
        half * fx.Int32(npes * epr) + valid.select(lane, fx.Int32(0))
    ) * fx.Int64(4)

    def load_all_sources():
        return fx.Vector.from_elements(
            [
                fx.Int32(comm_ops.load_i32_acquire(base + fx.Int64(s * epr * 4)))
                for s in range(npes)
            ],
            fx.Int32,
        )

    def stale(words):
        bad = fx.Int32(0)
        for s in range_constexpr(npes):
            bad = bad | ((words[s] & fx.Int32(-(1 << _HDR_COUNT_BITS))) != tag).select(
                fx.Int32(1), fx.Int32(0)
            )
        # Raw ballot: FlyDSL has no wave vote API.
        return fx.Int64(rocdl.ballot(T.i64, valid & (bad != fx.Int32(0)))) != fx.Int64(
            0
        )

    words = load_all_sources()
    while stale(words):
        rocdl.s_sleep(1)
        words = load_all_sources()
    total = fx.Int32(0)
    for s in range_constexpr(npes):
        total = total + (words[s] & fx.Int32((1 << _HDR_COUNT_BITS) - 1))
    return valid.select(total, fx.Int32(0))


@flyc.jit
def wait_rows(a_arrived, base, stride, rows, lane, epoch):
    """A wave returns once every slot base + i * stride, i < rows (<= 64, one lane each), holds this launch's epoch."""
    need = lane < rows
    addr = fx.Int64(a_arrived) + fx.Int64(
        base + need.select(lane, fx.Int32(0)) * stride
    ) * fx.Int64(4)

    def stale(word):
        return fx.Int64(
            rocdl.ballot(T.i64, need & (word != fx.Int32(epoch)))
        ) != fx.Int64(0)

    word = fx.Int32(comm_ops.load_i32_acquire(addr))
    while stale(word):
        rocdl.s_sleep(1)
        word = fx.Int32(comm_ops.load_i32_acquire(addr))
    _consume(word)


@flyc.jit
def send_count_headers(
    *,
    lds_base,
    addr_disp,
    hdr_off,
    addr_in_idx,
    i32_cur_tok,
    npes,
    epr,
    topk,
    rank,
    most_tok,
    old_epoch,
):
    """One workgroup: this rank's routes counted per global expert in LDS (``lds_base``), then each destination gets
    its epr counts as tagged words. The id loads are unrolled to ``most_tok`` tokens, so they go out back to back with the
    destinations' bases, behind the caller's load of ``old_epoch`` (the previous launch's).
    """
    threads = NUM_WAVES * 64
    experts = npes * epr
    tid = fx.thread_idx.x
    # the thread's global experts and their counts in LDS
    ex = [tid + fx.Int32(i * threads) for i in range(ceildiv(experts, threads))]
    words = [
        lds_typed_ptr(fx.Int32(lds_base) + b * fx.Int32(4), T.i32, align=4) for b in ex
    ]
    for i in range_constexpr(len(ex)):
        fx.ptr_store(fx.Int32(0), words[i])
    fx.barrier()
    limit = i32_cur_tok * fx.Int32(topk)
    n_iter = ceildiv(most_tok * topk, threads)
    in_range = [tid + fx.Int32(i * threads) < limit for i in range(n_iter)]
    ids = [
        load_at(
            addr_in_idx,
            in_range[i].select(tid + fx.Int32(i * threads), fx.Int32(0)),
            fx.Int32,
            1,
        )
        for i in range(n_iter)
    ]
    dests = [
        (b < fx.Int32(experts)).select(b, fx.Int32(0)) // fx.Int32(epr) for b in ex
    ]
    remotes = [
        load_at(addr_disp, fx.Int32(PEER_BASE_SLOTS[0]) + d, fx.Int64, 1) for d in dests
    ]
    for i in range_constexpr(n_iter):
        e = ids[i]
        if in_range[i] & (e >= fx.Int32(0)) & (e < fx.Int32(experts)):
            comm_ops.atomic_add_lds(
                fx.Int64(lds_base) + fx.Int64(e) * fx.Int64(4), fx.Int32(1)
            )
    fx.barrier()
    epoch = fx.Int32(old_epoch) + fx.Int32(1)
    row = (epoch & fx.Int32(1)) * fx.Int32(npes) + rank
    for i in range_constexpr(len(ex)):
        if ex[i] < fx.Int32(experts):
            count = fx.Int32(fx.ptr_load(words[i], result_type=T.i32))
            index = row * fx.Int32(epr) + ex[i] - dests[i] * fx.Int32(epr)
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(remotes[i])
                + fx.Int64(hdr_off)
                + fx.Int64(index) * fx.Int64(4),
                count | _hdr_tag(epoch),
            )


# --- tokens ------------------------------------------------------------------------------------


def _readlane_i64(v, lane):
    """The i64 ``v`` of lane ``lane``, wave-uniform."""
    # Raw v_readlane: FlyDSL has no lane-read API with a scalar result (fx.gpu.shuffle_idx is a ds_bpermute into a
    # VGPR, which would put every remote pointer the producer sends through back in VGPRs).
    lo = fx.Uint32(rocdl.readlane(T.i32, fx.Uint32(fx.Uint64(v)), lane))
    hi = fx.Uint32(rocdl.readlane(T.i32, fx.Uint32(fx.Uint64(v) >> 32), lane))
    return fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))


# fmt: off
class Dispatch(NamedTuple):
    """The producers' settings: ``npes`` ranks of ``epr`` experts, ``topk`` routes, at most ``max_tok`` tokens a rank
    and ``most_tok`` on this one, rows of ``dim`` values, ``blocks`` producers; ``peer_off``: byte offsets of a
    window's regions.

    ``split``: every wave takes its producer's token and quantizes and sends every NUM_WAVES-th 1024-value chunk of
    its row (a bucket of at most ``blocks`` tokens; a launch of more traps). Else a wave has a token of its own.
    ``uniform``: the table's pointers in SGPRs, so their buffer stores need no waterfall loop."""

    npes: int
    epr: int
    topk: int
    max_tok: int
    most_tok: int
    dim: int
    blocks: int
    peer_off: dict
    split: bool
    uniform: bool

    def spread(self, i32_cur_tok):
        """Whether every wave of a producer takes its token."""
        spread = i32_cur_tok <= fx.Int32(min(_SPREAD_MAX_TOKENS, self.blocks))
        return fx.Int32(1) == fx.Int32(1) if self.split else spread


class Inputs(NamedTuple):
    """The call's addresses the producers read, and its token count."""

    disp: object
    tok: object
    idx: object
    wts: object
    cur_tok: object


def load_token(d: Dispatch, inp: Inputs, slot, *, early, offset=0):
    """What this wave's token needs, its row quantized once. The token: ``slot + blocks * wave + offset``, or ``slot
    + offset`` on every wave (``Dispatch.spread``). Lane j < topk holds the token's route j: its expert, its
    destination's pointers and its weight; ``send``: the lane is the token's first route to its destination and
    sends the row there. No device branches, so it can run ahead of the payload loop: a wave without a token reads
    token 0's. ``early``: the row's loads go out first, through a scalar resource."""
    disp = ptr_buf_tensor(inp.disp, fx.Int64)

    def table(word):
        v = disp[fx.Int32(int(word))]
        return fx.Int64(comm_ops.wave_uniform_i64(v)) if d.uniform else v

    out = dict(producers_done=table(DispatchSlot.GROUP_DONE), ids=None)
    in_idx = ptr_buf_tensor(inp.idx, fx.Int32)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    if early:
        warp = fx.Int32(rocdl.readfirstlane(T.i32, warp))
    token = d.spread(inp.cur_tok).select(slot, slot + fx.Int32(d.blocks) * warp) + fx.Int32(offset)
    token = (token < inp.cur_tok).select(token, fx.Int32(0))
    raw = None
    if d.split:
        n_chunks, tail = _row_chunks(d.dim)
        ids, oks, lanes = [], [], []
        for i in range(ceildiv(n_chunks, NUM_WAVES)):
            # past the row: a duplicate that is not stored
            chunk = warp + fx.Int32(i * NUM_WAVES)
            ok = chunk < fx.Int32(n_chunks)
            ids.append(ok.select(chunk, warp))
            ln = lane
            if tail < 64:
                # a half last chunk: lanes 32.. repeat lanes 0..31's loads and store nothing
                half = chunk == fx.Int32(n_chunks - 1)
                ok = ok & (~half | (lane < fx.Int32(tail)))
                ln = half.select(lane & fx.Int32(tail - 1), lane)
            oks.append(ok)
            lanes.append(ln)
        row = inp.tok + fx.Int64(token) * fx.Int64(2 * d.dim)
        raw = [
            load_at(row, ln * fx.Int32(8) + chunk * fx.Int32(512) + fx.Int32(h * 4), fx.Int32, 4)
            for chunk, ln in zip(ids, lanes) for h in range(2)
        ]
        out.update(ids=ids, oks=oks)
    elif early:
        raw = _row_loads(inp.tok + fx.Int64(token) * fx.Int64(2 * d.dim), lane, d.dim)
    route = token * fx.Int32(d.topk) + (lane < fx.Int32(d.topk)).select(lane, fx.Int32(0))
    expert = in_idx[route]
    valid = (lane < fx.Int32(d.topk)) & (expert >= fx.Int32(0)) & (expert < fx.Int32(d.npes * d.epr))
    dest = valid.select(expert, fx.Int32(0)) // fx.Int32(d.epr)
    # Lane p loads rank p's window base; a route takes its destination's by a lane permute.
    word = fx.Int32(PEER_BASE_SLOTS[0])
    for p in range(1, len(PEER_BASE_SLOTS)):
        word = (lane == fx.Int32(p)).select(fx.Int32(PEER_BASE_SLOTS[p]), word)
    out["peer"] = disp[word]
    src = dest * fx.Int32(4)
    lo = fx.Uint32(rocdl.ds_bpermute(T.i32, src, fx.Uint32(fx.Uint64(out["peer"]))))
    hi = fx.Uint32(rocdl.ds_bpermute(T.i32, src, fx.Uint32(fx.Uint64(out["peer"]) >> 32)))
    base = fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))
    for name in ("rows", "scales", "wts", "srcmap", "running", "arrived"):
        if name in d.peer_off:
            out[name] = base + fx.Int64(d.peer_off[name])
    send = valid
    lane_dest = valid.select(dest, fx.Int32(-1))
    for j in range(d.topk - 1):
        # Raw v_readlane (scalar result), as _readlane_i64.
        dj = fx.Int32(rocdl.readlane(T.i32, lane_dest, j))
        send = send & ~((fx.Int32(j) < lane) & (dj == dest))
    if raw is None:
        raw = _row_loads(inp.tok + fx.Int64(token) * fx.Int64(2 * d.dim), lane, d.dim)
    values, scale = _quantize_row(raw, lane, out["ids"])
    out.update(expert=expert, valid=valid, send=send.select(fx.Int32(1), fx.Int32(0)), values=values, scale=scale,
        weight=load_at(inp.wts, route, fx.Float32, 1))
    return out


@flyc.jit
def _send_rows(d, tok, token, lane, spread, wave, rank):
    """A token's row and scales, once to each of its destinations, into the row of (this rank, the token) there.
    That place does not depend on the expert counters, so the row goes out before their fetch-adds and overlaps
    their round trip."""
    index = fx.Int64(rank * fx.Int32(d.max_tok) + token)
    scale_words = d.dim // 128
    for j in range_constexpr(d.topk):
        # Raw v_readlane (scalar result, a uniform branch), as _readlane_i64.
        send = fx.Int32(rocdl.readlane(T.i32, tok["send"], j)) != fx.Int32(0)
        if const_expr(not d.split):
            send = send & (~spread | (wave == fx.Int32(j % NUM_WAVES)))
        if send:
            row = ptr_buf_tensor(_readlane_i64(tok["rows"], j) + index * fx.Int64(d.dim), fx.Int32, unit_elems=4)
            for i in range_constexpr(len(tok["values"])):
                on = fx.Int32(1) == fx.Int32(1)
                if const_expr(d.split):
                    on = tok["oks"][i]
                elif const_expr(i == len(tok["values"]) - 1 and d.dim % 1024 != 0):
                    on = lane < fx.Int32(32)
                if on:
                    at = tok["ids"][i] * fx.Int32(64) if const_expr(d.split) else fx.Int32(i * 64)
                    buf_copy_store(row, lane + at, tok["values"][i], fx.Int32, unit_elems=4,
                        cache_modifier=_SC0_SC1_CACHE)
            has = fx.Int32(1) == fx.Int32(1)
            if const_expr(d.split):
                # the scale words of this wave's chunks
                has = (lane >> fx.Int32(3)) == tok["ids"][0]
                for i in range_constexpr(1, len(tok["ids"])):
                    has = has | (tok["oks"][i] & ((lane >> fx.Int32(3)) == tok["ids"][i]))
            if has & (lane < fx.Int32(scale_words)):
                scales = ptr_buf_tensor(_readlane_i64(tok["scales"], j) + index * fx.Int64(scale_words * 4), fx.Int32)
                buf_copy_store(scales, lane, tok["scale"], cache_modifier=_SC0_SC1_CACHE)


@flyc.jit
def send_tokens(d, inp, slot, *, early, first, rank, parity, expected, arrive_epoch=None):
    """A producer's tokens: each row once to every destination, a slot, weight and srcmap word for every route, then
    the source flags. ``first``: this wave's first token, loaded ahead (:func:`load_token`). ``parity``: the half of
    the destinations' counters and slots. ``arrive_epoch``: the launch's epoch, for the arrival words; the source
    flag does not wait for them."""
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    slots = d.npes * d.max_tok
    spread = d.spread(inp.cur_tok)
    if const_expr(d.split):
        if inp.cur_tok > fx.Int32(d.blocks):
            comm_ops._device_trap()
    wave = fx.Int32(rocdl.readfirstlane(T.i32, warp))
    own_lane = ~spread | ((lane % fx.Int32(NUM_WAVES)) == warp)
    # A round is a loop of at most one trip; the rounds past the first load their token in it.
    for rr in range_constexpr(ceildiv(d.most_tok, d.blocks * NUM_WAVES)):
        offset = rr * d.blocks * NUM_WAVES
        token = spread.select(slot, slot + fx.Int32(d.blocks) * warp) + fx.Int32(offset)
        for source_token in range(token, inp.cur_tok, fx.Int32(d.max_tok)):
            if const_expr(rr == 0):
                tok = first
            else:
                tok = load_token(d, inp, slot, early=early, offset=offset)
            _send_rows(d, tok, source_token, lane, spread, wave, rank)
            # Lane j counts and publishes route j.
            expert = tok["valid"].select(tok["expert"], fx.Int32(0))
            local_expert = expert - expert // fx.Int32(d.epr) * fx.Int32(d.epr)
            counter = local_expert + parity * fx.Int32(d.epr)
            place = fx.Int32(0)
            if tok["valid"] & own_lane:
                place = fx.Int32(comm_ops.atomic_add_system(
                    tok["running"] + fx.Int64(counter) * fx.Int64(4), fx.Int32(1)))
            meta_row = local_expert * fx.Int32(slots) + place + parity * fx.Int32(d.epr * slots)
            if tok["valid"] & own_lane & (place < fx.Int32(slots)):
                weight = fx.Vector.from_elements([tok["weight"]], fx.Float32).bitcast(fx.Int32)[0]
                source = (rank * fx.Int32(d.max_tok) + source_token) | (lane << fx.Int32(24))
                comm_ops.store_i32_global_system_monotonic(
                    tok["wts"] + fx.Int64(meta_row) * fx.Int64(4), weight)
                comm_ops.store_i32_global_system_monotonic(
                    tok["srcmap"] + fx.Int64(meta_row) * fx.Int64(4), source)
            if const_expr(arrive_epoch is not None):
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                if spread:
                    # The token's rows leave from every wave.
                    fx.barrier()
                if tok["valid"] & own_lane & (place < fx.Int32(slots)):
                    comm_ops.store_i32_global_system_monotonic(
                        tok["arrived"] + fx.Int64(meta_row) * fx.Int64(4), arrive_epoch)
    # Lane p has rank p's window base.
    flags = first["peer"] + fx.Int64(d.peer_off["count_done"])
    if const_expr(arrive_epoch is None):
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    # At most _DIRECT_DONE producers with tokens: each adds its share (active - 1 ones and a remainder).
    publish_last = warp == fx.Int32(0)
    active = (inp.cur_tok < fx.Int32(d.blocks)).select(inp.cur_tok, fx.Int32(d.blocks))
    active = (active > fx.Int32(1)).select(active, fx.Int32(1))
    direct = active <= fx.Int32(_DIRECT_DONE)
    if direct:
        if warp == fx.Int32(0):
            if slot < active:
                if lane < fx.Int32(d.npes):
                    share = (slot == fx.Int32(0)).select(fx.Int32(SOURCE_DONE_STEP + 1) - active, fx.Int32(1))
                    flag = parity * fx.Int32(d.npes) + rank
                    comm_ops.atomic_add_system(flags + fx.Int64(flag) * fx.Int64(4), share)
    publish_last = publish_last & ~direct
    # Else the last producer stores the flags: the others drained their stores before their count.
    if publish_last:
        done_lane = fx.Int32(0)
        if lane == fx.Int32(0):
            done_lane = fx.Int32(comm_ops.atomic_add_agent(first["producers_done"], fx.Int32(1)))
        done = fx.Int32(rocdl.readlane(T.i32, done_lane, 0))
        if done == fx.Int32(d.blocks - 1):
            if lane < fx.Int32(d.npes):
                flag = parity * fx.Int32(d.npes) + rank
                comm_ops.store_i32_global_system_monotonic(flags + fx.Int64(flag) * fx.Int64(4), expected)
# fmt: on
