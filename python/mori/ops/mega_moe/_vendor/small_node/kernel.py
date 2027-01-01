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
# reproduced here as the upstream attribution; the MIT grant above is mori's,
# and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors
# Modified from aiter 095b681f9 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (the kernel, cut to what the node
# layers use). mori's: the relay and the return, the relayed-first order, the column parts.
"""The node layer of a small internode call: quantization, dispatch, GEMM1, GEMM2 and combine in one launch over the 8
ranks of a node, with the relay (the peer node's rows, read from the wire as they land) and the return of their sums.

Workgroups 1 .. ``PRODUCERS`` send this rank's rows: each once to every rank with one of its experts, into the row of
(source rank, token) there, and for every route a slot of its expert (an index into those rows, a weight). Once every
source is done a workgroup builds the plan, the experts' rows in m-tiles, in its own LDS, and claims GEMM1 units of its
XCD's slice, then GEMM2 units, whose rows go to their tokens' ranks. The combine sums a token's rows, 512 columns at a
time as every rank finishes them; a relayed token's sum goes to the rail window, from where the first workgroups post it.

There is no launch handshake: a rank enters launch N + 1 only once every peer has entered launch N (its plan waits for all
sources) and finished launch N - 1. So whatever a launch writes in a peer's window before its own plan (counters, slots,
source flags) has two halves by the launch's parity. The last workgroup zeroes the launch's counters and leaves its epoch.
"""

import functools
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...internode import rail
from ...route_state import fast_eplb_resolve_id
from ...internode.rail import (
    ID_UNSET,
    LAND_SPIN,
    PART,
    WT,
    at,
    count_late,
    flag,
    rows_of,
)
from .. import comm_ops
from ..buffer_ops import buffer_store, create_buffer_resource_from_addr
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import lds_typed_ptr
from ..small.combine import Stage2Meta, p2p_scatter_epilog
from ..small.gemm_ring import (
    NUM_WAVES,
    TILE_N,
    make_ring_gemm1,
    make_ring_gemm2,
    ring_lds_bytes,
)
from ..small.kernel import _interleaved_rows
from ..small.producer import _quantize_row, _readlane_i64, _row_loads
from ..tensor_shim import buf_copy_load, launcher, ptr_buf_tensor
from ..waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32, load_at, store_at
from .config import CHUNKS, CUT, PRODUCERS, QPS, WORLD

CM = 17  # sc0 sc1: past the caches, or written through
CUS, THREADS = 256, 64 * NUM_WAVES
TILE, HALF = (
    64,
    32,
)  # rows of an m-tile; an expert's only one of at most half of them has a body of its own
G2_COLS = 128  # hidden columns of a GEMM2 unit
GROUP = 512  # columns of a return group
#: workgroups that reduce at most
REDUCERS = 256
#: a launch of at most this many tokens spreads each over its producer's waves (route j: wave j % NUM_WAVES)
SPREAD_TOKENS = 4
#: weight steps ahead and activation stages of GEMM1, stages of GEMM2
RING = 2, 4, 6
#: the same of a pair of m-tiles' GEMM1
PAIR_RING = 1, 3
#: relayed_first: workgroups that reduce the relayed tokens first
RF_REDUCERS = 128
#: ``early``: workgroups below this one leave GEMM2 to the others and reduce
EARLY_REDUCERS = 264
#: relayed_first: routes of a rank to an expert that add to its counter themselves; the last producer adds the others at
#: once
DIRECT_ROUTES = 16
#: routed rows of a rank, or rows of its largest expert, from which its GEMMs read their weights through the cache
CACHED_W_ROWS, HOT_EXPERT_ROWS = 2560, 256
#: bit of the plan word that says so, past the rows
PLAN_CACHED_W = 29
#: the token rows end below this byte offset (a constant bound keeps the activations' buffer resource scalar)
TOKEN_ROWS_END = (1 << 31) - (1 << 16)


class DispatchSlot(IntEnum):
    """The kernel's table of addresses, one a runtime, row count and layer."""

    # tables of the peers' addresses
    P2P_TOKEN = 0
    P2P_SCALE = 1
    P2P_WEIGHT = 2
    P2P_SRCMAP = 3
    P2P_RUNNING = 4
    P2P_COUNT_DONE = 5
    P2P_COMB_INP = 6
    P2P_XDB = 7
    # this rank's window
    RUNNING = 8  # rows an expert (relayed_first: a class, expert and source)
    COUNT_DONE = 9  # source flags: the launch's epoch (relayed_first: then those of the own rows)
    STIDS = 10  # slots: source rank * cap + token | route << 24
    SWEIGHTS = 11
    COMB_INP = 12
    XDB = 13  # return groups finished: byte p of word g is peer p's (relayed_first: from word 16 on the relayed rows')
    # this rank's own words, 0 at a launch's entry but the epoch
    LAUNCH_EPOCH = 14
    WORK_HEAD = 15  # by XCD, 16 words: claims and counts of cut m-tiles
    GROUP_DONE = 16  # producers done
    G2_CNT = 17
    G2_READY = 18  # epoch of an m-tile's finished GEMM1
    SEND_CNT = 19  # relayed_first: this rank's routes by class and expert, and producer waves past their own tokens
    RS_CNT = 20  # GEMM2 units by return group
    FS_CNT = 21  # cut: producers past the first column part
    FC_CNT = 22  # combine tickets
    # buffers, W2 and its scales, the relay's descriptor
    G1_Q = 23
    G1_QS = 24
    OUT = 25
    W2 = 26
    W2_SCALE = 27
    RELAY = 28
    PHYS_CNT = 29  # 16-slot ring of epoch-tagged int64 received rows per local expert
    ROUTE_STATE = 30  # per-node 8-rank RouteState buffer pointer (0 = disabled)


class Relay(IntEnum):
    """The words (int64) of the relay's descriptor. Rows [FIRST, rows) are the peer's."""

    FIRST = 0
    WORDS = 1  # the peer's generation words of the exchange, and PART further on of its part 1
    GENS = 2  # this rank's generations: the peer posts as often
    XQ = 3  # the landed wire and its scales, by token
    XS = 4
    IDS = 5  # its ids and weights, by token
    WTS = 6
    LATE = 7
    SUMS = 8  # the relayed tokens' sums, chunk-major in a QP's rows, and their counts by QP and group
    CNT = 9
    RET_GENS = 10
    RET_REQS = 11
    FDESC = 12
    O_SUMS = 13  # window offsets: the sums here and at the peer, the return's words
    D_SUMS = 14
    RET_WORDS = 15


CNT_STRIDE = 128  # bytes between the QPs' counts


# fmt: off
def _i32(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, v))


def _any(cond):
    """Whether ``cond`` holds in a lane of the wave."""
    return fx.Int64(rocdl.ballot(T.i64, cond)) != fx.Int64(0)


def _drained():
    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)


def _lds_i32(byte):
    return lds_typed_ptr(fx.Int32(byte), T.i32, align=4)


# --- the relay ----------------------------------------------------------------------------------------------------


def _word(rl, i):
    """Word ``i`` of the descriptor at ``rl``, or of its words loaded ahead."""
    return rl[i] if isinstance(rl, tuple) else fx.Int64(ptr_buf_tensor(rl, fx.Int64)[fx.Int32(int(i))])


@flyc.jit
def _spin(addr, val):
    cur = fx.Int64(comm_ops.load_i64_acquire(addr))
    while cur < fx.Int64(val):
        rocdl.s_sleep(1)
        cur = fx.Int64(comm_ops.load_i64_acquire(addr))


@flyc.jit
def _wait_words(rl, tok, lane, rows, chunks, lean):
    """A relayed token's wave waits for its words: its QP's of part 0 (lane 0) and, of part 1, its row chunk's (``chunks``
    a QP) or its QP's first column part's (lane 32). ``lean``: no acquire, the reads of the token go past the caches."""
    first = fx.Int32(_word(rl, Relay.FIRST))
    if (tok >= first) & ((lane & fx.Int32(31)) == fx.Int32(0)):
        c = (rows - first + fx.Int32(QPS - 1)) // fx.Int32(QPS)
        q = (tok - first) // c
        chunk = q * fx.Int32(chunks) + (tok - first - q * c) // ((c + fx.Int32(chunks - 1)) // fx.Int32(chunks))
        part1 = lane == fx.Int32(32)
        part = part1.select(fx.Int64(PART), fx.Int64(0))
        gen = comm_ops.load_i64_global(at(_word(rl, Relay.GENS) + part, q, 8))
        _spin(at(_word(rl, Relay.WORDS) + part, part1.select(chunk, q), 8), gen)
        if const_expr(not lean):
            comm_ops.fence_system_acquire()


@flyc.jit
def _landed(rl, load):
    """The values of ``load()`` = (values, whether this lane still holds a sentinel), loaded again until no lane of the
    wave does (bounded, counted)."""
    v, unset = load()
    if _any(unset):
        polls, wait = fx.Int32(0), fx.Int32(1)
        while wait != fx.Int32(0):
            rocdl.s_sleep(1)
            v, unset = load()
            polls = polls + fx.Int32(1)
            wait = flag(_any(unset) & (polls < fx.Int32(LAND_SPIN)))
        lost = _any(unset)
        if fx.Int32(fx.thread_idx.x) % fx.Int32(64) == fx.Int32(0):
            count_late(_word(rl, Relay.LATE), lost)
    return v


def _unset(rows, *words):
    """Whether one of the i32x4 ``rows`` or the words is still all ones, no finite value's."""
    bad = fx.Int32(1) == fx.Int32(0)
    for w in (*(v[i] for v in rows for i in range(4)), *words):
        bad = bad | (fx.Int32(w) == fx.Int32(-1))
    return bad


def _own_row(tok, given):
    """Where the own token ``tok`` is among the caller's ``given`` rows (past them: another row, it has no route)."""
    return (tok < given).select(tok, given - fx.Int32(1))


def _node_expert(v, relayed, lo):
    """The node's expert of an id: a relayed one is it, an own one counts from ``lo``. Out of range: none."""
    v = fx.Int32(v)
    return relayed.select(v, v - lo)


def _wire_row(rl, tok, rows, dim, cut, part=0):
    """A relayed token's fp8 row in the landed wire; ``cut``: its column part ``part`` (``decode._wire_posts``)."""
    if not cut:
        return at(_word(rl, Relay.XQ), tok, dim)
    first = fx.Int32(_word(rl, Relay.FIRST))
    c = (rows - first + fx.Int32(QPS - 1)) // fx.Int32(QPS)
    q = (tok - first) // c
    r0, n = rows_of(rows - first, QPS, q)
    ends = (0, CUT, dim)
    row = at(at(_word(rl, Relay.XQ), first + r0, dim), n, ends[part])
    return at(row, tok - first - r0, ends[part + 1] - ends[part])


def _wire_words(row, lane, bytes_):
    """The first ``bytes_`` of a landed fp8 row, i32x4 a 1024-value chunk: lane l has bytes [16 l, + 16) of each (past the
    row in a half last one: lane l - 32's)."""
    out = []
    for c in range(ceildiv(bytes_, 1024)):
        at_ = lane if bytes_ >= 1024 * (c + 1) else lane & fx.Int32(31)
        out.append(fx.Vector(load_at(row, at_ * fx.Int32(4) + fx.Int32(c * 256), fx.Int32, 4, CM)))
    return out


@flyc.jit
def _reset(row, lane, bytes_, on):
    """The sentinel back into ``bytes_`` bytes of a landed row, once every wave has read them. The peer writes them next
    in the call behind this one's return, which waits for this rank's source flags: the stores complete first."""
    if on:
        for c in range_constexpr(ceildiv(bytes_, 1024)):
            if lane < fx.Int32(min(64, (bytes_ - c * 1024) // 16)):
                store_at(Vec.filled(4, -1, fx.Int32), row, lane * fx.Int32(4) + fx.Int32(c * 256), CM)


# --- the return ---------------------------------------------------------------------------------------------------


def _tag(epoch):
    """The launch's tag of a finished return group: 7 bits, never 0."""
    return (epoch & fx.Int32(0x3F)) | fx.Int32(0x40)


@flyc.jit
def _group_done(cnt, peers, word, rank, total, tag):
    """A GEMM2 unit of return group ``word`` is done (its stores completed): the one that completes the group's ``total``
    tags byte ``rank`` of that word at every rank. The rows are in uncached memory, so completed stores are visible
    there."""
    old = fx.Int32(comm_ops.atomic_add_agent(at(cnt, word, 4), fx.Int32(1)))
    if old + fx.Int32(1) > total:  # a count left over from an aborted launch
        comm_ops._device_trap()
    if old + fx.Int32(1) == total:
        _tag_peers(peers, word, rank, tag)


def _tag_peers(peers, word, rank, tag):
    for p in range_constexpr(WORLD):
        rsrc = create_buffer_resource_from_addr(fx.Int64(ptr_buf_tensor(peers, fx.Int64)[fx.Int32(p)]))
        buffer_store(tag.to(fx.Int8), rsrc, word * fx.Int32(8) + rank, cache_modifier=CM, offset_is_bytes=True)


@flyc.jit
def _post_sums(rd, lane, q, rows, dim, topk):
    """The return of QP ``q``'s relayed rows by one wave, its context's only poster: a group of columns as its count
    completes (the groups complete at one poll in one post), then the generation word; then the counts are zeroed. All
    groups complete: no reducer reads the rows' ids any more, and the sentinel goes back before the word, behind which the
    peer may write the next ones."""
    groups, first = dim // GROUP, fx.Int32(_word(rd, Relay.FIRST))
    r0, n = rows_of(rows - first, QPS, q)
    if n > fx.Int32(0):
        gen = at(_word(rd, Relay.RET_GENS), q, 8)
        g = comm_ops.load_i64_global(gen) + fx.Int64(1)
        mine = lane < fx.Int32(groups)
        cnt = at(at(_word(rd, Relay.CNT), q, CNT_STRIDE), mine.select(lane, fx.Int32(0)), 4)
        fdesc, word, base = _word(rd, Relay.FDESC), at(_word(rd, Relay.RET_WORDS), q, 8), at(fx.Int64(0), r0, 2 * dim)
        o, d = _word(rd, Relay.O_SUMS), _word(rd, Relay.D_SUMS)
        todo = fx.Int32((1 << groups) - 1)
        while todo != fx.Int32(0):
            full = fx.Int32(comm_ops.load_i32_global_agent(cnt)) == n
            ready = fx.Int32(fx.Int64(rocdl.ballot(T.i64, full & mine))) & todo
            if ready == fx.Int32(0):
                rocdl.s_sleep(1)
            else:
                group, k = fx.Int32(0), fx.Int32(0)  # lane i: the i-th ready group, a write each
                for i in range_constexpr(groups):
                    on = ((ready >> fx.Int32(i)) & fx.Int32(1)) != fx.Int32(0)
                    group = (on & (k == lane)).select(fx.Int32(i), group)
                    k = k + flag(on)
                off = base + fx.Int64(group) * fx.Int64(n) * fx.Int64(2 * GROUP)
                rail.post(None, fdesc, q, lane, [(o + off, d + off, fx.Int64(2 * GROUP))], n, fx.Int32(0), None, g, nd=k)
                todo = todo & (fx.Int32(-1) ^ ready)
        ids, pairs = at(_word(rd, Relay.IDS), (first + r0) * fx.Int32(topk), 4), n * fx.Int32(topk // 2)
        for i in range(fx.Int32(0), pairs, fx.Int32(64)):
            if i + lane < pairs:
                store_at(Vec.filled(2, ID_UNSET, fx.Int32), ids, (i + lane) * fx.Int32(2), CM)
        req = rail.post(None, fdesc, q, lane, [(o, d, fx.Int64(0))], fx.Int32(0), fx.Int32(0), word, g)
        if lane == fx.Int32(0):
            comm_ops.store_i64_global(at(_word(rd, Relay.RET_REQS), q, 8), fx.Int64(req))
            comm_ops.store_i64_global(gen, g)
        if mine:
            comm_ops.store_i32_global_system_monotonic(cnt, fx.Int32(0))


@flyc.jit
def _pick_groups(xdb, lane, todo, tag, groups, pick):
    """Wave 0 of a reducer waits until a group of ``todo`` holds every rank's tag; their mask goes to LDS word
    ``pick``."""
    mine = lane < fx.Int32(groups)
    addr, want = at(xdb, mine.select(lane, fx.Int32(0)), 8), fx.Int64(tag) * fx.Int64(0x0101010101010101)

    def tagged():
        w = fx.Int64(comm_ops.load_i64_acquire(addr))
        return fx.Int32(fx.Int64(rocdl.ballot(T.i64, (w == want) & mine))) & todo

    ready = tagged()
    while ready == fx.Int32(0):
        rocdl.s_sleep(2)
        ready = tagged()
    comm_ops.invalidate_l1()
    if lane == fx.Int32(0):
        fx.ptr_store(ready, pick)


@flyc.jit
def _count_sums(rd, lane, wave, group, mine, n, buf, lds):
    """A reducer is through a group's items: each wave waits for its stores to the rail window and leaves its items of QP
    q (lane q, ``mine``) in buffer ``buf`` of LDS ``lds``; wave 0 adds them to the (QP, group) counts. Returns the other
    buffer."""

    def word(w):
        return _lds_i32(lds + ((buf * fx.Int32(NUM_WAVES) + w) * fx.Int32(QPS) + lane) * fx.Int32(4))

    if _any(mine > fx.Int32(0)):
        rail.vm_wait()
    if lane < fx.Int32(QPS):
        fx.ptr_store(mine, word(wave))
    fx.barrier()
    if (wave == fx.Int32(0)) & (lane < fx.Int32(QPS)):
        t = fx.Int32(0)
        for v in range_constexpr(NUM_WAVES):
            t = t + fx.Int32(fx.ptr_load(word(fx.Int32(v))).ir_value())
        if t > fx.Int32(0):
            old = fx.Int32(comm_ops.atomic_add_agent(at(at(_word(rd, Relay.CNT), lane, CNT_STRIDE), group, 4), t))
            if old + t > n:
                comm_ops._device_trap()
    return fx.Int32(1) - buf


@flyc.jit
def _wait_group(xdb, rank, tag):
    """Until this rank has tagged its first return group of relayed rows, 200 us at most."""
    addr, shift, t0 = at(xdb, fx.Int32(16), 8), fx.Int64(rank) * fx.Int64(8), comm_ops.memrealtime()
    now, w = t0, fx.Int64(comm_ops.load_i64_acquire(addr))
    while ((((w >> shift) ^ fx.Int64(tag)) & fx.Int64(0xFF)) != fx.Int64(0)) & (now - t0 < fx.Int64(20000)):
        rocdl.s_sleep(2)
        now, w = comm_ops.memrealtime(), fx.Int64(comm_ops.load_i64_acquire(addr))


# --- dispatch -----------------------------------------------------------------------------------------------------


def _load_token(s, inp, slot, offset=0):
    """What this wave's token needs, its fp8 row quantized or, relayed, as it landed. The token: ``slot + PRODUCERS * wave
    + offset``, or with few tokens ``slot + offset`` on every wave. Lane j < topk holds the token's route j: its expert,
    its destination's addresses and its weight; ``send``: the lane is the token's first route to its destination and sends
    the row there. A wave without a token reads token 0's."""
    S, dim = DispatchSlot, s["hidden"]
    table = ptr_buf_tensor(inp["table"], fx.Int64)
    tid = fx.thread_idx.x
    lane, wave = tid & fx.Int32(63), tid >> fx.Int32(6)
    tok = inp["spread"].select(slot, slot + fx.Int32(PRODUCERS) * wave) + fx.Int32(offset)
    tok = (tok < inp["rows"]).select(tok, fx.Int32(0))
    rl = table[fx.Int32(int(S.RELAY))]
    rl = tuple(fx.Int64(comm_ops.wave_uniform_i64(_word(rl, i))) for i in range(Relay.LATE + 1))  # none behind the landing
    _wait_words(rl, tok, lane, inp["rows"], CHUNKS if s["cap"] >= 1024 else 1, s["cut"])
    relayed = tok >= fx.Int32(rl[Relay.FIRST])
    mine, own = lane < fx.Int32(s["topk"]), _own_row(tok, inp["given"])
    route = relayed.select(tok, own) * fx.Int32(s["topk"]) + mine.select(lane, fx.Int32(0))
    ids, wts = relayed.select(rl[Relay.IDS], inp["ids"]), relayed.select(rl[Relay.WTS], inp["wts"])

    def load_id():
        v = fx.Int32(load_at(ids, route, fx.Int32, 1, CM))
        return v, relayed & mine & (v == fx.Int32(ID_UNSET))

    expert = _node_expert(_landed(rl, load_id), relayed, inp["lo"])
    rs_ptr = table[fx.Int32(int(S.ROUTE_STATE))]

    @comm_ops.traced
    def _remap_expert(ex):
        if rs_ptr != fx.Int64(0):
            rs_buf = ptr_buf_tensor(rs_ptr, fx.Int32)
            in_rs = (ex >= fx.Int32(0)) & (ex < rs_buf[fx.Int32(0)])
            mapped = fast_eplb_resolve_id(
                rs_buf, in_rs.select(ex, fx.Int32(-1)), tok, rank=inp["rank"]
            )
            ex = in_rs.select(mapped, ex)
        return ex

    expert = _remap_expert(expert)
    valid = mine & (relayed | (tok == own)) & (expert >= fx.Int32(0)) & (expert < fx.Int32(WORLD * s["experts"]))
    dest = valid.select(expert, fx.Int32(0)) // fx.Int32(s["experts"])
    names = dict(row=S.P2P_TOKEN, scale=S.P2P_SCALE, weight=S.P2P_WEIGHT, srcmap=S.P2P_SRCMAP, running=S.P2P_RUNNING)
    remote = {k: ptr_buf_tensor(table[fx.Int32(int(v))], fx.Int64)[dest] for k, v in names.items()}
    send, lane_dest = valid, valid.select(dest, fx.Int32(-1))
    for j in range(s["topk"] - 1):
        send = send & ~((fx.Int32(j) < lane) & (fx.Int32(rocdl.readlane(T.i32, lane_dest, j)) == dest))
    landed = CUT if s["cut"] else dim  # bytes of the (first part of the) landed row
    row, scales = _wire_row(rl, tok, inp["rows"], dim, s["cut"]), at(_word(rl, Relay.XS), tok, dim // 32)
    has_scale = lane < fx.Int32(dim // 128)

    def load_wire():
        words = _wire_words(row, lane, landed)
        scale = fx.Int32(load_at(scales, has_scale.select(lane, fx.Int32(0)), fx.Int32, 1, CM))
        weight = fx.Int32(load_at(wts, route, fx.Int32, 1, CM))
        return (words, scale, weight), _unset(words, scale, weight)

    @comm_ops.traced
    def load_row():
        values, scale = [Vec.filled(4, 0, fx.Int32) for _ in range(ceildiv(dim, 1024))], fx.Int32(0)
        weight = fx.Int32(load_at(wts, route, fx.Int32, 1, CM))
        if relayed:
            words, scale, weight = _landed(rl, load_wire)
            values = list(words) + values[len(words) :]
        else:
            values, scale = _quantize_row(_row_loads(at(inp["x"], own, 2 * dim), lane, dim), lane)
        return values, scale, weight

    values, scale, weight = load_row()

    @comm_ops.traced
    def reset(on):
        """The sentinel back behind the reads."""
        _reset(row, lane, landed, on & relayed)
        if on & relayed & has_scale:
            store_at(fx.Int32(-1), scales, lane, CM)
        if on & relayed & mine:
            store_at(fx.Int32(-1), wts, route, CM)

    return dict(rl=rl, expert=expert, valid=valid, dest=dest, remote=remote, send=flag(send), values=values, scale=scale,
                weight=weight, relayed=relayed, reset=reset)


@flyc.jit
def _send_tokens(s, inp, slot, rank, epoch):
    """A producer's tokens: each row once to every destination, a slot, weight and srcmap word for every route, then the
    source flags. Every store to a window is written through and drained before the word that announces it.

    A route takes its slot by a fetch-add on its expert's counter there. relayed_first: from this rank's own counter of
    the token's class (own, relayed), and it is slot ``cap * rank + place`` (relayed: from the range's top down). The
    peer's counters are then by class, expert and source; the first ``DIRECT_ROUTES`` routes to an expert add one each,
    the rank's last producer adds the others; the own class's counts and flags go out once the own tokens are sent.
    ``cut``: once the counts, slots, own rows and the relayed rows' first column part are in place the flags are ``epoch -
    1``, then the second part goes out."""
    S, dim, epr, cap, cut = DispatchSlot, s["hidden"], s["experts"], s["cap"], s["cut"]
    RF, experts, slots, step = s["relayed_first"], WORLD * epr, WORLD * cap, PRODUCERS * NUM_WAVES
    table = ptr_buf_tensor(inp["table"], fx.Int64)
    tid = fx.thread_idx.x
    lane, wave = tid & fx.Int32(63), fx.Int32(rocdl.readfirstlane(T.i32, tid >> fx.Int32(6)))
    spread, half = inp["spread"], epoch & fx.Int32(1)
    own_route = ~spread | ((lane % fx.Int32(NUM_WAVES)) == wave)
    send_cnt, full_chunks = table[fx.Int32(int(S.SEND_CNT))], dim // 1024
    tok0 = spread.select(slot, slot + fx.Int32(PRODUCERS) * wave)

    def counter_of(cls, expert):  # relayed_first
        return (expert * fx.Int32(WORLD) + rank) + (half * fx.Int32(2) + cls) * fx.Int32(epr * WORLD)

    def arrive(counter, arrivals, value, row, cls=None):
        """One wave's arrival at ``counter``: the last one adds the class's counts past ``DIRECT_ROUTES`` and raises this
        rank's flags of ``row``."""
        old = fx.Int32(0)
        if lane == fx.Int32(0):
            old = fx.Int32(comm_ops.atomic_add_agent(counter, fx.Int32(1)))
        if fx.Int32(rocdl.readlane(T.i32, old, 0)) == fx.Int32(arrivals - 1):
            if const_expr(cls is not None):
                sent = at(send_cnt, fx.Int32((cls or 0) * (experts + 1)), 4)
                many = fx.Int32(0)
                if lane == fx.Int32(0):
                    many = fx.Int32(comm_ops.atomic_add_agent(at(sent, fx.Int32(experts), 4), fx.Int32(0)))
                if fx.Int32(rocdl.readlane(T.i32, many, 0)) != fx.Int32(0):
                    peers = ptr_buf_tensor(table[fx.Int32(int(S.P2P_RUNNING))], fx.Int64)
                    for i in range_constexpr(ceildiv(experts, 64)):
                        e = lane + fx.Int32(64 * i)
                        on = e < fx.Int32(experts)
                        e = on.select(e, fx.Int32(0))
                        d = e // fx.Int32(epr)
                        n = fx.Int32(comm_ops.atomic_add_agent(at(sent, e, 4), fx.Int32(0))) - fx.Int32(DIRECT_ROUTES)
                        if on & (n > fx.Int32(0)):
                            comm_ops.atomic_add_system(at(peers[d], counter_of(fx.Int32(cls or 0), e - d * fx.Int32(epr)), 4), n)
                    _drained()
            if lane < fx.Int32(WORLD):
                done = ptr_buf_tensor(table[fx.Int32(int(S.P2P_COUNT_DONE))], fx.Int64)[lane]
                comm_ops.store_i32_global_system_monotonic(at(done, row * fx.Int32(WORLD) + rank, 4), value)

    def own_done():  # the wave's own tokens are sent
        _drained()
        arrive(at(send_cnt, fx.Int32(2 * (experts + 1)), 4), step, epoch, half + fx.Int32(2), cls=0)

    first = fx.Int32(_word(table[fx.Int32(int(S.RELAY))], Relay.FIRST)) if RF else None
    early = None if RF and cap == 1024 else _load_token(s, inp, slot)  # ahead of the loop
    rounds = ceildiv(cap, step)
    for rr in range_constexpr(rounds):
        token = tok0 + fx.Int32(rr * step)
        if const_expr(RF):
            if (token >= first) & (token - fx.Int32(step if rr else 1 << 30) < first):
                own_done()
        for source in range(token, inp["rows"], fx.Int32(cap)):  # one trip at most
            if const_expr(rr == 0 and early is not None):
                tok = early
            else:
                tok = _load_token(s, inp, slot, rr * step)
            if spread:  # every wave of the producer has read the token
                fx.barrier()
            tok["reset"](~spread | (wave == fx.Int32(0)))
            # the row goes out before the counters' round trip: its place does not depend on them
            index = fx.Int64(rank * fx.Int32(cap) + source)
            for j in range_constexpr(s["topk"]):
                send = fx.Int32(rocdl.readlane(T.i32, tok["send"], j)) != fx.Int32(0)
                if send & (~spread | (wave == fx.Int32(j % NUM_WAVES))):
                    row = _readlane_i64(tok["remote"]["row"], j) + index * fx.Int64(dim)
                    for c in range_constexpr(len(tok["values"])):
                        on = fx.Int32(1) == fx.Int32(1)
                        if const_expr(cut and c >= CUT // 1024):  # a relayed token's goes later
                            on = ~tok["relayed"]
                        elif const_expr(c >= full_chunks):  # half a chunk
                            on = lane < fx.Int32(32)
                        if on:
                            store_at(tok["values"][c], row, lane * fx.Int32(4) + fx.Int32(c * 256), CM)
                    if lane < fx.Int32(dim // 128):
                        store_at(tok["scale"], _readlane_i64(tok["remote"]["scale"], j) + index * fx.Int64(dim // 32), lane, CM)
            # lane j counts and publishes route j
            on = tok["valid"] & own_route
            expert, place, bound = tok["valid"].select(tok["expert"], fx.Int32(0)), fx.Int32(0), slots
            local = expert - tok["dest"] * fx.Int32(epr)
            slot_at = local * fx.Int32(slots) + half * fx.Int32(epr * slots)
            if const_expr(RF):
                cls, bound = flag(tok["relayed"]), cap
                sent = at(send_cnt, cls * fx.Int32(experts + 1), 4)
                if on:
                    place = fx.Int32(comm_ops.atomic_add_agent(at(sent, expert, 4), fx.Int32(1)))
                    if place < fx.Int32(DIRECT_ROUTES):
                        comm_ops.atomic_add_system(at(tok["remote"]["running"], counter_of(cls, local), 4), fx.Int32(1))
                    if place == fx.Int32(DIRECT_ROUTES):
                        comm_ops.atomic_add_agent(at(sent, fx.Int32(experts), 4), fx.Int32(1))
                slot_at = slot_at + rank * fx.Int32(cap) + tok["relayed"].select(fx.Int32(cap - 1) - place, place)
            else:
                if on:
                    counter = at(tok["remote"]["running"], local + half * fx.Int32(epr), 4)
                    place = fx.Int32(comm_ops.atomic_add_system(counter, fx.Int32(1)))
                slot_at = slot_at + place
            if on & (place < fx.Int32(bound)):
                word = (rank * fx.Int32(cap) + source) | (lane << fx.Int32(24))
                comm_ops.store_i32_global_system_monotonic(at(tok["remote"]["weight"], slot_at, 4), tok["weight"])
                comm_ops.store_i32_global_system_monotonic(at(tok["remote"]["srcmap"], slot_at, 4), word)
    if const_expr(RF):
        if tok0 + fx.Int32((rounds - 1) * step) < first:  # a wave of own tokens only
            own_done()
    if const_expr(cut):
        _drained()
        fx.barrier()
        if wave == fx.Int32(0):
            arrive(table[fx.Int32(int(S.FS_CNT))], PRODUCERS, epoch - fx.Int32(1), half)
        if (tok0 < inp["rows"]) & early["relayed"]:
            _send_second_part(s, inp, early, tok0, lane, wave, spread, rank)
    _drained()
    fx.barrier()
    if wave == fx.Int32(0):
        arrive(table[fx.Int32(int(S.GROUP_DONE))], PRODUCERS, epoch, half, cls=1 if RF else None)


@flyc.jit
def _send_second_part(s, inp, tok, token, lane, wave, spread, rank):
    """A relayed token's second column part, once it landed, to the token's destinations."""
    dim, rl = s["hidden"], tok["rl"]
    if lane == fx.Int32(0):
        c = (inp["rows"] - fx.Int32(rl[Relay.FIRST]) + fx.Int32(QPS - 1)) // fx.Int32(QPS)
        q = (token - fx.Int32(rl[Relay.FIRST])) // c
        gen = comm_ops.load_i64_global(at(rl[Relay.GENS] + fx.Int64(PART), q, 8))
        _spin(at(rl[Relay.WORDS] + fx.Int64(PART), fx.Int32(QPS) + q, 8), gen)
    row, bytes_ = _wire_row(rl, token, inp["rows"], dim, s["cut"], 1), dim - CUT

    def load():
        words = _wire_words(row, lane, bytes_)
        return words, _unset(words)

    words = _landed(rl, load)
    if spread:
        fx.barrier()
    _reset(row, lane, bytes_, ~spread | (wave == fx.Int32(0)))
    for j in range_constexpr(s["topk"]):
        send = fx.Int32(rocdl.readlane(T.i32, tok["send"], j)) != fx.Int32(0)
        if send & (~spread | (wave == fx.Int32(j % NUM_WAVES))):
            to = _readlane_i64(tok["remote"]["row"], j) + fx.Int64(rank * fx.Int32(s["cap"]) + token) * fx.Int64(dim)
            for c in range_constexpr(len(words)):
                store_at(words[c], to, lane * fx.Int32(4) + fx.Int32(CUT // 4 + c * 256), CM)


# --- the plan -----------------------------------------------------------------------------------------------------


def _counts(running, lane, epr, bound, cap=0):
    """Lane e: the rows of expert e (0 past the experts; all 0 if one has more than ``bound``: the call's routes are out
    of its contract), and with counters by source (``cap`` at most each) those of the sources before each one."""
    mine, t, before = lane < fx.Int32(epr), ptr_buf_tensor(running, fx.Int32), []
    e = mine.select(lane, fx.Int32(0))
    if cap:
        n = fx.Int32(0)
        for src in range(WORLD):
            before.append(n)
            part = fx.Int32(buf_copy_load(t, e * fx.Int32(WORLD) + fx.Int32(src), cache_modifier=CM))
            n = n + (part < fx.Int32(cap)).select(part, fx.Int32(cap))
    else:
        n = fx.Int32(buf_copy_load(t, e, cache_modifier=CM))
    n = mine.select(n, fx.Int32(0))
    return _any(n > fx.Int32(bound)).select(fx.Int32(0), n), before


def _total(v, lane):
    """(inclusive sum over the lanes, the wave's sum)."""
    scan = _wave_inclusive_scan_i32(v, lane)
    return scan, fx.Int32(rocdl.readlane(T.i32, scan, 63))


def _plan_word(tiles, rows, largest):
    cached = (rows >= fx.Int32(CACHED_W_ROWS)) | (largest >= fx.Int32(HOT_EXPERT_ROWS))
    return tiles | (flag(cached) << fx.Int32(PLAN_CACHED_W))


def _column_major(pos, base, end, nt):
    """Unit ``pos`` of the column-major order of units [base, end), ``nt`` an m-tile: a column has the head m-tile from
    its first unit on, the whole m-tiles, the tail below its end."""
    m0, m1 = base // fx.Int32(nt), (end - fx.Int32(1)) // fx.Int32(nt)
    head, tail = base - m0 * fx.Int32(nt), end - m1 * fx.Int32(nt)
    one = m0 == m1
    full, i = one.select(fx.Int32(0), m1 - m0 - fx.Int32(1)), pos - base

    def before(n):  # units in the columns below n
        return n * full + (n > head).select(n - head, fx.Int32(0)) + (n < tail).select(n, tail)

    col = fx.Int32(0)
    for j in range_constexpr(1, nt):
        col = col + flag(before(fx.Int32(j)) <= i)
    m = m0 + i - before(col) + flag(col < head)
    return one.select(pos, m * fx.Int32(nt) + col)


def _first_block(me, group, blocks, peers):
    """Reducer ``me``'s first token block of ``group``: the groups' blocks go round robin over ``peers`` reducers."""
    return (me - (group * blocks) % peers + peers) % peers


# --- the kernel ---------------------------------------------------------------------------------------------------


@functools.cache
def build(*, hidden: int, inter: int, experts: int, topk: int, cap: int, act: str, swiglu_limit: float, situ_betas: tuple = (),
          per_cu: int, w_cm: int, runs: bool, relayed_first: bool,
          early: bool, pair: bool, cut: bool, front=None):
    """The kernel's launcher for one layout (``experts`` a rank), ``cap`` rows a rank at most (own and relayed) and a row
    count's settings (``config``).

    ``per_cu``: workgroups a CU; ``w_cm``: cache modifier of the weight loads; ``early``: a CU's
    first workgroup goes from GEMM1 to the combine.

    ``runs``: the units of an expert whose m-tiles lie in one XCD's slice go by weight tile and read it through the cache
    (GEMM1: not with ``pair``). ``relayed_first``: the own rows' whole m-tiles first (P1), then the relayed rows with the
    rest (P2), whose GEMM2 units go first, so the relayed sums leave first. ``pair``: two m-tiles of an expert are one
    GEMM1 unit on a rank with more m-tiles than a round of the grid. ``cut``: the relayed rows come and go to their
    experts in two column parts; the plan waits for the first, a GEMM1 unit for the second before it loads its columns.
    ``front`` (``shared.Roles``): shared expert units on the CUs without a producer, before the plan."""
    S = DispatchSlot
    s = dict(hidden=hidden, experts=experts, topk=topk, cap=cap, cut=cut, relayed_first=relayed_first)
    RF, grid, slots = relayed_first, CUS * per_cu, WORLD * cap
    N1, N2 = 2 * inter // TILE_N, hidden // G2_COLS  # units an m-tile
    assert experts <= 64 and per_cu in (1, 2) and hidden % GROUP == 0 and topk % 2 == 0
    assert not RF or (runs and cap >= 1024) and not (pair or cut or front or early)
    assert not early or per_cu == 2
    assert not cut or (cap <= PRODUCERS * NUM_WAVES and hidden % 1024 == 0)
    # A slice of units ends on whole 256-byte blocks of GEMM1's output scales: no line of its output has two XCDs as
    # writers.
    unit_group = 4 if N1 % 4 == 0 else 2
    pf1, nbuf1, nbuf2 = RING
    g1_bytes = ring_lds_bytes(hidden, TILE, nbuf1)
    if pair:
        g1_bytes = max(g1_bytes, ring_lds_bytes(hidden, 2 * TILE, PAIR_RING[1]))
    packed_at = max(g1_bytes, TILE * (G2_COLS + 4) * 4, ring_lds_bytes(inter, TILE, nbuf2))
    weight_at = packed_at + TILE * 4
    peer_at = weight_at + TILE * 4
    pool_bytes = max(peer_at + WORLD * 8, front.lds_bytes if front else 0)
    tables = 2 + (18 if RF else 0) + (1 if pair else 0)
    # Reducers spin until every workgroup has its ticket, so the whole grid is resident at once.
    assert (per_cu if pair else 2) * (pool_bytes + 128 + tables * 256) <= 160 * 1024, pool_bytes

    @fx.struct
    class Storage:
        pool: fx.Array[fx.Int8, pool_bytes, 16]
        words: fx.Array[fx.Int32, 32, 16]
        plan: fx.Array[fx.Int32, tables * 64, 16]

    WORK, PLAN, CLAIM, TICKET, PICK, SUMS = range(6)  # words; SUMS: _count_sums' 16
    INCL, ROWS, ITEMS = 0, 1, 2  # tables of 64: an expert's m-tiles up to its own, its rows; pair: items
    SRC, INCL2, ROWS2, SRC2 = 2, 10, 11, 12  # relayed_first: rows before each source; the same of the relayed rows

    def gemm1_ring(rows, pf, nbuf, cm, **kw):
        return make_ring_gemm1(model_dim=hidden, inter_dim=inter, bm=rows, tile_rows=TILE, pf=pf, nbuf=nbuf, w_cm=cm,
            swiglu_limit=swiglu_limit, act=act, swiglu_alpha=1.702, situ_betas=situ_betas,
            gate_step=CUT // 128 if cut else 0, **kw)

    def gemm2_ring(rows):
        return make_ring_gemm2(model_dim=hidden, inter_dim=inter, bm=rows, bn=G2_COLS, tile_rows=TILE, pf=3, nbuf=nbuf2)

    @flyc.jit
    def body(x: fx.Int64, sx: fx.Int64, w1: fx.Int64, sw1: fx.Int64, g1_q: fx.Int64, g1_qs: fx.Int64, table: fx.Int64,
             rows: fx.Int32, given: fx.Int32, in_x: fx.Int64, in_ids: fx.Int64, in_wts: fx.Int64, rank: fx.Int32, expert0: fx.Int32, sh):
        tid, cta = fx.thread_idx.x, fx.Int32(fx.block_idx.x)
        lane, wave = tid % fx.Int32(64), _i32(tid // fx.Int32(64))
        lds = fx.SharedAllocator().allocate(Storage).peek()
        pool, words, plan = (fx.Int32(fx.ptrtoint(a.ptr)) for a in (lds.pool, lds.words, lds.plan))
        pool_i8, table_t = fx.recast_iter(fx.Int8, lds.pool.ptr), ptr_buf_tensor(table, fx.Int64)
        z, yes = fx.Int32(0), fx.Int32(1) == fx.Int32(1)

        def ptr(slot):
            return table_t[fx.Int32(int(slot))]

        def sgpr(slot, off=None):
            # wave-uniform: as a VGPR pair a pointer the consumers hold across the GEMMs spills the K loops
            return fx.Int64(comm_ops.wave_uniform_i64(ptr(slot) if off is None else ptr(slot) + off))

        def word(i):
            return _lds_i32(words + fx.Int32(4 * i))

        def entry(t, i=None):
            return _lds_i32(plan + fx.Int32(t * 256) + (z if i is None else i) * fx.Int32(4))

        def value(t, i):
            return _i32(fx.ptr_load(entry(t, i)))

        work_head = sgpr(S.WORK_HEAD)
        epoch = _i32(buf_copy_load(ptr_buf_tensor(ptr(S.LAUNCH_EPOCH), fx.Int32), z, cache_modifier=CM)) + fx.Int32(1)
        half = epoch & fx.Int32(1)
        slot_half = fx.Int64(half) * fx.Int64(experts * slots * 4)
        counts_half = fx.Int64(half) * fx.Int64(experts * (2 * WORLD if RF else 1) * 4)
        xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
        claims = at(work_head, xcd, 64)

        if (cta > z) & (cta <= fx.Int32(PRODUCERS)):
            inp = dict(table=table, x=in_x, ids=in_ids, wts=in_wts, rows=rows, given=given, lo=expert0,
                       rank=rank, spread=rows <= fx.Int32(SPREAD_TOKENS))
            _send_tokens(s, inp, cta - fx.Int32(1), rank, epoch)

        # --- the plan tables in LDS

        def sources(row, flag_):
            """Lane p waits for source p's flag of ``row``."""
            if lane < fx.Int32(WORLD):
                comm_ops.spin_until_ge_i32_system(at(ptr(S.COUNT_DONE), row * fx.Int32(WORLD) + lane, 4), flag_, sleep=False)
            comm_ops.invalidate_l1()

        def m_tiles(n):
            return (n + fx.Int32(TILE - 1)) // fx.Int32(TILE)

        def upto(t, i, low16=False):
            """The experts whose inclusive count (table ``t``) is <= ``i``."""
            e = lane
            if const_expr(pair):  # (+ 0: formed a lookup, not held across the pair unit, which has no register for it)
                e = e + (i < z).select(i, z)
            v = fx.Int32(fx.ptr_load(entry(t, e)).ir_value())
            if const_expr(low16):
                v = v & fx.Int32(0xFFFF)
            return _i32(fx.Int32(fx.Int64(fx.math.ctpop(rocdl.ballot(T.i64, v <= i)))))

        pc_stride = ((experts * 8 + 127) // 128) * 128

        @comm_ops.traced
        def publish_phys_cnt(total_rows):
            if (cta == z) & (lane < fx.Int32(experts)):
                pc_slot = epoch & fx.Int32(15)
                pc_base = ptr(S.PHYS_CNT) + fx.Int64(pc_slot * fx.Int32(pc_stride))
                comm_ops.store_i64_global_system_monotonic(
                    pc_base + fx.Int64(lane) * fx.Int64(8),
                    (fx.Int64(epoch) << fx.Int64(32))
                    | (fx.Int64(total_rows) & fx.Int64(0xFFFFFFFF)),
                )

        def make_plan():
            """The tables from the counts, once every source is done (``cut``: has its first column part in place)."""
            sources(half, epoch - fx.Int32(1 if cut else 0))
            n, _ = _counts(ptr(S.RUNNING) + counts_half, lane, experts, slots)
            publish_phys_cnt(n)
            tiles = m_tiles(n)
            incl, total = _total(tiles, lane)
            low = _plan_word(total, _total(n, lane)[1], _wave_reduce_max_i32(n, lane))
            fx.ptr_store(incl, entry(INCL, lane))
            fx.ptr_store(n, entry(ROWS, lane))
            if const_expr(pair):  # items up to the expert's own | its m-tile pairs << 16
                pairs = (total > fx.Int32(grid // N1)).select(tiles >> fx.Int32(1), z)
                fx.ptr_store(_total(tiles - pairs, lane)[0] | (pairs << fx.Int32(16)), entry(ITEMS, lane))
            return low

        def make_plan1():
            """relayed_first, P1: the experts' whole m-tiles of own rows, once every source's are in place."""
            sources(half + fx.Int32(2), epoch)
            n, before = _counts(ptr(S.RUNNING) + counts_half, lane, experts, slots, cap)
            incl, total = _total(n // fx.Int32(TILE), lane)
            fx.ptr_store(incl, entry(INCL, lane))
            fx.ptr_store(n, entry(ROWS, lane))
            for src in range_constexpr(1, WORLD):
                fx.ptr_store(before[src], entry(SRC, lane * fx.Int32(WORLD) + fx.Int32(src)))
            return _plan_word(total, _total(n, lane)[1], _wave_reduce_max_i32(n, lane))

        def make_plan2():
            """P2: the relayed rows and the own ones past P1's m-tiles, once every source is done."""
            sources(half, epoch)
            n, before = _counts(ptr(S.RUNNING) + counts_half + fx.Int64(experts * WORLD * 4), lane, experts, slots, cap)
            own = fx.Int32(fx.ptr_load(entry(ROWS, lane)).ir_value())
            publish_phys_cnt(own + n)
            incl, total = _total(m_tiles(own % fx.Int32(TILE) + n), lane)
            n1 = value(INCL, fx.Int32(63))
            fx.ptr_store(incl + n1, entry(INCL2, lane))
            fx.ptr_store(n, entry(ROWS2, lane))
            for src in range_constexpr(1, WORLD):
                fx.ptr_store(before[src], entry(SRC2, lane * fx.Int32(WORLD) + fx.Int32(src)))
            return _plan_word(n1 + total, _total(own + n, lane)[1], _wave_reduce_max_i32(own + n, lane))

        def lookup(m):
            """M-tile ``m``: (expert, first slot, rows, slot stride, slot of row r or None, a pair unit's (slot, is a
            row))."""
            e = upto(INCL, m)
            n, end = value(ROWS, e), value(INCL, e)
            tiles = m_tiles(n)
            t = m - end + tiles
            most, more = _interleaved_rows(n, tiles)
            two = None
            if const_expr(pair):

                def slot_of(r):
                    return e * fx.Int32(slots) + t + (r >> fx.Int32(6)) + (r & fx.Int32(63)) * tiles

                def is_row(r):
                    n_ = most + flag(t + (r >> fx.Int32(6)) < more)
                    return ((r & fx.Int32(63)) < n_) & (r < fx.Int32(2 * TILE))

                two = slot_of, is_row
            return e, e * fx.Int32(slots) + t, most + flag(t < more), tiles, None, two

        def span(m):
            """[first, end) m-tile of the expert of ``m``."""
            e = upto(INCL, m)
            end = value(INCL, e)
            return end - m_tiles(value(ROWS, e)), end

        def rf_expert(m):
            in2 = m >= n1
            t = in2.select(fx.Int32(INCL2 * 64), fx.Int32(INCL * 64))  # (a table by offset)
            v = fx.Int32(fx.ptr_load(entry(0, t + lane)).ir_value())
            e = _i32(fx.Int32(fx.Int64(fx.math.ctpop(rocdl.ballot(T.i64, v <= m)))))
            own, relayed = value(ROWS, e), value(ROWS2, e)
            whole = own // fx.Int32(TILE)
            rest = own - whole * fx.Int32(TILE)
            return in2, e, value(0, t + e), whole, rest, relayed, in2.select(m_tiles(rest + relayed), whole)

        def rf_lookup(m):
            """P1's m-tiles interleave an expert's own places below its whole m-tiles, P2's the other own places, then its
            relayed rows. A place's slot is in its source's range (relayed: from the top down)."""
            in2, e, end, whole, rest, relayed, tiles = rf_expert(m)
            t, n = m - end + tiles, rest + relayed
            most, more = _interleaved_rows(n, tiles)
            bounds = [[value(tab, e * fx.Int32(WORLD) + fx.Int32(src)) for src in range(1, WORLD)] for tab in (SRC, SRC2)]

            def source(place, starts):
                src, start = z, z
                for b in starts:
                    src, start = src + flag(place >= b), (place >= b).select(b, start)
                return src * fx.Int32(cap), place - start

            def slot_of(r):
                p = t + r * tiles
                p2 = (p < n).select(p, n - fx.Int32(1))
                own = in2.select(whole * fx.Int32(TILE) + p2, p)
                rel = (p2 > rest).select(p2 - rest, z)
                (a, i), (b, j) = source(own, bounds[0]), source(rel, bounds[1])
                return e * fx.Int32(slots) + (in2 & (p2 >= rest)).select(b + fx.Int32(cap - 1) - j, a + i)

            return e, e * fx.Int32(slots) + t, in2.select(most + flag(t < more), fx.Int32(TILE)), tiles, slot_of, None

        def rf_span(m):
            _, _, end, _, _, _, tiles = rf_expert(m)
            return end - tiles, end

        if const_expr(RF):
            lookup, span = rf_lookup, rf_span

        def item(i):
            """pair: item tile ``i``'s (first m-tile, whether it is a pair). An expert's pairs 2 j, 2 j + 1 come first."""
            e = upto(ITEMS, i, low16=True)
            e = (e < fx.Int32(experts)).select(e, fx.Int32(experts - 1))
            v, end = value(ITEMS, e), value(INCL, e)
            tiles, pairs = m_tiles(value(ROWS, e)), v >> fx.Int32(16)
            j = i - (v & fx.Int32(0xFFFF)) + tiles - pairs
            return end - tiles + j + (j < pairs).select(j, pairs), j < pairs

        def by_weight(u, lo, hi, n):
            """Unit ``u`` of [lo, hi) (``n`` an m-tile) in (expert, column) order inside the run of one expert's m-tiles
            that lies wholly in it, and whether there is such a run: a bijection on the run's units."""
            m = u // fx.Int32(n)
            a, b = span(m)
            lo_, hi_ = (lo + fx.Int32(n - 1)) // fx.Int32(n), hi // fx.Int32(n)
            a, b = (a > lo_).select(a, lo_), (b < hi_).select(b, hi_)
            run = (m >= a) & (m < b) & (b - a >= fx.Int32(2))
            tiles, first = run.select(b - a, fx.Int32(1)), run.select(a, m)
            p = u - first * fx.Int32(n)
            col = p // tiles
            return run.select((first + p - col * tiles) * fx.Int32(n) + col, u), run

        # --- GEMM1

        gate = {}
        if const_expr(cut):
            # Lane p loads source p's flag a few K steps ahead; before the loads of the second column part the wave waits
            # until every source has it in place.
            done_at = sgpr(S.COUNT_DONE, fx.Int64(half) * fx.Int64(WORLD * 4))

            def source_flag():  # (formed a use: held across the K loop its address spills the pair unit)
                ones = fx.Int32(-1).ir_value()
                e = fx.Int32(rocdl.mbcnt_hi(T.i32, ones, rocdl.mbcnt_lo(T.i32, ones, fx.Int32(0).ir_value())))
                e = (e < fx.Int32(WORLD)).select(e, fx.Int32(WORLD - 1))
                return fx.Int32(buf_copy_load(ptr_buf_tensor(done_at, fx.Int32), e, cache_modifier=CM))

            def wait_flags(v):
                if _any(v - epoch < z):
                    while _any(v - epoch < z):
                        rocdl.s_sleep(1)
                        v = source_flag()

            gate = dict(gate=(source_flag, wait_flags))
        gemm1_full = {cm: gemm1_ring(TILE, pf1, nbuf1, cm) for cm in {w_cm, 0}}
        # an m-tile of at most half the rows is its expert's only one: its half-height body streams the weights
        gemm1_half = gemm1_ring(HALF, pf1, nbuf1, w_cm)
        gemm1_pair = gemm1_ring(2 * TILE, *PAIR_RING, w_cm, w_gap=4, a_ahead=True) if pair else None
        srcmap = ptr_buf_tensor(sgpr(S.STIDS, slot_half), fx.Int32)
        g2_cnt, g2_ready = sgpr(S.G2_CNT), sgpr(S.G2_READY)

        def slice_of(units, first=z):
            """This XCD's units [lo, hi) of ``units`` from ``first`` on, and the m-tiles its ends cut (-1: none). GEMM2 of
            an m-tile runs where its GEMM1 output is in L2, but for the cut ones."""
            lo, hi = (first + (((xcd + fx.Int32(k)) * units // fx.Int32(8)) & fx.Int32(-unit_group)) for k in (0, 1))
            cuts = ((v % fx.Int32(N1) != z).select(v // fx.Int32(N1), fx.Int32(-1)) for v in (lo, hi))
            return lo, hi, *cuts

        def ready(m, units):
            """``units`` more GEMM1 units of m-tile ``m`` are done; its last one raises its epoch."""
            cnt = at(g2_cnt, m, 4)
            if fx.Int32(comm_ops.atomic_add_agent(cnt, units)) + units == fx.Int32(N1):
                up = epoch
                if const_expr(pair):  # (+ 0: formed at the store, not held across the pair unit)
                    up = epoch + ((m * (m + fx.Int32(1))) & fx.Int32(1))
                comm_ops.store_i32_global_agent_release(at(g2_ready, m, 4), up)
                comm_ops.atomic_add_agent(cnt, fx.Int32(-N1))

        def count_unit(m, part, phase, tiles):
            """A finished unit of m-tile (pair: item tile) ``m``, for the m-tiles ``tiles`` (-1: none). A cut one runs on
            two XCDs: each counts its units at once, by its last one, after writing its L2 back for the other's GEMM2
            units."""
            lo, hi, cut_lo, cut_hi = part
            units = fx.Int32(1)
            if (m == cut_lo) | (m == cut_hi):
                a, b = m * fx.Int32(N1), (m + fx.Int32(1)) * fx.Int32(N1)
                own = (hi < b).select(hi, b) - (lo > a).select(lo, a)
                side = at(claims, fx.Int32(4 + 2 * phase) + flag(m == cut_hi), 4)
                last = fx.Int32(comm_ops.atomic_add_agent(side, fx.Int32(1))) + fx.Int32(1) == own
                units = last.select(own, z)
                if last:
                    comm_ops.fence_agent_release()
            if units != z:
                for t in tiles:
                    if t >= z:
                        ready(t, units)

        def gemm1_unit(u, cached):
            """GEMM1 unit ``u`` (pair: of the item tiles), its m-tiles."""
            i = _i32(u // fx.Int32(N1))
            col, m, two = _i32(u) - i * fx.Int32(N1), i, None
            if const_expr(pair):
                m, two = item(i)
            e, first, n, stride, slot_of, pair_rows = lookup(m)

            def run(body_, **kw):
                body_(lds_base=pool, lds_i8=pool_i8, x=x, sx=sx, w=w1, sw=sw1, q=g1_q, qs=g1_qs, srcmap=srcmap,
                    x_bytes=fx.Int32(TOKEN_ROWS_END), expert=e, m_tile=m, n_tile=col, tile_row_base=first, rows=n,
                    row_stride=stride, **{"slot_of": slot_of, **kw}, **gate)

            def run_full():
                if const_expr(w_cm != 0):
                    if cached:
                        run(gemm1_full[0])
                    else:
                        run(gemm1_full[w_cm])
                else:
                    run(gemm1_full[0])

            def run_one():
                if n <= fx.Int32(HALF):
                    run(gemm1_half)
                else:
                    run_full()

            if const_expr(pair):
                if two:
                    run(gemm1_pair, slot_of=pair_rows[0], row_ok=pair_rows[1])
                else:
                    run_one()
                return m, two.select(m + fx.Int32(1), fx.Int32(-1))
            run_one()
            return (m,)

        def gemm1(part, phase=0):
            """Units of slice ``part`` until none is left. The fetch that ends it is this workgroup's first GEMM2
            claim."""
            lo, hi = part[:2]
            units, more, fetch, done = hi - lo, yes, fx.Int32(phase), fx.Int32(-1)  # (phase 0: claimed ahead of the plan wait)
            of = (fx.Int32(-1),) * (2 if pair else 1)  # the m-tiles of unit ``done``
            while more:
                if tid == z:
                    i = first_claim
                    if fetch != z:
                        i = fx.Int32(comm_ops.atomic_add_agent(at(claims, fx.Int32(phase), 4), fx.Int32(1)))
                    if done >= z:  # next to the fetch: one round trip
                        count_unit(done, part, phase, of)
                    fx.ptr_store(i - units, word(CLAIM))
                    fx.ptr_store((i < units).select(lo + i, fx.Int32(-1)), word(WORK))
                fx.barrier()
                u = _i32(fx.ptr_load(word(WORK)))
                more, fetch, done = u >= z, fx.Int32(1), fx.Int32(-1)
                if more:
                    use = cached
                    if const_expr(runs and not pair):
                        u, run = by_weight(u, lo, hi, N1)
                        use = cached | run
                    of = gemm1_unit(u, use)
                    done = u // fx.Int32(N1)
                    _drained()
                    fx.barrier()

        # --- the launch

        if const_expr(front is not None):
            front.front(lds, cta, tid, grid, *sh)
        later = cta >= fx.Int32(CUS)  # a CU's second workgroup claims after its plan wait, the first one under it
        first_claim = z

        if (tid == z) & ~later:
            first_claim = fx.Int32(comm_ops.atomic_add_agent(claims, fx.Int32(1)))
        if tid < fx.Int32(64):
            low = (make_plan1 if RF else make_plan)()
            if tid == z:
                fx.ptr_store(low, word(PLAN))
        if (tid == z) & later:
            first_claim = fx.Int32(comm_ops.atomic_add_agent(claims, fx.Int32(1)))
        fx.barrier()

        def read_plan():
            v = _i32(fx.ptr_load(word(PLAN)))
            return v & fx.Int32((1 << PLAN_CACHED_W) - 1), (v >> fx.Int32(PLAN_CACHED_W)) != z

        tiles, cached = read_plan()
        n1 = z  # relayed_first: P1's m-tiles
        if const_expr(RF):
            n1 = tiles
            p1 = slice_of(n1 * fx.Int32(N1))
            gemm1(p1)
            fx.barrier()
            if tid < fx.Int32(64):
                low = make_plan2()
                if tid == z:
                    fx.ptr_store(low, word(PLAN))
            fx.barrier()
            tiles, cached = read_plan()
            p2 = slice_of((tiles - n1) * fx.Int32(N1), n1 * fx.Int32(N1))
            gemm1(p2, 1)
        else:
            items = tiles
            if const_expr(pair):
                items = value(ITEMS, fx.Int32(63)) & fx.Int32(0xFFFF)
            part = slice_of(items * fx.Int32(N1))
            gemm1(part)

        # --- GEMM2

        if tid < fx.Int32(WORLD):
            at_ = lds_typed_ptr(pool + fx.Int32(peer_at) + tid * fx.Int32(8), T.i64, align=8)
            fx.ptr_store(ptr_buf_tensor(ptr(S.P2P_COMB_INP), fx.Int64)[tid], at_)
        gemm2_start, gemm2_run = gemm2_ring(TILE)
        gemm2_half = gemm2_ring(HALF)[1]
        w2, sw2 = sgpr(S.W2), sgpr(S.W2_SCALE)  # (loaded past GEMM1: held through its K loop they spill it)
        wts = sgpr(S.SWEIGHTS, slot_half)
        tag, group_blocks = _tag(epoch), GROUP // G2_COLS

        def gemm2_unit(m, col, cached):
            e, first, n, stride, slot_of, _ = lookup(m)
            # The weights and routes are loaded ahead of the m-tile's GEMM1 output, so is the first read of its epoch, by
            # thread 0 alone (the other lanes read out of bounds): a value that differs per lane is not waited for at
            # once.
            epochs = ptr_buf_tensor(g2_ready, fx.Int32, num_records_bytes=1 << 30)
            got = buf_copy_load(epochs, (tid == z).select(m, fx.Int32(1 << 28)), cache_modifier=CM)
            r = tid & fx.Int32(TILE - 1)
            slot = first + r * stride if slot_of is None else slot_of(r)
            source, weight = srcmap[slot], ptr_buf_tensor(wts, fx.Float32)[slot]
            ctx, w_ring = gemm2_start(expert=e, n_block=col, unit_zero=(m < z).select(m, z), w=w2, sw=sw2, w_cm=2)
            rocdl.sched_barrier(0)  # the wait stays below the weight loads
            if (tid == z) & (got != epoch):
                comm_ops.spin_from_until_eq_i32(at(g2_ready, m, 4), epoch, got)
            fx.barrier()

            def finish(run, cm, half=False):
                acc = run(ctx, w_ring, lds_base=pool, lds_i8=pool_i8, m_tile=m, aq=g1_q, ascale=g1_qs, w_cm=cm)
                if const_expr(half):
                    acc = acc + [[fx.full(4, 0.0, fx.Float32) for _ in acc[0]] for _ in acc]
                if tid < fx.Int32(TILE):
                    v = (tid < n).select(source, fx.Int32(slots))  # (padding: no token's)
                    fx.ptr_store(v, _lds_i32(pool + fx.Int32(packed_at) + tid * fx.Int32(4)))
                    fx.ptr_store(weight, lds_typed_ptr(pool + fx.Int32(weight_at) + tid * fx.Int32(4), T.f32, align=4))
                p2p_scatter_epilog(pool, acc, col, wave, lane, N_OUT=hidden, BM=TILE, BN=G2_COLS, npes=WORLD, topk=topk,
                    max_tok=cap, meta=Stage2Meta(pool, packed_at, weight_at, peer_at), fp8_rows=z, lean=False, tok_off=None,
                    wide_fp8=True)

            def finish_full():
                if cached:
                    finish(gemm2_run, 0)
                else:
                    finish(gemm2_run, 2)

            if n <= fx.Int32(HALF):
                finish(gemm2_half, 2, half=True)
            else:
                finish_full()

        def gemm2(pos, lo, hi):
            """Unit ``pos`` of slice [lo, hi) in column-major order, and its return group's count."""
            u, use = _column_major(pos, lo, hi, N2), cached
            if const_expr(runs):
                use = cached | by_weight(u, lo, hi, N2)[1]
            m = _i32(u // fx.Int32(N2))
            col = _i32(u) - m * fx.Int32(N2)
            gemm2_unit(m, col, use)
            _drained()
            fx.barrier()
            if tid == z:
                cnt, peers, group = ptr(S.RS_CNT), ptr(S.P2P_XDB), col // fx.Int32(group_blocks)
                _group_done(cnt, peers, group, rank, tiles * fx.Int32(group_blocks), tag)
                if const_expr(RF):
                    if m >= n1:
                        _group_done(cnt, peers, group + fx.Int32(16), rank, (tiles - n1) * fx.Int32(group_blocks), tag)

        def slice2(lo, hi):
            """The GEMM2 units of the m-tiles GEMM1 units [lo, hi) are of."""
            return tuple(v * fx.Int32(N2) // fx.Int32(N1) for v in (lo, hi))

        more, fetch = yes, z
        claim2, base2 = at(claims, fx.Int32(1 if RF else 2 if early else 0), 4), z
        if const_expr(RF):  # P2's GEMM2 units, then P1's
            a2, a1 = slice2(*p2[:2]), slice2(*p1[:2])
            end2 = a2[1] - a2[0]
            units2, base2 = end2 + a1[1] - a1[0], p2[1] - p2[0]
            reducer = cta < fx.Int32(RF_REDUCERS + 2)  # at most one unit past P2's, then the first tickets
        else:
            lo, hi = part[:2]
            if const_expr(pair):

                def place(u):
                    """An item's unit in the m-tiles' units: that of a pair (two m-tiles) at 2 x its column."""
                    i = u // fx.Int32(N1)
                    m, two = item(i)
                    v = m * fx.Int32(N1) + (u - i * fx.Int32(N1)) * two.select(fx.Int32(2), fx.Int32(1))
                    return (u < items * fx.Int32(N1)).select(v, tiles * fx.Int32(N1))

                lo, hi = place(lo), place(hi)
            all2 = slice2(lo, hi)
            units2 = all2[1] - all2[0]
            if const_expr(early):
                fetch, more = fx.Int32(1), cta >= fx.Int32(EARLY_REDUCERS)
            else:
                base2 = part[1] - part[0]
        while more:
            fx.barrier()
            if tid == z:
                if fetch != z:
                    if const_expr(RF):  # a CU's second workgroup goes on behind P2's first group
                        if later & (tiles > n1) & (cta >= fx.Int32(CUS + RF_REDUCERS + 2)):
                            _wait_group(ptr(S.XDB), rank, tag)
                    fx.ptr_store(fx.Int32(comm_ops.atomic_add_agent(claim2, fx.Int32(1))) - base2, word(CLAIM))
                # the m-tile came through this XCD's L2; no load of this CU reaches it before its epoch
                comm_ops.invalidate_l1()
            fx.barrier()
            i = _i32(fx.ptr_load(word(CLAIM)))
            more, fetch = i < units2, fx.Int32(1)
            if more:
                if const_expr(RF):
                    in2 = i < end2
                    a, b = (in2.select(a2[k], a1[k]) for k in (0, 1))
                    gemm2(a + i - in2.select(z, end2), a, b)
                else:
                    gemm2(all2[0] + i, *all2)
            if const_expr(RF):
                more = more & ~reducer
        if const_expr(cut):
            # No unit of this rank waited for the second column part: the return may go once no producer reads or resets
            # it.
            if (tiles == z) & (cta == z) & (tid < fx.Int32(64)):
                sources(half, epoch)
        for none, group0 in ((tiles == z, 0), (tiles == n1, 16))[: 1 + RF]:  # a rank without m-tiles (of P2)
            if none & (cta == z) & (tid == z):
                for g in range_constexpr(hidden // GROUP):
                    _tag_peers(ptr(S.P2P_XDB), fx.Int32(g + group0), rank, tag)

        # --- the combine: every workgroup comes with a ticket once its stores are done. The first one posts the return, a wave a
        # QP; the next reduce; the last one, every other being through with the launch's counters, leaves the next
        # launch's state.

        _drained()
        fx.barrier()
        if tid == z:
            fx.ptr_store(fx.Int32(comm_ops.atomic_add_agent(ptr(S.FC_CNT), fx.Int32(1))), word(TICKET))
        fx.barrier()
        ticket, rd = _i32(fx.ptr_load(word(TICKET))), ptr(S.RELAY)
        if ticket == fx.Int32(grid - 1):
            sent = 2 * (experts * WORLD + 1) + 1 if RF else 0
            counters = [(ptr(c), n) for c, n in ((S.WORK_HEAD, 8 * 16), (S.GROUP_DONE, 1), (S.FS_CNT, 1), (S.FC_CNT, 1),
                                                 (S.RS_CNT, 32), (S.SEND_CNT, sent))]
            for addr, n in ((ptr(S.RUNNING) + counts_half, experts * (2 * WORLD if RF else 1)), *counters):
                for i in range_constexpr(ceildiv(n, THREADS)):
                    if tid + fx.Int32(i * THREADS) < fx.Int32(n):
                        store_at(z, addr, tid + fx.Int32(i * THREADS), CM)
            if tid == z:
                store_at(epoch, ptr(S.LAUNCH_EPOCH), z, CM)
        if (ticket == z) & (wave < fx.Int32(QPS)):
            _post_sums(rd, lane, wave, rows, hidden, topk)
        reducers = min(REDUCERS, grid - 1)
        if (ticket > z) & (ticket <= fx.Int32(reducers)):
            first, ids_landed = fx.Int32(_word(rd, Relay.FIRST)), _word(rd, Relay.IDS)
            inputs, out, sums = ptr(S.COMB_INP), ptr(S.OUT), create_buffer_resource_from_addr(_word(rd, Relay.SUMS))
            # A reducer's items are blocks of a token a wave, dealt over the groups: it is reducer ``me`` of ``peers``
            # over the tokens [t0, t0 + nt), which relayed_first splits into own and relayed ones.
            me, peers, t0, nt, tags = ticket - fx.Int32(1), fx.Int32(reducers), z, rows, ptr(S.XDB)
            if const_expr(RF):
                k = fx.Int32(RF_REDUCERS)
                rel = me < k
                t0, nt = rel.select(first, z), rel.select(rows - first, first)
                me, peers = rel.select(me, me - k), rel.select(k, peers - k)
                tags = rel.select(tags + fx.Int64(16 * 8), tags)
            blocks, groups = (nt + fx.Int32(NUM_WAVES - 1)) // fx.Int32(NUM_WAVES), hidden // GROUP
            todo, left = z, z
            for g in range_constexpr(groups):
                has = _first_block(me, fx.Int32(g), blocks, peers) < blocks
                todo, left = todo | has.select(fx.Int32(1 << g), z), left + flag(has)
            qp_r0, qp_n = rows_of(rows - first, QPS, lane)  # lane q: QP q's relayed rows
            ready_, buf = z, z  # groups seen ready but not reduced; the sums' LDS buffer
            for _ in range(z, left, fx.Int32(1)):
                if ready_ == z:
                    fx.barrier()  # every wave has read the last pick
                    if wave == z:
                        _pick_groups(tags, lane, todo, tag, groups, word(PICK))
                    fx.barrier()
                    ready_ = _i32(fx.ptr_load(word(PICK)))
                g = z
                for i in range_constexpr(groups):
                    g = (((ready_ >> fx.Int32(groups - 1 - i)) & fx.Int32(1)) != z).select(fx.Int32(groups - 1 - i), g)
                rest = fx.Int32(-1) ^ (fx.Int32(1) << g)
                ready_, todo = ready_ & rest, todo & rest
                b0, mine = _first_block(me, g, blocks, peers), z  # mine: lane q, this wave's tokens of QP q
                for tok in range(t0 + b0 * fx.Int32(NUM_WAVES) + wave, t0 + nt, peers * fx.Int32(NUM_WAVES)):
                    relayed, col = tok >= first, g * fx.Int32(GROUP // 2) + lane * fx.Int32(4)
                    # The ids and the rows are loaded together; the row of an id -1 is never written, so it is zeroed
                    # after.
                    ids_at, row0 = relayed.select(ids_landed, in_ids), tok * fx.Int32(topk * hidden // 2) + col
                    id0 = relayed.select(tok, _own_row(tok, given)) * fx.Int32(topk)
                    ids = [load_at(ids_at, id0 + fx.Int32(k_), fx.Int32, 1, CM) for k_ in range_constexpr(topk)]
                    ids = [_node_expert(v, relayed, expert0) for v in ids]
                    vals = [load_at(inputs, row0 + fx.Int32(k_ * hidden // 2), fx.Int32, 4, 2) for k_ in range_constexpr(topk)]
                    acc = Vec.filled(8, 0.0, fx.Float32)
                    for k_ in range_constexpr(topk):
                        on, v = (ids[k_] >= z) & (ids[k_] < fx.Int32(WORLD * experts)), fx.Vector(vals[k_])
                        v = fx.Vector.from_elements([on.select(v[i], z) for i in range_constexpr(4)], fx.Int32)
                        acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
                    acc = acc.to(fx.BFloat16).bitcast(fx.Int32)
                    if relayed:  # chunk-major in its QP's rows
                        r = tok - first
                        r0, n_ = rows_of(rows - first, QPS, r // ((rows - first + fx.Int32(QPS - 1)) // fx.Int32(QPS)))
                        to = r0 * fx.Int32(2 * hidden) + (g * n_ + r - r0) * fx.Int32(2 * GROUP) + lane * fx.Int32(16)
                        buffer_store(acc, sums, to, cache_modifier=WT, offset_is_bytes=True)
                        mine = mine + flag((r >= qp_r0) & (r < qp_r0 + qp_n))
                    else:
                        store_at(acc.ir_value(), out, tok * fx.Int32(hidden // 2) + col, 2)
                last = b0 + (blocks - fx.Int32(1) - b0) // peers * peers  # the last block has a relayed token?
                if t0 + last * fx.Int32(NUM_WAVES) + fx.Int32(NUM_WAVES) > first:
                    buf = _count_sums(rd, lane, wave, g, mine, qp_n, buf, words + fx.Int32(4 * SUMS))

    attrs = {"value_attrs": {
        "rocdl.waves_per_eu": per_cu,
        "rocdl.flat_work_group_size": f"{THREADS},{THREADS}",
        # with AGPRs the registers split 128 / 128 and the K loops spill, or copy operands between the halves
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }}  # fmt: skip
    name = f"mori_mega_moe_node_h{hidden}_r{cap}_g{per_cu}"
    name += "".join(t for t, on in (("_rf", RF), ("_pp", pair), ("_ct", cut)) if on) + (front.s.tag() if front else "")

    # x, sx: the token rows peers send here and their scales; q, qs: GEMM1's output; in_*: the caller's ``given`` rows,
    # their ids and weights; lo: the node's first expert
    if front:

        def node(x: fx.Int64, sx: fx.Int64, w1: fx.Int64, sw1: fx.Int64, q: fx.Int64, qs: fx.Int64, table: fx.Int64,
                 rows: fx.Int32, given: fx.Int32, in_x: fx.Int64, in_ids: fx.Int64, in_wts: fx.Int64, rank: fx.Int32,
                 lo: fx.Int32, sh_n: fx.Int32, sh_b: fx.Int64, sh_w: fx.Int64, sh_s: fx.Int64):
            body(x, sx, w1, sw1, q, qs, table, rows, given, in_x, in_ids, in_wts, rank, lo, (sh_n, sh_b, sh_w, sh_s))
    else:

        def node(x: fx.Int64, sx: fx.Int64, w1: fx.Int64, sw1: fx.Int64, q: fx.Int64, qs: fx.Int64, table: fx.Int64,
                 rows: fx.Int32, given: fx.Int32, in_x: fx.Int64, in_ids: fx.Int64, in_wts: fx.Int64, rank: fx.Int32,
                 lo: fx.Int32):
            body(x, sx, w1, sw1, q, qs, table, rows, given, in_x, in_ids, in_wts, rank, lo, None)

    launch = launcher(node, name, THREADS, attrs)
    launch.groups = grid
    return launch
