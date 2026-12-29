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
"""The rail legs of the internode op's large calls (regimes O and P): every launch is a leg part of ``m`` rows, whose rows
go by chunk, ``ceil(m / NQ)`` rows a QP; the workgroup that finishes a chunk posts it.

:func:`build_send` quantizes own rows to the fp8 wire and posts them with their ids and weights; the peer's
:func:`build_land` turns them back to bf16. :func:`build_give` posts the bf16 sums of the relayed rows, packed;
:func:`build_add` adds them to the own node's as they land. The words: ``generation << 32 | rows`` behind an exchange's
chunk, ``generation | raw`` (generations step by 2) before a return's rows and again after them.

Only rows with an expert on the peer's node travel. :func:`build_scan` gives each of them its place in its chunk; the
exchange's word carries the chunk's rows, and the return brings that many back. Every count stays on the GPU.

Packing: 12.25 bits a value, lossless for any bf16. A 32-group of a row is 48 B + 1 B: the group's largest biased exponent
E in the row's exponent plane, and for each of its 4 units (8 values) 12 B: 8 bytes sign | mantissa, 8 nibbles c = 1 + E -
e (0: e = 0, zeros and denormals). A group that does not fit (a value more than 14 binades below E, E > 253, or a word of
ones) escapes: its first word is the slot of its 64 raw bytes. A chunk of ``r`` rows lands inside its raw rows' place at
the peer: the packed rows end there, the escapes (slot 0 next to them) come before, one write. A chunk whose escapes do
not fit goes raw. All-ones words never travel packed, so the landed plane's sentinel tells the bytes not there yet.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from flydsl.expr import T, const_expr, range_constexpr, rocdl
from mori.tensor_utils import from_gpu_ptr

from .._vendor import comm_ops
from .._vendor.buffer_ops import create_buffer_resource_from_addr
from .._vendor.tensor_shim import buf_copy_load, launcher, ptr_buf_tensor, start
from .rail import (
    BLOCK, ID_UNSET, LAND_SPIN, PART, PARTS, SYS_CM, UNIT, WAVE, Rail, at, bf16_add, ccqe_tag, count_late, dequant, f32_of, flag, gda_of,
    landed_bf16, load4, node_id, put_bytes, quant, store4, vm_wait,
)  # fmt: skip

NQ = 8  # QPs of a leg
UP = 2  # units a thread of the kernels that pack, quantize or add
ESC = 254  # the exponent byte of an escaped group (255: the sentinel)
CNT = 128  # bytes between chunks' counters: escapes, finished workgroups (int64 each)
HEAD = 64  # the words before a return's rows, behind those after them


# fmt: off
def _imax(a, b):
    return (a > b).select(a, b)


def _imin(a, b):
    return (a < b).select(a, b)


def _chunk(m, nw, in_turn=False):
    """(chunk, index in it, its first row, its rows) of this workgroup: ``nw`` workgroups a chunk, chunk after chunk or,
    ``in_turn``, one of each at a time."""
    b = fx.Int32(fx.block_idx.x)
    q = b % fx.Int32(NQ) if in_turn else b // nw
    i = b // fx.Int32(NQ) if in_turn else b - q * nw
    c = (m + fx.Int32(NQ - 1)) // fx.Int32(NQ)
    return q, i, _imin(q * c, m - fx.Int32(1)), _imin(_imax(m - q * c, fx.Int32(0)), c)


def _ld(base, dw, k=1, cm=0):
    """``k`` (1, 2, 4) dwords at dword ``dw`` of ``base``."""
    t = ptr_buf_tensor(base, fx.Int32, unit_elems=k, unit_stride=1)
    v = buf_copy_load(t, dw, fx.Int32, unit_elems=k, cache_modifier=cm)
    return fx.Int32(v) if k == 1 else [fx.Int32(fx.Vector(v)[i]) for i in range(k)]


def _units(i, up=UP):
    """This thread's units of workgroup ``i`` of a chunk."""
    return [(i * fx.Int32(up) + fx.Int32(j)) * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x) for j in range(up)]


@flyc.jit
def _last(cnt, nw, tid):
    """Behind this workgroup's stores: whether this is the wave that posts, the first of its chunk's last workgroup."""
    vm_wait()
    fx.barrier()
    last = fx.Int32(0)
    if tid < fx.Int32(WAVE):
        if tid == fx.Int32(0):
            last = flag(fx.Int32(comm_ops.atomic_add_agent(cnt + fx.Int64(8), fx.Int32(1))) == nw - fx.Int32(1))
        last = fx.Int32(rocdl.readfirstlane(T.i32, last))
    return last != fx.Int32(0)


def _put(gda, peer, win, q):
    kw = dict(coop=cco.CoopScope.THREAD, team=cco.Team.GDA, ctx=q)
    return (
        lambda dst, src, nb: gda.put(peer, win, dst, win, src, nb, **kw),
        lambda dst, v: gda.put_value(peer, win, dst, v, **kw),
    )


@flyc.jit
def _ring(gda, peer, q, tid, reqs, gens, g, cnt):
    """Ring the chunk's posts; keep the request and the generation, zero the chunk's counters."""
    req = gda.flush_async(peer, coop=cco.CoopScope.WARP, team=cco.Team.GDA, ctx=q)
    if tid == fx.Int32(0):
        comm_ops.store_i64_global(at(reqs, q, 8), fx.Int64(req))
        comm_ops.store_i64_global(at(gens, q, 8), g)
        comm_ops.store_i64_global(cnt, fx.Int64(0))
        comm_ops.store_i64_global(cnt + fx.Int64(8), fx.Int64(0))


@functools.cache
def build_scan(k: int, per: int):
    """The rows of up to 4 leg parts of ``m0`` .. ``m3`` rows, one after another from ``ids``' first, with an expert in
    [lo, lo + ne): ``pos[t]``: row t's place among those of its chunk, -1 for another row; ``live``: every chunk's count
    (NQ int64 a part). A wave a chunk, ``per`` rows a lane."""

    def scan(ids: fx.Int64, pos: fx.Int64, live: fx.Int64, m0: fx.Int32, m1: fx.Int32, m2: fx.Int32, m3: fx.Int32, lo: fx.Int32,
             ne: fx.Int32):
        blk, lane, z = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x), fx.Int32(0)
        j, q, m, a = blk // fx.Int32(NQ), blk % fx.Int32(NQ), m0, z
        for i, (this, before) in enumerate(((m1, m0), (m2, m1), (m3, m2))):
            m = (j == fx.Int32(i + 1)).select(this, m)
            a = a + (j > fx.Int32(i)).select(before, z)
        c = (m + fx.Int32(NQ - 1)) // fx.Int32(NQ)
        nr, a = _imin(_imax(m - q * c, z), c), a + q * c
        rows = []
        for i in range_constexpr(per):
            t = fx.Int32(64 * i) + lane
            e = (a + (t < nr).select(t, z)) * fx.Int32(k)
            v = []
            for w in range_constexpr(k // 4):
                v += _ld(ids, e + fx.Int32(4 * w), 4)
            if const_expr(k % 4 != 0):
                v += _ld(ids, e + fx.Int32(k // 4 * 4), 2)
            rows.append((t, v))
        run, pt = z, ptr_buf_tensor(pos, fx.Int32)
        for t, v in rows:
            hit = z != z
            for e in v:
                hit = hit | ((e >= lo) & (e < lo + ne))
            hit = hit & (t < nr)
            mask = fx.Int64(rocdl.ballot(T.i64, hit))
            p = run + fx.Int32(fx.math.ctpop(mask & ((fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1))))
            if t < nr:
                pt[a + t] = hit.select(p, fx.Int32(-1))
            run = run + fx.Int32(fx.math.ctpop(mask))
        if lane == z:
            comm_ops.store_i64_global(at(live, blk, 8), fx.Int64(run))

    return launcher(scan, f"mmi_scan_k{k}_p{per}", WAVE)


@functools.cache
def build_send(n: int, k: int, copy: bool = False):
    """An exchange part of own rows: the chunks' live rows (``pos``) in the window and at the peer's rows ``shift``
    further on (the weights ``wtl`` bytes further), then the word. ``ids_in``: the ids on this node, experts [lo, lo +
    ne). ``copy``: the bf16 rows and the weights to ``x_in`` / ``wts_in`` too."""
    nu = n // UNIT

    def send(dev_comm: fx.Int64, win: fx.Int64, wl: fx.Int64, words: fx.Int64, gens: fx.Int64, reqs: fx.Int64, peer: fx.Int32,
             shift: fx.Int32, wtl: fx.Int64, m: fx.Int32, nw: fx.Int32, x: fx.Int64, ids: fx.Int64, wts: fx.Int64, xq: fx.Int64,
             xs: fx.Int64, ids_w: fx.Int64, wts_w: fx.Int64, ids_in: fx.Int64, x_in: fx.Int64, wts_in: fx.Int64, pos: fx.Int64,
             live: fx.Int64, cnt: fx.Int64, lo: fx.Int32, ne: fx.Int32):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, nr = _chunk(m, nw)
        lv = _ld(live, q * fx.Int32(2), cm=SYS_CM)  # the chunk's live rows
        xq, xs, ids_w, wts_w = at(xq, r0, n), at(xs, r0, n // 32), at(ids_w, r0, 4 * k), at(wts_w, r0, 4 * k)
        rq, rs, ri, rw = (create_buffer_resource_from_addr(p) for p in (xq, xs, ids_w, wts_w))
        reads = []
        for u in _units(i):
            on = u < nr * fx.Int32(nu)
            v = on.select(u, z)
            raw = load4(at(x, r0, 2 * n), v)
            if const_expr(copy):
                if on:
                    store4(at(x_in, r0, 2 * n), u, raw)
            row = v // fx.Int32(nu)
            p = _ld(at(pos, r0, 4), row)
            reads.append((on & (p >= z), p * fx.Int32(nu) + v - row * fx.Int32(nu), raw))
        for on, v, raw in reads:
            fp8, e8m0 = quant(raw)
            if on:
                put_bytes(rq, v * fx.Int32(8), fp8)
                put_bytes(rs, v // fx.Int32(4), e8m0.to(fx.Int8))
        e = i * fx.Int32(BLOCK) + tid
        if e < nr * fx.Int32(k):
            g, w = _ld(at(ids, r0, 4 * k), e), _ld(at(wts, r0, 4 * k), e)
            ptr_buf_tensor(at(ids_in, r0, 4 * k), fx.Int32)[e] = node_id(g, lo, ne)
            if const_expr(copy):
                ptr_buf_tensor(at(wts_in, r0, 4 * k), fx.Int32)[e] = w
            row = e // fx.Int32(k)
            p = _ld(at(pos, r0, 4), row)
            if p >= z:
                to = (p * fx.Int32(k) + e - row * fx.Int32(k)) * fx.Int32(4)
                put_bytes(ri, to, g)
                put_bytes(rw, to, w)
            if row >= lv:  # ids of -1 behind the live rows'
                put_bytes(ri, e * fx.Int32(4), fx.Int32(-1))
        cq = at(cnt, q, CNT)
        if _last(cq, nw, tid):
            gda = gda_of(dev_comm)
            put, put_value = _put(gda, peer, win, q)
            l0, l1, l2, l3 = (tid == fx.Int32(v) for v in range(4))
            row = l0.select(fx.Int32(n), l1.select(fx.Int32(n // 32), fx.Int32(4 * k)))
            src, nb = l0.select(xq, l1.select(xs, l2.select(ids_w, wts_w))) - wl, fx.Int64(l2.select(nr, lv) * row)
            if (l0 | l1 | l2 | l3) & (nb > fx.Int64(0)):
                put(src + l3.select(wtl, fx.Int64(shift) * fx.Int64(row)), src, nb)
            g = comm_ops.load_i64_global_agent(at(gens, q, 8)) + fx.Int64(1 << 32)
            if tid == z:
                put_value(at(words, q, 8), g | fx.Int64(lv))
            _ring(gda, peer, q, tid, reqs, gens, g, cq)

    return launcher(send, f"mmi_send_n{n}_k{k}{'_x' if copy else ''}{ccqe_tag()}")


@functools.cache
def build_land(n: int, k: int):
    """The peer's :func:`build_send` part, waited for by its words (``words``: their address), as a node call reads it:
    bf16 rows, ids on this node (experts [lo, lo + ne)), weights. Its words' rows came, and all ids; the other rows'
    weights are 0. Also this rank's own part's request is waited for."""
    nu = n // UNIT

    @flyc.jit
    def wait(load, late):
        """``load()`` = (values, whether they are the sentinel), again while they are (bounded, counted)."""
        v, unset = load()
        if unset:
            polls = fx.Int32(0)
            while unset & (polls < fx.Int32(LAND_SPIN)):
                rocdl.s_sleep(1)
                v, unset = load()
                polls = polls + fx.Int32(1)
            count_late(late, unset)
        return v

    def land(dev_comm: fx.Int64, words: fx.Int64, gens: fx.Int64, reqs: fx.Int64, m: fx.Int32, nw: fx.Int32, xq: fx.Int64,
             xs: fx.Int64, ids: fx.Int64, wts: fx.Int64, x_in: fx.Int64, ids_in: fx.Int64, wts_in: fx.Int64, late: fx.Int64,
             lo: fx.Int32, ne: fx.Int32):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, nr = _chunk(m, nw)
        if tid == z:  # (its high half: the generation)
            g = comm_ops.load_i64_global_agent(at(gens, q, 8))
            comm_ops.spin_until_ge_i64_system(at(words, q, 8), g)
        fx.barrier()
        lv = _ld(words, q * fx.Int32(2), cm=SYS_CM)
        xq, xs, x_in = at(xq, r0, n), at(xs, r0, n // 32), at(x_in, r0, 2 * n)
        ids, wts, ids_in, wts_in = (at(p, r0, 4 * k) for p in (ids, wts, ids_in, wts_in))
        u = i * fx.Int32(BLOCK) + tid

        def fp8():
            w0, w1 = _ld(xq, u * fx.Int32(2), 2, SYS_CM)
            group = u // fx.Int32(4)
            e = (_ld(xs, group // fx.Int32(4), cm=SYS_CM) >> ((group % fx.Int32(4)) * fx.Int32(8))) & fx.Int32(255)
            return (w0, w1, e), (w0 == fx.Int32(-1)) | (w1 == fx.Int32(-1)) | (e == fx.Int32(255))

        def entry(plane, none):
            def load():
                v = _ld(plane, u, cm=SYS_CM)
                return v, v == fx.Int32(none)

            return load

        if u < lv * fx.Int32(nu):
            store4(x_in, u, dequant(*wait(fp8, late)))
        if u < nr * fx.Int32(k):
            ptr_buf_tensor(ids_in, fx.Int32)[u] = node_id(wait(entry(ids, ID_UNSET), late), lo, ne)
            ptr_buf_tensor(ids, fx.Int32)[u] = fx.Int32(ID_UNSET)
        w = z
        if u < lv * fx.Int32(k):
            w = wait(entry(wts, -1), late)
            ptr_buf_tensor(wts, fx.Int32)[u] = fx.Int32(-1)
        if u < nr * fx.Int32(k):
            ptr_buf_tensor(wts_in, fx.Int32)[u] = w
        fx.barrier()  # a group's four lanes have read its scale
        if u < lv * fx.Int32(nu):
            t = ptr_buf_tensor(xq, fx.Int32)
            t[u * fx.Int32(2)] = fx.Int32(-1)
            t[u * fx.Int32(2) + fx.Int32(1)] = fx.Int32(-1)
            ptr_buf_tensor(xs, fx.Uint8)[u // fx.Int32(4)] = fx.Int32(255).to(fx.Uint8)
        if (i == z) & (tid < fx.Int32(WAVE)):
            gda_of(dev_comm).wait(comm_ops.load_i64_global_agent(at(reqs, q, 8)), coop=cco.CoopScope.WARP)

    return launcher(land, f"mmi_land_n{n}_k{k}{ccqe_tag()}")


@flyc.jit
def _pack_unit(rd, cnt, first, cap, pb, ng, row, uu, raw):
    """Unit ``uu`` of row ``row`` packed into its chunk (``rd``: packed rows from byte ``first``, room for ``cap`` escapes
    before them, their count at ``cnt``); a group's 4 lanes must be active."""
    z, one, ones = fx.Int32(0), fx.Int32(1), fx.Int32(-1)
    es = [(raw[i // 2] >> fx.Int32(7 + 16 * (i % 2))) & fx.Int32(255) for i in range_constexpr(8)]
    top = functools.reduce(_imax, es)
    top = _imax(top, top.shuffle_xor(1, 64))
    top = _imax(top, top.shuffle_xor(2, 64))
    bad, codes = top > fx.Int32(253), z
    for i in range_constexpr(8):
        d, nz = top - es[i], es[i] != z
        bad = bad | (nz & (d > fx.Int32(14)))
        codes = codes | (nz.select(d + one, z) << fx.Int32(4 * i))
    half = []
    for w in raw:
        p = ((w >> fx.Int32(8)) & fx.Int32(0x00800080)) | (w & fx.Int32(0x007F007F))
        half.append((p | (p >> fx.Int32(8))) & fx.Int32(0xFFFF))
    sm0, sm1 = half[0] | (half[1] << fx.Int32(16)), half[2] | (half[3] << fx.Int32(16))
    esc = flag(bad | (codes == ones) | (sm0 == ones) | (sm1 == ones))
    esc = esc | esc.shuffle_xor(1, 64)
    esc = esc | esc.shuffle_xor(2, 64)
    g = uu // fx.Int32(4)
    lane = uu - g * fx.Int32(4)
    if esc != z:
        slot = z
        if lane == z:
            slot = fx.Int32(comm_ops.atomic_add_agent(cnt, one))
        slot = slot | slot.shuffle_xor(1, 64)
        slot = slot | slot.shuffle_xor(2, 64)
        if slot < cap:
            put_bytes(rd, first - (slot + one) * fx.Int32(64) + lane * fx.Int32(16), raw)
        sm0, sm1, codes, top = slot, z, z, fx.Int32(ESC)
    to = first + row * fx.Int32(pb)
    put_bytes(rd, to + uu * fx.Int32(12), [sm0, sm1, codes])
    if lane == z:
        put_bytes(rd, to + fx.Int32(48 * ng) + g, top.to(fx.Int8))


@functools.cache
def build_give(n: int):
    """A return part: the first ``live`` bf16 rows of each chunk of ``src`` (in the window), packed at ``dst``, to the
    peer's rows at window offset ``d``, between their words."""
    nu, ng, pb = n // UNIT, n // 32, 49 * n // 32

    def give(dev_comm: fx.Int64, win: fx.Int64, wl: fx.Int64, words: fx.Int64, gens: fx.Int64, reqs: fx.Int64, peer: fx.Int32,
             m: fx.Int32, nw: fx.Int32, src: fx.Int64, dst: fx.Int64, d: fx.Int64, live: fx.Int64, cnt: fx.Int64):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, _ = _chunk(m, nw)
        nr = _ld(live, q * fx.Int32(2), cm=SYS_CM)
        src, dst, d, cq = at(src, r0, 2 * n), at(dst, r0, 2 * n), at(d, r0, 2 * n), at(cnt, q, CNT)
        first = nr * fx.Int32(2 * n - pb)  # the packed rows' first byte
        cap = first // fx.Int32(64)
        rd, reads = create_buffer_resource_from_addr(dst), []
        for u in _units(i):
            on = u < nr * fx.Int32(nu)
            reads.append((u, on, load4(src, on.select(u, z))))
        for u, on, raw in reads:
            if on:
                row = u // fx.Int32(nu)
                _pack_unit(rd, cq, first, cap, pb, ng, row, u - row * fx.Int32(nu), raw)
        if _last(cq, nw, tid):
            gda = gda_of(dev_comm)
            put, put_value = _put(gda, peer, win, q)
            esc = fx.Int32(comm_ops.load_i64_global_agent(cq))
            raw = esc > cap
            begin = raw.select(z, first - esc * fx.Int32(64))
            g = comm_ops.load_i64_global_agent(at(gens, q, 8)) + fx.Int64(2)
            word, nb = g | fx.Int64(flag(raw)), nr * fx.Int32(2 * n) - begin
            if tid == z:
                put_value(at(words, q, 8) + fx.Int64(HEAD), word)
                if nb > z:
                    put(d + fx.Int64(begin), raw.select(src, dst) - wl + fx.Int64(begin), fx.Int64(nb))
                put_value(at(words, q, 8), word)
            _ring(gda, peer, q, tid, reqs, gens, g, cq)

    return launcher(give, f"mmi_give_n{n}{ccqe_tag()}")


@flyc.jit
def _packed_unset(v, e):
    """Whether a packed unit's words or its group's exponent byte are the sentinel."""
    ones = fx.Int32(-1)
    return (v[0] == ones) | (v[1] == ones) | (v[2] == ones) | (e == fx.Int32(255))


@flyc.jit
def _packed(base, dw, eb, v, e, word, g, late):
    """A packed unit (dword ``dw``) and its exponent byte (byte ``eb``) from their first read, read again until no part is
    the sentinel; bounded, and counted, once the word after the rows has come."""
    if _packed_unset(v, e):
        polls, wait = fx.Int32(0), fx.Int32(1)
        while wait != fx.Int32(0):
            rocdl.s_sleep(1)
            v = _ld(base, dw, 4, SYS_CM)[:3]
            e = (_ld(base, eb // fx.Int32(4), cm=SYS_CM) >> ((eb & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(255)
            polls = polls + flag(fx.Int64(comm_ops.load_i64_acquire(word)) >= g)
            wait = flag(_packed_unset(v, e) & (polls < fx.Int32(LAND_SPIN)))
        if polls > fx.Int32(1):
            count_late(late, _packed_unset(v, e))
    return v, e


@flyc.jit
def _unpack(w0, w1, codes, top):
    """A packed unit's 8 values as four bf16 pairs."""
    out, z = [], fx.Int32(0)
    for i in range_constexpr(4):
        p = ((w0 if i < 2 else w1) >> fx.Int32(16 * (i % 2))) & fx.Int32(0xFFFF)
        p = (p | (p << fx.Int32(8))) & fx.Int32(0x00FF00FF)
        c0, c1 = ((codes >> fx.Int32(8 * i + s)) & fx.Int32(15) for s in (0, 4))
        e0, e1 = ((c == z).select(z, top + fx.Int32(1) - c) for c in (c0, c1))
        sm = ((p & fx.Int32(0x00800080)) << fx.Int32(8)) | (p & fx.Int32(0x007F007F))
        out.append(sm | (e0 << fx.Int32(7)) | (e1 << fx.Int32(23)))
    return out


@functools.cache
def build_add(n: int, shared: bool = False):
    """The peer's :func:`build_give` part as it lands at ``landed``: ``o`` = bf16(f32(b) + f32(landed)), with ``shared``
    then + ``s`` the same way; the sentinel goes back. Row t came as row ``pos[t]`` of its chunk's ``live`` ones, -1: not
    at all, its landed sum is 0. Also this rank's own part's request is waited for."""
    nu, ng, pb = n // UNIT, n // 32, 49 * n // 32

    def add(dev_comm: fx.Int64, words: fx.Int64, gens: fx.Int64, reqs: fx.Int64, m: fx.Int32, nw: fx.Int32, landed: fx.Int64,
            b: fx.Int64, o: fx.Int64, s: fx.Int64, pos: fx.Int64, live: fx.Int64, late: fx.Int64):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, nr = _chunk(m, nw, True)
        lv = _ld(live, q * fx.Int32(2), cm=SYS_CM)
        landed, b, o, s, pos = at(landed, r0, 2 * n), at(b, r0, 2 * n), at(o, r0, 2 * n), at(s, r0, 2 * n), at(pos, r0, 4)
        word, g = at(words, q, 8), comm_ops.load_i64_global_agent(at(gens, q, 8))
        first, end = lv * fx.Int32(2 * n - pb), nr * fx.Int32(nu)
        if (tid == z) & (i * fx.Int32(BLOCK * UP) < end):
            w = comm_ops.spin_until_ge_i64_system(word + fx.Int64(HEAD), g)
            if (w & fx.Int64(1)) != fx.Int64(0):
                comm_ops.spin_until_ge_i64_system(word, g)
            else:  # until its last unit's last word is there, or the word after the rows
                u = _imin((i + fx.Int32(1)) * fx.Int32(BLOCK * UP), end) - fx.Int32(1)
                row = u // fx.Int32(nu)
                last = u - row * fx.Int32(nu)
                row = _ld(pos, row)
                if row >= z:
                    dw = (first + row * fx.Int32(pb)) // fx.Int32(4) + last * fx.Int32(3) + fx.Int32(2)
                    while (_ld(landed, dw, cm=SYS_CM) == fx.Int32(-1)) & (fx.Int64(comm_ops.load_i64_acquire(word)) < g):
                        rocdl.s_sleep(2)
        fx.barrier()
        raw = (_ld(word + fx.Int64(HEAD), z, cm=SYS_CM) & fx.Int32(1)) != z
        units = []
        for u in _units(i):
            on = u < end
            v = on.select(u, z)
            row = v // fx.Int32(nu)
            p = _ld(pos, row)
            own, sh = load4(b, v), load4(s, v) if shared else None
            units.append((on, on & (p >= z), u, _imax(p, z), v - row * fx.Int32(nu), own, sh))

        def finish(u, new, own, sh):
            y = bf16_add(f32_of(own), f32_of(new))
            if const_expr(shared):
                y = bf16_add(f32_of(y), f32_of(sh))
            store4(o, u, y)

        if raw:
            for on, came, u, row, uu, own, sh in units:
                w0, w1, w2, w3 = z, z, z, z
                if came:
                    v = row * fx.Int32(nu) + uu
                    w0, w1, w2, w3 = landed_bf16(landed, v, *load4(landed, v, SYS_CM), late)
                if on:
                    finish(u, [w0, w1, w2, w3], own, sh)
        else:
            reads = []
            for _, _, _, row, uu, _, _ in units:
                p = first + row * fx.Int32(pb)  # its packed row
                dw, eb = p // fx.Int32(4) + uu * fx.Int32(3), p + fx.Int32(48 * ng) + uu // fx.Int32(4)
                reads.append((dw, eb, _ld(landed, dw, 4, SYS_CM)[:3], _ld(landed, eb // fx.Int32(4), cm=SYS_CM)))
            rl = create_buffer_resource_from_addr(landed)
            for (on, came, u, _, _, own, sh), (dw, eb, v, x) in zip(units, reads):
                w0, w1, w2, w3 = z, z, z, z
                if came:
                    e = (x >> ((eb & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(255)
                    v, e = _packed(landed, dw, eb, v, e, word, g, late)
                    if e == fx.Int32(ESC):
                        t = first // fx.Int32(16) - (v[0] + fx.Int32(1)) * fx.Int32(4) + (u & fx.Int32(3))
                        w0, w1, w2, w3 = landed_bf16(landed, t, *load4(landed, t, SYS_CM), late)
                    else:
                        w0, w1, w2, w3 = _unpack(*v, e)
                    put_bytes(rl, dw * fx.Int32(4), [fx.Int32(-1)] * 3)
                    put_bytes(rl, eb, fx.Int32(-1).to(fx.Int8))
                if on:
                    finish(u, [w0, w1, w2, w3], own, sh)
        if (i == z) & (tid < fx.Int32(WAVE)):
            gda_of(dev_comm).wait(comm_ops.load_i64_global_agent(at(reqs, q, 8)), coop=cco.CoopScope.WARP)

    return launcher(add, f"mmi_add_n{n}{'_sh' if shared else ''}{ccqe_tag()}")


class Prefill(Rail):
    """The rail window of the large calls and their legs, over the leg parts of a call: part ``j`` is rows [a, a + m)."""

    def __init__(self, rail_comm, **kw):
        super().__init__(rail_comm, contexts=NQ, inputs=True, **kw)
        zeros = dict(dtype=torch.int64, device=self.device)
        self.cnt = torch.zeros((PARTS, NQ * CNT // 8), **zeros)
        self.live = torch.zeros((PARTS, NQ), **zeros)
        self.pos = torch.zeros(self.M, dtype=torch.int32, device=self.device)

    def _nw(self, m: int, up: int = UP) -> int:
        """Workgroups a chunk."""
        return max(1, -(-(-(-m // NQ)) * (self.H // UNIT) // (BLOCK * up)))

    def _part(self, leg: str, j: int) -> tuple:
        """Part ``j``'s words (window offset), generations, requests."""
        gen, req = (self.genx, self.reqx) if leg == "x" else (self.genr, self.reqr)
        return self.off["f" + leg] + j * PART, gen.data_ptr() + j * PART, req.data_ptr() + j * PART

    def scan(self, parts, ids) -> None:
        """A call's first launch: which rows of its parts, ``parts`` rows each, need the peer's node."""
        if len(parts) >= PARTS:  # (the last one is the probe's)
            raise ValueError(f"at most {PARTS - 1} leg parts a call, got {len(parts)}")
        c = max(-(-m // NQ) for m in parts)
        per = max(4, 1 << (-(-c // 64) - 1).bit_length())
        planes, none = (ids, self.pos, self.live), [0] * (4 - len(parts))
        start(build_scan(self.K, per), *(t.data_ptr() for t in planes), *parts, *none, self.lo_peer, self.enode, NQ * len(parts))

    def send(self, j: int, a: int, m: int, x, wts, ids, copy: bool = False) -> None:
        """Own rows [a, a + m) to the peer. ``copy``: a node call reads them in the window."""
        nw, o, s = self._nw(m), self.off, slice(a, a + m)
        planes = x, ids, wts, self.xq, self.xs, self.ids, self.wts, self.ids_in, self.x_in, self.wts_in, self.pos
        start(build_send(self.H, self.K, copy), self.dc.ptr, self.win.handle, self.wl, *self._part("x", j), self.peer, self.M,
              o["wtl"] - o["wts"], m, nw, *(t[s].data_ptr() for t in planes), self.live[j].data_ptr(), self.cnt[j].data_ptr(),
              self.lo, self.enode, NQ * nw)

    def land(self, j: int, a: int, m: int, n: int) -> None:
        """The peer's rows [a, a + m) of a call of ``n`` rows: bf16 rows, ids and weights at rows n + a on of the
        window."""
        nw, s, d = self._nw(m, 1), slice(self.M + a, self.M + a + m), slice(n + a, n + a + m)
        words, gens, reqs = self._part("x", j)
        planes = self.xq[s], self.xs[s], self.ids[s], self.wtl[a : a + m], self.x_in[d], self.ids_in[d], self.wts_in[d]
        start(build_land(self.H, self.K), self.dc.ptr, self.wl + words, gens, reqs, m, nw, *(t.data_ptr() for t in planes),
              self.late.data_ptr() + 8, self.lo, self.enode, NQ * nw)

    def give(self, j: int, a: int, m: int) -> None:
        """The relayed rows' sums ``rb[a : a + m]`` to the peer, packed in the own half of ``x_in`` (no node call reads it
        any more)."""
        nw = self._nw(m)
        start(build_give(self.H), self.dc.ptr, self.win.handle, self.wl, *self._part("r", j), self.peer, m, nw,
              self.rb[a:].data_ptr(), self.x_in[a:].data_ptr(), self.off["rb"] + (self.M + a) * self.H * 2,
              self.wl + self._part("x", j)[0], self.cnt[j].data_ptr(), NQ * nw)

    def add(self, j: int, a: int, m: int, y, base, shared=None) -> None:
        """``y[a : a + m]`` = ``base`` + the peer's sums of these rows, then + ``shared``."""
        nw = self._nw(m)
        words, gens, reqs = self._part("r", j)
        planes = *(t[a:].data_ptr() for t in (self.rb[self.M :], base, y)), 0 if shared is None else shared[a:].data_ptr()
        start(build_add(self.H, shared is not None), self.dc.ptr, self.wl + words, gens, reqs, m, nw, *planes,
              self.pos[a:].data_ptr(), self.live[j].data_ptr(), self.late.data_ptr(), NQ * nw)

    def out2(self, n: int):
        """bf16 [2 n, H] whose second half is the sums the return sends, ``rb[:n]`` (n <= ``own_rows``)."""
        a = self.wl + self.off["rb"] - n * self.H * 2
        return from_gpu_ptr(a, (2 * n * self.H,), torch.bfloat16).view(2 * n, self.H)
