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
"""P's rail launches: the lossless packed bf16 return (12.25 bits a value, any bf16 bits) and the row skip.

A leg part's rows go by QP chunk (ceil(m / NQ) rows a QP), and every launch here runs a chunk's workgroups together:
:func:`build_pre` quantizes own rows and :func:`build_pack` packs the peer's sums, and the workgroup that finishes a
chunk posts it; :func:`build_add` adds the landed sums as they arrive.

Packing: a 32-group of a row is 48 B + 1 B: the group's largest biased exponent E in the row's exponent plane, and for
each of its 4 units (8 values) 12 B: 8 bytes sign | mantissa, 8 nibbles c = 1 + E - e (0: e = 0, zeros and
denormals). A group that does not fit (a value more than 14 binades below E, E > 253, or a word of ones) escapes: its
first word is the slot of its 64 raw bytes. A row packs to ``49 H / 32`` bytes.

A chunk of ``r`` rows lands inside its raw rows' place in the peer's landed plane: the packed rows end there, the
escapes (slot 0 next to them) come before, one write. A chunk whose escapes do not fit goes as raw rows. The word
``generation | raw`` goes before the rows and again after them. All-ones words never travel packed, so the landed
plane's sentinel (every byte 0xFF between calls) tells the bytes not there yet.

Row skip (``skip``): own rows without an expert on the peer's node (padding rows too) do not travel. :func:`build_scan`
gives each other row its place in its chunk; the exchange's word carries the chunk's live rows, and the return brings
that many back. Every count stays on the GPU.
"""

# ruff: noqa: E741

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import T, const_expr, range_constexpr, rocdl

from .._vendor.small import comm_ops
from .._vendor.small.buffer_ops import buffer_store, create_buffer_resource_from_addr
from .._vendor.small.tensor_shim import buf_copy_load, ptr_buf_tensor
from .._vendor.small_node.communication import (
    ccqe_tag,
    load_i64_global_agent_relaxed,
    load_i64_global_system_relaxed,
    spin_until_ge_i64_sleep_relaxed,
    store_i64_global_relaxed,
)
from . import post, wire

BLOCK = 256
WAVE = 64
NQ = 8  # QPs (chunks) a leg part
UNIT = 8  # bf16 values a thread's unit; a 32-group = 4 adjacent lanes
UP = 2  # units a thread
WT = post.WT
ESC = 254  # the exponent byte of an escaped group (255: the sentinel)
CNT_STRIDE = (
    128  # bytes between chunks' counters: escapes, finished workgroups (int64 each)
)
CNT_PART = NQ * CNT_STRIDE  # bytes between parts'
WORDS = 128  # these legs' words, generations and requests in a part's PART bytes
HEAD = 64  # the words before the rows, behind those after them
_VER = 8


def row_bytes(n: int) -> int:
    """Bytes of a packed row of ``n`` values."""
    return 49 * n // 32


def _sk(skip):
    return "_sk" if skip else ""


def _imax(a, b):
    return (a > b).select(a, b)


def _imin(a, b):
    return (a < b).select(a, b)


def _chunk(m, nw, inter=False):
    """(chunk, index in it, its first row, its rows) of this workgroup: ``nw`` workgroups a chunk, chunk after chunk
    (``inter``: chunk by chunk in turn), ``m`` rows a leg part."""
    b = fx.Int32(fx.block_idx.x)
    q = b % fx.Int32(NQ) if inter else b // nw
    i = b // fx.Int32(NQ) if inter else b - q * nw
    c = (m + fx.Int32(NQ - 1)) // fx.Int32(NQ)
    nr = _imin(_imax(m - q * c, fx.Int32(0)), c)
    return q, i, _imin(q * c, m - fx.Int32(1)), nr


def _at(base, r0, row):
    """Address of row ``r0`` of a plane of ``row`` bytes a row."""
    return base + fx.Int64(r0) * fx.Int64(row)


def _ld(base, dw, k, cm=0):
    """``k`` (1, 2, 4) dwords at dword ``dw`` of ``base``."""
    t = ptr_buf_tensor(base, fx.Int32, unit_elems=k, unit_stride=1)
    v = buf_copy_load(t, dw, fx.Int32, unit_elems=k, cache_modifier=cm)
    return fx.Int32(v) if k == 1 else [fx.Int32(fx.Vector(v)[i]) for i in range(k)]


def _live(live, q):
    """Live rows of chunk ``q``: the low half of int64 ``q`` at ``live``."""
    return _ld(live, q * fx.Int32(2), 1, wire.SYS_CM)


def _store(rs, at, v):
    """Written through at byte ``at``: the NIC reads or writes there."""
    if isinstance(v, list):
        v = fx.Vector.from_elements(v, fx.Int32)
    buffer_store(v, rs, at, cache_modifier=WT, offset_is_bytes=True)


@flyc.jit
def _last(cnt, nw, tid):
    """After this workgroup's stores: 1 in the wave (the first) that has to post, of the chunk's last workgroup."""
    post._vm_wait()
    fx.barrier()
    last = fx.Int32(0)
    if tid < fx.Int32(WAVE):
        if tid == fx.Int32(0):
            old = fx.Int32(comm_ops.atomic_add_agent(cnt + fx.Int64(8), fx.Int32(1)))
            last = (old == nw - fx.Int32(1)).select(fx.Int32(1), fx.Int32(0))
        last = comm_ops.wave_uniform_i32(last)
    return last


def _gda(dev_comm):
    return cco.DevComm(dev_comm).gda(0, doorbell=cco.GdaDoorbell.CALLER_ORDERED)


@functools.cache
def build_pre(n, k, skip=False, up=UP):
    """Launcher(dev_comm, win, wl, word_off, gen_ptr, req_ptr, peer, shift, wtl, m, nw, x, ids, wts, q, s, idsw, wtsw,
    idsn, pos, live, cnt, lo, ne, grid, stream): an exchange part of ``m`` own rows: the fp8 wire, ids and weights in
    the window (``wl``: its address) and to the peer's rows ``shift`` further on (the weights: ``wtl`` bytes further),
    then the word; ``idsn``: the ids
    masked to experts [lo, lo + ne). ``skip``: a chunk's live rows first (``pos``), then ids of -1; the word is
    ``generation << 32 | live rows``. ``up``: units a thread."""
    nu = n // UNIT
    team, thread, warp = cco.Team.GDA, cco.CoopScope.THREAD, cco.CoopScope.WARP

    @flyc.kernel(
        name=f"mmi_prex{_VER}_n{n}_k{k}_u{up}{_sk(skip)}{ccqe_tag()}",
        known_block_size=[BLOCK, 1, 1],
    )
    def pre(
        dev_comm: fx.Int64,
        win: fx.Int64,
        wl: fx.Int64,
        word_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        shift: fx.Int32,
        wtl: fx.Int64,
        m: fx.Int32,
        nw: fx.Int32,
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        qp: fx.Int64,
        sp: fx.Int64,
        idsw: fx.Int64,
        wtsw: fx.Int64,
        idsn: fx.Int64,
        pos: fx.Int64,
        live: fx.Int64,
        cnt: fx.Int64,
        lo: fx.Int32,
        ne: fx.Int32,
    ):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, nr = _chunk(m, nw)
        lv = _live(live, q) if skip else nr
        qp, sp = _at(qp, r0, n), _at(sp, r0, n // 32)
        idsw, wtsw = _at(idsw, r0, 4 * k), _at(wtsw, r0, 4 * k)
        ps = _at(pos, r0, 4)
        rq, rs = map(create_buffer_resource_from_addr, (qp, sp))
        ri, rw = map(create_buffer_resource_from_addr, (idsw, wtsw))
        xb = ptr_buf_tensor(_at(x, r0, 2 * n), fx.Int32, unit_elems=4)
        st = []
        for j in range_constexpr(up):
            u = (i * fx.Int32(up) + fx.Int32(j)) * fx.Int32(BLOCK) + tid
            on = u < nr * fx.Int32(nu)
            uc = on.select(u, z)
            v = uc
            raw = wire._ld(xb, uc, 16)
            if const_expr(skip):
                row = uc // fx.Int32(nu)
                p = _ld(ps, row, 1)
                on = on & (p >= z)
                v = p * fx.Int32(nu) + (uc - row * fx.Int32(nu))
            st.append((on, v, raw))
        for j in range_constexpr(up):
            on, v, raw = st[j]
            words, e8m0 = post._quant_vals(raw)
            if on:
                _store(rq, v * fx.Int32(8), words)
                _store(rs, v // fx.Int32(4), e8m0.to(fx.Int8))
        e = i * fx.Int32(BLOCK) + tid
        if e < nr * fx.Int32(k):
            g = _ld(_at(ids, r0, 4 * k), e, 1)
            w = _ld(_at(wts, r0, 4 * k), e, 1)
            ptr_buf_tensor(_at(idsn, r0, 4 * k), fx.Int32)[e] = wire._node_id(g, lo, ne)
            if const_expr(skip):
                row = e // fx.Int32(k)
                p = _ld(ps, row, 1)
                if p >= z:
                    t = (p * fx.Int32(k) + (e - row * fx.Int32(k))) * fx.Int32(4)
                    _store(ri, t, g)
                    _store(rw, t, w)
                if row >= lv:
                    _store(ri, e * fx.Int32(4), fx.Int32(-1))
            else:
                _store(ri, e * fx.Int32(4), g)
                _store(rw, e * fx.Int32(4), w)
        cq = _at(cnt, q, CNT_STRIDE)
        if _last(cq, nw, tid) != z:
            gda = _gda(dev_comm)
            gp = _at(gen_ptr, q, 8)
            l1, l2 = tid == fx.Int32(1), tid == fx.Int32(2)
            l0, l3 = tid == z, tid == fx.Int32(3)
            row = l0.select(fx.Int32(n), l1.select(fx.Int32(n // 32), fx.Int32(4 * k)))
            src = l0.select(qp, l1.select(sp, l2.select(idsw, wtsw))) - wl
            nb = fx.Int64(l2.select(nr, lv) * row)
            if (l0 | l1 | l2 | l3) & (nb > fx.Int64(0)):
                gda.put(
                    peer,
                    win,
                    src + l3.select(wtl, fx.Int64(shift) * fx.Int64(row)),
                    win,
                    src,
                    nb,
                    coop=thread,
                    team=team,
                    ctx=q,
                )
            g = fx.Int64(load_i64_global_agent_relaxed(gp)) + fx.Int64(1 << 32)
            if tid == z:
                gda.put_value(
                    peer,
                    win,
                    _at(word_off, q, 8),
                    g | fx.Int64(lv),
                    coop=thread,
                    team=team,
                    ctx=q,
                )
            req = gda.flush_async(peer, coop=warp, team=team, ctx=q)
            if tid == z:
                store_i64_global_relaxed(_at(req_ptr, q, 8), fx.Int64(req))
                store_i64_global_relaxed(gp, g)
                store_i64_global_relaxed(cq + fx.Int64(8), fx.Int64(0))

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        wl: fx.Int64,
        word_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        shift: fx.Int32,
        wtl: fx.Int64,
        m: fx.Int32,
        nw: fx.Int32,
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        qp: fx.Int64,
        sp: fx.Int64,
        idsw: fx.Int64,
        wtsw: fx.Int64,
        idsn: fx.Int64,
        pos: fx.Int64,
        live: fx.Int64,
        cnt: fx.Int64,
        lo: fx.Int32,
        ne: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        # fmt: off
        pre(dev_comm, win, wl, word_off, gen_ptr, req_ptr, peer, shift, wtl, m, nw, x, ids, wts, qp, sp, idsw, wtsw, idsn,
            pos, live, cnt, lo, ne).launch(grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream)
        # fmt: on

    return launch


@flyc.jit
def _pack_unit(rd, cnt, first, cap, pb, ng, row, uu, raw):
    """Unit ``uu`` of row ``row`` packed into its chunk (``rd``: packed rows from byte ``first``, room for ``cap``
    escapes before them, their count at ``cnt``); a group's 4 lanes must be active."""
    z, one, ones = fx.Int32(0), fx.Int32(1), fx.Int32(-1)
    ws = [fx.Int32(raw[i]) for i in range_constexpr(4)]
    es = [
        (ws[i // 2] >> fx.Int32(7 + 16 * (i % 2))) & fx.Int32(255)
        for i in range_constexpr(8)
    ]
    top = functools.reduce(_imax, es)
    top = _imax(top, top.shuffle_xor(1, 64))
    top = _imax(top, top.shuffle_xor(2, 64))
    bad, codes = top > fx.Int32(253), z
    for i in range_constexpr(8):
        d, nz = top - es[i], es[i] != z
        bad = bad | (nz & (d > fx.Int32(14)))
        codes = codes | (nz.select(d + one, z) << fx.Int32(4 * i))
    half = []
    for i in range_constexpr(4):
        p = ((ws[i] >> fx.Int32(8)) & fx.Int32(0x00800080)) | (
            ws[i] & fx.Int32(0x007F007F)
        )
        half.append((p | (p >> fx.Int32(8))) & fx.Int32(0xFFFF))
    sm0 = half[0] | (half[1] << fx.Int32(16))
    sm1 = half[2] | (half[3] << fx.Int32(16))
    esc = (bad | (codes == ones) | (sm0 == ones) | (sm1 == ones)).select(one, z)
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
            _store(rd, first - (slot + one) * fx.Int32(64) + lane * fx.Int32(16), raw)
        sm0, sm1, codes, top = slot, z, z, fx.Int32(ESC)
    at = first + row * fx.Int32(pb)
    _store(rd, at + uu * fx.Int32(12), [sm0, sm1, codes])
    if lane == z:
        _store(rd, at + fx.Int32(48 * ng) + g, top.to(fx.Int8))


@functools.cache
def build_pack(n, skip=False, up=UP):
    """Launcher(dev_comm, win, wl, word_off, gen_ptr, req_ptr, peer, m, nw, src, dst, d, live, cnt, grid, stream): a
    return part: the bf16 rows ``src`` (in the window) packed at ``dst`` and posted to window offset ``d`` of the peer
    between two words ``generation | raw`` (generations step by 2). ``skip``: a chunk's first ``live`` rows. ``up``:
    units a thread."""
    nu, ng, pb = n // UNIT, n // 32, row_bytes(n)
    team, thread, warp = cco.Team.GDA, cco.CoopScope.THREAD, cco.CoopScope.WARP

    @flyc.kernel(
        name=f"mmi_packr{_VER}_n{n}_u{up}{_sk(skip)}{ccqe_tag()}",
        known_block_size=[BLOCK, 1, 1],
    )
    def pack(
        dev_comm: fx.Int64,
        win: fx.Int64,
        wl: fx.Int64,
        word_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        m: fx.Int32,
        nw: fx.Int32,
        src: fx.Int64,
        dst: fx.Int64,
        d: fx.Int64,
        live: fx.Int64,
        cnt: fx.Int64,
    ):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, nr = _chunk(m, nw)
        nr = _live(live, q) if skip else nr
        src, dst, d = _at(src, r0, 2 * n), _at(dst, r0, 2 * n), _at(d, r0, 2 * n)
        first = nr * fx.Int32(2 * n - pb)  # the packed rows' first byte
        cap = first // fx.Int32(64)
        cq = _at(cnt, q, CNT_STRIDE)
        sb = ptr_buf_tensor(src, fx.Int32, unit_elems=4)
        rd = create_buffer_resource_from_addr(dst)
        st = []
        for j in range_constexpr(up):
            u = (i * fx.Int32(up) + fx.Int32(j)) * fx.Int32(BLOCK) + tid
            on = u < nr * fx.Int32(nu)
            st.append((u, on, wire._ld(sb, on.select(u, z), 16)))
        for j in range_constexpr(up):
            u, on, raw = st[j]
            if on:
                row = u // fx.Int32(nu)
                _pack_unit(rd, cq, first, cap, pb, ng, row, u - row * fx.Int32(nu), raw)
        if _last(cq, nw, tid) != z:
            gda = _gda(dev_comm)
            gp = _at(gen_ptr, q, 8)
            esc = fx.Int32(fx.Int64(load_i64_global_agent_relaxed(cq)))
            raw_ = esc > cap
            g = fx.Int64(load_i64_global_agent_relaxed(gp)) + fx.Int64(2)
            word = g | raw_.select(fx.Int64(1), fx.Int64(0))
            at = raw_.select(z, first - esc * fx.Int32(64))
            nb = nr * fx.Int32(2 * n) - at
            wo = _at(word_off, q, 8)
            if tid == z:
                gda.put_value(
                    peer,
                    win,
                    wo + fx.Int64(HEAD),
                    word,
                    coop=thread,
                    team=team,
                    ctx=q,
                )
                if nb > z:
                    gda.put(
                        peer,
                        win,
                        d + fx.Int64(at),
                        win,
                        raw_.select(src, dst) - wl + fx.Int64(at),
                        fx.Int64(nb),
                        coop=thread,
                        team=team,
                        ctx=q,
                    )
                gda.put_value(peer, win, wo, word, coop=thread, team=team, ctx=q)
            req = gda.flush_async(peer, coop=warp, team=team, ctx=q)
            if tid == z:
                store_i64_global_relaxed(_at(req_ptr, q, 8), fx.Int64(req))
                store_i64_global_relaxed(gp, g)
                store_i64_global_relaxed(cq, fx.Int64(0))
                store_i64_global_relaxed(cq + fx.Int64(8), fx.Int64(0))

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        wl: fx.Int64,
        word_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        m: fx.Int32,
        nw: fx.Int32,
        src: fx.Int64,
        dst: fx.Int64,
        d: fx.Int64,
        live: fx.Int64,
        cnt: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        # fmt: off
        pack(dev_comm, win, wl, word_off, gen_ptr, req_ptr, peer, m, nw, src, dst, d, live, cnt).launch(
            grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream)
        # fmt: on

    return launch


@flyc.jit
def _late(w0, w1, w2, e):
    """1 while a packed unit's words or its group's exponent byte are the sentinel."""
    ones = fx.Int32(-1)
    return ((w0 == ones) | (w1 == ones) | (w2 == ones) | (e == fx.Int32(255))).select(
        fx.Int32(1), fx.Int32(0)
    )


@flyc.jit
def _spin(word, g, base, dw):
    """Until dword ``dw`` of ``base`` is not the sentinel, or the word after the rows has come."""
    go = fx.Int32(1)
    while go != fx.Int32(0):
        v = _ld(base, dw, 1, wire.SYS_CM)
        w = fx.Int64(load_i64_global_system_relaxed(word))
        go = ((v == fx.Int32(-1)) & (w < g)).select(fx.Int32(1), fx.Int32(0))
        if go != fx.Int32(0):
            rocdl.s_sleep(2)


@flyc.jit
def _fix(base, dw, dwe, sh, w0, w1, w2, e, word, g, late):
    """Re-read a packed unit (dword ``dw``) and its exponent byte until no part is the sentinel; bounded once the word
    after the rows has come."""
    go = _late(w0, w1, w2, e)
    if go != fx.Int32(0):
        polls = fx.Int32(0)
        while go != fx.Int32(0):
            rocdl.s_sleep(1)
            v = _ld(base, dw, 4, wire.SYS_CM)
            w0, w1, w2 = v[0], v[1], v[2]
            e = (_ld(base, dwe, 1, wire.SYS_CM) >> sh) & fx.Int32(255)
            behind = fx.Int64(load_i64_global_system_relaxed(word)) >= g
            polls = behind.select(polls + fx.Int32(1), polls)
            go = (polls < fx.Int32(post.LAND_SPIN)).select(
                _late(w0, w1, w2, e), fx.Int32(0)
            )
        if polls > fx.Int32(1):
            comm_ops.atomic_add_agent(late, fx.Int32(1))
    return w0, w1, w2, e


@flyc.jit
def _raw_unit(base, u, late):
    """The four landed bf16 pairs of raw unit ``u``, waited for; the sentinel goes back."""
    lb = ptr_buf_tensor(base, fx.Int32, unit_elems=4)
    r = _ld(base, u * fx.Int32(4), 4, wire.SYS_CM)
    w0, w1, w2, w3 = post._land_fix(lb, u, r[0], r[1], r[2], r[3], late)
    post._land_reset(create_buffer_resource_from_addr(base), u)
    return w0, w1, w2, w3


@flyc.jit
def _decode(w0, w1, codes, top):
    """A packed unit's 8 values as four bf16 pairs."""
    out = []
    for i in range_constexpr(4):
        p = ((w0 if i < 2 else w1) >> fx.Int32(16 * (i % 2))) & fx.Int32(0xFFFF)
        p = (p | (p << fx.Int32(8))) & fx.Int32(0x00FF00FF)
        c0 = (codes >> fx.Int32(8 * i)) & fx.Int32(15)
        c1 = (codes >> fx.Int32(8 * i + 4)) & fx.Int32(15)
        z = fx.Int32(0)
        e0 = (c0 == z).select(z, top + fx.Int32(1) - c0)
        e1 = (c1 == z).select(z, top + fx.Int32(1) - c1)
        out.append(
            ((p & fx.Int32(0x00800080)) << fx.Int32(8))
            | (p & fx.Int32(0x007F007F))
            | (e0 << fx.Int32(7))
            | (e1 << fx.Int32(23))
        )
    return out[0], out[1], out[2], out[3]


@functools.cache
def build_add(n, shared=False, skip=False, up=UP):
    """Launcher(dev_comm, words, gen_ptr, req_ptr, m, nw, l, b, o, s, pos, live, late, grid, stream): a return part's
    rows as they land at ``l``: ``o = bf16(f32(b) + f32(l))``, with ``shared`` then ``o = bf16(f32(o) + f32(s))``; the
    sentinel goes back. It also waits for the part's own post (``req_ptr``). ``skip``: row ``t`` came as row ``pos[t]``
    of its chunk's ``live`` rows, -1: not at all, its landed sum is 0. ``late``: counts the units that were not there
    behind their word."""
    nu, ng, pb = n // UNIT, n // 32, row_bytes(n)

    @flyc.kernel(
        name=f"mmi_addr{_VER}_n{n}_u{up}{'_sh' if shared else ''}{_sk(skip)}{ccqe_tag()}",
        known_block_size=[BLOCK, 1, 1],
    )
    def addk(
        dev_comm: fx.Int64,
        words: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        m: fx.Int32,
        nw: fx.Int32,
        l: fx.Int64,
        b: fx.Int64,
        o: fx.Int64,
        s: fx.Int64,
        pos: fx.Int64,
        live: fx.Int64,
        late: fx.Int64,
    ):
        tid, z = fx.Int32(fx.thread_idx.x), fx.Int32(0)
        q, i, r0, nr = _chunk(m, nw, True)
        lv = _live(live, q) if skip else nr
        l, b, o = _at(l, r0, 2 * n), _at(b, r0, 2 * n), _at(o, r0, 2 * n)
        s, ps = _at(s, r0, 2 * n), _at(pos, r0, 4)
        word = _at(words, q, 8)
        g = fx.Int64(load_i64_global_agent_relaxed(_at(gen_ptr, q, 8)))
        first = lv * fx.Int32(2 * n - pb)
        end = nr * fx.Int32(nu)
        if (tid == z) & (i * fx.Int32(BLOCK * up) < end):
            w = fx.Int64(spin_until_ge_i64_sleep_relaxed(word + fx.Int64(HEAD), g, 2))
            if (w & fx.Int64(1)) != fx.Int64(0):
                spin_until_ge_i64_sleep_relaxed(word, g, 2)
            else:  # its last unit's last word
                u = _imin((i + fx.Int32(1)) * fx.Int32(BLOCK * up), end) - fx.Int32(1)
                row = u // fx.Int32(nu)
                uu = u - row * fx.Int32(nu)
                if const_expr(skip):
                    row = _ld(ps, row, 1)
                if row >= z:
                    at = first + row * fx.Int32(pb)
                    _spin(
                        word, g, l, at // fx.Int32(4) + uu * fx.Int32(3) + fx.Int32(2)
                    )
        fx.barrier()
        raw = (_ld(word + fx.Int64(HEAD), z, 1, wire.SYS_CM) & fx.Int32(1)) != z
        rl = create_buffer_resource_from_addr(l)
        bb = ptr_buf_tensor(b, fx.Int32, unit_elems=4)
        sb = ptr_buf_tensor(s, fx.Int32, unit_elems=4)
        ob = ptr_buf_tensor(o, fx.Int32, unit_elems=4)

        def unit(j):
            """(in the chunk, its landed row came, unit, landed row, unit of the row, base, shared) of unit ``j``."""
            u = (i * fx.Int32(up) + fx.Int32(j)) * fx.Int32(BLOCK) + tid
            on = u < end
            uc = on.select(u, z)
            row = uc // fx.Int32(nu)
            uu = uc - row * fx.Int32(nu)
            came = on
            if skip:
                p = _ld(ps, row, 1)
                came = on & (p >= z)
                row = _imax(p, z)
            sv = wire._ld(sb, uc, 16) if shared else None
            return on, came, uc, row, uu, wire._ld(bb, uc, 16), sv

        def f32(v):
            return fx.Vector(v).bitcast(fx.BFloat16).to(fx.Float32)

        def put(uc, w, base, sv):
            y = (f32(base) + f32(fx.Vector.from_elements(w, fx.Int32))).to(fx.BFloat16)
            if shared:
                y = (y.to(fx.Float32) + f32(sv)).to(fx.BFloat16)
            wire._st(ob, uc, y.bitcast(fx.Int32), 16)

        if raw:
            for j in range_constexpr(up):
                on, came, uc, row, uu, base, sv = unit(j)
                w0, w1, w2, w3 = z, z, z, z
                if came:
                    w0, w1, w2, w3 = _raw_unit(l, row * fx.Int32(nu) + uu, late)
                if on:
                    put(uc, [w0, w1, w2, w3], base, sv)
        else:
            st = []
            for j in range_constexpr(up):
                on, came, uc, row, uu, base, sv = unit(j)
                at = first + row * fx.Int32(pb)  # its packed row
                dw = at // fx.Int32(4) + uu * fx.Int32(3)
                eb = at + fx.Int32(48 * ng) + uu // fx.Int32(4)
                v = _ld(l, dw, 4, wire.SYS_CM)
                x = _ld(l, eb // fx.Int32(4), 1, wire.SYS_CM)
                st.append((on, came, uc, dw, eb, v, x, base, sv))
            for j in range_constexpr(up):
                on, came, uc, dw, eb, v, x, base, sv = st[j]
                w0, w1, w2, w3 = z, z, z, z
                if came:
                    dwe, sh = eb // fx.Int32(4), (eb & fx.Int32(3)) * fx.Int32(8)
                    e = (x >> sh) & fx.Int32(255)
                    w0, w1, w2, e = _fix(
                        l, dw, dwe, sh, v[0], v[1], v[2], e, word, g, late
                    )
                    if e == fx.Int32(ESC):
                        t = first // fx.Int32(16) - (w0 + fx.Int32(1)) * fx.Int32(4)
                        w0, w1, w2, w3 = _raw_unit(l, t + (uc & fx.Int32(3)), late)
                    else:
                        w0, w1, w2, w3 = _decode(w0, w1, w2, e)
                    _store(rl, dw * fx.Int32(4), [fx.Int32(-1)] * 3)
                    _store(rl, eb, fx.Int32(-1).to(fx.Int8))
                if on:
                    put(uc, [w0, w1, w2, w3], base, sv)
        if (i == z) & (tid < fx.Int32(WAVE)):
            req = fx.Int64(load_i64_global_agent_relaxed(_at(req_ptr, q, 8)))
            _gda(dev_comm).wait(req, coop=cco.CoopScope.WARP)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        words: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        m: fx.Int32,
        nw: fx.Int32,
        l: fx.Int64,
        b: fx.Int64,
        o: fx.Int64,
        s: fx.Int64,
        pos: fx.Int64,
        live: fx.Int64,
        late: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        addk(
            dev_comm, words, gen_ptr, req_ptr, m, nw, l, b, o, s, pos, live, late
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


@functools.cache
def build_mid(n, k):
    """Launcher(q, s, o, idsw, idsn, wtl, wts, late, words, m, nw, lo, ne, grid, stream): :func:`wire.build_mid` of an
    exchange part with the row skip: of a chunk only its word's live rows came (all of its ids); the others are not
    waited for and get weight 0."""
    nu, spin = n // UNIT, post.LAND_SPIN

    @flyc.kernel(name=f"mmi_midsk{_VER}_n{n}_k{k}", known_block_size=[BLOCK, 1, 1])
    def mid(
        qp: fx.Int64,
        sp: fx.Int64,
        o: fx.Int64,
        idsw: fx.Int64,
        idsn: fx.Int64,
        wtl: fx.Int64,
        wts: fx.Int64,
        late: fx.Int64,
        words: fx.Int64,
        m: fx.Int32,
        nw: fx.Int32,
        lo: fx.Int32,
        ne: fx.Int32,
    ):
        q, i, r0, nr = _chunk(m, nw)
        lv = _live(words, q)
        qp, sp, o = _at(qp, r0, n), _at(sp, r0, n // 32), _at(o, r0, 2 * n)
        idsw, idsn, wtl, wts = (_at(p, r0, 4 * k) for p in (idsw, idsn, wtl, wts))
        u = i * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x)
        if u < lv * fx.Int32(nu):
            w0, w1, e = wire._land_unit(qp, sp, u, late, spin)
            wire._deq_unit(w0, w1, e, o, u)
        if u < nr * fx.Int32(k):
            g = wire._land_word(idsw, u, -2, late, spin)
            ptr_buf_tensor(idsn, fx.Int32)[u] = wire._node_id(g, lo, ne)
            ptr_buf_tensor(idsw, fx.Int32)[u] = fx.Int32(-2)
        w = fx.Int32(0)
        if u < lv * fx.Int32(k):
            w = wire._land_word(wtl, u, -1, late, spin)
            ptr_buf_tensor(wtl, fx.Int32)[u] = fx.Int32(-1)
        if u < nr * fx.Int32(k):
            ptr_buf_tensor(wts, fx.Int32)[u] = w
        fx.barrier()  # a group's four lanes have read its scale
        if u < lv * fx.Int32(nu):
            wire._st(
                ptr_buf_tensor(qp, fx.Int32, unit_elems=2),
                u,
                fx.Vector.from_elements([fx.Int32(-1)] * 2, fx.Int32),
                8,
            )
            ptr_buf_tensor(sp, fx.Uint8)[u // fx.Int32(4)] = fx.Int32(255).to(fx.Uint8)

    @flyc.jit
    def launch(
        qp: fx.Int64,
        sp: fx.Int64,
        o: fx.Int64,
        idsw: fx.Int64,
        idsn: fx.Int64,
        wtl: fx.Int64,
        wts: fx.Int64,
        late: fx.Int64,
        words: fx.Int64,
        m: fx.Int32,
        nw: fx.Int32,
        lo: fx.Int32,
        ne: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        mid(qp, sp, o, idsw, idsn, wtl, wts, late, words, m, nw, lo, ne).launch(
            grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


@functools.cache
def build_scan(k, per):
    """Launcher(ids, pos, live, m0, m1, m2, m3, lo, ne, grid, stream): the live rows of up to 4 leg parts of ``m0`` ..
    ``m3`` rows, one after another from ``ids``' first: rows with an expert in [lo, lo + ne). ``pos[t]``: row t's
    place among its chunk's live rows, -1 for another; ``live``: every chunk's count (NQ int64 a part). A wave a chunk,
    ``per`` rows a lane."""

    @flyc.kernel(name=f"mmi_scan{_VER}_k{k}_p{per}", known_block_size=[64, 1, 1])
    def scan(
        ids: fx.Int64,
        pos: fx.Int64,
        live: fx.Int64,
        m0: fx.Int32,
        m1: fx.Int32,
        m2: fx.Int32,
        m3: fx.Int32,
        lo: fx.Int32,
        ne: fx.Int32,
    ):
        blk, lane = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
        z = fx.Int32(0)
        j, q = blk // fx.Int32(NQ), blk % fx.Int32(NQ)
        m, a = m0, z
        m = (j == fx.Int32(1)).select(m1, m)
        m = (j == fx.Int32(2)).select(m2, m)
        m = (j == fx.Int32(3)).select(m3, m)
        a = a + (j > z).select(m0, z)
        a = a + (j > fx.Int32(1)).select(m1, z)
        a = a + (j > fx.Int32(2)).select(m2, z)
        c = (m + fx.Int32(NQ - 1)) // fx.Int32(NQ)
        left = m - q * c
        left = (left > z).select(left, z)
        nr = (left < c).select(left, c)
        a = a + q * c
        i4 = ptr_buf_tensor(ids, fx.Int32, unit_elems=4, unit_stride=1)
        i2 = ptr_buf_tensor(ids, fx.Int32, unit_elems=2, unit_stride=1)
        pb = ptr_buf_tensor(pos, fx.Int32)
        rows = []
        for i in range_constexpr(per):
            t = fx.Int32(64 * i) + lane
            at = (a + (t < nr).select(t, z)) * fx.Int32(k)
            v = []
            for w in range_constexpr(k // 4):
                r = fx.Vector(
                    buf_copy_load(i4, at + fx.Int32(4 * w), fx.Int32, unit_elems=4)
                )
                v += [fx.Int32(r[e]) for e in range(4)]
            if const_expr(k % 4 != 0):
                r = fx.Vector(
                    buf_copy_load(i2, at + fx.Int32(k // 4 * 4), fx.Int32, unit_elems=2)
                )
                v += [fx.Int32(r[e]) for e in range(2)]
            rows.append((t, v))
        run = z
        for i in range_constexpr(per):
            t, v = rows[i]
            hit = (v[0] >= lo) & (v[0] < lo + ne)
            for e in range_constexpr(k - 1):
                hit = hit | ((v[e + 1] >= lo) & (v[e + 1] < lo + ne))
            hit = hit & (t < nr)
            mask = fx.Int64(rocdl.ballot(T.i64, hit))
            below = mask & ((fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1))
            p = run + fx.Int32(fx.math.ctpop(below))
            if t < nr:
                pb[a + t] = hit.select(p, fx.Int32(-1))
            run = run + fx.Int32(fx.math.ctpop(mask))
        if lane == z:
            store_i64_global_relaxed(live + fx.Int64(blk) * fx.Int64(8), fx.Int64(run))

    @flyc.jit
    def launch(
        ids: fx.Int64,
        pos: fx.Int64,
        live: fx.Int64,
        m0: fx.Int32,
        m1: fx.Int32,
        m2: fx.Int32,
        m3: fx.Int32,
        lo: fx.Int32,
        ne: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        scan(ids, pos, live, m0, m1, m2, m3, lo, ne).launch(
            grid=(fx.Int64(grid), 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def groups(m: int, n: int, up: int) -> int:
    """Workgroups a chunk of a leg part of ``m`` rows."""
    return max(1, -(-(-(-m // NQ)) * (n // UNIT) // (BLOCK * up)))


def scan(ids, parts, pos: int, live: int, lo: int, ne: int) -> None:
    """:func:`build_scan` over the leg parts' row counts ``parts``, on the current stream."""
    c = max(-(-m // NQ) for m in parts)
    per = max(4, 1 << (-(-c // 64) - 1).bit_length())
    ms = list(parts) + [0] * (4 - len(parts))
    wire.go(
        build_scan(ids.shape[1], per),
        ids.data_ptr(),
        pos,
        live,
        *ms,
        lo,
        ne,
        NQ * len(parts),
        wire._st_(None),
    )
