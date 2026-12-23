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
"""Device helpers of the internode legs: row splits, the fp8 wire, the bf16 landing check and the ionic post.

The post (``_fpost``) writes the rail QP's ionic WQEs itself, one owner per context (AINIC only): bodies, then
headers, one system release, one doorbell. ``fast_desc`` reads the contexts' descriptors on the host.
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import T, const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp

from .._vendor.small import comm_ops
from .._vendor.small.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from .._vendor.small.tensor_shim import buf_copy_load, ptr_buf_tensor
from .._vendor.small_node.communication import (
    fence_system_release,
    load_i64_global_agent_relaxed,
    store_i64_global_system_relaxed,
)
from . import wire

NT = 256  # threads a workgroup
WAVE = 64
UQ = 8  # wire units (8 values) a thread quantizes at most
UA = 4  # units a thread adds / copies at most
WT = 19  # sc0 sc1 nt: stores written through (the NIC reads them)
SYS_CM = wire.SYS_CM
PART = 256  # bytes between a leg's parts in the flag words, generations and requests (32 slots)
CNT_STRIDE = 128  # bytes between QPs' quant counters
SQ_CM = 17  # sc0 sc1: WQE stores
OP_WRITE = 0x21  # IONIC_V2_OP_RDMA_WRITE
F_INL, F_SIG, F_COLOR = 4, 8, 16  # IONIC_V1_FLAG_*
FD_W = 8  # i64 words of a context's descriptor
DRAIN_LAG = 64  # the CQ is drained to this many WQEs behind the post
LAND = (
    True  # the bf16 return's landing check: wait out the 0xFFFF sentinel, put it back
)
LAND_SPIN = 1 << 16  # polls before a sentinel unit is taken as is
LAND_LV = True  # part 0's inline L word is (generation << 32) | L


def _fpn(fast):
    return f"_fp{int(fast)}" if fast else ""


def _ceil(a, b):
    return -(-a // b)


def _shape(cmax, nu, unit):
    """Workgroups a QP gets for ``cmax`` rows of ``nu`` units at ``unit`` units a thread, and the unroll."""
    w = max(1, _ceil(cmax * nu, NT * unit))
    span = _ceil(_ceil(cmax * nu, w), 4) * 4
    return w, _ceil(span, NT)


def _span(n, nu, w, i):
    """Units [u0, u1) of span ``i`` of ``w`` over a QP's ``n`` rows (whole 32-groups, from its first row)."""
    nun = n * fx.Int32(nu)
    sp = (
        ((nun + fx.Int32(w - 1)) // fx.Int32(w) + fx.Int32(3))
        // fx.Int32(4)
        * fx.Int32(4)
    )
    u0 = fx.Int32(i) * sp
    u1 = u0 + sp
    u1 = (u1 < nun).select(u1, nun)
    return u0, u1


def _rows_of(rows, nq, q):
    """QP ``q``'s first row and row count (c = ceil(rows / nq) a QP)."""
    c = (rows + fx.Int32(nq - 1)) // fx.Int32(nq)
    left = rows - q * c
    left = (left > fx.Int32(0)).select(left, fx.Int32(0))
    return q * c, (left < c).select(left, c)


def _live_rows(live, rows):
    """min(L, rows), L >= 0 the live count (i64 at ``live``)."""
    lv = fx.Int32(fx.Int64(load_i64_global_agent_relaxed(live)))
    lv = (lv > fx.Int32(0)).select(lv, fx.Int32(0))
    return (lv < rows).select(lv, rows)


def _live_split(lv, rows, nq, q):
    """QP q's share (r0, n) of ``lv`` live rows, over the QPs that hold capacity rows."""
    nq = fx.Int32(nq) if isinstance(nq, int) else nq
    one = fx.Int32(1)
    c = (rows + nq - one) // nq
    c = (c > one).select(c, one)
    na = (rows + c - one) // c
    na = (na > one).select(na, one)
    cl = (lv + na - one) // na
    left = lv - q * cl
    left = (left > fx.Int32(0)).select(left, fx.Int32(0))
    return q * cl, (left < cl).select(left, cl)


def _live_cl(lv, rows, nq):
    """_live_split's share cl = ceil(lv / nqa) (>= 0)."""
    one = fx.Int32(1)
    c = (rows + fx.Int32(nq) - one) // fx.Int32(nq)
    c = (c > one).select(c, one)
    na = (rows + c - one) // c
    na = (na > one).select(na, one)
    return (lv + na - one) // na


def _live_xw(live, o_lv, q):
    """Part 0's extra inline word: L to window offset ``o_lv`` + 8 q."""
    return (
        o_lv + fx.Int64(q) * fx.Int64(8),
        fx.Int64(load_i64_global_agent_relaxed(live)),
    )


def _live_nd(nl, nr):
    """_fpost's ``nd``: no region WQE when the QP has no live row (its generation word only)."""
    return (nl > fx.Int32(0)).select(fx.Int32(nr), fx.Int32(0))


def _quant_vals(raw):
    """8 bf16 (i32x4) -> two fp8 words and the group's E8M0 (4 adjacent lanes a group)."""
    vals = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
    amax = fx.Float32(1e-10).maximumf(fmath.absf(vals).reduce(ReductionOp.MAX))
    amax = amax.maximumf(amax.shuffle_xor(1, 64))
    amax = amax.maximumf(amax.shuffle_xor(2, 64))
    working = (amax * fx.Int32(wire._FP8_INV_MAX_BITS).bitcast(fx.Float32)).bitcast(
        fx.Int32
    )
    mant = working & fx.Int32(0x7FFFFF)
    bexp = (working >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = (mant != fx.Int32(0)).select(bexp + fx.Int32(1), bexp)
    e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
    qs = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    sc = [vals[k] * qs for k in range_constexpr(8)]
    words = []
    for w in range_constexpr(2):
        p = rocdl.cvt_pk_fp8_f32(T.i32, sc[4 * w], sc[4 * w + 1], fx.Int32(0), 0)
        words.append(rocdl.cvt_pk_fp8_f32(T.i32, sc[4 * w + 2], sc[4 * w + 3], p, 1))
    return words, e8m0


@flyc.jit
def _quant_span(x, qp, sp_, u0, u1, nunroll, tid, ks=None):
    """Units [u0, u1) of bf16 rows ``x`` -> wire planes ``qp`` / ``sp_``, written through; all loads first. ``ks`` =
    (a QP's first unit, its rows, units a row, the units the column parts are cut at): its rows part by part.
    """
    xb = ptr_buf_tensor(x, fx.Int32, unit_elems=4)
    rq = create_buffer_resource_from_addr(qp)
    rs = create_buffer_resource_from_addr(sp_)
    us, raws = [], []
    for k in range_constexpr(nunroll):
        u = u0 + fx.Int32(k * NT) + tid
        us.append(u)
        raws.append(wire._ld(xb, (u < u1).select(u, u0), 16))
    for k in range_constexpr(nunroll):
        words, e8m0 = _quant_vals(
            raws[k]
        )  # every lane: groups are whole, the shuffles stay convergent
        if us[k] < u1:
            buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rq,
                (us[k] if ks is None else _ks_unit(us[k], ks)) * fx.Int32(8),
                cache_modifier=WT,
                offset_is_bytes=True,
            )
            buffer_store(
                e8m0.to(fx.Int8),
                rs,
                us[k] // fx.Int32(4),
                cache_modifier=WT,
                offset_is_bytes=True,
            )


def _ks_unit(u, ks):
    """Row-major unit ``u`` -> its unit in the wire of column parts (_quant_span's ``ks``)."""
    ba, n, nu, cuts = ks
    rel = u - ba
    rr = rel // fx.Int32(nu)
    uu = rel - rr * fx.Int32(nu)
    ends = (*cuts, nu)
    at = rr * fx.Int32(ends[0]) + uu
    for lo, hi in zip(ends[:-1], ends[1:]):  # part [lo, hi): past n rows of lo units
        at = (uu >= fx.Int32(lo)).select(
            n * fx.Int32(lo) + rr * fx.Int32(hi - lo) + uu - fx.Int32(lo), at
        )
    return ba + at


def _cm_unit(u, cm):
    """Row-major unit ``u`` of a QP's rows (``cm`` = (first unit, rows, units a row)) -> its chunk-major unit."""
    ba, na, nu = cm
    rel = u - ba
    rr = rel // fx.Int32(nu)
    uu = rel - rr * fx.Int32(nu)
    return (
        ba
        + (uu >> fx.Int32(6)) * na * fx.Int32(64)
        + rr * fx.Int32(64)
        + (uu & fx.Int32(63))
    )


def _land_tag(land):
    return "_ls" if land else ""


@flyc.jit
def _land_bad(w0, w1, w2, w3):
    """1 when a landed unit's words (8 bf16) still hold a sentinel half, else 0."""
    ws = [w0, w1, w2, w3]
    bad = fx.Int32(0)
    for i in range_constexpr(4):
        lo = (ws[i] & fx.Int32(0xFFFF)) == fx.Int32(0xFFFF)
        hi = (ws[i] | fx.Int32(0xFFFF)) == fx.Int32(-1)
        bad = bad | (lo | hi).select(fx.Int32(1), fx.Int32(0))
    return bad


@flyc.jit
def _land_fix(lb, lc, w0, w1, w2, w3, cnt):
    """Re-read landed unit ``lc`` while a half is the sentinel (bounded by LAND_SPIN); such a unit counts at ``cnt``."""
    bad = _land_bad(w0, w1, w2, w3)
    if bad != fx.Int32(0):
        polls = fx.Int32(0)
        go = bad
        while go != fx.Int32(0):
            rocdl.s_sleep(1)
            v = fx.Vector(
                buf_copy_load(lb, lc, fx.Int32, unit_elems=4, cache_modifier=SYS_CM)
            )
            w0 = fx.Int32(v[0])
            w1 = fx.Int32(v[1])
            w2 = fx.Int32(v[2])
            w3 = fx.Int32(v[3])
            polls = polls + fx.Int32(1)
            go = (polls < fx.Int32(LAND_SPIN)).select(
                _land_bad(w0, w1, w2, w3), fx.Int32(0)
            )
        comm_ops.atomic_add_agent(cnt, fx.Int32(1))
    return w0, w1, w2, w3


def _land_reset(rl, lc):
    """The sentinel back into landed unit ``lc`` (written through)."""
    buffer_store(
        fx.Vector.from_elements([fx.Int32(-1)] * 4, fx.Int32),
        rl,
        lc * fx.Int32(16),
        cache_modifier=WT,
        offset_is_bytes=True,
    )


@flyc.jit
def _addbf_span(lp, b, o, u0, u1, nunroll, tid, cm=None, land=None, sh=None, end=None):
    """Units [u0, u1): bf16 ``o`` = landed bf16 ``lp`` + bf16 ``b`` (f32 sum, one RNE); ``cm`` chunk-major, ``land``;
    ``sh``: bf16 rows added to that bf16 sum (a second RNE, as ``routed.add_(shared)``); ``end``: no store from this
    unit on."""
    lb = ptr_buf_tensor(lp, fx.Int32, unit_elems=4)
    bb = ptr_buf_tensor(b, fx.Int32, unit_elems=4)
    ob = ptr_buf_tensor(o, fx.Int32, unit_elems=4)
    sb = ptr_buf_tensor(sh, fx.Int32, unit_elems=4) if sh is not None else None
    rl = create_buffer_resource_from_addr(lp) if land is not None else None
    us, raws, bases, lcs, shs = [], [], [], [], []
    for k in range_constexpr(nunroll):
        u = u0 + fx.Int32(k * NT) + tid
        uc = (u < u1).select(u, u0)
        us.append(u)
        lc = uc
        if const_expr(cm is not None):  # chunk-major landing
            lc = _cm_unit(uc, cm)
        lcs.append(lc)
        raws.append(
            fx.Vector(
                buf_copy_load(lb, lc, fx.Int32, unit_elems=4, cache_modifier=SYS_CM)
            )
        )
        bases.append(
            fx.Vector(wire._ld(bb, uc, 16)).bitcast(fx.BFloat16).to(fx.Float32)
        )
        if const_expr(sh is not None):
            shs.append(
                fx.Vector(wire._ld(sb, uc, 16)).bitcast(fx.BFloat16).to(fx.Float32)
            )
    for k in range_constexpr(nunroll):
        if us[k] < u1:
            raw = raws[k]
            if const_expr(land is not None):
                w0, w1, w2, w3 = _land_fix(
                    lb,
                    lcs[k],
                    fx.Int32(raw[0]),
                    fx.Int32(raw[1]),
                    fx.Int32(raw[2]),
                    fx.Int32(raw[3]),
                    land,
                )
                raw = fx.Vector.from_elements([w0, w1, w2, w3], fx.Int32)
            lv = raw.bitcast(fx.BFloat16).to(fx.Float32)
            vals = [
                fx.Float32(bases[k][i]) + fx.Float32(lv[i]) for i in range_constexpr(8)
            ]
            out = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
            if const_expr(sh is not None):
                r = out.to(fx.Float32)
                vals = [
                    fx.Float32(r[i]) + fx.Float32(shs[k][i]) for i in range_constexpr(8)
                ]
                out = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
            if const_expr(end is None):
                wire._st(ob, us[k], out.bitcast(fx.Int32), 16)
            else:
                if us[k] < end:
                    wire._st(ob, us[k], out.bitcast(fx.Int32), 16)
            if const_expr(land is not None):
                _land_reset(rl, lcs[k])


@flyc.jit
def _copy_span(x, o, u0, u1, nunroll, tid):
    """Units [u0, u1) of bf16 rows ``x`` -> ``o`` (16 B a unit)."""
    xb = ptr_buf_tensor(x, fx.Int32, unit_elems=4)
    ob = ptr_buf_tensor(o, fx.Int32, unit_elems=4)
    us, raws = [], []
    for k in range_constexpr(nunroll):
        u = u0 + fx.Int32(k * NT) + tid
        us.append(u)
        raws.append(wire._ld(xb, (u < u1).select(u, u0), 16))
    for k in range_constexpr(nunroll):
        if us[k] < u1:
            wire._st(ob, us[k], raws[k], 16)


def _ids_val(rsrc, rrh, e, mask, lo, ne, ld_cm):
    """Entry ``e``: loaded, its home slot (``rrh``, ids in [0, 2 ne)), its node id (``mask``)."""
    v = fx.Int32(buffer_load(rsrc, e, vec_width=1, dtype=T.i32, cache_modifier=ld_cm))
    if rrh is not None:
        inb = (v >= fx.Int32(0)) & (
            v < fx.Int32(2) * ne
        )  # ids >= E keep v (_node_id drops them)
        h = fx.Int32(
            buffer_load(rrh, inb.select(v, fx.Int32(0)), vec_width=1, dtype=T.i32)
        )
        v = inb.select(h, v)
    return wire._node_id(v, lo, ne) if mask else v


@flyc.jit
def _ids_span_x(
    src,
    dst,
    e0,
    e1,
    a,
    A,
    nunroll,
    tid,
    mask,
    lo,
    ne,
    ld_cm,
    st_cm,
    rh,
    lim,
    fill,
    tag=None,
):
    """int32 entries [e0, e1) of ``src`` -> ``dst`` (WG a of A: NT-entry blocks a, a + A, ...); ``rh``: home slots
    (None: off); entries >= ``lim`` store ``fill``; ``tag`` (id_tag): an entry's high half, its low half the value's.
    """
    rsrc = create_buffer_resource_from_addr(src)
    rdst = create_buffer_resource_from_addr(dst)
    rrh = create_buffer_resource_from_addr(rh) if rh is not None else None
    for kk in range_constexpr(nunroll):
        e = e0 + (fx.Int32(kk * A) + a) * fx.Int32(NT) + tid
        if const_expr(tag is not None):
            if e < e1:
                v = fx.Int32(fill)
                if e < lim:
                    v = _ids_val(rsrc, rrh, e, mask, lo, ne, ld_cm)
                v = (v & fx.Int32(0xFFFF)) | (tag << fx.Int32(16))
                buffer_store(v, rdst, e, cache_modifier=st_cm)
        elif e < e1:
            if e < lim:
                buffer_store(
                    _ids_val(rsrc, rrh, e, mask, lo, ne, ld_cm),
                    rdst,
                    e,
                    cache_modifier=st_cm,
                )
            else:
                buffer_store(fx.Int32(fill), rdst, e, cache_modifier=st_cm)


def id_tag(gen):
    """The high half of an exchanged id: bits of the exchange's generation, never those of an id or of -1."""
    return fx.Int32(0x4000) | (fx.Int32(gen) & fx.Int32(0x3FFF))


def _be32(x):
    return (
        ((x & fx.Int32(0xFF)) << fx.Int32(24))
        | ((x & fx.Int32(0xFF00)) << fx.Int32(8))
        | ((x >> fx.Int32(8)) & fx.Int32(0xFF00))
        | ((x >> fx.Int32(24)) & fx.Int32(0xFF))
    )


def _trap():
    """s_trap 2 (aborts the dispatch)."""
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_trap 2",
        constraints="",
        has_side_effects=True,
    )


def _vm_wait():
    """s_waitcnt vmcnt(0) that no memory access moves across (asm volatile, memory clobber)."""
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt vmcnt(0)",
        constraints="~{memory}",
        has_side_effects=True,
    )


def _nd_of(nd, nr):
    return fx.Int32(nr) if nd is None else nd


def _hilo(v):
    return fx.Int32(v >> fx.Int64(32)), fx.Int32(v)


def _xw_sel(lane, nd, xw, word, dreg, g):
    """_fpost's inline lanes with ``xw`` = (offset, L): L tagged with ``g`` at lane nd, the word at nd + 1.
    Returns (inline mask, last lane, remote offset, inline value)."""
    fe = lane == nd
    fl = lane == nd + fx.Int32(1)
    xv = xw[1]
    xv = (g << fx.Int64(32)) | (xv & fx.Int64(0xFFFFFFFF))
    return (
        fe | fl,
        nd + fx.Int32(1),
        fe.select(xw[0], fl.select(word, dreg)),
        fe.select(xv, g),
    )


@flyc.jit
def _fpost(
    gda,
    fdesc,
    ctx,
    lane,
    n,
    r0,
    regs,
    word,
    g,
    ring_wait,
    rg,
    g1,
    nd=None,
    credit=True,
    xw=None,
    tail=True,
):
    """One owner writes the ionic SQ: lane i < nd region i's WRITE, then the generation word inline (``xw``: one more
    inline WRITE first; ``tail`` False: no word); returns the request (qpIdx << 32 | end) for ``gda.wait``.
    ``credit`` False: a full SQ traps instead of draining the CQ."""
    nr = len(regs)
    nd = _nd_of(nd, nr)
    warp = cco.CoopScope.WARP

    def pick(i):
        v = regs[nr - 1][i]
        for j in range_constexpr(nr - 1):
            v = (lane == fx.Int32(nr - 2 - j)).select(regs[nr - 2 - j][i], v)
        return v

    db = fdesc + fx.Int64(ctx) * fx.Int64(FD_W * 8)
    dw = [
        fx.Int64(load_i64_global_agent_relaxed(db + fx.Int64(8 * i)))
        for i in range_constexpr(FD_W)
    ]
    wq, sq, dbr, dbv, w4, keys, bias, cap = dw
    pi = fx.Int64(load_i64_global_agent_relaxed(wq))  # postIdx | dbTouchIdx
    done = fx.Int32(
        fx.Int64(load_i64_global_agent_relaxed(wq + fx.Int64(8)))
    )  # doneIdx
    num = fx.Int32(w4)
    qi = w4 >> fx.Int64(32)
    p = fx.Int32(pi)
    end = p + nd + fx.Int32((1 if xw is None else 2) if tail else 0)
    m32 = fx.Int64(0xFFFFFFFF)
    cr = fx.Int32(cap)  # SQ credit
    if const_expr(credit):
        if (
            end - done >= cr
        ):  # SQ full (one slot kept free): drain the CQ to end - cr + 1
            gda.wait(
                (qi << fx.Int64(32)) | (fx.Int64(end - cr + fx.Int32(1)) & m32),
                coop=warp,
            )
    else:
        if end - done >= cr:  # never under the host's credit check
            _trap()
    s_, d_, b_ = pick(0), pick(1), pick(2)
    if const_expr(xw is None):
        fl = lane == nd
        nl_ = nd
        if const_expr(not tail):  # no word WQE: region lanes < nd only
            fl = lane == fx.Int32(-1)
            nl_ = nd - fx.Int32(1)
        ln = fl.select(fx.Int32(8), fx.Int32(fx.Int64(n) * b_))
        rh, rl = _hilo(bias + fl.select(word, d_ + fx.Int64(r0) * b_))
        lh, ll = _hilo(bias + s_ + fx.Int64(r0) * b_)
        gh, gl = _hilo(g)
    else:
        fl, nl_, rem, ival = _xw_sel(
            lane, nd, xw, word, d_ + fx.Int64(r0) * b_, g
        )  # fl: an inline lane
        ln = fl.select(fx.Int32(8), fx.Int32(fx.Int64(n) * b_))
        rh, rl = _hilo(bias + rem)
        lh, ll = _hilo(bias + s_ + fx.Int64(r0) * b_)
        gh, gl = _hilo(ival)
    lnb = _be32(ln)
    idx = p + lane
    so = (idx & (num - fx.Int32(1))) * fx.Int32(64)
    rsq = create_buffer_resource_from_addr(sq)
    z = fx.Int32(0)
    if lane <= nl_:
        buffer_store(
            fx.Vector.from_elements(
                [_be32(rh), _be32(rl), fx.Int32(keys >> fx.Int64(32)), lnb], fx.Int32
            ),
            rsq,
            so + fx.Int32(16),
            cache_modifier=SQ_CM,
            offset_is_bytes=True,
        )
        buffer_store(
            fx.Vector.from_elements(
                [
                    fl.select(gl, _be32(lh)),
                    fl.select(gh, _be32(ll)),
                    fl.select(z, lnb),
                    fl.select(z, fx.Int32(keys)),
                ],
                fx.Int32,
            ),
            rsq,
            so + fx.Int32(32),
            cache_modifier=SQ_CM,
            offset_is_bytes=True,
        )
    _vm_wait()  # every body before any COLOR
    col = ((idx & num) == z).select(fx.Int32(F_COLOR), z)
    fls = fl.select(fx.Int32(F_INL | F_SIG), fx.Int32(F_SIG)) | col
    nsge = fl.select(z, (ln == z).select(z, fx.Int32(1)))
    dw2 = fx.Int32(OP_WRITE) | (nsge << fx.Int32(8)) | (fls << fx.Int32(24))
    if lane <= nl_:
        buffer_store(
            fx.Vector.from_elements([idx, z, dw2, z], fx.Int32),
            rsq,
            so,
            cache_modifier=SQ_CM,
            offset_is_bytes=True,
        )
    if const_expr(ring_wait):
        cur = fx.Int64(load_i64_global_agent_relaxed(rg))
        while cur < g1:
            cur = fx.Int64(load_i64_global_agent_relaxed(rg))
    _vm_wait()
    fence_system_release()  # payload and WQEs, before the doorbell
    e64 = fx.Int64(end) & m32
    if lane == z:
        store_i64_global_system_relaxed(
            dbr, dbv | (fx.Int64(end & (num - fx.Int32(1))) & m32)
        )
        _vm_wait()
        store_i64_global_system_relaxed(wq, (e64 << fx.Int64(32)) | e64)
    _vm_wait()
    return (qi << fx.Int64(32)) | e64


@flyc.jit
def _fdrain(gda, fdesc, ctx, req):
    """After a post's stores: drain context ctx's CQ to DRAIN_LAG WQEs behind it (completed long ago)."""
    wq = fx.Int64(
        load_i64_global_agent_relaxed(fdesc + fx.Int64(ctx) * fx.Int64(FD_W * 8))
    )
    done = fx.Int32(fx.Int64(load_i64_global_agent_relaxed(wq + fx.Int64(8))))
    end = fx.Int32(req)
    m32 = fx.Int64(0xFFFFFFFF)
    if end - done > fx.Int32(DRAIN_LAG):
        gda.wait(
            ((req >> fx.Int64(32)) << fx.Int64(32))
            | (fx.Int64(end - fx.Int32(DRAIN_LAG)) & m32),
            coop=cco.CoopScope.WARP,
        )


def fast_desc(dc_ptr, win, peer, nctx, device, sqcap=0):
    """Host: _fpost's descriptors of GDA contexts [0, nctx) to rail peer ``peer`` (RAIL dev comm, ionic QPs):
    [wq, sqAddr, dbrAddr, sq_dbval, sqWqeNum | qpIdx << 32, be(lkey) | be(rkey) << 32, iovaBias, SQ credit].
    The credit is half the smaller of the SQ and the CQ ring (CCQE: the SQ), or ``sqcap`` (> 0, tests).
    Returns (tensor, summary)."""
    import torch

    from mori.tensor_utils import from_gpu_ptr

    def rd(ptr, nb):
        return bytes(from_gpu_ptr(ptr, (nb,), torch.uint8).cpu().numpy().tobytes())

    def be(v):
        return struct.unpack("<I", struct.pack(">I", v))[0]

    def s64(v):
        return v - (1 << 64) if v >= 1 << 63 else v

    # raw cco structs (cco.hpp, core_device_types.hpp): dev comm 256 B, window 32 B, endpoint 224 B
    dc = rd(dc_ptr, 256)
    rank, world, lsa, lsar, _, conn = struct.unpack_from("<6i", dc, 0)
    eps, nqp = struct.unpack_from("<Qi", dc, 88)
    assert (
        conn == 3
        and lsa > 0
        and world % lsa == 0
        and rank % lsa == lsar
        and nqp >= nctx
    ), (rank, world, lsa, lsar, conn, nqp, nctx)
    wp = peer * lsa + lsar
    w = rd(win, 32)
    rkeys, lkey, bias = struct.unpack_from("<QII", w, 16)
    rkey = struct.unpack("<I", rd(rkeys + 4 * wp, 4))[0]
    rows, info = [], []
    for c in range(nctx):
        qi = wp * nqp + c
        ep = eps + 224 * qi
        e = rd(ep, 224)
        vendor, qpn = struct.unpack_from("<II", e, 0)
        post, touch, done = struct.unpack_from("<III", e, 8)
        (sq,) = struct.unpack_from("<Q", e, 8 + 24)
        (dbr,) = struct.unpack_from("<Q", e, 8 + 56)
        (num,) = struct.unpack_from("<I", e, 8 + 76)
        (dbv,) = struct.unpack_from("<Q", e, 8 + 96)
        (cqn,) = struct.unpack_from("<I", e, 128 + 44)  # cqHandle.cqeNum (1 = CCQE)
        assert (
            vendor == 0x1DD8
            and num >= 16
            and num & (num - 1) == 0
            and sq
            and dbr
            and post == touch
        ), (c, hex(vendor), num, hex(sq), hex(dbr), post, touch)
        cap = (
            min(sqcap, num) if sqcap > 0 else (min(num, cqn) if cqn >= 64 else num) // 2
        )
        rows.append(
            [
                s64(v)
                for v in (
                    ep + 8,
                    sq,
                    dbr,
                    dbv,
                    num | (qi << 32),
                    be(lkey) | (be(rkey) << 32),
                    bias,
                    cap,
                )
            ]
        )
        info.append(f"{qi}:qpn{qpn}/sq{num}/cq{cqn}/cr{cap}/p{post}")
    return torch.tensor(rows, dtype=torch.int64, device=device), (
        f"rank={rank} wpeer={wp} nqp={nqp} lkey={lkey:#x} "
        f"rkey={rkey:#x} bias={bias} " + " ".join(info)
    )
