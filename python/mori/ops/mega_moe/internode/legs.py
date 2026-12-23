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
"""The fused rail legs of the decode layer: one launch a leg, ``NT``-thread workgroups of two kinds.

``build_dual_lv`` (exchange): quant workgroups (q, p) write span p of QP q's live rows as the fp8 wire, p = 0 posts
them and the generation word (part 1); one workgroup a QP posts the masked ids and weights with L inline (part 0);
local workgroups copy the own bf16 rows, ids and node masks into the window. ``build_retw_lv`` (return): aux
workgroups wait for the peer's word q and add the landed bf16 rows of QP q to the base; drain workgroups keep the CQs
DRAIN_LAG behind. QP q carries rows [q c, q c + n_q), c = ceil(rows / nq); the live rows split over the QPs that
hold capacity rows (_live_split), so both nodes skip the same QPs.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr, rocdl

from .._vendor.small import comm_ops
from .._vendor.small_node.communication import (
    ccqe_tag,
    load_i64_global_agent_relaxed,
    spin_until_ge_i64_sleep_relaxed,
    store_i64_global_relaxed,
    store_i64_global_system_relaxed,
)
from .post import (
    CNT_STRIDE,
    LAND,
    NT,
    PART,
    UA,
    UQ,
    WAVE,
    WT,
    _addbf_span,
    _ceil,
    _copy_span,
    _fdrain,
    _fpn,
    _fpost,
    _ids_span_x,
    _land_tag,
    _live_cl,
    _live_nd,
    _live_rows,
    _live_split,
    _live_xw,
    _quant_span,
    _rows_of,
    _shape,
    _span,
    id_tag,
)
from .wire import go  # noqa: F401


@flyc.jit
def _word_first(gda, fdesc, ctx, lane, n, r0, regs, word, g, wait, rg, xw=None):
    """A test's fault: the post's word (and ``xw``) some 20 us ahead of its rows."""
    _fpost(
        gda, fdesc, ctx, lane, n, r0, regs, word, g, wait, rg, g, nd=fx.Int32(0), xw=xw
    )
    for _ in range(fx.Int32(0), fx.Int32(8), fx.Int32(1)):
        rocdl.s_sleep(100)


@flyc.jit
def _poster_tail(
    dev_comm,
    ctx,
    q,
    lane,
    n,
    r0,
    regs,
    flag_off,
    gen_ptr,
    req_ptr,
    cnt_ptr,
    P,
    part,
    ring,
    ring_ptr,
    fdesc,
    nd=None,
    xw=None,
    fault=False,
):
    """A post (wave 0 of workgroup (q, 0)) after its span is written: the other P - 1 workgroups' count, _fpost, the
    request and generation. ``ring`` 1 = part 1, rings once ``ring[q]`` holds its generation; 2 = part 0, publishes
    part 1's next generation there."""
    gda = cco.DevComm(dev_comm).gda(0, doorbell=cco.GdaDoorbell.CALLER_ORDERED)
    slot = fx.Int64(part * PART) + fx.Int64(q) * fx.Int64(8)
    rg = ring_ptr + fx.Int64(q) * fx.Int64(8)
    g1 = fx.Int64(
        load_i64_global_agent_relaxed(
            gen_ptr + fx.Int64(PART) + fx.Int64(q) * fx.Int64(8)
        )
    ) + fx.Int64(1)
    if const_expr(P > 1):
        cnt = cnt_ptr + fx.Int64(q) * fx.Int64(CNT_STRIDE)
        if lane == fx.Int32(0):
            comm_ops.spin_until_ge_i32_agent(cnt, fx.Int32(P - 1))
            comm_ops.store_i32_global_system_monotonic(cnt, fx.Int32(0))
    g = fx.Int64(load_i64_global_agent_relaxed(gen_ptr + slot)) + fx.Int64(1)
    if const_expr(fault):
        _word_first(
            gda, fdesc, ctx, lane, n, r0, regs, flag_off + slot, g, ring == 1, rg, xw
        )
    req = _fpost(
        gda,
        fdesc,
        ctx,
        lane,
        n,
        r0,
        regs,
        flag_off + slot,
        g,
        ring == 1,
        rg,
        g,
        nd=nd,
        xw=xw,
    )
    if lane == fx.Int32(0):
        store_i64_global_relaxed(req_ptr + slot, fx.Int64(req))
        store_i64_global_relaxed(gen_ptr + slot, g)
        if const_expr(
            ring == 2
        ):  # read by part 1's poster in another XCD: a one-as store
            store_i64_global_system_relaxed(rg, g1)


@flyc.jit
def _poster_xs(
    dev_comm,
    q,
    lane,
    n,
    r0,
    c,
    regs,
    flag_off,
    gen_ptr,
    req_ptr,
    cnt_ptr,
    P,
    ring,
    ring_ptr,
    fdesc,
    xk,
    fault=False,
):
    """_poster_tail's part 1 as ``xk`` chunks of ceil(c / xk) rows, each with its word ``xk q + i`` (chunk i)."""
    gda = cco.DevComm(dev_comm).gda(0, doorbell=cco.GdaDoorbell.CALLER_ORDERED)
    slot = fx.Int64(PART) + fx.Int64(q) * fx.Int64(8)
    rg = ring_ptr + fx.Int64(q) * fx.Int64(8)
    if const_expr(P > 1):
        cnt = cnt_ptr + fx.Int64(q) * fx.Int64(CNT_STRIDE)
        if lane == fx.Int32(0):
            comm_ops.spin_until_ge_i32_agent(cnt, fx.Int32(P - 1))
            comm_ops.store_i32_global_system_monotonic(cnt, fx.Int32(0))
    g = fx.Int64(load_i64_global_agent_relaxed(gen_ptr + slot)) + fx.Int64(1)
    cc = (c + fx.Int32(xk - 1)) // fx.Int32(xk)
    req = fx.Int64(0)
    for i in range_constexpr(xk):
        ni = n - fx.Int32(i) * cc
        ni = (ni > fx.Int32(0)).select(ni, fx.Int32(0))
        ni = (ni < cc).select(ni, cc)
        word = (
            flag_off
            + fx.Int64(PART)
            + (fx.Int64(q) * fx.Int64(xk) + fx.Int64(i)) * fx.Int64(8)
        )
        if const_expr(fault):
            _word_first(
                gda, fdesc, q, lane, n, r0, regs, word, g, ring == 1 and i == 0, rg
            )
        req = _fpost(
            gda,
            fdesc,
            q,
            lane,
            ni,
            r0 + fx.Int32(i) * cc,
            regs,
            word,
            g,
            ring == 1 and i == 0,
            rg,
            g,
            nd=(ni > fx.Int32(0)).select(fx.Int32(len(regs)), fx.Int32(0)),
        )
    if lane == fx.Int32(0):
        store_i64_global_relaxed(req_ptr + slot, fx.Int64(req))
        store_i64_global_relaxed(gen_ptr + slot, g)


@flyc.jit
def _poster_ks(
    dev_comm,
    q,
    lane,
    n,
    r0,
    planes,
    flag_off,
    gen_ptr,
    req_ptr,
    cnt_ptr,
    P,
    nq,
    ring_ptr,
    fdesc,
    cuts,
    fault=False,
):
    """_poster_tail's part 1 in column parts cut at bytes ``cuts``: part i of the rows (i 0: and their scales) with word
    i nq + q. ``planes``: (source, landing offset, bytes a row) of the fp8 rows and of the scales.
    """
    gda = cco.DevComm(dev_comm).gda(0, doorbell=cco.GdaDoorbell.CALLER_ORDERED)
    slot = fx.Int64(PART) + fx.Int64(q) * fx.Int64(8)
    rg = ring_ptr + fx.Int64(q) * fx.Int64(8)
    if const_expr(P > 1):
        cnt = cnt_ptr + fx.Int64(q) * fx.Int64(CNT_STRIDE)
        if lane == fx.Int32(0):
            comm_ops.spin_until_ge_i32_agent(cnt, fx.Int32(P - 1))
            comm_ops.store_i32_global_system_monotonic(cnt, fx.Int32(0))
    g = fx.Int64(load_i64_global_agent_relaxed(gen_ptr + slot)) + fx.Int64(1)
    (qs, qd, H), (ss, sd, S) = planes
    st = fx.Int64(r0) * fx.Int64(S)
    ends = (0, *cuts, H)
    req = fx.Int64(0)
    for i in range_constexpr(len(ends) - 1):
        at = fx.Int64(r0) * fx.Int64(H) + fx.Int64(n) * fx.Int64(ends[i])
        regs = [(qs + at, qd + at, fx.Int64(ends[i + 1] - ends[i]))]
        if const_expr(i == 0):
            regs = regs + [(ss + st, sd + st, fx.Int64(S))]
        word = flag_off + slot + fx.Int64(8 * nq * i)
        if const_expr(fault):
            _word_first(gda, fdesc, q, lane, n, fx.Int32(0), regs, word, g, i == 0, rg)
        req = _fpost(
            gda,
            fdesc,
            q,
            lane,
            n,
            fx.Int32(0),
            regs,
            word,
            g,
            i == 0,
            rg,
            g,
            nd=_live_nd(n, len(regs)),
        )
    if lane == fx.Int32(0):
        store_i64_global_relaxed(req_ptr + slot, fx.Int64(req))
        store_i64_global_relaxed(gen_ptr + slot, g)


@flyc.jit
def _aux_wait(flag_ptr, gen_ptr, q, tid, dry):
    """The spin on the peer's word q: the generation this rank's own return of the call took (its node launch)."""
    if (tid == fx.Int32(0)) & (dry == fx.Int32(0)):
        slot = fx.Int64(q) * fx.Int64(8)
        e = fx.Int64(load_i64_global_agent_relaxed(gen_ptr + slot))
        spin_until_ge_i64_sleep_relaxed(flag_ptr + slot, e, 1)
    fx.barrier()


def _cnt_arrive(cnt_ptr, q):
    comm_ops.atomic_add_agent(cnt_ptr + fx.Int64(q) * fx.Int64(CNT_STRIDE), fx.Int32(1))


def lv_suffix(bound=False, split=False, rhome=False, oplive=False):
    """Kernel name suffix of the live-count / replica settings."""
    return f"{'_lb' if bound else ''}{'_ls' if split else ''}{'_rh' if rhome else ''}{'_ol' if oplive else ''}"


@functools.cache
def build_dual_lv(nq, H, K, cmax, xk=1, tag="x", sh=None, fault=False, ks=()):
    """The exchange leg of ``rows`` own rows, L = *live of them on the wire; the caller's x / ids / wts hold ``cr`` rows
    (rows >= cr: ids -1, wts 0, and wire rows no route reads). Part 1 (contexts [0, nq)): the live rows' fp8 wire, split over the QPs (``xk`` > 1: in xk chunks
    a QP, a word each), ordered behind part 0; part 0 (contexts [nq, 2 nq)): ids masked for the peer's node through
    the home table ``rh`` (idsx, tagged: post.id_tag) and wts, L inline to window offset ``o_lv`` + 8 q; local: x -> xin below L, ids ->
    idsw, ids masked for this node (idsn). ``sh`` (``shared.Spec``, k3: ``shared_bf16.LegSpec``): the shared expert's
    x quant and GEMM1 in the last ``sh_g`` workgroups. ``ks`` (1024-value chunks): part 1 in column parts cut there, a
    word each. ``fault`` (tests): the words are posted ahead of their rows. Launcher args as the kernel's,
    then the stream; ``.P`` / ``.A`` the quant / aux workgroups a QP."""
    assert max(xk, len(ks) + 1) * nq <= 32, "chunked part 1: at most 32 part 1 words"
    nu, S = H // 8, H // 32
    P, UQn = _shape(cmax, nu, UQ)
    A, UAn = _shape(cmax, nu, UA)
    UK = _ceil(cmax * K, NT)
    UKA = _ceil(UK, A)
    name = (
        f"mmi_dualf_{tag}_q{nq}_h{H}_k{K}_c{cmax}_p{P}a{A}_o1{_fpn(3)}"
        f"{lv_suffix(True, True, True, True)}_it_cr{'_flt' if fault else ''}{'_ks' + 'k'.join(map(str, ks)) if ks else ''}{f'_xk{xk}' if xk > 1 else ''}_lt{ccqe_tag()}{sh.tag() if sh else ''}"
    )
    roles = sh.roles("x") if sh else None
    base_wg = nq * (P + 1 + A)
    attrs = roles.attrs if sh else {}

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def k(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_off: fx.Int64,
        stage_off: fx.Int64,
        stage_ptr: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        ring_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        xq: fx.Int64,
        xs: fx.Int64,
        idsw: fx.Int64,
        wtsw: fx.Int64,
        idsn: fx.Int64,
        idsx: fx.Int64,
        xin: fx.Int64,
        o_ix: fx.Int64,
        d_ix: fx.Int64,
        o_w: fx.Int64,
        d_w: fx.Int64,
        o_q: fx.Int64,
        d_q: fx.Int64,
        o_s: fx.Int64,
        d_s: fx.Int64,
        lo: fx.Int32,
        lx: fx.Int32,
        ne: fx.Int32,
        dry: fx.Int32,
        fdesc: fx.Int64,
        live: fx.Int64,
        o_lv: fx.Int64,
        rh: fx.Int64,
        cr: fx.Int32,
        sh_n: fx.Int32,
        sh_b: fx.Int64,
        sh_w: fx.Int64,
        sh_s: fx.Int64,
        sh_w2: fx.Int64,
        sh_s2: fx.Int64,
    ):
        bid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(WAVE)
        rhp = rh
        if const_expr(roles is not None):
            lds = fx.SharedAllocator().allocate(roles.storage).peek()
            if bid >= fx.Int32(base_wg):  # none of the kinds below has work for these
                roles.exchange(
                    lds, bid - fx.Int32(base_wg), tid, sh_n, x, sh_b, sh_w, sh_s
                )
        if bid < fx.Int32(nq * P):  # part 1: payload
            q = bid // fx.Int32(P)
            p = bid % fx.Int32(P)
            r0, n = _rows_of(rows, nq, q)
            if n > fx.Int32(0):
                lvr = _live_rows(
                    live, rows
                )  # the live rows' own split (QPs with capacity rows)
                rl0, nl = _live_split(lvr, rows, nq, q)
                cw = _live_cl(lvr, rows, nq)
                u0, u1 = _span(nl, nu, P, p)
                b0 = rl0 * fx.Int32(nu)
                ue = cr * fx.Int32(nu) - b0
                u1 = (u1 < ue).select(u1, ue)
                if u0 < u1:  # no load past the caller's rows
                    kc = (b0, nl, nu, [c * 128 for c in ks]) if ks else None
                    _quant_span(x, xq, xs, b0 + u0, b0 + u1, UQn, tid, kc)
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if p == fx.Int32(0):
                    if (tid < fx.Int32(WAVE)) & (dry == fx.Int32(0)):
                        if const_expr(len(ks) > 0):  # column parts, a word each
                            _poster_ks(
                                dev_comm,
                                q,
                                lane,
                                nl,
                                rl0,
                                ((o_q, d_q, H), (o_s, d_s, S)),
                                flag_off,
                                gen_ptr,
                                req_ptr,
                                cnt_ptr,
                                P,
                                nq,
                                ring_ptr,
                                fdesc,
                                [c * 1024 for c in ks],
                                fault,
                            )
                        elif const_expr(xk > 1):  # the live rows in chunks, a word each
                            _poster_xs(
                                dev_comm,
                                q,
                                lane,
                                nl,
                                rl0,
                                cw,
                                [(o_q, d_q, fx.Int64(H)), (o_s, d_s, fx.Int64(S))],
                                flag_off,
                                gen_ptr,
                                req_ptr,
                                cnt_ptr,
                                P,
                                1,
                                ring_ptr,
                                fdesc,
                                xk,
                                fault,
                            )
                        else:
                            _poster_tail(
                                dev_comm,
                                q,
                                q,
                                lane,
                                nl,
                                rl0,
                                [(o_q, d_q, fx.Int64(H)), (o_s, d_s, fx.Int64(S))],
                                flag_off,
                                gen_ptr,
                                req_ptr,
                                cnt_ptr,
                                P,
                                1,
                                1,
                                ring_ptr,
                                fdesc,
                                nd=_live_nd(nl, 2),
                                fault=fault,
                            )
                else:
                    if tid == fx.Int32(0):
                        _cnt_arrive(cnt_ptr, q)
        else:
            if bid < fx.Int32(
                nq * (P + 1)
            ):  # part 0: ids masked for the peer's node, wts (whole: pads -1 / 0)
                q0 = bid - fx.Int32(nq * P)
                r00, n0 = _rows_of(rows, nq, q0)
                if n0 > fx.Int32(0):
                    e0 = r00 * fx.Int32(K)
                    e1 = e0 + n0 * fx.Int32(K)
                    lim = cr * fx.Int32(K)
                    _ids_span_x(
                        ids,
                        idsx,
                        e0,
                        e1,
                        fx.Int32(0),
                        1,
                        UK,
                        tid,
                        True,
                        lx,
                        ne,
                        0,
                        WT,
                        rhp,
                        lim,
                        -1,
                        id_tag(
                            fx.Int64(
                                load_i64_global_agent_relaxed(
                                    gen_ptr + fx.Int64(q0) * fx.Int64(8)
                                )
                            )
                            + fx.Int64(1)
                        ),
                    )
                    _ids_span_x(
                        wts,
                        wtsw,
                        e0,
                        e1,
                        fx.Int32(0),
                        1,
                        UK,
                        tid,
                        False,
                        lo,
                        ne,
                        0,
                        WT,
                        None,
                        lim,
                        0,
                    )
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                    if (tid < fx.Int32(WAVE)) & (dry == fx.Int32(0)):
                        _poster_tail(
                            dev_comm,
                            q0 + fx.Int32(nq),
                            q0,
                            lane,
                            n0,
                            r00,
                            [
                                (o_ix, d_ix, fx.Int64(4 * K)),
                                (o_w, d_w, fx.Int64(4 * K)),
                            ],
                            flag_off,
                            gen_ptr,
                            req_ptr,
                            cnt_ptr,
                            1,
                            0,
                            2,
                            ring_ptr,
                            fdesc,
                            xw=_live_xw(live, o_lv, q0),
                            fault=fault,
                        )
            else:  # local: ids, node mask, bf16 rows
                ai = bid - fx.Int32(nq * (P + 1))
                qa = ai // fx.Int32(A)
                aa = ai % fx.Int32(A)
                ra, na = _rows_of(rows, nq, qa)
                if na > fx.Int32(0):
                    va0, va1 = _span(na, nu, A, aa)
                    ba = ra * fx.Int32(nu)
                    cu1 = ba + va1  # own bf16 rows below cr only
                    cu1 = (cu1 < cr * fx.Int32(nu)).select(cu1, cr * fx.Int32(nu))
                    if ba + va0 < cu1:
                        _copy_span(x, xin, ba + va0, cu1, UAn, tid)
                    ea0 = ra * fx.Int32(K)
                    ea1 = ea0 + na * fx.Int32(K)
                    lim = cr * fx.Int32(K)
                    _ids_span_x(
                        ids,
                        idsw,
                        ea0,
                        ea1,
                        aa,
                        A,
                        UKA,
                        tid,
                        False,
                        lo,
                        ne,
                        0,
                        0,
                        None,
                        lim,
                        -1,
                    )
                    _ids_span_x(
                        ids,
                        idsn,
                        ea0,
                        ea1,
                        aa,
                        A,
                        UKA,
                        tid,
                        True,
                        lo,
                        ne,
                        0,
                        0,
                        rhp,
                        lim,
                        -1,
                    )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_off: fx.Int64,
        stage_off: fx.Int64,
        stage_ptr: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        ring_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        xq: fx.Int64,
        xs: fx.Int64,
        idsw: fx.Int64,
        wtsw: fx.Int64,
        idsn: fx.Int64,
        idsx: fx.Int64,
        xin: fx.Int64,
        o_ix: fx.Int64,
        d_ix: fx.Int64,
        o_w: fx.Int64,
        d_w: fx.Int64,
        o_q: fx.Int64,
        d_q: fx.Int64,
        o_s: fx.Int64,
        d_s: fx.Int64,
        lo: fx.Int32,
        lx: fx.Int32,
        ne: fx.Int32,
        dry: fx.Int32,
        fdesc: fx.Int64,
        live: fx.Int64,
        o_lv: fx.Int64,
        rh: fx.Int64,
        cr: fx.Int32,
        sh_n: fx.Int32,
        sh_g: fx.Int32,
        sh_b: fx.Int64,
        sh_w: fx.Int64,
        sh_s: fx.Int64,
        sh_w2: fx.Int64,
        sh_s2: fx.Int64,
        stream: fx.Stream,
    ):
        k(
            dev_comm,
            win,
            flag_off,
            stage_off,
            stage_ptr,
            gen_ptr,
            req_ptr,
            ring_ptr,
            cnt_ptr,
            peer,
            rows,
            x,
            ids,
            wts,
            xq,
            xs,
            idsw,
            wtsw,
            idsn,
            idsx,
            xin,
            o_ix,
            d_ix,
            o_w,
            d_w,
            o_q,
            d_q,
            o_s,
            d_s,
            lo,
            lx,
            ne,
            dry,
            fdesc,
            live,
            o_lv,
            rh,
            cr,
            sh_n,
            sh_b,
            sh_w,
            sh_s,
            sh_w2,
            sh_s2,
            **attrs,
        ).launch(
            grid=(fx.Int64(sh_g + fx.Int32(base_wg)), 1, 1),
            block=[NT, 1, 1],
            stream=stream,
        )

    launch.P, launch.A = P, A
    return launch


@functools.cache
def build_retw_lv(nq, H, cmax, tag="r", sh=None):
    """The return leg's tail: aux workgroups wait for the peer's word q and add QP q's landed bf16 rows (chunk-major,
    the live split of L, sentinel check) to ``base`` into ``out`` (its first ``cr`` rows); nq drain workgroups keep contexts q and nq + q
    (``xreq``: the exchange's part 0 requests) DRAIN_LAG behind. ``sh`` (``shared.Spec``): the shared expert's GEMM2 in
    the first ``sh_g`` workgroups (they wait at most for earlier ones), its rows added to the bf16 sum. Launcher
    args as the kernel's, then the stream; ``.A`` the aux workgroups a QP."""
    assert H % 512 == 0, "build_retw_lv: 512-column groups"
    nu = H // 8
    A, UAn = _shape(cmax, nu, UA)
    D = nq
    name = (
        f"mmi_retwb_{tag}_q{nq}_h{H}_c{cmax}_a{A}{_fpn(3)}"
        f"{lv_suffix(True, True)}_rst{_land_tag(LAND)}gc{ccqe_tag()}{sh.tag() if sh else ''}"
    )
    roles = sh.roles("r") if sh else None
    attrs = roles.attrs if sh else {}

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def k(
        dev_comm: fx.Int64,
        flag_ptr: fx.Int64,
        req_ptr: fx.Int64,
        gen_ptr: fx.Int64,
        rows: fx.Int32,
        xreq: fx.Int64,
        lq: fx.Int64,
        late: fx.Int64,
        base: fx.Int64,
        out: fx.Int64,
        dry: fx.Int32,
        fdesc: fx.Int64,
        live: fx.Int64,
        cr: fx.Int32,
        sh_n: fx.Int32,
        sh_b: fx.Int64,
        sh_w: fx.Int64,
        sh_s: fx.Int64,
        sh_w2: fx.Int64,
        sh_s2: fx.Int64,
    ):
        bid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        if const_expr(roles is not None):
            lds = fx.SharedAllocator().allocate(roles.storage).peek()
            n2 = roles.tail_ctas(sh_n)
            if bid < n2:
                roles.tail(
                    lds,
                    bid,
                    tid,
                    sh_n,
                    sh_b,
                    roles.out(sh_b),
                    sh_w,
                    sh_s,
                    sh_w2,
                    sh_s2,
                )
            # such a workgroup: past every kind below
            bid = (bid < n2).select(fx.Int32(1 << 20), bid - n2)
        if bid < fx.Int32(nq * A):
            qa = bid // fx.Int32(A)
            aa = bid % fx.Int32(A)
            ra, na = _rows_of(rows, nq, qa)
            if na > fx.Int32(0):
                rl0, nl = _live_split(_live_rows(live, rows), rows, nq, qa)
                va0, va1 = _span(nl, nu, A, aa)
                _aux_wait(flag_ptr, gen_ptr, qa, tid, dry)
                ba = rl0 * fx.Int32(nu)
                shp = None
                if const_expr(roles is not None):
                    shp = roles.out(sh_b)
                    if va0 < va1:
                        r1 = (ba + va1 - fx.Int32(1)) // fx.Int32(nu) + fx.Int32(1)
                        roles.wait_rows((ba + va0) // fx.Int32(nu), r1, tid, sh_n, sh_b)
                _addbf_span(
                    lq,
                    base,
                    out,
                    ba + va0,
                    ba + va1,
                    UAn,
                    tid,
                    (ba, nl, nu),
                    late,
                    sh=shp,
                    end=cr * fx.Int32(nu),
                )
        else:
            if const_expr(D > 0):
                q = bid - fx.Int32(nq * A)
                rq0, n = _rows_of(rows, nq, q)
                if (n > fx.Int32(0)) & (tid < fx.Int32(WAVE)) & (dry == fx.Int32(0)):
                    gda = cco.DevComm(dev_comm).gda(
                        0, doorbell=cco.GdaDoorbell.CALLER_ORDERED
                    )
                    slot = fx.Int64(q) * fx.Int64(8)
                    _fdrain(
                        gda,
                        fdesc,
                        q,
                        fx.Int64(load_i64_global_agent_relaxed(req_ptr + slot)),
                    )
                    if xreq != fx.Int64(0):
                        _fdrain(
                            gda,
                            fdesc,
                            fx.Int32(nq) + q,
                            fx.Int64(load_i64_global_agent_relaxed(xreq + slot)),
                        )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        flag_ptr: fx.Int64,
        req_ptr: fx.Int64,
        gen_ptr: fx.Int64,
        rows: fx.Int32,
        xreq: fx.Int64,
        lq: fx.Int64,
        late: fx.Int64,
        base: fx.Int64,
        out: fx.Int64,
        dry: fx.Int32,
        fdesc: fx.Int64,
        live: fx.Int64,
        cr: fx.Int32,
        sh_n: fx.Int32,
        sh_g: fx.Int32,
        sh_b: fx.Int64,
        sh_w: fx.Int64,
        sh_s: fx.Int64,
        sh_w2: fx.Int64,
        sh_s2: fx.Int64,
        stream: fx.Stream,
    ):
        k(
            dev_comm,
            flag_ptr,
            req_ptr,
            gen_ptr,
            rows,
            xreq,
            lq,
            late,
            base,
            out,
            dry,
            fdesc,
            live,
            cr,
            sh_n,
            sh_b,
            sh_w,
            sh_s,
            sh_w2,
            sh_s2,
            **attrs,
        ).launch(
            grid=(fx.Int64(sh_g + fx.Int32(nq * A + D)), 1, 1),
            block=[NT, 1, 1],
            stream=stream,
        )

    launch.A = A
    return launch
