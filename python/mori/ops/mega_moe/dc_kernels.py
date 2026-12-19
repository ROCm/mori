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
"""Decode-communication helper kernels of the small path (setup and reset; the split dispatch)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import rocdl
from flydsl.expr.typing import T


def build_probe(world: int, qid: int):
    """Queue self-test: wave ``p`` puts 64 bytes from ``src`` to peer ``p``'s ``dst + 64 * rank`` on queue ``qid``."""

    @flyc.kernel(
        name=f"mega_moe_dc_probe_p{world}_q{qid}", known_block_size=[512, 1, 1]
    )
    def probe(
        dev_comm: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stride: fx.Int64,
        rank: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        if (wave < fx.Int32(world)) & (wave != rank) & (lane == fx.Int32(0)):
            to = (
                dst
                + (fx.Int64(wave) - fx.Int64(rank)) * stride
                + fx.Int64(rank) * fx.Int64(64)
            )
            cco.DevComm(dev_comm).sdma().put_ptr(wave, to, src, fx.Int64(64), qid)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stride: fx.Int64,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        probe(dev_comm, src, dst, stride, rank).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch


def build_rering(world: int, qid: int):
    """Wave ``p`` with bit ``p`` of ``mask``: a 4-byte put from ``src`` to ``sink + 4 * p`` on queue (``p``, ``qid``),
    which rings its doorbell behind what it holds."""

    @flyc.kernel(
        name=f"mega_moe_dc_rering_p{world}_q{qid}", known_block_size=[512, 1, 1]
    )
    def rering(dev_comm: fx.Int64, sink: fx.Int64, src: fx.Int64, mask: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        on = ((mask >> wave) & fx.Int32(1)) != fx.Int32(0)
        if (wave < fx.Int32(world)) & on & (lane == fx.Int32(0)):
            cco.DevComm(dev_comm).sdma().put_ptr(
                wave, sink + fx.Int64(wave) * fx.Int64(4), src, fx.Int64(4), qid
            )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        sink: fx.Int64,
        src: fx.Int64,
        mask: fx.Int32,
        stream: fx.Stream,
    ):
        rering(dev_comm, sink, src, mask).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch


def build_split_dispatch(
    world: int,
    hidden: int,
    topk: int,
    cap: int,
    ctas: int = 64,
    stamps: bool = False,
    merge: int = 0,
    epr: int = 0,
    pack: bool = False,
    gate: bool = False,
):
    """Split decode call, its dispatch: wave w quantizes token rows w, w + 8 * ``ctas``, ... to MXFP8 (the small
    kernel's producers' rows, bit for bit) into this rank's own token rows and scales, every thread copies (id,
    weight) pairs into this rank's stage (kernel.split_layout); the last CTA tags the stage with the call's epoch, then
    wave p's lanes post the stage, the scales and the rows to peer p, one signalled put each on queues
    kernel.SPLIT_QS. The compute kernel (``split_in``) waits for the signals and drains the queues.
    ``merge`` (MM_RET_MERGE R; ``epr`` experts a rank): a thread a token stages each id with its route's merge field
    (kernel._merge_field's) and stores the token's skip word at ``mask`` (rank-local), as the producers do.
    ``pack`` (kernel SPLIT_POS_SHIFT): every CTA numbers the tokens routed to each rank in token order; a wave also
    stores its row and scales at their place in peer p's packed buffers (``pk``: [rank] rows of ``cap`` x hidden, then
    [rank] scales), staged ids carry the place, and peer p gets only those rows and scales.
    ``gate``: an extra CTA posts the puts at entry, each parked until the epoch word (``win``, the stage's window)
    holds the call's epoch; the last CTA then only tags the stage and sets the epoch.
    """
    from ._vendor.small import comm_ops
    from ._vendor.small.fused_gemm import AddrBuffer
    from ._vendor.small.kernel import (
        SPLIT_HDR,
        SPLIT_MF_SHIFT,
        SPLIT_POS_SHIFT,
        SPLIT_QS,
        SPLIT_ST,
        SPLIT_W_EPOCH,
        SPLIT_W_ST,
        SPLIT_W_TICKET,
        _quantize_row_mx,
        split_layout,
    )
    from ._vendor.small.mxfp4_gemm_common import lds_typed_ptr
    from ._vendor.small.scatter import _SC0_SC1_CACHE as CM
    from ._vendor.small.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
    from flydsl.expr import const_expr, range_constexpr

    H, K, W, NW = hidden, topk, world, 8
    lay = split_layout(W, cap, K)
    chunks, scale_words = H // 1024, H // 128
    threads = 64 * NW
    assert H % 1024 == 0 and W <= NW
    assert not pack or (cap <= threads and max(W * epr, cap) <= 1 << SPLIT_POS_SHIFT)
    pk_sc = W * cap * H

    if pack:

        @fx.struct
        class _Lds:
            word: fx.Array[fx.Int32, 4, 16]
            wtot: fx.Array[fx.Int32, NW * W, 16]
            tpos: fx.Array[fx.Int32, cap * W, 16]

    else:

        @fx.struct
        class _Lds:
            word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(
        name=f"mega_moe_split_dispatch_p{W}_h{H}_k{K}_c{cap}_g{ctas}"
        + (f"_m{merge}" if merge else "")
        + ("_pk" if pack else "")
        + ("_gt" if gate else "")
        + ("_st" if stamps else ""),
        known_block_size=[threads, 1, 1],
    )
    def split_dispatch(
        dev_comm: fx.Int64,
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        rows: fx.Int64,
        scales: fx.Int64,
        sp: fx.Int64,
        stride: fx.Int64,
        tokens: fx.Int32,
        rank: fx.Int32,
        mask: fx.Int64,
        pk: fx.Int64,
        win: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        cta = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        words = sp + fx.Int64(lay["words"])
        words_t = ptr_buf_tensor(words, fx.Int32)

        def _stamp(i):
            # test-only clock, thread 0
            if const_expr(stamps):
                clk = fx.Int32(comm_ops.memrealtime() & fx.Int64(0xFFFFFFFF))
                comm_ops.store_i32_global_system_monotonic(
                    words + fx.Int64(SPLIT_W_ST + 4 * SPLIT_ST[i]), clk
                )

        if (cta == fx.Int32(0)) & (tid == fx.Int32(0)):
            _stamp("kd0")
        # the last call's epoch, waited for after the rows
        last_ep = comm_ops.load_i32_global_system(words + fx.Int64(SPLIT_W_EPOCH))
        if const_expr(pack):
            # thread t: token t's ranks; per rank, its place among the call's tokens to it (-1: none) in tpos
            wt_a = fx.Int64(fx.Int32(fx.ptrtoint(lds.wtot.ptr)))
            tp_a = fx.Int64(fx.Int32(fx.ptrtoint(lds.tpos.ptr)))
            ids_p = ptr_buf_tensor(ids, fx.Int32)
            pk_ok = tid < tokens
            pk_t = pk_ok.select(tid, fx.Int32(0))
            pk_m = fx.Int32(0)
            for k in range_constexpr(K):
                g = buf_copy_load(ids_p, pk_t * fx.Int32(K) + fx.Int32(k))
                ok = pk_ok & (g >= fx.Int32(0)) & (g < fx.Int32(W * epr))
                pk_m = pk_m | ok.select(
                    fx.Int32(1) << (ok.select(g, fx.Int32(0)) // fx.Int32(epr)),
                    fx.Int32(0),
                )
            lt = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
            pk_pre, pk_on = [], []
            for d in range_constexpr(W):
                pk_on.append(((pk_m >> fx.Int32(d)) & fx.Int32(1)) != fx.Int32(0))
                bal = fx.Int64(rocdl.ballot(T.i64, pk_on[d]))
                pk_pre.append(fx.Int32(fx.math.ctpop(bal & lt)))
                if lane == fx.Int32(0):
                    comm_ops.store_i32_lds(
                        wt_a + fx.Int64(wave * fx.Int32(W) + fx.Int32(d)) * fx.Int64(4),
                        fx.Int32(fx.math.ctpop(bal)),
                    )
            fx.barrier()
            for d in range_constexpr(W):
                pk_b = fx.Int32(0)
                for w in range_constexpr(NW):
                    pk_v = fx.Int32(
                        comm_ops.load_i32_lds(wt_a + fx.Int64(w * W + d) * fx.Int64(4))
                    )
                    pk_b = pk_b + (fx.Int32(w) < wave).select(pk_v, fx.Int32(0))
                if tid < fx.Int32(cap):
                    comm_ops.store_i32_lds(
                        tp_a + fx.Int64(tid * fx.Int32(W) + fx.Int32(d)) * fx.Int64(4),
                        pk_on[d].select(pk_b + pk_pre[d], fx.Int32(-1)),
                    )
            fx.barrier()

            def _place(t, d):
                return fx.Int32(
                    comm_ops.load_i32_lds(
                        tp_a + fx.Int64(t * fx.Int32(W) + d) * fx.Int64(4)
                    )
                )

        # gate: CTA ``ctas`` only posts
        tk = (cta < fx.Int32(ctas)).select(tokens, fx.Int32(0)) if gate else tokens
        for t in range(cta * fx.Int32(NW) + wave, tk, fx.Int32(ctas * NW)):
            row = AddrBuffer(x + fx.Int64(t) * fx.Int64(2 * H))
            values, scale = _quantize_row_mx(row, lane, chunks, scale_words)
            dst = ptr_buf_tensor(
                rows + fx.Int64(t) * fx.Int64(H), fx.Int32, unit_elems=4
            )
            for i in range_constexpr(chunks):
                buf_copy_store(
                    dst,
                    lane + fx.Int32(i * 64),
                    values[i],
                    fx.Int32,
                    unit_elems=4,
                    cache_modifier=CM,
                )
            if lane < fx.Int32(scale_words):
                dst_s = ptr_buf_tensor(
                    scales + fx.Int64(t) * fx.Int64(H // 32), fx.Int32
                )
                buf_copy_store(dst_s, lane, scale, cache_modifier=CM)
            if const_expr(pack):
                for d in range_constexpr(W):
                    pd = fx.Int32(rocdl.readfirstlane(T.i32, _place(t, fx.Int32(d))))
                    if (pd >= fx.Int32(0)) & (rank != fx.Int32(d)):
                        dst_p = ptr_buf_tensor(
                            pk + fx.Int64(d * cap * H) + fx.Int64(pd) * fx.Int64(H),
                            fx.Int32,
                            unit_elems=4,
                        )
                        for i in range_constexpr(chunks):
                            buf_copy_store(
                                dst_p,
                                lane + fx.Int32(i * 64),
                                values[i],
                                fx.Int32,
                                unit_elems=4,
                                cache_modifier=CM,
                            )
                        if lane < fx.Int32(scale_words):
                            dst_ps = ptr_buf_tensor(
                                pk
                                + fx.Int64(pk_sc + d * cap * (H // 32))
                                + fx.Int64(pd) * fx.Int64(H // 32),
                                fx.Int32,
                            )
                            buf_copy_store(dst_ps, lane, scale, cache_modifier=CM)
        ep = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(last_ep))) + fx.Int32(1)
        stage = sp + fx.Int64((ep & fx.Int32(1)) * fx.Int32(W) + rank) * fx.Int64(
            lay["sb"]
        )
        n = tokens * fx.Int32(K)
        n_st = tk * fx.Int32(K)
        ids_t = ptr_buf_tensor(ids, fx.Int32)
        wts_t = ptr_buf_tensor(wts, fx.Int32)
        st_t = ptr_buf_tensor(stage + fx.Int64(SPLIT_HDR), fx.Int32)
        if const_expr(merge):
            mask_t = ptr_buf_tensor(mask, fx.Int32)
            for mt in range(
                cta * fx.Int32(threads) + tid, tk, fx.Int32(ctas * threads)
            ):
                mg, mw, mok, md, mgv = [], [], [], [], []
                for k in range_constexpr(K):
                    mg.append(buf_copy_load(ids_t, mt * fx.Int32(K) + fx.Int32(k)))
                    mw.append(buf_copy_load(wts_t, mt * fx.Int32(K) + fx.Int32(k)))
                for k in range_constexpr(K):
                    mok.append((mg[k] >= fx.Int32(0)) & (mg[k] < fx.Int32(W * epr)))
                    md.append(mok[k].select(mg[k] // fx.Int32(epr), fx.Int32(-1)))
                    mgv.append(mok[k].select(mg[k], fx.Int32(-1)))
                mskip = fx.Int32(0)
                for k in range_constexpr(K):
                    fld, away = _merge_field_at(md, mgv, mok[k], k, rank, merge)
                    mj = mt * fx.Int32(K) + fx.Int32(k)
                    mid = mg[k] | (fld << fx.Int32(SPLIT_MF_SHIFT))
                    if const_expr(pack):
                        mpd = _place(mt, mok[k].select(md[k], fx.Int32(0)))
                        mid = mok[k].select(
                            mid | (mpd << fx.Int32(SPLIT_POS_SHIFT)), fx.Int32(-1)
                        )
                    buf_copy_store(st_t, mj * fx.Int32(2), mid, cache_modifier=CM)
                    buf_copy_store(
                        st_t, mj * fx.Int32(2) + fx.Int32(1), mw[k], cache_modifier=CM
                    )
                    mskip = mskip | away.select(fx.Int32(1 << k), fx.Int32(0))
                buf_copy_store(mask_t, mt, mskip, cache_modifier=CM)
        else:
            for j in range(
                cta * fx.Int32(threads) + tid, n_st, fx.Int32(ctas * threads)
            ):
                sid = buf_copy_load(ids_t, j)
                if const_expr(pack):
                    sok = (sid >= fx.Int32(0)) & (sid < fx.Int32(W * epr))
                    sd = sok.select(sid, fx.Int32(0)) // fx.Int32(epr)
                    spd = _place(j // fx.Int32(K), sd)
                    sid = sok.select(
                        sid | (spd << fx.Int32(SPLIT_POS_SHIFT)), fx.Int32(-1)
                    )
                buf_copy_store(st_t, j * fx.Int32(2), sid, cache_modifier=CM)
                buf_copy_store(
                    st_t,
                    j * fx.Int32(2) + fx.Int32(1),
                    buf_copy_load(wts_t, j),
                    cache_modifier=CM,
                )
        # every store is written through (sc0 sc1) and drained: no release fence
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        word = lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.word.ptr)), T.i32, align=4)
        if tid == fx.Int32(0):
            # gate: the poster takes a ticket too (its epoch read precedes the last CTA's tag)
            ticket = comm_ops.atomic_add_agent(
                words + fx.Int64(SPLIT_W_TICKET), fx.Int32(1)
            )
            fx.ptr_store(fx.Int32(ticket), word)
        fx.barrier()
        got = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.ptr_load(word))))

        def _post(gated):
            # wave p, lane c < 3: copy c (stage, scales, rows) to peer p on its own queue (an empty call sends
            # row 0, so that every queue signals); gated: parked until the epoch word holds ep
            if (wave < fx.Int32(W)) & (wave != rank) & (lane < fx.Int32(3)):
                d = (fx.Int64(wave) - fx.Int64(rank)) * stride
                nt = fx.Int64((tokens > fx.Int32(0)).select(tokens, fx.Int32(1)))
                src = rows
                dst = rows + d
                if const_expr(pack):
                    # the peer's rows only (one row at least)
                    np_ = fx.Int32(0)
                    for w in range_constexpr(NW):
                        np_ = np_ + fx.Int32(
                            comm_ops.load_i32_lds(
                                wt_a + fx.Int64(fx.Int32(w * W) + wave) * fx.Int64(4)
                            )
                        )
                    nt = fx.Int64((np_ > fx.Int32(0)).select(np_, fx.Int32(1)))
                    src = pk + fx.Int64(wave) * fx.Int64(cap * H)
                nbytes = nt * fx.Int64(H)
                qid = fx.Int32(SPLIT_QS[2])
                if lane == fx.Int32(0):
                    src = stage
                    dst = stage + d
                    nbytes = fx.Int64(SPLIT_HDR) + fx.Int64(n) * fx.Int64(8)
                    qid = fx.Int32(SPLIT_QS[0])
                if lane == fx.Int32(1):
                    src = scales
                    if const_expr(pack):
                        src = (
                            pk
                            + fx.Int64(pk_sc)
                            + fx.Int64(wave) * fx.Int64(cap * (H // 32))
                        )
                    dst = scales + d
                    nbytes = nt * fx.Int64(H // 32)
                    qid = fx.Int32(SPLIT_QS[1])
                if const_expr(gated):
                    cco.DevComm(dev_comm).sdma().post_wait_mem_put_ptr(
                        wave,
                        qid,
                        win,
                        fx.Int64(lay["words"] + SPLIT_W_EPOCH),
                        fx.Int64(ep),
                        dst,
                        src,
                        nbytes,
                        remote_signal=True,
                    )
                else:
                    cco.DevComm(dev_comm).sdma().put_ptr(
                        wave, dst, src, nbytes, qid, remote_signal=True
                    )

        if const_expr(gate):
            if cta == fx.Int32(ctas):
                _post(True)
        if got == fx.Int32(ctas + int(gate) - 1):
            # Every CTA's stores are in memory: tag the stage, then post the call (gate: open it).
            if tid == fx.Int32(0):
                _stamp("kd_last")
                hdr = ptr_buf_tensor(stage, fx.Int32)
                buf_copy_store(hdr, fx.Int32(0), ep, cache_modifier=CM)
                buf_copy_store(hdr, fx.Int32(1), tokens, cache_modifier=CM)
                buf_copy_store(
                    words_t,
                    fx.Int32(SPLIT_W_TICKET // 4),
                    fx.Int32(0),
                    cache_modifier=CM,
                )
                if const_expr(gate):
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                buf_copy_store(
                    words_t, fx.Int32(SPLIT_W_EPOCH // 4), ep, cache_modifier=CM
                )
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            if const_expr(not gate):
                _post(False)
            if const_expr(stamps):
                fx.barrier()
                if tid == fx.Int32(0):
                    _stamp("kd_post")

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        rows: fx.Int64,
        scales: fx.Int64,
        sp: fx.Int64,
        stride: fx.Int64,
        tokens: fx.Int32,
        rank: fx.Int32,
        mask: fx.Int64,
        pk: fx.Int64,
        win: fx.Int64,
        stream: fx.Stream,
    ):
        split_dispatch(
            dev_comm, x, ids, wts, rows, scales, sp, stride, tokens, rank, mask, pk, win
        ).launch(grid=(ctas + int(gate), 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def _merge_field_at(d: list, g: list, ok, k: int, rank, R: int):
    """kernel._merge_field for route ``k`` from the token's destination ranks ``d`` and ids ``g`` (-1 where not
    ``ok``): its merge field and whether the combine skips slot ``k``."""
    from flydsl.expr import const_expr, range_constexpr

    cnt = fx.Int32(0)
    place = fx.Int32(0)
    best = fx.Int32(-1)
    nbest = fx.Int32(0)
    for j in range_constexpr(len(d)):
        same = d[j] == d[k]
        inm = same & (cnt < fx.Int32(R))
        if const_expr(k > j):
            place = place + inm.select(fx.Int32(1), fx.Int32(0))
        gt = inm & (g[j] > best)
        nbest = gt.select(
            fx.Int32(1), nbest + (inm & (g[j] == best)).select(fx.Int32(1), fx.Int32(0))
        )
        best = gt.select(g[j], best)
        cnt = cnt + same.select(fx.Int32(1), fx.Int32(0))
    n = (cnt < fx.Int32(R)).select(cnt, fx.Int32(R))
    unit = (
        ok
        & (d[k] != rank)
        & (place < fx.Int32(R))
        & (n >= fx.Int32(2))
        & (nbest == fx.Int32(1))
    )
    anchor = g[k] == best
    field = (
        anchor.select(fx.Int32(16), fx.Int32(0))
        | ((n - fx.Int32(1)) << fx.Int32(2))
        | place
    )
    return unit.select(field, fx.Int32(0)), unit & ~anchor
