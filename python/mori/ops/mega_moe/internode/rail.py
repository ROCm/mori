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
"""Rail legs: GDA writes between the two GPUs of a rail (same local rank, other node).

Workgroup q owns QP context q and rows [q c, min((q + 1) c, rows)) of every region, c = ceil(rows / nq): lane r
posts region r's write, lane 0 then an 8-byte generation word on the same QP (RC order: the word lands after the
rows), and the wave rings once. Modes (compile time):

  full: wait for this slot's previous request, post, spin on the peer's word q;
  post: post and ring only, the request goes to ``req[q]``;
  wait: wait for ``req[q]``, then spin on the peer's word q.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from .._vendor.small_node.communication import (
    ccqe_tag,
    load_i64_global_agent_relaxed,
    spin_until_ge_i64_system_rx,
    store_i64_global_relaxed,
    store_i64_global_system_relaxed,
)
from .post import PART, _fdrain, _fpn, _fpost

WAVE = 64
NREG = 4  # regions a launch


def build_rail(nq, tag, mode="full", parts=1, fast=0):
    """Launcher(dev_comm, win, flag_base, flag_off, gen_ptr, req_ptr, peer, rows, row1, rows1, s0, d0, b0, ..., s3,
    d3, b3, xreq, [fdesc,] stream); ``s`` / ``d`` window offsets of a region's row 0 here / at the peer, ``b`` bytes a
    row (0: none); ``xreq`` (0: none) another leg's requests of the QP (parts 0 and 1, ``PART`` bytes apart).
    ``parts`` 2: rows [row1, row1 + rows1) too, with their own word, generation and request. ``fast`` 3 (post modes,
    one part): the single-owner ionic post (``fdesc``: post.fast_desc), full mode drains the CQ.
    """
    co, warp, team = cco.GdaDoorbell.CALLER_ORDERED, cco.CoopScope.WARP, cco.Team.GDA
    thread = cco.CoopScope.THREAD
    assert mode in ("full", "post", "wait") and parts in (1, 2) and fast in (0, 3)
    POST, WAIT = mode != "wait", mode != "post"
    # full: its own completion is waited for by its next launch; the peer used the source rows before they change
    DW = mode == "full"
    name = f"mmi_railL{NREG}_{tag}_{mode}_p{parts}_q{nq}_dw{ccqe_tag()}"
    if fast and POST:
        return _build_rail_fast(nq, tag, mode)

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def rail(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_base: fx.Int64,
        flag_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        row1: fx.Int32,
        rows1: fx.Int32,
        s0: fx.Int64,
        d0: fx.Int64,
        b0: fx.Int64,
        s1: fx.Int64,
        d1: fx.Int64,
        b1: fx.Int64,
        s2: fx.Int64,
        d2: fx.Int64,
        b2: fx.Int64,
        s3: fx.Int64,
        d3: fx.Int64,
        b3: fx.Int64,
        xreq: fx.Int64,
    ):
        q = fx.Int32(fx.block_idx.x)
        lane = fx.Int32(fx.thread_idx.x)
        gda = cco.DevComm(dev_comm).gda(0, doorbell=co)
        if xreq != fx.Int64(
            0
        ):  # another leg's requests of QP q (its parts 0 and 1), not waited for by their launch
            for j in range_constexpr(2):
                gda.wait(
                    fx.Int64(
                        load_i64_global_agent_relaxed(
                            xreq + fx.Int64(j * PART) + fx.Int64(q) * fx.Int64(8)
                        )
                    ),
                    coop=warp,
                )
        gp = gen_ptr + fx.Int64(q) * fx.Int64(8)
        rp = req_ptr + fx.Int64(q) * fx.Int64(8)
        word = flag_off + fx.Int64(q) * fx.Int64(8)
        gens = [
            fx.Int64(load_i64_global_agent_relaxed(gp + fx.Int64(j * PART)))
            for j in range_constexpr(parts)
        ]
        if const_expr(DW):
            gda.wait(fx.Int64(load_i64_global_agent_relaxed(rp)), coop=warp)
        if const_expr(POST):
            gens = [g + fx.Int64(1) for g in gens]
            s_ = (lane == fx.Int32(0)).select(
                s0,
                (lane == fx.Int32(1)).select(s1, (lane == fx.Int32(2)).select(s2, s3)),
            )
            d_ = (lane == fx.Int32(0)).select(
                d0,
                (lane == fx.Int32(1)).select(d1, (lane == fx.Int32(2)).select(d2, d3)),
            )
            b_ = (lane == fx.Int32(0)).select(
                b0,
                (lane == fx.Int32(1)).select(b1, (lane == fx.Int32(2)).select(b2, b3)),
            )
            for j in range_constexpr(parts):
                pr = rows if j == 0 else rows1
                c = (pr + fx.Int32(nq - 1)) // fx.Int32(nq)
                left = pr - q * c
                left = (left > fx.Int32(0)).select(left, fx.Int32(0))
                n = (left < c).select(left, c)
                r0 = q * c if j == 0 else row1 + q * c
                nb = fx.Int64(n) * b_
                if lane < fx.Int32(NREG):
                    if nb > fx.Int64(0):
                        gda.put(
                            peer,
                            win,
                            d_ + fx.Int64(r0) * b_,
                            win,
                            s_ + fx.Int64(r0) * b_,
                            nb,
                            coop=thread,
                            team=team,
                            ctx=q,
                        )
                if lane == fx.Int32(0):
                    gda.put_value(
                        peer,
                        win,
                        word + fx.Int64(j * PART),
                        gens[j],
                        coop=thread,
                        team=team,
                        ctx=q,
                    )
            req = gda.flush_async(peer, coop=warp, team=team, ctx=q)
            if const_expr(WAIT and not DW):
                gda.wait(req, coop=warp)
            else:
                if lane == fx.Int32(0):
                    for j in range_constexpr(parts):
                        store_i64_global_relaxed(rp + fx.Int64(j * PART), fx.Int64(req))
            if lane == fx.Int32(0):
                for j in range_constexpr(parts):
                    store_i64_global_relaxed(gp + fx.Int64(j * PART), gens[j])
        else:  # the last part's request is the QP's later one: it covers the earlier parts' too
            gda.wait(
                fx.Int64(
                    load_i64_global_agent_relaxed(rp + fx.Int64((parts - 1) * PART))
                ),
                coop=warp,
            )
        if const_expr(WAIT):
            for j in range_constexpr(parts):
                spin_until_ge_i64_system_rx(
                    flag_base + word + fx.Int64(j * PART), gens[j]
                )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_base: fx.Int64,
        flag_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        row1: fx.Int32,
        rows1: fx.Int32,
        s0: fx.Int64,
        d0: fx.Int64,
        b0: fx.Int64,
        s1: fx.Int64,
        d1: fx.Int64,
        b1: fx.Int64,
        s2: fx.Int64,
        d2: fx.Int64,
        b2: fx.Int64,
        s3: fx.Int64,
        d3: fx.Int64,
        b3: fx.Int64,
        xreq: fx.Int64,
        stream: fx.Stream,
    ):
        rail(
            dev_comm,
            win,
            flag_base,
            flag_off,
            gen_ptr,
            req_ptr,
            peer,
            rows,
            row1,
            rows1,
            s0,
            d0,
            b0,
            s1,
            d1,
            b1,
            s2,
            d2,
            b2,
            s3,
            d3,
            b3,
            xreq,
        ).launch(grid=(nq, 1, 1), block=[WAVE, 1, 1], stream=stream)

    return launch


def _build_rail_fast(nq, tag, mode):
    """build_rail's post modes with post._fpost: lane i < k posts region i (k = regions with bytes, 0 without rows),
    lane k the generation word, one doorbell; full mode drains the CQ (post._fdrain) while the word is in flight.
    """
    co = cco.GdaDoorbell.CALLER_ORDERED
    WAIT = mode == "full"
    name = f"mmi_railL{NREG}_{tag}_{mode}_p1_q{nq}_dw{_fpn(3)}{ccqe_tag()}"

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def rail(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_base: fx.Int64,
        flag_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        row1: fx.Int32,
        rows1: fx.Int32,
        s0: fx.Int64,
        d0: fx.Int64,
        b0: fx.Int64,
        s1: fx.Int64,
        d1: fx.Int64,
        b1: fx.Int64,
        s2: fx.Int64,
        d2: fx.Int64,
        b2: fx.Int64,
        s3: fx.Int64,
        d3: fx.Int64,
        b3: fx.Int64,
        xreq: fx.Int64,
        fdesc: fx.Int64,
    ):
        q = fx.Int32(fx.block_idx.x)
        lane = fx.Int32(fx.thread_idx.x)
        gda = cco.DevComm(dev_comm).gda(0, doorbell=co)
        gp = gen_ptr + fx.Int64(q) * fx.Int64(8)
        rp = req_ptr + fx.Int64(q) * fx.Int64(8)
        word = flag_off + fx.Int64(q) * fx.Int64(8)
        g = fx.Int64(load_i64_global_agent_relaxed(gp)) + fx.Int64(1)
        c = (rows + fx.Int32(nq - 1)) // fx.Int32(nq)
        left = rows - q * c
        left = (left > fx.Int32(0)).select(left, fx.Int32(0))
        n = (left < c).select(left, c)
        z, one = fx.Int32(0), fx.Int32(1)
        k = (
            (b0 > fx.Int64(0)).select(one, z)
            + (b1 > fx.Int64(0)).select(one, z)
            + (b2 > fx.Int64(0)).select(one, z)
            + (b3 > fx.Int64(0)).select(one, z)
        )  # regions are a prefix
        nd = (n > z).select(k, z)
        req = _fpost(
            gda,
            fdesc,
            q,
            lane,
            n,
            q * c,
            [(s0, d0, b0), (s1, d1, b1), (s2, d2, b2), (s3, d3, b3)],
            word,
            g,
            False,
            gp,
            g,
            nd,
        )
        if lane == fx.Int32(0):
            store_i64_global_relaxed(rp, fx.Int64(req))
            store_i64_global_relaxed(gp, g)
        if const_expr(WAIT):  # drained while the peer's word is in flight
            _fdrain(gda, fdesc, q, req)
            if xreq != fx.Int64(
                0
            ):  # and the exchange's part 0 (context nq + q; its post-only launch keeps none)
                xr = fx.Int64(
                    load_i64_global_agent_relaxed(xreq + fx.Int64(q) * fx.Int64(8))
                )
                _fdrain(gda, fdesc, fx.Int32(nq) + q, xr)
        if const_expr(WAIT):
            spin_until_ge_i64_system_rx(flag_base + word, g)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_base: fx.Int64,
        flag_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        row1: fx.Int32,
        rows1: fx.Int32,
        s0: fx.Int64,
        d0: fx.Int64,
        b0: fx.Int64,
        s1: fx.Int64,
        d1: fx.Int64,
        b1: fx.Int64,
        s2: fx.Int64,
        d2: fx.Int64,
        b2: fx.Int64,
        s3: fx.Int64,
        d3: fx.Int64,
        b3: fx.Int64,
        xreq: fx.Int64,
        fdesc: fx.Int64,
        stream: fx.Stream,
    ):
        rail(
            dev_comm,
            win,
            flag_base,
            flag_off,
            gen_ptr,
            req_ptr,
            peer,
            rows,
            row1,
            rows1,
            s0,
            d0,
            b0,
            s1,
            d1,
            b1,
            s2,
            d2,
            b2,
            s3,
            d3,
            b3,
            xreq,
            fdesc,
        ).launch(grid=(nq, 1, 1), block=[WAVE, 1, 1], stream=stream)

    launch.fast = 3
    return launch


def build_rail_dual(nq, tag):
    """Post only, two parts on separate QPs in one launch: workgroups [0, nq) post part 1 (regions 2, 3, rows [row1,
    row1 + rows1)) on contexts [0, nq), workgroups [nq, 2 nq) part 0 (regions 0, 1, rows [0, rows)) on contexts
    [nq, 2 nq). Part 1's workgroup q rings only once part 0's has (``ring[q]`` = part 1's generation); lane 2 stages
    the generation at ``stage_ptr`` + slot (window ``stage_off`` + slot) and puts it after the rows.
    """
    co, warp, team = cco.GdaDoorbell.CALLER_ORDERED, cco.CoopScope.WARP, cco.Team.GDA
    thread = cco.CoopScope.THREAD
    name = f"mmi_railD{NREG}of_{tag}_q{nq}{ccqe_tag()}"

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def rail(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        ring_ptr: fx.Int64,
        stage_off: fx.Int64,
        stage_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        row1: fx.Int32,
        rows1: fx.Int32,
        s0: fx.Int64,
        d0: fx.Int64,
        b0: fx.Int64,
        s1: fx.Int64,
        d1: fx.Int64,
        b1: fx.Int64,
        s2: fx.Int64,
        d2: fx.Int64,
        b2: fx.Int64,
        s3: fx.Int64,
        d3: fx.Int64,
        b3: fx.Int64,
    ):
        blk = fx.Int32(fx.block_idx.x)
        lane = fx.Int32(fx.thread_idx.x)
        p1 = blk < fx.Int32(nq)  # part 1 (the payload)
        q = p1.select(blk, blk - fx.Int32(nq))
        ctx = blk  # part 1 on [0, nq), part 0 on [nq, 2 nq)
        part = p1.select(fx.Int32(1), fx.Int32(0))
        gda = cco.DevComm(dev_comm).gda(0, doorbell=co)
        slot = fx.Int64(part) * fx.Int64(PART) + fx.Int64(q) * fx.Int64(8)
        gp, rp, word = gen_ptr + slot, req_ptr + slot, flag_off + slot
        g = fx.Int64(load_i64_global_agent_relaxed(gp)) + fx.Int64(1)
        rg = ring_ptr + fx.Int64(q) * fx.Int64(8)
        g1 = fx.Int64(
            load_i64_global_agent_relaxed(
                gen_ptr + fx.Int64(PART) + fx.Int64(q) * fx.Int64(8)
            )
        ) + fx.Int64(1)
        li = lane + part * fx.Int32(2)  # region of this lane (lanes 0, 1)
        s_ = (li == fx.Int32(0)).select(
            s0, (li == fx.Int32(1)).select(s1, (li == fx.Int32(2)).select(s2, s3))
        )
        d_ = (li == fx.Int32(0)).select(
            d0, (li == fx.Int32(1)).select(d1, (li == fx.Int32(2)).select(d2, d3))
        )
        b_ = (li == fx.Int32(0)).select(
            b0, (li == fx.Int32(1)).select(b1, (li == fx.Int32(2)).select(b2, b3))
        )
        pr = p1.select(rows1, rows)
        c = (pr + fx.Int32(nq - 1)) // fx.Int32(nq)
        left = pr - q * c
        left = (left > fx.Int32(0)).select(left, fx.Int32(0))
        n = (left < c).select(left, c)
        r0 = p1.select(row1, fx.Int32(0)) + q * c
        nb = fx.Int64(n) * b_
        fl = lane == fx.Int32(2)
        if fl:
            store_i64_global_system_relaxed(stage_ptr + slot, g)
        if ((lane < fx.Int32(2)) & (nb > fx.Int64(0))) | fl:
            gda.put(
                peer,
                win,
                fl.select(word, d_ + fx.Int64(r0) * b_),
                win,
                fl.select(stage_off + slot, s_ + fx.Int64(r0) * b_),
                fl.select(fx.Int64(8), nb),
                coop=thread,
                team=team,
                ctx=ctx,
            )
        if p1:
            cur = fx.Int64(load_i64_global_agent_relaxed(rg))
            while cur < g1:
                cur = fx.Int64(load_i64_global_agent_relaxed(rg))
        req = gda.flush_async(peer, coop=warp, team=team, ctx=ctx)
        if lane == fx.Int32(0):
            store_i64_global_relaxed(rp, fx.Int64(req))
            store_i64_global_relaxed(gp, g)
            if blk >= fx.Int32(nq):
                store_i64_global_relaxed(rg, g1)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        flag_off: fx.Int64,
        gen_ptr: fx.Int64,
        req_ptr: fx.Int64,
        ring_ptr: fx.Int64,
        stage_off: fx.Int64,
        stage_ptr: fx.Int64,
        peer: fx.Int32,
        rows: fx.Int32,
        row1: fx.Int32,
        rows1: fx.Int32,
        s0: fx.Int64,
        d0: fx.Int64,
        b0: fx.Int64,
        s1: fx.Int64,
        d1: fx.Int64,
        b1: fx.Int64,
        s2: fx.Int64,
        d2: fx.Int64,
        b2: fx.Int64,
        s3: fx.Int64,
        d3: fx.Int64,
        b3: fx.Int64,
        stream: fx.Stream,
    ):
        rail(
            dev_comm,
            win,
            flag_off,
            gen_ptr,
            req_ptr,
            ring_ptr,
            stage_off,
            stage_ptr,
            peer,
            rows,
            row1,
            rows1,
            s0,
            d0,
            b0,
            s1,
            d1,
            b1,
            s2,
            d2,
            b2,
            s3,
            d3,
            b3,
        ).launch(grid=(2 * nq, 1, 1), block=[WAVE, 1, 1], stream=stream)

    return launch
