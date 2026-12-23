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
"""The comm workgroup of the GEMM2 phase: sends the finished rows back while GEMM2 computes.

Wave p serves rank p. It watches the chunks (``CHUNK_TILES`` m-tiles each) in row order; what lies before the first
unfinished one can go: the rows of p's run in it leave as SDMA copies of one packet size, and between passes the wave
stores the inv entries of p's rows straight into p's window, then its flag. The wave of this rank stores its own entries.

Only copies go on a queue: rows, 4-byte progress words, completion packets (``combine``). A pass posts the rows of the
newly finished chunks as one same-queue group a queue. Packets alternate over the queues in use; what is left at the run's
end goes as a packet that ends at its last row. Behind every ``PROG_ROWS`` rows one progress word goes on each queue, only
between full-size copies of every queue in the same group. The last group repeats each queue's last packet ``LAG`` times
and ends with its completion packet, one per completion cell."""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.mxfp4_gemm_common import global_typed_ptr
from ._vendor.waveops import _wave_reduce_max_i32
from .combine import INV_SRC_SHIFT, PROG_ONE, RET_QUEUES, call_number
from .device import uniform_i32
from .gemm2_common import (
    CDONE_STRIDE,
    K_MASK,
    K_SHIFT,
    Part,
    lds_barrier,
    st_i32,
    st_i64,
    wait_consumed,
)

#: rows a lane pushes inv entries for in one trip
PUSH_ROWS = 8
#: a rank sends to a peer on one queue where its rows of its own tokens are more than this many sixteenths of the peer's
ONE_QUEUE_Q16 = 20


class Return(Part):
    """The comm workgroup's role."""

    def __init__(self, cf, ka, tiles, cells):
        super().__init__(cf, ka)
        self.tiles, self.cells = tiles, cells

    @comm_ops.traced
    def run(self):
        import mori.cco.device.flydsl as cco

        cf, ka = self.cf, self.ka
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = uniform_i32(tid // fx.Int32(64))
        self.tiles.open()
        issued = self.cells.issue()
        values, _ = self.tiles.count(lane)
        self.tiles.to_lds(values, lane)
        self.cells.write(issued)
        lds_barrier()
        self.cells.prefix()
        lds_barrier()
        # the call's m-tiles and chunks
        m_tiles = (
            global_typed_ptr(ka.num_valid, T.i32)[0] + fx.Int32(cf.TILE_M - 1)
        ) // fx.Int32(cf.TILE_M)
        chunks = (m_tiles + fx.Int32(cf.CHUNK_TILES - 1)) // fx.Int32(cf.CHUNK_TILES)
        hot = self.tiles.any_hot(values, m_tiles, lane) if cf.SPREAD else None
        self.cells.count_overflow(tid)
        if wave < fx.Int32(cf.npes):
            p = wave
            run = self.cells.run(p)
            fit, start, n_run = run
            n = (n_run < fit).select(n_run, fit)
            # where my run lands in p's R: p published it with its counts, the receive layout copied it behind them
            land = fx.Int32(
                global_typed_ptr(ka.counts, T.i32)[fx.Int32(cf.npes * cf.experts) + p]
            )
            land = uniform_i32(land)
            # in a K-loop buffer this workgroup never uses
            first = self.lds("A_lds_cur_0") + wave * fx.Int32(cf.TAB_W * 4)
            self.cells.first_places(p, lane, first)
            mark = fx.Int32(cf.rank << INV_SRC_SHIFT)
            if p != fx.Int32(cf.rank):
                w = cco.Window(ka.win)
                sdma = cco.DevComm(ka.dev_comm).sdma()
                call = call_number(w, cf.rank, cf.layout)
                # p must have read the last call's rows and inv
                if lane == fx.Int32(0):
                    wait_consumed(w, p, call, layout=cf.layout, rank=cf.rank)
                inv = fx.Int64(w.lsa_ptr(p, cf.layout.off_inv))
                land0 = fx.Int32(cf.layout.send_rows) + land
                self._send(
                    w, sdma, p, call, lane, run, n, land, land0, m_tiles, chunks, hot, inv, land0 + mark, first,
                )  # fmt: skip
                rocdl.s_waitcnt(vmcnt=0)
                if lane == fx.Int32(0):
                    # the rows are covered by the completion packets, not by the flag
                    comm_ops.store_i32_global_system_release(
                        fx.Int64(w.lsa_ptr(p, cf.layout.off_flags))
                        + fx.Int64(cf.rank * 4),
                        call,
                    )
            else:
                inv = fx.Int64(ka.send_base) + fx.Int64(cf.layout.off_inv)
                self._push_inv(p, fx.Int32(0), n, first, inv, start + mark)
                if const_expr(cf.SPREAD):
                    # the other waves wait only for chunks with their rows: this one for every chunk
                    for u in range(lane, chunks, fx.Int32(64)):
                        to_come = fx.Int32(1)
                        while to_come != fx.Int32(0):
                            rocdl.s_sleep(1)
                            to_come = self._chunk_open(
                                fx.Int32(u), lane >= fx.Int32(0), m_tiles
                            ).select(fx.Int32(1), fx.Int32(0))
        # every wave is past every chunk's wait, so every item has counted: zero the counters for the next call
        fx.barrier()
        for c in range(tid, chunks, fx.Int32(512)):
            if const_expr(cf.MERGE):
                for i in range_constexpr(2):
                    st_i64(
                        fx.Int64(ka.cdone),
                        fx.Int32(c) * fx.Int32(CDONE_STRIDE // 2) + fx.Int32(i),
                        fx.Int64(0),
                    )
            else:
                st_i32(
                    fx.Int64(ka.cdone),
                    fx.Int32(c) * fx.Int32(CDONE_STRIDE),
                    fx.Int32(0),
                )

    @comm_ops.traced
    def _chunk_open(self, u, has, m_tiles):
        """Whether chunk ``u`` (``has``: it exists) still waits for an item."""
        cf = self.cf
        end = (u + fx.Int32(1)) * fx.Int32(cf.CHUNK_TILES)
        end = (end < m_tiles).select(end, m_tiles)
        items = (end - u * fx.Int32(cf.CHUNK_TILES)) * self.ka.n_blocks
        at = fx.Int64(self.ka.cdone) + fx.Int64(u) * fx.Int64(CDONE_STRIDE * 4)
        if const_expr(cf.MERGE):
            # a POST bit an item
            got = fx.Int64(0)
            if has:
                got = fx.Int64(comm_ops.load_i64_global_agent(at + fx.Int64(8)))
            return has & (got != (fx.Int64(1) << fx.Int64(items)) - fx.Int64(1))
        got = fx.Int32(0)
        if has:  # (the other lanes leave the counters the items add to alone)
            got = fx.Int32(comm_ops.load_i32_global_agent(at))
        return has & (got < items)

    @comm_ops.traced
    def _push_inv(self, p, lo, hi, first, inv, value0):
        """``inv[slot] = value0 + place`` for the places ``[lo, hi)`` of ``p``'s run; ``first``: ``Cells.first_places``."""
        cf, ka = self.cf, self.ka
        lane = fx.Int32(fx.thread_idx.x) % fx.Int32(64)
        for base in range(lo, hi, fx.Int32(64 * PUSH_ROWS)):
            ok, places, rows = [], [], []
            for u in range_constexpr(PUSH_ROWS):
                j = base + fx.Int32(u * 64) + lane
                in_run = j < hi
                ok.append(in_run)
                places.append(in_run.select(j, fx.Int32(0)))
                rows.append(self.cells.row_of(places[u], p, first))
            words = [fx.Int32(global_typed_ptr(ka.srcmap, T.i32)[r]) for r in rows]
            for u in range_constexpr(PUSH_ROWS):
                k = words[u].shrui(fx.Int32(K_SHIFT)) & fx.Int32(K_MASK)
                token = words[u] & fx.Int32(cf.max_tok - 1)
                slot = token * fx.Int32(cf.topk) + k
                if ok[u]:
                    comm_ops.store_i32_global_system_monotonic(
                        inv + fx.Int64(slot) * fx.Int64(4), value0 + places[u]
                    )

    @comm_ops.traced
    def _send(self, w, sdma, p, call, lane, run, n, land, land0, m_tiles, chunks, hot, inv, inv0, first):  # fmt: skip
        """The ``n`` rows of my run for rank ``p`` and their inv entries. ``land``: the run's first row in p's ``R``;
        ``land0``, ``inv0``: as a landing row, as an inv entry."""
        cf, lay = self.cf, self.cf.layout
        RP, PW, NQ, NW = cf.PKT_ROWS, cf.PROG_ROWS, cf.NQ, cf.NW
        CELL = lay.end_cell
        one_q = fx.Int32(0)
        if const_expr(cf.DUAL):
            # a rank that passes more tokens than p: its dispatch to p (queue 0) holds the call up, so its rows for p
            # queue behind it instead of sharing the link from queue 1
            own = self.cells.run(fx.Int32(cf.rank))[2]
            theirs = n
            if const_expr(cf.MERGE):
                # (whether a rank merges is known at run time only)
                theirs = n + self.cells.deferred_of(p, lane)
            one_q = (own * fx.Int32(16) > theirs * fx.Int32(ONE_QUEUE_Q16)).select(
                fx.Int32(1), fx.Int32(0)
            )
        # rows of a packet: RP, or 1 in a run shorter than that
        kp = (n >= fx.Int32(RP)).select(fx.Int32(RP), fx.Int32(1))
        pkt_b = fx.Int64(kp) * fx.Int64(lay.row_bytes)
        if const_expr(PW):
            # packets between words (a run of one-row packets is too short for a word)
            pm = fx.Int32(PW // RP)
        end_src = fx.Int64(lay.off_end + RET_QUEUES * cf.npes * CELL) + fx.Int64(
            p
        ) * fx.Int64(CELL)
        if lane < fx.Int32(RET_QUEUES):
            comm_ops.store_i32_global_system_release(
                fx.Int64(w.lsa_ptr(cf.rank, 0))
                + end_src
                + fx.Int64(lane) * fx.Int64(cf.npes * CELL)
                + fx.Int64(CELL - 4),
                call,
            )
        r_dst = fx.Int64(lay.off_r) + fx.Int64(land) * fx.Int64(lay.row_bytes)
        r_src = fx.Int64(run[1]) * fx.Int64(lay.row_bytes)
        pushed = fx.Int32(0)
        # chunks and rows posted so far
        nxt = fx.Int32(0)
        sent = fx.Int32(0)
        ended = fx.Int32(0)
        # ``SPREAD``: whether the lane's chunk holds rows of p
        mine = fx.Int32(1)
        if const_expr(cf.SPREAD):
            if hot:
                mine = self.cells.chunk_holds(lane, p, m_tiles)
        while ended == fx.Int32(0):
            u = nxt + lane
            has = u < chunks
            open_ = self._chunk_open(has.select(u, fx.Int32(0)), has, m_tiles)
            if const_expr(cf.SPREAD):
                # a chunk without rows of p does not hold them up
                open_ = open_ & (mine != fx.Int32(0))
            # finished chunks before the first unfinished one
            nr = fx.Int32(64) - uniform_i32(
                _wave_reduce_max_i32(
                    open_.select(fx.Int32(64) - lane, fx.Int32(0)), lane
                )
            )
            rest = chunks - nxt
            nr = (nr < rest).select(nr, rest)
            last = nr == rest
            if (nr > fx.Int32(0)) | last:
                comm_ops.fence_agent_acquire()
                nxt = nxt + nr
                if const_expr(cf.SPREAD):
                    if hot:
                        mine = self.cells.chunk_holds(nxt + lane, p, m_tiles)
                end = nxt * fx.Int32(cf.CHUNK_TILES)
                end = (end < m_tiles).select(end, m_tiles)
                hi = uniform_i32(self.cells.rows_before(end, p, m_tiles, run))
                full = (hi - sent) // kp
                part = last & (hi - sent > full * kp)
                pn = part.select(fx.Int32(1), fx.Int32(0))
                # the run's packets before this pass: packet k goes on queue k % NQ
                n0 = sent // kp
                # the pass's items: full packets with NW words behind every PW rows, the partial packet; in the last pass
                # each used queue's last packet LAG times (as many bytes where packets hold one row), the completion packets
                n_reg = full
                if const_expr(PW):
                    n_reg = full + fx.Int32(NW) * ((n0 + full) // pm - n0 // pm)
                n_pkt = n0 + full + pn
                used_q = (n_pkt < fx.Int32(NQ)).select(n_pkt, fx.Int32(NQ))
                if const_expr(cf.DUAL):
                    one = (n_pkt > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                    used_q = (one_q != fx.Int32(0)).select(one, used_q)
                n_rep = used_q * (kp == fx.Int32(RP)).select(
                    fx.Int32(cf.LAG), fx.Int32(RP * cf.LAG)
                )
                n_rep = last.select(n_rep, fx.Int32(0))
                n_items = (
                    n_reg + pn + n_rep + last.select(fx.Int32(RET_QUEUES), fx.Int32(0))
                )
                for g in range(fx.Int32(0), n_items, fx.Int32(64)):
                    i = fx.Int32(g) + lane
                    in_reg = i < n_reg
                    j = in_reg.select(i, full)  # packet of the pass
                    go = i < n_items
                    if const_expr(PW):
                        pos = i + n0 % pm
                        group = pos // (pm + fx.Int32(NW))
                        m = pos - group * (pm + fx.Int32(NW))
                        is_word = in_reg & (m >= pm)
                        j = in_reg.select(group * pm + m - n0 % pm, full)
                        wq = m - pm
                        wb = n0 // pm + group + fx.Int32(1)
                        # only between full-size copies of every queue in one doorbell
                        s_w = i - wq
                        g_end = fx.Int32(g) + fx.Int32(64)
                        a_w = s_w + fx.Int32(NW + NQ)
                        ok_w = (s_w >= fx.Int32(g) + fx.Int32(NQ)) & (
                            ((a_w <= n_reg) & (a_w <= g_end))
                            | (last & (n_items <= g_end))
                        )
                        go = go & (
                            is_word.select(
                                ok_w.select(fx.Int32(1), fx.Int32(0)), fx.Int32(1)
                            )
                            == fx.Int32(1)
                        )
                        w_src = fx.Int64(lay.off_wsrc) + fx.Int64(
                            (p * fx.Int32(NW) + wq) * fx.Int32(lay.wsrc_cells)
                            + wb
                            - fx.Int32(1)
                        ) * fx.Int64(4)
                        one_mark = fx.Int32(PROG_ONE if NW == 1 else 0)
                        if const_expr(cf.DUAL):
                            # one queue in use: its word alone, marked
                            go = go & (
                                (one_q == fx.Int32(0)) | ~is_word | (wq == fx.Int32(0))
                            )
                            one_mark = one_q * fx.Int32(PROG_ONE)
                        if go & is_word:
                            # the rows short of each queue's last LAG packets, tagged with the call
                            comm_ops.store_i32_global_system_monotonic(
                                fx.Int64(w.lsa_ptr(cf.rank, 0)) + w_src,
                                land0
                                + wb * fx.Int32(PW)
                                - fx.Int32(RP * NQ * cf.LAG)
                                + one_mark
                                + ((call & fx.Int32(3)) << fx.Int32(30)),
                            )
                    # from 0: the repeats, then the completion packets
                    r_i = i - n_reg - pn
                    is_rep = last & (r_i >= fx.Int32(0)) & (r_i < n_rep)
                    cell = r_i - n_rep
                    is_end = (cell >= fx.Int32(0)) & last
                    lo = (j < full).select(sent + j * kp, hi - kp)
                    # a repeat of queue q_r's last packet k_r
                    two_r = used_q > fx.Int32(1)
                    q_r = two_r.select(r_i & fx.Int32(1), fx.Int32(0))
                    k_r = n_pkt - fx.Int32(1)
                    k_r = k_r - (two_r & (q_r != (k_r & fx.Int32(1)))).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    lo_r = (k_r < n0 + full).select(k_r * kp, hi - kp)
                    lo = is_rep.select(lo_r, lo)
                    c0 = is_end.select(cell, fx.Int32(0)) * fx.Int32(cf.npes)
                    dst = is_end.select(
                        fx.Int64(lay.off_end)
                        + fx.Int64(c0 + fx.Int32(cf.rank + 1)) * fx.Int64(CELL)
                        - pkt_b,
                        r_dst + fx.Int64(lo) * fx.Int64(lay.row_bytes),
                    )
                    src = is_end.select(
                        end_src
                        + fx.Int64(c0) * fx.Int64(CELL)
                        + fx.Int64(CELL)
                        - pkt_b,
                        r_src + fx.Int64(lo) * fx.Int64(lay.row_bytes),
                    )
                    nb = pkt_b
                    qj = n0 + j
                    if const_expr(cf.DUAL):
                        qj = (one_q != fx.Int32(0)).select(fx.Int32(0), qj)
                    if const_expr(PW):
                        dst = is_word.select(
                            fx.Int64(lay.off_prog)
                            + fx.Int64(wq * fx.Int32(cf.npes) + fx.Int32(cf.rank))
                            * fx.Int64(4),
                            dst,
                        )
                        src = is_word.select(w_src, src)
                        nb = is_word.select(fx.Int64(4), pkt_b)
                        qj = is_word.select(wq, qj)
                    qj = is_rep.select(q_r, qj)
                    qx = is_end.select(cell, qj) % fx.Int32(NQ)
                    for q in range_constexpr(NQ):
                        if go & (qx == fx.Int32(q)):
                            self._put(sdma, p, dst, src, nb, q)
                sent = last.select(hi, sent + full * kp)
                ended = last.select(fx.Int32(1), fx.Int32(0))
            else:
                if pushed < n:
                    pe = pushed + fx.Int32(64 * PUSH_ROWS)
                    pe = (pe < n).select(pe, n)
                    self._push_inv(p, pushed, pe, first, inv, inv0)
                    pushed = pe
                else:
                    rocdl.s_sleep(1)
        self._push_inv(p, pushed, n, first, inv, inv0)

    def _put(self, sdma, p, dst, src, nb, q):
        import mori.cco.device.flydsl as cco

        win = self.ka.win
        sdma.put(
            p,
            win,
            dst,
            win,
            src,
            nb,
            q,
            coop=cco.CoopScope.THREAD,
            local_signal=False,
            remote_signal=False,
            same_queue=True,
        )
