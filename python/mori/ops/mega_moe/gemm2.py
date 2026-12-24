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
"""GEMM2 of the big path, a phase of its kernel (``fused``): ``rows = act @ w2[expert].T``, weighted, rounded and sent back.

One workgroup per CU. Workgroup 0 sends (:class:`Return`); the others take items by ticket: ticket t is column block
``t % n`` of row tile ``t // n``, in row order, so chunks finish in order. An item waits until GEMM1 has published its row
tile (``device``), computes it, and stores its rows (``gemm2_epilogue``).

Rows are numbered as the layout has them (``receive``): expert by expert, padded to m-tiles.

Inputs: A, GEMM1's output, fp8 ``[rows, K]`` with its e8m0 scales (``shuffle_scale`` layout, rows padded to
256); W2, fp4 in ``shuffle_weight_a16w4``'s layout: a contiguous 1 KB block per 16 rows and 128-K step, ``[4 k lanes][16
rows][16 B]``, copied to LDS as it is; its scales in ``shuffle_scale_a16w4``'s.

The K loop: 2 x 4 waves, 128 K a step, A and W2 through LDS in halves with a buffer for the even and the odd steps; the row
group 1 runs one barrier behind group 0, so one group's MFMAs overlap the other's loads. The MFMAs take W2 as their A
operand: an accumulator then holds the transposed tile (a lane: one row, 4 columns), which is what the epilogue wants.
"""

from types import SimpleNamespace

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float4E2M1FN, T
from flydsl.expr.typing import Vector as Vec

from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    S2RLoader,
    compute_global_swizzle,
    make_fp8_buffer_tensor,
    wait_barrier,
)
from ._vendor import comm_ops
from ._vendor.mxfp4_gemm_common import global_typed_ptr
from ._vendor.waveops import _wave_reduce_max_i32
from .combine import INV_SRC_SHIFT, PROG_ONE, RET_QUEUES, call_number
from .device import (
    lane_ids,
    off_done,
    off_head,
    opaque_i32,
    state_add,
    state_load,
    uniform_i32,
)
from .gemm2_epilogue import Epilogue, MergeBf16Epilogue, MergeFp8Epilogue
from .gemm2_tables import (
    BLOCK_K,
    CDONE_STRIDE,
    K_MASK,
    K_SHIFT,
    REC_W,
    Cells,
    Config,
    Part,
    RowTiles,
    lds_barrier,
    st_i32,
    st_i64,
    wait_consumed,
)
from .receive import DEFERRED_SHIFT

# --- the comm workgroup's part ----------------------------------------------------------------------


#: rows a lane pushes inv entries for in one trip
PUSH_ROWS = 8
#: a rank sends to a peer on one queue where its rows of its own tokens are more than this many sixteenths of the peer's
ONE_QUEUE_Q16 = 20


class Return(Part):
    """The comm workgroup's role: it sends the finished rows back while GEMM2 computes.

    Wave p serves rank p. It watches the chunks (``CHUNK_TILES`` m-tiles each) in row order; what lies before the first
    unfinished one can go: the rows of p's run in it leave as SDMA copies of one packet size, and between passes the wave
    stores the inv entries of p's rows straight into p's window, then its flag. The wave of this rank stores its own entries.

    Only copies go on a queue: rows, 4-byte progress words, completion packets (``combine``). A pass posts the rows of the
    newly finished chunks as one same-queue group a queue. Packets alternate over the queues in use; what is left at the run's
    end goes as a packet that ends at its last row. Behind every ``PROG_ROWS`` rows one progress word goes on each queue, only
    between full-size copies of every queue in the same group. The last group repeats each queue's last packet ``LAG`` times
    and ends with its completion packet, one per completion cell."""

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


# --- the items --------------------------------------------------------------------------------------


#: bytes of a K step of 16 W2 rows
_B_K_STEP = 1024
#: cache modifier nt | sc0
_NON_TEMPORAL = 3


class _W2StreamLoader(G2SLoader):
    """``G2SLoader`` with non-temporal loads: weights that are read once push nothing out of L2."""

    def __init__(self, rsrc, gl_offsets, n_load_steps, lds_dtype, wave_id):
        super().__init__(None, gl_offsets, n_load_steps, lds_dtype, wave_id)
        self.rsrc = rsrc
        self.lds_i8_t = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)

    def load(self, lds_dst, k_offset):
        for step in range(self.n_load_steps):
            step_off = self.wave_id * 1024 + step * (self.n_waves * 1024)
            lds_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr)) + fx.Int32(step_off)
            rocdl.raw_ptr_buffer_load_lds(
                self.rsrc,
                fx.to_llvm_ptr(fx.inttoptr(self.lds_i8_t, fx.Int64(lds_i32))),
                size=16,
                voffset=fx.Int32(self.gl_offsets[step]),
                soffset=fx.Int32(k_offset),
                offset=0,
                aux=_NON_TEMPORAL,
            )


class _ScaleReader:
    """e8m0 scales in the ``shuffle_scale`` layout, read into registers: a word serves two 16-row tiles and two K steps."""

    def __init__(self, scale_arg, rows, K, n_tiles, lane):
        assert n_tiles % 2 == 0
        self.n_pairs = n_tiles // 2
        self.k1_stride = K // 256  # i32 groups of 64 per 32-row super-row
        # the super-row past the last one: a load there costs no memory access
        self.end = rows // 32
        self.lane = lane
        t_i8 = fx.rocdl.make_buffer_tensor(
            scale_arg,
            max_size=False,
            num_records_bytes=fx.Int64(rows) * fx.Int64(K // 32),
        )
        i32_ptr = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=rocdl.TargetAddressSpace.BufferDesc,
            alignment=4,
        )
        iter_i32 = fx.recast_iter(i32_ptr, fx.get_iter(t_i8))
        n_i32 = fx.Int32(rows) * fx.Int32(K // 128)
        self.g_div = fx.logical_divide(
            fx.Tensor(fx.make_view(iter_i32, fx.make_layout(n_i32, 1))),
            fx.make_layout(1, 1),
        )
        self.atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        # two register sets: the next K pair loads while the current one feeds MFMAs
        self.regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                for _ in range(self.n_pairs)
            ]
            for _ in range(2)
        ]

    def read(self, row_base16, k, left=None):
        """The words of the tiles from 16-row tile ``row_base16`` (even) on, for K steps ``k`` (even) and ``k + 1``: the byte
        is ``2 * (k % 2) + tile parity``. ``left``: the rows from there on that may be read, None: all.
        """
        k1 = k // 2
        regs = self.regs[k1 % 2]
        words = []
        for p in range(self.n_pairs):
            n1 = row_base16 // 2 + p
            if left is not None:
                n1 = (left > fx.Int32(32 * p)).select(n1, fx.Int32(self.end))
            base = uniform_i32((n1 * self.k1_stride + k1) * 64)
            fx.copy(
                self.atom,
                fx.slice(self.g_div, (None, base + self.lane)),
                regs[p],
            )
            w = fx.Int32(regs[p].load()[0])
            words += [w, w]
        return words


class _W2Reader:
    """W2 operands from LDS: lane (g, n) of a 16-row group reads its 16 bytes (32 K of fp4), free of bank conflicts."""

    def __init__(self, wave_idx, n_tiles, lane):
        self.wave_idx, self.n_tiles, self.lane = wave_idx, n_tiles, lane

    def load(self, lds_src):
        frag = []
        for i in range(self.n_tiles):
            group = self.wave_idx * self.n_tiles + i
            offset = group * 1024 + (self.lane // 16) * 256 + (self.lane % 16) * 16
            ptr_off = fx.add_offset(lds_src.ptr, fx.make_int_tuple(offset))
            view = fx.make_view(
                fx.recast_iter(fx.Uint8, ptr_off), fx.make_layout(16, 1)
            )
            frag.append(view.load().bitcast(fx.Int32))
        return frag


class _Mfma:
    """The scaled 16 x 16 x 128 MFMAs of a wave's fp8 activation tiles and fp4 W2 tiles."""

    def __init__(self, cf: Config):
        def atom(a, b):  # the scale bytes of the activation and of W2
            return fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, Float4E2M1FN, fx.Float8E4M3FN, opsel_a=b, opsel_b=a
                )
            )

        self.atoms = {(a, b): atom(a, b) for a in range(4) for b in range(4)}
        self.cf = cf
        self.zero = [fx.full(4, 0.0, fx.Float32)] * cf.N_ACCUMS

    @staticmethod
    def _frag(value, n, dtype):
        frag = fx.make_rmem_tensor(n, dtype)
        frag.store(Vec(value))
        return frag

    def __call__(self, a, b, c, sa, sb, k, alone=True):
        """The accumulators ``c`` plus K step ``k``'s products; ``alone``: at raised priority, then a barrier."""
        cf = self.cf
        a = [self._frag(v, 8, fx.Int32) for v in a]
        b = [self._frag(v, 4, fx.Int32) for v in b]
        c = [self._frag(v, 4, fx.Float32) for v in c]
        if alone:
            rocdl.s_setprio(1)
        for i in range(cf.N_TILES_A):
            for j in range(cf.N_TILES_B):
                acc = c[cf.acc(i, j)]
                atom = self.atoms[(k % 2 * 2 + i % 2, k % 2 * 2 + j % 2)]
                fx.gemm(atom, acc, b[j], a[i], acc, scale_a=sb[j], scale_b=sa[i])
        if alone:
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [acc.load().ir_value() for acc in c]


def _k_waits(k_iters, n_a, n_w):
    """The full item's vmcnt counts from its issue order: (behind the prologue, [(section 1, section 2) of step k]). Section 1
    drains A half 1 of step k, section 2 the first tiles (A half 0, the W2 halves) of step k + 1.
    """
    order = [("sc", 6), ("f0", n_a + 2 * n_w), ("a0", n_a)]

    def behind(what):
        i = [name for name, _ in order].index(what)
        return sum(n for _, n in order[i + 1 :])

    first, waits = behind("f0"), []
    order.append(("f1", n_a + 2 * n_w))
    for k in range(k_iters):
        if k % 2 and k + 1 < k_iters:
            order.append(("sc", 6))
        if k + 1 < k_iters:
            order.append((f"a{k + 1}", n_a))
        one = behind(f"a{k}")
        if k + 2 < k_iters:
            order.append((f"f{k + 2}", n_a + 2 * n_w))
        waits.append((one, behind(f"f{k + 1}") if k + 1 < k_iters else None))
    return first, waits


class Tickets(Part):
    """The items' ticket counter, behind the row tiles' state, and the workgroup's words in ``E_ticket``: [its next ticket, the
    row tile of the current one, merged fp8 rows: whether the call defers any].

    An item claims the next ticket in its prologue, under its first loads (``when`` 0), in its epilogue (1) or, merging,
    behind its wait (2); ``late`` says which, None: always here."""

    def open(self):
        self.words = fx.Int64(fx.ptrtoint(self.ka.lds.E_ticket.ptr))

    @comm_ops.traced
    def next(self, late=None, when=0):
        """Thread 0's claim; :meth:`keep` it after the next wait for loads."""
        cf = self.cf
        ticket = fx.Int32(0)
        go = fx.Int32(fx.thread_idx.x) == fx.Int32(0)
        if const_expr(late is not None):
            go = go & (late == fx.Int32(when))
        if go:
            # (an opaque address keeps LLVM's atomic optimizer off: its readfirstlane would wait at once)
            head = fx.Int64(cf.ROW_TILES) + fx.Int64(
                off_head(cf.MAX_ROW_TILES)
            ) * fx.Int64(4)
            ticket = fx.Int32(
                comm_ops.atomic_add_agent(
                    head + fx.Int64(opaque_i32(fx.Int32(0))), fx.Int32(1)
                )
            )
        return ticket

    @comm_ops.traced
    def keep(self, ticket, late=None, when=0):
        go = fx.Int32(fx.thread_idx.x) == fx.Int32(0)
        if const_expr(late is not None):
            go = go & (late == fx.Int32(when))
        if go:
            comm_ops.store_i32_lds(self.words, ticket)


class Items(Part):
    """A compute workgroup's role."""

    def __init__(self, cf, ka, tiles, cells):
        super().__init__(cf, ka)
        self.tiles, self.cells, self.tickets = tiles, cells, Tickets(cf, ka)
        kind = Epilogue
        if cf.MERGE:
            kind = MergeFp8Epilogue if cf.MERGE_FP8 else MergeBf16Epilogue
        self.epilogue = kind(cf, ka, cells, self.tickets)

    @comm_ops.traced
    def run(self):
        cf = self.cf
        self.tiles.open()
        lane = fx.thread_idx.x % fx.Int32(64)
        issued = self.cells.issue()
        values, n_tiles = self.tiles.count(lane)
        self.tiles.to_lds(values, lane)
        if const_expr(cf.WIDE):
            self.tiles.half_flags(values, lane)
        self.cells.write(issued)
        self.tickets.open()
        if const_expr(cf.MERGE_PRO):
            if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                comm_ops.store_i32_lds(self.tickets.words + fx.Int64(8), fx.Int32(0))
        lds_barrier()
        if const_expr(cf.MERGE_PRO):
            self._count_deferred()
        hot = self.tiles.any_hot(values, n_tiles, lane) if cf.SPREAD else None
        if const_expr(cf.LATE):
            self.tiles.last_round(n_tiles, lane, hot)
        self.cells.prefix()
        lds_barrier()
        n_items = n_tiles * self.ka.n_blocks
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            comm_ops.store_i32_lds(
                self.tickets.words,
                state_add(cf.ROW_TILES, off_head(cf.MAX_ROW_TILES), 1),
            )
        fx.barrier()
        t = fx.Int32(comm_ops.load_i32_lds(self.tickets.words))
        # a merging item claims its next ticket in the epilogue; ``MERGE_PRO``: unless the rank defers nothing in the call
        late = fx.Int32(1) if cf.MERGE else None
        if const_expr(cf.MERGE_PRO):
            late = (
                fx.Int32(comm_ops.load_i32_lds(self.tickets.words + fx.Int64(8)))
                != fx.Int32(0)
            ).select(fx.Int32(1), fx.Int32(0))
        while t < n_items:
            fx.barrier()
            if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                row_tile = self._row_tile(t, n_tiles, hot)
                comm_ops.store_i32_lds(self.tickets.words + fx.Int64(4), row_tile)
            fx.barrier()
            row_tile = fx.Int32(comm_ops.load_i32_lds(self.tickets.words + fx.Int64(4)))
            when = late
            if const_expr(cf.LATE):
                when = (t >= n_items - fx.Int32(cf.LATE_T)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            self._item(row_tile, t % self.ka.n_blocks, when)
            t = fx.Int32(comm_ops.load_i32_lds(self.tickets.words))

    @comm_ops.traced
    def _count_deferred(self):
        """``MERGE_PRO``: the call's deferred rows, summed into the tickets' third word."""
        cf = self.cf
        n_cells = cf.experts * cf.npes
        tid = fx.Int32(fx.thread_idx.x)
        for i in range_constexpr(-(-n_cells // 512)):
            cell = tid + fx.Int32(512 * i)
            if cell < fx.Int32(n_cells):
                n = self.cells.ld(fx.Int32(2) + cell * fx.Int32(REC_W))
                n = (n >> fx.Int32(DEFERRED_SHIFT)) & fx.Int32(
                    (1 << (32 - DEFERRED_SHIFT)) - 1
                )
                comm_ops.atomic_add_lds(self.tickets.words + fx.Int64(8), n)

    @comm_ops.traced
    def _row_tile(self, t, n_tiles, hot):
        """Thread 0: ticket ``t``'s row tile, once GEMM1 has published it. No bound on the wait: giving up would compute on
        rows that are not there."""
        cf = self.cf
        row_tile = t // self.ka.n_blocks
        placed = hot
        if const_expr(cf.LATE):
            # the last round's row tiles in the table's order
            first = n_tiles - (n_tiles < fx.Int32(cf.TQ)).select(
                n_tiles, fx.Int32(cf.TQ)
            )
            q = row_tile - first
            in_q = q >= fx.Int32(0)
            row_tile = in_q.select(
                self.tiles.late(in_q.select(q, fx.Int32(0))), row_tile
            )
            if const_expr(cf.SPREAD):
                placed = hot & ~in_q
        if const_expr(cf.SPREAD):
            if placed:
                row_tile = self.tiles.placed(row_tile)
        word = fx.Int32(off_done(cf.MAX_ROW_TILES)) + row_tile
        v = state_load(cf.ROW_TILES, word)
        while v < fx.Int32(1):
            rocdl.s_sleep(1)
            v = state_load(cf.ROW_TILES, word)
        return row_tile

    @comm_ops.traced
    def _item(self, row_tile, block_n, late):
        """Item (``row_tile``, ``block_n``); ``WIDE``: one with no real row in its second half computes the first alone. (The
        item keeps the row tile's rows: its padding rows have no place in ``S``.)"""
        if const_expr(self.cf.WIDE):
            lane = opaque_i32(fx.thread_idx.x) % fx.Int32(64)
            *tile, half = self.tiles.find_item(row_tile, lane)
            kind = half.select(fx.Int32(1), fx.Int32(2))
            if kind == fx.Int32(1):
                self._half_item(tile, block_n, late)
            if kind == fx.Int32(2):
                self._full_item(row_tile, block_n, late)
        else:
            self._full_item(row_tile, block_n, late)

    def _open(self, tile, block_n, ids, halves):
        """The item's operands: ``load_a(h, k)`` / ``load_w(h, k)`` bring K step k of a half into its LDS buffer (the even or
        the odd steps'), ``read_a`` / ``read_w`` into registers; ``scales(k)`` the words of step k (loaded a pair of steps at
        a time, at its even step's :meth:`prefetch`)."""
        cf, ka = self.cf, self.ka
        row_base, expert, n_rows = tile
        _, lane, wave, wave_m, wave_n = ids
        lds, f8 = ka.lds, fx.Float8E4M3FN.ir_type
        w_block = expert * ka.n_blocks + block_n

        # a lane whose row is past the item's reads past A's end, which costs no memory access
        a_div = fx.logical_divide(
            make_fp8_buffer_tensor(ka.A, f8), fx.make_layout(1, 1)
        )
        gl_a = compute_global_swizzle(
            lane, wave, cf.K, max(cf.A_LOADS, cf.B_LOADS), preshuffled=False
        )
        far = fx.Int32(0x7FFFFF00)
        a_loader = []
        for h in range(halves):
            offs = []
            for i in range(cf.A_LOADS):
                row = lane // 8 + wave * 8 + i * 64
                row = row + fx.Int32(h * cf.HALF_M)
                offs.append((row < n_rows).select(gl_a[i], far))
            a_loader.append(G2SLoader(a_div, offs, cf.A_LOADS, f8, wave))
        # wave w copies 16-row groups w, 8 + w of a W2 half, 1 KB each
        gl_w = [
            (wave + fx.Int32(8 * i)) * (16 * (cf.K // 2)) + lane * 16
            for i in range(cf.B_LOADS)
        ]
        if cf.STREAM_W2:
            rsrc = fx.rocdl.get_buffer_rsrc(
                fx.get_iter(fx.rocdl.make_buffer_tensor(ka.B_T, max_size=False))
            )
            w_loader = _W2StreamLoader(rsrc, gl_w, cf.B_LOADS, f8, wave)
        else:
            w_div = fx.logical_divide(
                make_fp8_buffer_tensor(ka.B_T, f8), fx.make_layout(1, 1)
            )
            w_loader = G2SLoader(w_div, gl_w, cf.B_LOADS, f8, wave)
        a_reader, w_reader = S2RLoader(wave_m, cf.N_TILES_A), _W2Reader(
            wave_n, cf.N_TILES_B, lane
        )
        a_reader.lane_id = lane
        a_buf = (
            (lds.A_lds_cur_0, lds.A_lds_next_0),
            (lds.A_lds_cur_1, lds.A_lds_next_1),
        )
        w_buf = (
            (lds.B_lds_cur_0, lds.B_lds_next_0),
            (lds.B_lds_cur_1, lds.B_lds_next_1),
        )
        a_off = [(row_base + h * cf.HALF_M) * cf.K for h in range(2)]
        w_off = [(w_block * cf.BLOCK_N + h * cf.HALF_N) * (cf.K // 2) for h in range(2)]
        a_scale = _ScaleReader(ka.A_scale, cf.out_rows, cf.K, cf.N_TILES_A, lane)
        w_scale = _ScaleReader(ka.B_scale, cf.experts * cf.N, cf.K, cf.N_TILES_B, lane)
        a_tile = [
            (row_base + h * cf.HALF_M + wave_m * cf.A_GRP_ROWS) // 16
            for h in range(halves)
        ]
        # the rows past the item's are another row tile's, maybe not written yet: a load would leave their old scales in this
        # XCD's L2, for that row tile's items. (``WIDE``: an item has all the rows it reads.)
        a_left = [
            None if cf.WIDE else n_rows - (h * cf.HALF_M + wave_m * cf.A_GRP_ROWS)
            for h in range(halves)
        ]
        w_tile = [
            (w_block * cf.BLOCK_N + h * cf.HALF_N + wave_n * cf.B_GRP_ROWS) // 16
            for h in range(2)
        ]
        words = {}

        def prefetch(k):
            if k < cf.K_ITERS:
                words[k // 2] = (
                    [a_scale.read(t, k, n) for t, n in zip(a_tile, a_left)],
                    [w_scale.read(t, k) for t in w_tile],
                )

        return SimpleNamespace(
            load_a=lambda h, k: a_loader[h].load(
                a_buf[h][k % 2], a_off[h] + k * BLOCK_K
            ),
            load_w=lambda h, k: w_loader.load(
                w_buf[h][k % 2], w_off[h] + k * _B_K_STEP
            ),
            read_a=lambda h, k: a_reader.load(a_buf[h][k % 2]),
            read_w=lambda h, k: w_reader.load(w_buf[h][k % 2]),
            scales=lambda k: words[k // 2],
            prefetch=prefetch,
        )

    @comm_ops.traced
    def _full_item(self, row_tile, block_n, late):
        cf = self.cf
        ids = lane_ids()
        _, lane, _, wave_m, _ = ids
        tile = self.tiles.find(row_tile, lane)
        row_base, _, n_rows = tile
        o = self._open(tile, block_n, ids, 2)
        load_a, load_w, read_a, read_w = o.load_a, o.load_w, o.read_a, o.read_w
        first, waits = _k_waits(cf.K_ITERS, cf.A_LOADS, cf.B_LOADS)
        assert cf.N_TILES_A + cf.N_TILES_B == 6  # scale words a pair of steps
        mfma = _Mfma(cf)
        # the accumulators of A half 0 and 1, by W2 half
        top = bottom = (mfma.zero, mfma.zero)
        LAST = cf.K_ITERS - 1
        # ``PAD_SKIP``: a wave whose rows of a half are all past the item's skips its MFMAs on that half; its loads, LDS
        # reads and barriers stay, so the wait counts hold. (The branches slow a full item.)
        act0 = act1 = None
        if const_expr(cf.PAD_SKIP):
            r0 = uniform_i32(wave_m * fx.Int32(cf.A_GRP_ROWS))
            act0 = r0 < n_rows
            act1 = r0 + fx.Int32(cf.HALF_M) < n_rows

        def mma(act, a, w, c, h, k):
            """Step ``k``'s MFMAs of A half ``h`` and both W2 halves, then a barrier."""
            sa, sw = o.scales(k)
            c0, c1 = c
            rocdl.s_setprio(1)
            if const_expr(not cf.PAD_SKIP):
                c0 = mfma(a, w[0], c0, sa[h], sw[0], k, alone=False)
                c1 = mfma(a, w[1], c1, sa[h], sw[1], k, alone=False)
            elif act:
                c0 = mfma(a, w[0], c0, sa[h], sw[0], k, alone=False)
                c1 = mfma(a, w[1], c1, sa[h], sw[1], k, alone=False)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            return c0, c1

        def load_first(k):
            load_w(0, k)
            load_a(0, k)
            load_w(1, k)

        # A step: A half 0 and the W2 halves into registers | 16 MFMAs | A half 1 | 16 MFMAs, a barrier behind each. The groups
        # are one barrier apart, so one's MFMAs run under the other's reads. A buffer is loaded for two steps on in the first
        # section behind both groups' reads of it, and each section drains what the next one reads (``_k_waits``).
        ticket = self.tickets.next(late)
        o.prefetch(0)
        load_first(0)
        load_a(1, 0)
        wait_barrier(first)
        self.tickets.keep(ticket, late)
        load_first(1)
        if wave_m == 1:
            rocdl.s_barrier()  # one barrier behind the other group from here on
        desc = None
        for k in range_constexpr(cf.K_ITERS):
            w = read_w(0, k), read_w(1, k)
            a = read_a(0, k)
            if const_expr(k % 2 == 1):
                o.prefetch(k + 1)
            if const_expr(k < LAST):
                load_a(1, k + 1)
            wait_barrier(waits[k][0])
            if const_expr(k == LAST):
                desc = self.epilogue.descriptors(row_base, n_rows)
            top = mma(act0, a, w, top, 0, k)
            a = read_a(1, k)
            if const_expr(k + 2 <= LAST):
                load_first(k + 2)
            if const_expr(k < LAST):
                wait_barrier(waits[k][1])
            else:
                rocdl.s_barrier()
            bottom = mma(act1, a, w, bottom, 1, k)
        if wave_m == 0:
            rocdl.s_barrier()  # even the groups' barrier counts again
        self.epilogue.run(
            SimpleNamespace(
                frags=(top, bottom),
                row_base=row_base,
                n_rows=n_rows,
                block_n=block_n,
                desc=desc,
                late=late,
            )
        )

    @comm_ops.traced
    def _half_item(self, tile, block_n, late):
        """``WIDE``: the first half of a row tile. A step reads its three tiles, then runs c00 and c01 with a barrier behind
        each, the row groups' MFMAs alternating as in the full item; the tiles of step k + 2 go into the buffers just read,
        behind a barrier both groups passed after their reads."""
        cf = self.cf
        ids = lane_ids()
        wave_m = ids[3]
        row_base, _, n_rows = tile
        o = self._open(tile, block_n, ids, 1)
        load_a, load_w, read_a, read_w = o.load_a, o.load_w, o.read_a, o.read_w
        K_ITERS = cf.K_ITERS
        mfma = _Mfma(cf)
        c00 = c01 = mfma.zero

        def mma(a, w, c, n, k):
            sa, sw = o.scales(k)
            return mfma(a, w, c, sa[0], sw[n], k)

        ticket = self.tickets.next(late)
        o.prefetch(0)
        load_w(0, 0)
        load_a(0, 0)
        load_w(1, 0)
        if wave_m == 1:
            rocdl.s_barrier()  # one barrier behind the other group from here on
        wait_barrier(0)
        self.tickets.keep(ticket, late)
        load_w(0, 1)
        load_a(0, 1)
        load_w(1, 1)
        rocdl.s_barrier()
        for k in range_constexpr(K_ITERS):
            if const_expr(k % 2 == 1):
                o.prefetch(k + 1)
            w0 = read_w(0, k)
            a0 = read_a(0, k)
            w1 = read_w(1, k)
            rocdl.s_barrier()
            c00 = mma(a0, w0, c00, 0, k)
            if const_expr(k + 2 < K_ITERS):
                load_w(0, k + 2)
                load_a(0, k + 2)
                load_w(1, k + 2)
                # all but this step's loads: step k + 1's tiles, and an odd step's scale words, are in
                wait_barrier(cf.A_LOADS + 2 * cf.B_LOADS)
            elif const_expr(k + 2 == K_ITERS):
                wait_barrier(0)  # the last step's tiles
            else:
                rocdl.s_barrier()
                desc = self.epilogue.descriptors(row_base, n_rows)
            c01 = mma(a0, w1, c01, 1, k)
        if wave_m == 0:
            rocdl.s_barrier()  # even the groups' barrier counts again
        self.epilogue.run(
            SimpleNamespace(
                frags=((c00, c01), None),
                row_base=row_base,
                n_rows=n_rows,
                block_n=block_n,
                desc=desc,
                late=late,
            )
        )


def build(cf: Config):
    """GEMM2 and the return: ``phase``, traced code to call with the kernel's arguments, and its LDS: the structs ``storage``
    and ``row_tables`` (``ROW_TABLES``). ``phase`` takes both peeked, as ``lds`` and ``rows``.
    """
    M = cf.BLOCK_M

    def lds_bytes(n):
        return fx.Array[fx.Float8E4M3FN, n, 16]

    @fx.struct
    class Storage:
        # the K loop's buffers: a half of A / W2 for the even and for the odd steps
        A_lds_cur_0: lds_bytes(cf.A_LDS)
        A_lds_cur_1: lds_bytes(cf.A_LDS)
        A_lds_next_0: lds_bytes(cf.A_LDS)
        A_lds_next_1: lds_bytes(cf.A_LDS)
        B_lds_cur_0: lds_bytes(cf.B_LDS)
        B_lds_cur_1: lds_bytes(cf.B_LDS)
        B_lds_next_0: lds_bytes(cf.B_LDS)
        B_lds_next_1: lds_bytes(cf.B_LDS)
        # the epilogue: a half's staged fp8 rows and e8m0 bytes
        if cf.STAGE:
            E_stage: lds_bytes(cf.STAGE)
        if not cf.B16:
            E_scale: lds_bytes(128 * 8)
        # the row tiles' and the cells' tables, the tickets' words
        E_tab: lds_bytes(cf.TAB_ROWS * cf.TAB_W * 4)
        E_cells: lds_bytes(cf.cells_bytes)
        E_ticket: lds_bytes(16)
        if cf.MERGE:
            E_lnk: lds_bytes(cf.MERGE * M * 4)
            E_fin: lds_bytes(M * 4)
            E_fcnt: lds_bytes(32)
            E_lkt: lds_bytes(cf.MERGE * M * 4)
        if cf.MERGE_FP8:
            E_dst: lds_bytes(M * 4)
            E_sto: lds_bytes(M * 4)

    @fx.struct
    class RowTables:
        E_place: lds_bytes(256 * 4)
        E_src: lds_bytes(256 * 4)
        E_wts: lds_bytes(256 * 4)

    @comm_ops.traced
    def phase(*, lds, rows, A, B_T, A_scale, B_scale, tile_end, srcmap, weights, p2p, num_valid, counts, send_base,
              dev_comm, win, cdone, stats):  # fmt: skip
        """``tile_end``: the experts' m-tiles, cumulative; ``srcmap``, ``weights``: by row; ``p2p``: the ranks' ``comb_inp``;
        ``num_valid``: the call's rows with padding; ``counts``: the receive layout's ``[rank][expert]`` rows, then where my
        runs land, the deferred bases and the links; ``send_base``: ``S``; ``cdone``: the chunks' counters; ``stats``: [rows
        past the end of ``S``, rows outside their cell]."""
        ka = SimpleNamespace(
            A=A, B_T=B_T, A_scale=A_scale, B_scale=B_scale, tile_end=tile_end, srcmap=srcmap, weights=weights,
            p2p=p2p, num_valid=num_valid, counts=counts, send_base=send_base, dev_comm=dev_comm, win=win,
            cdone=cdone, stats=stats, n_blocks=fx.Int32(cf.N // cf.BLOCK_N),
            lds=lds, rows=rows,
        )  # fmt: skip
        tiles = RowTiles(cf, ka)
        cells = Cells(cf, ka, tiles)
        roles = Return(cf, ka, tiles, cells).run, Items(cf, ka, tiles, cells).run
        if fx.Int32(fx.block_idx.x) == fx.Int32(0):
            roles[0]()
        else:
            roles[1]()

    return SimpleNamespace(phase=phase, storage=Storage, row_tables=RowTables)
