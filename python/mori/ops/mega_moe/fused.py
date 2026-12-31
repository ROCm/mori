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
"""The big path as one kernel: dispatch and GEMM1, GEMM2 and the return, the shared expert, the combine.

One grid, one 512-thread workgroup per CU; workgroup 0 is the communication workgroup in every phase:

1. the dispatch / GEMM1 phase (``gemm1``): the prepare, the receive layout, then GEMM1 tiles as their rows land. A
   workgroup publishes each tile's GEMM2 row tile when it is in memory;
2. the GEMM2 phase (``gemm2``), entered by each workgroup as soon as it is out of GEMM1 tiles: items by ticket, each waits
   for its row tile, so there is no grid barrier in between. Workgroup 0 sends the finished rows back;
3. the shared expert's phase, where the build has one: units by ticket (``shared_mx``, ``shared_bf16``);
4. one grid barrier (release and acquire: the rows and inv entries were written by other workgroups), after which the
   per-call counters are zeroed for the next call;
5. the combine (``combine``), its blocks of 256 threads two a workgroup.

LDS is one union of the phases' structs, except GEMM2's per-row tables, which are globals of their own:
LLVM adds alias scopes only when a kernel has more than one LDS variable, and without them every LDS read of GEMM2's K loop
waits for all LDS DMA loads in flight. A workgroup barrier separates the phases, so no LDS byte is live in two.

GEMM2's and the combine's scalars are one int64 table (``G2_TAB``), read where their phase starts: a kernel argument would
stay live across GEMM1, and the kernel is SGPR-bound. The table is fixed per instance but for ``c_out`` and ``c_tokens``:
the call passes them in ``g2_out`` = ``out | tokens << 48``, and workgroup 0 writes them into the table after the GEMM1
phase, so every call can use its own output buffer and token count, in a CUDA graph too.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr.typing import T

from ..dispatch_combine_v2 import _call_record_fx as CR
from ..dispatch_combine_v2 import flydsl_prims as P
from ._vendor.kernels_common import set_slp_vectorize_once_used
from ._vendor.mxfp4_gemm_common import global_typed_ptr
from ._vendor.tensor_shim import ptr_buf_tensor
from .combine import BLOCK as COMB_BLOCK
from .device import BAR_STRIDE, bar_groups, state_words, tree_barrier, uniform_i64

#: the int64 table GEMM2 and the combine read their scalars from (``g2_tab``), in this order
G2_TAB = (
    "tile_end",
    "srcmap",
    "weights",
    "num_valid",
    "counts",
    "send_base",
    "dev_comm",
    "win",
    "cdone",
    "stats",
    "c_inv",
    "c_out",
    "c_comb_inp",
    "c_fin",
    "c_tokens",
)


def hbar_words(num_cu):
    """int32 words of the grid barrier's counters (``arg_hbar``): a line per group of workgroups, then the top one's."""
    return (bar_groups(num_cu) + 1) * BAR_STRIDE


def compile_fused(
    g1, g2, combine, *, num_cu, rank, row_tiles, shared=None, record=None
):
    """The launcher of one build. ``g1``, ``g2``, ``combine``: ``gemm1.build``'s, ``gemm2.build``'s and
    ``combine.build_combine``'s, their ``phase`` and its LDS struct ``storage``. ``row_tiles``: (address, row tiles at most) of
    the row tiles' state, zeroed behind the grid barrier.

    ``shared``: the shared expert's phase, or None: ``storage``; ``state`` / ``words``, its counters, zeroed likewise;
    ``entry(bid, call)`` (thread 0, at the kernel's entry) and ``stash(bid, call)`` (thread 0, after the GEMM1 phase; or
    None), which keep the call's scalars for it (``call``: the kernel's arguments ``x``, ``tokens``, ``out``, ``w`` = the
    shared weights, ``sh_x``, ``sh_out``); ``front(lds, bid)`` (a worker before its first GEMM1 tile; or None),
    ``middle(lds, bid)`` (a worker between its GEMM1 and GEMM2 phases; or None) and ``run(lds, bid)`` (a worker after its
    GEMM2 phase)."""
    state, words = row_tiles[0], state_words(row_tiles[1])
    assert words <= 512 * num_cu

    class FusedLds:
        pass

    FusedLds.__annotations__ = {"s1": g1.storage, "s2": g2.storage}
    if shared is not None:
        FusedLds.__annotations__["sh"] = shared.storage
    if combine.storage is not None:
        FusedLds.__annotations__["cb"] = combine.storage
    FusedLds = fx.union(FusedLds)

    # fmt: off
    @flyc.kernel(name=f"mega_moe_r{rank}", known_block_size=[512, 1, 1])
    def fused(
        out: fx.Tensor, window: fx.Tensor, w: fx.Tensor, scale_w: fx.Tensor,
        out_scale: fx.Tensor, rowmap: fx.Tensor, nvm: fx.Int32,
        arg_dev_comm: fx.Int64, arg_win: fx.Int64, arg_sig_base: fx.Int64, arg_expected: fx.Int64,
        arg_win_handle: fx.Int64, arg_cnt: fx.Int64, arg_hist: fx.Int64, arg_cursor: fx.Int64, arg_lbar: fx.Int64,
        arg_srcmap: fx.Int64, arg_wts: fx.Int64, arg_eids: fx.Int64, arg_nv: fx.Int64,
        arg_ete: fx.Int64, arg_sched: fx.Int64, p_ids: fx.Int64, p_x: fx.Int64, p_rowpos: fx.Int64, p_hist: fx.Int64,
        p_cursor: fx.Int64, p_bar: fx.Int64, p_wts: fx.Int64, p_done: fx.Int64, p_qdone: fx.Int64, p_tokens: fx.Int32,
        g2_B_T: fx.Tensor, g2_B_scale: fx.Tensor, g2_p2p: fx.Int64,
        g2_tab: fx.Int64, arg_hbar: fx.Int64, g2_out: fx.Int64, sh_w1: fx.Int64, sh_s1: fx.Int64,
        sh_w2: fx.Int64, sh_s2: fx.Int64, sh_x: fx.Int64, sh_out: fx.Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        rec = None
        if const_expr(record is not None):
            # the caller's tag rides on the token count
            rec = (record, P.realtime(), p_tokens >> fx.Int32(16))
            p_tokens = p_tokens & fx.Int32(0xFFFF)
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(FusedLds)
        row_tables = alloc.allocate(g2.row_tables)
        call = SimpleNamespace(x=p_x, tokens=p_tokens, out=g2_out, w=(sh_w1, sh_s1, sh_w2, sh_s2), sh_x=sh_x,
                               sh_out=sh_out)
        if const_expr(shared is not None):
            if tid == fx.Int32(0):
                shared.entry(bid, call)
        front = None
        if const_expr(shared is not None and shared.front is not None):
            front = lambda b_: shared.front(lds.sh.peek(), b_)  # noqa: E731
        g1.phase(lds=lds.s1.peek(), out=out, window=window, w=w, scale_w=scale_w,
                 out_scale=out_scale, rowmap=rowmap, nvm=nvm,
                 arg_dev_comm=arg_dev_comm, arg_win=arg_win, arg_sig_base=arg_sig_base, arg_expected=arg_expected,
                 arg_win_handle=arg_win_handle, arg_cnt=arg_cnt, arg_hist=arg_hist, arg_cursor=arg_cursor,
                 arg_lbar=arg_lbar, arg_srcmap=arg_srcmap, arg_wts=arg_wts, arg_eids=arg_eids,
                 arg_nv=arg_nv, arg_ete=arg_ete, arg_sched=arg_sched, p_ids=p_ids, p_x=p_x, p_rowpos=p_rowpos,
                 p_hist=p_hist, p_cursor=p_cursor, p_bar=p_bar, p_wts=p_wts, p_done=p_done, p_qdone=p_qdone,
                 p_tokens=p_tokens, front=front, record=rec)
        fx.barrier()  # this workgroup's own LDS only: GEMM2 items wait for their row tiles
        tab = ptr_buf_tensor(g2_tab, fx.Int64)

        def tv(name):
            """A uniform scalar of the table, loaded where its phase starts."""
            return uniform_i64(tab[fx.Int32(G2_TAB.index(name))])

        # this call's output buffer and token count, for the combine
        if (tid == fx.Int32(0)) & (bid == fx.Int32(0)):
            tab[fx.Int32(G2_TAB.index("c_out"))] = fx.Int64(g2_out) & fx.Int64((1 << 48) - 1)
            # masked: tokens == 1 << 15 sets bit 63, and >> is an arithmetic shift
            tab[fx.Int32(G2_TAB.index("c_tokens"))] = (fx.Int64(g2_out) >> fx.Int64(48)) & fx.Int64(0xFFFF)
        if const_expr(shared is not None and shared.stash is not None):
            # here, where g2_out is loaded anyway: the shared weights are dead before GEMM2
            if tid == fx.Int32(0):
                shared.stash(bid, call)
        if const_expr(shared is not None and shared.middle is not None):
            if bid != fx.Int32(0):
                shared.middle(lds.sh.peek(), bid)
        g2.phase(lds=lds.s2.peek(), rows=row_tables.peek(), A=out, B_T=g2_B_T, A_scale=out_scale, B_scale=g2_B_scale,
                 p2p=g2_p2p, tile_end=tv("tile_end"), srcmap=tv("srcmap"), weights=tv("weights"),
                 num_valid=tv("num_valid"), counts=tv("counts"), send_base=tv("send_base"), dev_comm=tv("dev_comm"),
                 win=tv("win"), cdone=tv("cdone"), stats=tv("stats"))
        if const_expr(shared is not None):
            if bid != fx.Int32(0):
                shared.run(lds.sh.peek(), bid)
        tree_barrier(fx.Int64(arg_hbar), fx.Int32(num_cu), tid, bid, release=True, acquire=True)
        # every user of the counters is past the barrier: zero them for the next call (plain stores, written back by the
        # launch's end)
        li = fx.Int32(bid) * fx.Int32(512) + fx.Int32(tid)
        if li < fx.Int32(words):
            global_typed_ptr(fx.Int64(state), T.i32)[li] = fx.Int32(0)
        if const_expr(shared is not None):
            if li < fx.Int32(shared.words):
                global_typed_ptr(fx.Int64(shared.state), T.i32)[li] = fx.Int32(0)
        vtid = fx.Int32(tid) % fx.Int32(COMB_BLOCK)
        vbid = fx.Int32(bid) * fx.Int32(512 // COMB_BLOCK) + fx.Int32(tid) // fx.Int32(COMB_BLOCK)
        combine.phase(lds=None if combine.storage is None else lds.cb.peek(), tid=vtid, bid=vbid, dev_comm=tv("dev_comm"),
                      win=tv("win"), arg_inv=tv("c_inv"), arg_out=tv("c_out"), arg_comb_inp=tv("c_comb_inp"),
                      arg_fin=tv("c_fin"), i32_tokens=fx.Int32(tv("c_tokens")))
        if const_expr(record is not None):
            if bid % fx.Int32(8) == fx.Int32(0):
                fx.barrier()
                if tid == fx.Int32(0):
                    CR.over(fx.Int64(record[0]), record[1], (bid // fx.Int32(8)) & fx.Int32(127))

    @flyc.jit
    def launch(
        out: fx.Tensor, window: fx.Tensor, w: fx.Tensor, scale_w: fx.Tensor,
        out_scale: fx.Tensor, rowmap: fx.Tensor, nvm: fx.Int32,
        arg_dev_comm: fx.Int64, arg_win: fx.Int64, arg_sig_base: fx.Int64, arg_expected: fx.Int64,
        arg_win_handle: fx.Int64, arg_cnt: fx.Int64, arg_hist: fx.Int64, arg_cursor: fx.Int64, arg_lbar: fx.Int64,
        arg_srcmap: fx.Int64, arg_wts: fx.Int64, arg_eids: fx.Int64, arg_nv: fx.Int64,
        arg_ete: fx.Int64, arg_sched: fx.Int64, p_ids: fx.Int64, p_x: fx.Int64, p_rowpos: fx.Int64, p_hist: fx.Int64,
        p_cursor: fx.Int64, p_bar: fx.Int64, p_wts: fx.Int64, p_done: fx.Int64, p_qdone: fx.Int64, p_tokens: fx.Int32,
        g2_B_T: fx.Tensor, g2_B_scale: fx.Tensor, g2_p2p: fx.Int64,
        g2_tab: fx.Int64, arg_hbar: fx.Int64, g2_out: fx.Int64, sh_w1: fx.Int64, sh_s1: fx.Int64,
        sh_w2: fx.Int64, sh_s2: fx.Int64, sh_x: fx.Int64, sh_out: fx.Int64, stream: fx.Stream,
    ):
        fused(out, window, w, scale_w, out_scale, rowmap, nvm, arg_dev_comm,
              arg_win, arg_sig_base, arg_expected, arg_win_handle, arg_cnt, arg_hist, arg_cursor, arg_lbar,
              arg_srcmap, arg_wts, arg_eids, arg_nv, arg_ete, arg_sched, p_ids, p_x, p_rowpos, p_hist,
              p_cursor, p_bar, p_wts, p_done, p_qdone, p_tokens, g2_B_T, g2_B_scale, g2_p2p, g2_tab,
              arg_hbar, g2_out, sh_w1, sh_s1, sh_w2, sh_s2, sh_x, sh_out,
              value_attrs={"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "512,512"},
              ).launch(grid=(num_cu, 1, 1), block=(512, 1, 1), stream=stream)
    # fmt: on

    # LLVM's SLP vectorizer off: it repacks the epilogues' values across lanes
    return set_slp_vectorize_once_used(launch, False)
