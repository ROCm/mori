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
"""The MegaMoE layer in ONE launch: stage1, GEMM2 and the combine as phases of one persistent kernel.

One grid (one 512-thread workgroup per CU; workgroup 0 is the comm workgroup in every phase) runs:

  1. the stage1 phase: the body of ``gemm1``'s kernel (prepare + device-side arm + unified layout + the
     ready-first GEMM1 tiles; workgroup 0 puts the dispatch chunks and runs the tile scheduler). Each GEMM1 tile
     publishes its GEMM2 row tile when it is in memory (lever 2, ``lever2``);
  2. the GEMM2 phase: the body of ``gemm2``'s kernel (plan-free on the layout's counts), entered by each
     workgroup as soon as its GEMM1 tiles are done: items are taken by ticket, row tiles in row order, each
     after its row tile is published (no grid barrier between the phases). Workgroup 0 pushes the inv entries and
     puts the finished rows back in packets of one size;
  3. handoff B: one grid barrier (release + acquire: GEMM2's own rows and inv entries were written by other
     workgroups), then the lever-2 state is zeroed for the next call;
  4. the combine phase: example 11's combine body, its 512 blocks of 256 threads as two virtual blocks per
     workgroup (``fx.thread_idx.x`` / ``fx.block_idx.x`` read the virtual ids while its body is traced).

LDS: one ``fx.union`` of the stage1 struct and GEMM2's struct minus its epilogue's per-row tables
(out_row / src / weight), which are their own LDS globals. FlyDSL allocates a union as ONE LDS global; LLVM's
module-LDS lowering adds alias scopes only when a kernel has more than one LDS variable, and without them every
LDS read of GEMM2's K loop waits for all LDS-DMA loads in flight. With the tables as separate globals the kernel
has several LDS variables (scopes on) and the epilogue's table reads are known not to alias its staging stores.
Every workgroup passes a workgroup barrier between the phases, so no LDS byte is live in two phases.

Arguments: the stage1 phase's are kernel arguments; GEMM2's scalars and the combine's are one int64 table
(``G2_TAB``) read after the stage1 phase / after handoff B, so their live ranges start in their own phase. The table
is fixed per instance except ``c_out`` and ``c_tokens``: the call passes them in one kernel argument, ``g2_out`` =
``out | tokens << 48``, and workgroup 0 writes them into the table after the stage1 phase; the combine reads them
after handoff B (release / acquire). So every call can use its own output buffer and token count, in a CUDA graph too.
The kernel is SGPR-bound: the stamps pointer is in the table and ``g2_out`` takes its argument slot, and nothing the
stage1 phase does not use is touched before it ends (a value used there stays live across GEMM1: more spills).

``stage1_only`` (measurement build, for per-phase L2 / SQ counters): the stage1 phase, handoff B and the
lever-2 reset only -- no GEMM2, no combine (the layer's output is not produced).

``skip_handoff_b`` (must-fail control): no grid barrier before the combine. ``land`` (trace builds): before
the combine, its wait for the peers' data is done first and stamped, and the combine's end is stamped.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from ._vendor.kernels_common import set_slp_vectorize_once_used
from ._vendor.mxfp4_gemm_common import global_typed_ptr
from ._vendor.tensor_shim import ptr_buf_tensor

from flydsl.expr import rocdl
from flydsl.expr.typing import T

from .dispatch import BAR_GROUP, BAR_STRIDE, memrealtime, tree_barrier
from .stage2 import RET_QUEUES

#: the int64 table GEMM2 and the combine read their scalars from (``g2_tab``), in this order
G2_TAB = (
    "c_m",
    "tile_end",
    "stids",
    "sweights",
    "trb",
    "num_valid",
    "out_row",
    "send_base",
    "dev_comm",
    "win",
    "cdone",
    "tile_base",
    "cursor",
    "idx_send",
    "c_win",
    "c_inv",
    "c_out",
    "c_comb_inp",
    "c_fin",
    "c_dev_comm",
    "c_nblocks",
    "c_tokens",
    "stamp",
)

#: stamps per workgroup (int64): stage1 phase end, GEMM2 phase start, GEMM2 phase end, handoff B passed; a ``land``
#: build (trace) has STAMP_W_LAND: [4] the peers' data has landed, [5] combine end, [6] shared phase end
STAMP_W, STAMP_W_LAND = 4, 8

#: GEMM2's epilogue tables that get their own LDS globals
SIDE_FIELDS = ("E_orow", "E_src", "E_wts")


def _st_i32(addr_i64, idx, v):
    global_typed_ptr(addr_i64, T.i32)[idx] = fx.Int32(v)


class _PhaseLds:
    """Stands in for ``fx.SharedAllocator`` while a phase body is traced: ``allocate(T).peek()`` peeks the phase's
    Storage (a union member, or GEMM2's merged view)."""

    view = None

    def __init__(self, *args, **kwargs):
        pass

    def allocate(self, *args, **kwargs):
        return self

    def peek(self):
        return _PhaseLds.view.peek()


class _Merged:
    """A peeked GEMM2 struct whose ``SIDE_FIELDS`` come from their own LDS globals."""

    def __init__(self, main, side, names):
        self._main, self._side, self._names = main, side, names

    def __getattr__(self, name):
        if name in object.__getattribute__(self, "_names"):
            return getattr(object.__getattribute__(self, "_side"), name)
        return getattr(object.__getattribute__(self, "_main"), name)


class _MergedStorage:
    def __init__(self, main, side, names):
        self.main, self.side, self.names = main, side, names

    def peek(self):
        return _Merged(self.main.peek(), self.side.peek(), self.names)


class _Idx:
    def __init__(self, x):
        self.x = x


def _phase(kfn, view, **kwargs):
    """Trace the body of kernel function ``kfn`` into the kernel being built, with ``view`` as its LDS."""
    real = fx.SharedAllocator
    fx.SharedAllocator, _PhaseLds.view = _PhaseLds, view
    try:
        kfn._func(**kwargs)
    finally:
        fx.SharedAllocator = real


def _phase_remap(kfn, vtid, vbid, view=None, **kwargs):
    """Trace a phase body written for a smaller block, with ``fx.thread_idx.x`` / ``fx.block_idx.x`` remapped (and
    ``view`` as its LDS, if given)."""
    real_t, real_b, real_a = fx.thread_idx, fx.block_idx, fx.SharedAllocator
    fx.thread_idx, fx.block_idx = _Idx(vtid), _Idx(vbid)
    if view is not None:
        fx.SharedAllocator, _PhaseLds.view = _PhaseLds, view
    try:
        kfn._func(**kwargs)
    finally:
        fx.thread_idx, fx.block_idx, fx.SharedAllocator = real_t, real_b, real_a


def kernel_of(launch):
    """The ``@flyc.kernel`` function a ``@flyc.jit`` launcher calls (from its closure), e.g. example 11's combine."""
    from flydsl.compiler.kernel_function import KernelFunction

    fn = getattr(launch, "func", launch)
    for cell in fn.__closure__ or ():
        if isinstance(cell.cell_contents, KernelFunction):
            return cell.cell_contents
    raise ValueError("no kernel function in the launcher's closure")


def hbar_b_off(num_cu):
    """Byte offset of handoff B's counters in the barrier buffer: past one ``tree_barrier`` region of ``num_cu``
    workgroups (one counter line per group, then the top counter's)."""
    return ((num_cu + BAR_GROUP - 1) // BAR_GROUP + 1) * BAR_STRIDE * 4


def hbar_words(num_cu):
    """int32 words of the grid barrier's counters (``tree_barrier``'s, launch-numbered); handoff B's start at
    byte ``hbar_b_off(num_cu)``."""
    return 2 * hbar_b_off(num_cu) // 4


def compile_fused(
    g1,
    g2,
    combine,
    *,
    num_cu,
    l2,
    rank=None,
    skip_handoff_b=False,
    comb_block=256,
    land=None,
    stage1_only=False,
    end_stamp=False,
    fx_tag="",
    shared=None,
    comb_lds=None,
):
    """``g1`` / ``g2``: ``gemm1.BUILT[...]`` / ``gemm2.BUILT[...]`` of the lever-2 phase builds;
    ``combine``: the combine's kernel function (``kernel_of(MegaMoeOp._combine)``); ``l2`` = dict(state=,
    words=): the lever-2 state (``lever2``), zeroed after handoff B. ``land`` = dict(off_flags=, off_counter=,
    end_word=, npes=, rank=) of the combine's window layout: the trace build's landing stamps.
    ``shared``: ``shared_big.make_shared_phase``'s phase (the shared expert, after the GEMM2 phase, into the call's
    output, or a ``plane`` one's rows ``sh_x`` -> ``sh_out``; ``sh_w1`` .. ``sh_s2``: the call's shared weights, 0
    without), or None. ``comb_lds``: the combine's LDS
    struct (``stage2.COMB_LDS``), or None.
    """
    assert 512 % comb_block == 0
    COMB_KEY = 1 + int(bool(skip_handoff_b))
    if num_cu > 256:
        raise ValueError(
            f"num_cu={num_cu}: the fused kernel supports at most 256 workgroups"
        )
    HB_OFF = hbar_b_off(num_cu)  # a scalar of the JIT key: handoff B's counters
    S1_ONLY = int(bool(stage1_only))
    assert not (S1_ONLY and land), "stage1_only has no landing / combine stamps"
    # scalars (in the JIT key), not a tuple
    LAND_ON = int(land is not None)
    LAND_END = tuple(int(v) for v in land["end_word"]) if land else (0, 0)
    LAND_FLAGS, LAND_CNT, LAND_NPES, LAND_RANK = (
        (
            int(land["off_flags"]),
            int(land["off_counter"]),
            int(land["npes"]),
            int(land["rank"]),
        )
        if land
        else (0,) * 4
    )
    # trace: a copy of this call's inv entries (the combine resets them to -1 as it reads them), topk per token
    INV_SNAP, LAND_TOPK = (
        (int(land.get("inv_snap", 0)), int(land.get("topk", 0))) if land else (0, 0)
    )
    END_ON = int(
        bool(end_stamp)
    )  # trace builds: [5] = combine end, without the landing wait
    FX_TAG = str(fx_tag)  # fx_bits: the phases' switches, in the name and the JIT key
    SH_ON = int(shared is not None)
    # the shared phase's addresses and shape, in the JIT key
    SH_KEY = str(shared.key) if SH_ON else ""
    # the phase's rows, x and output are the caller's (sh_x | rows << 48, sh_out), not the call's
    SH_PLANE = bool(SH_ON and shared.plane)
    SH_STATE, SH_WORDS = (int(shared.state), int(shared.words)) if SH_ON else (0, 0)
    # the GEMM2 body is part of this kernel: its build (name, with the version of its helpers) in the name and key
    G2_NAME, G2V = str(g2["name"]), int(g2["ver"])
    SW = STAMP_W_LAND if (LAND_ON or END_ON) else STAMP_W
    k1, k2 = g1["kernel"], g2["kernel"]
    assert g1["threads"] == 512 and g1["num_cu"] == num_cu and g2["grid"] == num_cu
    WPE = int(g2["waves_per_eu"])
    L2_STATE, L2_WORDS = int(l2["state"]), int(l2["words"])
    assert L2_STATE and L2_WORDS <= 512 * num_cu

    G2S = g2["storage"]
    ann = dict(getattr(G2S, "__annotations__", {}) or {})
    if not ann:
        ann = {f.name: f.type_spec for f in G2S.__dsl_field_defs__}
    side_names = tuple(k for k in SIDE_FIELDS if k in ann)

    class G2Main:
        pass

    G2Main.__annotations__ = {k: v for k, v in ann.items() if k not in side_names}
    G2Main = fx.struct(G2Main)

    class G2Side:
        pass

    G2Side.__annotations__ = {k: ann[k] for k in side_names}
    G2Side = fx.struct(G2Side)

    class FusedLds:
        pass

    FusedLds.__annotations__ = {"s1": g1["storage"], "s2": G2Main}
    if SH_ON:
        FusedLds.__annotations__["sh"] = shared.storage
    CB_ON = int(comb_lds is not None)
    if CB_ON:
        FusedLds.__annotations__["cb"] = comb_lds
    FusedLds = fx.union(FusedLds)

    # fmt: off
    @flyc.kernel(name=f"mega_moe_fused_c{num_cu}_g2v{G2V}" + ("_nohandoffb" if skip_handoff_b else "") + ("_land" if land else "")
                      + ("_s1only" if S1_ONLY else "") + ("_es" if END_ON else "") + FX_TAG
                      + (f"_sh{shared.ver}" if SH_ON else "")
                      + ("" if rank is None else f"_r{rank}"),  # one dump per rank
                 known_block_size=[512, 1, 1])
    def fused(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_w: fx.Tensor, tile_row_base: fx.Tensor,
        tile_input_base: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor,
        out_scale: fx.Tensor, rowmap: fx.Tensor, nvm: fx.Int32, arg_dev_comm: fx.Int64,
        arg_win: fx.Int64, arg_sig_base: fx.Int64, arg_expected: fx.Int64, arg_win_handle: fx.Int64,
        arg_cnt: fx.Int64, arg_trace: fx.Int64,
        arg_hist: fx.Int64, arg_cursor: fx.Int64, arg_lbar: fx.Int64, arg_srcmap: fx.Int64,
        arg_wts: fx.Int64, arg_eids: fx.Int64, arg_trb: fx.Int64, arg_tib: fx.Int64,
        arg_nv: fx.Int64, arg_met: fx.Int64, arg_ete: fx.Int64, arg_sched: fx.Int64,
        p_ids: fx.Int64, p_x: fx.Int64, p_row_tok: fx.Int64, p_rowpos: fx.Int64, p_cum: fx.Int64,
        p_hist: fx.Int64, p_cursor: fx.Int64, p_bar: fx.Int64, p_wts: fx.Int64,
        p_trace: fx.Int64, p_done: fx.Int64, p_qdone: fx.Int64, p_tokens: fx.Int32,
        g2_A: fx.Tensor, g2_B_T: fx.Tensor, g2_A_scale: fx.Tensor, g2_B_scale: fx.Tensor, g2_p2p: fx.Int64,
        g2_tab: fx.Int64, arg_hbar: fx.Int64, g2_out: fx.Int64, sh_w1: fx.Int64, sh_s1: fx.Int64,
        sh_w2: fx.Int64, sh_s2: fx.Int64, sh_x: fx.Int64, sh_out: fx.Int64,
    ):
    # fmt: on
        _ = COMB_KEY
        _ = SH_KEY
        _ = S1_ONLY
        _ = END_ON
        _ = FX_TAG
        _ = G2_NAME
        _ = L2_WORDS
        _ = CB_ON
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc_ = fx.SharedAllocator()
        lu_ = alloc_.allocate(FusedLds)
        s1v = lu_.s1
        s2v = _MergedStorage(lu_.s2, alloc_.allocate(G2Side), side_names)
        if const_expr(SH_ON):
            # the shared phase's per-call scalars, read back after GEMM2 (no argument live through the phases)
            if tid == fx.Int32(0):
                if const_expr(SH_PLANE):
                    shared.enter(bid, sh_x, sh_out, sh_w1, sh_s1, sh_w2, sh_s2)
                else:
                    shared.entry(bid, p_x, p_tokens)
        if const_expr(SH_ON and getattr(shared, "front", None) is not None):
            # the shared phase's front units: a worker between its layout and its first GEMM1 tile
            from . import gemm1 as _g1m

            _g1m.FRONT_HOOK[0] = lambda b_: shared.front(lu_.sh.peek(), b_)
        _phase(k1, s1v, out=out, x=x, w=w, scale_w=scale_w, tile_row_base=tile_row_base,
               tile_input_base=tile_input_base, expert_ids=expert_ids, num_valid_ids=num_valid_ids,
               out_scale=out_scale, rowmap=rowmap, nvm=nvm, arg_dev_comm=arg_dev_comm, arg_win=arg_win,
               arg_sig_base=arg_sig_base, arg_expected=arg_expected, arg_win_handle=arg_win_handle,
               arg_cnt=arg_cnt, arg_trace=arg_trace, arg_hist=arg_hist, arg_cursor=arg_cursor,
               arg_lbar=arg_lbar, arg_srcmap=arg_srcmap, arg_wts=arg_wts, arg_eids=arg_eids, arg_trb=arg_trb,
               arg_tib=arg_tib, arg_nv=arg_nv, arg_met=arg_met, arg_ete=arg_ete, arg_sched=arg_sched,
               p_ids=p_ids, p_x=p_x, p_row_tok=p_row_tok, p_rowpos=p_rowpos, p_cum=p_cum, p_hist=p_hist,
               p_cursor=p_cursor, p_bar=p_bar, p_wts=p_wts, p_trace=p_trace, p_done=p_done, p_qdone=p_qdone,
               p_tokens=p_tokens)
        # stage1 -> GEMM2: this workgroup's own LDS only (GEMM2 items wait for their row tiles, lever 2)
        t_in = memrealtime()
        fx.barrier()
        t_out = memrealtime()
        tab = ptr_buf_tensor(g2_tab, fx.Int64)

        def tv(name):  # a uniform scalar of the table, loaded where its phase starts, not at the kernel entry
            v = fx.Int64(tab[fx.Int32(G2_TAB.index(name))])
            lo = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v & fx.Int64(0xFFFFFFFF))))
            hi = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v >> fx.Int64(32))))
            return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))

        st = ptr_buf_tensor(tv("stamp"), fx.Int64)
        if tid == fx.Int32(0):
            st[bid * fx.Int32(SW)] = t_in
            st[bid * fx.Int32(SW) + fx.Int32(1)] = t_out
        # this call's output buffer and token count, for the combine after handoff B
        if (tid == fx.Int32(0)) & (bid == fx.Int32(0)):
            tab[fx.Int32(G2_TAB.index("c_out"))] = fx.Int64(g2_out) & fx.Int64((1 << 48) - 1)
            # masked: tokens == 1 << 15 sets bit 63, and >> is an arithmetic shift
            tab[fx.Int32(G2_TAB.index("c_tokens"))] = (fx.Int64(g2_out) >> fx.Int64(48)) & fx.Int64(0xFFFF)
        if const_expr(SH_ON and not SH_PLANE):
            # here, where g2_out is loaded anyway: the shared weights are dead before GEMM2
            if tid == fx.Int32(0):
                shared.stash(bid, fx.Int64(g2_out) & fx.Int64((1 << 48) - 1), (sh_w1, sh_s1, sh_w2, sh_s2))

        if const_expr(SH_ON and getattr(shared, "middle", None) is not None):
            # the shared phase's middle units: a worker between its GEMM1 and GEMM2 phases (LDS: neither's)
            if bid != fx.Int32(0):
                shared.middle(lu_.sh.peek(), bid)
        if const_expr(not S1_ONLY):
            _phase(k2, s2v, A=g2_A, B_T=g2_B_T, A_scale=g2_A_scale, B_scale=g2_B_scale, p2p=g2_p2p,
                   c_m=fx.Int32(tv("c_m")), tile_end=tv("tile_end"), stids=tv("stids"), sweights=tv("sweights"),
                   trb=tv("trb"), num_valid=tv("num_valid"), out_row=tv("out_row"), send_base=tv("send_base"),
                   dev_comm=tv("dev_comm"), win=tv("win"), cdone=tv("cdone"), tile_base=tv("tile_base"),
                   cursor=tv("cursor"), idx_send=tv("idx_send"))
        t_g2 = memrealtime()
        if tid == fx.Int32(0):
            st[bid * fx.Int32(SW) + fx.Int32(2)] = t_g2
        if const_expr(SH_ON):
            # the shared expert: workgroups 1.. by ticket, before handoff B (the combine reads its rows)
            if bid != fx.Int32(0):
                shared.run(lu_.sh.peek(), bid)
            if const_expr(SW == STAMP_W_LAND):
                t_sh = memrealtime()
                if tid == fx.Int32(0):
                    st[bid * fx.Int32(SW) + fx.Int32(6)] = t_sh
        # handoff B: GEMM2's rows and inv entries of every workgroup, then the combine (two blocks per WG)
        if const_expr(not skip_handoff_b):
            tree_barrier(fx.Int64(arg_hbar) + fx.Int64(HB_OFF), fx.Int32(num_cu), tid, bid, release=True,
                         acquire=True)
        else:
            fx.barrier()
        t_b = memrealtime()
        if tid == fx.Int32(0):
            st[bid * fx.Int32(SW) + fx.Int32(3)] = t_b
        # every producer and consumer of lever 2 is past handoff B; the next call starts from zeros (plain stores,
        # written back by the launch's end)
        li_ = fx.Int32(bid) * fx.Int32(512) + fx.Int32(tid)
        if li_ < fx.Int32(L2_WORDS):
            _st_i32(fx.Int64(L2_STATE), li_, fx.Int32(0))
        if const_expr(SH_ON):
            if li_ < fx.Int32(SH_WORDS):
                _st_i32(fx.Int64(SH_STATE), li_, fx.Int32(0))
        vtid = fx.Int32(tid) % fx.Int32(comb_block)
        vbid = fx.Int32(bid) * fx.Int32(512 // comb_block) + fx.Int32(tid) // fx.Int32(comb_block)
        if const_expr(LAND_ON):
            # trace: the combine's first wait (the peers' flags and completion packets of this call), done here
            # without its acquire and stamped; the combine's own wait then passes at once
            import mori.cco.device.flydsl as cco
            from ._vendor import comm_ops

            w_ = cco.Window(tv("c_win"))
            if (tid < fx.Int32(LAND_NPES)) & (tid != fx.Int32(LAND_RANK)):
                ph_ = fx.Int32(global_typed_ptr(fx.Int64(w_.lsa_ptr(LAND_RANK, LAND_CNT)), T.i32)[fx.Int32(0)])
                ph_ = ph_ + fx.Int32(1)
                comm_ops.spin_until_ge_i32_system(
                    fx.Int64(w_.lsa_ptr(LAND_RANK, LAND_FLAGS)) + fx.Int64(tid) * fx.Int64(4), ph_)
                for q_ in range_constexpr(RET_QUEUES):
                    comm_ops.spin_until_ge_i32_system(
                        fx.Int64(w_.lsa_ptr(LAND_RANK, LAND_END[0]))
                        + fx.Int64(fx.Int32(tid) + fx.Int32(q_ * LAND_NPES)) * fx.Int64(LAND_END[1]), ph_)
            fx.barrier()
            t_l = memrealtime()
            if tid == fx.Int32(0):
                st[bid * fx.Int32(SW) + fx.Int32(4)] = t_l
            if const_expr(INV_SNAP):
                # every inv entry of the call is in (the peers' flags and signals came after them); each virtual
                # combine block copies the slots it is about to read (tokens vb, vb + nblocks, ...), so no other
                # block's reset can come first
                ivb = fx.Int32(bid) * fx.Int32(512 // comb_block) + fx.Int32(tid) // fx.Int32(comb_block)
                nbk = fx.Int32(tv("c_nblocks"))
                ntk = fx.Int32(tv("c_tokens"))
                inv_g = fx.Int64(tv("c_inv"))
                n_mine = (ntk - ivb + nbk - fx.Int32(1)) // nbk
                for j in range(fx.Int32(tid) % fx.Int32(comb_block), n_mine * fx.Int32(LAND_TOPK),
                               fx.Int32(comb_block)):
                    j_ = fx.Int32(j)
                    slot = (ivb + (j_ // fx.Int32(LAND_TOPK)) * nbk) * fx.Int32(LAND_TOPK) + j_ % fx.Int32(LAND_TOPK)
                    _st_i32(fx.Int64(INV_SNAP), slot, global_typed_ptr(inv_g, T.i32)[slot])
        if const_expr(not S1_ONLY):
            # the combine's LDS: a union member, dead phases' LDS after handoff B
            _phase_remap(combine, vtid, vbid, view=lu_.cb if CB_ON else None, win=tv("c_win"),
                         arg_inv=tv("c_inv"), arg_out=tv("c_out"), arg_comb_inp=tv("c_comb_inp"),
                         arg_fin=tv("c_fin"), arg_dev_comm=tv("c_dev_comm"),
                         i32_nblocks=fx.Int32(tv("c_nblocks")), i32_tokens=fx.Int32(tv("c_tokens")))
        if const_expr(LAND_ON or END_ON):
            fx.barrier()
            t_c = memrealtime()
            if tid == fx.Int32(0):
                st[bid * fx.Int32(SW) + fx.Int32(5)] = t_c

    # fmt: off
    @flyc.jit
    def launch(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_w: fx.Tensor, tile_row_base: fx.Tensor,
        tile_input_base: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor,
        out_scale: fx.Tensor, rowmap: fx.Tensor, nvm: fx.Int32, arg_dev_comm: fx.Int64,
        arg_win: fx.Int64, arg_sig_base: fx.Int64, arg_expected: fx.Int64, arg_win_handle: fx.Int64,
        arg_cnt: fx.Int64, arg_trace: fx.Int64,
        arg_hist: fx.Int64, arg_cursor: fx.Int64, arg_lbar: fx.Int64, arg_srcmap: fx.Int64,
        arg_wts: fx.Int64, arg_eids: fx.Int64, arg_trb: fx.Int64, arg_tib: fx.Int64,
        arg_nv: fx.Int64, arg_met: fx.Int64, arg_ete: fx.Int64, arg_sched: fx.Int64,
        p_ids: fx.Int64, p_x: fx.Int64, p_row_tok: fx.Int64, p_rowpos: fx.Int64, p_cum: fx.Int64,
        p_hist: fx.Int64, p_cursor: fx.Int64, p_bar: fx.Int64, p_wts: fx.Int64,
        p_trace: fx.Int64, p_done: fx.Int64, p_qdone: fx.Int64, p_tokens: fx.Int32,
        g2_A: fx.Tensor, g2_B_T: fx.Tensor, g2_A_scale: fx.Tensor, g2_B_scale: fx.Tensor, g2_p2p: fx.Int64,
        g2_tab: fx.Int64, arg_hbar: fx.Int64, g2_out: fx.Int64, sh_w1: fx.Int64, sh_s1: fx.Int64,
        sh_w2: fx.Int64, sh_s2: fx.Int64, sh_x: fx.Int64, sh_out: fx.Int64, stream: fx.Stream,
    ):
    # fmt: on
        fused(out, x, w, scale_w, tile_row_base, tile_input_base, expert_ids, num_valid_ids, out_scale, rowmap,
              nvm, arg_dev_comm, arg_win, arg_sig_base, arg_expected, arg_win_handle, arg_cnt, arg_trace,
              arg_hist, arg_cursor, arg_lbar, arg_srcmap, arg_wts, arg_eids, arg_trb, arg_tib, arg_nv, arg_met,
              arg_ete, arg_sched, p_ids, p_x, p_row_tok, p_rowpos, p_cum, p_hist, p_cursor, p_bar, p_wts,
              p_trace, p_done, p_qdone, p_tokens, g2_A, g2_B_T, g2_A_scale, g2_B_scale, g2_p2p, g2_tab,
              arg_hbar, g2_out, sh_w1, sh_s1, sh_w2, sh_s2, sh_x, sh_out,
              value_attrs={"rocdl.waves_per_eu": WPE, "rocdl.flat_work_group_size": "512,512"},
              ).launch(grid=(num_cu, 1, 1), block=(512, 1, 1), stream=stream)

    # LLVM's SLP vectorizer off, as example 11 builds GEMM2 (one setting per kernel)
    return set_slp_vectorize_once_used(launch, False)
