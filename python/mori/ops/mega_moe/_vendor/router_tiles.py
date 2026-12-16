"""The MoE router inside a resident kernel (DeepSeek-V4.1: 384 experts, top-6, sqrtsoftplus gate), as code a wave
runs. Two pieces, with the fp32 split-K partials between them in memory:

* ``router_gemv_wave``: one wave computes the logits' partial sums of 16 experts over one K split, for every
  token, with ``v_mfma_f32_16x16x32_bf16`` (the operand layout and the call are aiter 2feca99's
  ``kernels/mega_moe_tp/chain_router.py``).
* ``router_gate_wave``: one wave a token: logit = the sum of its partials in split order, then aiter 2feca99's
  ``kernels/topk/sqrtsoftplus_topk.py`` selection (``topk_gating_kernel_opt``'s arithmetic: hardware exp2 / log /
  sqrt, FP32 denormals flushed, lowest-lane tie break, renorm in selection order) on that fp32 logit.

``compile_router_test``: both in one standalone launch, the gate workgroups waiting for the GEMV workgroups, as
the fused kernel runs them.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import comm_ops
from .shared_tiles import _FP32_DENORM_KEPT, _set_fp32_denormals, invalidate_l1
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

WAVE = 64
WT_CM = 1 | 16   # sc0 | sc1: written through to memory
ROUTER_VER = 4
# sort_network_desc<6> of aiter's topk_gating_kernels.cuh
_SORT6 = ((0, 1), (2, 3), (4, 5), (0, 2), (1, 4), (3, 5),
          (0, 1), (2, 3), (4, 5), (1, 2), (3, 4), (2, 3))  # fmt: skip
_FLT_MAX = 3.4028234663852886e38


def router_units(experts, split_k):
    """GEMV waves of a call: one per (expert block of 16, K split), whatever the token count."""
    return experts // 16 * split_k


def router_unit(u, experts, split_k):
    """Device expressions for GEMV wave ``u``: (it is one, expert block, split). (Plain Python.)"""
    nb = u // fx.Int32(split_k)
    return (u >= fx.Int32(0)) & (u < fx.Int32(router_units(experts, split_k))), nb, u - nb * fx.Int32(split_k)


def router_gw(experts, split_k, wpw=8):
    """The workgroups the GEMV waves fill, ``wpw`` of them in each."""
    return -(-router_units(experts, split_k) // wpw)


def router_partial_words(max_rows, experts, split_k):
    """fp32 words of the partials ``[rows rounded up to 16, split_k, experts]``."""
    return -(-max_rows // 16) * 16 * split_k * experts


def router_lds_bytes(experts):
    """LDS bytes the gate uses in a workgroup: the raw scores of a row, per wave."""
    return 8 * experts * 4


def _mfma_bf16(atom, a, b, acc):
    """v_mfma_f32_16x16x32_bf16 of two 8-bf16 operands (4 dwords each) into ``acc`` (4 fp32 per lane): the new
    accumulator. (The form of ``gemm_ar``'s ``MfmaBf16``: a fragment per step, rebuilt from the last value --
    two ``fx.gemm`` calls on one accumulator fragment do not accumulate.)"""
    af = fx.make_rmem_tensor(4, fx.Int32)
    af.store(Vec(a))
    bf = fx.make_rmem_tensor(4, fx.Int32)
    bf.store(Vec(b))
    cf = fx.make_rmem_tensor(4, fx.Float32)
    cf.store(Vec(acc))
    fx.gemm(atom, cf, af, bf, cf)
    return Vec(cf.load())


@comm_ops.traced
def router_gemv_wave(*, lane, nb, s, tokens, x_addr, w_addr, p_addr, hidden, experts, split_k, tb0=0, tb_step=1):
    """One wave: the partial logits of experts ``16 nb .. 16 nb + 15`` over K split ``s`` (``hidden / split_k``
    values), 16 tokens a pass, for the 16-token blocks ``tb0, tb0 + tb_step, ...`` (the waves of a workgroup
    share a unit's token blocks, and its weight through the compute unit's cache); the weight is read once.
    ``x`` bf16 ``[tokens, hidden]``, ``w``
    bf16 ``[experts, hidden]``, partials fp32 ``[token, split, expert]`` (written through). Lane ``(i, q) =
    (lane % 16, lane / 16)`` gives the MFMA expert ``i``'s and token ``i``'s 8 values of K group ``q``, and gets
    back the token ``i`` logits of experts ``4 q .. 4 q + 3``. The K steps of a split accumulate in order. With
    10 splits of a 5120 hidden the partials are, bit for bit, those of SGLang's ``rocm_router_gemv_split_k``."""
    KC = hidden // split_k
    NK = KC // 32
    atom = fx.make_mma_atom(rocdl.MFMA(16, 16, 32, fx.BFloat16))
    i = lane % fx.Int32(16)
    q = lane // fx.Int32(16)
    xr = ptr_buf_tensor(x_addr, fx.Int32, unit_elems=4, unit_stride=1)
    wr = ptr_buf_tensor(w_addr, fx.Int32, unit_elems=4, unit_stride=1)
    pr = ptr_buf_tensor(p_addr, fx.Float32, unit_elems=4, unit_stride=1)
    k0 = s * fx.Int32(KC) + q * fx.Int32(8)
    e_row = (nb * fx.Int32(16) + i) * fx.Int32(hidden)
    wl = []
    for kk in range_constexpr(NK):
        wl.append(Vec(buf_copy_load(wr, (e_row + k0 + fx.Int32(kk * 32)) // fx.Int32(2), fx.Int32, 4)))
    for tb in range(tb0, (tokens + fx.Int32(15)) // fx.Int32(16), fx.Int32(tb_step)):
        row = fx.Int32(tb) * fx.Int32(16) + i
        # a lane past the last token reads token 0 and stores nothing
        rc = (row < tokens).select(row, fx.Int32(0))
        xl = []
        for kk in range_constexpr(NK):
            xl.append(Vec(buf_copy_load(
                xr, (rc * fx.Int32(hidden) + k0 + fx.Int32(kk * 32)) // fx.Int32(2), fx.Int32, 4)))
        acc = Vec.filled(4, 0.0, fx.Float32)
        for kk in range_constexpr(NK):
            acc = _mfma_bf16(atom, wl[kk], xl[kk], acc)
        if row < tokens:
            buf_copy_store(
                pr, (row * fx.Int32(split_k) + s) * fx.Int32(experts) + nb * fx.Int32(16) + q * fx.Int32(4),
                acc, fx.Float32, 4, cache_modifier=WT_CM)


def _hw(x, name):
    # the single hardware instruction (aiter: the fx math ops expand to IEEE-accurate sequences that differ in
    # the last bit from the HIP kernel's exp2f / log2f / sqrtf)
    return fx.Float32(llvm.call_intrinsic(T.f32, name, [fx.Float32(x).ir_value()], [], []))


def _fma(a, b, c):
    return fx.Float32(llvm.call_intrinsic(
        T.f32, "llvm.fma.f32", [fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()],
        [], []))


def _is_nan(x):
    return (fx.Float32(x).bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)) > fx.Int32(0x7F800000)


def _sqrt_normal_nonnegative(x):
    # LLVM's correctly rounded f32 sqrt on AMDGPU, for the zero / positive normal softplus (aiter)
    y = _hw(x, "llvm.amdgcn.sqrt.f32")
    lower = (y.bitcast(fx.Int32) - fx.Int32(1)).bitcast(fx.Float32)
    upper = (y.bitcast(fx.Int32) + fx.Int32(1)).bitcast(fx.Float32)
    lo_residual = _fma(fx.Float32(0.0) - lower, y, x)
    hi_residual = _fma(fx.Float32(0.0) - upper, y, x)
    result = (lo_residual <= fx.Float32(0.0)).select(lower, y)
    return (hi_residual > fx.Float32(0.0)).select(upper, result)


_DPP_TREE = ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror", "row_bcast:15",
             "row_bcast:31")


def _dpp_max(value, op, ty, cast):
    """The wave's max of ``value`` by six DPP steps, valid in lane 63 (aiter's ``multithread_reduce_max_dpp``;
    the ``s_nop 1`` keeps a DPP read off the previous instruction's stale lane). ``v_max_f32`` is IEEE maxNum: a
    NaN loses."""
    for control in _DPP_TREE:
        value = cast(llvm.inline_asm(
            res=ty, operands_=[value.ir_value()],
            asm_string=f"s_nop 1\n{op} $0, $1, $1 {control} row_mask:0xf bank_mask:0xf bound_ctrl:1",
            constraints="=v,v", has_side_effects=False))
    return value


def _wave_max_f32(value):
    """The wave's maxNum of ``value``, in every lane."""
    v = _dpp_max(fx.Float32(value), "v_max_f32", T.f32, fx.Float32)
    return fx.Int32(rocdl.readlane(T.i32, v.bitcast(fx.Int32), fx.Int32(63))).bitcast(fx.Float32)


def _wave_max_i32(value):
    """The wave's signed max of ``value``, in every lane."""
    v = _dpp_max(fx.Int32(value), "v_max_i32", T.i32, fx.Int32)
    return fx.Int32(rocdl.readlane(T.i32, v, fx.Int32(63)))


def _select(logit, bias_buf, sc_addr, lane, experts, topk, scale, renorm):
    """One row -> (ow, oi, factor): lane k < topk holds the k-th selected expert's unbiased score ``ow`` and id
    ``oi``; ``factor`` is the row's weight factor. aiter's ``_select`` for 6 experts a lane; ``logit(e)`` is the
    fp32 logit of expert ``e`` (a lane value). (Plain Python, run while its caller is traced.)"""
    per_lane = experts // WAVE
    if per_lane != 6 or topk > per_lane:
        raise ValueError("the in-kernel gate is the 384-expert top-6 one")
    vals, ids = [], []
    for j in range(per_lane):
        e = lane + fx.Int32(WAVE * j)
        xv = fx.Float32(logit(e))
        # only +Inf is clamped; a NaN stays one until the guards below
        xv = (xv > fx.Float32(_FLT_MAX)).select(fx.Float32(_FLT_MAX), xv)
        sp = _hw(
            fx.Float32(1.0) + _hw(xv * fx.Float32(1.4426950408889634), "llvm.amdgcn.exp2.f32"),
            "llvm.amdgcn.log.f32",
        ) * fx.Float32(0.6931471805599453)
        sp = (xv > fx.Float32(20.0)).select(xv, sp)
        score = _sqrt_normal_nonnegative(sp)
        comm_ops.store_i32_lds(
            sc_addr + fx.Int64(e) * fx.Int64(4),
            _is_nan(score).select(fx.Float32(0.0), score).bitcast(fx.Int32))
        vals.append(fx.maxnumf(score + bias_buf[e], fx.Float32(float("-inf"))))
        ids.append(e)
    for p, q in _SORT6:
        swap = vals[p] < vals[q]
        vals[p], vals[q] = swap.select(vals[q], vals[p]), swap.select(vals[p], vals[q])
        ids[p], ids[q] = swap.select(ids[q], ids[p]), swap.select(ids[p], ids[q])
    cursor = fx.Int32(0)
    oi = fx.Int32(0)
    for k in range(topk):
        cv, ci = vals[0], ids[0]
        best = _wave_max_f32(cv)
        # the first winning lane's id (the HIP kernel's ballot + ctz; lane 0's if no lane wins): the max of
        # (63 - lane, id) over the winners
        key = _wave_max_i32((cv == best).select(((fx.Int32(63) - lane) << fx.Int32(16)) | ci, fx.Int32(-1)))
        wi = (key < fx.Int32(0)).select(fx.Int32(rocdl.readlane(T.i32, ci, fx.Int32(0))), key & fx.Int32(0xFFFF))
        won = (cursor < fx.Int32(per_lane)) & (ci == wi)
        cursor = cursor + won.select(fx.Int32(1), fx.Int32(0))
        for j in range(per_lane - 1):
            vals[j] = won.select(vals[j + 1], vals[j])
            ids[j] = won.select(ids[j + 1], ids[j])
        # the head an exhausted queue bids from here on: NaN, below every real bid
        vals[per_lane - 1] = won.select(fx.Float32(float("nan")), vals[per_lane - 1])
        ids[per_lane - 1] = won.select(fx.Int32(0), ids[per_lane - 1])
        oi = (lane == fx.Int32(k)).select(wi, oi)
    comm_ops.wait_lds_wave()
    # the winners' unbiased scores (lanes >= topk hold id 0: a harmless read)
    ow = fx.Int32(comm_ops.load_i32_lds(sc_addr + fx.Int64(oi) * fx.Int64(4))).bitcast(fx.Float32)
    total = fx.Float32(0.0)
    for k in range(topk):
        total = total + fx.Int32(rocdl.readlane(T.i32, ow.bitcast(fx.Int32), fx.Int32(k))).bitcast(fx.Float32)
    factor = fx.Float32(scale)
    if renorm:
        factor = factor / fx.maxnumf(total, fx.Float32(1e-20))
    return ow, oi, factor


def router_gate_wave(*, lane, row, p_addr, bias_addr, sc_addr, experts, topk, split_k, scale, renorm=True):
    """One wave: the gate of token ``row``. Its logits are the sums of its ``split_k`` partials, in split order.
    Returns (weight bits, id, byte offset of this lane's slot in a ``[rows, topk]`` i32 / fp32 table): lanes
    ``< topk`` hold the row's top-k, which the caller stores. ``sc_addr``: ``experts`` fp32 of LDS of this wave.
    (Plain Python, run while its caller is traced: no branch.) The caller flushes FP32 denormals around it
    (``router_gate_mode``)."""
    part = ptr_buf_tensor(p_addr, fx.Float32)
    bias_buf = ptr_buf_tensor(bias_addr, fx.Float32)
    base = row * fx.Int32(split_k * experts)

    def logit(e):
        v = fx.Float32(part[base + e])
        for sp in range(1, split_k):
            v = v + fx.Float32(part[base + fx.Int32(sp * experts) + e])
        return v

    ow, oi, factor = _select(logit, bias_buf, sc_addr, lane, experts, topk, scale, renorm)
    at = fx.Int64(row) * fx.Int64(topk * 4) + fx.Int64(lane) * fx.Int64(4)
    return (ow * factor).bitcast(fx.Int32), oi, at


def router_gate_mode(on):
    """FP32 denormals flushed while the gate's arithmetic runs (as the HIP kernel), kept after it."""
    _set_fp32_denormals(0 if on else _FP32_DENORM_KEPT)


def compile_router_test(*, hidden, experts, topk, split_k, wpw=8):
    """A standalone launch of the in-kernel router: the first ``router_gw`` workgroups run the GEMV waves
    (``wpw`` in each), the next ``ceil(tokens / 8)`` wait for them and run the gate, a wave a token.
    (x, w, bias, partials, sync, weights out, ids out, tokens, scale, grid)."""
    gw = router_gw(experts, split_k, wpw)

    @fx.struct
    class Storage:
        pool: fx.Array[fx.Int8, router_lds_bytes(experts), 16]

    @flyc.kernel(name=f"mori_router_test_h{hidden}_e{experts}_k{topk}_s{split_k}_w{wpw}_v{ROUTER_VER}",
                 known_block_size=[512, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_part: fx.Int64, arg_sync: fx.Int64,
               arg_ow: fx.Int64, arg_oi: fx.Int64, tokens: fx.Int32, scale: fx.Float32):
        lds = fx.SharedAllocator().allocate(Storage).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(64)
        lane = tid % fx.Int32(64)
        if bid < fx.Int32(gw):
            # wave = (the workgroup's unit, the unit's token-block slot)
            has, nb, s = router_unit(bid * fx.Int32(wpw) + wave // fx.Int32(8 // wpw), experts, split_k)
            if has:
                router_gemv_wave(lane=lane, nb=nb, s=s, tokens=tokens, x_addr=arg_x, w_addr=arg_w,
                                 p_addr=arg_part, hidden=hidden, experts=experts, split_k=split_k,
                                 tb0=wave % fx.Int32(8 // wpw), tb_step=8 // wpw)
            # the partials are written through: retired = in memory
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                comm_ops.atomic_add_agent(fx.Int64(arg_sync), fx.Int32(1))
        else:
            if tid == fx.Int32(0):
                comm_ops.spin_until_ge_i32_system(fx.Int64(arg_sync), fx.Int32(gw))
            fx.barrier()
            invalidate_l1()
            row = (bid - fx.Int32(gw)) * fx.Int32(8) + wave
            if row < tokens:
                router_gate_mode(True)
                wbits, oid, at = router_gate_wave(
                    lane=lane, row=row, p_addr=arg_part, bias_addr=arg_bias,
                    sc_addr=fx.Int64(fx.ptrtoint(lds.pool.ptr)) + fx.Int64(wave) * fx.Int64(experts * 4),
                    experts=experts, topk=topk, split_k=split_k, scale=scale)
                router_gate_mode(False)
                if lane < fx.Int32(topk):
                    comm_ops.store_i32_global_system_monotonic(fx.Int64(arg_ow) + at, wbits)
                    comm_ops.store_i32_global_system_monotonic(fx.Int64(arg_oi) + at, oid)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_part: fx.Int64, arg_sync: fx.Int64,
               arg_ow: fx.Int64, arg_oi: fx.Int64, tokens: fx.Int32, scale: fx.Float32, grid: fx.Int32,
               stream: fx.Stream):
        kernel(arg_x, arg_w, arg_bias, arg_part, arg_sync, arg_ow, arg_oi, tokens, scale).launch(
            grid=(grid, 1, 1), block=(512, 1, 1), stream=stream)

    _ = const_expr
    return launch
