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
#
# This file is vendored from aiter, where it carries the notice below. It is
# reproduced here as the upstream attribution; the MIT grant above is mori's,
# and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/v41_shared_expert.py. mori's: 1x32 weight scales a row,
# ATOM's swigluoai activation, the x quant row routine, MXFP4 weights.
"""The shared expert of a MegaMoE small-path call on the ring GEMM cores (``shared_inter``).

The shared expert keeps the checkpoint's MXFP8 weights (E4M3 in the (16, 16) preshuffle, row-major 1x32 E8M0
scales) and is computed apart from the MXFP4 routed experts. Its tiles give the bits of the framework's dense path
(ATOM ``MiniMaxM3MLP.forward``: ``quantize_fp8`` -> AITER's group-32 MXFP8 GEMM -> ``swiglu_oai_split`` (BF16) ->
``quantize_fp8`` -> GEMM):

  x quant  BF16 rows -> MXFP8 (group amax floored at 1e-10, E8M0 = ceil_pow2(amax * (1 / 448)), E4M3 RNE).
  GEMM1    x [rows, model_dim] x ``[gate | up]`` [2 inter, model_dim] -> gate / up rounded to BF16 -> swigluoai
           (BF16) -> group-32 MXFP8, written in the fragment order the GEMM2 ring copies.
  GEMM2    that activation x down [model_dim, inter] -> BF16 rows.

Both run ``gemm_ring._Ring`` (``kt`` 128-K steps, the weights as the scaled MFMA's operand A, zero-initialized
accumulators, K ascending: the order of the dense group-32 MXFP8 kernels). A split-K N dense GEMM is reproduced as
``((0 + p0) + p1) + ...`` (N 2 or 4). The activation is the instruction sequence the Triton kernel compiles to on
gfx950 (FP32 denormals kept): the clamp, ``alpha * gate`` times ``-log2(e)``, exp2 with the denormal-range scaling, an
IEEE division ``1 / (1 + e)``, ``(up + beta) * (gate * sig)``, rounded to BF16.

DeepSeek V4 (``act`` "silu"): AITER's clamped SiLU-mul (``silu_and_mul`` / ``silu_and_mul_mxfp8``, FP32 denormals
flushed); block-scaled weights expanded to 1x32 rows; V4 Pro quantizes x and the activation in 128-value groups
(``per_group_quant_hip``: one code a group, the same rounding), its GEMM1 units 128 activation columns wide.
"""

import functools
import re

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as arith_ops
from flydsl._mlir.dialects import llvm as llvm_ops
from flydsl._mlir.dialects import rocdl as rocdl_ops
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int16, T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value as _raw

from ._vendor.mxfp4_gemm_common import lds_vec_load
from ._vendor.small.combine import _SC0_SC1_CACHE
from ._vendor.small.gemm_ring import (
    _SLOT,
    _STEP_K,
    NUM_WAVES,
    _dma,
    _dma_view,
    _lane_ids,
    _load_w,
    _mfma,
    _Ring,
    _rounds,
    load_all,
    ring_lds_bytes,
)
from ._vendor.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

_NEG_LOG2E = 0xBFB8AA3B  # -log2(e), rounded: Triton's exp(-x) = exp2(x * -log2(e))
_NEG_LOG2E_LO = 0xB2A5705F  # -(log2(e) - its rounding)
_EXP_UNDERFLOW = 0x42CE8ED0  # exp(-x) is 0 past this x
# FP32 denormal field of the MODE register (hwreg(HW_REG_MODE, 4, 2)); 3 keeps them (a FlyDSL kernel's mode).
_HWREG_MODE_FP32_DENORM = 1 | (4 << 6) | ((2 - 1) << 11)
FP32_DENORM_KEPT = 3
# exp2 below this argument: scaled by 2^64 and back (llvm.exp2 with denormals)
_EXP2_DENORM_FROM = -126.0
_AMAX_FLOOR = 1e-10
_INV_448 = 0x3B124925  # 1 / 448
_INV_6 = 0x3E2AAAAB  # 1 / 6
_DPP_SWAP_1 = 0xB1  # quad_perm [1, 0, 3, 2]
_DPP_SWAP_2 = 0x4E  # quad_perm [2, 3, 0, 1]
_DPP_ROW_HALF_MIRROR = 0x141  # lane i of 8 <- lane 7 - i
_DPP_ROW_MIRROR = 0x140  # lane i of 16 <- lane 15 - i
#: the x / activation quant groups: 32 (MXFP8) or 128 (per_group_quant_hip, its E8M0 code in four 1x32 bytes)
QUANT_GROUPS = (32, 128)
# An 8-byte store index past every buffer bound (1 GiB; its byte offset still fits 32 bits).
_OOB_UNIT8 = 1 << 27


def shared_units(model_dim, inter_dim, g1_cols, g2_cols):
    """(GEMM1 units, GEMM2 units) of one m-tile."""
    return inter_dim // g1_cols, model_dim // g2_cols


# Dense group-32 MXFP8 kernel families whose split-K <N> kernels add N partial sums of K-contiguous slices, each
# accumulated from zero over its 128-K steps in ascending K with the 16x16x128 scaled MFMA (unsplit: N = 1), in
# split order (decsk: across workgroups): the order the tiles reproduce. Another family or split syntax is not
# assumed to match (0).
_SPLIT_K_NAME = re.compile(
    r"^flydsl_(?:mxpsh|bmm_mxfp8_mfma|mxfp8_decsk)_.*?_sk(\d+)(?:_|$)"
)
# The K-wave kernel: four K-contiguous partials from zero, summed in K order (bmm's split-K 4).
_KWAVE_NAME = re.compile(r"^flydsl_mxfp8_kw_.*?_kw4(?:_|$)")
# opus families without a K split (their tuned rows' splitK 1) whose K order the unsplit tiles reproduce
_OPUS_K1 = ("_staged_b_", "_direct_b_", "_b_vgpr_", "_4wave_pin_agpr_")


def kernel_name_ksplit(name):
    """The K split of the dense kernel ``name`` (a tuned row's kernelName) when the tiles reproduce it, else 0.
    flydsl_mxfp8_8w_*: 1, but 0 with ``_ns<N>``, N > 1 (a split tail is another order); flydsl_mxfp8_4w_*: 1;
    flydsl_mxfp8_kw_*_kw4: 4; opus_gemm_* staged_b / direct_b / b_vgpr / 4wave_pin_agpr: 1 (no K split).
    """
    name = str(name)
    if name.startswith("flydsl_mxfp8_4w_"):
        return 1
    if _KWAVE_NAME.match(name):
        return 4
    if name.startswith("opus_gemm_") and any(f in name for f in _OPUS_K1):
        return 1
    if name.startswith("flydsl_mxfp8_8w_"):
        tail = re.search(r"_ns(\d+)", name)
        return 0 if tail and int(tail.group(1)) > 1 else 1
    m = _SPLIT_K_NAME.match(name)
    return int(m.group(1)) if m else 0


#: the GEMM1 K splits the tiles run
KSPLITS = (1, 2, 4)


def _opus_runs(row, rows, n, k, key):
    """Whether AITER's dispatch runs an opus row's kernel at this shape (128x128 weight scales with group-128 x
    scales, a shape the kernel takes; else it falls to bmm's heuristic)."""
    if key != "128x128":
        return False
    try:
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx
        from csrc.opus_gemm.opus_gemm_common import (
            a8w8_mxscale_bpreshuffle_supports_shape,
            get_kernel_instance,
        )
    except ImportError:
        return True
    inst = get_kernel_instance(
        get_gfx(),
        "a8w8_blockscale_bpreshuffle",
        int(row["kernelId"]),
        cu_num=get_cu_num(),
    )
    return inst is not None and a8w8_mxscale_bpreshuffle_supports_shape(
        inst, rows, n, k
    )


@functools.lru_cache(maxsize=None)
def dense_ksplit(rows, n, k, key="1x32"):
    """K split of AITER's dense E8M0 block-scale MXFP8 GEMM on (16, 16)-preshuffled weights for ``rows x k -> n``
    with ``key`` weight scales ("1x32", "32x32" or "128x128"; the call ATOM's linear makes): its tuned row's kernel.
    0: untuned or not a family the tiles reproduce; None: no AITER in this process."""
    try:
        from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
    except ImportError:
        return None
    row = get_mxscale_bpreshuffle_config(int(rows), int(n), int(k), key)
    if row is None:
        return 0
    if row.get("libtype") == "opus" and not _opus_runs(
        row, int(rows), int(n), int(k), key
    ):
        return 0
    return kernel_name_ksplit(row.get("kernelName", ""))


@functools.lru_cache(maxsize=None)
def shared_split(rows, model_dim, inter_dim, key="1x32"):
    """The GEMM1 K split (one of KSPLITS) that gives ``rows`` rows the dense launches' bits; 0: AITER's dense
    kernels for these rows are not ones the tiles reproduce; None: no AITER in this process.
    """
    rows = max(int(rows), 1)
    gate_up = dense_ksplit(rows, 2 * inter_dim, model_dim, key)
    down = dense_ksplit(rows, model_dim, inter_dim, key)
    if gate_up is None or down is None:
        return None
    if gate_up in KSPLITS and down == 1 and model_dim % (_STEP_K * gate_up) == 0:
        return gate_up
    return 0


def shared_lds_bytes(*, model_dim, inter_dim, bm, g1_cols, ring):
    """LDS bytes the ``bm``-row shared GEMM1 / GEMM2 tiles use from the start of the pool; ``ring``: (weight steps in
    flight, activation stages) of GEMM1, then of GEMM2."""
    _, nb1, _, nb2 = ring
    g1, g2 = ring_lds_bytes(model_dim, bm, nb1), ring_lds_bytes(inter_dim, bm, nb2)
    return max(g1, g2, bm * g1_cols * 4)


def _f32(bits):
    return fx.Int32(bits).bitcast(fx.Float32)


def _opaque_i32(value):
    """``value`` (i32) through an empty inline asm: one register the compiler does not fold constants into."""
    return fx.Int32(
        llvm_ops.inline_asm(
            ir.IntegerType.get_signless(32),
            [_raw(value)],
            "",
            "=v,0",
            has_side_effects=True,
        )
    )


def swiglu_oai_bf16(gate_words, up_words, limit, alpha, beta):
    """ATOM's swigluoai of BF16 pairs (i32 words), each result rounded to BF16 (i32 words), as its Triton kernel
    compiles on gfx950: gate = min(gate, limit), up = min(max(up, -limit), limit); p = (alpha * gate) * -log2(e);
    e = exp2(p) (v_exp_f32; below -126 the argument + 64 and the result * 2^-64); sig = 1 / (1 + e) (IEEE division);
    (up + beta) * (gate * sig), RNE to BF16."""
    lim, neg = fx.Float32(float(limit)), fx.Float32(-float(limit))
    a, b = fx.Float32(float(alpha)), fx.Float32(float(beta))
    nl2e = _f32(_NEG_LOG2E)
    out = []
    for w in range_constexpr(len(gate_words)):
        g = (
            Vec.from_elements([gate_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        u = (
            Vec.from_elements([up_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        res = []
        for e in range_constexpr(2):
            ge = fx.minnumf(g[e], lim)
            ue = fx.minnumf(fx.maxnumf(u[e], neg), lim)
            p = (a * ge) * nl2e
            low = p < fx.Float32(_EXP2_DENORM_FROM)
            # Raw exp2 / ldexp: the instruction pair llvm.exp2 expands to (fx's exp2 adds its own range handling).
            power = fx.Float32(
                rocdl_ops.exp2(
                    T.f32, _raw(p + low.select(fx.Float32(64.0), fx.Float32(0.0)))
                )
            )
            power = fx.Float32(
                llvm_ops.intr_ldexp(
                    T.f32, _raw(power), _raw(low.select(fx.Int32(-64), fx.Int32(0)))
                )
            )
            sig = fx.Float32(1.0) / (power + fx.Float32(1.0))
            res.append((ue + b) * (ge * sig))
        out.append(
            Vec.from_elements(res, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
        )
    return out


def set_fp32_denormals(mode):
    # Raw s_setreg: FlyDSL has no float-mode API; the dense activation kernel runs with FP32 denormals flushed.
    llvm_ops.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(_HWREG_MODE_FP32_DENORM).ir_value(), fx.Int32(mode).ir_value()],
        [],
        [],
    )


def pinned(words):
    """``words`` (i32 x2) through an empty side-effecting inline asm: the same value, issued before what reads it,
    so the activation's arithmetic stays behind the float-mode switch."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
    return Vec(
        llvm_ops.inline_asm(ty, [_raw(words)], "", "=v,0", has_side_effects=True)
    )


def _exp_neg(x):
    """exp(-x), the device library's expansion with the negation folded into its constants."""
    c_hi = _f32(_NEG_LOG2E)
    p = x * c_hi
    err = fmath.fma(x, c_hi, -p)
    n = fmath.roundeven(p)
    err = fmath.fma(_f32(_NEG_LOG2E_LO), x, err)
    frac = fmath.fma(x, c_hi, -n)
    # Raw exp2 / ldexp: the dense kernel's exact instruction sequence (fx's exp2 adds range handling).
    power = fx.Float32(rocdl_ops.exp2(T.f32, _raw(frac + err)))
    scaled = fx.Float32(
        llvm_ops.intr_ldexp(T.f32, _raw(power), _raw(fx.Int32(n.to(fx.Int32))))
    )
    return (x > _f32(_EXP_UNDERFLOW)).select(fx.Float32(0.0), scaled)


def silu_mul_bf16(gate_words, up_words, limit):
    """AITER's clamped SiLU-mul (silu_and_mul / silu_and_mul_mxfp8, FP32 denormals flushed) of BF16 pairs (i32
    words), each result rounded to BF16 (i32 words): the clamped gate rounded to BF16, up = med3(-limit, up, limit),
    rcp(1 + exp(-gate)) * gate * up."""
    lim = fx.Float32(float(limit))
    neg = fx.Float32(-float(limit))
    out = []
    for w in range_constexpr(len(gate_words)):
        g = (
            Vec.from_elements([gate_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        u = (
            Vec.from_elements([up_words[w]], fx.Int32)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        # The clamped gate is rounded to BF16 before the SiLU reads it.
        x = Vec.from_elements(
            [fx.minnumf(lim, g[0]), fx.minnumf(lim, g[1])], fx.Float32
        )
        x = x.to(fx.BFloat16).to(fx.Float32)
        # Raw med3 / rcp: the dense kernel's clamp and reciprocal instructions.
        y = [
            fx.Float32(rocdl_ops.fmed3(T.f32, _raw(neg), _raw(u[e]), _raw(lim)))
            for e in range_constexpr(2)
        ]
        act = [
            fx.Float32(rocdl_ops.rcp(T.f32, _raw(fx.Float32(1.0) + _exp_neg(x[e]))))
            * x[e]
            for e in range_constexpr(2)
        ]
        prod = Vec.from_elements(act, fx.Float32) * Vec.from_elements(y, fx.Float32)
        out.append(prod.to(fx.BFloat16).bitcast(fx.Int32)[0])
    return out


def _group_amax(act_words, group=32):
    """The absolute maximum (floored) of the ``group`` values 4 (32), 8 (64) or 16 lanes (128) hold."""
    amax = fx.Float32(_AMAX_FLOOR)
    for w in range_constexpr(4):
        amax = fx.maxnumf(amax, ((act_words[w] & 0x7FFF) << 16).bitcast(fx.Float32))
        amax = fx.maxnumf(amax, (act_words[w] & 0x7FFF0000).bitcast(fx.Float32))
    ctrls = (_DPP_SWAP_1, _DPP_SWAP_2, _DPP_ROW_HALF_MIRROR, _DPP_ROW_MIRROR)
    for ctrl in ctrls[: {32: 2, 64: 3, 128: 4}[group]]:
        bits = amax.bitcast(fx.Int32)
        # Raw DPP quad permute: the in-quad exchange.
        peer = fx.Int32(
            rocdl_ops.update_dpp(T.i32, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False)
        )
        amax = fx.maxnumf(amax, peer.bitcast(fx.Float32))
    return amax


def group_code(act_words, group=32, fp4=False):
    """The E8M0 exponent of the 32-value group a lane quad holds (eight BF16 values a lane); ``group`` 128: of the
    128-value group a 16-lane row holds. ``fp4``: AITER's per_1x32 FP4 rule, ceil_pow2(amax * (1 / 6)), at most 255.
    """
    return _amax_code(_group_amax(act_words, group), fp4)


def _amax_code(amax, fp4=False):
    """``group_code``'s exponent of a group's ``_group_amax``."""
    if fp4:
        bits = (amax * _f32(_INV_6)).bitcast(fx.Int32)
        return fx.min((bits + 0x7FFFFF).shrui(fx.Int32(23)), 255)
    bits = (amax * _f32(_INV_448)).bitcast(fx.Int32)
    return fx.min(fx.max((bits + 0x7FFFFF).shrui(fx.Int32(23)), 1), 254)


def quant_words(act_words, code, fp4=False):
    """A lane's eight E4M3 bytes (two i32) at the group exponent ``code``; ``fp4``: its eight E2M1 values (one i32,
    the lower K index in the low nibble)."""
    scale = (fx.Int32(code) << 23).bitcast(fx.Float32)
    if fp4:
        word = fx.Int32(0)
        for sel in range_constexpr(4):
            src = Vec.from_elements([act_words[sel]], fx.Int32).bitcast(fx.BFloat16)
            # Raw scaled convert: two BF16 -> E2M1 into byte ``sel``.
            word = fx.Int32(
                rocdl_ops.cvt_scalef32_pk_fp4_bf16(
                    T.i32, _raw(word), _raw(src), _raw(scale), sel
                )
            )
        return [word]
    pair_ty = T.vec(2, T.i16)
    words = []
    for h in range_constexpr(2):
        pair = fx.full(2, 0, Int16).ir_value()
        for sel in range_constexpr(2):
            src = Vec.from_elements([act_words[2 * h + sel]], fx.Int32).bitcast(
                fx.BFloat16
            )
            # Raw scaled convert: BF16 -> E4M3 at the group's scale.
            pair = rocdl_ops.cvt_scalef32_pk_fp8_bf16(
                pair_ty, pair, _raw(src), _raw(scale), sel == 1
            )
        words.append(fx.Vector(pair).bitcast(fx.Int32)[0])
    return words


def store_quant(buf, idx, quant, cm):
    """A lane's ``quant_words`` as one store unit (``idx`` in units of its size)."""
    n = len(quant)
    val = Vec.from_elements(quant, fx.Int32) if n > 1 else quant[0]
    buf_copy_store(buf, idx, val, fx.Int32, unit_elems=n, cache_modifier=cm)


def make_shared_xquant(*, model_dim, out_cm=0, group=32, fp4=False):
    """``row(x, xq, xs, lane)``: one wave quantizes one BF16 row to MXFP8 (E4M3 bytes at ``xq``, its row of
    row-major 1x32 E8M0 scales at ``xs``; i64 addresses of the row): lane quad i holds a 32-value group of each
    512-value chunk, eight values a lane (``group_code`` / ``quant_words``, the activation quant's arithmetic).
    ``group`` 128: one code a 16-lane row (per_group_quant_hip's group), written to its four 1x32 scale bytes.
    ``fp4``: MXFP4 (two E2M1 values a byte), AITER's per_1x32 FP4 quant.
    """
    assert model_dim % 512 == 0 and group in QUANT_GROUPS and not (fp4 and group != 32)
    chunks = model_dim // 512
    qw = 1 if fp4 else 2

    def row(*, x, xq, xs, lane):
        xin = ptr_buf_tensor(x, fx.Int32, unit_elems=4, num_records_bytes=model_dim * 2)
        qout = ptr_buf_tensor(
            xq, fx.Int32, unit_elems=qw, num_records_bytes=model_dim * qw // 2
        )
        sout = ptr_buf_tensor(xs, fx.Int8, num_records_bytes=model_dim // 32)
        words = [_load_w(xin, fx.Int32(c * 64) + lane, 0, 0) for c in range(chunks)]
        for c in range_constexpr(chunks):
            wv = [words[c][i] for i in range(4)]
            code = group_code(wv, group, fp4)
            store_quant(
                qout, fx.Int32(c * 64) + lane, quant_words(wv, code, fp4), out_cm
            )
            writer = (lane & fx.Int32(3)) == fx.Int32(0)
            gidx = fx.Int32(c * 16) + (lane >> fx.Int32(2))
            buf_copy_store(sout, writer.select(gidx, fx.Int32(model_dim // 32)), fx.Int8(code), fx.Int8,
                cache_modifier=out_cm)  # fmt: skip

    return row


# --- The tiles. ---


def _f8_atom(fp4=False):
    t = fx.Float4E2M1FN if fp4 else fx.Float8E4M3FN
    return fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, t, t, opsel_a=0, opsel_b=0)
    )


def _held_scales(sw, row_bytes, rows, q16, w_cm):
    """The scales (row-major 1x32 bytes, ``row_bytes`` a row) a lane's weight blocks use, ``rows`` its row in each, in
    registers: per block ``at(k)`` gives 128-K step k's. A step then needs no scale load (its 64 bytes lie in 16 cache
    lines). One block: its dwords as loaded, four 32-value groups a step; more: the lane's group ``q16`` packed, four
    steps a dword."""
    n = row_bytes // 4
    buf = ptr_buf_tensor(sw, fx.Int32, unit_elems=4, unit_stride=1)
    shift = q16 * fx.Int32(8)
    blocks = []
    for row in rows:
        dw = [None] * n
        for at in list(range(0, n - 3, 4)) + ([n - 4] if n % 4 else []):
            v = _load_w(buf, row * fx.Int32(n), at, w_cm)
            for j in range(4):
                dw[at + j] = v[j]
        blocks.append(dw)

    def one(dw):
        return lambda k: fx.Int32(dw[k]).shrui(shift) & fx.Int32(255)

    def packed(dw):
        words = []
        for at in range(0, n, 4):
            word = fx.Int32(0)
            for j, v in enumerate(dw[at : at + 4]):
                word = word | (
                    (fx.Int32(v).shrui(shift) & fx.Int32(255)) << fx.Int32(8 * j)
                )
            # opaque: else each byte is taken from its dword again, and every dword stays live
            words.append(_opaque_i32(word))
        return lambda k: words[k // 4].shrui(fx.Int32(8 * (k % 4))) & fx.Int32(255)

    if len(rows) == 1:
        return [one(blocks[0])]
    # packed before the first weight loads: the dwords as loaded are not live next to them
    rocdl.s_waitcnt(vmcnt=0)
    held = [packed(dw) for dw in blocks]
    rocdl.sched_barrier(0)
    return held


class _Late:
    """The scale operands of a step from ``held``, made at their first use (not ``pf`` steps ahead, with its loads)."""

    def __init__(self, held, k):
        self.held, self.k, self.v = held, k, {}

    def __getitem__(self, i):
        if i not in self.v:
            self.v[i] = self.held[i](self.k)
        return self.v[i]


def _w_loader(*, wbuf, swbuf, blocks, scale_units, w_cm, k0, fp4=False, held=None):
    """The per-step FP8 weight loads of one wave: ``blocks`` 16-row blocks (two 16-byte loads each: K halves 0 and 1
    of the step, the (16, 16) preshuffle) and, per block, the lane's byte of row-major 1x32 scales (row
    ``16 blk + l16``, K group ``4 step + q16``: ``scale_units`` its byte at step 0). ``load_w(k)`` returns its loads
    as thunks and a ``finish`` returning (weights, scale operands). ``fp4``: E2M1, one 16-byte load a block. ``held``:
    the blocks' scales in registers (``_held_scales``).
    """

    def load_w(k):
        kg = k0 + k
        wbox = [None] * len(blocks)
        if held is not None:
            sbox = _Late(held, kg)
        else:
            sbox = [None] * len(scale_units)
        pieces = []
        for i, unit in enumerate(blocks):

            def piece(i=i, unit=unit):
                if fp4:
                    wbox[i] = _load_w(wbuf, unit, kg * 256, w_cm)
                    return
                lo = _load_w(wbuf, unit, (2 * kg) * 256, w_cm)
                hi = _load_w(wbuf, unit, (2 * kg + 1) * 256, w_cm)
                wbox[i] = Vec.from_elements(
                    [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
                )

            pieces.append(piece)
        for i, unit in enumerate(scale_units if held is None else ()):

            def scales(i=i, unit=unit):
                sbox[i] = _scale_u8(swbuf, unit + fx.Int32(4 * kg))

            pieces.append(scales)
        return pieces, lambda: (wbox, sbox)

    return load_w


def _byte_i32(value):
    """A loaded E8M0 byte as a scaled MFMA's scale operand (the instruction reads its low byte)."""
    return fx.Int32(arith_ops.ExtUIOp(T.i32, _raw(value)).result)


def _scale_u8(buf8, idx):
    return _byte_i32(buf_copy_load(buf8, idx, fx.Int8))


def _lds_u8(lds_base, off):
    i8 = ir.IntegerType.get_signless(8)
    return _byte_i32(lds_vec_load(lds_base, off, i8, i8, align=1))


def make_shared_gemm1(*, model_dim, inter_dim, ksplit, act, swiglu_limit, swiglu_alpha, bm, g1_cols, pf, nbuf, w_cm, group, fp4, held_sw=False):  # fmt: skip
    """GEMM1 + activation + MXFP8 of one unit (``bm`` rows x ``g1_cols`` activation columns), traced by ``tile``.
    ``act``: "swigluoai", or "silu" (AITER's clamped SiLU-mul); ``group``: the activation quant's group (128: one
    E8M0 code a 128-column group, written to its four 1x32 scale bytes; a unit of fewer columns holds a part of a group:
    the tile's ``pair(maxima, rows)`` then gives the whole group's, lists by row pass). ``fp4``: MXFP4 x, weights and
    activation (one ring slot a 16-row block and step). ``pf`` weight steps in flight, ``nbuf`` activation stages.
    ``held_sw``: the weight scales in registers for the whole unit (``_held_scales``).

    Writes the m-tile's activation past L2 in the order ``make_shared_gemm2`` copies it: per 16-row block and 128-K
    step two 1 KiB slots (``q``; MXFP4: one), and one scale dword per row and step (``qs``).
    """
    nw = NUM_WAVES
    assert (
        ksplit in KSPLITS and swiglu_limit > 0 and model_dim % (_STEP_K * ksplit) == 0
    )
    assert act in ("swigluoai", "silu") and group in QUANT_GROUPS
    assert g1_cols % group == 0 or group % g1_cols == 0, "whole quant groups or a part"
    assert g1_cols in (64, 128) and bm * g1_cols <= 8192, "accumulators of a wave"
    assert not fp4 or (group == 32 and ksplit == 1)
    nj = g1_cols // 16 // nw
    kt = model_dim // _STEP_K
    kt_part = kt // ksplit
    kt2 = inter_dim // _STEP_K
    # bytes of an x / weight row, of a row's 128-K step
    xb, ab = (model_dim // 2, _STEP_K // 2) if fp4 else (model_dim, _STEP_K)
    ring = _Ring(kt=kt_part, mr=bm // 16, a_bytes=ab, n_mma=2 * nj, pf=pf, nbuf=nbuf)
    sc_row = model_dim // 32
    sc_chunks = sc_row // 16
    sc_rounds = _rounds(bm * sc_row)
    sc_base = nbuf * ring.pitch
    act_cols = g1_cols
    w_dwords = model_dim // _STEP_K

    def tile(*, lds_base, lds_i8, lds_f32, x, xs, w, sw, q, qs, m_tile, n_tile, rows, pair=None):  # fmt: skip
        """``x`` / ``xs``: the call's MXFP8 rows and their row-major scales (``rows`` of them); ``w`` / ``sw``: the
        ``[gate | up]`` weight and its row-major 1x32 scales; ``q`` / ``qs``: the activation buffers.
        """
        atom = _f8_atom(fp4)
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        row0 = m_tile * fx.Int32(bm)
        x_bytes = rows * fx.Int32(xb)
        xs_bytes = rows * fx.Int32(sc_row)
        x_view = _dma_view(x, x_bytes)
        xs_view = _dma_view(xs, xs_bytes)
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int8)
        # The wave's 16 nj activation columns: gate blocks cb .. cb + nj - 1, the up blocks inter / 16 later.
        cb = n_tile * fx.Int32(act_cols // 16) + wave * fx.Int32(nj)
        blks, blocks, scale_units = [], [], []
        for j in range(nj):
            for gu in range(2):
                blk = cb + fx.Int32(j + gu * (inter_dim // 16))
                blks.append(blk)
                blocks.append(blk * fx.Int32(xb) + q16 * 16 + l16)
                scale_units.append(
                    (blk * fx.Int32(16) + l16) * fx.Int32(4 * w_dwords) + q16
                )
        held = None
        if held_sw:
            rows16 = [blk * fx.Int32(16) + l16 for blk in blks]
            held = _held_scales(sw, sc_row, rows16, q16, w_cm)

        a_src = []
        for d in ring.slot_ids(wave):
            if fp4:
                r = d * 16 + l16
                off = (row0 + r) * fx.Int32(xb) + q16 * 16
            else:
                r = (d >> fx.Int32(1)) * 16 + l16
                off = (
                    (row0 + r) * fx.Int32(model_dim) + (d & fx.Int32(1)) * 64 + q16 * 16
                )
            a_src.append((d, (row0 + r < rows).select(off, x_bytes)))
        sc_src = []
        for qr in range(sc_rounds):
            chunk = (wave + fx.Int32(nw * qr)) * 64 + lane
            r = chunk // fx.Int32(sc_chunks)
            ok = (r < fx.Int32(bm)) & (row0 + r < rows)
            off = (
                (row0 + r) * fx.Int32(sc_chunks) + chunk - r * fx.Int32(sc_chunks)
            ) * 16
            sc_src.append((fx.Int32(nw * qr) + wave, ok.select(off, xs_bytes)))

        # A scale tile past the 16-bit LDS offset: its reads go through one base register (per-read addresses
        # otherwise each take a register for the whole unit).
        sc_far = sc_base + bm * sc_row > 0xFFFF
        if sc_far:
            sc_reg = _opaque_i32(l16 * sc_row + q16 + fx.Int32(sc_base))

        def run_part(k0):
            load_w = _w_loader(
                wbuf=wbuf,
                swbuf=swbuf,
                blocks=blocks,
                scale_units=scale_units,
                w_cm=w_cm,
                k0=k0,
                fp4=fp4,
                held=held,
            )
            w_ring = [load_all(load_w(k)) for k in range(pf)]

            def issue(t):
                if t >= ring.kt:
                    return
                for d, src in a_src:
                    _dma(ring.atom, x_view, src, lds_i8, fx.Int32((t % nbuf) * ring.pitch) + d * _SLOT,
                        (k0 + t) * ab)  # fmt: skip
                if t == 0 and k0 == 0:
                    for c, src in sc_src:
                        _dma(
                            ring.atom,
                            xs_view,
                            src,
                            lds_i8,
                            fx.Int32(sc_base) + c * _SLOT,
                            0,
                        )
                rocdl.asyncmark()

            def read_sa(k):
                if sc_far:
                    return [
                        _lds_u8(
                            lds_base, sc_reg + fx.Int32(mi * 16 * sc_row + (k0 + k) * 4)
                        )
                        for mi in range(ring.mr)
                    ]
                return [
                    _lds_u8(
                        lds_base,
                        fx.Int32(sc_base + mi * 16 * sc_row + (k0 + k) * 4)
                        + l16 * sc_row
                        + q16,
                    )
                    for mi in range(ring.mr)
                ]

            def mma(k, mi, c, acc, wk, a, sa):
                wv, sv = wk
                return _mfma(atom, acc, wv[c], a, sv[c], sa[mi])

            return ring.run(
                issue=issue,
                load_w=load_w,
                read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
                read_sa=read_sa,
                mma=mma,
                w_ring=w_ring,
            )

        # The K-ordered partials are folded one at a time: ((0 + p0) + p1) + ... A part reissues the ring once every
        # wave has read the last part's stages.
        zero = Vec.filled(4, 0.0, fx.Float32)
        acc = run_part(0)
        if ksplit == 2:
            fx.gpu.barrier()
            part = run_part(kt_part)
            acc = [
                [(zero + Vec(a)) + Vec(v) for a, v in zip(*mi)] for mi in zip(acc, part)
            ]
        elif ksplit > 2:
            acc = [[zero + Vec(v) for v in per_mi] for per_mi in acc]
            for s in range(1, ksplit):
                fx.gpu.barrier()
                part = run_part(s * kt_part)
                acc = [[a + Vec(v) for a, v in zip(*mi)] for mi in zip(acc, part)]
        # The ring's LDS becomes the activation staging tile: every wave is past its last read.
        fx.gpu.barrier()

        # Accumulator c = 2 j + gu of row block mi: lane (l16, q16) holds gate (gu 0) / up (gu 1) of activation
        # columns 16 j + 4 q16 .. + 4 of the wave's 16 nj, tile row 16 mi + l16; gate / up rounded to BF16.
        if act == "silu":
            # Gate / up rounded in the kernel's float mode, the rest with FP32 denormals flushed (the dense
            # activation kernel's mode) until the row pass is done.
            rounded = [
                [
                    pinned(Vec(acc[mi][c]).to(fx.BFloat16).bitcast(fx.Int32))
                    for c in range(2 * nj)
                ]
                for mi in range(ring.mr)
            ]
            set_fp32_denormals(0)
            rounded = [[pinned(v) for v in per_mi] for per_mi in rounded]
        else:
            rounded = [
                [
                    Vec(acc[mi][c]).to(fx.BFloat16).bitcast(fx.Int32)
                    for c in range(2 * nj)
                ]
                for mi in range(ring.mr)
            ]
        for mi in range(ring.mr):
            gate = [rounded[mi][2 * j][h] for j in range(nj) for h in range(2)]
            up = [rounded[mi][2 * j + 1][h] for j in range(nj) for h in range(2)]
            if act == "silu":
                act_w = silu_mul_bf16(gate, up, swiglu_limit)
            else:
                act_w = swiglu_oai_bf16(gate, up, swiglu_limit, swiglu_alpha, 1.0)
            row = fx.Int32(mi * 16) + l16
            for j in range(nj):
                vals = (
                    Vec.from_elements([act_w[2 * j], act_w[2 * j + 1]], fx.Int32)
                    .bitcast(fx.BFloat16)
                    .to(fx.Float32)
                )
                col = wave * fx.Int32(16 * nj) + fx.Int32(16 * j) + q16 * 4
                ptr = fx.add_offset(
                    lds_f32, fx.make_int_tuple(row * fx.Int32(act_cols) + col)
                )
                fx.ptr_store(vals, ptr)
        fx.gpu.barrier()

        # Row pass: a lane owns 8 consecutive activation columns of a row, a lane quad one 32-column group (a 16-lane
        # row one 128-column group).
        tx = fx.thread_idx.x + unit_zero
        lanes_per_row = act_cols // 8
        rows_per_pass = nw * 64 // lanes_per_row
        col0 = (tx % fx.Int32(lanes_per_row)) * fx.Int32(8)
        q_bytes = bm * inter_dim // (2 if fp4 else 1)
        q_tile = ptr_buf_tensor(
            buf_base_i64(q) + fx.Int64(m_tile) * fx.Int64(q_bytes),
            fx.Int32,
            unit_elems=1 if fp4 else 2,
            num_records_bytes=q_bytes,
        )
        qs_tile = ptr_buf_tensor(
            buf_base_i64(qs) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim // 32),
            fx.Int8,
            num_records_bytes=bm * inter_dim // 32,
        )
        # The GEMM2 128-K step, its 64-K half and 16-K lane block of the lane's columns.
        gcol = n_tile * fx.Int32(act_cols) + col0
        gk = gcol >> fx.Int32(7)
        half = (gcol >> fx.Int32(6)) & fx.Int32(1)
        kb = (gcol >> fx.Int32(4)) & fx.Int32(3)

        def pass_words(p):
            r = fx.Int32(p * rows_per_pass) + tx // fx.Int32(lanes_per_row)
            f32_iter = fx.add_offset(
                lds_f32, fx.make_int_tuple(r * fx.Int32(act_cols) + col0)
            )
            frag = fx.make_view(f32_iter, fx.make_layout(8, 1)).load()
            words = [
                Vec.from_elements([frag[2 * i], frag[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range_constexpr(4)
            ]
            return r, words

        passes = bm // rows_per_pass
        if g1_cols < group:  # the maxima of the group's parts first
            by_pass = [pass_words(p) for p in range(passes)]
            rows_, words_ = zip(*by_pass)
            maxima = pair([_group_amax(v, g1_cols) for v in words_], rows_)
        for p in range_constexpr(passes):
            if g1_cols < group:
                (r, words), code = by_pass[p], _amax_code(maxima[p], fp4)
            else:
                r, words = pass_words(p)
                code = group_code(words, group, fp4)
            quant = quant_words(words, code, fp4)
            rb = r >> fx.Int32(4)
            rl = r & fx.Int32(15)
            if fp4:
                # one slot a block and step: the 32-column lane block, its 16 bytes
                off = (
                    (rb * fx.Int32(kt2) + gk) * _SLOT
                    + (((gcol >> fx.Int32(5)) & fx.Int32(3)) * 16 + rl) * 16
                    + ((gcol & fx.Int32(31)) >> fx.Int32(1))
                )
            else:
                off = (
                    ((rb * fx.Int32(kt2) + gk) * 2 + half) * _SLOT
                    + (kb * 16 + rl) * 16
                    + (gcol & fx.Int32(15))
                )
            store_quant(q_tile, off >> fx.Int32(2 if fp4 else 3), quant, _SC0_SC1_CACHE)
            s_off = (
                (rb * fx.Int32(kt2) + gk) * 64
                + rl * 4
                + ((gcol >> fx.Int32(5)) & fx.Int32(3))
            )
            writer = (tx & fx.Int32(3)) == fx.Int32(0)
            buf_copy_store(qs_tile, writer.select(s_off, fx.Int32(bm * inter_dim // 32)), fx.Int8(code), fx.Int8,
                cache_modifier=_SC0_SC1_CACHE)  # fmt: skip
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if act == "silu":
            set_fp32_denormals(FP32_DENORM_KEPT)

    return tile


def make_shared_gemm2(*, model_dim, inter_dim, bm, g2_cols, pf, nbuf, w_cm, fp4, held_sw=False):  # fmt: skip
    """GEMM2 of one unit (``bm`` rows x ``g2_cols`` hidden columns) from GEMM1's activation, traced by ``tile``;
    BF16 rows to ``out`` (row stride ``model_dim``), past L2. ``fp4``: MXFP4 activation and weights. ``held_sw``:
    make_shared_gemm1's.
    """
    nw = NUM_WAVES
    kt = inter_dim // _STEP_K
    ni = g2_cols // 16 // nw
    assert g2_cols in (64, 128, 256) and bm * g2_cols <= 16384, "accumulators of a wave"
    # bytes of an activation / weight row, of a row's 128-K step
    ib, ab = (inter_dim // 2, _STEP_K // 2) if fp4 else (inter_dim, _STEP_K)
    ring = _Ring(kt=kt, mr=bm // 16, a_bytes=ab, n_mma=ni, pf=pf, nbuf=nbuf)
    sc_bytes = bm * inter_dim // 32
    sc_rounds = _rounds(sc_bytes)
    sc_base = nbuf * ring.pitch

    def tile(*, lds_base, lds_i8, q, qs, w, sw, out, m_tile, n_tile, rows):
        atom = _f8_atom(fp4)
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        a_view = _dma_view(
            buf_base_i64(q) + fx.Int64(m_tile) * fx.Int64(bm * ib),
            bm * ib,
        )
        s_view = _dma_view(
            buf_base_i64(qs) + fx.Int64(m_tile) * fx.Int64(sc_bytes), sc_bytes
        )
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int8)
        blk0 = n_tile * fx.Int32(g2_cols // 16) + wave * fx.Int32(ni)
        blocks = [
            (blk0 + fx.Int32(c)) * fx.Int32(ib) + q16 * 16 + l16 for c in range(ni)
        ]
        scale_units = [
            ((blk0 + fx.Int32(c)) * fx.Int32(16) + l16) * fx.Int32(4 * kt) + q16
            for c in range(ni)
        ]
        held = None
        if held_sw:
            rows16 = [(blk0 + fx.Int32(c)) * fx.Int32(16) + l16 for c in range(ni)]
            held = _held_scales(sw, inter_dim // 32, rows16, q16, w_cm)
        load_w = _w_loader(
            wbuf=wbuf,
            swbuf=swbuf,
            blocks=blocks,
            scale_units=scale_units,
            w_cm=w_cm,
            k0=0,
            fp4=fp4,
            held=held,
        )
        w_ring = [load_all(load_w(k)) for k in range(pf)]
        # a slot's source: its 16-row block's run of steps, two slots a step (MXFP4: one)
        sps = ab // 64
        if fp4:
            a_src = [(d, d * (kt * _SLOT) + lane * 16) for d in ring.slot_ids(wave)]
        else:
            a_src = [
                (
                    d,
                    (d >> fx.Int32(1)) * (kt * 2 * _SLOT)
                    + (d & fx.Int32(1)) * _SLOT
                    + lane * 16,
                )
                for d in ring.slot_ids(wave)
            ]

        def issue(t):
            if t >= kt:
                return
            for d, src in a_src:
                _dma(
                    ring.atom,
                    a_view,
                    src,
                    lds_i8,
                    fx.Int32((t % nbuf) * ring.pitch) + d * _SLOT,
                    t * sps * _SLOT,
                )
            if t == 0:
                for qr in range(sc_rounds):
                    c = wave + fx.Int32(nw * qr)
                    _dma(
                        ring.atom,
                        s_view,
                        c * _SLOT + lane * 16,
                        lds_i8,
                        fx.Int32(sc_base) + c * _SLOT,
                        0,
                    )
            rocdl.asyncmark()

        sc_far = sc_base + ring.mr * kt * 64 > 0xFFFF
        if sc_far:
            sc_reg = _opaque_i32(l16 * 4 + q16 + fx.Int32(sc_base))

        def read_sa(k):
            if sc_far:
                return [
                    _lds_u8(lds_base, sc_reg + fx.Int32((mi * kt + k) * 64))
                    for mi in range(ring.mr)
                ]
            return [
                _lds_u8(
                    lds_base, fx.Int32(sc_base + (mi * kt + k) * 64) + l16 * 4 + q16
                )
                for mi in range(ring.mr)
            ]

        def mma(k, mi, c, acc, wk, a, sa):
            wv, sv = wk
            return _mfma(atom, acc, wv[c], a, sv[c], sa[mi])

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
        )
        # Lane (l16, q16) of accumulator (mi, c): hidden columns 16 c + 4 q16 .. + 4 of the wave's g2_cols / nw, row
        # 16 mi + l16 -- four BF16 values, one 8-byte store.
        out_rows = ptr_buf_tensor(
            out,
            fx.Int32,
            unit_elems=2,
            num_records_bytes=rows * fx.Int32(model_dim * 2),
        )
        col_base = n_tile * fx.Int32(g2_cols) + wave * fx.Int32(g2_cols // nw) + q16 * 4
        for mi in range(ring.mr):
            r = m_tile * fx.Int32(bm) + fx.Int32(mi * 16) + l16
            for c in range(ni):
                words = Vec(acc[mi][c]).to(fx.BFloat16).bitcast(fx.Int32)
                idx = (
                    r * fx.Int32(model_dim) + col_base + fx.Int32(16 * c)
                ) >> fx.Int32(2)
                buf_copy_store(out_rows, (r < rows).select(idx, fx.Int32(_OOB_UNIT8)), words, fx.Int32,
                    unit_elems=2, cache_modifier=_SC0_SC1_CACHE)  # fmt: skip

    return tile
