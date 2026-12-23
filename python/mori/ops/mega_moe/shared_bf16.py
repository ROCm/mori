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
"""Kimi K3's BF16 shared expert (``MegaMoeOp(shared_inter=6144, shared_hidden=7168)``) on this rank's rows:

    q   = bf16(act(bf16(h Wg^T), bf16(h Wu^T)))       act = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)
    out = bf16(q Wd^T)

``h`` bf16 ``[T, hidden]``, ``w1 = [Wg | Wu]`` ``[2 inter, hidden]`` and ``w2 = Wd`` ``[hidden, inter]`` row-major BF16
(the checkpoint's own tensors, read in place): a second output, on the full hidden states. GEMM1 has the activation in
its epilogue. fp32 accumulation, no quantisation.

Where it runs: small path, as units of the routed launch's workgroups (:class:`SideSpec`), GEMM1 in a launch of its own
before it at some row counts; big path, as a phase of the op's kernel (:func:`make_phase`), or that phase alone in one
launch before the pass where the pass is large (:class:`SharedBf16`).

A workgroup computes one tile: ``bm`` rows by ``bn`` weight rows (GEMM1: ``bn / 2`` gate rows and the same up rows, so
gate and up of an output value are in one workgroup) over all of K:

- :class:`RingTile`: the rows stream through an LDS ring of ``st`` stages of ``kc`` values each. ``mw`` x ``nw`` waves
  share a ring and a barrier a stage, each with its part of the tile; ``kw`` such groups split K, their fp32 partials
  summed through LDS. With one wave a group there is no barrier in the K loop (few rows: the weights are the cost).
  ``ks`` workgroups of one XCD split K before that: their fp32 partials meet in a scratch buffer, each adds and stores
  its share of the tile.
- :class:`QuadTile`: ``gemm_ar``'s 8-wave BF16 tile, its steady K steps rolled two at a time.

Rows past T read as zero and are not stored (buffer bounds), so one build of a tile serves every T.
"""

from types import SimpleNamespace
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..gemm_ar._gemm_a8w8_8wave import G2SLoader, read_done_barrier, wait_barrier
from ..gemm_ar._gemm_a16w16_8wave import (
    BLOCK_K,
    MfmaBf16,
    S2RLoaderBf16,
    compute_global_swizzle_bf16,
)
from ..gemm_ar.kernels_fused import _permlane16_swap, _SwappedMfma
from ._vendor import comm_ops
from ._vendor.act import situ_mul
from ._vendor.kernels_common import set_slp_vectorize_once_used
from ._vendor.mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from ._vendor.tensor_shim import (
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .device import WRITE_THROUGH, opaque_i32, opaque_uniform, uniform_i32
from .shared_phase import XCDS, columns_of, lds_word, phase_ops

#: the activation's (beta, linear beta)
SITU = (4.0, 25.0)
#: bytes of the split tiles' counts ahead of their fp32 sums
PART_HEAD = 4096


class RingTile(NamedTuple):
    """bm rows x bn weight rows; kc K values a stage, st stages; mw x nw waves a ring, kw rings that split K; ``ks``
    workgroups that split K before that."""

    bm: int
    bn: int
    kc: int
    st: int
    mw: int
    nw: int
    kw: int
    ks: int = 1


class QuadTile(NamedTuple):
    bm: int
    bn: int


#: (rows up to, tile) of GEMM1 in a launch of its own
G1_TILES = (
    (256, RingTile(128, 192, 64, 4, 2, 2, 1, 2)),
    (384, RingTile(192, 192, 64, 3, 4, 2, 1, 2)),
    (512, RingTile(128, 192, 64, 4, 2, 2, 1)),
)


def part_bytes(top: int, N: int, act: bool, t) -> int:
    """Bytes of a split tile's scratch for ``top`` rows: a count a tile, then its parts' fp32 sums."""
    if getattr(t, "ks", 1) == 1:
        return 0
    units = units_of(top, N, act, t)
    assert units // t.ks * 4 <= PART_HEAD
    return PART_HEAD + units * t.bm * t.bn * 4


def tile_of(tiles, rows: int):
    return next(t for top, t in tiles if rows <= top)


def _situ(g, u):
    """The activation of fp32 ``g`` / ``u``, each rounded to BF16 first."""
    b, lb = SITU
    return situ_mul(
        g, u, fx.Float32(b), fx.Float32(1.0 / b), fx.Float32(lb), fx.Float32(1.0 / lb)
    )


def _act4(g, u):
    """fp32x4 gate and up sums -> the activation's fp32x4 (rounded to BF16 by the store)."""
    g, u = (Vec(v).to(fx.BFloat16).to(fx.Float32) for v in (g, u))
    return Vec.from_elements([_situ(g[i], u[i]) for i in range(4)], fx.Float32)


def _unit(bid, nu, ks):
    """(row block, column unit, K part) of workgroup ``bid``: row blocks in order; an XCD (``bid % 8``) keeps one run of
    column units over all of them, so its L2 holds the weights the row blocks share; a tile's ``ks`` K parts are in a row on
    one XCD."""
    if nu % XCDS:
        return bid // fx.Int32(nu), bid % fx.Int32(nu), 0
    x, j, per = bid % fx.Int32(XCDS), bid // fx.Int32(XCDS), nu // XCDS
    m = j // fx.Int32(per * ks)
    r = j - m * fx.Int32(per * ks)
    return m, x * fx.Int32(per) + r // fx.Int32(ks), r % fx.Int32(ks)


# --- the ring tile ------------------------------------------------------------------------------------------------


def ring_bytes(t: RingTile) -> int:
    """LDS bytes of a K group: its ring, or its waves' fp32 partials (in the ring's place, ``kw`` > 1)."""
    part = -(-t.bm // 16) * (t.bn // 16) * 1024 if t.kw > 1 else 0
    return max(t.st * (t.bm + t.bn) * t.kc * 2, part)


def _ring_unit(*, K, N, act, tile: RingTile, out_cm=0, part_cm=0):
    """``run(lds, lds_i8, a, b, c, rows, m, n, k, part)``: tile (m, n) in a workgroup of ``mw nw kw`` waves; with ``ks`` > 1
    its K part ``k``, the other parts' sums through the scratch ``part``. ``out_cm``, ``part_cm``: the cache modifiers of
    the output's and the parts' stores (a tile's parts run on one XCD)."""
    BM, BN, KC, ST, MW, NW, KW, KSP = tile
    NO = BN // 2 if act else BN
    G = MW * NW  # waves sharing a ring
    CPR = KC // 8  # 16-byte chunks of a staged row
    RPI, RG = 64 // CPR, 16 // CPR  # rows of a DMA instruction, rows sharing a swizzle
    IA, IB = BM // RPI, BN // RPI  # DMA instructions of a stage
    NU, K1 = N // NO, K // KSP
    assert KC in (32, 64, 128) and K1 % (KW * KC) == 0 and N % NO == 0 and NO % 8 == 0
    assert KSP in (1, 2, 4) and (KSP == 1 or (KW == 1 and NU % XCDS == 0))
    assert BM % RPI == 0 and NO % RPI == 0 and (BM == 8 or BM % (16 * MW) == 0)
    assert BN % (16 * NW) == 0 and IA % G == 0 and IB % G == 0
    assert G == 1 or (NO % (16 * NW) == 0 and ST > 1)
    KS, STEPS = K1 // KW, KC // 32
    CH = KS // KC
    ST = min(ST, CH)
    TM, TN = -(-BM // 16) // MW, BN // 16 // NW  # MFMA tiles of a wave
    STAGE, WB = (BM + BN) * KC * 2, ring_bytes(tile)
    cm = {"cache_modifier": out_cm} if out_cm else {}
    assert WB * KW <= 160 << 10, "a CU's LDS"

    def vals(state):  # one accumulator: the loop's state is a value
        return [
            Vec(v) for v in (state if isinstance(state, (list, tuple)) else [state])
        ]

    @comm_ops.traced
    def steady(loop, nit, init):
        # an opaque trip count keeps the loop rolled
        for it, state in range(0, opaque_uniform(fx.Int32(nit)), 1, init=init):
            state = yield loop(fx.Int32(it), vals(state))
        return vals(state)

    def run(lds, lds_i8, a, b, c, rows, m, n, k, part=None):
        dma = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        tid = opaque_i32(fx.thread_idx.x)
        lane, wave = tid % fx.Int32(64), uniform_i32(tid // fx.Int32(64))
        ln, lg = lane % fx.Int32(16), lane // fx.Int32(16)
        g, wk = wave % fx.Int32(G), wave // fx.Int32(G)
        wm, wn = g // fx.Int32(NW), g % fx.Int32(NW)
        row0 = m * fx.Int32(BM)
        abuf, bbuf = (
            fx.logical_divide(
                ptr_buf_tensor(p, fx.Int8, num_records_bytes=nb),
                fx.make_layout(1, 1),
            )
            for p, nb in (
                (
                    fx.Int64(a) + fx.Int64(row0) * fx.Int64(K * 2),
                    (rows - row0) * fx.Int32(K * 2),
                ),
                (fx.Int64(b) + fx.Int64(n) * fx.Int64(NO * K * 2), None),
            )
        )
        rbase, kbase = wk * fx.Int32(WB), wk * fx.Int32(KS * 2)
        if KSP > 1:
            kbase = kbase + k * fx.Int32(K1 * 2)
        voff = {}

        def issue(j, st):
            # stage ``st`` = K chunk j (int or i32) of the rows of A, then of B: this wave's share of the instructions; a
            # 16-byte chunk c of row r goes to c ^ (r // RG) % CPR
            k0 = kbase + fx.Int32(j) * fx.Int32(KC * 2)
            for op, buf, ni in ((0, abuf, IA), (1, bbuf, IB)):
                for s in range(ni // G):
                    i = fx.Int32(s * G) + g
                    key = 4 * s * G % CPR
                    if key not in voff:
                        r, ch = lane // fx.Int32(CPR), lane % fx.Int32(CPR)
                        k4 = g * fx.Int32(4) + fx.Int32(key)
                        swz = ch ^ ((r // fx.Int32(RG) + k4) % fx.Int32(CPR))
                        voff[key] = r * fx.Int32(K * 2) + swz * fx.Int32(16)
                    row = i * fx.Int32(RPI)
                    if act and op == 1:  # the up rows
                        up = row >= fx.Int32(NO)
                        row = row + up.select(fx.Int32(N - NO), fx.Int32(0))
                    dst = fx.Int32(st * STAGE + op * IA * 1024) + i * fx.Int32(1024)
                    fx.copy(
                        dma,
                        fx.slice(buf, (None, voff[key])),
                        fx.make_view(
                            fx.add_offset(lds_i8, rbase + dst), fx.make_layout(1, 1)
                        ),
                        soffset=k0 + row * fx.Int32(K * 2),
                    )
            rocdl.asyncmark()

        # a lane's fragment of step s in stage 0: its first row tile of A, of B
        rd = [
            rbase
            + ln * fx.Int32(CPR * 16)
            + ((fx.Int32(4 * s) + lg) ^ (ln // fx.Int32(RG))) * fx.Int32(16)
            for s in range(STEPS)
        ]
        tile_b = CPR * 256  # bytes of 16 staged rows
        ra = [v + wm * fx.Int32(TM * tile_b) for v in rd] if MW > 1 else rd
        NT = TN // 2 if act and G > 1 else TN  # B tiles in a row (gate, then up)
        rb = [v + wn * fx.Int32(NT * tile_b) for v in rd] if NW > 1 else rd

        def frag(base, off):
            return lds_vec_load(
                lds, base + fx.Int32(off), T.vec(8, T.bf16), fx.BFloat16, align=16
            )

        def frags(st, s):
            o = st * STAGE
            af = [frag(ra[s], o + t * tile_b) for t in range(TM)]
            o += BM * KC * 2
            bf = [
                frag(rb[s], o + (u % NT) * tile_b + (u // NT) * NO * KC * 2)
                for u in range(TN)
            ]
            return af, bf

        def mul(acc, af, bf):
            # operands swapped: a lane holds row ln, four columns from 4 lg
            for t in range(TM):
                for u in range(TN):
                    v = [bf[u], af[t], acc[t * TN + u], 0, 0, 0]
                    acc[t * TN + u] = Vec(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, v))

        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range(TM * TN)]
        if G == 1:
            # a ring a wave: no barrier, a stage is refilled as soon as it is read
            for j in range(ST):
                issue(j, j)
            for j in range(CH):
                rocdl.wait_asyncmark(min(CH, j + ST) - 1 - j)
                fr = [frags(j % ST, s) for s in range(STEPS)]
                if j + ST < CH:
                    rocdl.s_waitcnt(lgkmcnt=0)
                    issue(j + ST, j % ST)
                for af, bf in fr:
                    mul(acc, af, bf)
                rocdl.sched_barrier(0)
        else:
            # a barrier a chunk: every wave has read chunk j - 1 and landed its share of chunk j
            per_wave = (IA + IB) // G

            def chunk(acc, j, st, younger, refill):
                _wait_stage(younger * per_wave)
                if refill:
                    issue(j + (ST - 1), (st + ST - 1) % ST)
                for s in range(STEPS):
                    mul(acc, *frags(st, s))

            for j in range(ST - 1):
                issue(j, j)
            nit = (CH - ST + 1) // ST

            def body(it, acc):
                for q in range(ST):
                    chunk(acc, it * fx.Int32(ST) + fx.Int32(q), q, ST - 2, True)
                return acc

            acc = steady(body, nit, acc)
            for j in range(nit * ST, CH):
                chunk(acc, j, j % ST, min(CH - 1, j + ST - 2) - j, j + ST - 1 < CH)

        cbuf = ptr_buf_tensor(
            c,
            fx.BFloat16,
            unit_elems=4 if KW == 1 else 8,
            num_records_bytes=rows * fx.Int32(N * 2),
        )
        store = _store_ring if KW == 1 else _reduce_ring
        args = lds, tid, lane, wm, wn, wk, row0, n * fx.Int32(NO)
        if KSP == 1:
            store(cbuf, acc, *args)
        else:
            _split(cbuf, acc, args, part, m * fx.Int32(NU) + n, k, wave)

    @comm_ops.traced
    def _split(cbuf, acc, args, part, tile_i, k, wave):
        # each part adds up its own share of the tile, every KSP-th output tile (gate with up) from its k-th: the other
        # shares' fp32 sums go to the scratch, a lane's four at 16 bytes; once every part has stored, a share is this
        # part's sums, then the next parts' in turn (one order whoever is late)
        NT = TN // 2 if act else TN
        pairs = [
            [t * TN + u] + ([t * TN + NT + u] if act else [])
            for t in range_constexpr(TM)
            for u in range_constexpr(NT)
        ]
        lds, tid, lane = args[:3]
        na, one = len(acc), BM * BN // 4
        cnt = fx.Int64(part) + fx.Int64(tile_i) * fx.Int64(4)
        base = fx.Int64(part) + fx.Int64(PART_HEAD)
        sums = ptr_buf_tensor(
            base + fx.Int64(tile_i) * fx.Int64(16 * one * KSP),
            fx.Float32,
            unit_elems=4,
            num_records_bytes=16 * one * KSP,
        )

        def at(i):
            return (wave * fx.Int32(na) + fx.Int32(i)) * fx.Int32(64) + lane

        for p in range_constexpr(len(pairs)):
            mine = k == fx.Int32(p % KSP)
            for i in pairs[p]:
                ix = mine.select(
                    fx.Int32(one * KSP), k * fx.Int32(one) + at(i)
                )  # its own: past the end
                buf_copy_store(
                    sums, ix, acc[i], fx.Float32, unit_elems=4, cache_modifier=part_cm
                )
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            # a call adds 4 to a tile's count, whatever its parts
            old = fx.Int32(comm_ops.atomic_add_agent(cnt, fx.Int32(4 // KSP)))
            comm_ops.spin_until_ge_i32_agent(
                cnt, (old & fx.Int32(-4)) + fx.Int32(4), sleep=False
            )
        fx.barrier()
        asm = "buffer_inv sc0\ns_waitcnt vmcnt(0)"
        llvm.inline_asm(None, [], asm, "~{memory}", has_side_effects=True)
        ns = -(-len(pairs) // KSP)
        got = []
        for q in range_constexpr(ns):
            for c in range_constexpr(len(pairs[0])):
                # the share's q-th output tile: pair q KSP + k (past the last: loads and stores nothing)
                own, ai = None, None
                for z in range_constexpr(KSP):
                    p = q * KSP + z
                    if p < len(pairs):
                        a_, i_ = acc[pairs[p][c]], at(pairs[p][c])
                        hit = k == fx.Int32(z)
                        own = a_ if own is None else Vec(hit.select(a_, own))
                        ai = i_ if ai is None else hit.select(i_, ai)
                past = fx.Int32(q * KSP) + k >= fx.Int32(len(pairs))
                more = []
                for z in range_constexpr(1, KSP):
                    o = (k + fx.Int32(z)) & fx.Int32(KSP - 1)
                    ix = past.select(fx.Int32(one * KSP), o * fx.Int32(one) + ai)
                    more.append(Vec(buf_copy_load(sums, ix, fx.Float32, unit_elems=4)))
                got.append((own, more))
        out = []
        for own, more in got:
            v = own
            for m in more:
                v = v + m
            out.append(v)
        _store_share(cbuf, out, len(pairs), k, *args)

    def _store_share(cbuf, acc, np_, k, lds, tid, lane, wm, wn, wk, row0, n0):
        # _store_ring for the output tiles k, k + KSP, ..
        NT, w = (TN // 2, 2) if act else (TN, 1)
        ln, lg = lane % fx.Int32(16), lane // fx.Int32(16)
        for q in range(len(acc) // w):
            p = fx.Int32(q * KSP) + k
            t, u = p // fx.Int32(NT), p % fx.Int32(NT)
            v = _act4(acc[q * w], acc[q * w + 1]) if act else acc[q]
            row = (wm * fx.Int32(TM) + t) * fx.Int32(16) + ln
            col = ((wn * fx.Int32(NT) + u) * fx.Int32(4) + lg) * fx.Int32(4)
            idx = ((row0 + row) * fx.Int32(N) + n0 + col) // fx.Int32(4)
            idx = (p < fx.Int32(np_)).select(idx, fx.Int32(1 << 27))
            buf_copy_store(
                cbuf, idx, v.to(fx.BFloat16), fx.BFloat16, unit_elems=4, **cm
            )

    def _store_ring(cbuf, acc, lds, tid, lane, wm, wn, wk, row0, n0):
        # every wave its own columns, four a lane
        NT = TN // 2 if act else TN
        ln, lg = lane % fx.Int32(16), lane // fx.Int32(16)
        for t in range(TM):
            row = (wm * fx.Int32(TM) + fx.Int32(t)) * fx.Int32(16) + ln
            for u in range(NT):
                v = acc[t * TN + u]
                if act:
                    v = _act4(v, acc[t * TN + NT + u])
                col = ((wn * fx.Int32(NT) + fx.Int32(u)) * fx.Int32(4) + lg) * fx.Int32(
                    4
                )
                idx = ((row0 + row) * fx.Int32(N) + n0 + col) // fx.Int32(4)
                out = v.to(fx.BFloat16)
                buf_copy_store(cbuf, idx, out, fx.BFloat16, unit_elems=4, **cm)

    def _reduce_ring(cbuf, acc, lds, tid, lane, wm, wn, wk, row0, n0):
        # the kw partials through LDS: tile (t, u) of the workgroup's at 1024 (t TN' + u), a lane 16 bytes
        TNA = TN * NW
        NTW = TN // 2 if act and G > 1 else TN
        for t in range(TM):
            for u in range(TN):
                uu = wn * fx.Int32(NTW) + fx.Int32(u % NTW + u // NTW * (NO // 16))
                tt = wm * fx.Int32(TM) + fx.Int32(t)
                off = (tt * fx.Int32(TNA) + uu) * fx.Int32(1024) + lane * fx.Int32(16)
                off = wk * fx.Int32(WB) + off
                ptr = lds_typed_ptr(lds, T.f32, align=16, byte_offset=off)
                fx.ptr_store(acc[t * TN + u], ptr)
        fx.barrier()
        NG = NO // 8  # 8-column groups; 16 lanes take one group of 16 rows
        slots, threads = TM * MW * 16 * NG, G * KW * 64
        for base in range(0, slots, threads):
            sl = tid + fx.Int32(base)
            gr, r = sl // fx.Int32(16), sl % fx.Int32(16)
            t = gr // fx.Int32(NG)
            g8 = gr - t * fx.Int32(NG)

            def half(col0, q):
                # fp32x4 sums of columns col0 + 4 q ..
                col = fx.Int32(col0) + g8 * fx.Int32(8)
                off = (
                    (t * fx.Int32(TNA) + col // fx.Int32(16)) * fx.Int32(1024)
                    + (col % fx.Int32(16)) // fx.Int32(4) * fx.Int32(256)
                    + r * fx.Int32(16)
                    + fx.Int32(q * 256)
                )
                tot = None
                for w in range(KW):
                    at = off + fx.Int32(w * WB)
                    v = Vec(lds_vec_load(lds, at, T.f32x4, fx.Float32, align=16))
                    tot = v if tot is None else tot + v
                return tot

            v = [half(0, q) for q in range(2)]
            if act:
                v = [_act4(v[q], half(NO, q)) for q in range(2)]
            v = [x.to(fx.BFloat16) for x in v]
            v = [v[q][i] for q in range(2) for i in range(4)]
            row = t * fx.Int32(16) + r
            idx = ((row0 + row) * fx.Int32(N) + n0) // fx.Int32(8) + g8
            ok = (sl < fx.Int32(slots)) & (row < fx.Int32(BM))
            # past the call's rows: dropped by the bounds
            idx = ok.select(idx, fx.Int32(1 << 26))
            out = Vec.from_elements(v, fx.BFloat16)
            buf_copy_store(cbuf, idx, out, fx.BFloat16, unit_elems=8, **cm)

    return run


def _wait_stage(younger: int):
    """This wave's DMAs but the ``younger`` last landed, its LDS reads done, then the workgroup's barrier."""
    asm = f"s_waitcnt vmcnt({younger}) lgkmcnt(0)\ns_barrier"
    llvm.inline_asm(None, [], asm, "~{memory}", has_side_effects=True)


def _build_gemm1(*, hidden: int, inter: int, tile: RingTile):
    """``launch(x, w1, q, part, rows, units, stream)``: GEMM1 with the activation, every unit of ``rows`` rows a workgroup
    of its own."""
    threads, ks = tile.mw * tile.nw * tile.kw * 64, tile.ks
    size, units = ring_bytes(tile) * tile.kw, units_of(1, inter, True, tile) // ks
    unit = _ring_unit(K=hidden, N=inter, act=True, tile=tile)

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int8, size, 1024]

    @flyc.kernel(name="mega_moe_shared_bf16_gemm1", known_block_size=[threads, 1, 1])
    def k(x: fx.Int64, w1: fx.Int64, q: fx.Int64, part: fx.Int64, rows: fx.Int32):
        lds = fx.SharedAllocator().allocate(Lds).peek()
        mnk = _unit(uniform_i32(fx.block_idx.x), units, ks)
        base = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        unit(base, lds.buf.ptr, x, w1, q, rows, *mnk, part=part)

    attrs = {
        "rocdl.waves_per_eu": 2,
        "rocdl.flat_work_group_size": f"{threads},{threads}",
        # with AGPRs a wave's registers split 128 / 128 and the K loops copy or spill
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }

    @flyc.jit
    def launch(
        x: fx.Int64,
        w1: fx.Int64,
        q: fx.Int64,
        part: fx.Int64,
        rows: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        k(x, w1, q, part, rows, value_attrs=attrs).launch(
            grid=(n, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return set_slp_vectorize_once_used(launch, False)


# --- the quad tile ------------------------------------------------------------------------------------------------


def _bf16_buf(addr, nbytes=None):
    return fx.logical_divide(
        ptr_buf_tensor(addr, fx.BFloat16, num_records_bytes=nbytes),
        fx.make_layout(1, 1),
    )


@comm_ops.traced
def _quad(lds, a_div, b_div, a0, a1, b0, b1, K, BM, BN):
    """One BM x BN tile: gemm_ar's 8-wave BF16 pipeline (its waits: ``kernels_fused_bf16``), the steady steps rolled two
    at a time (LDS buffers back in place). ``a0`` .. ``b1``: element offsets of the A and B halves' first rows. Returns
    (c00, c01, c10, c11)."""
    BF = fx.BFloat16.ir_type
    NTA, NTB = BM // 64, BN // 128
    NA, NB = BM // 128, BN // 128  # LDS load steps of a half
    KI = K // BLOCK_K
    NIT = (KI - 2) // 2
    tid = opaque_i32(fx.thread_idx.x)
    lane, wave = tid % fx.Int32(64), tid // fx.Int32(64)
    wave_m, wave_n = wave // fx.Int32(4), wave % fx.Int32(4)
    mfma = _SwappedMfma(MfmaBf16(NTB, NTA))
    NACC = NTA * NTB
    offs = compute_global_swizzle_bf16(lane, wave, K, max(NA, NB))
    ag, bg = G2SLoader(a_div, offs, NA, BF, wave), G2SLoader(b_div, offs, NB, BF, wave)
    ar, br = S2RLoaderBf16(wave_m, NTA), S2RLoaderBf16(wave_n, NTB)
    ar.lane_id = br.lane_id = lane
    BK = BLOCK_K

    def kstep(k, accs, bufs):
        c00, c01, c10, c11 = accs
        ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
        b0f, a0f = br.load(bc0), ar.load(ac0)
        ag.load(an1, a1 + (k + 1) * BK)
        read_done_barrier()
        c00 = mfma.call(a0f, b0f, c00)
        b1f = br.load(bc1)
        bg.load(bc0, b0 + (k + 2) * BK)
        rocdl.s_barrier()
        c01 = mfma.call(a0f, b1f, c01)
        a1f = ar.load(ac1)
        ag.load(ac0, a0 + (k + 2) * BK)
        rocdl.s_barrier()
        c10 = mfma.call(a1f, b0f, c10)
        bg.load(bc1, b1 + (k + 2) * BK)
        wait_barrier(min(2 * NA + NB, NA + 2 * NB))
        c11 = mfma.call(a1f, b1f, c11)
        return (c00, c01, c10, c11), (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)

    bufs = (
        lds.A_cur_0,
        lds.A_cur_1,
        lds.A_next_0,
        lds.A_next_1,
        lds.B_cur_0,
        lds.B_cur_1,
        lds.B_next_0,
        lds.B_next_1,
    )
    ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
    bg.load(bc0, b0)
    ag.load(ac0, a0)
    bg.load(bc1, b1)
    ag.load(ac1, a1)
    if wave_m == fx.Int32(1):
        rocdl.s_barrier()
    wait_barrier(NA + NB)
    bg.load(bn0, b0 + BK)
    ag.load(an0, a0 + BK)
    bg.load(bn1, b1 + BK)
    wait_barrier(NA + 2 * NB)

    init = [mfma.zero_value for _ in range_constexpr(4 * NACC)]
    # an opaque trip count keeps the loop rolled
    for it, state in range(0, opaque_uniform(fx.Int32(NIT)), 1, init=init):
        cs = [Vec(v) for v in state]
        accs, lb = tuple(cs[q * NACC : (q + 1) * NACC] for q in range(4)), bufs
        for j in range_constexpr(2):
            accs, lb = kstep(fx.Int32(it) * fx.Int32(2) + fx.Int32(j), accs, lb)
        state = yield [v for q in accs for v in q]
    cs = [Vec(v) for v in state]
    accs = tuple(cs[q * NACC : (q + 1) * NACC] for q in range(4))
    c00, c01, c10, c11 = accs
    ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs

    b0f, a0f = br.load(bc0), ar.load(ac0)
    rocdl.s_barrier()
    c00 = mfma.call(a0f, b0f, c00)
    b1f = br.load(bc1)
    rocdl.s_barrier()
    c01 = mfma.call(a0f, b1f, c01)
    a1f = ar.load(ac1)
    ag.load(an1, a1 + (KI - 1) * BK)
    wait_barrier(0)
    c10 = mfma.call(a1f, b0f, c10)
    b0f = br.load(bn0)
    rocdl.s_barrier()
    c11 = mfma.call(a1f, b1f, c11)

    a0f = ar.load(an0)
    rocdl.s_barrier()
    c00 = mfma.call(a0f, b0f, c00)
    b1f = br.load(bn1)
    rocdl.s_barrier()
    c01 = mfma.call(a0f, b1f, c01)
    a1f = ar.load(an1)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    c10 = mfma.call(a1f, b0f, c10, set_prio=False)
    c11 = mfma.call(a1f, b1f, c11, set_prio=False)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    # close the prologue's half-wave barrier pairing (gemm_ar kernels_fused)
    if wave_m == fx.Int32(0):
        rocdl.s_barrier()
    return c00, c01, c10, c11


def _quad_store(accs, c, rows, row0, col0, N, BM, BN, act, cm=0):
    """The quadrants as BF16 rows of ``c``: a lane's four columns, or (``BN`` 256) the four of each of its two N tiles as
    one 16-byte store (``_permlane16_swap``)."""
    NTA, NTB = BM // 64, BN // 128
    UNIT = 4 * NTB
    tid = opaque_i32(fx.thread_idx.x)
    lane, wave = tid % fx.Int32(64), tid // fx.Int32(64)
    wave_m, wave_n = wave // fx.Int32(4), wave % fx.Int32(4)
    ln, lg = lane % fx.Int32(16), lane // fx.Int32(16)
    cbuf = ptr_buf_tensor(
        c, fx.BFloat16, unit_elems=UNIT, num_records_bytes=rows * fx.Int32(N * 2)
    )
    idx = _SwappedMfma(MfmaBf16(NTB, NTA)).idx
    c00, c01, c10, c11 = accs
    if act:
        halves = [
            (h, 0, [_act4(g[i], u[i]) for i in range(NTA * NTB)])
            for h, (g, u) in enumerate(((c00, c01), (c10, c11)))
        ]
    else:
        halves = [(0, 0, c00), (0, 1, c01), (1, 0, c10), (1, 1, c11)]
    for hm, hn, acc in halves:
        for ti in range(NTA):
            row = (
                row0
                + fx.Int32(hm * (BM // 2) + ti * 16)
                + wave_m * fx.Int32(NTA * 16)
                + ln
            )
            d = [Vec(acc[idx(ti, tj)]).to(fx.BFloat16) for tj in range(NTB)]
            if NTB == 1:
                out, col = d[0], wave_n * fx.Int32(16) + lg * fx.Int32(4)
            else:
                d = [v.bitcast(fx.Int32) for v in d]
                p, q = _permlane16_swap(d[0][0], d[1][0])
                r, s = _permlane16_swap(d[0][1], d[1][1])
                out = Vec.from_elements([p, r, q, s], fx.Int32).bitcast(fx.BFloat16)
                col = (
                    wave_n * fx.Int32(32)
                    + (lg % fx.Int32(2)) * fx.Int32(16)
                    + (lg // fx.Int32(2)) * fx.Int32(8)
                )
            col = col0 + fx.Int32(hn * (BN // 2)) + col
            buf_copy_store(
                cbuf,
                (row * fx.Int32(N) + col) // fx.Int32(UNIT),
                out,
                fx.BFloat16,
                unit_elems=UNIT,
                cache_modifier=cm,
            )


class SideSpec(NamedTuple):
    """The shared expert as units inside the routed launch's workgroups of 4 waves (the small-path kernel's ``side``)."""

    hidden: int
    inter: int
    g1: RingTile | None  # None: a launch before the routed one
    g2: RingTile

    @property
    def lds_bytes(self) -> int:
        return max(ring_bytes(t) * t.kw for t in (self.g1, self.g2) if t)

    def tile(self, act: bool) -> RingTile:
        return self.g1 if act else self.g2

    def units(self, act: bool, rows: int) -> int:
        return units_of(rows, self.inter if act else self.hidden, act, self.tile(act))

    def count(self, act: bool, rows):
        """Units of ``rows`` (i32) rows."""
        bm = self.tile(act).bm
        n = (rows + fx.Int32(bm - 1)) // fx.Int32(bm)
        return n * fx.Int32(self.units(act, 1))

    def runner(self, act: bool, out_cm=0):
        """``run(lds, lds_i8, a, b, c, rows, u)``: unit ``u``."""
        t = self.tile(act)
        assert t.mw * t.nw * t.kw == 4, "a workgroup of 4 waves"
        K, N = (self.hidden, self.inter) if act else (self.inter, self.hidden)
        unit = _ring_unit(
            K=K, N=N, act=act, tile=t, out_cm=out_cm, part_cm=WRITE_THROUGH
        )

        def run(lds, lds_i8, a, b, c, rows, u, part=None):
            mnk = _unit(uniform_i32(u), self.units(act, 1) // t.ks, t.ks)
            unit(lds, lds_i8, a, b, c, rows, *mnk, part=part)

        return run


def units_of(rows: int, N: int, act: bool, tile) -> int:
    """Workgroups of a GEMM of ``rows`` rows and ``N`` output columns."""
    ks = tile.ks if isinstance(tile, RingTile) else 1
    return -(-rows // tile.bm) * (N // (tile.bn // 2 if act else tile.bn)) * ks


# --- the phase inside the op's kernel -----------------------------------------------------------------------------

#: state (int32): [GEMM1 XCD queues' tickets, GEMM2 XCD queues' tickets | pad][GEMM1 units done per row block]
PH_W0 = 32
#: ctx (int64) per workgroup: x, rows, out, w1, w2, front budget, middle on, the middle's deferred GEMM2 ticket + 1
PH_CTX_W = 8
#: state words: the GEMM1 queues' tickets, the GEMM2 queues', the front units taken an XCD
_FQ = 2 * XCDS


def phase_words(max_tok: int, bm: int) -> int:
    return PH_W0 + -(-int(max_tok) // bm)


def make_phase(
    *,
    hidden: int,
    inter: int,
    max_tok: int,
    state: int,
    ctx: int,
    q: int,
    tile: QuadTile,
    tile2: QuadTile,
    front: bool,
):
    """The shared expert as a phase of the op's big-path kernel (``fused``): workgroups 1.. take its units
    by ticket after their GEMM2 phase, before the grid barrier. GEMM1 units (a ``tile`` of rows x activation columns, the
    activation in the epilogue, written through to ``q``) from 8 queues, one per XCD (column units ``c % 8``), then
    GEMM2 units into the call's shared output from 8 such queues, each behind its row block's GEMM1 count (thread 0
    adds after the stores retired; the waiting unit spins with system-scope loads). ``state``: ``phase_words`` int32,
    zero between calls (the kernel zeroes it behind the grid barrier); ``ctx``: ``PH_CTX_W`` int64 a workgroup; ``q``: bf16
    activation rows of a pass. ``tile2``: GEMM2's tile, its rows a divisor of GEMM1's. ``front``
    (a build with the GEMM1 phase's hook, ``front(lds, bid)``): the first workers of each XCD to reach their first
    routed tile, up to the call's front budget, first take one GEMM1 unit of their XCD's queue, so the shared GEMM1
    starts with the call. Returns the phase as ``fused.compile_fused`` takes it."""
    H, NI = int(hidden), int(inter)
    BM, BN = tile
    BM2, BN2 = tile2
    NO1 = BN // 2
    NC1, NC2 = NI // NO1, H // BN2
    assert (
        NC1 >= XCDS
        and NC2 >= XCDS
        and H % (2 * BLOCK_K) == 0
        and NI % (2 * BLOCK_K) == 0
        and BM % BM2 == 0
    )
    STATE, Q = int(state), int(q)
    # one struct for both tiles: a smaller tile uses the start of each buffer
    A_LDS, B_LDS = max(BM, BM2) // 2 * BLOCK_K, max(BN, BN2) // 2 * BLOCK_K

    @fx.struct
    class PhaseLds:
        A_cur_0: fx.Array[fx.BFloat16, A_LDS, 16]
        A_cur_1: fx.Array[fx.BFloat16, A_LDS, 16]
        A_next_0: fx.Array[fx.BFloat16, A_LDS, 16]
        A_next_1: fx.Array[fx.BFloat16, A_LDS, 16]
        B_cur_0: fx.Array[fx.BFloat16, B_LDS, 16]
        B_cur_1: fx.Array[fx.BFloat16, B_LDS, 16]
        B_next_0: fx.Array[fx.BFloat16, B_LDS, 16]
        B_next_1: fx.Array[fx.BFloat16, B_LDS, 16]
        W_lds: fx.Array[fx.Int32, 4, 16]

    ph = phase_ops(state, ctx, PH_CTX_W)

    @comm_ops.traced
    def entry(bid, call):
        """thread 0, at the kernel's entry: ``call.sh_x`` = x | rows << 48, ``call.sh_out`` = the bf16 output rows | front
        budget << 48 (front units an XCD) | middle << 56; no W1: no rows."""
        x_rows, out, (w1, _, w2, _) = call.sh_x, call.sh_out, call.w
        rows = (fx.Int64(x_rows) >> fx.Int64(48)) & fx.Int64(0xFFFF)
        m48 = fx.Int64((1 << 48) - 1)
        vals = (fx.Int64(x_rows) & m48, rows, fx.Int64(out) & m48, w1, w2, (fx.Int64(out) >> fx.Int64(48)) & fx.Int64(0xFF),
                (fx.Int64(out) >> fx.Int64(56)) & fx.Int64(1), fx.Int64(0))  # fmt: skip
        for k, v in enumerate(vals):
            ph.put(bid, k, v)
        if fx.Int64(w1) == fx.Int64(0):
            ph.put(bid, 1, 0)

    @comm_ops.traced
    def _g1(lds, bid, rows, r, c):
        x, w1 = ph.get(bid, 0), ph.get(bid, 3)
        row0, col0 = r * fx.Int32(BM), c * fx.Int32(NO1)
        accs = _quad(
            lds, _bf16_buf(x, rows * fx.Int32(H * 2)), _bf16_buf(w1), row0 * fx.Int32(H),
            (row0 + fx.Int32(BM // 2)) * fx.Int32(H), col0 * fx.Int32(H), (fx.Int32(NI) + col0) * fx.Int32(H), H, BM, BN,
        )  # fmt: skip
        _quad_store(
            accs, fx.Int64(Q), rows, row0, col0, NI, BM, BN, True, cm=WRITE_THROUGH
        )
        ph.publish(fx.Int32(PH_W0) + r)

    @comm_ops.traced
    def _g2(lds, bid, rows, r, n):
        # GEMM2 row block r (BM2 rows) inside GEMM1 row block r // (BM / BM2)
        ph.wait(fx.Int32(PH_W0) + r // fx.Int32(BM // BM2), fx.Int32(NC1))
        out, w2 = ph.get(bid, 2), ph.get(bid, 4)
        row0, col0 = r * fx.Int32(BM2), n * fx.Int32(BN2)
        accs = _quad(
            lds, _bf16_buf(fx.Int64(Q), rows * fx.Int32(NI * 2)), _bf16_buf(w2), row0 * fx.Int32(NI),
            (row0 + fx.Int32(BM2 // 2)) * fx.Int32(NI), col0 * fx.Int32(NI), (col0 + fx.Int32(BN2 // 2)) * fx.Int32(NI),
            NI, BM2, BN2,
        )  # fmt: skip
        _quad_store(accs, out, rows, row0, col0, H, BM2, BN2, False)

    @comm_ops.traced
    def run(lds, bid):
        """A workgroup >= 1, after its GEMM2 phase: GEMM1 units until every GEMM1 queue is empty, then GEMM2 units."""
        rows = fx.Int32(ph.get(bid, 1))
        nrb = (rows + fx.Int32(BM - 1)) // fx.Int32(BM)
        nrb2 = (rows + fx.Int32(BM2 - 1)) // fx.Int32(BM2)
        wl = fx.Int32(fx.ptrtoint(lds.W_lds.ptr))
        xcd = fx.Int32(bid) % fx.Int32(XCDS)
        for k in range(0, XCDS, 1):
            x = (xcd + fx.Int32(k)) % fx.Int32(XCDS)
            k1 = columns_of(NC1, x)
            u_ = ph.take(wl, x)
            while u_ < nrb * k1:
                r = u_ // k1
                _g1(lds, bid, rows, r, x + (u_ - r * k1) * fx.Int32(XCDS))
                u_ = ph.take(wl, x)
        # the middle's ticket whose row block was not complete (every GEMM1 ticket is taken now: its wait ends)
        pend = fx.Int32(ph.get(bid, 7)) - fx.Int32(1)
        if pend >= fx.Int32(0):
            k2 = columns_of(NC2, xcd)
            r = pend // k2
            _g2(lds, bid, rows, r, xcd + (pend - r * k2) * fx.Int32(XCDS))
        for k in range(0, XCDS, 1):
            x = (xcd + fx.Int32(k)) % fx.Int32(XCDS)
            k2 = columns_of(NC2, x)
            v_ = ph.take(wl, fx.Int32(XCDS) + x)
            while v_ < nrb2 * k2:
                r = v_ // k2
                _g2(lds, bid, rows, r, x + (v_ - r * k2) * fx.Int32(XCDS))
                v_ = ph.take(wl, fx.Int32(XCDS) + x)

    @comm_ops.traced
    def front_unit(lds, bid):
        """A worker before its first routed tile: one GEMM1 unit of its XCD's queue if it is one of the XCD's first
        ``front`` workers and the queue has one."""
        # the entry's words are this workgroup's own stores: retired before they are read back
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        rows = fx.Int32(ph.get(bid, 1))
        budget = fx.Int32(ph.get(bid, 5))
        nrb = (rows + fx.Int32(BM - 1)) // fx.Int32(BM)
        x = fx.Int32(bid) % fx.Int32(XCDS)
        k1 = columns_of(NC1, x)
        if (nrb > fx.Int32(0)) & (budget > fx.Int32(0)):
            wl = fx.Int32(fx.ptrtoint(lds.W_lds.ptr))
            # thread 0: a front place of this XCD, then (if one was left) a ticket of its GEMM1 queue
            fx.barrier()
            if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                c_ = comm_ops.atomic_add_agent(ph.at(fx.Int32(_FQ) + x), fx.Int32(1))
                t_ = fx.Int32(1 << 30)
                if fx.Int32(c_) < budget:
                    t_ = fx.Int32(comm_ops.atomic_add_agent(ph.at(x), fx.Int32(1)))
                fx.ptr_store(fx.Int32(t_), lds_typed_ptr(wl, T.i32))
            fx.barrier()
            u_ = lds_word(wl)
            if u_ < nrb * k1:
                r = u_ // k1
                _g1(lds, bid, rows, r, x + (u_ - r * k1) * fx.Int32(XCDS))
            fx.barrier()

    @comm_ops.traced
    def middle_unit(lds, bid):
        """A worker between its GEMM1 and GEMM2 phases (the call's middle flag): one GEMM2 unit of its XCD's queue if
        the queue's next one looks complete (one look at its row block's count); a ticket whose row block turns out
        not complete goes to the tail."""
        rows = fx.Int32(ph.get(bid, 1))
        on = fx.Int32(ph.get(bid, 6))
        nrb2 = (rows + fx.Int32(BM2 - 1)) // fx.Int32(BM2)
        x = fx.Int32(bid) % fx.Int32(XCDS)
        k2 = columns_of(NC2, x)
        if (on != fx.Int32(0)) & (nrb2 > fx.Int32(0)):
            wl = fx.Int32(fx.ptrtoint(lds.W_lds.ptr))
            fx.barrier()
            if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                t_ = fx.Int32(1 << 30)
                h_ = fx.Int32(
                    comm_ops.load_i32_global_system(ph.at(fx.Int32(XCDS) + x))
                )
                if h_ < nrb2 * k2:
                    c_ = fx.Int32(
                        comm_ops.load_i32_global_system(
                            ph.at(fx.Int32(PH_W0) + (h_ // k2) // fx.Int32(BM // BM2))
                        )
                    )
                    if c_ >= fx.Int32(NC1):
                        t_ = fx.Int32(
                            comm_ops.atomic_add_agent(
                                ph.at(fx.Int32(XCDS) + x), fx.Int32(1)
                            )
                        )
                        if t_ < nrb2 * k2:
                            c2_ = fx.Int32(
                                comm_ops.load_i32_global_system(
                                    ph.at(
                                        fx.Int32(PH_W0)
                                        + (t_ // k2) // fx.Int32(BM // BM2)
                                    )
                                )
                            )
                            if c2_ < fx.Int32(NC1):
                                # not complete: the tail runs it, after this workgroup's GEMM1 queues are empty
                                ph.put(bid, 7, t_ + fx.Int32(1))
                                t_ = fx.Int32(1 << 30)
                fx.ptr_store(fx.Int32(t_), lds_typed_ptr(wl, T.i32))
            fx.barrier()
            v_ = lds_word(wl)
            if v_ < nrb2 * k2:
                r = v_ // k2
                _g2(lds, bid, rows, r, x + (v_ - r * k2) * fx.Int32(XCDS))
            fx.barrier()

    return SimpleNamespace(
        storage=PhaseLds,
        entry=entry,
        stash=None,
        front=front_unit if front else None,
        middle=middle_unit,
        run=run,
        words=phase_words(max_tok, BM),
        state=STATE,
    )


# --- the op's side ------------------------------------------------------------------------------------------------


def build_phase_launch(phase, num_cu: int):
    """``phase`` (``make_phase``, no front) as a launch of its own on every workgroup: ``launch(x | rows << 48, out, w1,
    w2, stream)``, GEMM1 then GEMM2 units by ticket. Its counters must be zero at the start; the caller zeroes them
    after it."""

    @flyc.kernel(name="mega_moe_shared_bf16", known_block_size=[512, 1, 1])
    def k(x_rows: fx.Int64, out: fx.Int64, w1: fx.Int64, w2: fx.Int64):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        lds = fx.SharedAllocator().allocate(phase.storage).peek()
        if tid == fx.Int32(0):
            phase.entry(
                bid, SimpleNamespace(sh_x=x_rows, sh_out=out, w=(w1, None, w2, None))
            )
            rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        phase.run(lds, bid)

    @flyc.jit
    def launch(
        x_rows: fx.Int64, out: fx.Int64, w1: fx.Int64, w2: fx.Int64, stream: fx.Stream
    ):
        k(
            x_rows,
            out,
            w1,
            w2,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(num_cu, 1, 1), block=(512, 1, 1), stream=stream)

    return set_slp_vectorize_once_used(launch, False)


#: the big path: a pass of up to this many tokens a rank (its largest count) computes the shared expert in the op's kernel;
#: a larger one runs both shared GEMMs in one launch before it, with this pair of tiles
FUSE_TO = 3072
ALONE_TILES = QuadTile(256, 256), QuadTile(256, 256)
#: (passes up to, (GEMM1, GEMM2 tile)) in the op's kernel
PHASE_TILES = (
    (512, (QuadTile(256, 256), QuadTile(128, 128))),
    (1 << 30, (QuadTile(256, 256), QuadTile(256, 256))),
)
#: (passes up to, GEMM1 units an XCD that its first workers take before their first routed tile)
FRONT_UNITS = ((1024, 32), (1 << 30, 24))
#: (passes up to, whether a worker takes a GEMM2 unit between its routed GEMM1 and GEMM2 phases)
MIDDLE_UNITS = ((512, 0), (1024, 1), (1 << 30, 0))


class SharedBf16:
    """The BF16 shared expert of one op: its launches, its phases in the op's kernel, and its buffers."""

    #: the largest token counts at which :meth:`phase_key` changes, plus one
    phase_steps = tuple(t + 1 for t, _ in PHASE_TILES[:-1]) + (FUSE_TO + 1,)

    def __init__(
        self, *, hidden: int, inter: int, m_max: int, rows: int, num_cu: int, device
    ):
        """``m_max``: rows of a call; ``rows``: of a pass."""
        self.hidden, self.inter = hidden, inter
        self.num_cu, self.max_rows = num_cu, rows
        bf = dict(dtype=torch.bfloat16, device=device)
        self.q = torch.empty((rows, inter), **bf)
        self.y, self._y = None, ((m_max, hidden), bf)
        self._built, self._phases = {}, {}
        # the split tiles' scratch; between launches its counts are multiples of 4
        self.part = torch.zeros(8, dtype=torch.uint8, device=device)
        for top, t in G1_TILES:
            self.fit(min(top, rows), t, None)
        # the phase's counters (zero between calls) and per-workgroup call words
        self.state = torch.zeros(
            phase_words(rows, 128), dtype=torch.int32, device=device
        )
        self.ctx = torch.zeros(num_cu * PH_CTX_W, dtype=torch.int64, device=device)

    def fit(self, rows: int, g1, g2) -> None:
        """Room in the scratch for tiles ``g1``, ``g2`` of a pass of ``rows`` rows (before the first launch)."""
        size = max(
            part_bytes(rows, n, act, t)
            for act, n, t in ((True, self.inter, g1), (False, self.hidden, g2))
        )
        if size > self.part.numel():
            self.part = torch.zeros(size, dtype=torch.uint8, device=self.part.device)

    def checked(self, w):
        """``w`` (``MegaMoeSharedWeights``) checked: this expert in BF16 on the op's device."""
        if w is None or w.fmt != "bf16":
            raise ValueError(
                "shared_hidden: expert_weights needs shared= with BF16 weights (preshuffle_shared_weights(w1, None, w2, None))"
            )
        for name, t, want in (
            ("w1", w.w1, (2 * self.inter, self.hidden)),
            ("w2", w.w2, (self.hidden, self.inter)),
        ):
            ok = (
                t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.device == self.q.device
            )
            if tuple(t.shape) != want or not ok:
                raise ValueError(
                    f"shared.{name} must be a contiguous bf16 {want} on {self.q.device}, got {t.dtype} {tuple(t.shape)} on {t.device}"
                )
        return w

    def output(self, tokens: int) -> torch.Tensor:
        """The instance's own output rows, made on first use."""
        if self.y is None:
            self.y = torch.empty(self._y[0], **self._y[1])
        return self.y[:tokens]

    def gemm1(self, x, w) -> None:
        """GEMM1 of rows ``x`` into ``q`` in a launch of its own on the current stream."""
        n = int(x.shape[0])
        tile = tile_of(G1_TILES, n)
        f = self._built.get(tile)
        if f is None:
            f = self._built[tile] = _build_gemm1(
                hidden=self.hidden, inter=self.inter, tile=tile
            )
        ptrs = (fx.Int64(t.data_ptr()) for t in (x, w.w1, self.q, self.part))
        units = units_of(n, self.inter, True, tile)
        st = fx.Stream(torch.cuda.current_stream().cuda_stream)
        _run_compiled(f, *ptrs, fx.Int32(n), fx.Int32(units), st)

    def warmup(self, w) -> None:
        """Compile GEMM1's launches of their own (their rows are zeros)."""
        x = torch.zeros((512, self.hidden), dtype=torch.bfloat16, device=self.q.device)
        for top, _ in G1_TILES:
            if top <= self.max_rows:
                self.gemm1(x[:top], w)

    def phase_key(self, bound: int) -> tuple | None:
        """The phase of a pass whose largest token count is ``bound``; None: :meth:`run_alone` before the pass."""
        return tile_of(PHASE_TILES, bound) if bound <= FUSE_TO else None

    def phase(self, tiles, front: bool = True):
        """The phase with ``tiles`` in the op's kernel (``front``) or on its own."""
        key = tiles, front
        if key not in self._phases:
            self._phases[key] = make_phase(
                hidden=self.hidden,
                inter=self.inter,
                max_tok=self.max_rows,
                state=self.state.data_ptr(),
                ctx=self.ctx.data_ptr(),
                q=self.q.data_ptr(),
                tile=tiles[0],
                tile2=tiles[1],
                front=front,
            )
        return self._phases[key]

    def phase_args(self, x, out, bound: int) -> tuple[int, int]:
        """The kernel's two words of the rows: ``x`` | rows << 48, ``out`` | front units << 48 | middle units << 56."""
        front, middle = tile_of(FRONT_UNITS, bound), tile_of(MIDDLE_UNITS, bound)
        return (
            x.data_ptr() | int(x.shape[0]) << 48,
            out.data_ptr() | front << 48 | middle << 56,
        )

    def run_alone(self, x, out, w) -> None:
        """Both GEMMs of a pass's rows in one launch on the current stream."""
        f = self._built.get("alone")
        if f is None:
            f = self._built["alone"] = build_phase_launch(
                self.phase(ALONE_TILES, front=False), self.num_cu
            )
        n = int(x.shape[0])
        if n:
            _run_compiled(
                f,
                fx.Int64(x.data_ptr() | n << 48),
                fx.Int64(out.data_ptr()),
                fx.Int64(w.w1.data_ptr()),
                fx.Int64(w.w2.data_ptr()),
                fx.Stream(torch.cuda.current_stream().cuda_stream),
            )
            self.state.zero_()  # the op's kernel expects them zero


__all__ = ["RingTile", "SharedBf16", "SideSpec"]
