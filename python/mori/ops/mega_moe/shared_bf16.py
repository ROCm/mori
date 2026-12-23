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
its epilogue. fp32 accumulation, no quantisation. As two launches of their own (``SharedBf16``), or as units inside the
op's kernels.

A workgroup computes one tile: ``bm`` rows by ``bn`` weight rows (GEMM1: ``bn / 2`` gate rows and the same up rows, so
gate and up of an output value are in one workgroup) over all of K. Tiles by rows (``G1_TILES``, ``G2_TILES``):

- :class:`RingTile`: the rows stream through an LDS ring of ``st`` stages of ``kc`` values each. ``mw`` x ``nw`` waves
  share a ring and a barrier a stage, each with its part of the tile; ``kw`` such groups split K, their fp32 partials
  summed through LDS. With one wave a group there is no barrier in the K loop (few rows: the weights are the cost).
- :class:`QuadTile`: ``gemm_ar``'s 8-wave BF16 tile, its steady K steps rolled two at a time.

One workgroup loads 45 - 55 GB/s whatever its tile: few rows want many narrow tiles, many rows large square ones, and
every size a whole number of rounds of the GPU's 256 CUs.

Rows past T read as zero and are not stored (buffer bounds), so one build of a tile serves every T.
"""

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
from ._vendor.tensor_shim import _run_compiled, buf_copy_store, ptr_buf_tensor
from .gemm2 import opaque_i32

#: in the kernel names: bump when this module or a helper it calls changes
VER = 12
#: situv2's (beta, linear beta)
SITU = (4.0, 25.0)
XCDS, CUS = 8, 256


class RingTile(NamedTuple):
    """bm rows x bn weight rows; kc K values a stage, st stages; mw x nw waves a ring, kw rings that split K."""

    bm: int
    bn: int
    kc: int
    st: int
    mw: int
    nw: int
    kw: int


class QuadTile(NamedTuple):
    bm: int
    bn: int


#: (rows up to, tile) of GEMM1 and GEMM2 as launches of their own
G1_TILES = (
    (8, RingTile(8, 16, 128, 2, 1, 1, 4)),
    (16, RingTile(16, 16, 128, 2, 1, 1, 4)),
    (32, RingTile(32, 64, 128, 3, 2, 2, 1)),
    (64, RingTile(64, 64, 64, 4, 2, 2, 1)),
    (128, RingTile(64, 96, 128, 3, 4, 1, 1)),
    (256, RingTile(128, 96, 64, 5, 4, 1, 1)),
    (1536, RingTile(128, 192, 64, 4, 2, 2, 1)),
    (1 << 30, QuadTile(256, 256)),
)
G2_TILES = (
    (8, RingTile(8, 16, 128, 2, 1, 1, 4)),
    (16, RingTile(16, 32, 128, 2, 1, 1, 4)),
    (32, RingTile(32, 32, 128, 4, 2, 2, 1)),
    (64, RingTile(64, 32, 128, 3, 2, 2, 1)),
    (128, RingTile(64, 64, 128, 5, 2, 2, 1)),
    (256, RingTile(128, 64, 128, 3, 2, 2, 1)),
    (512, RingTile(128, 128, 64, 5, 2, 2, 1)),
    (1024, QuadTile(128, 128)),
    (1 << 30, QuadTile(256, 256)),
)


def tile_of(tiles, rows: int):
    return next(t for top, t in tiles if rows <= top)


def _u32(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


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


def _unit(bid, nu):
    """(row block, column unit) of workgroup ``bid``: row blocks in order; an XCD (``bid % 8``) keeps one run of column
    units over all of them, so its L2 holds the weights the row blocks share."""
    if nu % XCDS:
        return bid // fx.Int32(nu), bid % fx.Int32(nu)
    x, j, per = bid % fx.Int32(XCDS), bid // fx.Int32(XCDS), nu // XCDS
    m = j // fx.Int32(per)
    return m, x * fx.Int32(per) + (j - m * fx.Int32(per))


# --- the ring tile ------------------------------------------------------------------------------------------------


def ring_bytes(t: RingTile) -> int:
    """LDS bytes of a K group: its ring, or its waves' fp32 partials (in the ring's place, ``kw`` > 1)."""
    part = -(-t.bm // 16) * (t.bn // 16) * 1024 if t.kw > 1 else 0
    return max(t.st * (t.bm + t.bn) * t.kc * 2, part)


def _ring_unit(*, K, N, act, tile: RingTile):
    """``run(lds, lds_i8, a, b, c, rows, m, n)``: tile (m, n) in a workgroup of ``mw nw kw`` waves."""
    BM, BN, KC, ST, MW, NW, KW = tile
    NO = BN // 2 if act else BN
    G = MW * NW  # waves sharing a ring
    CPR = KC // 8  # 16-byte chunks of a staged row
    RPI, RG = 64 // CPR, 16 // CPR  # rows of a DMA instruction, rows sharing a swizzle
    IA, IB = BM // RPI, BN // RPI  # DMA instructions of a stage
    assert KC in (32, 64, 128) and K % (KW * KC) == 0 and N % NO == 0 and NO % 8 == 0
    assert BM % RPI == 0 and NO % RPI == 0 and (BM == 8 or BM % (16 * MW) == 0)
    assert BN % (16 * NW) == 0 and IA % G == 0 and IB % G == 0
    assert G == 1 or (NO % (16 * NW) == 0 and ST > 1)
    KS, STEPS = K // KW, KC // 32
    CH = KS // KC
    ST = min(ST, CH)
    TM, TN = -(-BM // 16) // MW, BN // 16 // NW  # MFMA tiles of a wave
    STAGE, WB = (BM + BN) * KC * 2, ring_bytes(tile)
    assert WB * KW <= 160 << 10, "a CU's LDS"

    def vals(state):  # one accumulator: the loop's state is a value
        return [
            Vec(v) for v in (state if isinstance(state, (list, tuple)) else [state])
        ]

    @comm_ops.traced
    def steady(loop, nit, init):
        # an opaque trip count keeps the loop rolled
        for it, state in range(0, _u32(opaque_i32(fx.Int32(nit))), 1, init=init):
            state = yield loop(fx.Int32(it), vals(state))
        return vals(state)

    def run(lds, lds_i8, a, b, c, rows, m, n):
        dma = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        tid = opaque_i32(fx.thread_idx.x)
        lane, wave = tid % fx.Int32(64), _u32(tid // fx.Int32(64))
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
        store(cbuf, acc, lds, tid, lane, wm, wn, wk, row0, n * fx.Int32(NO))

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
                buf_copy_store(cbuf, idx, out, fx.BFloat16, unit_elems=4)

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
            buf_copy_store(cbuf, idx, out, fx.BFloat16, unit_elems=8)

    return run


def _wait_stage(younger: int):
    """This wave's DMAs but the ``younger`` last landed, its LDS reads done, then the workgroup's barrier."""
    asm = f"s_waitcnt vmcnt({younger}) lgkmcnt(0)\ns_barrier"
    llvm.inline_asm(None, [], asm, "~{memory}", has_side_effects=True)


def _build_ring(name, *, K, N, act, tile: RingTile):
    THREADS = tile.mw * tile.nw * tile.kw * 64
    NU = N // (tile.bn // 2 if act else tile.bn)
    LDS = ring_bytes(tile) * tile.kw
    unit = _ring_unit(K=K, N=N, act=act, tile=tile)
    KEY = repr((VER, K, N, act, tuple(tile)))

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int8, LDS, 1024]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k(a: fx.Int64, b: fx.Int64, c: fx.Int64, rows: fx.Int32, u0: fx.Int32):
        _ = KEY
        lds = fx.SharedAllocator().allocate(Lds).peek()
        m, n = _unit(_u32(fx.block_idx.x) + u0, NU)
        base = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        unit(base, lds.buf.ptr, a, b, c, rows, m, n)

    return _launcher(k, THREADS)


def _attrs(threads: int) -> dict:
    return {
        "rocdl.waves_per_eu": 2,
        "rocdl.flat_work_group_size": f"{threads},{threads}",
        # with AGPRs a wave's registers split 128 / 128 and the K loops copy or spill
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }


def _launcher(k, THREADS):
    """``launch(a, b, c, rows, u0, units, stream)`` of kernel ``k``: workgroups ``[u0, u0 + units)`` of the GEMM's."""

    @flyc.jit
    def launch(
        a: fx.Int64,
        b: fx.Int64,
        c: fx.Int64,
        rows: fx.Int32,
        u0: fx.Int32,
        units: fx.Int32,
        stream: fx.Stream,
    ):
        k(a, b, c, rows, u0, value_attrs=_attrs(THREADS)).launch(
            grid=(units, 1, 1), block=(THREADS, 1, 1), stream=stream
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
    for it, state in range(0, _u32(opaque_i32(fx.Int32(NIT))), 1, init=init):
        cs = [Vec(v) for v in state]
        accs, lb = tuple(cs[q * NACC : (q + 1) * NACC] for q in range(4)), bufs
        for j in range_constexpr(2):
            accs, lb = kstep(fx.Int32(it) * fx.Int32(2) + fx.Int32(j), accs, lb)
        state = yield [v for q in accs for v in q]
    cs = [Vec(v) for v in state]
    accs = tuple(cs[q * NACC : (q + 1) * NACC] for q in range(4))
    for k in range_constexpr(2 * NIT, KI - 2):
        accs, bufs = kstep(fx.Int32(k), accs, bufs)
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


def _quad_store(accs, c, rows, row0, col0, N, BM, BN, act):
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
            )


def _build_quad(name, *, K, N, act, tile: QuadTile):
    BM, BN = tile
    NO = BN // 2 if act else BN
    assert {BM, BN} <= {128, 256} and K % (2 * BLOCK_K) == 0 and N % NO == 0
    NU = N // NO
    KEY = repr((VER, K, N, act, BM, BN))
    A_LDS, B_LDS = BM // 2 * BLOCK_K, BN // 2 * BLOCK_K

    @fx.struct
    class Lds:
        A_cur_0: fx.Array[fx.BFloat16, A_LDS, 16]
        A_cur_1: fx.Array[fx.BFloat16, A_LDS, 16]
        A_next_0: fx.Array[fx.BFloat16, A_LDS, 16]
        A_next_1: fx.Array[fx.BFloat16, A_LDS, 16]
        B_cur_0: fx.Array[fx.BFloat16, B_LDS, 16]
        B_cur_1: fx.Array[fx.BFloat16, B_LDS, 16]
        B_next_0: fx.Array[fx.BFloat16, B_LDS, 16]
        B_next_1: fx.Array[fx.BFloat16, B_LDS, 16]

    @flyc.kernel(name=name, known_block_size=[512, 1, 1])
    def k(a: fx.Int64, b: fx.Int64, c: fx.Int64, rows: fx.Int32, u0: fx.Int32):
        _ = KEY
        lds = fx.SharedAllocator().allocate(Lds).peek()
        m, n = _unit(_u32(fx.block_idx.x) + u0, NU)
        row0, col0 = m * fx.Int32(BM), n * fx.Int32(NO)
        # GEMM1: B's halves are gate rows and up rows
        b1 = col0 + fx.Int32(N if act else BN // 2)
        accs = _quad(
            lds,
            _bf16_buf(a, rows * fx.Int32(K * 2)),
            _bf16_buf(b),
            row0 * fx.Int32(K),
            (row0 + fx.Int32(BM // 2)) * fx.Int32(K),
            col0 * fx.Int32(K),
            b1 * fx.Int32(K),
            K,
            BM,
            BN,
        )
        _quad_store(accs, c, rows, row0, col0, N, BM, BN, act)

    return _launcher(k, 512)


def units_of(rows: int, N: int, act: bool, tile) -> int:
    """Workgroups of a GEMM of ``rows`` rows and ``N`` output columns."""
    return -(-rows // tile.bm) * (N // (tile.bn // 2 if act else tile.bn))


def build_gemm(
    *,
    K: int,
    N: int,
    act: bool,
    tile,
):
    """``launch(a, b, c, rows, u0, units, stream)``: ``c [rows, N] = a [rows, K] b [N, K]^T``; ``act``: ``b [2 N, K]`` =
    [gate | up] and ``c`` the activation of the two products. Addresses; BF16, row-major. Workgroups ``[u0, u0 + units)``
    of ``units_of(rows, ..)``, any split of them in any order."""
    ring = isinstance(tile, RingTile)
    name = (
        f"mega_moe_bf16_{'g1' if act else 'g2'}_{'r' if ring else 'q'}"
        f"{'x'.join(map(str, tile))}_k{K}_n{N}_v{VER}"
    )
    build = _build_ring if ring else _build_quad
    return build(name, K=K, N=N, act=act, tile=tile)


# --- the op's side ------------------------------------------------------------------------------------------------


def check(w, hidden: int, inter: int, device) -> None:
    """``ValueError`` unless ``w`` (``MegaMoeSharedWeights``) is this expert in BF16 on ``device``."""
    if w is None or w.fmt != "bf16":
        raise ValueError(
            "shared_hidden: expert_weights needs shared= with BF16 weights (preshuffle_shared_weights(w1, None, w2, None))"
        )
    for name, t, want in (
        ("w1", w.w1, (2 * inter, hidden)),
        ("w2", w.w2, (hidden, inter)),
    ):
        ok = t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == device
        if tuple(t.shape) != want or not ok:
            raise ValueError(
                f"shared.{name} must be a contiguous bf16 {want} on {device}, got {t.dtype} {tuple(t.shape)} on {t.device}"
            )


class Rows:
    """One call's shared expert, ``x`` of a call of ``n`` rows a rank: its workgroups in order (GEMM1's, then GEMM2's),
    launched up to the points the op asks for."""

    fmt = "bf16"

    def __init__(self, sh, x, out, w, n: int):
        self.units, self.x, self.out, self.w = sh, x, out, w
        self.t, self.n, self.done = int(x.shape[0]), n, 0

    def run(self, upto: int) -> None:
        """The work up to ``upto`` in sixteenths of a GEMM: 16 = GEMM1, 32 = all. A GEMM's part is whole rounds of the
        GPU (256 workgroups)."""
        for g in (0, 1):
            a, b = (min(16, max(0, v - 16 * g)) for v in (self.done, upto))
            if self.t and b > a:
                self.units.launch(self, g == 0, a, b)
        self.done = max(self.done, upto)


class SharedBf16:
    """The shared expert's launches of one op and its buffers: the activation rows, the default output rows."""

    def __init__(
        self, *, hidden: int, inter: int, m_max: int, device, rows: int | None = None
    ):
        """``m_max``: rows of a call; ``rows``: of a pass (None: ``m_max``)."""
        self.hidden, self.inter = int(hidden), int(inter)
        bf = dict(dtype=torch.bfloat16, device=device)
        self.q = torch.empty((int(rows or m_max), self.inter), **bf)
        self.y, self._y = None, ((int(m_max), self.hidden), bf)
        self.g1_tiles, self.g2_tiles = G1_TILES, G2_TILES
        self._built = {}

    def output(self, tokens: int) -> torch.Tensor:
        """The instance's own output rows, made on first use."""
        if self.y is None:
            self.y = torch.empty(self._y[0], **self._y[1])
        return self.y[:tokens]

    def rows(self, x, out, w, n: int) -> Rows:
        """Rows ``x`` of a pass of ``n`` rows a rank into ``out`` (None: this instance's buffer), weights ``w``."""
        return Rows(self, x, self.output(x.shape[0]) if out is None else out, w, n)

    def warmup(self, n_max: int, w) -> None:
        """Every tile's build for passes of up to ``n_max`` rows (one zero row each)."""
        z = dict(dtype=torch.bfloat16, device=self.q.device)
        x, y = torch.zeros((1, self.hidden), **z), torch.zeros((1, self.hidden), **z)
        tops = {t for t, _ in (*self.g1_tiles, *self.g2_tiles)}
        for n in sorted({min(t, n_max) for t in tops}):
            self.rows(x, y, w, n).run(32)

    def launch(self, r: Rows, act: bool, a: int, b: int) -> None:
        """Sixteenths ``[a, b)`` of GEMM1 (``act``) or GEMM2 of ``r`` (the builds follow the call's rows, not the rank's)."""
        K, N = (self.hidden, self.inter) if act else (self.inter, self.hidden)
        tile = tile_of(self.g1_tiles if act else self.g2_tiles, r.n)
        nu = units_of(r.t, N, act, tile)
        a, b = (
            min(nu, round(nu * v / (16 * CUS)) * CUS) if v < 16 else nu for v in (a, b)
        )
        if a == b:
            return
        L = self._built.get((act, tile))
        if L is None:
            L = self._built[act, tile] = build_gemm(K=K, N=N, act=act, tile=tile)
        src, w, dst = (r.x, r.w.w1, self.q) if act else (self.q, r.w.w2, r.out)
        _run_compiled(
            L,
            fx.Int64(src.data_ptr()),
            fx.Int64(w.data_ptr()),
            fx.Int64(dst.data_ptr()),
            fx.Int32(r.t),
            fx.Int32(a),
            fx.Int32(b - a),
            fx.Stream(torch.cuda.current_stream().cuda_stream),
        )


__all__ = [
    "QuadTile",
    "RingTile",
    "Rows",
    "SharedBf16",
    "build_gemm",
    "check",
    "tile_of",
    "units_of",
]
