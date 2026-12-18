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
"""The 4-wave mainloop of the 256x256x64 bf16 GEMM (gfx950).

Two kernels run it: ``gemm_a2a``'s ``kernels_fused_bf16_4w.py``
(``GemmA2AOp(waves=4)``) and ``a2a_gemm``'s ``kernels_bf16_4w.py``
(``A2aGemmOp(waves=4)``). It has the 8-wave bf16 GEMM's LDS layout, swizzle,
direct-to-LDS loads and A/B-swapped ``v_mfma_f32_16x16x32_bf16``, all imported
from where they live (``_gemm_a16w16_8wave.py``, ``_gemm_a8w8_8wave.G2SLoader``).
It computes every C element with the same instructions in the same order as the
8-wave kernels, so each kernel returns its 8-wave counterpart's bytes. A kernel
supplies only where its A and B rows start and where K tile ``k`` lies in them
(``Halves``): gemm_a2a's walks ``[M, K]`` and ``[N, K]`` in order, a2a_gemm's
walks A one source segment at a time, its own first.

## The design

aiter's asm bf16 kernel (``bf16gemm_bf16_tn_256x256``) and hipBLASLt's tuned
solutions run four waves on this tile, each owning a 128x128 quarter. Here a
wave's quarter is four 64x64 sub-tiles, one per (A half, B half) of the block
tile, the way the 8-wave kernel's 128x64 is four 64x32 ones:

=========================  ===========================  ==========================
                           8-wave                        4-wave (here)
=========================  ===========================  ==========================
waves, layout              8, 2x4                        4, 2x2
tile per wave              128x64                        128x128
fp32 accumulators / lane   128                           256 (AGPRs)
waves per SIMD             2 (ping-pong between them)    1
LDS read per MFMA / lane   6 B                           4 B
s_barrier per MFMA         0.125                         2 / 128 = 0.016
=========================  ===========================  ==========================

With one wave per SIMD nothing else issues while a wave waits, so each wave
pipelines its own loads. A K tile is four phases of 32 MFMAs, one per
sub-tile, and each phase carries the LDS reads of a later one:

=====  ===================  ======================================  ==========================
phase  MFMAs                LDS reads issued (for)                  global -> LDS copies issued
=====  ===================  ======================================  ==========================
P0     c00 += a0 b0         b1 <- B1[s]  (P1, P3)                   A0[s] <- K tile k+2
P1     c01 += a0 b1         a1 <- A1[s]  (P2, P3)                   B0[s] <- K tile k+2
       -- X: s_waitcnt lgkmcnt(0) vmcnt(16); s_barrier --
P2     c10 += a1 b0         a0 <- A0[s^1]  (next P0, P1)            A1[s] <- K tile k+2
P3     c11 += a1 b1         b0 <- B0[s^1]  (next P0, P2)            B1[s] <- K tile k+2
       -- Y: s_waitcnt lgkmcnt(0) vmcnt(16); s_barrier --
=====  ===================  ======================================  ==========================

``s = k % 2`` is the LDS stage: two stages of four 16 KiB halves, 128 KiB. X
releases A1[s] and B1[s] (every wave has read them) to P2's and P3's copies
and makes K tile k+1's A0/B0 copies visible to P2's and P3's reads; Y does the
same for A0[s^1]/B0[s^1] and k+1's A1/B1. A copy has 1.5 K tiles (six phases)
to land. The fragments a0, b0, a1, b1 are 32 VGPRs each and every slot is
reloaded right after its last use: 128 fragment VGPRs and 256 accumulators,
one wave per SIMD (``waves_per_eu=1``), 428 registers, no scratch.

A phase's eight LDS reads follow its MFMAs 0, 2, ..., 14 and its four
global->LDS copies (16 per wave per K tile) follow MFMAs 16, 20, 24 and 28; a
``sched_barrier`` after each MFMA keeps that order in the ISA. Spreading the
copies over all four phases matters: issued eight at a time, one every other
MFMA in two of the phases, by all four waves of a CU at once, each copy
stalled about 50 cycles at issue in a thread trace, and the GEMM was 2.5-3.3 %
slower. Where in the phase the four go matters far less (0.5 % at most).

Four more choices:

* The MFMAs are inline asm with the accumulator in AGPRs and the operands in
  VGPRs, asm's register split. Through LLVM's MFMA intrinsic the same
  mainloop compiled to a mix of VGPR- and AGPR-form MFMAs with some 650
  AGPR<->VGPR copies per 1024 MFMAs; this way it has none. LLVM does not see
  these MFMAs, so ``Mainloop.finish`` pads the wait states before the
  epilogue reads the AGPRs.
* The phase waits and barriers are the ``s_waitcnt`` / ``s_barrier``
  intrinsics, not inline asm, so LLVM's wait insertion counts them and drops
  its own redundant waits.
* The copies take the wave index through ``readfirstlane``, so their LDS
  address (M0) is scalar arithmetic on loop-invariant registers, not a
  ``v_readfirstlane`` and its ``s_nop`` per copy.
* The mainloop's copies are inline asm too, each in one statement with the
  MFMA before it and M0 an ``{m0}`` operand: LLVM sets M0 just before the
  statement, and the MFMA is the wait state an LDS DMA needs after an SALU
  write of M0. LLVM's own copy after an inline-asm MFMA gets an ``s_nop``,
  since LLVM counts no wait states across inline asm; with M0 an asm
  clobber instead, every two such statements get one between them. As in
  asm, each half's descriptor starts at its first row, with ``num_records``
  cut to the bytes left in the tensor, so ``soffset`` is where the K tile is
  in that row (``half_copy``). The prologue's copies stay FlyDSL's: there is
  no MFMA to put them in.

The waits and the wave index took 2.0-2.5 % off gemm_a2a's GEMM alone (the
wave index 1.8-2.1 % of that), and the copies' asm another 0.8-1.2 %: 24
``s_nop`` and 17 SALU instructions less per two K tiles.

K tile 0 (C = 0 in its MFMAs) and the last tiles are unrolled; the tiles in
between run as an ``scf.for`` over pairs of tiles (stage 1, then 0), which
times the same as unrolling them all and keeps the code small at any K.

In the loop a copy's ``soffset`` is computed from K tile k at run time, at the
top of the tile. gemm_a2a's, ``k * 128`` bytes and a constant, LLVM turns into
adds at the loop's end. a2a_gemm's divides by the tiles in a segment and
wraps the source: up to 30 scalar instructions a tile, two of them VALU
compares, most of them after the tile's barrier and before its first MFMA,
where all four waves waited on them. It halved that GEMM's gain from four
waves. A kernel
like that gives ``Mainloop`` a ``walk``: the loop carries its copies' K
tiles as tokens, the ``soffset`` and what it takes to step them, and steps
them to the next pair's in the first tile's P1, two to four scalar
instructions after each of its odd MFMAs, which issue nothing else.

## Using it

A kernel body allocates ``lds_storage()``, builds its two ``G2SLoader``s and
``S2R`` readers, a ``half_copy`` per half and the ``Halves`` over them, then::

    ml = Mainloop(K // BLOCK_K[, walk])    # at trace time, outside the body
    acc, a0, b0 = ml.prologue(L)
    if const_expr(ml.loop):
        a0, b0 = ml.tiles(L, acc, a0, b0, [0])
        state = ml.pack(acc, a0, b0)
        for t, st in range(fx.Int32(0), fx.Int32(ml.n_pairs), fx.Int32(1), init=state):
            res = yield ml.pair(L, st, t)
        acc, a0, b0 = ml.unpack(res)
        a0, b0 = ml.tiles(L, acc, a0, b0, ml.tail_ks)
    else:
        a0, b0 = ml.tiles(L, acc, a0, b0, list(range(ml.ki)))
    acc = ml.finish(acc)

and stores ``acc[0..3]`` (the wave's c00, c01, c10, c11) through a
``PairedStore``. The ``scf.for`` stays in the kernel body: FlyDSL rewrites
loops and runtime branches only in the ``@flyc.kernel`` function's own source.
Nothing here branches at run time, so it can live outside it.
"""

# NOTE: no `from __future__ import annotations`, deliberately: `fx.struct` reads
# the `SharedStorage` field annotations as live objects (see _gemm_a8w8_8wave.py).

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl

from mori.cco.device.flydsl.buffer import _CDNA_BUFFER_FLAGS

from ._compat import i32_type
from ._gemm_a16w16_8wave import (
    BLOCK_K,
    E_K,
    VEC,
    W_K,
    S2RLoaderBf16,
    swizzle_row128b,
)

#: The tile, the only one this mainloop runs.
TILE = 256
#: Rows of an A half, columns of a B half.
HALF = 128
N_WAVES = 4
N_THREADS = 64 * N_WAVES
#: 16-wide MFMA tiles per wave in a half: 64 rows of A or 64 columns of B.
N_TILES = 4
#: Global->LDS copies per wave per half (16 bytes a lane each).
G2S_STEPS = HALF * BLOCK_K // (N_THREADS * VEC)
HALF_ELEMS = HALF * BLOCK_K
#: MFMAs per phase.
N_MFMA = N_TILES * N_TILES * E_K
#: A phase's LDS reads follow its MFMAs DS_START, DS_START + DS_STRIDE, ...; its
#: global->LDS copies follow VM_START, VM_START + VM_STRIDE, ...
DS_START, DS_STRIDE = 0, 2
VM_START, VM_STRIDE = 16, 4
#: Scalar work handed to a phase (``Mainloop``'s ``walk``) follows its MFMAs
#: SC_START, SC_START + SC_STRIDE, ...: the odd ones, which issue nothing else.
SC_START, SC_STRIDE = 1, 2


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _v4f32():
    from flydsl._mlir import ir

    return ir.VectorType.get([4], ir.F32Type.get())


def _v4i32():
    from flydsl._mlir import ir

    return ir.VectorType.get([4], ir.IntegerType.get_signless(32))


def sgpr(v):
    """An i32 that is wave-uniform, pinned to an SGPR."""
    return fx.Int32(rocdl.readfirstlane(i32_type(), fx.Int32(v)))


def rsrc_v4(addr, nbytes):
    """A raw buffer descriptor (stride 0) over ``nbytes`` from ``addr`` (i64),
    as the SGPR quad an inline-asm ``buffer_load`` takes."""
    from flydsl._mlir.dialects import vector as _vector

    words = [
        sgpr(fx.Int32(addr)),
        sgpr(fx.Int32(addr >> 32)),
        sgpr(fx.Int32(nbytes)),
        fx.Int32(_CDNA_BUFFER_FLAGS),
    ]
    return _vector.from_elements(_v4i32(), [_raw(w) for w in words])


def wait(vm=None, lgkm=None, barrier=False):
    """``s_waitcnt`` on the given counters, then optionally ``s_barrier``, as
    intrinsics: LLVM's wait insertion counts them and drops its redundant
    waits, which it does not do after inline asm."""
    if vm is not None or lgkm is not None:
        rocdl.s_waitcnt(vmcnt=vm, lgkmcnt=lgkm)
    if barrier:
        rocdl.s_barrier()


class S2R:
    """LDS -> one 16-byte operand fragment at a time: ``S2RLoaderBf16``'s map
    (``swizzle_row128b``), split into its single reads."""

    def __init__(self, wave_idx):
        self._ld = S2RLoaderBf16(wave_idx, N_TILES)
        lane = fx.thread_idx.x % 64
        self.offsets = {}
        for i in range_constexpr(N_TILES):
            row = wave_idx * (N_TILES * 16) + i * 16 + lane % 16
            for s in range_constexpr(E_K):
                r, c = swizzle_row128b(row, s * W_K + (lane // 16) * VEC, 2)
                self.offsets[(i, s)] = r * BLOCK_K + c

    def load_one(self, lds_src, i, s):
        return self._ld._vec_load_16b(lds_src, self.offsets[(i, s)]).bitcast(fx.Int32)


class PairedStore:
    """The 8-wave kernels' C store, built for two N tiles, over a wave's four
    in pairs."""

    def __init__(self, inner):
        self.inner = inner

    def store(self, frag16, base_row, base_col):
        for p in range_constexpr(N_TILES // 2):
            sub = [
                frag16[i * N_TILES + 2 * p + j]
                for i in range_constexpr(N_TILES)
                for j in range_constexpr(2)
            ]
            self.inner.store(sub, base_row, base_col + 32 * p)


def _slots(n_ops, start, stride):
    return [min(start + i * stride, N_MFMA - 1) for i in range_constexpr(n_ops)]


def mfma(acc, a, b, cp=None):
    """``acc += a b`` over one 32-wide K step, as inline asm.

    A/B swapped (``_SwappedMfma``): the instruction's A is our B, so a lane
    holds four consecutive C columns, the layout the store expects. ``acc``
    None: the first K step, C = 0. ``cp``: a global->LDS copy to issue right
    after the MFMA, in its asm statement (``g2s_ops``)."""
    ops = [b, a] if acc is None else [b, a, acc]
    asm = "v_mfma_f32_16x16x32_bf16 $0, $1, $2, " + ("0" if acc is None else "$3")
    cons = "=a,v,v" if acc is None else "=a,v,v,0"
    if cp is not None:
        rsrc, soff, voff, m0 = cp
        n = len(ops) + 1
        asm += f"\n\tbuffer_load_dwordx4 ${n}, ${n + 1}, ${n + 2} offen lds"
        ops += [voff, rsrc, soff, m0]
        cons += ",v,s,s,{m0}"
    return _llvm.inline_asm(
        _v4f32(),
        [_raw(x) for x in ops],
        asm,
        cons,
        has_side_effects=cp is not None,
    )


def g2s_atom(halves, k):
    """K tile k's copies into the given halves through FlyDSL's copy atom: the
    prologue's, with no MFMA to put them in. ``k`` is a Python int."""
    for ld, buf, base, _, koff in halves:
        for step in range_constexpr(G2S_STEPS):
            ld.load_one(buf, base + koff(k), step)


def g2s_ops(halves, k):
    """K tile k's copies into the given halves, as ("cp", operands) for
    ``phase`` to put after its MFMAs."""
    return [
        ("cp", cp(buf, k, step))
        for _, buf, _, cp, _ in halves
        for step in range_constexpr(G2S_STEPS)
    ]


def s2r_ops(s2r, buf):
    return [
        ("ds", lambda i=i, s=s: s2r.load_one(buf, i, s))
        for i in range_constexpr(N_TILES)
        for s in range_constexpr(E_K)
    ]


def frag_of(vals):
    # [tile][k step], from s2r_ops' (i, s) order.
    return [
        [vals[i * E_K + s] for s in range_constexpr(E_K)]
        for i in range_constexpr(N_TILES)
    ]


def phase(acc, a_fr, b_fr, ops):
    """acc (16 accumulators, i*4+j) += a_fr x b_fr over BLOCK_K, with the
    phase's LDS reads after their MFMAs and its copies in theirs; returns the
    LDS reads' values."""
    ds = [op for op in ops if op[0] == "ds"]
    vm = [op for op in ops if op[0] == "cp"]
    sc = [op for op in ops if op[0] == "sc"]
    at = {}
    for n, sl in enumerate(_slots(len(ds), DS_START, DS_STRIDE)):
        at.setdefault(sl, []).append(ds[n])
    for n, sl in enumerate(_slots(len(vm), VM_START, VM_STRIDE)):
        at.setdefault(sl, []).append(vm[n])
    for n, sl in enumerate(_slots(len(sc), SC_START, SC_STRIDE)):
        at.setdefault(sl, []).append(sc[n])
    got = []
    n = 0
    for s in range_constexpr(E_K):
        for i in range_constexpr(N_TILES):
            for j in range_constexpr(N_TILES):
                here = at.get(n, [])
                cps = [x for kind, x in here if kind == "cp"]
                if const_expr(len(cps) > 1):
                    raise ValueError("one copy per MFMA")
                acc[i * N_TILES + j] = mfma(
                    acc[i * N_TILES + j],
                    a_fr[i][s],
                    b_fr[j][s],
                    cps[0] if cps else None,
                )
                for kind, fn in here:
                    if kind == "ds":
                        got.append(fn())
                    elif kind == "sc":
                        fn()
                rocdl.sched_barrier(0)
                n += 1
    rocdl.sched_barrier(0)
    return got


def _k_tiles(k):
    """K tile k's element offset in a row of ``[*, K]`` walked in order."""
    return k * BLOCK_K


class Halves:
    """What the mainloop needs from the kernel body.

    Per half (A0, A1, B0, B1): its loader (``G2SLoader``), its two LDS stage
    buffers, its first row's element offset in the loader's tensor, its asm
    copy (``half_copy``) and ``koff``: K tile k's element offset in a row, for
    the prologue's copies (k a Python int). ``a_koff`` and ``b_koff`` default to
    K walked in order, ``k * BLOCK_K``; the asm copies' own K offset is the
    ``soff`` their ``half_copy`` was built with, and the two must agree."""

    def __init__(
        self,
        a_g2s,
        b_g2s,
        a_s2r,
        b_s2r,
        bufs,
        offs,
        cps,
        a_koff=_k_tiles,
        b_koff=_k_tiles,
    ):
        self.a_g2s, self.b_g2s, self.a_s2r, self.b_s2r = a_g2s, b_g2s, a_s2r, b_s2r
        self.A0, self.A1, self.B0, self.B1 = bufs
        self.A0_off, self.A1_off, self.B0_off, self.B1_off = offs
        # Per half: (buf, k, step) -> the operands of an asm copy.
        self.A0_cp, self.A1_cp, self.B0_cp, self.B1_cp = cps
        self.a_koff, self.b_koff = a_koff, b_koff

    def h(self, name, s):
        """A half's loader, stage-s buffer, row offset, asm copy and K offset."""
        a = name[0] == "A"
        return (
            self.a_g2s if a else self.b_g2s,
            getattr(self, name)[s],
            getattr(self, name + "_off"),
            getattr(self, name + "_cp"),
            self.a_koff if a else self.b_koff,
        )


class Mainloop:
    """The mainloop over ``ki`` K tiles (at least 2): tile 0 and the last tiles
    unrolled, the ``n_pairs`` pairs of tiles 1 .. 2 * n_pairs in between an
    ``scf.for`` in the kernel body (``loop``; see the module docstring).

    The copies of a tile fetch K tile ``k + 2`` and pass it to their half's
    ``soff``: a Python int in the unrolled tiles, and in the loop an i32, or
    with a ``walk`` the walk's token (module docstring). A walk: ``at(k)``,
    the token of K tile ``k`` as Python ints; ``steps(get, out)``, thunks of
    a few scalar instructions each that step the token ``get()`` returns to
    the next K tile's, into the list ``out``; ``width``, the i32s in a token.
    The loop carries the tokens of its copies' two K tiles, and runs the
    thunks at P1's odd MFMAs (``SC_START``)."""

    def __init__(self, ki, walk=None):
        if ki < 2:
            raise ValueError(f"the mainloop prefetches a second K tile: ki={ki} < 2")
        self.ki = ki
        self.loop = ki >= 4
        self.n_pairs = (ki - 3) // 2 if self.loop else 0
        self.tail_ks = list(range(1 + 2 * self.n_pairs, ki)) if self.loop else []
        self.walk = walk

    @staticmethod
    def prologue(L):
        """K tile 0 whole, then tile 1's A0/B0 and A1/B1 (the order the loop
        expects); tile 0's a0/b0 fragments."""
        g2s_atom([L.h("A0", 0), L.h("B0", 0), L.h("A1", 0), L.h("B1", 0)], 0)
        g2s_atom([L.h("A0", 1), L.h("B0", 1)], 1)
        g2s_atom([L.h("A1", 1), L.h("B1", 1)], 1)
        wait(vm=4 * G2S_STEPS, barrier=True)
        a0 = frag_of([fn() for _, fn in s2r_ops(L.a_s2r, L.A0[0])])
        b0 = frag_of([fn() for _, fn in s2r_ops(L.b_s2r, L.B0[0])])
        # Tile 0's P0 refills A0[0] and B0[0]: every wave's reads of them first.
        wait(lgkm=0, barrier=True)
        acc = [[None] * (N_TILES * N_TILES) for _ in range_constexpr(4)]
        return acc, a0, b0

    @staticmethod
    def tile(L, acc, a0, b0, k, s, ahead, last, ck=None, sc=()):
        """One K tile (k: an int, or the loop's i32) in LDS stage s, four
        phases; acc updated in place. Returns the next tile's a0/b0 fragments
        (None after the last). ``ck``: what the copies pass to ``soff`` for
        K tile k+2 (default ``k + 2``); ``sc``: thunks for P1's odd MFMAs."""
        # Tile k+2's copies: A0/B0 (their stage-s buffers were last read before
        # the previous Y) in P0 and P1, then A1/B1 (read in P0/P1 here, so after
        # X) in P2 and P3.
        ck = k + 2 if ck is None else ck
        ga = g2s_ops([L.h("A0", s), L.h("B0", s)], ck) if ahead else []
        gb = g2s_ops([L.h("A1", s), L.h("B1", s)], ck) if ahead else []
        h = len(ga) // 2
        b1 = frag_of(phase(acc[0], a0, b0, s2r_ops(L.b_s2r, L.B1[s]) + ga[:h]))
        a1 = frag_of(
            phase(
                acc[1],
                a0,
                b1,
                s2r_ops(L.a_s2r, L.A1[s]) + ga[h:] + [("sc", fn) for fn in sc],
            )
        )
        if not last:
            # X: A1[s]/B1[s] read everywhere; tile k+1's A0/B0 landed everywhere.
            wait(
                vm=2 * G2S_STEPS + (2 * G2S_STEPS if ahead else 0), lgkm=0, barrier=True
            )
        a0n = phase(
            acc[2], a1, b0, ([] if last else s2r_ops(L.a_s2r, L.A0[1 - s])) + gb[:h]
        )
        b0n = phase(
            acc[3], a1, b1, ([] if last else s2r_ops(L.b_s2r, L.B0[1 - s])) + gb[h:]
        )
        if last:
            return None, None
        # Y: A0[s^1]/B0[s^1] read everywhere; tile k+1's A1/B1 landed everywhere.
        wait(vm=4 * G2S_STEPS if ahead else 0, lgkm=0, barrier=True)
        return frag_of(a0n), frag_of(b0n)

    def tiles(self, L, acc, a0, b0, ks):
        for k in ks:
            a0, b0 = self.tile(
                L, acc, a0, b0, k, k % 2, k + 2 < self.ki, k == self.ki - 1
            )
        return a0, b0

    def pack(self, acc, a0, b0, cks=None):
        """The loop state. ``cks``: with a walk, the tokens of the copies' K
        tiles (default: the first pair's, K tiles 3 and 4)."""
        st = [
            acc[q][i]
            for q in range_constexpr(4)
            for i in range_constexpr(N_TILES * N_TILES)
        ] + [
            _raw(f[i][s])
            for f in (a0, b0)
            for i in range_constexpr(N_TILES)
            for s in range_constexpr(E_K)
        ]
        if self.walk is not None:
            if cks is None:
                cks = [[fx.Int32(v) for v in self.walk.at(k)] for k in (3, 4)]
            st += [_raw(v) for tok in cks for v in tok]
        return st

    def _unpack(self, st):
        st = list(st)
        n_acc = 4 * N_TILES * N_TILES
        acc = [
            [st[q * N_TILES * N_TILES + i] for i in range_constexpr(N_TILES * N_TILES)]
            for q in range_constexpr(4)
        ]
        nf = N_TILES * E_K
        rest = st[n_acc + 2 * nf :]
        w = self.walk.width if self.walk is not None else 0
        cks = [[fx.Int32(v) for v in rest[i * w : (i + 1) * w]] for i in range(2)]
        return (
            acc,
            frag_of(st[n_acc : n_acc + nf]),
            frag_of(st[n_acc + nf : n_acc + 2 * nf]),
            cks if w else None,
        )

    def unpack(self, st):
        return self._unpack(st)[:3]

    def pair(self, L, st, t):
        """The loop body: tiles 2t+1 (stage 1) and 2t+2 (stage 0)."""
        acc, a0, b0, cks = self._unpack(st)
        k1 = fx.Int32(t) * 2 + 1
        if self.walk is None:
            a0, b0 = self.tile(L, acc, a0, b0, k1, 1, True, False)
            a0, b0 = self.tile(L, acc, a0, b0, k1 + 1, 0, True, False)
            return self.pack(acc, a0, b0)
        # The copies fetch K tiles 2t+3 and 2t+4 (the state's tokens); the next
        # pair's, 2t+5 and 2t+6, are stepped from 2t+4's in the first tile's P1.
        c3, c4 = cks
        c5, c6 = [], []
        sc = self.walk.steps(lambda: c4, c5) + self.walk.steps(lambda: c5, c6)
        a0, b0 = self.tile(L, acc, a0, b0, k1, 1, True, False, ck=c3, sc=sc)
        a0, b0 = self.tile(L, acc, a0, b0, k1 + 1, 0, True, False, ck=c4)
        return self.pack(acc, a0, b0, (c5, c6))

    @staticmethod
    def finish(acc):
        # The last MFMAs' AGPR writes before the store's v_accvgpr_read: LLVM
        # inserts no wait states after an MFMA it cannot see (inline asm).
        # 3 x 8 covers a 16-pass XDL op.
        _llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string="s_nop 7\ns_nop 7\ns_nop 7",
            constraints="",
            has_side_effects=True,
        )
        rocdl.sched_barrier(0)
        return acc


def lds_storage():
    """The mainloop's LDS: two stages of the four 16 KiB halves."""

    @fx.struct
    class SharedStorage:
        A0_0: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        A0_1: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        A1_0: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        A1_1: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        B0_0: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        B0_1: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        B1_0: fx.Array[fx.BFloat16, HALF_ELEMS, 16]
        B1_1: fx.Array[fx.BFloat16, HALF_ELEMS, 16]

    return SharedStorage


def lds_halves(lds):
    """``lds_storage()``'s buffers as ``Halves`` takes them: [stage 0, 1] per
    half, A0, A1, B0, B1."""
    return (
        [lds.A0_0, lds.A0_1],
        [lds.A1_0, lds.A1_1],
        [lds.B0_0, lds.B0_1],
        [lds.B1_0, lds.B1_1],
    )


def wave_sgpr(wave_id):
    """The wave index as an SGPR: the copies' LDS address (M0) is then scalar
    arithmetic."""
    return fx.Int32(rocdl.readfirstlane(i32_type(), fx.Int32(wave_id)))


def copy_m0(bufs, g2s_wave):
    """Each buffer's M0 for this wave's first copy step (G2SLoader._lds_dst_at);
    step ``n`` adds ``n * N_WAVES * 1024``."""
    m0_at = {}
    for blist in bufs:
        for buf in blist:
            m0_at[id(buf)] = fx.Int32(fx.ptrtoint(buf.ptr)) + g2s_wave * 1024
    return m0_at


def tensor_addr(t):
    """A flat int16 (bf16) tensor argument's address, i64."""
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def tensor_bytes(t):
    """A flat int16 (bf16) tensor argument's size in bytes, i64."""
    return fx.Int64(fx.get_scalar(fx.cosize(fx.get_layout(t)))) * 2


def half_copy(addr, nbytes, off, vo, m0_at, soff):
    """A half's asm copies: ``(buf, k, step)`` -> the operands ``mfma`` takes.

    The descriptor starts at the half's first row (``off`` elements into the
    tensor at ``addr``, ``nbytes`` long) with ``num_records`` cut to the bytes
    left in the tensor, none past its end; ``soff(k)``, an i32, is K tile k's
    byte offset in the row; ``vo[step]``, the step's VGPR byte offset (the
    atom's swizzled map); M0, the step's slot in the buffer
    (``G2SLoader._lds_dst_at``)."""
    ob = fx.Int64(off) * 2
    nr = arith.select(nbytes > ob, nbytes - ob, fx.Int64(0))
    rsrc = rsrc_v4(addr + ob, nr)

    def cp(buf, k, step):
        return (
            rsrc,
            soff(k),
            vo[step],
            m0_at[id(buf)] + step * N_WAVES * 1024,
        )

    return cp


__all__ = [
    "G2S_STEPS",
    "HALF",
    "N_THREADS",
    "N_TILES",
    "N_WAVES",
    "TILE",
    "Halves",
    "Mainloop",
    "PairedStore",
    "S2R",
    "copy_m0",
    "half_copy",
    "lds_halves",
    "lds_storage",
    "tensor_addr",
    "tensor_bytes",
    "wait",
    "wave_sgpr",
]
