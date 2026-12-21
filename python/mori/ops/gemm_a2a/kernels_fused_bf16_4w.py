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
"""The bf16 GEMM of ``kernels_fused_bf16.py`` on four waves (``GemmA2AOp(waves=4)``).

The same 256x256x64 tile, window, walk, staging map, C store and tail as the
8-wave kernel, and the same LDS layout, swizzle, direct-to-LDS loads and
A/B-swapped ``v_mfma_f32_16x16x32_bf16``, all imported from where they live;
only the mainloop differs. It computes every C element with the same
instructions in the same order, so its output is the 8-wave kernel's, byte for
byte.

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
  these MFMAs, so ``_finish`` pads the wait states before the epilogue reads
  the AGPRs.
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
  cut to the bytes left in the tensor, so ``soffset`` is the K offset
  alone. The prologue's copies stay FlyDSL's: there is no MFMA to put them
  in.

The waits and the wave index took 2.0-2.5 % off the GEMM alone (the wave
index 1.8-2.1 % of that), and the copies' asm another 0.8-1.2 %: 24
``s_nop`` and 17 SALU instructions less per two K tiles.

K tile 0 (C = 0 in its MFMAs) and the last tiles are unrolled; the tiles in
between run as an ``scf.for`` over pairs of tiles (stage 1, then 0), which
times the same as unrolling them all and keeps the code small at any K.
"""

# NOTE: no `from __future__ import annotations`, deliberately: `fx.struct` reads
# the `SharedStorage` field annotations as live objects (see _gemm_a8w8_8wave.py).

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl import _bindings as raw_cco
from mori.cco.device.flydsl.buffer import (
    _CDNA_BUFFER_FLAGS,
    create_buffer_resource_from_addr,
)
from mori.cco.device.fusion import MAX_PLAN_CHUNKS, PRODUCER_FENCES

from ..gemm_ar._compat import i32_type, wave_uniform_i64
from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    _xcd_swizzle_any,
    ceildiv,
    split_row_major_2d,
)
from ..gemm_ar._gemm_a16w16_8wave import (
    BLOCK_K,
    E_K,
    VEC,
    W_K,
    AgStoreC,
    S2RLoaderBf16,
    compute_global_swizzle_bf16,
    make_bf16_buffer_tensor,
    swizzle_row128b,
)
from .kernels_fused_bf16 import _A2aBf16StoreC
from .layout import TILE_M_GRANULE

#: The tile, the only one this kernel runs.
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


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _v4f32():
    from flydsl._mlir import ir

    return ir.VectorType.get([4], ir.F32Type.get())


def _v4i32():
    from flydsl._mlir import ir

    return ir.VectorType.get([4], ir.IntegerType.get_signless(32))


def _sgpr(v):
    """An i32 that is wave-uniform, pinned to an SGPR."""
    return fx.Int32(rocdl.readfirstlane(i32_type(), fx.Int32(v)))


def _rsrc_v4(addr, nbytes):
    """A raw buffer descriptor (stride 0) over ``nbytes`` from ``addr`` (i64),
    as the SGPR quad an inline-asm ``buffer_load`` takes."""
    from flydsl._mlir.dialects import vector as _vector

    words = [
        _sgpr(fx.Int32(addr)),
        _sgpr(fx.Int32(addr >> 32)),
        _sgpr(fx.Int32(nbytes)),
        fx.Int32(_CDNA_BUFFER_FLAGS),
    ]
    return _vector.from_elements(_v4i32(), [_raw(w) for w in words])


def _wait(vm=None, lgkm=None, barrier=False):
    """``s_waitcnt`` on the given counters, then optionally ``s_barrier``, as
    intrinsics: LLVM's wait insertion counts them and drops its redundant
    waits, which it does not do after inline asm."""
    if vm is not None or lgkm is not None:
        rocdl.s_waitcnt(vmcnt=vm, lgkmcnt=lgkm)
    if barrier:
        rocdl.s_barrier()


class _S2R:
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


class _PairedStore:
    """The 8-wave kernel's C store, built for two N tiles, over a wave's four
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


def compile_bf16_gemm_a2a_4w(
    cfg,
    rank: int,
    *,
    K: int,
    BLOCK_M: int = TILE,
    BLOCK_N: int = TILE,
    xcd_swizzle: int = 0,
    rotated: bool = True,
    n_stripe: int = 1,
    fuse: bool = True,
    chunks: int = 1,
    sdma_queues: int = 1,
    self_to_recv: bool = True,
    emit_put: bool = True,
    war_credit: bool = True,
    ctr_order: str = "monotonic",
    sched_off: int = 0,
    fence: str = "none",
    peer_uncached: bool = True,
):
    """``compile_bf16_gemm_a2a`` on four waves: the same arguments, less
    ``waves_per_eu`` and ``wait_policy``, and the same launch,
    ``launch(A, B_T, C, c_m, c_n, dev_comm, win, stream=...)`` with ``A`` and
    ``B_T`` flat **int16** views of bf16 ``[M, K]`` and ``[N, K]``. The tile
    is 256x256 only.
    """
    cfg.validate()
    local = not cfg.staged
    if local and fuse:
        raise ValueError("the fused path stages C: build the config with staged=True")
    if ctr_order not in ("monotonic", "acq_rel"):
        raise ValueError(f"ctr_order must be monotonic or acq_rel, got {ctr_order!r}")
    if fence not in PRODUCER_FENCES:
        raise ValueError(
            f"fence must be one of {tuple(PRODUCER_FENCES)}, got {fence!r}"
        )
    if (BLOCK_M, BLOCK_N) != (TILE, TILE) or (cfg.block_m, cfg.block_n) != (TILE, TILE):
        raise ValueError(
            f"the 4-wave bf16 GEMM's tile is {TILE}x{TILE}; got ({BLOCK_M}, "
            f"{BLOCK_N}) and the config's ({cfg.block_m}, {cfg.block_n})"
        )
    if cfg.elem_bytes != 2:
        raise ValueError(
            f"C is bf16: the config's elem_bytes must be 2, got {cfg.elem_bytes}"
        )
    if K % BLOCK_K or K < 2 * BLOCK_K:
        raise ValueError(
            f"K={K} must be a multiple of {BLOCK_K} and at least {2 * BLOCK_K}: the "
            f"mainloop prefetches a second K block"
        )
    ws = cfg.world_size
    shard_n = cfg.shard_n
    n_blocks_per_peer = cfg.n_blocks_per_peer
    my_recv_slot = cfg.recv_slot_off(rank)
    slab_bytes = cfg.slab_bytes
    cap_slab_bytes = cfg.cap_slab_bytes
    staging_off = 0 if local else cfg.staging_off
    counter_off, lock_off = cfg.counter_off, cfg.lock_off
    credit_off, flag_off = cfg.credit_off, cfg.flag_off
    # Only the fused path pushes from this kernel; the staging GEMM's pushes
    # come from the scatter kernel, which carries its own credit.
    credit = war_credit and fuse
    if fuse and cfg.counter_chunks != chunks:
        raise ValueError(
            f"chunks={chunks} disagrees with the config's counter_chunks="
            f"{cfg.counter_chunks}"
        )
    if fuse and len(cfg.chunk_tiles) > MAX_PLAN_CHUNKS:
        raise ValueError(
            f"a fused chunk plan has at most {MAX_PLAN_CHUNKS} chunks, got "
            f"{len(cfg.chunk_tiles)}"
        )
    if rotated and not local and n_blocks_per_peer % n_stripe:
        raise ValueError(
            f"n_stripe={n_stripe} must divide the {n_blocks_per_peer} N tiles in a "
            f"destination's shard"
        )
    chunk_sizes = cfg.chunk_tiles
    uneven = len(set(chunk_sizes)) > 1
    # A ragged shard's last N tile starts at last_col (cfg.tile_col).
    ragged = cfg.ragged_n and not local
    last_col = shard_n - TILE
    n_blocks_staged = cfg.n_blocks
    # The tail's row unit: the tile, or with a partial last row tile the
    # 128-row granule, each tile reporting its granules inside the M range.
    partial = cfg.partial_m and fuse
    per_tile = TILE // TILE_M_GRANULE if partial else 1
    tail_plan = cfg.granule_plan() if partial else chunk_sizes
    tail_units = cfg.m_granules if partial else cfg.m_tiles
    row_tile_bytes = (TILE_M_GRANULE if partial else TILE) * shard_n * 2
    KI = K // BLOCK_K

    mode = "sdma" if fuse else ("local" if local else "stage")
    # The fused path's publication in the name, as the 8-wave kernel's:
    # write-through (U) or cached (C) staged C, then the fence's initial.
    write_through = bool(fuse and peer_uncached)
    publication = f"_{'U' if write_through else 'C'}{fence[0]}" if fuse else ""
    _kname = (
        f"mori_a2a_bf16_{mode}_4w_{TILE}x{TILE}x{BLOCK_K}_k{K}_"
        f"{'r' if rotated else 'l'}s{n_stripe}"
        f"c{chunks}{'p' + '_'.join(map(str, chunk_sizes)) if uneven else ''}"
        f"q{sdma_queues}{'S' if self_to_recv else 'A'}"
        f"{'p' if emit_put else 'x'}"
        f"{'' if credit or not fuse else '_nc'}"
        f"{'_ar' if fuse and ctr_order == 'acq_rel' else ''}"
        f"{publication}"
        f"{f'_sc{sched_off}' if sched_off else ''}"
        f"{f'_rg{shard_n}' if ragged else ''}{f'_pm{cfg.m}' if cfg.partial_m else ''}"
        f"_x{xcd_swizzle}_r{rank}"
    )

    # ---- the mainloop: plain Python at trace time, outside the kernel body ----
    def mfma(acc, a, b, cp=None):
        # A/B swapped (``_SwappedMfma``): the instruction's A is our B, so a
        # lane holds four consecutive C columns, the layout the store expects.
        # ``acc`` None: the first K step, C = 0. ``cp``: a global->LDS copy
        # to issue right after the MFMA, in its asm statement (``g2s_ops``).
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
        """K tile k's copies into the given halves through FlyDSL's copy atom:
        the prologue's, with no MFMA to put them in."""
        for ld, buf, base, _ in halves:
            for step in range_constexpr(G2S_STEPS):
                ld.load_one(buf, base + k * BLOCK_K, step)

    def g2s_ops(halves, k):
        """K tile k's copies into the given halves, as ("cp", operands) for
        ``phase`` to put after its MFMAs."""
        return [
            ("cp", cp(buf, k, step))
            for _, buf, _, cp in halves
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
        phase's LDS reads after their MFMAs and its copies in theirs; returns
        the LDS reads' values."""
        ds = [op for op in ops if op[0] == "ds"]
        vm = [op for op in ops if op[0] == "cp"]
        at = {}
        for n, sl in enumerate(_slots(len(ds), DS_START, DS_STRIDE)):
            at.setdefault(sl, []).append(ds[n])
        for n, sl in enumerate(_slots(len(vm), VM_START, VM_STRIDE)):
            at.setdefault(sl, []).append(vm[n])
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
                    rocdl.sched_barrier(0)
                    n += 1
        rocdl.sched_barrier(0)
        return got

    class _L:
        """What the mainloop helpers need from the kernel body."""

        def __init__(self, a_g2s, b_g2s, a_s2r, b_s2r, bufs, offs, cps):
            self.a_g2s, self.b_g2s, self.a_s2r, self.b_s2r = a_g2s, b_g2s, a_s2r, b_s2r
            self.A0, self.A1, self.B0, self.B1 = bufs
            self.A0_off, self.A1_off, self.B0_off, self.B1_off = offs
            # Per half: (buf, k, step) -> the operands of an asm copy.
            self.A0_cp, self.A1_cp, self.B0_cp, self.B1_cp = cps

        def h(self, name, s):
            """A half's loader, stage-s buffer, row offset and asm copy."""
            return (
                self.a_g2s if name[0] == "A" else self.b_g2s,
                getattr(self, name)[s],
                getattr(self, name + "_off"),
                getattr(self, name + "_cp"),
            )

    def _prologue(L):
        """K tile 0 whole, then tile 1's A0/B0 and A1/B1 (the order the loop
        expects); tile 0's a0/b0 fragments."""
        g2s_atom([L.h("A0", 0), L.h("B0", 0), L.h("A1", 0), L.h("B1", 0)], 0)
        g2s_atom([L.h("A0", 1), L.h("B0", 1)], 1)
        g2s_atom([L.h("A1", 1), L.h("B1", 1)], 1)
        _wait(vm=4 * G2S_STEPS, barrier=True)
        a0 = frag_of([fn() for _, fn in s2r_ops(L.a_s2r, L.A0[0])])
        b0 = frag_of([fn() for _, fn in s2r_ops(L.b_s2r, L.B0[0])])
        # Tile 0's P0 refills A0[0] and B0[0]: every wave's reads of them first.
        _wait(lgkm=0, barrier=True)
        acc = [[None] * (N_TILES * N_TILES) for _ in range_constexpr(4)]
        return acc, a0, b0

    def _tile(L, acc, a0, b0, k, s, ahead, last):
        """One K tile (k: an int, or the loop's i32) in LDS stage s, four
        phases; acc updated in place. Returns the next tile's a0/b0 fragments
        (None after the last)."""
        # Tile k+2's copies: A0/B0 (their stage-s buffers were last read before
        # the previous Y) in P0 and P1, then A1/B1 (read in P0/P1 here, so after
        # X) in P2 and P3.
        ga = g2s_ops([L.h("A0", s), L.h("B0", s)], k + 2) if ahead else []
        gb = g2s_ops([L.h("A1", s), L.h("B1", s)], k + 2) if ahead else []
        h = len(ga) // 2
        b1 = frag_of(phase(acc[0], a0, b0, s2r_ops(L.b_s2r, L.B1[s]) + ga[:h]))
        a1 = frag_of(phase(acc[1], a0, b1, s2r_ops(L.a_s2r, L.A1[s]) + ga[h:]))
        if not last:
            # X: A1[s]/B1[s] read everywhere; tile k+1's A0/B0 landed everywhere.
            _wait(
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
        _wait(vm=4 * G2S_STEPS if ahead else 0, lgkm=0, barrier=True)
        return frag_of(a0n), frag_of(b0n)

    def _tiles(L, acc, a0, b0, ks):
        for k in ks:
            a0, b0 = _tile(L, acc, a0, b0, k, k % 2, k + 2 < KI, k == KI - 1)
        return a0, b0

    def _pack(acc, a0, b0):
        return [
            acc[q][i]
            for q in range_constexpr(4)
            for i in range_constexpr(N_TILES * N_TILES)
        ] + [
            _raw(f[i][s])
            for f in (a0, b0)
            for i in range_constexpr(N_TILES)
            for s in range_constexpr(E_K)
        ]

    def _unpack(st):
        st = list(st)
        n_acc = 4 * N_TILES * N_TILES
        acc = [
            [st[q * N_TILES * N_TILES + i] for i in range_constexpr(N_TILES * N_TILES)]
            for q in range_constexpr(4)
        ]
        nf = N_TILES * E_K
        return (
            acc,
            frag_of(st[n_acc : n_acc + nf]),
            frag_of(st[n_acc + nf : n_acc + 2 * nf]),
        )

    # Tile 0 and the last tiles unrolled, the tiles 1 .. 2 * N_PAIRS in between
    # as an scf.for over pairs (stage 1, then stage 0).
    LOOP = KI >= 4
    N_PAIRS = (KI - 3) // 2 if LOOP else 0
    TAIL_KS = list(range(1 + 2 * N_PAIRS, KI)) if LOOP else []

    def _pair(L, st, t):
        acc, a0, b0 = _unpack(st)
        k1 = fx.Int32(t) * 2 + 1
        a0, b0 = _tile(L, acc, a0, b0, k1, 1, True, False)
        a0, b0 = _tile(L, acc, a0, b0, k1 + 1, 0, True, False)
        return _pack(acc, a0, b0)

    def _finish(acc):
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

    @flyc.kernel(name=_kname, known_block_size=[N_THREADS, 1, 1])
    def kernel_gemm_a2a_bf16_4w(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        dev_comm: Int64,
        win: Int64,
    ):
        if const_expr(local):
            n_blocks = ceildiv(c_n, TILE)
        else:
            # ceil(shard_n / TILE) per destination (cfg.n_blocks).
            n_blocks = fx.Int32(n_blocks_staged)
        w_pre = cco.CachedWindow(win)
        if const_expr(credit):
            raw_cco.cco_fusion_credit_begin(
                win=win, rank=rank, ws=ws, credit_off=credit_off, flag_off=flag_off
            )

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        bufs = (
            [lds.A0_0, lds.A0_1],
            [lds.A1_0, lds.A1_1],
            [lds.B0_0, lds.B0_1],
            [lds.B1_0, lds.B1_1],
        )

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 2
        wave_n = wave_id % 2

        # The walk: kernels_fused_bf16.py's.
        if const_expr(bool(sched_off)):
            code = fx.Int32(
                raw_cco.cco_fusion_sched_code(
                    win=win, rank=rank, sched_off=sched_off, linear=fx.block_idx.x
                )
            )
            block_m, block_n = split_row_major_2d(code, n_blocks)
        elif const_expr(fuse and rotated):
            block_m = fx.Int32(
                raw_cco.cco_fusion_gemm_a2a_tile_m(
                    linear=fx.block_idx.x,
                    nbp=n_blocks_per_peer,
                    ws=ws,
                    rank=rank,
                    stripe=n_stripe,
                )
            )
            block_n = fx.Int32(
                raw_cco.cco_fusion_gemm_a2a_tile_n(
                    linear=fx.block_idx.x,
                    nbp=n_blocks_per_peer,
                    ws=ws,
                    rank=rank,
                    stripe=n_stripe,
                )
            )
        elif const_expr(rotated and not local):
            if const_expr(n_stripe >= n_blocks_per_peer):
                rest, n_in_shard = split_row_major_2d(fx.block_idx.x, n_blocks_per_peer)
                block_m, dest_seq = split_row_major_2d(rest, ws)
            else:
                rest, n_in = split_row_major_2d(fx.block_idx.x, n_stripe)
                rest, dest_seq = split_row_major_2d(rest, ws)
                block_m, n_grp = split_row_major_2d(rest, n_blocks_per_peer // n_stripe)
                n_in_shard = n_grp * fx.Int32(n_stripe) + n_in
            dest_i = (dest_seq + fx.Int32(rank)) % fx.Int32(ws)
            block_n = dest_i * fx.Int32(n_blocks_per_peer) + n_in_shard
        elif const_expr(xcd_swizzle > 0):
            block_m, block_n = _xcd_swizzle_any(
                ceildiv(c_m, TILE), n_blocks, wgm=xcd_swizzle
            )
        else:
            block_m, block_n = split_row_major_2d(fx.block_idx.x, n_blocks)

        # The tile's first output column (cfg.tile_col): a ragged shard's last
        # tile is shifted back inside the shard.
        if const_expr(ragged):
            dest_t = block_n // fx.Int32(n_blocks_per_peer)
            j_col = (block_n - dest_t * fx.Int32(n_blocks_per_peer)) * TILE
            col0 = dest_t * fx.Int32(shard_n) + arith.select(
                j_col < fx.Int32(last_col), j_col, fx.Int32(last_col)
            )
        else:
            col0 = block_n * TILE

        offs = (
            (block_m * TILE) * K,
            (block_m * TILE + HALF) * K,
            col0 * K,
            (col0 + HALF) * K,
        )
        gA = make_bf16_buffer_tensor(A)
        gB = make_bf16_buffer_tensor(B_T)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off = compute_global_swizzle_bf16(lane_id, wave_id, K, G2S_STEPS)
        bf16_t = fx.BFloat16.ir_type
        # The wave index as an SGPR: the copies' LDS address (M0) is then
        # scalar arithmetic.
        g2s_wave = fx.Int32(rocdl.readfirstlane(i32_type(), fx.Int32(wave_id)))
        a_g2s = G2SLoader(a_div, gl_off, G2S_STEPS, bf16_t, g2s_wave)
        b_g2s = G2SLoader(b_div, gl_off, G2S_STEPS, bf16_t, g2s_wave)
        a_s2r = _S2R(wave_m)
        b_s2r = _S2R(wave_n)

        # The mainloop's asm copies, per half: a descriptor from the half's
        # first row, num_records cut to the bytes left in the tensor (none
        # past its end); soffset, K tile k's byte offset; the step's VGPR byte
        # offset, the atom's swizzled map; and M0, the step's slot in the
        # buffer (G2SLoader._lds_dst_at).
        vo = [fx.Int32(o) * 2 for o in gl_off]
        m0_at = {}
        for blist in bufs:
            for buf in blist:
                m0_at[id(buf)] = fx.Int32(fx.ptrtoint(buf.ptr)) + g2s_wave * 1024
        a_addr = fx.Int64(fx.ptrtoint(fx.get_iter(A)))
        b_addr = fx.Int64(fx.ptrtoint(fx.get_iter(B_T)))
        a_bytes = fx.Int64(fx.get_scalar(fx.cosize(fx.get_layout(A)))) * 2
        b_bytes = fx.Int64(fx.get_scalar(fx.cosize(fx.get_layout(B_T)))) * 2

        def half_cp(addr, nbytes, off):
            ob = fx.Int64(off) * 2
            nr = arith.select(nbytes > ob, nbytes - ob, fx.Int64(0))
            rsrc = _rsrc_v4(addr + ob, nr)

            def cp(buf, k, step):
                return (
                    rsrc,
                    fx.Int32(k) * (BLOCK_K * 2),
                    vo[step],
                    m0_at[id(buf)] + step * N_WAVES * 1024,
                )

            return cp

        cps = (
            half_cp(a_addr, a_bytes, offs[0]),
            half_cp(a_addr, a_bytes, offs[1]),
            half_cp(b_addr, b_bytes, offs[2]),
            half_cp(b_addr, b_bytes, offs[3]),
        )

        # Where C goes: kernels_fused_bf16.py's store, two N tiles at a time.
        if const_expr(local):
            store_c = _PairedStore(
                AgStoreC(
                    C, c_m, c_n, lambda i, j: i * 2 + j, N_TILES, 2, out_dtype="bf16"
                )
            )
        else:
            dest_blk = block_n // fx.Int32(n_blocks_per_peer)
            win_base = fx.Int64(w_pre.lsa_ptr(rank, 0))
            staged_at = fx.Int64(staging_off) + fx.Int64(dest_blk) * fx.Int64(
                cap_slab_bytes
            )
            # `dest == rank` goes straight into this rank's own recv slot: the
            # puts skip self, so a staged own slab would be stranded.
            if const_expr(self_to_recv):
                store_base = wave_uniform_i64(
                    win_base
                    + arith.select(
                        dest_blk == fx.Int32(rank),
                        fx.Int64(my_recv_slot),
                        staged_at,
                    )
                )
            else:
                store_base = wave_uniform_i64(win_base + staged_at)
            store_c = _PairedStore(
                _A2aBf16StoreC(
                    C,
                    c_m,
                    fx.Int32(shard_n),
                    lambda i, j: i * 2 + j,
                    N_TILES,
                    2,
                    out_dtype="bf16",
                    peer_rsrc=create_buffer_resource_from_addr(
                        store_base, num_records_bytes=slab_bytes
                    ),
                    dest_col_base=dest_blk * fx.Int32(shard_n),
                    peer_uncached=write_through,
                )
            )

        L = _L(a_g2s, b_g2s, a_s2r, b_s2r, bufs, offs, cps)
        acc, a0, b0 = _prologue(L)
        if const_expr(LOOP):
            a0, b0 = _tiles(L, acc, a0, b0, [0])
            state = _pack(acc, a0, b0)
            for t, st in range(fx.Int32(0), fx.Int32(N_PAIRS), fx.Int32(1), init=state):
                res = yield _pair(L, st, t)
            acc, a0, b0 = _unpack(res)
            a0, b0 = _tiles(L, acc, a0, b0, TAIL_KS)
        else:
            a0, b0 = _tiles(L, acc, a0, b0, list(range(KI)))
        acc = _finish(acc)

        base_row = block_m * TILE + wave_m * (N_TILES * 16)
        base_col = col0 + wave_n * (N_TILES * 16)
        store_c.store(acc[0], base_row, base_col)
        store_c.store(acc[1], base_row, base_col + HALF)
        store_c.store(acc[2], base_row + HALF, base_col)
        store_c.store(acc[3], base_row + HALF, base_col + HALF)

        def tail(unit):
            # The tail from the bitcode: block-cooperative, after the C stores.
            raw_cco.cco_fusion_gemm_a2a_tile_done(
                dc=dev_comm,
                win=win,
                block_m=unit,
                block_n=block_n,
                rank=rank,
                nbp=n_blocks_per_peer,
                chunks=chunks,
                plan=tail_plan,
                row_tile_bytes=row_tile_bytes,
                recv_off=my_recv_slot,
                staging_off=staging_off,
                cap_slab_bytes=cap_slab_bytes,
                counter_off=counter_off,
                lock_off=lock_off,
                credit_off=credit_off,
                flag_off=flag_off,
                queues=sdma_queues,
                credit=1 if credit else 0,
                emit_put=1 if emit_put else 0,
                ctr_acq_rel=1 if ctr_order == "acq_rel" else 0,
                fence=PRODUCER_FENCES[fence],
            )

        if const_expr(partial):
            # One report per 128-row granule inside M: a tile's first granule
            # always is, the last tile's later ones may not be (block-uniform).
            tail(block_m * fx.Int32(per_tile))
            for u in range_constexpr(1, per_tile):
                unit = block_m * fx.Int32(per_tile) + fx.Int32(u)
                if unit < fx.Int32(tail_units):
                    tail(unit)
        elif const_expr(fuse):
            tail(block_m)
        elif const_expr(not local):
            # The staging GEMM: retire this block's stores and agree block-wide
            # that they are; the scatter kernel publishes them.
            _wait(vm=0)
            fgpu.barrier()

    # The launch's N tiles: c_n's, or the staged map's ceil(shard_n / TILE)
    # per destination. Chosen here, outside the traced launcher.
    if local:

        def _grid(c_m, c_n):
            return ceildiv(c_m, TILE) * ceildiv(c_n, TILE)

    else:

        def _grid(c_m, c_n):
            return ceildiv(c_m, TILE) * fx.Int32(n_blocks_staged)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        dev_comm: Int64,
        win: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = _grid(c_m, c_n)
        kernel_gemm_a2a_bf16_4w(
            A,
            B_T,
            C,
            c_m,
            c_n,
            dev_comm,
            win,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{N_THREADS},{N_THREADS}",
            },
        ).launch(grid=(grid_x, 1, 1), block=(N_THREADS, 1, 1), stream=stream)

    return launch


__all__ = ["compile_bf16_gemm_a2a_4w"]
