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
"""The 8-wave bf16 GEMM with the all-to-all that feeds it absorbed into it.

The bf16 counterpart of ``kernels.py``'s ``compile_a2a_gemm``, over the same
window (``A2aGemmConfig`` with ``elem_bytes=2``): block 0 posts every band to
every peer, the tiles go band-major with block 0 on the last, and a tile waits
for a remote band per K segment (``wait="segment"``) or once per tile
(``"tile"``) -- the protocol is the cco device bitcode's ``cco_fusion_a2ag_*``,
as there. ``build_phases`` serves both dtypes unchanged: it moves bytes.

A is bf16 ``[m_local, k_shard]`` per source, B the plain bf16 ``[N, K]`` (no
preshuffle), C bf16 ``[m_local, N]``; no scales. The mainloop is ``gemm_ag``'s
bf16 8-wave GEMM (``compile_bf16_gemm_ag``) with A addressed one source segment
at a time, as the fp8 kernel addresses it: row stride ``k_shard``, a base per
segment, this rank's own segment first. Its K step is 64 elements, so a segment
is ``k_shard / 64`` steps. **A fix to either the bf16 mainloop or the fp8
kernel's segment addressing and waits belongs here too.**
"""

# NOTE: no `from __future__ import annotations`, deliberately: `fx.struct` reads
# the `SharedStorage` field annotations as live objects (see _gemm_a8w8_8wave.py).

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int64

from mori.cco.device.flydsl import _bindings as raw_cco
from mori.cco.device.fusion import Segment

from ..gemm_ar._gemm_a8w8_8wave import G2SLoader, split_row_major_2d, wait_barrier
from ..gemm_ar._gemm_a16w16_8wave import (
    BLOCK_K,
    AgStoreC,
    MfmaBf16,
    S2RLoaderBf16,
    _wait_lds_reads,
    compute_global_swizzle_bf16,
    make_bf16_buffer_tensor,
    tile_constants,
)
from ..gemm_ar.kernels_fused import _SwappedMfma
from .kernels import ACQUIRE_MODES, WAIT_MODES
from .layout import BF16_BYTES, BLOCK_K_BF16

assert BLOCK_K == BLOCK_K_BF16, "the layout's bf16 K step is the GEMM's"


def compile_bf16_a2a_gemm(
    cfg,
    rank: int,
    *,
    N: int,
    BLOCK_N: int = 256,
    fuse: bool = True,
    self_from_send: bool = True,
    waves_per_eu: int = 2,
    sdma_queues: int = 1,
    wait: str = "segment",
    acquire: str = "inv",
    wait_policy: str = "tuned",
):
    """Compile the all-to-all + bf16 GEMM (``fuse=True``) or the plain bf16 GEMM
    over an already-filled ``recv`` (``fuse=False``).

    The arguments are ``compile_a2a_gemm``'s, less the diagnostics; ``BLOCK_N``
    may also be 128 (``tile_constants(narrow_bf16_store=True)``) and
    ``wait_policy`` is ``compile_bf16_gemm_ag``'s.

    ``m_local`` need not be whole row tiles (``cfg.partial_m``, 3968 tokens at
    ``block_m=256``): the last tile's rows past ``m_local`` read what lies past
    them in the window -- its band's padding in ``recv``, the next slab in
    ``send`` -- and the C store, bounded at ``[m_local, N]``, drops them.

    Returns ``launch(A, B_T, C, dev_comm, win, stream=...)``: ``A`` is the window
    from ``send_off`` for ``operand_bytes`` bytes and ``B_T`` the plain ``[N, K]``
    weight, both flat **int16** views of bf16; ``C`` ``[m_local, N]`` bf16.
    """
    cfg.validate()
    if cfg.elem_bytes != BF16_BYTES:
        raise ValueError(
            f"the bf16 GEMM needs a config with elem_bytes={BF16_BYTES}, got "
            f"{cfg.elem_bytes}"
        )
    if wait not in WAIT_MODES:
        raise ValueError(f"wait must be one of {WAIT_MODES}, got {wait!r}")
    if acquire not in ACQUIRE_MODES:
        raise ValueError(f"acquire must be one of {ACQUIRE_MODES}, got {acquire!r}")
    if wait_policy not in ("tuned", "safe", "conservative"):
        raise ValueError(
            f"wait_policy must be tuned, safe or conservative, got {wait_policy!r}"
        )
    if fuse and not self_from_send:
        raise ValueError(
            "the fused path pushes from send, so it reads its own from there"
        )
    ws = cfg.world_size
    K = cfg.k
    KS = cfg.k_steps_per_shard
    K_SHARD = cfg.k_shard
    BLOCK_M = cfg.block_m
    M = cfg.m_local
    if N % BLOCK_N:
        raise ValueError(f"N={N} must be a multiple of BLOCK_N={BLOCK_N}")

    tc = tile_constants(BLOCK_M, BLOCK_N, "bf16", narrow_bf16_store=True)
    N_TILES_A, N_TILES_B = tc["N_TILES_A"], tc["N_TILES_B"]
    N_ACCUMS = tc["N_ACCUMS"]
    LDS_BLOCK_M, LDS_BLOCK_N = tc["LDS_BLOCK_M"], tc["LDS_BLOCK_N"]
    N_LDS_STEPS_A, N_LDS_STEPS_B = tc["N_LDS_STEPS_A"], tc["N_LDS_STEPS_B"]
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size, b_lds_size = tc["a_lds_size"], tc["b_lds_size"]
    K_ITERS = K // BLOCK_K

    nb = N // BLOCK_N
    mtpc = cfg.m_tiles_per_chunk
    tiles = cfg.m_tiles * nb

    # K step j -> (source, A offset, B offset) in bf16 elements, all
    # compile-time: this rank's own segment first, then the others
    # rank-rotated, as kernels.py walks them.
    def _src(j):
        return (rank + j // KS) % ws

    def a_off(j):
        seg = cfg.segment_off(_src(j), rank, self_from_send=self_from_send)
        return seg // BF16_BYTES + (j % KS) * BLOCK_K

    def b_off(j):
        return (_src(j) * KS + j % KS) * BLOCK_K

    def waits_before(j):
        return fuse and wait == "segment" and j % KS == 0 and _src(j) != rank

    # The poster's payload: send[p] into p's recv[rank], one band per put.
    post_seg0 = Segment(
        src=cfg.send_off,
        src_peer=cfg.slab_bytes,
        dst=cfg.recv_slot_off(rank),
        chunk=cfg.chunk_bytes,
        width=cfg.chunk_bytes,
    )

    # compile_bf16_gemm_ag's waits, unchanged (see its comments).
    def _wb(tuned):
        if wait_policy == "conservative":
            return wait_barrier(0)
        return wait_barrier(tuned)

    _MAIN_WAIT = (
        N_LDS_STEPS_A + 2 * N_LDS_STEPS_B
        if wait_policy in ("safe", "conservative")
        else min(
            2 * N_LDS_STEPS_A + N_LDS_STEPS_B,
            N_LDS_STEPS_A + 2 * N_LDS_STEPS_B,
        )
    )

    _kname = (
        f"mori_a2a_gemm_bf16_{'fused' if fuse else 'plain'}"
        f"{'' if self_from_send else '_rv'}_8w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}"
        f"_k{K}_n{N}_ml{M}_w{ws}_c{cfg.chunks}{'_wt' if wait == 'tile' else ''}"
        f"{'_an' if acquire == 'none' else ''}_{waves_per_eu}w{wait_policy[0]}"
        f"_r{rank}"
    )

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.BFloat16, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.BFloat16, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.BFloat16, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.BFloat16, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.BFloat16, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.BFloat16, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.BFloat16, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.BFloat16, b_lds_size, 16]

    @flyc.kernel(name=_kname, known_block_size=[512, 1, 1])
    def kernel_a2a_gemm_bf16(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        dev_comm: Int64,
        win: Int64,
    ):
        tid = fx.thread_idx.x
        t = fx.block_idx.x

        if const_expr(fuse):
            # The protocol from the bitcode, as kernels.py calls it: the poster
            # (block 0), the walk with block 0 on the last tile, the gate.
            qid = fx.Int32(rank % sdma_queues)
            raw_cco.cco_fusion_a2a_gemm_post(
                dc=dev_comm,
                win=win,
                rank=rank,
                ws=ws,
                chunks=cfg.chunks,
                queues=sdma_queues,
                seg0=post_seg0,
            )
            t32 = fx.Int32(t)
            block_m = fx.Int32(
                raw_cco.cco_fusion_a2a_gemm_tile_m(t=t32, tiles=tiles, nb=nb)
            )
            block_n = fx.Int32(
                raw_cco.cco_fusion_a2a_gemm_tile_n(t=t32, tiles=tiles, nb=nb)
            )
            chunk = block_m // fx.Int32(mtpc)
            if const_expr(wait == "tile"):
                raw_cco.cco_fusion_a2a_gemm_wait_tile(
                    dc=dev_comm,
                    win=win,
                    rank=rank,
                    ws=ws,
                    chunk=chunk,
                    qid=qid,
                    sig_base_off=cfg.sig_base_off,
                    acquire=1 if acquire == "inv" else 0,
                )
        else:
            block_m, block_n = split_row_major_2d(t, nb)

        def wait_segment(j):
            """Every wave, before its first A load of step ``j``'s segment."""
            if const_expr(waits_before(j)):
                raw_cco.cco_fusion_a2a_gemm_wait_band(
                    dc=dev_comm,
                    win=win,
                    rank=rank,
                    src=_src(j),
                    chunk=chunk,
                    qid=qid,
                    sig_base_off=cfg.sig_base_off,
                    acquire=1 if acquire == "inv" else 0,
                )

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_cur_0
        a_cur1 = lds.A_lds_cur_1
        a_next0 = lds.A_lds_next_0
        a_next1 = lds.A_lds_next_1
        b_cur0 = lds.B_lds_cur_0
        b_cur1 = lds.B_lds_cur_1
        b_next0 = lds.B_lds_next_0
        b_next1 = lds.B_lds_next_1

        lane_id = tid % 64
        wave_id = tid // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4

        # A is per-source [m_local][k_shard]: the row stride is a segment's.
        A0_gl_offset = (block_m * BLOCK_M) * K_SHARD
        A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K_SHARD
        B0_gl_offset = (block_n * BLOCK_N) * K
        B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * K

        gA = make_bf16_buffer_tensor(A)
        gB = make_bf16_buffer_tensor(B_T)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle_bf16(lane_id, wave_id, K_SHARD, N_LDS_ROUNDS)
        gl_off_b = compute_global_swizzle_bf16(lane_id, wave_id, K, N_LDS_ROUNDS)

        mfma = _SwappedMfma(MfmaBf16(N_TILES_B, N_TILES_A))
        BF16_IR_t = fx.BFloat16.ir_type
        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, BF16_IR_t, wave_id)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, BF16_IR_t, wave_id)
        a_s2r = S2RLoaderBf16(wave_m, N_TILES_A)
        b_s2r = S2RLoaderBf16(wave_n, N_TILES_B)
        store_c = AgStoreC(
            C,
            fx.Int32(M),
            fx.Int32(N),
            mfma.idx,
            N_TILES_A,
            N_TILES_B,
            out_dtype="bf16",
        )

        # ---- the bf16 8-wave GEMM, as compile_bf16_gemm_ag runs it, with
        # A's K steps addressed per segment and the segment waits of kernels.py
        c00_frag = [mfma.zero_value] * N_ACCUMS
        c01_frag = [mfma.zero_value] * N_ACCUMS
        c10_frag = [mfma.zero_value] * N_ACCUMS
        c11_frag = [mfma.zero_value] * N_ACCUMS

        b_g2s.load(b_cur0, B0_gl_offset + b_off(0))
        a_g2s.load(a_cur0, A0_gl_offset + a_off(0))
        b_g2s.load(b_cur1, B1_gl_offset + b_off(0))
        a_g2s.load(a_cur1, A1_gl_offset + a_off(0))

        if wave_m == 1:
            rocdl.s_barrier()

        _wb(N_LDS_STEPS_A + N_LDS_STEPS_B)

        b_g2s.load(b_next0, B0_gl_offset + b_off(1))
        wait_segment(1)
        a_g2s.load(a_next0, A0_gl_offset + a_off(1))
        b_g2s.load(b_next1, B1_gl_offset + b_off(1))

        _wb(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        for k in range_constexpr(K_ITERS - 2):
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            a_g2s.load(a_next1, A1_gl_offset + a_off(k + 1))
            _wait_lds_reads()
            rocdl.s_barrier()

            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

            b1_frag = b_s2r.load(b_cur1)
            b_g2s.load(b_cur0, B0_gl_offset + b_off(k + 2))
            rocdl.s_barrier()

            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

            a1_frag = a_s2r.load(a_cur1)
            wait_segment(k + 2)
            a_g2s.load(a_cur0, A0_gl_offset + a_off(k + 2))
            rocdl.s_barrier()

            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

            b_g2s.load(b_cur1, B1_gl_offset + b_off(k + 2))
            _wb(_MAIN_WAIT)

            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)

            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 2
        b0_frag = b_s2r.load(b_cur0)
        a0_frag = a_s2r.load(a_cur0)
        rocdl.s_barrier()

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

        b1_frag = b_s2r.load(b_cur1)
        rocdl.s_barrier()

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

        a1_frag = a_s2r.load(a_cur1)
        a_g2s.load(a_next1, A1_gl_offset + a_off(K_ITERS - 1))
        wait_barrier(0)

        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

        b0_frag = b_s2r.load(b_next0)
        rocdl.s_barrier()

        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)

        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 1; the prefetches were drained above.
        a0_frag = a_s2r.load(a_cur0)
        rocdl.s_barrier()

        c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

        b1_frag = b_s2r.load(b_cur1)
        rocdl.s_barrier()

        c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

        a1_frag = a_s2r.load(a_cur1)
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, set_prio=False)
        c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, set_prio=False)
        rocdl.s_setprio(0)
        rocdl.s_barrier()

        base_row = block_m * BLOCK_M + wave_m * (N_TILES_A * 16)
        base_col = block_n * BLOCK_N + wave_n * (N_TILES_B * 16)
        # Close the half-wave barrier the prologue opened.
        if wave_m == 0:
            rocdl.s_barrier()
        store_c.store(c00_frag, base_row + 0, base_col + 0)
        store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
        store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
        store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

        if const_expr(fuse):
            # The poster's deferred quiet, after block 0's own tile.
            raw_cco.cco_fusion_a2a_gemm_drain(
                dc=dev_comm, rank=rank, ws=ws, queues=sdma_queues
            )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        dev_comm: Int64,
        win: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel_a2a_gemm_bf16(
            A,
            B_T,
            C,
            dev_comm,
            win,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(tiles, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


__all__ = ["compile_bf16_a2a_gemm"]
