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
"""The bf16 GEMM with the all-to-all absorbed into its epilogue.

The bf16 counterpart of ``kernels_fused.py``: the same window, the same
destination map, the same walk and the same tail, around ``gemm_ag``'s bf16
8-wave GEMM instead of the fp8 one. A and B are bf16 ``[M, K]`` and ``[N, K]``,
B as stored (no preshuffle), and there are no scales.

C lands where the fp8 kernel's does: element ``(row, col)`` at
``row*shard_n + (col - dest*shard_n)`` of destination ``dest``'s slab of the
staging region (or this rank's own recv slot for its own columns), and the
tail -- the chunk counter, the credit, the put -- is the cco device bitcode's
``cco_fusion_gemm_a2a_tile_done``. Without a staging region (``cfg.staged=False``)
the GEMM stores a plain row-major ``[M, N]`` C, for ``gemm-only``.

A destination's shard need not be a whole number of 256-wide tiles -- MiniMax
H3's qkv projection gives each of 8 ranks 2688 columns, 10.5 tiles -- and there
are two ways to take it. The N tile may be 128 (``BLOCK_N_NARROW``), whose bf16
store is one 8-byte access per lane (``tile_constants(narrow_bf16_store=True)``)
rather than the 16-byte pair the 256-wide tile makes with ``permlane16_swap``.
Or the shard is ragged (``cfg.ragged_n``): ``ceil(shard_n / 256)`` tiles, the
last shifted back to end on the shard's last column, so it recomputes and
re-stores the previous tile's last 128 columns -- the same bytes, as every tile
accumulates the same K steps in the same order -- and never reads B past the
shard. 256x256 is the tile that runs at hipBLASLt's speed; 128-wide ones do not.

``m`` need not be whole row tiles either (``cfg.partial_m``, e.g. 3968 rows at
``BLOCK_M=256``): the last row tile's rows past ``m`` load zeros (A's descriptor
ends at ``m``) and are not stored (the slab's does), and the tail counts and
posts in 128-row granules (``cfg.granule_plan()``) -- a 256-row tile reports as
its granules -- so the last chunk's put is its exact rows, not a whole tile's
past the end of the slab.

**The mainloop is a copy of ``gemm_ag``'s ``compile_bf16_gemm_ag`` (split-K
left out), and the walk, the staging map and the tail of ``kernels_fused.py``.**
A fix to either belongs here too.
"""

# NOTE: no `from __future__ import annotations`, deliberately: `fx.struct` reads
# the `SharedStorage` field annotations as live objects (see _gemm_a8w8_8wave.py).

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl import _bindings as raw_cco
from mori.cco.device.flydsl.buffer import create_buffer_resource_from_addr
from mori.cco.device.fusion import MAX_PLAN_CHUNKS, PRODUCER_FENCES

from ..gemm_ar._compat import wave_uniform_i64
from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    _xcd_swizzle_any,
    ceildiv,
    split_row_major_2d,
    wait_barrier,
)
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
from .layout import DEFAULT_BLOCK_M, DEFAULT_BLOCK_N, TILE_M_GRANULE


class _A2aBf16StoreC(AgStoreC):
    """``AgStoreC`` into the destination's compact ``[M, shard_n]`` slab.

    The descriptor is the slab, so the store index is ``row*shard_n`` plus the
    column within the destination's shard: ``store`` takes the global column
    and subtracts the shard's first. ``AgStoreC``'s ``oob`` (``c_rows *
    c_cols``) then lands one past the slab.
    """

    def __init__(self, *args, dest_col_base, **kwargs):
        super().__init__(*args, **kwargs)
        self._dest_col_base = dest_col_base

    def store(self, c_frag, base_row, base_col):
        super().store(c_frag, base_row, base_col - self._dest_col_base)


def compile_bf16_gemm_a2a(
    cfg,
    rank: int,
    *,
    K: int,
    BLOCK_M: int = DEFAULT_BLOCK_M,
    BLOCK_N: int = DEFAULT_BLOCK_N,
    waves_per_eu: int = 2,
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
    wait_policy: str = "tuned",
    fence: str = "none",
    peer_uncached: bool = True,
):
    """The bf16 GEMM with its C staged per destination and pushed by the copy
    engines (``fuse=True``), the same staging GEMM without the puts
    (``fuse=False``, the split path's compute), or, on a config without a
    staging region, the plain GEMM into ``C`` (``gemm-only``).

    The arguments are ``compile_fused_gemm_a2a``'s, less ``quant``,
    ``b_preshuffled``, ``staging_store`` (``buffer`` only) and ``stamp_off``;
    ``wait_policy`` is ``compile_bf16_gemm_ag``'s. ``peer_uncached`` and
    ``fence`` are the fused path's publication, as there: by default the staged
    C is stored write-through (``sc0|sc1``) and the tail fences nothing.

    Returns ``launch(A, B_T, C, c_m, c_n, dev_comm, win, stream=...)``: ``A`` and
    ``B_T`` flat **int16** views of bf16 ``[M, K]`` and ``[N, K]``, no scales.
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
    if wait_policy not in ("tuned", "safe", "conservative"):
        raise ValueError(
            f"wait_policy must be tuned, safe or conservative, got {wait_policy!r}"
        )
    if (BLOCK_M, BLOCK_N) != (cfg.block_m, cfg.block_n):
        raise ValueError(
            f"tile ({BLOCK_M}, {BLOCK_N}) disagrees with the config's "
            f"({cfg.block_m}, {cfg.block_n}); the destination map is derived from "
            f"the config's, so the two must be the same"
        )
    if cfg.elem_bytes != 2:
        raise ValueError(
            f"C is bf16: the config's elem_bytes must be 2, got {cfg.elem_bytes}"
        )
    if K % BLOCK_K or K < 2 * BLOCK_K:
        raise ValueError(
            f"K={K} must be a multiple of {BLOCK_K} and at least {2 * BLOCK_K}: the "
            f"mainloop prefetches a second K block and runs two tail steps"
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
    last_col = shard_n - BLOCK_N
    n_blocks_staged = cfg.n_blocks
    # The tail's row unit: the tile, or with a partial last row tile the
    # 128-row granule, each tile reporting its granules inside the M range.
    partial = cfg.partial_m and fuse
    per_tile = BLOCK_M // TILE_M_GRANULE if partial else 1
    tail_plan = cfg.granule_plan() if partial else chunk_sizes
    tail_units = cfg.m_granules if partial else cfg.m_tiles
    row_tile_bytes = (TILE_M_GRANULE if partial else BLOCK_M) * shard_n * 2

    tc = tile_constants(BLOCK_M, BLOCK_N, "bf16", narrow_bf16_store=True)
    N_TILES_A, N_TILES_B = tc["N_TILES_A"], tc["N_TILES_B"]
    N_ACCUMS = tc["N_ACCUMS"]
    LDS_BLOCK_M, LDS_BLOCK_N = tc["LDS_BLOCK_M"], tc["LDS_BLOCK_N"]
    N_LDS_STEPS_A, N_LDS_STEPS_B = tc["N_LDS_STEPS_A"], tc["N_LDS_STEPS_B"]
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size, b_lds_size = tc["a_lds_size"], tc["b_lds_size"]
    K_ITERS = K // BLOCK_K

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

    mode = "sdma" if fuse else ("local" if local else "stage")
    # The fused path's publication in the name: write-through (U) or cached (C)
    # staged C, then the fence's initial.
    write_through = bool(fuse and peer_uncached)
    publication = f"_{'U' if write_through else 'C'}{fence[0]}" if fuse else ""
    _kname = (
        f"mori_a2a_bf16_{mode}_8w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_k{K}_"
        f"{'r' if rotated else 'l'}s{n_stripe}"
        f"c{chunks}{'p' + '_'.join(map(str, chunk_sizes)) if uneven else ''}"
        f"q{sdma_queues}{'S' if self_to_recv else 'A'}"
        f"{'p' if emit_put else 'x'}"
        f"{'' if credit or not fuse else '_nc'}"
        f"{'_ar' if fuse and ctr_order == 'acq_rel' else ''}"
        f"{publication}"
        f"{f'_sc{sched_off}' if sched_off else ''}"
        f"{f'_rg{shard_n}' if ragged else ''}{f'_pm{cfg.m}' if cfg.partial_m else ''}"
        f"_{waves_per_eu}x{xcd_swizzle}w{wait_policy[0]}_r{rank}"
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
    def kernel_gemm_a2a_bf16(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        dev_comm: Int64,
        win: Int64,
    ):
        if const_expr(local):
            n_blocks = ceildiv(c_n, BLOCK_N)
        else:
            # ceil(shard_n / BLOCK_N) per destination (cfg.n_blocks).
            n_blocks = fx.Int32(n_blocks_staged)
        w_pre = cco.CachedWindow(win)
        if const_expr(credit):
            raw_cco.cco_fusion_credit_begin(
                win=win, rank=rank, ws=ws, credit_off=credit_off, flag_off=flag_off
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

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4

        # The walk: kernels_fused.py's.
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
                ceildiv(c_m, BLOCK_M), n_blocks, wgm=xcd_swizzle
            )
        else:
            block_m, block_n = split_row_major_2d(fx.block_idx.x, n_blocks)

        # The tile's first output column (cfg.tile_col): a ragged shard's last
        # tile is shifted back inside the shard.
        if const_expr(ragged):
            dest_t = block_n // fx.Int32(n_blocks_per_peer)
            j_col = (block_n - dest_t * fx.Int32(n_blocks_per_peer)) * BLOCK_N
            col0 = dest_t * fx.Int32(shard_n) + arith.select(
                j_col < fx.Int32(last_col), j_col, fx.Int32(last_col)
            )
        else:
            col0 = block_n * BLOCK_N

        A0_gl_offset = (block_m * BLOCK_M) * K
        A1_gl_offset = (block_m * BLOCK_M + LDS_BLOCK_M) * K
        # No preshuffle: B advances by BLOCK_K like A.
        B_K_STEP = BLOCK_K
        B0_gl_offset = col0 * K
        B1_gl_offset = (col0 + LDS_BLOCK_N) * K

        gA = make_bf16_buffer_tensor(A)
        gB = make_bf16_buffer_tensor(B_T)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle_bf16(lane_id, wave_id, K, N_LDS_ROUNDS)
        gl_off_b = compute_global_swizzle_bf16(lane_id, wave_id, K, N_LDS_ROUNDS)

        mfma = _SwappedMfma(MfmaBf16(N_TILES_B, N_TILES_A))
        BF16_IR_t = fx.BFloat16.ir_type
        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, BF16_IR_t, wave_id)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, BF16_IR_t, wave_id)
        a_s2r = S2RLoaderBf16(wave_m, N_TILES_A)
        b_s2r = S2RLoaderBf16(wave_n, N_TILES_B)

        # Where C goes: kernels_fused.py's staging map (buffer store), or C.
        if const_expr(local):
            store_c = AgStoreC(
                C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B, out_dtype="bf16"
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
            store_c = _A2aBf16StoreC(
                C,
                c_m,
                fx.Int32(shard_n),
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                out_dtype="bf16",
                peer_rsrc=create_buffer_resource_from_addr(
                    store_base, num_records_bytes=slab_bytes
                ),
                dest_col_base=dest_blk * fx.Int32(shard_n),
                peer_uncached=write_through,
            )

        # ---- the bf16 8-wave GEMM, as compile_bf16_gemm_ag runs it ----
        c00_frag = [mfma.zero_value] * N_ACCUMS
        c01_frag = [mfma.zero_value] * N_ACCUMS
        c10_frag = [mfma.zero_value] * N_ACCUMS
        c11_frag = [mfma.zero_value] * N_ACCUMS

        b_g2s.load(b_cur0, B0_gl_offset + 0 * B_K_STEP)
        a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
        b_g2s.load(b_cur1, B1_gl_offset + 0 * B_K_STEP)
        a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)

        if wave_m == 1:
            rocdl.s_barrier()

        _wb(N_LDS_STEPS_A + N_LDS_STEPS_B)

        b_g2s.load(b_next0, B0_gl_offset + 1 * B_K_STEP)
        a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
        b_g2s.load(b_next1, B1_gl_offset + 1 * B_K_STEP)

        _wb(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        for k in range_constexpr(K_ITERS - 2):
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            _wait_lds_reads()
            rocdl.s_barrier()

            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

            b1_frag = b_s2r.load(b_cur1)
            b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * B_K_STEP)
            rocdl.s_barrier()

            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

            a1_frag = a_s2r.load(a_cur1)
            a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
            rocdl.s_barrier()

            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

            b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * B_K_STEP)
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
        a_g2s.load(a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K)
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

        wave_n_offset = wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = block_m * BLOCK_M + wave_m_offset
        base_col = col0 + wave_n_offset

        # Close the half-wave barrier the prologue opened (compile_bf16_gemm_ag).
        if wave_m == 0:
            rocdl.s_barrier()

        store_c.store(c00_frag, base_row + 0, base_col + 0)
        store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
        store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
        store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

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
            wait_barrier(0)
            fgpu.barrier()

    # The launch's N tiles: c_n's, or the staged map's ceil(shard_n / BLOCK_N)
    # per destination. Chosen here, outside the traced launcher.
    if local:

        def _grid(c_m, c_n):
            return ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)

    else:

        def _grid(c_m, c_n):
            return ceildiv(c_m, BLOCK_M) * fx.Int32(n_blocks_staged)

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
        kernel_gemm_a2a_bf16(
            A,
            B_T,
            C,
            c_m,
            c_n,
            dev_comm,
            win,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


__all__ = ["compile_bf16_gemm_a2a"]
