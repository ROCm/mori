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
8-wave kernel; the mainloop is ``gemm_ar/_gemm_a16w16_4wave.py``'s, whose
docstring has its design. It computes every C element with the same
instructions in the same order, so its output is the 8-wave kernel's, byte for
byte. Here the mainloop walks ``[M, K]`` and ``[N, K]`` in order: K tile ``k``
is ``k * BLOCK_K`` elements into every row of both.
"""

# NOTE: no `from __future__ import annotations`, deliberately: `fx.struct` reads
# the `SharedStorage` field annotations as live objects (see _gemm_a8w8_8wave.py).

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl import _bindings as raw_cco
from mori.cco.device.flydsl.buffer import create_buffer_resource_from_addr
from mori.cco.device.fusion import MAX_PLAN_CHUNKS, PRODUCER_FENCES

from ..gemm_ar import _gemm_a16w16_4wave as w4
from ..gemm_ar._compat import wave_uniform_i64
from ..gemm_ar._gemm_a16w16_4wave import HALF, N_THREADS, N_TILES, TILE
from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    _xcd_swizzle_any,
    ceildiv,
    split_row_major_2d,
)
from ..gemm_ar._gemm_a16w16_8wave import (
    BLOCK_K,
    AgStoreC,
    compute_global_swizzle_bf16,
    make_bf16_buffer_tensor,
)
from .kernels_fused_bf16 import _A2aBf16StoreC
from .layout import TILE_M_GRANULE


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

    ml = w4.Mainloop(KI)
    N_PAIRS = ml.n_pairs
    SharedStorage = w4.lds_storage()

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
        bufs = w4.lds_halves(lds)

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
        gl_off = compute_global_swizzle_bf16(lane_id, wave_id, K, w4.G2S_STEPS)
        bf16_t = fx.BFloat16.ir_type
        g2s_wave = w4.wave_sgpr(wave_id)
        a_g2s = G2SLoader(a_div, gl_off, w4.G2S_STEPS, bf16_t, g2s_wave)
        b_g2s = G2SLoader(b_div, gl_off, w4.G2S_STEPS, bf16_t, g2s_wave)
        a_s2r = w4.S2R(wave_m)
        b_s2r = w4.S2R(wave_n)

        # The mainloop's asm copies, per half (w4.half_copy): K tile k is
        # k * BLOCK_K elements into a row of either operand.
        vo = [fx.Int32(o) * 2 for o in gl_off]
        m0_at = w4.copy_m0(bufs, g2s_wave)
        a_addr = w4.tensor_addr(A)
        b_addr = w4.tensor_addr(B_T)
        a_bytes = w4.tensor_bytes(A)
        b_bytes = w4.tensor_bytes(B_T)

        def soff(k):
            return fx.Int32(k) * (BLOCK_K * 2)

        cps = (
            w4.half_copy(a_addr, a_bytes, offs[0], vo, m0_at, soff),
            w4.half_copy(a_addr, a_bytes, offs[1], vo, m0_at, soff),
            w4.half_copy(b_addr, b_bytes, offs[2], vo, m0_at, soff),
            w4.half_copy(b_addr, b_bytes, offs[3], vo, m0_at, soff),
        )

        # Where C goes: kernels_fused_bf16.py's store, two N tiles at a time.
        if const_expr(local):
            store_c = w4.PairedStore(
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
            store_c = w4.PairedStore(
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

        L = w4.Halves(a_g2s, b_g2s, a_s2r, b_s2r, bufs, offs, cps)
        acc, a0, b0 = ml.prologue(L)
        if const_expr(ml.loop):
            a0, b0 = ml.tiles(L, acc, a0, b0, [0])
            state = ml.pack(acc, a0, b0)
            for t, st in range(fx.Int32(0), fx.Int32(N_PAIRS), fx.Int32(1), init=state):
                res = yield ml.pair(L, st, t)
            acc, a0, b0 = ml.unpack(res)
            a0, b0 = ml.tiles(L, acc, a0, b0, ml.tail_ks)
        else:
            a0, b0 = ml.tiles(L, acc, a0, b0, list(range(KI)))
        acc = ml.finish(acc)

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
            w4.wait(vm=0)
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
