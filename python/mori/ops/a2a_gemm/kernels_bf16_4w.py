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
"""The all-to-all + bf16 GEMM of ``kernels_bf16.py`` on four waves (``A2aGemmOp(waves=4)``).

The same window, poster, band-major walk with block 0 on the last tile, gate,
drain and C store as the 8-wave kernel; the mainloop is
``gemm_ar/_gemm_a16w16_4wave.py``'s (its docstring has the design), at
256x256 only. A tile walks K the 8-wave kernel's way -- this rank's own
segment first, then the other sources rank-rotated, B's K offset with them --
so it computes every C element with the same instructions in the same order
and returns the 8-wave kernel's bytes.

What differs from gemm_a2a's 4-wave kernel is where K tile ``k`` lies. A's
row stride is a segment's (``k_shard``), and tile ``k`` is step ``k % KS`` of
source ``(rank + k // KS) % world``'s segment: ``send[rank]`` for the own one,
``recv[src]`` for the others. B's is column ``((rank * KS + k) % KI) * 64`` of
``[N, K]``. Both are the ``soffset`` of the tile's copies (``half_copy``), so
each half keeps one descriptor. In the unrolled tiles they are constants; the
``scf.for`` over pairs of tiles carries them (``_SegmentWalk``) and steps them
with adds and selects spread over the MFMAs. Computed from an i32 ``k`` they
took a division by KS and the source's wrap, up to 30 scalar instructions a
tile, most of them after its barrier and before its first MFMA, where all
four waves waited on them: that halved the GEMM's gain from four waves
(README, "BF16 on four waves").

**The wait is per tile only** (``wait="tile"``, ``op.BF16_WAIT``): thread 0
waits for the tile's band from every source before the prologue, and nothing
in the mainloop waits. ``wait="segment"`` would put a wave-level gate before
each remote segment's first copy, two K tiles ahead of its MFMAs, inside the
loop. On the 8-wave kernel at MiniMax-H3's o-projection it was 0.9-3.2 %
slower than ``tile`` at four bands and within 0.5 % at eight, even with the
acquire dropped (README, "BF16"), so this kernel does not take it.
"""

# NOTE: no `from __future__ import annotations`, deliberately: `fx.struct` reads
# the `SharedStorage` field annotations as live objects (see _gemm_a8w8_8wave.py).

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr
from flydsl.expr.typing import Int64

from mori.cco.device.flydsl import _bindings as raw_cco
from mori.cco.device.fusion import Segment

from ..gemm_ar import _gemm_a16w16_4wave as w4
from ..gemm_ar._gemm_a16w16_4wave import HALF, N_THREADS, N_TILES, TILE
from ..gemm_ar._gemm_a8w8_8wave import G2SLoader, split_row_major_2d
from ..gemm_ar._gemm_a16w16_8wave import (
    BLOCK_K,
    AgStoreC,
    compute_global_swizzle_bf16,
    make_bf16_buffer_tensor,
)
from .kernels import ACQUIRE_MODES
from .layout import BF16_BYTES, BLOCK_K_BF16

assert BLOCK_K == BLOCK_K_BF16, "the layout's bf16 K step is the GEMM's"

#: The fused path's waits here: per tile, and ``none``, the diagnostic with no
#: waits (``bench_a2a_gemm.py --wait none``).
WAIT_MODES_4W = ("tile", "none")


class _SegmentWalk:
    """Where the mainloop's copies read, as its ``scf.for`` carries it
    (``w4.Mainloop``'s walk): a token is K tile k's A and B ``soffset``, its
    step in the segment (``k % KS``) and the next segment's A offset. The next
    tile's token is adds and selects, no division."""

    width = 4

    def __init__(self, *, rank, ws, ks, ki, seg, recv_rel, slot, tile_bytes):
        self.rank, self.ws, self.ks, self.ki = rank, ws, ks, ki
        self.seg, self.recv_rel, self.slot, self.tb = seg, recv_rel, slot, tile_bytes

    def _src(self, q):
        return (self.rank + q) % self.ws

    def at(self, k):
        if k >= self.ki:  # past the last tile (a loop with no pairs): unused
            return (0, 0, 0, 0)
        q, r = divmod(k, self.ks)
        na = self.seg[self._src(q + 1)] if q + 1 < self.ws else 0
        return (
            self.seg[self._src(q)] + r * self.tb,
            ((self.rank * self.ks + k) % self.ki) * self.tb,
            r,
            na,
        )

    def steps(self, get, out):
        # Four thunks of two to four instructions (a phase's odd MFMAs have
        # room for about three each). Past the first segment every source is
        # a recv slot, recv_rel + src * slot, so the next one's is ``slot``
        # further, wrapping to src 0; B wraps to column 0 where the sources do.
        h = {}
        I32 = fx.Int32

        def b_next():
            h["tok"] = get()
            b1 = h["tok"][1] + I32(self.tb)
            h["b"] = arith.select(b1 == I32(self.ki * self.tb), I32(0), b1)

        def base_next():
            n1 = h["tok"][3] + I32(self.slot)
            h["nadv"] = arith.select(
                n1 == I32(self.recv_rel + self.ws * self.slot), I32(self.recv_rel), n1
            )

        def a_r_next():
            a, _, r, _ = h["tok"]
            h["a1"], h["r1"] = a + I32(self.tb), r + I32(1)

        def at_edge():
            na = h["tok"][3]
            edge = h["r1"] == I32(self.ks)
            out[:] = [
                arith.select(edge, na, h["a1"]),
                h["b"],
                arith.select(edge, I32(0), h["r1"]),
                arith.select(edge, h["nadv"], na),
            ]

        return [b_next, base_next, a_r_next, at_edge]


def compile_bf16_a2a_gemm_4w(
    cfg,
    rank: int,
    *,
    N: int,
    BLOCK_N: int = TILE,
    fuse: bool = True,
    self_from_send: bool = True,
    sdma_queues: int = 1,
    wait: str = "tile",
    acquire: str = "inv",
):
    """``compile_bf16_a2a_gemm`` on four waves: the same arguments, less
    ``waves_per_eu`` and ``wait_policy``, and the same launch,
    ``launch(A, B_T, C, dev_comm, win, stream=...)``. The tile is 256x256
    only (``cfg.block_m`` and ``BLOCK_N``), the fused path waits per tile
    (``wait`` in ``WAIT_MODES_4W``; ``fuse=False`` ignores it), and B's row
    offsets and size are 32-bit (``N * cfg.k`` below 2^31).
    """
    cfg.validate()
    if cfg.elem_bytes != BF16_BYTES:
        raise ValueError(
            f"the bf16 GEMM needs a config with elem_bytes={BF16_BYTES}, got "
            f"{cfg.elem_bytes}"
        )
    if (cfg.block_m, BLOCK_N) != (TILE, TILE):
        raise ValueError(
            f"the 4-wave bf16 GEMM's tile is {TILE}x{TILE}; got the config's "
            f"block_m={cfg.block_m} and BLOCK_N={BLOCK_N}"
        )
    if N % TILE:
        raise ValueError(f"N={N} must be a multiple of {TILE}")
    # B's row offsets (col0 * K) are i32, and its descriptor's size is 32-bit.
    if N * cfg.k >= 1 << 31:
        raise ValueError(
            f"the 4-wave GEMM addresses B with 32-bit offsets: N*K={N * cfg.k} "
            f"elements must be below 2^31"
        )
    if fuse and wait not in WAIT_MODES_4W:
        raise ValueError(
            f"the 4-wave GEMM waits per tile: wait must be one of {WAIT_MODES_4W}, "
            f"got {wait!r}"
        )
    if acquire not in ACQUIRE_MODES:
        raise ValueError(f"acquire must be one of {ACQUIRE_MODES}, got {acquire!r}")
    if fuse and not self_from_send:
        raise ValueError(
            "the fused path pushes from send, so it reads its own from there"
        )
    if cfg.operand_bytes >= 1 << 31:
        raise ValueError(
            f"the copies reach A's segments through a 32-bit offset: "
            f"operand_bytes={cfg.operand_bytes} must be below 2 GiB"
        )
    ws = cfg.world_size
    K = cfg.k
    KS = cfg.k_steps_per_shard
    K_SHARD = cfg.k_shard
    M = cfg.m_local
    KI = K // BLOCK_K
    nb = N // TILE
    mtpc = cfg.m_tiles_per_chunk
    tiles = cfg.m_tiles * nb
    gate = fuse and wait == "tile"

    # Where K tile k lies (module docstring). Bytes from send_off, where A starts.
    seg = [cfg.segment_off(s, rank, self_from_send=self_from_send) for s in range(ws)]
    recv_rel = cfg.recv_off - cfg.send_off
    slot = cfg.recv_slot_bytes
    TILE_BYTES = BLOCK_K * BF16_BYTES

    def _src(k):
        return (rank + k // KS) % ws

    def a_koff(k):
        """K tile k's A offset, elements, for an int k (the prologue's copies)."""
        return seg[_src(k)] // BF16_BYTES + (k % KS) * BLOCK_K

    def b_koff(k):
        return ((rank * KS + k) % KI) * BLOCK_K

    # The loop's copies read where the walk's tokens say; the unrolled tiles'
    # take K tile k as an int.
    walk = _SegmentWalk(
        rank=rank,
        ws=ws,
        ks=KS,
        ki=KI,
        seg=seg,
        recv_rel=recv_rel,
        slot=slot,
        tile_bytes=TILE_BYTES,
    )

    def a_soff(k):
        """K tile k's A offset in bytes, an i32: the asm copies' soffset."""
        return fx.Int32(a_koff(k) * BF16_BYTES) if isinstance(k, int) else k[0]

    def b_soff(k):
        return fx.Int32(b_koff(k) * BF16_BYTES) if isinstance(k, int) else k[1]

    # The poster's payload: send[p] into p's recv[rank], one band per put.
    post_seg0 = Segment(
        src=cfg.send_off,
        src_peer=cfg.slab_bytes,
        dst=cfg.recv_slot_off(rank),
        chunk=cfg.chunk_bytes,
        width=cfg.chunk_bytes,
    )

    _kname = (
        f"mori_a2a_gemm_bf16_{'fused' if fuse else 'plain'}"
        f"{'' if self_from_send else '_rv'}_4w_{TILE}x{TILE}x{BLOCK_K}"
        f"_k{K}_n{N}_ml{M}_w{ws}_c{cfg.chunks}"
        f"{('_wt' if gate else '_wn') if fuse else ''}"
        f"{'_an' if gate and acquire == 'none' else ''}_r{rank}"
    )

    ml = w4.Mainloop(KI, walk)
    N_PAIRS = ml.n_pairs
    SharedStorage = w4.lds_storage()

    @flyc.kernel(name=_kname, known_block_size=[N_THREADS, 1, 1])
    def kernel_a2a_gemm_bf16_4w(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        dev_comm: Int64,
        win: Int64,
    ):
        blk = fx.block_idx.x

        if const_expr(fuse):
            # The protocol from the bitcode, as kernels_bf16.py calls it: the
            # poster (block 0), the walk with block 0 on the last tile, the gate.
            raw_cco.cco_fusion_a2a_gemm_post(
                dc=dev_comm,
                win=win,
                rank=rank,
                ws=ws,
                chunks=cfg.chunks,
                queues=sdma_queues,
                seg0=post_seg0,
            )
            b32 = fx.Int32(blk)
            block_m = fx.Int32(
                raw_cco.cco_fusion_a2a_gemm_tile_m(t=b32, tiles=tiles, nb=nb)
            )
            block_n = fx.Int32(
                raw_cco.cco_fusion_a2a_gemm_tile_n(t=b32, tiles=tiles, nb=nb)
            )
            if const_expr(gate):
                raw_cco.cco_fusion_a2a_gemm_wait_tile(
                    dc=dev_comm,
                    win=win,
                    rank=rank,
                    ws=ws,
                    chunk=block_m // fx.Int32(mtpc),
                    qid=fx.Int32(rank % sdma_queues),
                    sig_base_off=cfg.sig_base_off,
                    acquire=1 if acquire == "inv" else 0,
                )
        else:
            block_m, block_n = split_row_major_2d(blk, nb)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        bufs = w4.lds_halves(lds)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 2
        wave_n = wave_id % 2

        col0 = block_n * TILE
        # A is per-source [m_local][k_shard]: the row stride is a segment's.
        offs = (
            (block_m * TILE) * K_SHARD,
            (block_m * TILE + HALF) * K_SHARD,
            col0 * K,
            (col0 + HALF) * K,
        )
        gA = make_bf16_buffer_tensor(A)
        gB = make_bf16_buffer_tensor(B_T)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle_bf16(lane_id, wave_id, K_SHARD, w4.G2S_STEPS)
        gl_off_b = compute_global_swizzle_bf16(lane_id, wave_id, K, w4.G2S_STEPS)
        bf16_t = fx.BFloat16.ir_type
        g2s_wave = w4.wave_sgpr(wave_id)
        a_g2s = G2SLoader(a_div, gl_off_a, w4.G2S_STEPS, bf16_t, g2s_wave)
        b_g2s = G2SLoader(b_div, gl_off_b, w4.G2S_STEPS, bf16_t, g2s_wave)
        a_s2r = w4.S2R(wave_m)
        b_s2r = w4.S2R(wave_n)

        # The mainloop's asm copies, per half (w4.half_copy): A's K tile k at
        # a_soff(k) bytes into its row, B's at b_soff(k).
        vo_a = [fx.Int32(o) * 2 for o in gl_off_a]
        vo_b = [fx.Int32(o) * 2 for o in gl_off_b]
        m0_at = w4.copy_m0(bufs, g2s_wave)
        a_addr = w4.tensor_addr(A)
        b_addr = w4.tensor_addr(B_T)
        a_bytes = w4.tensor_bytes(A)
        b_bytes = w4.tensor_bytes(B_T)
        cps = (
            w4.half_copy(a_addr, a_bytes, offs[0], vo_a, m0_at, a_soff),
            w4.half_copy(a_addr, a_bytes, offs[1], vo_a, m0_at, a_soff),
            w4.half_copy(b_addr, b_bytes, offs[2], vo_b, m0_at, b_soff),
            w4.half_copy(b_addr, b_bytes, offs[3], vo_b, m0_at, b_soff),
        )

        # C [m_local, N]: kernels_bf16.py's store, two N tiles at a time; rows
        # past m_local (a partial last tile) are not stored.
        store_c = w4.PairedStore(
            AgStoreC(
                C,
                fx.Int32(M),
                fx.Int32(N),
                lambda i, j: i * 2 + j,
                N_TILES,
                2,
                out_dtype="bf16",
            )
        )

        L = w4.Halves(
            a_g2s, b_g2s, a_s2r, b_s2r, bufs, offs, cps, a_koff=a_koff, b_koff=b_koff
        )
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
        kernel_a2a_gemm_bf16_4w(
            A,
            B_T,
            C,
            dev_comm,
            win,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{N_THREADS},{N_THREADS}",
            },
        ).launch(grid=(tiles, 1, 1), block=(N_THREADS, 1, 1), stream=stream)

    return launch


__all__ = ["WAIT_MODES_4W", "compile_bf16_a2a_gemm_4w"]
