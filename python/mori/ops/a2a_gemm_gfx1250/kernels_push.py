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
"""The split path's all-to-all: a CU push of the head shards into the GEMM's layout.

``build_push`` (a call's first launch on the split path): every block stores 16-byte
packs of this rank's send slabs straight into each rank's split ``A [m, k]`` (the window's
``split`` region) at this rank's columns ``[rank * ks, (rank + 1) * ks)`` and its scales
into each rank's ``[m, k / 32]`` the same way, this rank's own rows locally, the peers
rotated by rank. Per block, three words in the control region (a call counter by plain
accesses, and a cache line per block for the credits and for the flags, as many loads of
one line queue on some nodes):

- the credit: the block posts its call number to every peer's credit line, and waits
  for every peer's before storing into it: the peer has started this call, so its
  previous split call's GEMM, which read its ``A``, has finished (the copy engines of the
  fused path never write the split region);
- the flag: after its stores, a system-scope release, its call number into every
  rank's flag line, and a poll of its own line until every rank's same block has
  stored: when every block of a rank has passed, every pack bound for it has landed.

The GEMM that follows (the vendored one, its plain mode) reads ``A`` like any operand.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu as fgpu
from flydsl.expr import rocdl
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.ops.gemm_ar import _compat
from mori.ops.gemm_ar._compat import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
    i32_type,
    signal_ptr,
    signal_store_u32,
    wave_uniform_i64,
)
from mori.ops.gemm_ar_gfx1250._gfx1250_common import load_u32_plain, poll_u32_ge

from .layout import PUSH_BLOCKS, PUSH_LINE

WAVE = 32
PACK_WORDS = 4  # i32 words in a 16-byte pack


def _fence(ordering: str) -> None:
    _compat._llvm_d.fence(
        getattr(_compat._llvm_d.AtomicOrdering, ordering), syncscope=""
    )


def _rsrc(addr, nbytes):
    return create_buffer_resource_from_addr(
        wave_uniform_i64(addr), num_records_bytes=nbytes
    )


def _store_u32_plain(ptr, value):
    _compat._llvm_d.store(fx.Int32(value).ir_value(), ptr, alignment=4)


def build_push(world_size: int, ks: int, m: int, *, threads: int = 256):
    """``run(win, rank, oper, dst, dst_s, push, stream)``: the push of a call of ``m``
    rows (a shard of ``ks`` columns); ``oper`` the operand region's, ``dst`` and ``dst_s``
    the split ``A``'s and its scales', ``push`` the push control's byte offsets in the
    window (the same on every rank). ``PUSH_BLOCKS`` blocks."""
    ws = world_size
    blocks = PUSH_BLOCKS
    k = ws * ks
    ss = ks // 32
    dpr, spr = ks // 16, ss // 16  # 16-byte packs per row of a slab
    dpk, spk = m * dpr, m * spr  # packs of one slab
    stride = blocks * threads
    slab, slab_s = m * ks, m * ss
    send_b, sends_b = ws * slab, ws * slab_s
    a_b, sa_b = m * k, m * (k // 32)  # A [m, k] and its scales [m, k / 32]
    send_s = 2 * ws * slab  # the send slabs' scales, from oper
    flag_off, credit_off = 0, blocks * 4  # the push control: counters, credit lines
    sig_off = credit_off + blocks * PUSH_LINE  # flag lines

    def ctrl_ptr(base, stride_w, r, push, off, bid, word):
        return signal_ptr(
            base
            + fx.Int64(r) * stride_w
            + push
            + fx.Int64(off)
            + fx.Int64(bid) * fx.Int64(PUSH_LINE)
            + fx.Int64(word) * fx.Int64(4)
        )

    def data_word(rank, pk):
        """Pack ``pk`` of a slab -> its word in ``A``: its row, this rank's columns."""
        row = pk // dpr
        return row * (k // 4) + rank * fx.Int32(ks // 4) + (pk - row * dpr) * 4

    def scale_word(rank, pk):
        row = pk // spr
        return row * (k // 128) + rank * fx.Int32(ss // 4) + (pk - row * spr) * 4

    # per-pack steps as helpers (the loops and branches stay in the kernel body)
    def copy_own(src, dst, rank, pk, slab_words, word_of):
        pk = fx.Int32(pk)
        v = buffer_load(
            src,
            rank * fx.Int32(slab_words) + pk * PACK_WORDS,
            vec_width=4,
            dtype=i32_type(),
        )
        buffer_store(v, dst, word_of(rank, pk))

    def push_peers(src, dsts, peers, rank, pk, slab_words, word_of):
        pk = fx.Int32(pk)
        vals = [
            buffer_load(
                src,
                d * fx.Int32(slab_words) + pk * PACK_WORDS,
                vec_width=4,
                dtype=i32_type(),
            )
            for d in peers
        ]
        dw = word_of(rank, pk)
        for v, dst in zip(vals, dsts):
            buffer_store(v, dst, dw)

    def post_credit(base, stride_w, rank, push, bid, t, flag):
        signal_store_u32(ctrl_ptr(base, stride_w, t, push, credit_off, bid, rank), flag)

    def wait_credit(base, stride_w, rank, push, bid, t, flag):
        poll_u32_ge(ctrl_ptr(base, stride_w, rank, push, credit_off, bid, t), flag)

    def signal_and_wait(base, stride_w, rank, push, bid, t, flag):
        signal_store_u32(ctrl_ptr(base, stride_w, t, push, sig_off, bid, rank), flag)
        poll_u32_ge(ctrl_ptr(base, stride_w, rank, push, sig_off, bid, t), flag)

    dslab_w, sslab_w = slab // 4, slab_s // 4

    @flyc.kernel(
        name=f"a2a_gemm_gfx1250_push_w{ws}_k{ks}_m{m}_b{blocks}x{threads}",
        known_block_size=[threads, 1, 1],
    )
    def k_push(
        win: Int64, rank: fx.Int32, oper: Int64, dst: Int64, dst_s: Int64, push: Int64
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride_w = w.base, w.stride
        gtid = bid * threads + tid
        fptr = signal_ptr(
            base
            + fx.Int64(rank) * stride_w
            + push
            + fx.Int64(flag_off)
            + fx.Int64(bid) * fx.Int64(4)
        )
        flag = fx.Int32(load_u32_plain(fptr)) + fx.Int32(1)
        if tid < ws:
            if fx.Int32(tid) != rank:
                post_credit(base, stride_w, rank, push, bid, tid, flag)
        own_base = base + fx.Int64(rank) * stride_w + oper
        src = _rsrc(own_base, send_b)
        src_s = _rsrc(own_base + fx.Int64(send_s), sends_b)
        own_dst = base + fx.Int64(rank) * stride_w
        own = _rsrc(own_dst + dst, a_b)
        own_s = _rsrc(own_dst + dst_s, sa_b)
        peers = [(rank + fx.Int32(1 + i)) % fx.Int32(ws) for i in range(ws - 1)]
        dsts = [_rsrc(base + fx.Int64(d) * stride_w + dst, a_b) for d in peers]
        dsts_s = [_rsrc(base + fx.Int64(d) * stride_w + dst_s, sa_b) for d in peers]
        for pk in range(gtid, dpk, stride):
            copy_own(src, own, rank, pk, dslab_w, data_word)
        for pk1 in range(gtid, spk, stride):
            copy_own(src_s, own_s, rank, pk1, sslab_w, scale_word)
        if tid < ws:
            if fx.Int32(tid) != rank:
                wait_credit(base, stride_w, rank, push, bid, tid, flag)
        fgpu.barrier()
        for pk2 in range(gtid, dpk, stride):
            push_peers(src, dsts, peers, rank, pk2, dslab_w, data_word)
        for pk3 in range(gtid, spk, stride):
            push_peers(src_s, dsts_s, peers, rank, pk3, sslab_w, scale_word)
        rocdl.s_wait_storecnt(0)
        fgpu.barrier()
        if tid < WAVE:
            _fence("release")
        if tid < ws:
            signal_and_wait(base, stride_w, rank, push, bid, tid, flag)
        if tid < WAVE:
            _fence("acquire")
        fgpu.barrier()
        if tid == 0:
            _store_u32_plain(fptr, flag)

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        oper: Int64,
        dst: Int64,
        dst_s: Int64,
        push: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_push(win, rank, oper, dst, dst_s, push).launch(
            grid=(blocks, 1, 1), block=[threads, 1, 1], stream=stream
        )

    return run


__all__ = ["build_push"]
