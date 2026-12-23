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
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (its arrive, w_reuse and tile16 parts
# from b5d9d1bac9), the combine.
"""The combine of the small-path kernel: the last workgroups to finish GEMM2 sum each token's rows, wherever they
came from.

``out[t] = bf16(sum_k f32(rows[t * topk + k]))``, an invalid (-1) slot adding zero."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import comm_ops
from ..addr_buffer import load_at, store_at
from ..mxfp4_gemm_common import lds_typed_ptr
from ..tensor_shim import buf_copy_store, ptr_buf_tensor
from .scatter import _SC0_SC1_CACHE, BF16_HEAD_TOKENS


# fmt: off
def combine_lds_bytes(npes: int) -> int:
    """LDS bytes of the combine: ticket (4 B), flag (8 B at +8), one format word per peer (at +16)."""
    return 16 + npes * 4


def _store_row(acc, out, index, shared):
    """A lane's 8 summed values of a token row as BF16 at i32 ``index``. ``shared`` (or None): the row's
    shared-expert BF16 values, added to the BF16-rounded sum and rounded again (``routed + shared`` on BF16
    tensors)."""
    res = acc.to(fx.BFloat16)
    if const_expr(shared is not None):
        res = (res.to(fx.Float32) + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
    store_at(res.bitcast(fx.Int32).ir_value(), out, index, 2)


def _fp8_values(words, scale_word, scale_byte):
    """8 FP8 values (2 words) times their group's E8M0 scale, byte ``scale_byte & 3`` of ``scale_word``."""
    e8m0 = (scale_word >> ((scale_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
    scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
    quads = []
    for w in range_constexpr(2):
        lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=False)
        hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=True)
        quads.append(lo.shuffle(hi, [0, 1, 2, 3]) * scale)
    return quads[0].shuffle(quads[1], [0, 1, 2, 3, 4, 5, 6, 7])


def make_combine(*, lds_off, reducers, npes, topk, epr, max_tok, dim, g2_units, tok_done, bf16_rows, fp8_flat,
    shared_add):
    """The combine as a function of the kernel, called by every workgroup after its last GEMM2 unit.

    A workgroup takes a ticket once its row stores have landed. The last one tells the peers (this launch's flag <<
    1 | its rows' format), zeroes this launch's half of the expert counters and the other half of the per-token
    counts (both are next used two launches on), and runs ``retire``. The last ``reducers`` ones wait for
    every peer's flag and sum; the rows are in uncached memory, so they only drop their L1.

    ``tok_done``: a reducer takes a token once its count reaches its valid routes x ``g2_units`` (every sender
    counted BF16 rows), or once every flag is in. ``bf16_rows``: no rank sends FP8 rows. ``fp8_flat``: a token with
    FP8 rows loads every route's row in both formats at once and selects by its sender's, instead of a branch and a
    load a route. ``shared_add``: ``arg_out`` holds this rank's shared-expert rows, written before the tickets; the
    routed sum is added to them."""
    row_i32 = dim // 2
    chunks = row_i32 // 256
    assert row_i32 % 256 == 0
    assert not (tok_done and shared_add), "tok_done reducers do not wait for every flag"

    @flyc.jit
    def combine(tid: fx.Int32, lane: fx.Int32, wave: fx.Int32, arg_cnt: fx.Int64, arg_flag: fx.Int64,
        arg_xdb: fx.Int64, arg_p2p_xdb: fx.Int64, arg_inp: fx.Int64, arg_out: fx.Int64, arg_idx: fx.Int64,
        i32_cur_tok: fx.Int32, i32_grid: fx.Int32, i32_fp8_rows: fx.Int32, arg_running: fx.Int64,
        arg_tok_off: fx.Int64, arg_tok_reset: fx.Int64, arg_xdb_off: fx.Int64, retire):
        ticket_ptr = lds_typed_ptr(fx.Int32(lds_off), T.i32, align=4)
        flag_ptr = lds_typed_ptr(fx.Int32(lds_off + 8), T.i64, align=8)

        def fmt_ptr(peer):
            # A peer's format bit, shifted to its position.
            return lds_typed_ptr(fx.Int32(lds_off + 16) + peer * fx.Int32(4), T.i32, align=4)

        def zero(addr, n):
            words = ptr_buf_tensor(addr, fx.Int32)

            @flyc.jit
            def run():
                for i in range_constexpr((n + 255) // 256):
                    if tid + fx.Int32(i * 256) < fx.Int32(n):
                        buf_copy_store(words, tid + fx.Int32(i * 256), fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)

            run()

        def is_valid(eid):
            return (eid >= fx.Int32(0)) & (eid < fx.Int32(npes * epr))

        last = i32_grid - fx.Int32(1)
        peer_flag = load_at(arg_p2p_xdb, (tid < fx.Int32(npes)).select(tid, fx.Int32(0)), fx.Int64, 1)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            flag_lane = (arg_flag << fx.Int64(1)) | fx.Int64(i32_fp8_rows)
            ticket_lane = fx.Int32(comm_ops.atomic_add_agent(arg_cnt, fx.Int32(1)))
            fx.ptr_store(ticket_lane, ticket_ptr)
            fx.ptr_store(flag_lane, flag_ptr)
        fx.barrier()
        ticket = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(ticket_ptr).ir_value()))
        flag = fx.ptr_load(flag_ptr)

        if ticket == last:
            if tid < fx.Int32(npes):
                comm_ops.store_i64_global_system_monotonic(fx.Int64(peer_flag) + arg_xdb_off, flag)
            fx.barrier()
            if tid == fx.Int32(0):
                store_at(fx.Int32(0), arg_cnt, fx.Int32(0))
            zero(arg_running, epr)
            zero(arg_inp + arg_tok_reset, max_tok)
            retire(tid)
        nred = (i32_grid < fx.Int32(reducers)).select(i32_grid, fx.Int32(reducers))
        first = i32_grid - nred
        if ticket >= first:
            if const_expr(not tok_done):
                if tid < fx.Int32(npes):
                    seen = fx.Int64(comm_ops.spin_until_shifted_eq_i64(
                        arg_xdb + fx.Int64(tid) * fx.Int64(8), arg_flag, shift=1))
                    if const_expr(not bf16_rows):
                        fx.ptr_store(fx.Int32(seen & fx.Int64(1)) << tid, fmt_ptr(tid))
                    comm_ops.invalidate_l1()
            fx.barrier()
            fp8_peers = fx.Int32(0)
            if const_expr(not (tok_done or bf16_rows)):
                for peer in range_constexpr(npes):
                    fp8_peers = fp8_peers | fx.Int32(fx.ptr_load(fmt_ptr(fx.Int32(peer)), result_type=T.i32))
            inp = arg_inp
            idx = arg_idx
            out = arg_out
            items = i32_cur_tok * fx.Int32(chunks)
            worker = (ticket - first) * fx.Int32(4) + wave
            for item in range(worker, items, nred * fx.Int32(4)):
                tok = item // fx.Int32(chunks)
                col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                src = tok * fx.Int32(topk * row_i32) + col
                # The id and row loads go out together: an invalid slot's row is zeroed after the load.
                eids = [load_at(idx, tok * fx.Int32(topk) + fx.Int32(k), fx.Int32, 1) for k in range_constexpr(topk)]
                shared = load_at(out, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE) if const_expr(
                    shared_add) else None
                if const_expr(tok_done):
                    nvalid = fx.Int32(0)
                    for k in range_constexpr(topk):
                        nvalid = nvalid + is_valid(eids[k]).select(fx.Int32(1), fx.Int32(0))
                    target = nvalid * fx.Int32(g2_units)
                    cnt_addr = arg_inp + arg_tok_off + fx.Int64(tok) * fx.Int64(4)

                    def flag_bits():
                        # Bit npes: every peer's flag is in; bits 0..npes-1: their format bits.
                        bits = fx.Int32(1 << npes)
                        for peer in range_constexpr(npes):
                            seen = fx.Int64(comm_ops.load_i64_acquire(arg_xdb + fx.Int64(peer * 8)))
                            bits = bits & ((seen >> fx.Int64(1)) == arg_flag).select(fx.Int32(-1), fx.Int32(0))
                            bits = bits | (fx.Int32(seen & fx.Int64(1)) << fx.Int32(peer))
                        return bits

                    cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                    fbits = flag_bits()
                    while (cnt != target) & ((fbits >> fx.Int32(npes)) == fx.Int32(0)):
                        cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                        fbits = flag_bits()
                    if const_expr(not bf16_rows):
                        fp8_peers = (cnt == target).select(fx.Int32(0), fbits & fx.Int32((1 << npes) - 1))
                    comm_ops.invalidate_l1()

                def sum_bf16():
                    vals = [load_at(inp, src + fx.Int32(k * row_i32), fx.Int32, 4, 2) for k in range_constexpr(topk)]
                    acc = Vec.filled(8, 0.0, fx.Float32)
                    for k in range_constexpr(topk):
                        valid = is_valid(eids[k])
                        words = fx.Vector(vals[k])
                        words = fx.Vector.from_elements(
                            [valid.select(words[w], fx.Int32(0)) for w in range_constexpr(4)], fx.Int32)
                        acc = acc + words.bitcast(fx.BFloat16).to(fx.Float32)
                    _store_row(acc, out, tok * fx.Int32(row_i32) + col, shared)

                @flyc.jit
                def sum_mixed(fp8_tok):
                    # Rows of both formats (fp8_tok: the peers whose are FP8). FP8: the lane's 8 values are 2 words at
                    # byte col * 2, their scale's byte is past the values.
                    acc = Vec.filled(8, 0.0, fx.Float32)
                    sc_byte = col // fx.Int32(16)

                    def row_bf16(row):
                        return load_at(inp, row + col, fx.Int32, 4, 2)

                    def row_fp8(row):
                        return load_at(inp, row + col // fx.Int32(2), fx.Int32, 2, 2)

                    def row_scale(row):
                        return load_at(inp, row + fx.Int32(dim // 4) + sc_byte // fx.Int32(4), fx.Int32, 1, 2)

                    flat = []
                    if const_expr(fp8_flat):
                        for k in range_constexpr(topk):
                            row = src - col + fx.Int32(k * row_i32)
                            flat.append((row_bf16(row), row_fp8(row), row_scale(row)))
                    for k in range_constexpr(topk):
                        valid = is_valid(eids[k])
                        peer = valid.select(eids[k], fx.Int32(0)) // fx.Int32(epr)
                        row = src - col + fx.Int32(k * row_i32)
                        contrib = Vec.filled(8, 0.0, fx.Float32)
                        if const_expr(fp8_flat):
                            bf16, fp8, scale = flat[k]
                            fp8 = _fp8_values(fx.Vector(fp8), scale, sc_byte)
                            bf16 = fx.Vector(bf16).bitcast(fx.BFloat16).to(fx.Float32)
                            is_fp8 = ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0)
                            contrib = fx.Vector.from_elements([valid.select(is_fp8.select(fp8[i], bf16[i]),
                                fx.Float32(0.0)) for i in range_constexpr(8)], fx.Float32)
                        else:
                            if valid:
                                if ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0):
                                    words = fx.Vector(row_fp8(row))
                                    contrib = _fp8_values(words, row_scale(row), sc_byte)
                                else:
                                    contrib = fx.Vector(row_bf16(row)).bitcast(fx.BFloat16).to(fx.Float32)
                        acc = acc + contrib
                    _store_row(acc, out, tok * fx.Int32(row_i32) + col, shared)

                if const_expr(bf16_rows):
                    sum_bf16()
                else:
                    fp8_tok = (tok < fx.Int32(BF16_HEAD_TOKENS)).select(fx.Int32(0), fp8_peers)
                    if fp8_tok == fx.Int32(0):
                        sum_bf16()
                    else:
                        sum_mixed(fp8_tok)

    return combine
# fmt: on
