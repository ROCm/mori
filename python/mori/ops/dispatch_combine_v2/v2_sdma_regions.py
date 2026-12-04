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
"""The symmetric arena of intranode_kernel="v2_sdma" (ep_v2sdma_kernel.hpp).

Region names are the internode ones, so the plans bind through the same argument
fields (``offDispatchOut``, ``offCombineInp``, ...). Peers place rows straight
into the packed receive regions; nothing lands in a per-source landing.

  ``inter_combine_inp``       the combine replies (``SendBufSlotOffset(src, j)``
                              rows), then the weight fold's landing
  ``inter_staging``           the field rows staged for each peer
                              (:func:`v2sdma_staging_layout`)
  ``inter_dispatch_out``      the packed received rows
  ``inter_combine_out``       the combine output
  ``inter_dispatch_staging``  the combine input (``combine_in_view()``), apart
                              from everything peers write
  ``dispatch_out_weights``, ``out_indices``, ``disp_tok_id_to_src_tok_id``,
  ``out_scales``              the received fields, one row per received row
  ``combine_out_weights``     the weight fold's output
  ``recv_token_num``          each source's count trigger
  ``cross_device_barrier``    each source's combine epoch ([0, W), the second
                              queue's at [W, 2W)) and the round marker at [4W]
  ``send_count``              the words (:func:`v2sdma_words`)
"""

from __future__ import annotations

_I32 = 4
_F32 = 4
_U64 = 8
_ALIGN = 256


def _align(x, a=_ALIGN):
    return -(-x // a) * a


def _recv_per_rank(cfg):
    m = cfg.max_num_inp_token_per_rank
    if cfg.max_total_recv_tokens > 0:
        return min(-(-cfg.max_total_recv_tokens // cfg.world_size), m)
    return m


def v2sdma_words(world_size):
    """Indices (u64 words) in ``send_count``. Must match the slot helpers in
    ep_v2sdma_kernel.hpp (RowsSlot ... SyncProgress2Slot).

    ``rows`` (one per source: its rows this round), ``errors`` (``[0]``: sources
    whose round hint differed), ``base`` (where each source's rows start here),
    ``place`` / ``tag`` (this rank's base at each peer and the rows it accepted,
    kept for a replay), ``counter`` (alone on a 256 B line; peers reserve from
    it), then four u32 arrays of one word per source: ``progress``, ``trigger2``,
    ``progress2``, ``mark``, then ``marktag`` (one u32 in a u64 word). ``words`` is
    the region's length."""
    w = world_size
    counter = _align(4 * w + 2, 32)
    half = (w + 1) // 2
    return {
        "rows": 0,
        "errors": w,
        "base": w + 2,
        "place": 2 * w + 2,
        "tag": 3 * w + 2,
        "counter": counter,
        "progress": counter + 32,
        "trigger2": counter + 32 + half,
        "progress2": counter + 32 + 2 * half,
        "mark": counter + 32 + 3 * half,
        "marktag": counter + 32 + 4 * half,
        "words": counter + 32 + 4 * half + 1,
    }


def v2sdma_staging_layout(cfg):
    """Byte offsets of the field blocks in ``inter_staging``: index, weight,
    scale and source-token rows, ``world_size * max_num_inp_token_per_rank``
    rows each, 256 B aligned. Must match ``v2sdma::StagingLayoutOf``."""
    rows = cfg.world_size * cfg.max_num_inp_token_per_rank
    topk = cfg.num_experts_per_token
    layout = {"index": 0}
    layout["weight"] = _align(rows * topk * _I32)
    layout["scale"] = _align(layout["weight"] + rows * topk * _F32)
    layout["src_tok"] = _align(
        layout["scale"] + rows * cfg.scale_dim * cfg.scale_type_size
    )
    layout["bytes"] = layout["src_tok"] + rows * _I32
    return layout


def v2sdma_regions(cfg):
    """``[(name, nbytes)]`` for :class:`SymmArena`."""
    w = cfg.world_size
    m = cfg.max_num_inp_token_per_rank
    topk = cfg.num_experts_per_token
    slots = w * m
    per_rank = _recv_per_rank(cfg)
    max_recv = w * per_rank
    hidden_bytes = cfg.hidden_dim * cfg.max_token_type_size
    scale_bytes = cfg.scale_dim * cfg.scale_type_size
    meta = topk * _I32 + topk * _F32 + _I32 + scale_bytes
    regions = [
        # Replies at the hidden stride, then the fold's weight rows (v2sdma::SyncWeightLanding).
        ("inter_combine_inp", slots * hidden_bytes + slots * topk * _F32),
        ("inter_staging", max(slots * meta, v2sdma_staging_layout(cfg)["bytes"])),
        ("inter_dispatch_out", max_recv * cfg.token_nbytes),
        ("inter_combine_out", m * hidden_bytes),
        ("inter_dispatch_staging", max_recv * hidden_bytes),
        ("dispatch_out_weights", max_recv * topk * _F32),
        ("combine_out_weights", m * topk * _F32),
        ("out_indices", max_recv * topk * _I32),
        ("recv_token_num", w * _I32 * 2 * cfg.num_qp_per_pe),
        ("disp_tok_id_to_src_tok_id", slots * _I32),
        ("cross_device_barrier", w * _I32 * 2 * _U64),
    ]
    if scale_bytes:
        regions.append(("out_scales", max_recv * scale_bytes))
    regions.append(("send_count", v2sdma_words(w)["words"] * _U64))
    return regions


# ccoMemAlloc rounds an allocation to the VMM granularity (2 MiB past 2 GiB); each
# op also maps its device communicator's resource window.
_VMM_ALLOC_ALIGN = 2 << 20
_VMM_DEVCOMM_SLACK = 256 << 20


def v2sdma_per_rank_vmm(cfg, n_ops=1):
    """Bytes of ``Communicator.init(per_rank_vmm=...)`` that ``n_ops`` v2_sdma ops
    built from ``cfg`` need on one communicator: the arena as SymmArena packs it,
    plus the device communicator's window."""
    off = 0
    for _, nbytes in v2sdma_regions(cfg):
        off = _align(off) + nbytes
    arena = max(_align(off), _ALIGN)
    return n_ops * (_align(arena, _VMM_ALLOC_ALIGN) + _VMM_DEVCOMM_SLACK)
