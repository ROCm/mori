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
"""The internode op's symmetric arena: 16 named regions and their sizes, 17 with
the scale transport on (``out_scales`` is appended only when there are scales).

Every size here is transcribed from what ``EpDispatchCombineHandle`` allocates on
the CCO path (``src/ops/dispatch_combine/dispatch_combine.cpp``,
``InitializeShmemBuf`` / ``InitializeTokenNumSignalBuf`` / ``InitializeOrderMapBuf``
/ ``InitializeBarrier``), because that is what the kernel was written against and
what it is still validated against. Transcribed, not re-derived: a formula that
merely resembles the original is the one bug class this file cannot afford.

Two things about the v1 allocator are worth carrying over as intent rather than
as code:

* It already carves every buffer out of ONE registered CCO window with 256 B
  alignment -- its own comment says it mirrors FlyDSL's SymmArena. So this is not
  a new memory model, it is the same one with names.
* It sizes that window as ``6 * MaxNumTokensToRecv * hiddenDim * maxTokenTypeSize
  + 256 MB``. The 256 MB is slack, and slack is what has been absorbing any
  discrepancy between these formulas and what the kernel actually indexes. Sizing
  the arena exactly, as SymmArena does, removes that cushion -- which is the point
  (an overrun should fail loudly) but also means a wrong formula here shows up as
  corruption rather than as nothing at all.

`interNodeChunkFlagCombine` is deliberately NOT here. Despite the name it is not
the local half of ``inter_node_chunk_flag``: the symmetric one is written by
dispatch and read+cleared by combine (combine enumerates its work from dispatch's
leftover flags), while that one counts completions and is plain device memory.
They have different types and different lifetimes; pairing them by name gives
combine an all-zero work list and a hang.
"""

from __future__ import annotations

_I32 = 4
_U64 = 8
_F32 = 4


# A dispatch chunk is one warp's tokens; the internode kernels are wave64 only (MakeEpInterNodeCfg).
CHUNK_TOKENS = 64
# kMaxDispatchPieces: an atomic-free v2_ll chunk splits into pieces of at least 32 tokens.
DISPATCH_PIECES_PER_CHUNK = CHUNK_TOKENS // 32


def xfer_bytes_per_token(cfg, hidden_nbytes=None):
    """XferBytesPerToken: hidden + index + weight + srcTokenId + scale, padded to
    16 B. ``hidden_nbytes`` defaults to ``hidden_dim * max_token_type_size``."""
    if hidden_nbytes is None:
        hidden_nbytes = cfg.hidden_dim * cfg.max_token_type_size
    raw = (
        hidden_nbytes
        + cfg.num_experts_per_token * (_I32 + _F32)
        + _I32
        + cfg.scale_dim * cfg.scale_type_size
    )
    return (raw + 15) // 16 * 16


def internode_regions(cfg):
    """``[(name, nbytes)]`` for :class:`SymmArena`, in v1's allocation order.

    Order matters only for reproducing v1's offsets when comparing the two side
    by side; the kernel addresses everything by name.

    ``cfg`` needs: world_size, gpu_per_node, hidden_dim, max_num_inp_token_per_rank,
    num_experts_per_rank, num_experts_per_token, max_token_type_size, scale_dim,
    scale_type_size, num_qp_per_pe, max_total_recv_tokens.
    """
    # Local names are the snake_case of the EpInterNodeDeviceCfg helper each one
    # transcribes (ep_internode_args.hpp), so the two can be read side by side.
    world_size = cfg.world_size
    gpu_per_node = cfg.gpu_per_node
    if gpu_per_node <= 0 or world_size % gpu_per_node:
        raise ValueError(
            f"world_size {world_size} must be a multiple of "
            f"gpu_per_node {gpu_per_node}"
        )
    n_nodes = world_size // gpu_per_node

    max_tokens_to_send_per_rank = cfg.max_num_inp_token_per_rank
    topk = cfg.num_experts_per_token
    max_token_type_size = cfg.max_token_type_size
    hidden_dim = cfg.hidden_dim

    # MaxNumTokensToRecvPerRank clamps by max_total_recv_tokens when set.
    if cfg.max_total_recv_tokens > 0:
        max_tokens_to_recv_per_rank = min(
            (cfg.max_total_recv_tokens + world_size - 1) // world_size,
            max_tokens_to_send_per_rank,
        )
    else:
        max_tokens_to_recv_per_rank = max_tokens_to_send_per_rank
    max_tokens_to_recv = world_size * max_tokens_to_recv_per_rank

    scale_bytes = cfg.scale_dim * cfg.scale_type_size
    xfer_bytes = xfer_bytes_per_token(cfg)

    # maxNumOutToken, the stride of the order maps.
    max_out_token = world_size * max_tokens_to_send_per_rank * cfg.num_experts_per_rank
    barrier_bytes = world_size * _I32

    regions = [
        # --- ShmemBufsInterNodeV1, in InitializeShmemBuf's order --------------
        ("inter_dispatch_inp", n_nodes * max_tokens_to_send_per_rank * xfer_bytes),
        ("inter_combine_inp", max_tokens_to_recv * xfer_bytes),  # v1's maxStagingSize
        ("inter_staging", 2 * n_nodes * max_tokens_to_send_per_rank * xfer_bytes),
        (
            "inter_dispatch_out",
            max_tokens_to_recv * hidden_dim * max_token_type_size,
        ),
        (
            "inter_combine_out",
            max_tokens_to_send_per_rank * hidden_dim * max_token_type_size,
        ),
        ("inter_dispatch_staging", max_tokens_to_send_per_rank * xfer_bytes),
        # --- weights ---------------------------------------------------------
        ("inp_weights", max_tokens_to_recv * topk * _F32),
        ("dispatch_out_weights", max_tokens_to_recv * topk * _F32),
        # Sized by the SEND count, not the recv one: EpCombineAll indexes this by
        # the LOCAL token id, the same index that sizes inter_combine_out.
        # max_tokens_to_recv drops below the send count once max_total_recv_tokens
        # clamps.
        ("combine_out_weights", max_tokens_to_send_per_rank * topk * _F32),
        # --- indices ---------------------------------------------------------
        ("out_indices", max_tokens_to_recv * topk * _I32),
        # --- token-count signals ---------------------------------------------
        ("recv_token_num", world_size * _I32 * 2 * cfg.num_qp_per_pe),
        ("node_recv_token_num", n_nodes * _U64),
        # --- order maps ------------------------------------------------------
        ("disp_tok_offset", _I32),
        ("disp_tok_id_to_src_tok_id", max_out_token * _I32),
        # --- barriers and flags ----------------------------------------------
        # The atomic-free combine barrier adds one slot per (sender, qp) after the
        # world_size per-rank slots (CombineBarrierQpSlot).
        (
            "cross_device_barrier",
            max(barrier_bytes * 2 * _U64, world_size * (1 + cfg.num_qp_per_pe) * _U64),
        ),
        # Chunk flags, then the flags of each atomic-free v2_ll chunk's later pieces
        # (DispatchPieceFlagSlot).
        (
            "inter_node_chunk_flag",
            n_nodes
            * max(
                max_tokens_to_send_per_rank,
                DISPATCH_PIECES_PER_CHUNK
                * -(-max_tokens_to_send_per_rank // CHUNK_TOKENS),
            )
            * _U64,
        ),
    ]

    # Scales are absent, not zero-sized, when the transport is off: the kernel
    # gates on the region being unbound exactly as v1 gated on an invalid
    # SymmMemObjPtr.
    if scale_bytes:
        regions.append(("out_scales", max_tokens_to_recv * scale_bytes))

    return regions


def asyncll_regions(cfg, direct=False, reserve=False):
    """``[(name, nbytes)]`` for the AsyncLL family.

    Same names as :func:`internode_regions` so the backend's region lookups and
    the kernel's offset fields are unchanged, with three differences that all come
    from one fact: **AsyncLL's send buffers are indexed per RANK, not per NODE.**

    Its slot arithmetic is ``SendBufSlotOffset(pe, slot) = pe *
    MaxNumTokensToSendPerRank + slot`` (ep_internode_args.hpp), where the v1/v1_ll
    protocol aggregates a whole node behind one proxy rank and sizes the same
    buffers ``n_nodes * max_send_per_rank``. On one node that is a factor of
    ``gpu_per_node`` too small, and the overrun lands in whatever region follows --
    silently, since it is all one window.

      * ``inter_staging`` / ``inter_dispatch_inp`` grow to the per-rank extent;
      * ``inter_combine_inp`` is addressed with the same slot arithmetic but a
        hidden-only stride, because the combine payload carries no metadata;
      * ``send_count`` is new -- two u64 per peer (token count, barrier epoch) to
        source the small SDMA writes from, which ccoSdma needs because it moves
        window to window and has no immediate form.

    ``direct`` must be the op's resolved MORI_ASYNCLL_DIRECT (the value its
    kernels render): the direct kernels stage metadata only, so the arena shrinks
    (see _asyncll_direct_regions). False returns the list above unchanged.
    ``reserve`` (MORI_ASYNCLL_COMPACT_RESERVE, implies direct) drops the landing:
    peers place rows straight into the packed output.
    """
    regions = dict(internode_regions(cfg))
    order = [name for name, _ in internode_regions(cfg)]

    world_size = cfg.world_size
    max_send_per_rank = cfg.max_num_inp_token_per_rank
    hidden_bytes = cfg.hidden_dim * cfg.max_token_type_size
    xfer_bytes = xfer_bytes_per_token(cfg)

    send_slots = world_size * max_send_per_rank
    regions["inter_staging"] = send_slots * xfer_bytes
    regions["inter_dispatch_inp"] = send_slots * xfer_bytes
    regions["inter_combine_inp"] = send_slots * hidden_bytes

    # The combine INPUT -- what the caller's expert writes and what
    # combine_in_view() hands it -- gets its own region, addressed densely by
    # recv slot. It cannot share inter_combine_inp, which is where PEERS land
    # their combine payloads at SendBufSlotOffset strides: those two address
    # ranges overlap, and a peer's transfer would then overwrite the local expert
    # output while CombineSendCopy is still reading it. The internode family
    # avoids the same collision by staging through EpCombineSync, with a barrier
    # at the start of its combine pass; AsyncLL has no such barrier in its send
    # half by design, so the buffers are kept apart instead.
    #
    # inter_dispatch_staging is free for it: the AsyncLL kernels never touch the
    # region that name was coined for.
    if cfg.max_total_recv_tokens > 0:
        per_rank = min(
            (cfg.max_total_recv_tokens + world_size - 1) // world_size,
            max_send_per_rank,
        )
    else:
        per_rank = max_send_per_rank
    regions["inter_dispatch_staging"] = world_size * per_rank * hidden_bytes

    order.append("send_count")
    regions["send_count"] = world_size * 2 * _U64

    # The segmented layout (async_ll_recv_layout) lays the dispatch landing and
    # send staging out per field (see asyncll_seg_layout), lets the expert write
    # its segmented output into inter_dispatch_staging, and adds its words to
    # send_count (asyncll_seg_words).
    # inter_dispatch_staging keeps its compact size: a segmented round's expert
    # output is world_size * S rows with S <= the receive cap (per_rank above).
    if cfg.async_ll_segmented:
        seg_bytes = asyncll_seg_layout(cfg)["bytes"]
        for name in ("inter_staging", "inter_dispatch_inp"):
            regions[name] = max(regions[name], seg_bytes)
        regions["send_count"] += asyncll_seg_words(world_size)["extra"] * _U64

    # Combine gets its OWN send staging rather than reusing inter_staging.
    #
    # Sharing one buffer is correct but couples the two phases: dispatch's
    # transfer reads inter_staging asynchronously, and combine's SendCopy writes
    # the same bytes (at a different stride), so the only thing standing between
    # them is dispatch's quiet. That makes the quiet load-bearing for SOURCE
    # SAFETY as well as for ordering, and pins it to "before the next phase
    # writes" -- which is exactly the point in the pipeline AsyncLL wants to be
    # free to move past.
    #
    # Split, the write-after-read hazard does not exist, and the only remaining
    # job of the quiet is to keep the count word behind the payload. Costs one
    # more hidden-sized buffer per rank; at EP8 / 128 tokens / 7168 that is tens
    # of MB against an arena already measured in hundreds.
    order.append("inter_combine_staging")
    regions["inter_combine_staging"] = send_slots * hidden_bytes

    if reserve:
        # Segmented words, then the reserve words (asyncll_reserve_words).
        regions["send_count"] = asyncll_reserve_words(world_size)["words"] * _U64
    if direct or reserve:
        _asyncll_direct_regions(cfg, regions, order, per_rank, reserve)
    return [(name, regions[name]) for name in order]


# Regions no direct AsyncLL kernel reads: v1 leftovers, and combine's send staging
# (combine sends the expert output in place). Their offsets bind to 0.
_ASYNCLL_DIRECT_DROPPED = (
    "inp_weights",
    "combine_out_weights",
    "node_recv_token_num",
    "disp_tok_offset",
    "inter_node_chunk_flag",
    "inter_combine_staging",
)


def _asyncll_direct_regions(cfg, regions, order, per_rank, reserve=False):
    """Resize ``regions`` / prune ``order`` in place for direct sources.

    Regions peers write keep the extent the kernels address (landing
    ``world_size * M * (token_nbytes + meta)``, the combine landing, the
    count/epoch/mode words), but every region after ``inter_staging`` moves and
    the window shrinks: the layout is symmetric, so all ranks must resolve the
    same direct flag (window registration maps each peer at this rank's size).
    """
    slots = cfg.world_size * cfg.max_num_inp_token_per_rank
    # One record's metadata: index | weight | scale | source token, plus the 16 B pad
    # (the kernels' xferBytes - hiddenBytes).
    meta = xfer_bytes_per_token(cfg, cfg.token_nbytes) - cfg.token_nbytes
    # Send staging: one metadata record per slot (asyncll::DirectStagingMetaOffset), or the
    # hidden-less field blocks (asyncll::SegStagingLayoutOf).
    regions["inter_staging"] = slots * meta
    # Landing: per source slice, hidden rows at the dispatch width, then the records.
    regions["inter_dispatch_inp"] = slots * (cfg.token_nbytes + meta)
    if cfg.async_ll_segmented:
        regions["inter_staging"] = max(
            regions["inter_staging"], asyncll_seg_layout(cfg, hidden_nbytes=0)["bytes"]
        )
        regions["inter_dispatch_inp"] = max(
            regions["inter_dispatch_inp"], asyncll_seg_layout(cfg)["bytes"]
        )
    # Compact receive rows at the dispatch width (RecvCopy, recv_tokens()).
    regions["inter_dispatch_out"] = cfg.world_size * per_rank * cfg.token_nbytes
    # Indexed by receive row; a round receives at most world_size * M rows.
    regions["disp_tok_id_to_src_tok_id"] = slots * _I32
    dropped = _ASYNCLL_DIRECT_DROPPED
    if reserve:
        # Field rows staged per destination, own rank's included; nothing lands in a landing.
        regions["inter_staging"] = max(
            slots * meta, asyncll_seg_layout(cfg, hidden_nbytes=0)["bytes"]
        )
        dropped += ("inter_dispatch_inp",)
    order[:] = [name for name in order if name not in dropped]


_SEG_ALIGN = 256


def asyncll_seg_words(world_size):
    """Indices (u64 words) of the segmented layout's words in ``send_count``, past
    the count/epoch pairs: the mode word each source sent (``mode``, one per
    source), the local word sent from (``mode_source``), the error counters
    (``errors``: overflow, mismatch) and this round's per-source row counts
    (``counts``). ``extra`` is how many words they add. Must match the Seg*Slot
    helpers in ep_asyncll_kernel.hpp."""
    w = world_size
    return {
        "mode": 2 * w,
        "mode_source": 3 * w,
        "errors": 3 * w + 1,
        "counts": 3 * w + 3,
        "extra": 2 * w + 3,
    }


def asyncll_reserve_words(world_size):
    """Indices (u64 words) of the compact-reserve words in ``send_count``, past the
    segmented ones (asyncll_seg_words): each source's base this round (``base``),
    this rank's reservation at each peer (``place``) and the round it is for
    (``tag``), and the counter peers reserve from (``counter``, alone on a 256 B
    line). ``words`` is the region's length. Must match the Reserve*Slot helpers in
    ep_asyncll_kernel.hpp."""
    w = world_size
    counter = -(-(7 * w + 3) // 32) * 32
    return {
        "base": 4 * w + 3,
        "place": 5 * w + 3,
        "tag": 6 * w + 3,
        "counter": counter,
        "words": counter + 32,
    }


def asyncll_seg_layout(cfg, hidden_nbytes=None):
    """Byte offsets of the segmented field blocks in ``inter_dispatch_inp`` and
    ``inter_staging``, plus the bytes they span.

    Each block holds ``world_size * max_num_inp_token_per_rank`` rows; a segmented
    round with stride S uses rows ``[s * S, s * S + n_s)`` of each for source s.
    Must match ``asyncll::SegLayoutOf`` in ep_asyncll_kernel.hpp.

    ``hidden_nbytes`` is the hidden row width (default ``cfg.token_nbytes``, the
    landing); 0 is a direct op's send staging, which holds no hidden rows.
    """
    rows = cfg.world_size * cfg.max_num_inp_token_per_rank
    topk = cfg.num_experts_per_token
    if hidden_nbytes is None:
        hidden_nbytes = cfg.token_nbytes

    def align(x):
        return -(-x // _SEG_ALIGN) * _SEG_ALIGN

    layout = {"hidden": 0}
    layout["index"] = align(rows * hidden_nbytes)
    layout["weight"] = align(layout["index"] + rows * topk * _I32)
    layout["scale"] = align(layout["weight"] + rows * topk * _F32)
    layout["src_tok"] = align(
        layout["scale"] + rows * cfg.scale_dim * cfg.scale_type_size
    )
    layout["bytes"] = layout["src_tok"] + rows * _I32
    return layout
