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
"""Payload segments for the cco fusion hooks, independent of the kernel language.

A fused op's transfer moves a payload the hooks do not interpret: up to two
segments per chunk, the data and optionally its scales. Describing the payload
rather than the format is what lets one hook serve bf16 C, fp8 C with its
scales, ptpc rows with their per-row scales and K-block-major blockscale or
mxfp8 scale bands.

Segment ``s`` of chunk ``c`` to peer ``p`` moves ``width`` bytes x ``height``
rows with row pitch ``pitch``, from window offset ``src + p*src_peer +
c*chunk`` to ``dst + c*chunk``. One row is a plain put, more rows a 2D put.

The hooks that move a payload (``cco_fusion_ar_tile_done``, ``_agg_post``,
``_a2ag_post``) take two segments as fourteen uint64 scalars;
:func:`segment_args` flattens them, so a caller passes compile-time constants
that fold after inlining::

    data = Segment(src=in_off, src_peer=slice_bytes, dst=recv_off,
                   chunk=chunk_bytes, width=chunk_bytes)
    scales = Segment(src=scale_off, src_peer=scale_slice, dst=recv_scale_off,
                     chunk=scale_chunk, width=scale_chunk)
    hook(..., *segment_args(data, scales))          # Triton: plain ints
    hook(..., *[fx.Int64(v) for v in segment_args(data, scales)])  # FlyDSL

A blockscale band -- one run of ``rows * 4`` bytes per K block, ``M * 4``
bytes apart -- is ``Segment(..., width=rows * 4, height=k_blocks,
pitch=m * 4)``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """One run (or a 2D rectangle) of a chunk's payload; offsets in bytes."""

    src: int
    dst: int
    width: int
    chunk: int = 0
    src_peer: int = 0
    height: int = 1
    pitch: int = 0

    def __post_init__(self):
        for name in ("src", "dst", "width", "chunk", "src_peer", "height", "pitch"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 0:
                raise ValueError(
                    f"Segment.{name} must be a non-negative int, got {v!r}"
                )
        if self.height > 1 and self.pitch < self.width:
            raise ValueError(
                f"a 2D segment needs pitch >= width, got pitch={self.pitch} width={self.width}"
            )

    def args(self) -> tuple:
        """The seven FFI scalars, in the hooks' order."""
        return (
            self.src,
            self.src_peer,
            self.dst,
            self.chunk,
            self.width,
            self.height,
            self.pitch,
        )


#: "No second segment": width 0.
NO_SEGMENT = Segment(src=0, dst=0, width=0)


def segment_args(first: Segment, second: Segment | None = None) -> tuple:
    """Fourteen scalars: ``first`` then ``second`` (or :data:`NO_SEGMENT`)."""
    if first.width == 0:
        raise ValueError("the first segment must move something")
    return first.args() + (second or NO_SEGMENT).args()


#: The producer fences as cco_fusion_ag_tile_done numbers them: none,
#: leader (thread 0's system fence), all (every lane's), release (thread 0's
#: system-scope release).
PRODUCER_FENCES = {"none": 0, "leader": 1, "all": 2, "release": 3}

#: A tile counter's orderings as the hooks number them (gemm_ar's atomic_order,
#: gemm_a2a's ctr_order; "monotonic" is relaxed).
COUNTER_ORDERS = {"monotonic": 0, "acquire": 1, "release": 2, "acq_rel": 3}

#: Chunks a chunk plan holds (cco_fusion_a2a_tile_done).
MAX_PLAN_CHUNKS = 16


def chunk_plan_args(sizes) -> tuple:
    """Four uint64 words for a chunk plan of up to :data:`MAX_PLAN_CHUNKS` chunks.

    ``sizes`` are the chunks' row tiles in order (an even plan repeats one size);
    chunk ``i`` is the u16 at bits ``16 * (i % 4)`` of word ``i // 4``. Passed
    as constants, the hook's lookup folds to a compare and select per boundary.
    """
    sizes = tuple(sizes)
    if not 1 <= len(sizes) <= MAX_PLAN_CHUNKS:
        raise ValueError(
            f"a chunk plan has 1..{MAX_PLAN_CHUNKS} chunks, got {len(sizes)}"
        )
    for v in sizes:
        if not isinstance(v, int) or not 1 <= v <= 0xFFFF:
            raise ValueError(f"chunk sizes are 1..65535 row tiles, got {v!r}")
    words = [0, 0, 0, 0]
    for i, v in enumerate(sizes):
        words[i // 4] |= v << (16 * (i % 4))
    return tuple(words)


__all__ = [
    "Segment",
    "NO_SEGMENT",
    "segment_args",
    "chunk_plan_args",
    "MAX_PLAN_CHUNKS",
    "PRODUCER_FENCES",
    "COUNTER_ORDERS",
]
