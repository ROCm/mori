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
"""Tile ownership, window layout and shape rules of the gfx1250 GEMM + all-reduce.

Pure Python, no GPU: everything here is shared by the kernels, the op and the
host-only tests.

**Ownership.** The reduce-scatter half of the all-reduce gives every C tile to one
rank. Tile ``(tm, y)`` -- row tile ``tm``, column tile ``y`` -- belongs to

    owner(tm, y) = (tm + y + y // W) % W            (W = world size)

Column tiles fall into groups of ``W`` (``g = y // W``), and inside a group the
``W`` tiles of one row tile go to ``W`` different ranks, so every rank owns
``N / tile_n / W`` tiles of every row tile. The ``+ y // W`` term rotates the
assignment from one group to the next: the tiles a workgroup computes in a row
(and the tiles neighbouring workgroups compute at the same time) spread over all
owners, so the GEMM's stores reach every peer at once instead of crowding a few.

**Staging.** Rank ``r``'s window holds ``W`` staging slots, one per sender. Slot
``s`` receives sender ``s``'s copy of every tile ``r`` owns, tile-major:
``[M / tile_m][N / tile_n / W][tile_m][tile_n]``, so one tile is one contiguous
run. A tile's index in the slot is ``tm * (N / tile_n / W) + y // W``.

**Output.** After the slots are full, each rank sums its tiles over the ``W``
slots and stores the result into every rank's ``out`` (``[M, N]``, row major) --
the all-gather half.
"""

from __future__ import annotations

from dataclasses import dataclass

#: World sizes the ownership and the kernels are built for.
WORLD_SIZES = (2, 4, 8)
#: Scale block along K of the mxfp8 operands (one ue8m0 exponent per 32 values).
SCALE_BLOCK_K = 32
#: Smallest K the compute-bound mainloop runs (its prologue and drain).
MIN_K = 512
#: bf16 output.
OUT_BYTES = 2
#: Alignment of every window region.
REGION_ALIGN = 4096

#: (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) the vendored GEMM runs.
GEMM_PROFILES = (
    (256, 256, 128, 2, 2, 4),
    (256, 256, 128, 2, 2, 2),
    (128, 256, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 3),
    (128, 128, 128, 2, 2, 4),
)


@dataclass(frozen=True)
class GemmConfig:
    """One build of the vendored gfx1250 mxfp8 GEMM.

    ``cluster_m x cluster_n`` workgroups share A/B tiles by multicast; the product
    must be 2..16. The default is the profile the op uses unless told otherwise.
    """

    tile_m: int = 128
    tile_n: int = 256
    tile_k: int = 128
    m_warp: int = 2
    n_warp: int = 2
    num_buffers: int = 3
    cluster_m: int = 2
    cluster_n: int = 1

    @property
    def profile(self) -> tuple:
        return (
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.m_warp,
            self.n_warp,
            self.num_buffers,
        )

    @property
    def k_pair(self) -> int:
        """K tiles the mainloop consumes per step (see the vendored kernel)."""
        return 1 if self.num_buffers == 4 and self.tile_n == 256 else 2

    def problem(self) -> str | None:
        """Why this config cannot be built, or None."""
        if self.profile not in GEMM_PROFILES:
            return (
                f"(tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers)={self.profile} "
                f"is not one of {GEMM_PROFILES}"
            )
        if not 1 <= self.cluster_m < 16 or not 1 <= self.cluster_n < 16:
            return f"cluster dims must be 1..15, got {self.cluster_m}x{self.cluster_n}"
        if not 1 < self.cluster_m * self.cluster_n <= 16:
            return (
                f"cluster_m * cluster_n must be 2..16 (the kernel multicasts within a "
                f"cluster), got {self.cluster_m}x{self.cluster_n}"
            )
        return None


def owner_of(tm: int, y: int, world_size: int) -> int:
    """The rank that reduces tile ``(tm, y)``."""
    return (tm + y + y // world_size) % world_size


def slot_tile(tm: int, y: int, world_size: int, tiles_per_owner: int) -> int:
    """Index of tile ``(tm, y)`` inside its owner's staging slot."""
    return tm * tiles_per_owner + y // world_size


def column_tile(rank: int, tm: int, group: int, world_size: int) -> int:
    """The column tile ``y`` of group ``group`` that ``rank`` owns in row tile ``tm``.

    The inverse of :func:`owner_of` within a group: the stage-2 kernel walks its
    slot by ``(tm, group)`` and needs the column it writes in ``out``.
    """
    return group * world_size + (rank - tm - group) % world_size


def shape_problem(
    world_size: int, m: int, n: int, k: int, config: GemmConfig | None = None
) -> str | None:
    """Why ``[m, k] x [n, k]`` over ``world_size`` ranks is unsupported, or None.

    ``m`` is the physical row count of a call (a multiple of ``tile_m``; pad
    before quantising otherwise).
    """
    cfg = config or GemmConfig()
    why = cfg.problem()
    if why is not None:
        return why
    if world_size not in WORLD_SIZES:
        return f"world_size must be one of {WORLD_SIZES}, got {world_size}"
    if m < 1 or n < 1 or k < 1:
        return f"m, n and k must be positive, got {m}, {n}, {k}"
    if m % cfg.tile_m:
        return f"m={m} must be a multiple of tile_m={cfg.tile_m} (pad the rows)"
    if (m // cfg.tile_m) % cfg.cluster_m:
        return (
            f"m={m} gives {m // cfg.tile_m} row tiles, not a multiple of "
            f"cluster_m={cfg.cluster_m}"
        )
    if n % (cfg.tile_n * world_size):
        return (
            f"n={n} must be a multiple of tile_n * world_size = "
            f"{cfg.tile_n * world_size} (whole column-tile groups)"
        )
    if (n // cfg.tile_n) % cfg.cluster_n:
        return (
            f"n={n} gives {n // cfg.tile_n} column tiles, not a multiple of cluster_n"
        )
    if k % cfg.tile_k or k % (4 * SCALE_BLOCK_K):
        return f"k={k} must be a multiple of {max(cfg.tile_k, 4 * SCALE_BLOCK_K)}"
    if k < MIN_K:
        return f"k={k} is below the mainloop's minimum of {MIN_K}"
    k_tiles = k // cfg.tile_k
    if k_tiles < cfg.num_buffers or k_tiles % cfg.k_pair:
        return (
            f"k={k} gives {k_tiles} K tiles; the pipeline needs at least "
            f"{cfg.num_buffers} and a multiple of {cfg.k_pair}"
        )
    return None


def _align(x: int, a: int = REGION_ALIGN) -> int:
    return (x + a - 1) // a * a


#: Barriers the tail runs per call: after stage 1 (the GEMM's stores have landed)
#: and after stage 2 (every rank's output is complete).
BARRIERS = 2
#: Ranks a signal row has room for.
MAX_WORLD = 8


@dataclass(frozen=True)
class WindowLayout:
    """Byte offsets inside one rank's window, sized for ``m_max`` rows.

    ``stage``    ``world_size`` slots of ``slot_bytes``: slot ``s`` is what rank
                 ``s`` sent of the tiles this rank owns.
    ``out``      the all-reduced ``[m_max, n]`` bf16 result.
    ``counters`` per barrier, this GPU's u32 block-arrival counter.
    ``signals``  per barrier and rank, the u32 round that rank has finished.

    All barrier state starts at zero and only grows: nothing is reset between
    calls, which is what lets the calls be captured in a graph.
    """

    world_size: int
    m_max: int
    n: int
    slot_bytes: int
    stage: int
    out: int
    counters: int
    signals: int
    total: int

    def slot(self, sender: int) -> int:
        return self.stage + sender * self.slot_bytes

    def counter(self, barrier: int) -> int:
        return self.counters + 4 * barrier

    def signal(self, barrier: int, rank: int) -> int:
        return self.signals + 4 * (barrier * MAX_WORLD + rank)


def window_layout(world_size: int, m_max: int, n: int) -> WindowLayout:
    """The window one rank allocates for calls of up to ``m_max`` rows."""
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if m_max < 1 or n < 1 or n % world_size:
        raise ValueError(f"bad m_max={m_max} or n={n} for world_size={world_size}")
    slot_bytes = _align(m_max * (n // world_size) * OUT_BYTES)
    stage = 0
    out = stage + world_size * slot_bytes
    counters = out + _align(m_max * n * OUT_BYTES)
    signals = counters + _align(4 * BARRIERS)
    total = signals + _align(4 * BARRIERS * MAX_WORLD)
    return WindowLayout(
        world_size, m_max, n, slot_bytes, stage, out, counters, signals, total
    )
