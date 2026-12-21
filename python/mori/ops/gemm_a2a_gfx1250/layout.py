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
"""Window layout, tile order, M buckets and shape rules of the gfx1250 GEMM + all-to-all.

Pure Python, no GPU: shared by the kernels, the op and the host-only tests.

**The operation** (the gfx950 op's, ``mori.ops.gemm_a2a``): every rank holds its own
``A [M, K]`` and the same ``B [N, K]``, computes ``C = A @ B.T`` and sends column block
``d`` (``s = N / W`` columns, a whole number of GEMM tiles) to rank ``d``. Rank ``d``'s
result is ``[W * M, s]``, source ``r`` at rows ``[r * M, (r + 1) * M)``.

**Window.** ``recv`` holds that result for calls of up to ``m_max`` rows, packed by the
call's M (source ``r`` at ``r * M * s`` elements), so the result is one contiguous view.
``ctrl`` holds the completion barrier's flags (``sig``, one u32 per source rank), the
call counter (``flag``) and the receive-buffer credits (``credit``, one u32 per source
rank). Everything starts at zero and only grows, so calls capture in graphs.

**Tile order.** A tile's destination is fixed by its column block, so computing the
column tiles in their natural order would send whole waves of tiles to one destination.
With ``order=1`` the GEMM's launch column ``y`` computes :func:`column_tile`: the peers'
column tiles first, consecutive launch columns going to different peers (rotated by
rank, so ranks do not all target the same peer), and this rank's own column block last
(its tiles need no transfer, so the last tiles' bytes do not cross after the GEMM). The
GEMM launches M tiles fastest, so the workgroups launched together share a launch column;
``skew`` shifts the column with the tile's M cluster (``m_tile // cluster_m``) so that
they go to different ranks: 1 shifts the peers' launch columns and keeps the own block
last, 2 rotates the destination over every rank (this one included) cluster by cluster.
``own_front`` = F (with ``skew`` 0 or 1) moves the first F of this
rank's own column tiles to the first F launch columns: their workgroups need no transfer
and end early, so the clusters after them start out of step; the last launch columns
stay this rank's own.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..gemm_ar_gfx1250.layout import GemmConfig, shape_problem as _gemm_shape_problem

#: World sizes the kernels are built for.
WORLD_SIZES = (2, 4, 8)
#: bf16 output (and wire).
OUT_BYTES = 2
#: Alignment of every window region.
REGION_ALIGN = 4096
#: Ranks a control row has room for.
MAX_WORLD = 8
#: Byte offsets inside the control region: the barrier flags (a u32 per source), the call
#: counter, and ``CREDIT_LINES`` cache lines of credits (a u32 per source in each line;
#: ``_gfx1250_common.A2A_*`` holds the same numbers for the kernels).
CTRL_SIG, CTRL_FLAG, CTRL_CREDIT = 0, 128, 4096
CREDIT_LINES, LINE = 16, 128
CTRL_BYTES = 8192

#: The GEMM build per M bucket: (largest M of the bucket, config), ascending; the last
#: bucket has no bound. Measured in the op: the 256x256 build with a cluster of 1x2 is
#: the fastest at M=2048, with 2x2 from M=4096 up; below 2048 nothing was measured (the
#: 1x2 build keeps the padding granule at 256 rows). A caller may pass others.
DEFAULT_CONFIGS = (
    (2048, GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=1, cluster_n=2)),
    (None, GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=2, cluster_n=2)),
)

#: ``own_front``'s default: this many of the rank's own column tiles go first. Measured in
#: the op at the model shape (9 column tiles per destination): neutral at M=2048 and
#: faster from 4096 up; 2 was slower than 4 everywhere, more is untried.
DEFAULT_OWN_FRONT = 4


def resolve_own_front(own_front, *, tiles_per_dest: int, order: int, skew: int) -> int:
    """The ``own_front`` a call uses.

    ``None`` asks for the default: ``DEFAULT_OWN_FRONT`` own column tiles first, at most
    ``tiles_per_dest - 1``, and 0 where the launch map does not take it (``order`` other
    than 1, or ``skew`` 2). An explicit value must be 0, or a positive number below
    ``tiles_per_dest`` with ``order`` 1 and ``skew`` 0 or 1.
    """
    fits = order == 1 and skew in (0, 1)
    if own_front is None:
        return max(0, min(DEFAULT_OWN_FRONT, tiles_per_dest - 1)) if fits else 0
    if own_front and not (fits and 0 < own_front < tiles_per_dest):
        raise ValueError(
            f"own_front must be 0, or below the column tiles per destination "
            f"({tiles_per_dest}) with order=1 and skew 0 or 1, got {own_front}"
        )
    return int(own_front)


def config_for(m: int, configs=DEFAULT_CONFIGS) -> GemmConfig:
    """The config of the bucket whose range holds ``m`` rows; a call runs with that of
    its padded rows (``padded_m``)."""
    for hi, cfg in configs:
        if hi is None or m <= hi:
            return cfg
    raise ValueError(f"no bucket for m={m}")


def granule(cfg: GemmConfig) -> int:
    """Rows a call is padded to a multiple of under ``cfg``."""
    return cfg.tile_m * cfg.cluster_m


def padded_m(m: int, configs=DEFAULT_CONFIGS) -> int:
    """Rows a call with ``m`` logical rows runs with: the fewest rows, ``m`` or more,
    that are a whole number of granules of the bucket holding them. That is ``m``
    rounded up to its bucket's granule unless that passes the bucket's bound (a bound
    that is no whole number of its granule); then the same from the next bucket's
    first row."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    lo = m
    for hi, cfg in configs:
        if hi is not None and lo > hi:
            continue
        g = granule(cfg)
        p = (lo + g - 1) // g * g
        if hi is None or p <= hi:
            return p
        lo = hi + 1
    raise ValueError(f"no bucket for m={m}")


def column_tile(
    launch_y: int,
    rank: int,
    world_size: int,
    tiles_per_dest: int,
    order: int,
    m_cluster: int = 0,
    skew: int = 0,
    own_front: int = 0,
):
    """The column tile that launch column ``launch_y`` of M cluster ``m_cluster`` computes
    (the kernel's arithmetic)."""
    if order == 0:
        return launch_y
    remote = (world_size - 1) * tiles_per_dest
    if skew == 2:
        return (launch_y + m_cluster * tiles_per_dest) % (world_size * tiles_per_dest)
    if own_front:
        if launch_y < own_front:
            return rank * tiles_per_dest + launch_y
        launch_y -= own_front
    if skew == 1 and launch_y < remote:
        launch_y = (launch_y + m_cluster) % remote
    if launch_y < remote:
        i, j = launch_y % (world_size - 1), launch_y // (world_size - 1)
        return ((rank + 1 + i) % world_size) * tiles_per_dest + j
    return rank * tiles_per_dest + (launch_y - remote) + own_front


def dest_of(column_tile_index: int, tiles_per_dest: int) -> int:
    """The rank a column tile goes to."""
    return column_tile_index // tiles_per_dest


def shape_problem(
    world_size: int, m: int, n: int, k: int, config: GemmConfig | None = None
) -> str | None:
    """Why a call of ``[m, k] x [n, k]`` over ``world_size`` ranks is unsupported, or None.

    The GEMM's rules (``gemm_ar_gfx1250.layout.shape_problem``: ``m`` a multiple of
    ``tile_m * cluster_m``, ``n`` of ``tile_n * world_size`` so each destination's
    columns are whole tiles, ``k`` a multiple of 128, at least 512, with whole K-tile
    pairs) and the world sizes the all-to-all is built for.
    """
    if world_size not in WORLD_SIZES:
        return f"world_size must be one of {WORLD_SIZES}, got {world_size}"
    return _gemm_shape_problem(world_size, m, n, k, config)


def _align(x: int, a: int = REGION_ALIGN) -> int:
    return (x + a - 1) // a * a


@dataclass(frozen=True)
class WindowLayout:
    """Byte offsets inside one rank's window, sized for ``m_max`` rows."""

    world_size: int
    m_max: int
    n: int
    recv: int
    recv_bytes: int
    ctrl: int
    total: int

    @property
    def cols_per_dest(self) -> int:
        return self.n // self.world_size

    def recv_slot(self, src: int, m: int) -> int:
        """Byte offset of source ``src``'s rows in a call of ``m`` rows."""
        return self.recv + src * m * self.cols_per_dest * OUT_BYTES

    @property
    def sig(self) -> int:
        return self.ctrl + CTRL_SIG

    @property
    def flag(self) -> int:
        return self.ctrl + CTRL_FLAG

    @property
    def credit(self) -> int:
        return self.ctrl + CTRL_CREDIT


def window_layout(world_size: int, m_max: int, n: int) -> WindowLayout:
    """The window one rank allocates for calls of up to ``m_max`` rows."""
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if m_max < 1 or n < 1 or n % world_size:
        raise ValueError(f"bad m_max={m_max} or n={n} for world_size={world_size}")
    recv_bytes = _align(m_max * n * OUT_BYTES)
    recv = 0
    ctrl = recv + recv_bytes
    total = ctrl + CTRL_BYTES
    return WindowLayout(world_size, m_max, n, recv, recv_bytes, ctrl, total)
