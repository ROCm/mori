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
"""Window layout, M buckets, bands and shape rules of the gfx1250 all-gather + GEMM.

Pure Python, no GPU: shared by the kernels, the op and the host-only tests.

**The operation** (the gfx950 op's, ``mori.ops.ag_gemm``): under sequence parallelism
rank ``s`` holds its own ``m`` tokens ``A_s [m, K]``; the column-parallel linear after it
needs every rank's tokens times this rank's weight shard ``B_r [N, K]``:
``C_r = concat_s(A_s) @ B_r.T``, ``[W*m, N]`` per rank. The operands are mxfp8: each rank
quantises its own rows (e4m3 and one ue8m0 scale per 32 columns, ``K / 32`` scale bytes
a row), and the scales travel with the rows.

**Window** (one rank's; the same offsets on every rank):

- ``ctrl``: as the all-to-all + GEMM's (``a2a_gemm_gfx1250.layout``), whose closing and
  arming kernels this op shares: the completion barrier's flags (``CTRL_SIG``) and the
  count of finished calls (``CTRL_FLAG``); per source rank the count its copy-engine
  signal counter stood at before this call (``CTRL_SIGBASE``) and that counter's address
  (``CTRL_SIGADDR``); the device communicator's address (``CTRL_DEVCOMM``).
- ``oper``, packed by the call's ``m``: the gathered operand ``A [W*m, K]`` e4m3, then its
  scales ``[W*m, K/32]``, both row major, source ``s``'s rows at rows ``[s*m, (s+1)*m)``,
  where the GEMM reads them (no permute). This rank's own rows (``local_rows``) are the
  caller's quantised rows as they are; the others land from the copy engines.

The result ``[W*m, N]`` bf16 is not in the window: the op's buffer per ``m``, or the
caller's. Its rows are ``row_pitch`` elements apart: ``N`` where a row of ``N`` bf16
values is a whole number of ``ROW_ALIGN`` bytes, else ``N`` rounded up to whole column
tiles (the result a strided view; the GEMM stores nothing past ``N``).

Every counter starts at zero and only grows, compared with a signed distance, so calls
capture in graphs and run on across the counters' wrap.

**Bands.** This rank's rows go to each peer in bands of whole row tiles, each one
copy-engine put whose trailing signal bumps the peer's counter for this rank, after the
scale rows in one put: band 0 is ``band0`` row tiles (0: every row, one band) and each
later band ``band`` row tiles (the last one the rest). A remote tile of the GEMM waits for
its rows' band from its source before its first load.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..a2a_gemm_gfx1250.layout import (
    CTRL_BYTES,
    CTRL_DEVCOMM,
    CTRL_FLAG,
    CTRL_SIG,
    CTRL_SIGADDR,
    CTRL_SIGBASE,
    MAX_WORLD,
    SDMA_QUEUE,
    SDMA_QUEUES,
)
from ..gemm_ar_gfx1250.layout import MIN_K, SCALE_BLOCK_K, GemmConfig

#: World sizes the kernels are built for.
WORLD_SIZES = (2, 4, 8)
#: bf16 output.
OUT_BYTES = 2
#: The result's rows are padded to whole column tiles unless a row of ``N`` bf16 values is
#: a multiple of this many bytes (the GEMM's stores slow down on rows that are not).
ROW_ALIGN = 256
#: Alignment of every window region.
REGION_ALIGN = 4096
#: K a multiple of this: whole 16-byte rows of scales (one ue8m0 byte per 32 columns).
K_ALIGN = 16 * SCALE_BLOCK_K
#: N a multiple of this: ``preshuffle_weight``'s row groups (the GEMM is bounded at N, the
#: last column tile partial).
N_ALIGN = 16
#: The most row tiles a z-slice of the GEMM's launch holds (the GEMM's own split of M).
MAX_RUN = 32


@dataclass(frozen=True)
class Bucket:
    """The calls of up to ``hi`` rows a rank (``None``: no bound): the GEMM build, the bands
    (row tiles of band 0 and of each later band; ``band0`` 0: one band) and the launch's
    z-slices (``run`` row tiles; 0: per call, ``call_run``)."""

    hi: int | None
    config: GemmConfig
    band0: int = 0
    band: int = 0
    run: int = 0


def _t256(cluster_m: int, cluster_n: int) -> GemmConfig:
    return GemmConfig(
        tile_m=256,
        tile_n=256,
        num_buffers=2,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
    )


def column_tiles(n: int, tile_n: int = 256) -> int:
    """Column tiles of a weight with ``n`` rows (the last one partial if ``n`` is not a
    whole number of them)."""
    return (n + tile_n - 1) // tile_n


def default_buckets(n: int) -> tuple:
    """The bucket builds for a weight shard of ``n`` rows: t256x256 with the cluster the
    split's GEMM runs fastest with at each bucket (two column tiles a cluster where the
    column tiles pair up, one where they do not), up to 1024 / 2048 / 4096 rows a rank
    and above; two bands at 1024 and 2048 rows with one column tile a cluster (measured
    on gfx1250 with Kimi-K3's shards)."""
    if column_tiles(n) % 2 == 0:
        return (
            Bucket(1024, _t256(2, 2)),
            Bucket(2048, _t256(4, 1)),
            Bucket(4096, _t256(4, 2)),
            Bucket(None, _t256(4, 2)),
        )
    return (
        Bucket(1024, _t256(2, 1), band0=2, band=2),
        Bucket(2048, _t256(4, 1), band0=4, band=4),
        Bucket(4096, _t256(4, 1)),
        Bucket(None, _t256(4, 1)),
    )


def resolve_buckets(buckets=None, n: int | None = None) -> tuple:
    """The buckets a call uses (``buckets``, or the defaults for ``n``), checked."""
    if buckets is None:
        if n is None:
            raise ValueError("resolve_buckets: buckets or n")
        buckets = default_buckets(n)
    out = tuple(buckets)
    if not out or out[-1].hi is not None or any(b.hi is None for b in out[:-1]):
        raise ValueError("buckets: (Bucket(largest m, ...), ...), the last bound None")
    his = [b.hi for b in out[:-1]]
    if any(a >= b for a, b in zip(his, his[1:])):
        raise ValueError("buckets: the bounds must ascend")
    for b in out:
        cm = b.config.cluster_m
        if min(b.band0, b.band, b.run) < 0 or (b.band0 and not b.band):
            raise ValueError(f"{b!r}: bands of whole row tiles (band > 0 with band0)")
        if b.band0 % cm or b.band % cm or b.run % cm or b.run > MAX_RUN:
            raise ValueError(
                f"{b!r}: bands and z-slices of whole cluster rows ({cm} row tiles), "
                f"z-slices of at most {MAX_RUN}"
            )
        if not b.run and cm & (cm - 1):
            # call_run's power of two holds whole clusters only for such a cluster_m
            raise ValueError(
                f"{b!r}: z-slices per call (run 0) need cluster_m a power of two: give "
                f"run, a multiple of {cm}"
            )
    return out


def bucket_for(m: int, buckets) -> Bucket:
    """The bucket whose range holds ``m`` rows a rank; a call runs in that of its padded
    rows (``padded_rows``)."""
    for b in buckets:
        if b.hi is None or m <= b.hi:
            return b
    raise ValueError(f"no bucket for m={m}")


def call_run(m: int, bucket: Bucket) -> int:
    """Row tiles a z-slice of a fused call's launch holds (``m`` padded, rows a rank):
    ``run``, or else the largest power of two that divides a rank's row tiles, at most
    ``MAX_RUN`` (the GEMM's own z-slices, taken from a rank's rows), so this rank's own
    row tiles fill whole z-slices, the first the launch runs."""
    if bucket.run:
        return bucket.run
    tiles = m // bucket.config.tile_m
    return min(MAX_RUN, tiles & -tiles)


def granule(bucket: Bucket) -> int:
    """Rows a rank's ``m`` is a multiple of in ``bucket``: whole ``tile_m * cluster_m`` row
    groups and, with a fixed ``run``, whole z-slices."""
    cfg = bucket.config
    return cfg.tile_m * (bucket.run or cfg.cluster_m)


def padded_m(m: int, bucket: Bucket) -> int:
    """Rows a call with ``m`` logical rows a rank runs with (``granule``)."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    g = granule(bucket)
    return (m + g - 1) // g * g


def padded_rows(m: int, buckets) -> int:
    """Rows a call with ``m`` logical rows a rank runs with: the fewest rows, ``m`` or
    more, that the bucket holding them runs (``padded_m`` under that bucket keeps them).
    That is ``m`` padded under its own bucket unless that passes the bucket's bound (a
    bound that is no whole number of its granule); then the same from the next bucket's
    first row."""
    lo = m
    for b in buckets:
        if b.hi is not None and lo > b.hi:
            continue
        p = padded_m(lo, b)
        if b.hi is None or p <= b.hi:
            return p
        lo = b.hi + 1
    raise ValueError(f"no bucket for m={m}")


def bands(m: int, bucket: Bucket) -> list:
    """``[(first row, rows), ...]`` of a call's bands (``m`` padded, rows a rank)."""
    tm = bucket.config.tile_m
    if not bucket.band0 or bucket.band0 * tm >= m:
        return [(0, m)]
    out = [(0, bucket.band0 * tm)]
    r = bucket.band0 * tm
    while r < m:
        rows = min(bucket.band * tm, m - r)
        out.append((r, rows))
        r += rows
    return out


def shape_problem(
    world_size: int, m: int, n: int, k: int, config: GemmConfig | None = None
) -> str | None:
    """Why a call over ``world_size`` ranks with ``m`` rows a rank of ``[W*m, k] x
    [n, k]`` is unsupported, or None.

    ``k`` whole 16-byte scale rows (a multiple of ``K_ALIGN``) and at least the GEMM's
    pipeline; ``n`` a multiple of ``N_ALIGN`` in whole clusters of column tiles (the last
    tile partial: the GEMM is bounded at ``n``); ``m`` whole ``tile_m * cluster_m`` row
    groups, with the gathered operand (``W m k`` bytes) under 2 GiB.
    """
    cfg = config or _t256(4, 1)
    why = cfg.problem()
    if why is not None:
        return why
    if world_size not in WORLD_SIZES:
        return f"world_size must be one of {WORLD_SIZES}, got {world_size}"
    if m < 1 or n < 1 or k < 1:
        return f"m, n and k must be positive, got {m}, {n}, {k}"
    if m % cfg.tile_m or (m // cfg.tile_m) % cfg.cluster_m:
        return (
            f"m={m} must be a multiple of tile_m * cluster_m = "
            f"{cfg.tile_m * cfg.cluster_m} (pad the rows)"
        )
    if n % N_ALIGN or column_tiles(n, cfg.tile_n) % cfg.cluster_n:
        return (
            f"n={n} must be a multiple of {N_ALIGN} in whole clusters of column tiles "
            f"(tile_n={cfg.tile_n}, cluster_n={cfg.cluster_n})"
        )
    if k < MIN_K or k % K_ALIGN:
        return (
            f"k={k} must be at least {MIN_K} and a multiple of {K_ALIGN} (whole "
            "16-byte scale rows)"
        )
    if world_size * m * k >= 1 << 31:
        return f"m={m}, k={k}: the gathered operand (W m k bytes) must stay under 2 GiB"
    return None


def row_pitch(n: int, buckets) -> int:
    """Elements from one row of the result to the next for a weight shard of ``n`` rows:
    ``n`` where ``n`` bf16 values are a whole number of ``ROW_ALIGN`` bytes, else ``n``
    rounded up to whole column tiles of the buckets' widest ``tile_n`` (the result a
    strided ``[W*m, n]`` view; the columns past ``n`` are never written)."""
    if n * OUT_BYTES % ROW_ALIGN == 0:
        return n
    step = max(max(b.config.tile_n for b in buckets), ROW_ALIGN // OUT_BYTES)
    return (n + step - 1) // step * step


def _align(x: int, a: int = REGION_ALIGN) -> int:
    return (x + a - 1) // a * a


@dataclass(frozen=True)
class WindowLayout:
    """Byte offsets inside one rank's window, sized for ``m_max`` rows a rank."""

    world_size: int
    m_max: int
    k: int
    ctrl: int
    oper: int
    total: int

    @property
    def ks(self) -> int:
        """Scale bytes a row."""
        return self.k // SCALE_BLOCK_K

    def a(self, m: int) -> int:
        """The gathered ``A [W*m, k]`` of a call of ``m`` rows."""
        return self.oper

    def a_s(self, m: int) -> int:
        """Its scales ``[W*m, k/32]``, right after it."""
        return self.a(m) + self.world_size * m * self.k

    def rows(self, m: int, src: int) -> tuple:
        """``(data, scales)``: byte offsets of source ``src``'s rows."""
        return (self.a(m) + src * m * self.k, self.a_s(m) + src * m * self.ks)


def window_layout(world_size: int, m_max: int, k: int) -> WindowLayout:
    """The window one rank allocates for calls of up to ``m_max`` rows a rank."""
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if m_max < 1 or k < K_ALIGN:
        raise ValueError(f"bad m_max={m_max} or k={k}")
    row = k + k // SCALE_BLOCK_K
    ctrl = 0
    oper = _align(ctrl + CTRL_BYTES)
    total = _align(oper + world_size * m_max * row)
    return WindowLayout(world_size, m_max, k, ctrl, oper, total)


__all__ = [
    "CTRL_BYTES",
    "CTRL_DEVCOMM",
    "CTRL_FLAG",
    "CTRL_SIG",
    "CTRL_SIGADDR",
    "CTRL_SIGBASE",
    "K_ALIGN",
    "MAX_RUN",
    "MAX_WORLD",
    "N_ALIGN",
    "OUT_BYTES",
    "ROW_ALIGN",
    "SDMA_QUEUE",
    "SDMA_QUEUES",
    "WORLD_SIZES",
    "Bucket",
    "WindowLayout",
    "bands",
    "bucket_for",
    "call_run",
    "column_tiles",
    "default_buckets",
    "granule",
    "padded_m",
    "resolve_buckets",
    "row_pitch",
    "shape_problem",
    "window_layout",
]
