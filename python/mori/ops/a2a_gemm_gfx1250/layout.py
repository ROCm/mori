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
"""Window layout, M buckets, bands and shape rules of the gfx1250 all-to-all + GEMM.

Pure Python, no GPU: shared by the kernels, the op and the host-only tests.

**The operation** (the gfx950 op's, ``mori.ops.a2a_gemm``): under Ulysses sequence
parallelism every rank holds every token (``W * m`` rows) for its own head shard
(``ks = K / W`` columns); rank ``d`` computes ``C_d = concat_s(A_s[d*m:(d+1)*m]) @ B.T``,
``[m, N]``, source ``s``'s shard giving columns ``[s*ks, (s+1)*ks)`` of its A. The
operands are mxfp8: each source quantises its own shard (e4m3 and one ue8m0 scale per 32
columns, ``ss = ks / 32`` scale bytes a row), and the scales travel with the shards.

**Window** (one rank's; the same offsets on every rank):

- ``ctrl``: the completion barrier's flags (``CTRL_SIG``, a u32 per rank) and the count
  of finished calls (``CTRL_FLAG``); per source rank the count its copy-engine signal
  counter stood at before this call (``CTRL_SIGBASE``) and that counter's address
  (``CTRL_SIGADDR``); the device communicator's address (``CTRL_DEVCOMM``).
- ``oper``, packed by the call's ``m``: the send slabs ``[W][m][ks]`` e4m3 (slab ``d``:
  this rank's shard rows ``[d*m, (d+1)*m)``, which rank ``d`` needs), the receive slabs
  ``[W][m][ks]`` (slab ``s``: what rank ``s`` sent here), then the same two for the scales
  (``[W][m][ss]`` each). The send slabs are the caller's quantised shard as it is
  (``send_buffers``).
- ``out``: the result ``[m, N]`` bf16.

- ``split`` (only with a bucket on the split path): the split path's GEMM operands, ``A
  [m, K]`` e4m3 and its scales ``[m, K / 32]`` (from ``split + split_m * K``), sized for the
  largest M on the split path (``split_m``): each rank's push stores its shard's rows for
  rank ``d`` at its own columns of ``d``'s ``A`` and scales. The region is apart from the
  receive slabs, so a call on one path never writes what a peer's call on the other path
  still reads: the two paths need no barrier between them (from one split call to the next
  the push's credit keeps the region, from one fused call to the next the epoch).

Every counter starts at zero and only grows, compared with a signed distance, so calls
capture in graphs and run on across the counters' wrap.

**Bands.** A rank's slab for a peer goes out in bands of whole row tiles, each one
copy-engine put whose trailing signal bumps the peer's counter for this rank, after the
slab's scales in one put: band 0 is ``band0`` row tiles (0: the whole slab, one band) and
each later band ``band`` row tiles. A tile of the GEMM waits for its rows' band from every
source before its first load of a remote K segment.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..gemm_ar_gfx1250.layout import MIN_K, SCALE_BLOCK_K, GemmConfig

#: World sizes the kernels are built for.
WORLD_SIZES = (2, 4, 8)
#: Ranks a control row has room for (``_gfx1250_common.A2AG_MAX_WORLD``).
MAX_WORLD = 8
#: bf16 output.
OUT_BYTES = 2
#: Alignment of every window region.
REGION_ALIGN = 4096
#: Byte offsets inside the control region (``_gfx1250_common.A2A_CTRL_SIG``,
#: ``A2A_CTRL_FLAG`` and ``A2AG_CTRL_*`` hold the same numbers for the kernels).
CTRL_SIG, CTRL_FLAG, CTRL_SIGBASE, CTRL_SIGADDR, CTRL_DEVCOMM = 0, 128, 256, 512, 1024
#: The split path's push control (``kernels_push``) from ``CTRL_PUSH``: a call counter per
#: block (u32), then a cache line per block of credits and one of flags (a u32 per rank).
PUSH_BLOCKS, PUSH_LINE = 256, 128
CTRL_PUSH = 4096
CTRL_BYTES = CTRL_PUSH + PUSH_BLOCKS * 4 + 2 * PUSH_BLOCKS * PUSH_LINE
#: The copy-engine queue every peer's puts use; the op asks for this many queues.
SDMA_QUEUE, SDMA_QUEUES = 0, 1
#: A K-tile pair of the GEMM (two 128-wide K tiles): a shard is a whole number of them.
K_STEP = 256
#: The paths a bucket can take.
#: ``fused``: the copy engines move the slabs while the GEMM runs (the A-side mode);
#: ``split``: a CU push into the GEMM's layout (the ``split`` region), then the GEMM
#: (``kernels_push``).
PATHS = ("fused", "split")


@dataclass(frozen=True)
class Bucket:
    """The calls of up to ``hi`` rows (``None``: no bound): the GEMM build, the path,
    the bands (row tiles of band 0 and of each later band; ``band0`` 0: one band) and the
    launch's z-slices (``run`` row tiles; 0: the GEMM's own runs), on the fused path.
    """

    hi: int | None
    config: GemmConfig
    path: str = "fused"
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


#: The bucket builds: t256x256 with the cluster the split's GEMM runs fastest with at each
#: bucket. Up to 2048 (every tile would wait for its rows at once) the split path; above,
#: the fused path with the GEMM in z-slices of 4 row tiles and the slabs in bands, band 0
#: holding the rows the first round of workgroups needs (measured on gfx1250).
DEFAULT_BUCKETS = (
    Bucket(2048, _t256(4, 4), path="split"),
    Bucket(4096, _t256(4, 4), band0=8, band=8, run=4),
    Bucket(8192, _t256(4, 2), band0=12, band=12, run=4),
    Bucket(None, _t256(4, 4), band0=12, band=12, run=4),
)


def resolve_buckets(buckets=None) -> tuple:
    """The buckets a call uses (``buckets``, or the defaults), checked."""
    out = tuple(buckets or DEFAULT_BUCKETS)
    if not out or out[-1].hi is not None or any(b.hi is None for b in out[:-1]):
        raise ValueError("buckets: (Bucket(largest M, ...), ...), the last bound None")
    his = [b.hi for b in out[:-1]]
    if any(a >= b for a, b in zip(his, his[1:])):
        raise ValueError("buckets: the bounds must ascend")
    for b in out:
        if b.path not in PATHS:
            raise ValueError(f"path must be one of {PATHS}, got {b.path}")
        if min(b.band0, b.band, b.run) < 0 or (b.band0 and not b.band):
            raise ValueError(f"{b!r}: bands of whole row tiles (band > 0 with band0)")
        if b.run % b.config.cluster_m:
            raise ValueError(f"{b!r}: run must be a whole number of cluster rows")
    return out


def bucket_for(m: int, buckets=DEFAULT_BUCKETS) -> Bucket:
    """The bucket whose range holds ``m`` rows; a call runs in that of its padded rows
    (``padded_rows``)."""
    for b in buckets:
        if b.hi is None or m <= b.hi:
            return b
    raise ValueError(f"no bucket for m={m}")


def padded_m(m: int, bucket: Bucket) -> int:
    """Rows a call with ``m`` logical rows runs with: whole ``tile_m * cluster_m`` row
    groups and, with z-slices, whole slices."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    cfg = bucket.config
    g = cfg.tile_m * max(cfg.cluster_m, bucket.run)
    return (m + g - 1) // g * g


def padded_rows(m: int, buckets=DEFAULT_BUCKETS) -> int:
    """Rows a call with ``m`` logical rows runs with: the fewest rows, ``m`` or more,
    that the bucket holding them runs (``padded_m`` under that bucket keeps them). That
    is ``m`` padded under its own bucket unless that passes the bucket's bound (a bound
    that is no whole number of its granule); then the same from the next bucket's first
    row."""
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
    """``[(first row, rows), ...]`` of a call's bands (``m`` padded)."""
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
    """Why a call over ``world_size`` ranks of ``[m, k] x [n, k]`` (this rank's tokens over
    all of K) is unsupported, or None.

    A shard (``k / world_size`` columns) must be whole K-tile pairs and whole 16-byte
    scale rows, and hold the GEMM's pipeline depth plus a multiple of it (the waits sit
    at a revolution's start); ``m`` whole ``tile_m * cluster_m`` row groups, with the
    slabs (``2 m k`` bytes) under 2 GiB; ``n`` whole tiles and clusters.
    """
    cfg = config or DEFAULT_BUCKETS[-1].config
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
    if n % cfg.tile_n or (n // cfg.tile_n) % cfg.cluster_n:
        return (
            f"n={n} must be a multiple of tile_n={cfg.tile_n} with a multiple of "
            f"cluster_n={cfg.cluster_n} column tiles"
        )
    if k < MIN_K or k % (world_size * 16 * SCALE_BLOCK_K):
        return (
            f"k={k} must be at least {MIN_K} and a multiple of "
            f"{world_size * 16 * SCALE_BLOCK_K} (a shard of whole 16-byte scale rows)"
        )
    steps = k // world_size // K_STEP
    nb = cfg.num_buffers
    if cfg.k_pair != 2 or steps < nb or (steps - nb) % nb:
        return (
            f"a shard of {k // world_size} columns is {steps} K-tile pairs; the build "
            f"(num_buffers={nb}, K-tile pairs) needs {nb} + a multiple of {nb}"
        )
    if 2 * m * k >= 1 << 31:
        return (
            f"m={m}, k={k}: the GEMM addresses the send and receive slabs (2 m k bytes) "
            "with 32-bit offsets"
        )
    return None


def _align(x: int, a: int = REGION_ALIGN) -> int:
    return (x + a - 1) // a * a


@dataclass(frozen=True)
class WindowLayout:
    """Byte offsets inside one rank's window, sized for ``m_max`` rows (and ``split_m``
    rows on the split path)."""

    world_size: int
    m_max: int
    n: int
    k: int
    ctrl: int
    oper: int
    out: int
    split: int
    split_m: int
    total: int

    @property
    def ks(self) -> int:
        """A shard's columns (bytes a row)."""
        return self.k // self.world_size

    @property
    def ss(self) -> int:
        """A shard's scale bytes a row."""
        return self.ks // SCALE_BLOCK_K

    def send(self, m: int) -> int:
        """The send slabs ``[W][m][ks]`` of a call of ``m`` rows."""
        return self.oper

    def recv(self, m: int) -> int:
        """The receive slabs ``[W][m][ks]``."""
        return self.oper + self.world_size * m * self.ks

    def send_s(self, m: int) -> int:
        """The send slabs' scales ``[W][m][ss]``."""
        return self.oper + 2 * self.world_size * m * self.ks

    def recv_s(self, m: int) -> int:
        """The receive slabs' scales ``[W][m][ss]``."""
        return self.send_s(m) + self.world_size * m * self.ss

    @property
    def split_s(self) -> int:
        """The split path's ``A`` scales ``[m, K / 32]`` (``A [m, K]`` is at ``split``)."""
        return self.split + self.split_m * self.k


def split_rows(m_max: int, buckets) -> int:
    """The most rows a call on the split path has (0: no bucket on it): a bucket's
    largest M, ``m_max`` at most."""
    rows = 0
    for b in buckets:
        if b.path == "split":
            rows = max(rows, m_max if b.hi is None else min(b.hi, m_max))
    return rows


def window_layout(
    world_size: int, m_max: int, n: int, k: int, split_m: int = 0
) -> WindowLayout:
    """The window one rank allocates for calls of up to ``m_max`` rows, those on the
    split path up to ``split_m`` (``split_rows``)."""
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if m_max < 1 or n < 1 or k < world_size * SCALE_BLOCK_K:
        raise ValueError(f"bad m_max={m_max}, n={n} or k={k}")
    if not 0 <= split_m <= m_max:
        raise ValueError(f"split_m={split_m} must be in [0, m_max={m_max}]")
    ctrl = 0
    oper = _align(ctrl + CTRL_BYTES)
    oper_bytes = 2 * m_max * k + 2 * m_max * (k // SCALE_BLOCK_K)
    out = _align(oper + oper_bytes)
    split = _align(out + m_max * n * OUT_BYTES)
    total = _align(split + split_m * k + split_m * (k // SCALE_BLOCK_K))
    return WindowLayout(world_size, m_max, n, k, ctrl, oper, out, split, split_m, total)


__all__ = [
    "CTRL_BYTES",
    "CTRL_DEVCOMM",
    "CTRL_FLAG",
    "CTRL_PUSH",
    "CTRL_SIG",
    "CTRL_SIGADDR",
    "CTRL_SIGBASE",
    "DEFAULT_BUCKETS",
    "K_STEP",
    "MAX_WORLD",
    "OUT_BYTES",
    "PATHS",
    "PUSH_BLOCKS",
    "PUSH_LINE",
    "SDMA_QUEUE",
    "SDMA_QUEUES",
    "WORLD_SIZES",
    "Bucket",
    "WindowLayout",
    "bands",
    "bucket_for",
    "padded_m",
    "resolve_buckets",
    "shape_problem",
    "split_rows",
    "window_layout",
]
