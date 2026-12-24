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
"""Window layout, M buckets, transports, chunks and shape rules of the gfx1250 GEMM +
all-gather.

Pure Python, no GPU: shared by the kernels, the op and the host-only tests.

**The operation** (the gfx950 op's, ``mori.ops.gemm_ag``): every rank holds its own
``A [M, K]`` and the same ``B [N, K]``, computes ``C = A @ B.T`` and gathers C along rows:
every rank's result is ``[W * M, N]``, source ``r`` at rows ``[r * M, (r + 1) * M)``.

**Window.** ``recv`` holds that result for calls of up to ``m_max`` rows, packed by the
call's M (source ``r`` at ``r * M * N`` elements), so the result is one contiguous view and
this rank's GEMM writes its own rows in place. ``ctrl`` is the all-to-all op's control
region (the completion flags ``sig``, the call counter ``flag``, the receive-buffer
credits in ``CREDIT_LINES`` cache lines) with the all-gather's additions: the device
communicator's address (``devcomm``) and a cache line of counters per chunk (``chunk``).
Everything but the address starts at zero and only grows (the chunk counters return to
zero within a call), so calls capture in graphs.

**Transports**, one per M bucket: ``cu``, the GEMM's epilogue stores every tile into every
rank's receive buffer; ``sdma``, it stores into this rank's own only, the grid runs in
chunks of whole rows (a z-slice of at most ``chunk_m_tiles`` row tiles, about one round of
workgroups), and the last workgroup of a chunk posts one copy-engine put of the chunk's
rows per peer, on queue ``chunk % SDMA_QUEUES``; ``split``, the GEMM stores into this rank's
own rows only and a gather kernel after it posts one copy-engine put of all of them per
peer (no fusion: the GEMM then the gather, as the best unfused split).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..gemm_ar_gfx1250.layout import MIN_K, SCALE_BLOCK_K, GemmConfig

#: World sizes the kernels are built for.
WORLD_SIZES = (2, 4, 8)
#: bf16 output (and wire).
OUT_BYTES = 2
#: Alignment of every window region.
REGION_ALIGN = 4096
#: Ranks a control row has room for.
MAX_WORLD = 8
#: Byte offsets inside the control region (``_gfx1250_common.A2A_*`` / ``AG_*`` hold the
#: same numbers for the kernels).
CTRL_SIG, CTRL_DEVCOMM, CTRL_FLAG, CTRL_CHUNK, CTRL_CREDIT = 0, 64, 128, 512, 4096
CREDIT_LINES, LINE = 16, 128
CTRL_BYTES = 8192
#: Chunks a call may have (a line of counters each).
MAX_CHUNKS = 16
#: The transports a bucket can name.
TRANSPORTS = ("cu", "sdma", "split")
#: SDMA queues the op asks for per peer: chunk ``c`` goes on queue ``c % SDMA_QUEUES``,
#: so chunks posted at about the same time (a straggler of one round, the next round's
#: last workgroup) never share a queue.
SDMA_QUEUES = 4


@dataclass(frozen=True)
class Bucket:
    """The calls of up to ``hi`` rows (``None``: no bound): the GEMM build and the
    transport they use."""

    hi: int | None
    config: GemmConfig
    transport: str


#: The bucket builds and transports, each the fastest path measured at the bucket: t128x128
#: with the CU broadcast at M <= 2048 (ahead of the split); the split with t128x256 at
#: M <= 4096 (no fused path measured ahead of the split there); t128x256 with the copy-engine
#: chunks above (ahead of the split from two chunks on).
DEFAULT_BUCKETS = (
    Bucket(
        2048,
        GemmConfig(tile_m=128, tile_n=128, num_buffers=4, cluster_m=4, cluster_n=4),
        "cu",
    ),
    Bucket(
        4096,
        GemmConfig(tile_m=128, tile_n=256, num_buffers=3, cluster_m=4, cluster_n=4),
        "split",
    ),
    Bucket(
        None,
        GemmConfig(tile_m=128, tile_n=256, num_buffers=3, cluster_m=4, cluster_n=4),
        "sdma",
    ),
)


def resolve_buckets(buckets=None, transport: str | None = None) -> tuple:
    """The buckets a call uses: ``buckets`` (or the defaults), every one on ``transport``
    if it is given; checked."""
    out = tuple(buckets or DEFAULT_BUCKETS)
    if transport is not None:
        out = tuple(Bucket(b.hi, b.config, transport) for b in out)
    if not out or out[-1].hi is not None or any(b.hi is None for b in out[:-1]):
        raise ValueError("buckets: (Bucket(largest M, ...), ...), the last bound None")
    his = [b.hi for b in out[:-1]]
    if any(a >= b for a, b in zip(his, his[1:])):
        raise ValueError("buckets: the bounds must ascend")
    for b in out:
        if b.transport not in TRANSPORTS:
            raise ValueError(
                f"transport must be one of {TRANSPORTS}, got {b.transport}"
            )
    return out


def bucket_for(m: int, buckets=DEFAULT_BUCKETS) -> Bucket:
    """The bucket whose range holds ``m`` rows; a call runs in that of its padded rows
    (``padded_rows``)."""
    for b in buckets:
        if b.hi is None or m <= b.hi:
            return b
    raise ValueError(f"no bucket for m={m}")


def chunk_m_tiles(config: GemmConfig, n: int, cus: int) -> int:
    """Row tiles of an SDMA chunk: about one round of workgroups (``cus`` of them) over
    the ``n / tile_n`` column tiles, a whole number of clusters, at most 32 (the GEMM's
    own run of row tiles)."""
    per_round = max(1, cus // max(1, n // config.tile_n))
    tiles = min(32, per_round) // config.cluster_m * config.cluster_m
    return max(config.cluster_m, tiles)


def chunks(m: int, config: GemmConfig, chunk_tiles: int) -> int:
    """Chunks of a call with ``m`` rows (a padded ``m``)."""
    gx = m // config.tile_m
    return -(-gx // chunk_tiles)


def padded_m(m: int, bucket: Bucket, chunk_tiles: int = 0) -> int:
    """Rows a call with ``m`` logical rows runs with: a whole number of ``tile_m *
    cluster_m`` row groups and, for an SDMA bucket, of chunks (the chunks split the row
    tiles evenly, each a whole number of clusters)."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    cfg = bucket.config
    g = cfg.tile_m * cfg.cluster_m
    p = (m + g - 1) // g * g
    if bucket.transport == "sdma":
        if chunk_tiles < cfg.cluster_m:
            raise ValueError("an SDMA bucket needs its chunk_m_tiles")
        while True:
            gx = p // cfg.tile_m
            nch = -(-gx // chunk_tiles)
            if gx % nch == 0 and (gx // nch) % cfg.cluster_m == 0:
                return p
            p += g
    return p


def padded_rows(m: int, buckets=DEFAULT_BUCKETS, chunk_tiles=None) -> int:
    """Rows a call with ``m`` logical rows runs with: the fewest rows, ``m`` or more,
    that the bucket holding them runs (``padded_m`` under that bucket keeps them).
    That is ``m`` padded under its own bucket unless that passes the bucket's bound (a
    bound that is no row count of the bucket); then the same from the next bucket's
    first row. ``chunk_tiles``: each SDMA bucket's ``chunk_m_tiles``, by bucket."""
    tiles = chunk_tiles or {}
    lo = m
    for b in buckets:
        if b.hi is not None and lo > b.hi:
            continue
        p = padded_m(lo, b, tiles.get(b, 0))
        if b.hi is None or p <= b.hi:
            return p
        lo = b.hi + 1
    raise ValueError(f"no bucket for m={m}")


def shape_problem(
    world_size: int, m: int, n: int, k: int, config: GemmConfig | None = None
) -> str | None:
    """Why a call of ``[m, k] x [n, k]`` over ``world_size`` ranks is unsupported, or None.

    The GEMM's rules (as ``gemm_ar_gfx1250.layout.shape_problem``, but ``n`` a multiple of
    ``tile_n`` only: an all-gather does not split the columns over the ranks): ``m`` a
    multiple of ``tile_m * cluster_m``, the column tiles a multiple of ``cluster_n``, ``k``
    a multiple of 128, at least 512, with whole K-tile pairs; and the world sizes the
    all-gather is built for.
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

    def recv_slot(self, src: int, m: int) -> int:
        """Byte offset of source ``src``'s rows in a call of ``m`` rows."""
        return self.recv + src * m * self.n * OUT_BYTES

    @property
    def sig(self) -> int:
        return self.ctrl + CTRL_SIG

    @property
    def devcomm(self) -> int:
        return self.ctrl + CTRL_DEVCOMM

    @property
    def flag(self) -> int:
        return self.ctrl + CTRL_FLAG

    @property
    def chunk(self) -> int:
        return self.ctrl + CTRL_CHUNK

    @property
    def credit(self) -> int:
        return self.ctrl + CTRL_CREDIT


def window_layout(world_size: int, m_max: int, n: int) -> WindowLayout:
    """The window one rank allocates for calls of up to ``m_max`` rows."""
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if m_max < 1 or n < 1:
        raise ValueError(f"bad m_max={m_max} or n={n}")
    recv_bytes = _align(world_size * m_max * n * OUT_BYTES)
    recv = 0
    ctrl = recv + recv_bytes
    total = ctrl + CTRL_BYTES
    return WindowLayout(world_size, m_max, n, recv, recv_bytes, ctrl, total)
