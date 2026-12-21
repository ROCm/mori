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
"""``GemmA2AOp``: the fp8 or bf16 GEMM with its column-sharded all-to-all fused in.

Every rank passes its own ``A [M, K]`` and the same ``B [N, K]``; every rank gets
back ``[world*M, N/world]`` bf16, source rank ``r`` at rows ``[r*M, (r+1)*M)`` --
the shape a QKV projection under Ulysses sequence parallelism needs.

``quant`` picks the GEMM: fp8 with ``ptpc`` or ``mxfp8`` scales
(``kernels_fused.py``), or ``bf16``, plain bf16 operands and no scales
(``kernels_fused_bf16.py``, always 256x256 tiles). bf16 also takes a shard that
is not whole 256-wide tiles (MiniMax-H3's 2688 columns) and an ``M`` that is not
whole row tiles, in 128-row granules. ``waves=4`` runs bf16 on the 4-wave GEMM
(``kernels_fused_bf16_4w.py``), which returns the same bytes faster at
MiniMax-H3's shapes (README, "BF16 on four waves").

Two modes, both over the copy engines:

``fused`` (default)
    The GEMM epilogue pushes each chunk to its destination as soon as the
    chunk's tiles are done, then a one-block kernel drains and barriers. A chunk
    is a run of row tiles; by default there is one per wave of the GEMM, the
    rows that wave completes (``layout.waves_chunk_plan``).
``split``
    The same GEMM writes the per-destination staging slabs, then one push per
    destination. The baseline ``fused`` is measured against, and a fallback.

There is no LSA transport: on this operator it lost to SDMA both split and
fused, and it was removed (README).

**Recv reuse.** The returned tensor is this op's receive buffer, and the next
call writes it. A peer must not do that while this rank is still reading the
previous call's, and nothing about the end-of-call barrier prevents it: a peer
passes the barrier, starts its next call, and pushes. Each call therefore posts
a credit at its start and waits for a destination's credit before pushing to it
(``_credit``). That makes it safe **provided whatever reads the returned tensor
is ordered before this rank's next call** -- on the same stream, or behind an
event the next call's stream waits on. Clone the result to keep it longer.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.cco.device.fusion import PRODUCER_FENCES
from mori.cco.device.flydsl.launch import PinnedLaunch
from mori.cco.device.fusion import MAX_PLAN_CHUNKS
from mori.tensor_utils import from_gpu_ptr

from ..gemm_ar._gemm_a16w16_8wave import BLOCK_K as BF16_BLOCK_K
from ..gemm_ar.op import MIN_K, FP8_DTYPES, _flatten_mxfp8_a_scale
from .kernels_fused import BLOCK_K, compile_fused_gemm_a2a
from .kernels_fused_bf16 import compile_bf16_gemm_a2a
from .kernels_fused_bf16_4w import compile_bf16_gemm_a2a_4w
from .kernels_sdma import build_sdma_phases
from .layout import (
    BLOCK_N_NARROW,
    COUNTER_CAPACITY,
    DEFAULT_BLOCK_N,
    BF16_BLOCK_M,  # noqa: F401 -- the tile's home was here
    MXFP8_BLOCK,
    MXFP8_BLOCK_M,
    TILE_M_GRANULE,
    a2a_config,
    boundary_schedule,
    default_block_m,
    default_schedule,
    default_chunks,
    order_chunk_plan,
    waves_chunk_plan,
)

#: What the op's GEMM takes: fp8 with per-token x per-channel (``ptpc``) or
#: mxfp8 scales, or plain ``bf16``. blockscale compiles but has not been
#: measured on this operator.
QUANTS = ("ptpc", "mxfp8", "bf16")
#: The GEMM's waves per block: 8, or for bf16 4 (``kernels_fused_bf16_4w``).
WAVES = (8, 4)
MODES = ("fused", "split")
#: How the fused path chunks a destination's slab when ``chunks`` is not given:
#: one chunk per GEMM wave, or ``default_chunks``' even split (the rule before
#: the wave one, kept for comparison).
CHUNK_RULES = ("waves", "even")
#: The election counter's memory ordering (kernels_fused). ``acq_rel`` is the
#: ordering before ``monotonic`` became the default, kept for comparison.
CTR_ORDERS = ("monotonic", "acq_rel")
#: The fused tail's publication fences (cco_fusion_gemm_a2a_tile_done's fence).
FENCES = tuple(PRODUCER_FENCES)
#: The fused GEMM's tile order: ``layout.default_schedule``'s pick, the kernel's
#: own (destination-rotated), or ``layout.boundary_schedule`` where it applies.
SCHEDULES = ("auto", "rotated", "boundary")


def _n_blocks_per_peer(n: int, world_size: int) -> int:
    """256-wide N tiles in a destination's shard, a ragged shard's shifted last
    tile included (``A2aConfig.n_blocks_per_peer``)."""
    return -(-(n // world_size) // DEFAULT_BLOCK_N)


def _sched_capacity(m_max: int, n: int, world_size: int) -> int:
    """Schedule slots a shape needs at most: the grid at the smallest tile."""
    return -(-m_max // TILE_M_GRANULE) * world_size * _n_blocks_per_peer(n, world_size)


class _Plan(NamedTuple):
    gemm: object
    tail: object
    recv: torch.Tensor


class GemmA2AOp:
    """Fused fp8 or bf16 GEMM + column-sharded all-to-all over cco SDMA.

    One instance serves one ``(n, k)`` weight and any ``M`` up to ``m_max``
    (padded, see :meth:`padded_m`). It owns its symmetric window, which cannot
    grow, so size ``m_max`` for the largest M the deployment will see.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        quant: str = "ptpc",
        waves: int = 8,
        mode: str = "fused",
        sdma_queues: int = 1,
        max_shapes: int = 8,
        chunks: int | None = None,
        war_credit: bool = True,
        chunk_rule: str = "waves",
        ctr_order: str = "monotonic",
        schedule: str = "auto",
        fence: str = "none",
        peer_uncached: bool = True,
    ):
        """``chunks`` fixes the fused path's chunk count: even chunks, at most
        MAX_PLAN_CHUNKS (16, what a fused chunk plan holds), rounded down to a
        divisor of the row tiles. Without it ``chunk_rule`` picks
        them: ``"waves"`` cuts one chunk per GEMM wave
        (``layout.waves_chunk_plan``), ``"even"`` is ``default_chunks``' even
        split. ``ctr_order`` is the election counter's ordering
        (``kernels_fused``); ``"acq_rel"`` reproduces the earlier one.
        ``schedule`` is the fused GEMM's tile order: ``"rotated"``, the kernel's
        own, or ``"boundary"`` (``layout.boundary_schedule``), which leaves
        about half as many rows to send in the last wave, where it applies;
        ``"auto"`` takes ``layout.default_schedule``'s pick per M. An M's first
        call writes a host-built order into the window, which a CUDA graph
        capture cannot record: when that call is captured, ``"auto"`` keeps the
        kernel's own order for the M (with a warning), ``"boundary"`` raises.

        ``waves=4`` takes the bf16 GEMM's 4-wave mainloop
        (``kernels_fused_bf16_4w``): the same tile, walk, chunks and bytes as
        the 8-wave one, faster at MiniMax-H3's shapes. fp8 runs 8 waves only.
        Its offsets are 32-bit: A (``m_max`` rows, in whole row tiles) and B
        under 2^31 elements each.

        ``fence`` and ``peer_uncached`` are the fused path's publication: how
        the staged C reaches the copy engine (``kernels_fused``). The default
        stores it write-through (``sc0|sc1``) and fences nothing, as hipBLASLt's
        fused GemmA2A does; ``peer_uncached=False, fence="leader"`` reproduces
        the cached stores and the per-tile system fence before it. Cached stores
        with ``fence="none"`` are refused unless the window the op allocates is
        uncached.

        ``war_credit=False`` drops the recv-reuse credit. It exists only so
        the race test can show the credit is what keeps it from failing."""
        self._closed = True  # a failed constructor leaves close() a no-op
        self.mem = self.win = self.dev_comm = None
        self._cache: dict[int, _Plan] = {}
        self._shape_slot: dict[int, int] = {}
        self._pad_in: torch.Tensor | None = None

        if quant not in QUANTS:
            raise ValueError(f"quant={quant!r} is not one of {QUANTS}")
        if waves not in WAVES:
            raise ValueError(f"waves={waves!r} is not one of {WAVES}")
        if waves != 8 and quant != "bf16":
            raise ValueError(
                f"waves={waves} is the bf16 GEMM's; quant={quant!r} runs 8 waves"
            )
        if mode not in MODES:
            raise ValueError(f"mode={mode!r} is not one of {MODES}")
        if m_max < 1 or sdma_queues < 1 or max_shapes < 1:
            raise ValueError(
                f"m_max, sdma_queues and max_shapes must be >= 1; got m_max={m_max} "
                f"sdma_queues={sdma_queues} max_shapes={max_shapes}"
            )
        if chunks is not None and not 1 <= chunks:
            raise ValueError(f"chunks must be >= 1, got {chunks}")
        if chunk_rule not in CHUNK_RULES:
            raise ValueError(f"chunk_rule={chunk_rule!r} is not one of {CHUNK_RULES}")
        if ctr_order not in CTR_ORDERS:
            raise ValueError(f"ctr_order={ctr_order!r} is not one of {CTR_ORDERS}")
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule={schedule!r} is not one of {SCHEDULES}")
        if fence not in FENCES:
            raise ValueError(f"fence={fence!r} is not one of {FENCES}")
        # The K step: 128 fp8 or 64 bf16 elements, 128 bytes either way.
        block_k, min_k = (
            (BF16_BLOCK_K, 2 * BF16_BLOCK_K) if quant == "bf16" else (BLOCK_K, MIN_K)
        )
        if k % block_k:
            raise ValueError(f"k={k} must be a multiple of {block_k}")
        if k < min_k:
            raise ValueError(
                f"k={k} is below the minimum {min_k}: the mainloop prefetches a "
                f"second K block and runs two tail steps, so k/{block_k} must be >= 2"
            )
        if quant == "mxfp8" and n % MXFP8_BLOCK:
            raise ValueError(f"mxfp8 needs n % {MXFP8_BLOCK} == 0, got n={n}")
        self.comm = comm
        self.rank = comm.rank
        self.world_size = comm.nranks
        self.n, self.k = n, k
        self.quant, self.mode = quant, mode
        self.waves = waves
        self.sdma_queues = sdma_queues
        self.max_shapes = max_shapes
        self.chunks = chunks
        self.war_credit = war_credit
        self.chunk_rule = chunk_rule
        self.ctr_order = ctr_order
        self.schedule = schedule
        self.fence, self.peer_uncached = fence, peer_uncached
        self._orders: dict = {}
        #: M rounds up to this: the tile's M granule, 256 under mxfp8.
        self.m_granule = MXFP8_BLOCK_M if quant == "mxfp8" else TILE_M_GRANULE
        self.m_max = self.padded_m(m_max)
        self._num_cus = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        # The fp8 GEMM stores whole 256-wide tiles; the bf16 one also takes a
        # ragged shard, whole 128-column granules and at least one tile.
        # Check before anything is allocated.
        if quant == "bf16":
            if (
                n % (self.world_size * BLOCK_N_NARROW)
                or n // self.world_size < DEFAULT_BLOCK_N
            ):
                raise ValueError(
                    f"n={n} must be a multiple of world_size*{BLOCK_N_NARROW}="
                    f"{self.world_size * BLOCK_N_NARROW} and give each destination at "
                    f"least {DEFAULT_BLOCK_N} columns: a shard is whole "
                    f"{BLOCK_N_NARROW}-column granules, its last {DEFAULT_BLOCK_N}-wide "
                    f"tile shifted back inside it"
                )
        elif n % (self.world_size * DEFAULT_BLOCK_N):
            raise ValueError(
                f"n={n} must be a multiple of world_size*{DEFAULT_BLOCK_N}="
                f"{self.world_size * DEFAULT_BLOCK_N}: each destination's shard is whole "
                f"{DEFAULT_BLOCK_N}-wide tiles of the fp8 GEMM"
            )
        # The 4-wave GEMM's row offsets and buffer sizes are 32-bit: A, up to
        # its last row tile, and B each under 2^31 elements (4 GiB).
        if waves == 4:
            a_elems = -(-self.m_max // BF16_BLOCK_M) * BF16_BLOCK_M * k
            if max(a_elems, n * k) >= 1 << 31:
                raise ValueError(
                    f"waves=4 addresses A and B with 32-bit offsets: A's {a_elems} "
                    f"elements (m_max={self.m_max} in {BF16_BLOCK_M}-row tiles) and "
                    f"B's {n * k} must each be below 2^31"
                )
        self._nbp = _n_blocks_per_peer(n, self.world_size)
        self._sched_capacity = _sched_capacity(self.m_max, n, self.world_size)
        cap = self._cfg(self.m_max, slot=0)
        self.shard_n = cap.shard_n
        self.window_bytes = cap.window_bytes
        try:
            self.mem = comm.alloc_mem(self.window_bytes)
            # Cached stores with no fence publish only into uncached memory:
            # ask this window, which is what the kernel stores to.
            if (
                mode == "fused"
                and fence == "none"
                and not peer_uncached
                and not self.mem.uncached
            ):
                raise ValueError(
                    "fence='none' with peer_uncached=False leaves the staged C in "
                    "L2 on a cached cco window, where the copy engine cannot see "
                    "it: store write-through (peer_uncached=True) or fence"
                )
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # Counters, flags and credits are read before they are first
            # written, so the window has to start zeroed.
            from_gpu_ptr(self.mem.ptr, (self.window_bytes,), torch.uint8).zero_()
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = sdma_queues
            self.dev_comm = comm.create_dev_comm(reqs)
            # Both modes push over SDMA. cco fixes the queue count at the comm's
            # first dev-comm that asks for queues and only logs when a later one asks for more, or
            # when SDMA is off altogether; a put on a queue that does not exist
            # moves nothing, so the op would return stale bytes without a word.
            if self.dev_comm.sdma_num_queue < sdma_queues:
                raise RuntimeError(
                    f"GemmA2AOp needs {sdma_queues} SDMA queue(s) per peer but the "
                    f"communicator has {self.dev_comm.sdma_num_queue}: build mori "
                    f"with BUILD_CCO_SDMA=ON, set MORI_ENABLE_SDMA=1, and make sure "
                    f"the first dev-comm on this communicator that asked for SDMA "
                    f"queues asked for at least that many"
                )
            # World ranks are used as LSA ranks throughout.
            if self.dev_comm.lsa_size != self.world_size:
                raise RuntimeError(
                    f"GemmA2AOp needs every rank in one LSA domain (one node); "
                    f"lsa_size={self.dev_comm.lsa_size}, world_size={self.world_size}"
                )
            # Every rank's zeroing has to land before any peer's first push or
            # credit into this window.
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    @staticmethod
    def window_bytes_for(
        world_size: int,
        *,
        n: int,
        m_max: int,
        quant: str = "ptpc",
        max_shapes: int = 8,
        chunks: int | None = None,
    ) -> int:
        """Window bytes the constructor will allocate, for sizing the
        communicator's VMM before the op exists. The tile does not enter it,
        and neither does ``chunks``, which is taken so the constructor's
        arguments can be passed as they are: payload is laid out for the
        capacity M, and the counters for COUNTER_CAPACITY chunks whichever chunk
        rule the instance runs, as many as a request is capped at
        (MAX_PLAN_CHUNKS)."""
        g = MXFP8_BLOCK_M if quant == "mxfp8" else TILE_M_GRANULE
        cap = (m_max + g - 1) // g * g
        return a2a_config(
            world_size=world_size,
            m=cap,
            n=n,
            block_m=g,
            staged=True,
            counter_chunks=1,
            counter_capacity=COUNTER_CAPACITY,
            counter_shape_slots=max_shapes,
            sched_capacity=_sched_capacity(cap, n, world_size),
            capacity_m=cap,
        ).window_bytes

    # --- shapes ------------------------------------------------------------

    def padded_m(self, m: int) -> int:
        """Rows to pass for logical ``m``: rounded up to the tile's M granule
        (128 rows; 256 under mxfp8)."""
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        g = self.m_granule
        return (m + g - 1) // g * g

    def block_m_for(self, m: int) -> int:
        return default_block_m(
            m,
            self.n,
            self.quant,
            num_cus=self._num_cus,
            world_size=self.world_size,
            k=self.k,
        )

    def order_for(self, m: int):
        """This M's host-built tile order, or None for the kernel's own: the
        boundary schedule on the fused path where it applies."""
        if self.mode != "fused" or self.schedule == "rotated":
            return None
        if m not in self._orders:
            m_tiles = self._m_tiles(m)
            pick = self.schedule
            if pick == "auto":
                pick = default_schedule(
                    m_tiles,
                    self.world_size * self._nbp,
                    self.world_size,
                    self.k,
                    self._num_cus,
                )
            self._orders[m] = (
                boundary_schedule(
                    m_tiles,
                    self._nbp,
                    self.world_size,
                    self.rank,
                    self._num_cus,
                )
                if pick == "boundary"
                else None
            )
        return self._orders[m]

    def chunk_plan_for(self, m: int) -> tuple[int, ...]:
        """Row tiles per chunk for this M under the wave rule, or ``()`` for
        even chunks: an explicit ``chunks``, ``chunk_rule="even"``, or the
        split mode, which pushes after the GEMM and has no chunks to time.
        Under a host-built order the waves are that order's."""
        if (
            self.mode != "fused"
            or self.chunks is not None
            or self.chunk_rule != "waves"
        ):
            return ()
        m_tiles = self._m_tiles(m)
        order = self.order_for(m)
        if order is not None:
            return order_chunk_plan(
                order,
                m_tiles,
                self._nbp,
                self.world_size,
                self.rank,
                self._num_cus,
            )
        return waves_chunk_plan(m_tiles, self.world_size * self._nbp, self._num_cus)

    def _m_tiles(self, m: int) -> int:
        """Row tiles at this M's tile, the last one partial when bf16's 256 rows
        do not divide M (``A2aConfig.partial_m``)."""
        return -(-m // self.block_m_for(m))

    def chunks_for(self, m: int) -> int:
        plan = self.chunk_plan_for(m)
        if plan:
            return len(plan)
        bm = self.block_m_for(m)
        tiles = self._m_tiles(m)
        if self.chunks is None:
            return default_chunks(tiles * bm, self.n // self.world_size, bm)
        # Cap a request at MAX_PLAN_CHUNKS, the most a fused chunk plan holds
        # (and as many as the COUNTER_CAPACITY counters), then round it down to
        # a divisor of the row tiles, as the bench does.
        for c in range(min(self.chunks, tiles, MAX_PLAN_CHUNKS), 0, -1):
            if tiles % c == 0:
                return c
        return 1

    def _slot(self, m: int) -> int:
        """This M's counter set, assigned on first sight. Every call leaves its
        election counters back at zero; a set per M is still kept, so a shape's
        counters never depend on another shape's calls having completed."""
        slot = self._shape_slot.get(m)
        if slot is None:
            if len(self._shape_slot) >= self.max_shapes:
                raise ValueError(
                    f"this op already serves {self.max_shapes} distinct M values "
                    f"{sorted(self._shape_slot)}; M={m} needs another counter set. "
                    f"Raise max_shapes or pad to fewer distinct M."
                )
            slot = self._shape_slot[m] = len(self._shape_slot)
        return slot

    def _cfg(self, m: int, *, slot: int):
        return a2a_config(
            world_size=self.world_size,
            m=m,
            n=self.n,
            block_m=self.block_m_for(m),
            block_n=DEFAULT_BLOCK_N,
            staged=True,
            counter_chunks=self.chunks_for(m),
            chunk_plan=self.chunk_plan_for(m),
            # One capacity for every M, and the one window_bytes_for sizes: every
            # M has to see the control region and payload at the same offsets.
            counter_capacity=COUNTER_CAPACITY,
            counter_shape_slots=self.max_shapes,
            counter_shape_index=slot,
            capacity_m=self.m_max,
            sched_capacity=self._sched_capacity,
        )

    def _check_m(self, m: int) -> None:
        if m % self.m_granule:
            raise ValueError(
                f"M={m} must be a multiple of {self.m_granule}; use padded_m() and "
                f"pad_rows()"
            )
        if m > self.m_max:
            raise ValueError(f"M={m} exceeds the window's m_max={self.m_max}")

    def _compiled(self, m: int) -> _Plan:
        hit = self._cache.get(m)
        if hit is not None:
            return hit
        if self.order_for(m) is not None and torch.cuda.is_current_stream_capturing():
            # The host-built order goes into the window with a copy from the
            # host, which a capture cannot record. Asked for by name, that is an
            # error; under "auto" this M keeps the kernel's own order instead,
            # in this capture and every later call.
            if self.schedule == "boundary":
                raise RuntimeError(
                    f"the first call with M={m} is under CUDA graph capture, but it "
                    f"writes this M's tile schedule into the window; make one eager "
                    f"call with this M first"
                )
            warnings.warn(
                f"GemmA2AOp: the first call with M={m} is under CUDA graph capture, "
                f"so this M runs the kernel's own tile order, not the boundary "
                f"schedule; make one eager call with this M before capturing to "
                f"get it",
                stacklevel=3,
            )
            self._orders[m] = None
        cfg = self._cfg(m, slot=self._slot(m))
        fused = self.mode == "fused"
        order = self.order_for(m)
        if order is not None:
            # This rank's order into its own window, once per M, on the M's
            # first call (eager: see above).
            codes = torch.tensor(
                [bm * cfg.n_blocks + bn for bm, bn in order], dtype=torch.int32
            )
            from_gpu_ptr(
                self.mem.ptr + cfg.sched_off, (len(order),), torch.int32
            ).copy_(codes)
        common = dict(
            K=self.k,
            BLOCK_M=cfg.block_m,
            BLOCK_N=cfg.block_n,
            fuse=fused,
            chunks=cfg.counter_chunks,
            sdma_queues=self.sdma_queues,
            war_credit=self.war_credit,
            ctr_order=self.ctr_order,
            sched_off=cfg.sched_off if order is not None else 0,
            fence=self.fence,
            peer_uncached=self.peer_uncached,
        )
        if self.quant == "bf16" and self.waves == 4:
            gemm = compile_bf16_gemm_a2a_4w(cfg, self.rank, **common)
        elif self.quant == "bf16":
            gemm = compile_bf16_gemm_a2a(cfg, self.rank, **common)
        else:
            gemm = compile_fused_gemm_a2a(cfg, self.rank, quant=self.quant, **common)
        phases = build_sdma_phases(
            cfg, self.rank, queues=self.sdma_queues, war_credit=self.war_credit
        )
        hit = _Plan(
            gemm=PinnedLaunch(gemm),
            tail=PinnedLaunch(phases["drain" if fused else "scatter"]),
            recv=from_gpu_ptr(
                self.mem.ptr + cfg.recv_off,
                (self.world_size * m, cfg.shard_n),
                torch.bfloat16,
            ),
        )
        self._cache[m] = hit
        return hit

    # --- the call ----------------------------------------------------------

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_scale: torch.Tensor | None = None,
        b_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One GEMM + all-to-all; returns ``[world*M, N/world]`` bf16.

        ``a`` is ``[M, K]`` with M from :meth:`padded_m`, and ``b`` is ``[N, K]``,
        identical on every rank.

        fp8 (``ptpc``, ``mxfp8``): ``a`` is fp8 and ``b`` went through
        :func:`~mori.ops.gemm_ar.preshuffle_b`. ``ptpc``: ``a_scale`` is ``[M]``
        (or ``[M, 1]``) and ``b_scale`` ``[N]`` (or ``[1, N]``), fp32 -- per
        token and per channel. ``mxfp8``: ``a_scale`` is the flat int32 buffer
        :func:`~mori.ops.gemm_ar.preshuffle_a_scale` returns, and ``b_scale``
        the ``[N/32, K/32]`` ue8m0 bytes K-block major and widened, i.e.
        ``e.t().contiguous().to(torch.int32)``.

        ``bf16``: ``a`` and ``b`` are bf16, ``b`` as stored (no preshuffle), and
        there are no scales.

        The result aliases this op's window and the next call overwrites it.
        Whatever reads it must be ordered before this rank's next call on the
        device (same stream, or an event), which is what lets the next call's
        peers know it has been read; clone it to keep it longer.
        """
        if self.mem is None:
            raise RuntimeError("this GemmA2AOp has been closed")
        m = a.shape[0]
        self._check_m(m)
        a_scale, b_scale = self._check_operands(a, b, a_scale, b_scale)
        plan = self._compiled(m)
        stream = fx.Stream(torch.cuda.current_stream())
        # The C argument only sizes a descriptor the staging store does not
        # use; the bytes go to the window.
        if self.quant == "bf16":
            # bf16 goes in as int16 views (make_bf16_buffer_tensor).
            plan.gemm(
                a.contiguous().view(torch.int16).view(-1),
                b.contiguous().view(torch.int16).view(-1),
                plan.recv.view(-1),
                m,
                self.n,
                self.dev_comm.ptr,
                self.win.handle,
                stream=stream,
            )
        else:
            plan.gemm(
                a.contiguous().view(torch.int8).view(-1),
                b.contiguous().view(torch.int8).view(-1),
                plan.recv.view(-1),
                a_scale,
                b_scale,
                m,
                self.n,
                self.dev_comm.ptr,
                self.win.handle,
                stream=stream,
            )
        plan.tail(self.dev_comm.ptr, self.win.handle, stream=stream)
        return plan.recv

    def _check_operands(self, a, b, a_scale, b_scale):
        """Reject what the launch would reinterpret as bytes; return flat scales
        (``None`` for bf16)."""
        m = a.shape[0]
        bf16 = self.quant == "bf16"
        dtypes = (torch.bfloat16,) if bf16 else FP8_DTYPES
        for name, t, shape in (("a", a, (m, self.k)), ("b", b, (self.n, self.k))):
            if t.dim() != 2 or tuple(t.shape) != shape:
                raise ValueError(f"{name} must be {shape}, got {tuple(t.shape)}")
            if t.dtype not in dtypes:
                raise ValueError(
                    f"{name} must be one of {[str(d) for d in dtypes]} for "
                    f"quant={self.quant!r}, got {t.dtype}; the launch reinterprets "
                    f"it as raw bytes"
                )
            if t.device.type != "cuda":
                raise ValueError(f"{name} must be on a GPU, got {t.device}")
        if bf16:
            if a_scale is not None or b_scale is not None:
                raise ValueError("quant='bf16' takes no scales")
            return None, None
        if a_scale is None or b_scale is None:
            raise ValueError(f"quant={self.quant!r} needs a_scale and b_scale")
        if self.quant == "mxfp8":
            a_scale = _flatten_mxfp8_a_scale(a_scale, m, self.k)
            want = (
                ("a_scale", a_scale, torch.int32, a_scale.numel()),
                (
                    "b_scale",
                    b_scale,
                    torch.int32,
                    (self.n // MXFP8_BLOCK) * (self.k // MXFP8_BLOCK),
                ),
            )
        else:
            want = (
                ("a_scale", a_scale, torch.float32, m),
                ("b_scale", b_scale, torch.float32, self.n),
            )
        for name, t, dtype, numel in want:
            if t.dtype != dtype:
                raise ValueError(f"{name} must be {dtype}, got {t.dtype}")
            if t.numel() != numel:
                raise ValueError(f"{name} must have {numel} elements, got {t.numel()}")
            if t.device.type != "cuda":
                raise ValueError(f"{name} must be on a GPU, got {t.device}")
        return a_scale.reshape(-1), b_scale.reshape(-1).contiguous()

    def pad_rows(self, x: torch.Tensor, m_pad: int) -> torch.Tensor:
        """Zero-extend ``x`` to ``m_pad`` rows, in a buffer reused across calls.

        Pad before quantising. The added rows produce zero rows in every
        source's block of the result; slice them off by source. The returned
        view is overwritten by the next ``pad_rows``.
        """
        if x.dim() != 2:
            raise ValueError(f"expected a 2-D [M, K] tensor, got {tuple(x.shape)}")
        m, k = x.shape
        if m_pad < m:
            raise ValueError(f"m_pad={m_pad} is smaller than the input's M={m}")
        buf = self._pad_in
        if (
            buf is None
            or buf.shape[0] < m_pad
            or buf.shape[1] != k
            or buf.dtype != x.dtype
            or buf.device != x.device
        ):
            buf = self._pad_in = torch.zeros((m_pad, k), dtype=x.dtype, device=x.device)
        buf = buf[:m_pad]
        buf[:m].copy_(x)
        buf[m:].zero_()
        return buf

    # --- checks and lifetime -----------------------------------------------

    def self_test(self) -> None:
        """Verify that the transport moves bytes; raise if it does not.

        A mori built with ``BUILD_CCO_SDMA=OFF``, or run without
        ``MORI_ENABLE_SDMA=1``, still launches every kernel and returns from
        every put -- the puts move nothing, and the result is this rank's own
        block plus whatever the window held. The constructor refuses a
        communicator that reports fewer SDMA queues than asked for; this checks
        that the bytes actually move. So: write ``src+1`` into every
        staging slab, run the split push at ``m_max``, and check every remote
        block of recv came back as its source's value.
        """
        if self.mem is None:
            raise RuntimeError("this GemmA2AOp has been closed")
        m = self.m_max
        cfg = self._cfg(m, slot=self._slot(m))
        phases = build_sdma_phases(cfg, self.rank, queues=self.sdma_queues)
        ws, s = self.world_size, cfg.shard_n
        staging = from_gpu_ptr(
            self.mem.ptr + cfg.staging_off, (ws, cfg.cap_m, s), torch.bfloat16
        )
        recv = from_gpu_ptr(
            self.mem.ptr + cfg.recv_off, (ws, cfg.cap_m, s), torch.bfloat16
        )
        staging.fill_(float(self.rank + 1))
        recv.zero_()
        phases["scatter"](
            self.dev_comm.ptr,
            self.win.handle,
            stream=fx.Stream(torch.cuda.current_stream()),
        )
        torch.cuda.current_stream().synchronize()
        for src in range(ws):
            if src == self.rank:
                continue
            got = recv[src, :m].float()
            if not bool((got == float(src + 1)).all()):
                raise RuntimeError(
                    f"gemm_a2a self-test failed: recv block from rank {src} holds "
                    f"{got.flatten()[0].item():g}, expected {src + 1}. Check that "
                    f"mori was built with BUILD_CCO_SDMA=ON and that "
                    f"MORI_ENABLE_SDMA=1 is set: without either, every put "
                    f"silently does nothing."
                )

    def close(self) -> None:
        """Release the window and its memory. Idempotent; synchronise first if
        a call may still be in flight. The dev-comm is left to the communicator,
        as ``GemmAllReduceOp`` does."""
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        self._pad_in = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> GemmA2AOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["MODES", "QUANTS", "GemmA2AOp"]
