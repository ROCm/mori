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
"""``A2aGemmOp``: the all-to-all fused into the fp8 or bf16 GEMM that consumes it.

After Ulysses attention every rank holds every token for its own head shard,
``[world*M, K/world]``; the o-projection needs this rank's ``M`` tokens over all
of ``K``. Every rank passes its shard and the same ``B [N, K]`` and gets back
``C [M, N]`` bf16 for its own tokens.

``quant`` picks the GEMM, as on ``GemmA2AOp``: ``ptpc``, fp8 with per-token x
per-channel scales (``kernels.py``), or ``bf16``, plain bf16 operands and no scales
(``kernels_bf16.py``), which also takes an ``M`` that is not whole 256-row
tiles, in 128-row granules (MiniMax-H3's 3968 tokens per rank). ``waves=4``
runs bf16 on the 4-wave GEMM (``kernels_bf16_4w.py``), which returns the same
bytes faster at MiniMax-H3's o-projection (README, "BF16 on four waves").

Two modes, both over the copy engines:

``fused`` (default)
    Block 0 of the GEMM posts every band to every peer, and each tile waits
    only for the bands its rows need; a barrier-only kernel closes the call.
``split``
    Push, barrier, the GEMM, barrier. The baseline ``fused`` is measured
    against, and a fallback.

**Inputs in the window.** The op's ``send`` region is where the exchange reads
from. :meth:`send_buffer` returns it for ``M``; a caller that quantizes (or, for
bf16, writes) the attention output straight into it saves the copy
``__call__`` otherwise makes.

**Reuse.** The returned ``C`` is this op's buffer for that ``M`` and the next
call with the same ``M`` writes it; clone it to keep it. ``send`` and ``recv``
are safe to refill on the stream after a call returns: the closing barrier
holds every rank until every rank's GEMM has finished reading them.
"""

from __future__ import annotations

from typing import NamedTuple

import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.cco import cco as _cco
from mori.cco.device.flydsl.launch import PinnedLaunch
from mori.tensor_utils import from_gpu_ptr

from ..gemm_ar.op import FP8_DTYPES
from .kernels import ACQUIRE_MODES, WAIT_MODES, build_phases, compile_a2a_gemm
from .kernels_bf16 import compile_bf16_a2a_gemm
from .kernels_bf16_4w import compile_bf16_a2a_gemm_4w
from .layout import BF16_BYTES, FP8_BYTES, GRANULE_M, MAX_CHUNKS, A2aGemmConfig

MODES = ("fused", "split")
#: The GEMM's operands: per-token x per-channel scaled fp8, or plain bf16.
QUANTS = ("ptpc", "bf16")
#: The GEMM's waves per block: 8, or for bf16 4 (``kernels_bf16_4w``).
WAVES = (8, 4)
#: The tile the op compiles. ``BLOCK_M=128`` is expressible and slower (README).
BLOCK_M = 256
BLOCK_N = 256
#: bf16's bands per call when ``chunks`` is not given. Measured at MiniMax-H3's
#: o-projection (P=8, 3968 / 7808 / 11520 tokens per rank): 4 is the best count
#: or within 2.2% of it at all three (README, "BF16").
BF16_CHUNKS = 4
#: bf16's band wait when ``wait`` is not given. At MiniMax-H3's o-projection
#: (P=8, 256x256) ``segment`` took 1.13-1.44x ``tile``'s time under
#: ``acquire="inv"``, which invalidates per wave and segment, and under
#: ``"none"`` it was still 0.9-3.2% slower with 4 bands, level with 8 (README).
BF16_WAIT = "tile"


class _Plan(NamedTuple):
    cfg: A2aGemmConfig
    gemm: object
    phases: dict
    out: torch.Tensor


def default_chunks(m: int, world_size: int) -> int:
    """Bands per call, fitted on the README's two shapes.

    P=4 (MiniMax-M3): the best count rises with M -- 1, 2, 4 at 2048, 4096,
    8192 tokens per rank, one band per 2048 rows. P=8 (Llama-70B): one band at
    2048, then one per 1024 rows (c4 at 4096 is level with the best c2; c8 at
    8192 is best by 4%). Rounded down to a divisor of the row tiles.
    """
    if world_size >= 8:
        want = 1 if m <= 2048 else m // 1024
    else:
        want = m // 2048
    tiles = m // BLOCK_M
    for c in range(max(1, min(want, MAX_CHUNKS, tiles)), 0, -1):
        if tiles % c == 0:
            return c
    return 1


def default_wait(m: int, world_size: int) -> str:
    """``segment`` is best or within 0.5% everywhere except P=8 at M >= 4096,
    where ``tile`` is ahead by 0.4-3% (README)."""
    return "tile" if world_size >= 8 and m >= 4096 else "segment"


def bf16_bands(m: int, want: int) -> int:
    """The bf16 path's band count: the largest at or below ``want`` that leaves
    no band empty. Bands are ``ceil(row tiles / chunks)`` tiles, so the count
    need not divide the row tiles (``A2aGemmConfig``)."""
    tiles = -(-m // BLOCK_M)
    for c in range(max(1, min(want, MAX_CHUNKS, tiles)), 0, -1):
        if (c - 1) * -(-tiles // c) < tiles:
            return c
    return 1


def _chunks(m: int, world_size: int, quant: str, chunks: int | None) -> int:
    """Bands for this M: the request or the quant's default, made valid."""
    if quant == "bf16":
        return bf16_bands(m, BF16_CHUNKS if chunks is None else chunks)
    if chunks is None:
        return default_chunks(m, world_size)
    tiles = m // BLOCK_M
    for c in range(min(chunks, tiles), 0, -1):
        if tiles % c == 0:
            return c
    return 1


def _granule(quant: str) -> int:
    """M rounds up to this: whole 256-row tiles for fp8, 128-row granules for
    bf16, whose last tile may be partial."""
    return GRANULE_M if quant == "bf16" else BLOCK_M


def _window_bytes(world_size: int, k: int, m_max: int, quant: str, chunks) -> int:
    """The window every M up to ``m_max`` fits in. ``recv`` slots are whole
    bands (``recv_slot_bytes``), so with uneven bands a smaller M can need more
    than ``m_max`` at one band; take the largest."""
    eb = BF16_BYTES if quant == "bf16" else FP8_BYTES
    g = _granule(quant)
    return max(
        A2aGemmConfig(
            world_size,
            m,
            k,
            BLOCK_M,
            _chunks(m, world_size, quant, chunks),
            elem_bytes=eb,
        ).window_bytes
        for m in range(g, m_max + 1, g)
    )


class A2aGemmOp:
    """Fused all-to-all + fp8 ptpc or bf16 GEMM over cco SDMA, for Ulysses'
    o-projection.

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
        mode: str = "fused",
        chunks: int | None = None,
        wait: str | None = None,
        acquire: str | None = None,
        quant: str = "ptpc",
        waves: int = 8,
    ):
        """``chunks`` / ``wait`` override the per-M defaults (``default_chunks``
        and ``default_wait`` for ptpc, ``BF16_CHUNKS`` and ``BF16_WAIT`` for
        bf16).

        ``acquire`` is what a tile does once a band has landed, before it reads
        it. ``None`` follows the op's window: ``"none"`` on an uncached one,
        cco's default, where A's loads never hit a cached line, so there is
        none to invalidate; ``"inv"``, a cache invalidate, on a cached one
        (``CCO_UNCACHED_WINDOW=0``, or a HIP runtime before 7.14), where the
        fused mode refuses ``"none"``. Split mode reads A after the exchange
        has finished, with no band waits, so it takes either. ``op.acquire``
        is the one it took.

        ``waves=4`` takes the bf16 GEMM's 4-wave mainloop (``kernels_bf16_4w``):
        the same tile, walk, bands and bytes as the 8-wave one. Its fused mode
        waits per tile only, so it refuses ``wait="segment"`` (split mode has
        no band waits and takes either), and its B offsets are 32-bit, so
        ``n * k`` must stay below 2^31. fp8 runs 8 waves only."""
        self._closed = True  # a failed constructor leaves close() a no-op
        self.mem = self.win = self.dev_comm = None
        self._cache: dict[int, _Plan] = {}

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
        if wait is not None and wait not in WAIT_MODES:
            raise ValueError(f"wait={wait!r} is not one of {WAIT_MODES}")
        if waves == 4 and mode == "fused" and wait not in (None, "tile"):
            raise ValueError(
                f"waves=4's fused mode waits per tile only; wait={wait!r} is the "
                f"8-wave GEMM's"
            )
        if acquire is not None and acquire not in ACQUIRE_MODES:
            raise ValueError(f"acquire={acquire!r} is not one of {ACQUIRE_MODES}")
        if chunks is not None and not 1 <= chunks <= MAX_CHUNKS:
            raise ValueError(f"chunks must be in [1, {MAX_CHUNKS}], got {chunks}")
        if m_max < 1:
            raise ValueError(f"m_max must be >= 1, got {m_max}")
        if n % BLOCK_N:
            raise ValueError(f"n={n} must be a multiple of {BLOCK_N}")
        # The 4-wave GEMM's B offsets and buffer size are 32-bit. Its compile
        # refuses such a B too, but only at the first call, after the window is
        # allocated. A's are bounded by the config's own check (operand_bytes
        # below 2 GiB).
        if waves == 4 and n * k >= 1 << 31:
            raise ValueError(
                f"waves=4 addresses B with 32-bit offsets: n*k={n * k} elements "
                f"must be below 2^31"
            )
        # Without the invalidate a tile's loads of a landed band are safe only
        # while no line of the window can be cached. Decided before any
        # collective call (alloc_mem is one) from window_uncached(), the type
        # of cco's default window, which every rank's alloc_mem takes: every
        # rank refuses alike, rather than one raising while its peers wait.
        uncached = _cco.window_uncached()
        if acquire is None:
            acquire = "none" if uncached else "inv"
        elif acquire == "none" and mode == "fused" and not uncached:
            raise ValueError(
                "acquire='none' needs an uncached window, and cco's is cached "
                "(CCO_UNCACHED_WINDOW=0, or a HIP runtime before 7.14): pass "
                "acquire='inv' or leave it None"
            )
        self.comm = comm
        self.rank = comm.rank
        self.world_size = comm.nranks
        self.n, self.k = n, k
        self.mode, self.chunks, self.wait, self.acquire = mode, chunks, wait, acquire
        self.quant, self.waves = quant, waves
        self.elem_bytes = BF16_BYTES if quant == "bf16" else FP8_BYTES
        self.m_max = self.padded_m(m_max)
        # Validates world_size and K (a whole number of K steps per source, and
        # at least two of them) before anything is allocated.
        cap = self._config(self.m_max, 1)
        cap.validate()
        self.k_shard = cap.k_shard
        self.window_bytes = _window_bytes(self.world_size, k, self.m_max, quant, chunks)
        try:
            self.mem = comm.alloc_mem(self.window_bytes)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # The epoch, the barriers and the counter snapshots are read before
            # they are first written, so the window has to start zeroed.
            from_gpu_ptr(self.mem.ptr, (self.window_bytes,), torch.uint8).zero_()
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = 1
            self.dev_comm = comm.create_dev_comm(reqs)
            # A put on a queue that does not exist moves nothing, and a band
            # whose count never arrives hangs the GEMM: refuse up front.
            if self.dev_comm.sdma_num_queue < 1:
                raise RuntimeError(
                    "A2aGemmOp needs an SDMA queue per peer but the communicator "
                    "has none: build mori with BUILD_CCO_SDMA=ON and set "
                    "MORI_ENABLE_SDMA=1"
                )
            if self.dev_comm.lsa_size != self.world_size:
                raise RuntimeError(
                    f"A2aGemmOp needs every rank in one LSA domain (one node); "
                    f"lsa_size={self.dev_comm.lsa_size}, world_size={self.world_size}"
                )
            torch.cuda.synchronize()
            comm.barrier()
            # The copy engines' signal counters run on across ops; count this
            # op's bands from where they stand, with nothing in flight anywhere.
            build_phases(cap, self.rank)["arm"](
                self.dev_comm.ptr,
                self.win.handle,
                stream=fx.Stream(torch.cuda.current_stream()),
            )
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
        k: int,
        m_max: int,
        quant: str = "ptpc",
        chunks: int | None = None,
    ) -> int:
        """Window bytes the constructor will allocate, for sizing the
        communicator's VMM before the op exists. Pass the constructor's
        ``chunks``: bf16's uneven bands pad the recv slots, so its window
        depends on them."""
        if quant not in QUANTS:
            raise ValueError(f"quant={quant!r} is not one of {QUANTS}")
        if chunks is not None and not 1 <= chunks <= MAX_CHUNKS:
            raise ValueError(f"chunks must be in [1, {MAX_CHUNKS}], got {chunks}")
        g = _granule(quant)
        cap = (m_max + g - 1) // g * g
        return _window_bytes(world_size, k, cap, quant, chunks)

    # --- shapes ------------------------------------------------------------

    def padded_m(self, m: int) -> int:
        """Tokens per rank to pass for logical ``m``: rounded up to the tile
        (fp8) or to a 128-row granule (bf16)."""
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        g = _granule(self.quant)
        return (m + g - 1) // g * g

    def chunks_for(self, m: int) -> int:
        return _chunks(m, self.world_size, self.quant, self.chunks)

    def wait_for(self, m: int) -> str:
        if self.wait is not None:
            return self.wait
        return BF16_WAIT if self.quant == "bf16" else default_wait(m, self.world_size)

    def _config(self, m: int, chunks: int) -> A2aGemmConfig:
        return A2aGemmConfig(
            self.world_size, m, self.k, BLOCK_M, chunks, elem_bytes=self.elem_bytes
        )

    def _check_m(self, m: int) -> None:
        g = _granule(self.quant)
        if m % g:
            raise ValueError(f"M={m} must be a multiple of {g}; use padded_m()")
        if m > self.m_max:
            raise ValueError(f"M={m} exceeds the window's m_max={self.m_max}")

    def _compiled(self, m: int) -> _Plan:
        hit = self._cache.get(m)
        if hit is not None:
            return hit
        cfg = self._config(m, self.chunks_for(m))
        cfg.validate()
        # The window is sized for every M up to m_max; check, since a put past
        # it would land in a peer's next allocation.
        if cfg.window_bytes > self.window_bytes:
            raise AssertionError(
                f"M={m} needs {cfg.window_bytes} window bytes, the op has "
                f"{self.window_bytes}"
            )
        common = dict(
            N=self.n,
            BLOCK_N=BLOCK_N,
            fuse=self.mode == "fused",
            self_from_send=True,
            wait=self.wait_for(m),
            acquire=self.acquire,
        )
        if self.quant == "bf16" and self.waves == 4:
            gemm = compile_bf16_a2a_gemm_4w(cfg, self.rank, **common)
        elif self.quant == "bf16":
            gemm = compile_bf16_a2a_gemm(cfg, self.rank, **common)
        else:
            gemm = compile_a2a_gemm(cfg, self.rank, **common)
        phases = {
            name: PinnedLaunch(fn) for name, fn in build_phases(cfg, self.rank).items()
        }
        out = torch.empty((m, self.n), dtype=torch.bfloat16, device="cuda")
        hit = self._cache[m] = _Plan(cfg, PinnedLaunch(gemm), phases, out)
        return hit

    def send_buffer(self, m: int) -> torch.Tensor:
        """The ``[world*m, k_shard]`` slab ``__call__`` exchanges from, fp8 or
        bf16 as the op's ``quant``.

        Rows ``[d*m, (d+1)*m)`` go to rank ``d``. Writing the attention output
        here directly, then passing this tensor as ``a``, skips a copy.
        """
        if self.mem is None:
            raise RuntimeError("this A2aGemmOp has been closed")
        self._check_m(m)
        cfg = self._config(m, 1)
        return from_gpu_ptr(
            self.mem.ptr + cfg.send_off,
            (self.world_size * m, self.k_shard),
            torch.bfloat16 if self.quant == "bf16" else torch.float8_e4m3fn,
        )

    # --- the call ----------------------------------------------------------

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_scale: torch.Tensor | None = None,
        b_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One all-to-all + GEMM; returns ``C [M, N]`` bf16 for this rank's tokens.

        ``a`` is ``[world*M, K/world]``: every token, this rank's head columns,
        M from :meth:`padded_m`. ``b`` is ``[N, K]``, identical on every rank.

        ``ptpc``: ``a`` is fp8 and ``b`` went through
        :func:`~mori.ops.gemm_ar.preshuffle_b`. ``a_scale`` is ``[M]`` fp32, one
        per token over all of K -- computed before quantization from the row
        maxima gathered across ranks, so it is local and never travels;
        ``b_scale`` is ``[N]`` fp32, per channel.

        ``bf16``: ``a`` and ``b`` are bf16, ``b`` as stored (no preshuffle), and
        there are no scales.

        The result is overwritten by the next call with the same M.
        """
        if self.mem is None:
            raise RuntimeError("this A2aGemmOp has been closed")
        ws = self.world_size
        if a.dim() != 2 or a.shape[0] % ws or a.shape[1] != self.k_shard:
            raise ValueError(
                f"a must be [world*M, {self.k_shard}], got {tuple(a.shape)}"
            )
        m = a.shape[0] // ws
        self._check_m(m)
        self._check_operands(a, b, a_scale, b_scale, m)
        plan = self._compiled(m)
        cfg = plan.cfg
        eb = self.elem_bytes
        send = from_gpu_ptr(
            self.mem.ptr + cfg.send_off, (ws * m, self.k_shard * eb), torch.uint8
        )
        if a.data_ptr() != send.data_ptr():
            send.copy_(a.contiguous().view(torch.uint8))
        # The GEMM's A: the window from send through recv, as int8 (fp8) or
        # int16 (bf16) elements.
        op_view = torch.int16 if self.quant == "bf16" else torch.int8
        operand = from_gpu_ptr(
            self.mem.ptr + cfg.send_off, (cfg.operand_bytes // eb,), op_view
        )
        stream = fx.Stream(torch.cuda.current_stream())
        dc, win = self.dev_comm.ptr, self.win.handle
        if self.mode == "split":
            plan.phases["push"](dc, win, stream=stream)
            plan.phases["barrier0"](dc, win, stream=stream)
        if self.quant == "bf16":
            plan.gemm(
                operand,
                b.contiguous().view(torch.int16).view(-1),
                plan.out.view(-1),
                dc,
                win,
                stream=stream,
            )
        else:
            plan.gemm(
                operand,
                b.contiguous().view(torch.int8).view(-1),
                plan.out.view(-1),
                a_scale.reshape(-1).contiguous(),
                b_scale.reshape(-1).contiguous(),
                dc,
                win,
                stream=stream,
            )
        plan.phases["barrier1"](dc, win, stream=stream)
        return plan.out

    def _check_operands(self, a, b, a_scale, b_scale, m):
        """Reject what the launch would reinterpret as bytes."""
        if tuple(b.shape) != (self.n, self.k):
            raise ValueError(f"b must be {(self.n, self.k)}, got {tuple(b.shape)}")
        bf16 = self.quant == "bf16"
        dtypes = (torch.bfloat16,) if bf16 else FP8_DTYPES
        for name, t in (("a", a), ("b", b)):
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
            return
        if a_scale is None or b_scale is None:
            raise ValueError("quant='ptpc' needs a_scale and b_scale")
        for name, t, numel in (("a_scale", a_scale, m), ("b_scale", b_scale, self.n)):
            if t.dtype != torch.float32:
                raise ValueError(f"{name} must be float32, got {t.dtype}")
            if t.numel() != numel:
                raise ValueError(f"{name} must have {numel} elements, got {t.numel()}")
            if t.device.type != "cuda":
                raise ValueError(f"{name} must be on a GPU, got {t.device}")

    # --- checks and lifetime -----------------------------------------------

    def self_test(self) -> None:
        """Verify that the transport moves bytes; raise if it does not.

        A mori built with ``BUILD_CCO_SDMA=OFF``, or run without
        ``MORI_ENABLE_SDMA=1``, still launches every kernel and returns from
        every put -- the puts move nothing. Fill every ``send`` slab with
        ``rank + 1``, run the split exchange at ``m_max``, and check every
        remote ``recv`` slab came back as its source's value.
        """
        if self.mem is None:
            raise RuntimeError("this A2aGemmOp has been closed")
        # Only the exchange is under test: the phases, not a GEMM compile.
        cfg = self._config(self.m_max, 1)
        phases = build_phases(cfg, self.rank)
        ws = self.world_size
        send = from_gpu_ptr(
            self.mem.ptr + cfg.send_off, (ws, cfg.slab_bytes), torch.uint8
        )
        # A partial last tile pads every recv slot to whole bands
        # (recv_slot_bytes), so read each source at its own slot.
        recv = [
            from_gpu_ptr(
                self.mem.ptr + cfg.recv_slot_off(src), (cfg.slab_bytes,), torch.uint8
            )
            for src in range(ws)
        ]
        send.fill_(self.rank + 1)
        from_gpu_ptr(
            self.mem.ptr + cfg.recv_off, (cfg.recv_end - cfg.recv_off,), torch.uint8
        ).zero_()
        torch.cuda.synchronize()
        self.comm.barrier()
        stream = fx.Stream(torch.cuda.current_stream())
        dc, win = self.dev_comm.ptr, self.win.handle
        phases["push"](dc, win, stream=stream)
        phases["barrier0"](dc, win, stream=stream)
        # barrier1 re-takes the counter snapshot the next call counts from.
        phases["barrier1"](dc, win, stream=stream)
        torch.cuda.current_stream().synchronize()
        for src in range(ws):
            if src == self.rank:
                continue
            if not bool((recv[src] == src + 1).all()):
                raise RuntimeError(
                    f"a2a_gemm self-test failed: recv slab from rank {src} holds "
                    f"{int(recv[src][0])}, expected {src + 1}. Check that mori was "
                    f"built with BUILD_CCO_SDMA=ON and that MORI_ENABLE_SDMA=1 is "
                    f"set: without either, every put silently does nothing."
                )

    def close(self) -> None:
        """Release the window and its memory. Idempotent; synchronise first if a
        call may still be in flight. The dev-comm is left to the communicator,
        as ``GemmA2AOp`` does."""
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> A2aGemmOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = [
    "BF16_CHUNKS",
    "BF16_WAIT",
    "QUANTS",
    "MODES",
    "WAVES",
    "A2aGemmOp",
    "bf16_bands",
    "default_chunks",
    "default_wait",
]
