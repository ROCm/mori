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
"""Host op-layer of the gfx1250 fused mxfp8 GEMM + all-gather. See ``README.md``."""

from __future__ import annotations

import torch

import flydsl.expr as fx

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.tensor_utils import from_gpu_ptr

from ..gemm_ar_gfx1250._gemm import launch_gemm_ar_gfx1250
from ..gemm_ar_gfx1250.layout import SCALE_BLOCK_K
from ..gemm_ar_gfx1250.op import _E8M0, _FP8, _Launch, _ptr, _raw_stream, device_arch
from .kernels_done import build_done
from .kernels_gather import build_gather
from .layout import (
    MAX_CHUNKS,
    OUT_BYTES,
    SDMA_QUEUES,
    Bucket,
    WindowLayout,
    bucket_for,
    chunk_m_tiles,
    chunks,
    padded_m,
    padded_rows,
    resolve_buckets,
    shape_problem,
    window_layout,
)

#: the GEMM's epilogue mode per transport (``launch_gemm_ar_gfx1250``)
_EPILOGUE = {"cu": 2, "sdma": 3, "split": 4}


class GemmAgGfx1250Op:
    """The gfx950 op's GEMM + all-gather (``mori.ops.gemm_ag``) on gfx1250.

    Every rank passes its own ``a`` and the same weight ``w``; every rank gets back
    ``[W * m, n]`` bf16, source rank ``r`` at rows ``[r * m, (r + 1) * m)``. One instance
    owns a cco window and serves one ``(n, k)`` weight shape and any ``m`` up to ``m_max``
    (padded, :meth:`padded_m`).

    ``a``        ``[m, k]`` float8 e4m3, row major (this rank's rows)
    ``a_scale``  ``[m, k/32]`` ue8m0 (uint8 or float8_e8m0fnu), row major
    ``w``        ``[n, k]`` float8 e4m3 through ``preshuffle_weight``, the same on every rank
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through ``preshuffle_w_scale``

    A call is two launches on the current stream and can be captured in a graph: on the fused
    transports the GEMM, whose epilogue moves every C tile on, then a one-block completion
    barrier; on ``split`` the GEMM into this rank's own rows, then a one-block gather of
    them by the copy engines with the completion barrier. The
    result is a view of the window and the next call overwrites it: whatever reads it must
    be ordered before this rank's next call (the same stream, or an event the next call's
    stream waits on); clone it to keep it longer. A peer writes into this rank's receive
    buffer only after this rank has started the call (the credit). Every rank calls with
    the same ``m`` in the same order. One instance must not be used concurrently.

    ``buckets``: ``(layout.Bucket(largest M, GemmConfig, transport), ...)`` ascending, the
    last bound ``None``: the GEMM build and the transport per M bucket (default
    ``layout.DEFAULT_BUCKETS``). ``transport`` (``"cu"``, ``"sdma"`` or ``"split"``) puts
    every bucket on one transport. ``war_credit=False`` drops the receive-buffer credit (only for the test
    that shows the credit is what keeps the race away).

    The ``sdma`` and ``split`` transports ask the communicator for a device communicator with
    ``layout.SDMA_QUEUES`` queues per peer. The first device communicator on a
    communicator fixes that count; a put on a queue past it moves nothing, so the op
    refuses a communicator that reports fewer. On a communicator shared with
    ``A2aGemmGfx1250Op`` or ``AgGemmGfx1250Op`` (one queue each), build this op first.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        buckets=None,
        transport: str | None = None,
        war_credit: bool = True,
    ):
        self._closed = True  # a failed constructor leaves close() a no-op
        self.mem = self.win = self._recv = self.dev_comm = None
        arch = device_arch()
        if arch and not arch.startswith("gfx1250"):
            raise RuntimeError(f"this op is built for gfx1250, the device is {arch}")
        self.buckets = resolve_buckets(buckets, transport)
        self._device = torch.cuda.current_device()
        self.world_size, self.rank = comm.nranks, comm.rank
        self.n, self.k = n, k
        self.war_credit = war_credit
        cus = torch.cuda.get_device_properties(self._device).multi_processor_count
        #: row tiles of a chunk, per SDMA bucket (about one round of workgroups)
        self._chunk_tiles = {
            b: (chunk_m_tiles(b.config, n, cus) if b.transport == "sdma" else 0)
            for b in self.buckets
        }
        self.m_max = self.padded_m(m_max)
        for b in self.buckets:
            why = shape_problem(
                self.world_size, b.config.tile_m * b.config.cluster_m, n, k, b.config
            )
            if why is not None:
                raise ValueError(f"unsupported shape for {b!r}: {why}")
            if b.transport == "sdma":
                top = self.m_max if b.hi is None else min(self.m_max, b.hi)
                top = padded_m(top, b, self._chunk_tiles[b]) if top >= 1 else 0
                if top and chunks(top, b.config, self._chunk_tiles[b]) > MAX_CHUNKS:
                    raise ValueError(
                        f"{b!r}: {chunks(top, b.config, self._chunk_tiles[b])} chunks at "
                        f"m={top}, more than {MAX_CHUNKS}"
                    )
        self.layout: WindowLayout = window_layout(self.world_size, self.m_max, n)
        self._gemm = _Launch(launch_gemm_ar_gfx1250)
        used = {b.transport for b in self.buckets}
        self._done = {
            t: _Launch(build_done(self.world_size, t == "sdma"))
            for t in used
            if t != "split"
        }
        self._gather = (
            _Launch(build_gather(self.world_size, war_credit))
            if "split" in used
            else None
        )
        self._specs = {b: self._spec(b) for b in self.buckets}
        self.comm = comm
        try:
            self.mem = comm.alloc_mem(self.layout.total)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # the counters, flags and credits are read before they are first written
            from_gpu_ptr(self.mem.ptr, (self.layout.total,), torch.uint8).zero_()
            self._dc_ptr = 0
            if used & {"sdma", "split"}:
                reqs = CCODevCommRequirements()
                reqs.gda_connection_type = GDA_CONNECTION_NONE
                reqs.gda_signal_count = 0
                reqs.gda_counter_count = 0
                reqs.sdma_queue_count = SDMA_QUEUES
                self.dev_comm = comm.create_dev_comm(reqs)
                # a put on a queue that does not exist moves nothing (a cco build that
                # does not report the count cannot be checked here)
                have = getattr(self.dev_comm, "sdma_num_queue", None)
                if have is not None and have < SDMA_QUEUES:
                    raise RuntimeError(
                        f"the sdma transport needs {SDMA_QUEUES} SDMA queues per peer, the "
                        f"communicator has {have}: build mori with BUILD_CCO_SDMA=ON, set "
                        "MORI_ENABLE_SDMA=1, and make the first device communicator on "
                        "this communicator that asks for SDMA queues ask for at least "
                        "that many (build this op before A2aGemmGfx1250Op or "
                        "AgGemmGfx1250Op, which ask for one)"
                    )
                if self.dev_comm.lsa_size != self.world_size:
                    raise RuntimeError(
                        "the sdma transport needs every rank in one LSA domain (one "
                        f"node); lsa_size={self.dev_comm.lsa_size}, "
                        f"world_size={self.world_size}"
                    )
                self._dc_ptr = int(self.dev_comm.ptr)
                # the GEMM's copy-engine epilogue reads the address from here
                from_gpu_ptr(
                    self.win.local_ptr + self.layout.devcomm, (1,), torch.int64
                ).fill_(self._dc_ptr)
            self._recv = from_gpu_ptr(
                self.win.local_ptr + self.layout.recv,
                (self.world_size * self.m_max * n,),
                torch.bfloat16,
            )
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def _spec(self, b: Bucket) -> tuple:
        """The GEMM launch's compile-time arguments (``launch_gemm_ar_gfx1250``)."""
        cfg = b.config
        return (
            cfg.tile_m,
            cfg.tile_n,
            cfg.tile_k,
            cfg.m_warp,
            cfg.n_warp,
            0,  # out_is_f16: bf16 out
            cfg.num_buffers,
            cfg.cluster_m,
            cfg.cluster_n,
            True,  # is_mxscale
            SCALE_BLOCK_K,
            1,  # split_k
            False,  # a_preshuffle
            1,  # persistent_n_tiles
            False,  # fused_splitk
            False,  # bounded_m: M is a whole number of tiles
            False,  # a_scale_preshuffled
            self.world_size,
            self.n,  # cols_per_owner: the whole width goes to every rank
            _EPILOGUE[b.transport],
            1,  # a2a_order (the all-to-all's; unused)
            self.war_credit and b.transport != "split",  # split: its gather's credit
            0,  # a2a_skew
            0,  # a2a_own_front
            self._chunk_tiles[b],
            SDMA_QUEUES if b.transport == "sdma" else 1,
        )

    @staticmethod
    def window_bytes_for(
        world_size: int,
        *,
        n: int,
        m_max: int,
        buckets=None,
        transport: str | None = None,
        cus: int | None = None,
    ) -> int:
        """Window bytes the constructor allocates (``buckets`` and ``transport`` as the
        constructor's), for sizing the communicator's VMM. ``cus``: the device's compute
        units, which size an SDMA bucket's chunks (default: the current device's)."""
        bk = resolve_buckets(buckets, transport)
        sdma = [b for b in bk if b.transport == "sdma"]
        if sdma and cus is None:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            cus = props.multi_processor_count
        tiles = {b: chunk_m_tiles(b.config, n, cus) for b in sdma}
        return window_layout(world_size, padded_rows(m_max, bk, tiles), n).total

    def bucket(self, m: int) -> Bucket:
        """The bucket a call with ``m`` rows (padded or not) runs in."""
        return bucket_for(self.padded_m(m), self.buckets)

    def padded_m(self, m: int) -> int:
        """Rows a call with ``m`` logical rows runs with (its bucket's granule, and whole
        chunks for an SDMA bucket; ``layout.padded_rows``).

        Pad before quantising; the added rows give zero rows in every source's block of
        the result, which the caller slices off per source.
        """
        return padded_rows(m, self.buckets, self._chunk_tiles)

    def _check(self, a, a_scale, w, w_scale) -> int:
        if self._closed:
            raise RuntimeError("the op is closed")
        if a.dim() != 2 or a.shape[1] != self.k or a.dtype not in _FP8:
            raise ValueError(
                f"a must be [m, {self.k}] float8, got {tuple(a.shape)} {a.dtype}"
            )
        m = a.shape[0]
        if m > self.m_max:
            raise ValueError(f"m={m} exceeds m_max={self.m_max}")
        if m != self.padded_m(m):
            raise ValueError(f"m={m} must be padded: use padded_m() and pad_rows()")
        why = shape_problem(self.world_size, m, self.n, self.k, self.bucket(m).config)
        if why is not None:
            raise ValueError(why)
        kb = self.k // SCALE_BLOCK_K
        if tuple(a_scale.shape) != (m, kb) or a_scale.dtype not in _E8M0:
            raise ValueError(
                f"a_scale must be [{m}, {kb}] ue8m0, got {tuple(a_scale.shape)} {a_scale.dtype}"
            )
        if tuple(w.shape) != (self.n, self.k) or w.dtype not in _FP8:
            raise ValueError(
                f"w must be [{self.n}, {self.k}] float8, got {tuple(w.shape)} {w.dtype}"
            )
        rows = (self.n + 31) // 32 * 32
        if tuple(w_scale.shape) != (rows, kb) or w_scale.dtype not in _E8M0:
            raise ValueError(
                f"w_scale must be [{rows}, {kb}] ue8m0 through preshuffle_w_scale, got "
                f"{tuple(w_scale.shape)} {w_scale.dtype}"
            )
        for name, t in (("a", a), ("a_scale", a_scale), ("w", w), ("w_scale", w_scale)):
            if not t.is_contiguous() or not t.is_cuda:
                raise ValueError(f"{name} must be a contiguous GPU tensor")
        return m

    def __call__(self, a, a_scale, w, w_scale) -> torch.Tensor:
        m = self._check(a, a_scale, w, w_scale)
        b = self.bucket(m)
        spec = self._specs[b]
        lay = self.layout
        stream = fx.Stream(_raw_stream(self._device))
        self._gemm(
            spec,
            _ptr(a),
            _ptr(w),
            _ptr(a_scale),
            _ptr(w_scale),
            m,
            stream,
            self.n,
            self.k,
            self.k // SCALE_BLOCK_K,
            a.stride(0),
            self.win.handle,
            lay.recv,
            lay.ctrl,
            self.rank,
            *spec,
        )
        if b.transport == "split":
            rows = m * self.n * OUT_BYTES
            self._gather(
                (),
                self.win.handle,
                self.rank,
                lay.recv_slot(self.rank, m),
                rows,
                lay.ctrl,
                self._dc_ptr,
                stream,
            )
        else:
            self._done[b.transport](
                (), self.win.handle, self.rank, lay.ctrl, self._dc_ptr, stream
            )
        return self.output(m)

    def output(self, m: int) -> torch.Tensor:
        """The window's ``[W * m, n]`` result of the last call with ``m`` rows."""
        if self._recv is None:
            raise RuntimeError("the op is closed")
        return self._recv[: self.world_size * m * self.n].view(
            self.world_size * m, self.n
        )

    def pad_rows(self, x: torch.Tensor, m_pad: int) -> torch.Tensor:
        """``x`` zero-extended to ``m_pad`` rows, in a buffer reused across calls (pad
        before quantising; the view is overwritten by the next ``pad_rows``)."""
        if x.dim() != 2:
            raise ValueError(f"expected a 2-D [M, K] tensor, got {tuple(x.shape)}")
        m, k = x.shape
        if m_pad < m:
            raise ValueError(f"m_pad={m_pad} is smaller than the input's M={m}")
        buf = getattr(self, "_pad_in", None)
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

    def close(self) -> None:
        """Release the window and its memory. Idempotent; synchronise first if a call may
        still be in flight. A device communicator the op created is left to the
        communicator, which destroys it with itself (as ``mori.ops.gemm_ag`` does)."""
        if self._closed:
            return
        self._closed = True
        self._recv = None
        self._pad_in = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> GemmAgGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["GemmAgGfx1250Op", "OUT_BYTES"]
