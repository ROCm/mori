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
"""Host op-layer of the gfx1250 fused mxfp8 GEMM + all-to-all. See ``README.md``."""

from __future__ import annotations

import torch

import flydsl.expr as fx

from mori.tensor_utils import from_gpu_ptr

from ..gemm_ar_gfx1250._gemm import launch_gemm_ar_gfx1250
from ..gemm_ar_gfx1250.layout import SCALE_BLOCK_K, GemmConfig
from ..gemm_ar_gfx1250.op import _E8M0, _FP8, _Launch, _ptr, _raw_stream, device_arch
from .kernels_done import build_done
from .layout import (
    DEFAULT_CONFIGS,
    OUT_BYTES,
    WindowLayout,
    config_for,
    granule,
    padded_m,
    resolve_own_front,
    shape_problem,
    window_layout,
)


class GemmA2AGfx1250Op:
    """The gfx950 op's GEMM + all-to-all (``mori.ops.gemm_a2a``) on gfx1250.

    Every rank passes its own ``a`` and the same weight ``w``; every rank gets back
    ``[W * m, n / W]`` bf16, source rank ``r`` at rows ``[r * m, (r + 1) * m)``: column
    block ``d`` of each rank's ``a @ w.T`` goes to rank ``d`` (a QKV projection under
    Ulysses sequence parallelism). One instance owns a cco window and serves one
    ``(n, k)`` weight shape and any ``m`` up to ``m_max`` (padded, :meth:`padded_m`).

    ``a``        ``[m, k]`` float8 e4m3, row major (this rank's rows)
    ``a_scale``  ``[m, k/32]`` ue8m0 (uint8 or float8_e8m0fnu), row major
    ``w``        ``[n, k]`` float8 e4m3 through ``preshuffle_weight``, the same on every rank
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through ``preshuffle_w_scale``

    A call is two launches on the current stream (the GEMM, whose epilogue stores every
    C tile into its destination's receive buffer, then a one-block completion barrier)
    and can be captured in a graph. The result is a view of the window and the next call
    overwrites it: whatever reads it must be ordered before this rank's next call (the
    same stream, or an event the next call's stream waits on); clone it to keep it
    longer. A peer writes into this rank's receive buffer only after this rank has started
    the call (the credit). One instance must not be used concurrently.

    ``configs``: ``((largest M, GemmConfig), ...)`` ascending, the last bound ``None``: the
    GEMM build per M bucket. ``war_credit=False`` drops the receive-buffer credit (only for
    the test that shows the credit is what keeps the race away). ``order`` 1 computes the
    peers' column tiles first and this rank's last, 0 the natural order. ``skew`` (with
    ``order=1``) shifts the launch column with the tile's M cluster so that workgroups
    launched together go to different ranks (``layout.column_tile``): 1 (the default, the
    fastest in our measurements) keeps this rank's own block last, 2 rotates the
    destination over every rank in every wave, 0 does not shift.
    ``persistent`` > 1 has each workgroup compute that many column tiles one after another
    (launch columns ``y, y + n_tiles / persistent, ...``), so one tile's stores drain while
    it computes the next; ``n / tile_n`` must divide by it. ``own_front`` = F > 0 (with
    ``skew`` 0 or 1) computes the first F of this rank's own column tiles first, so the
    first launch columns' workgroups end early and the clusters after them start out of
    step; the last launch columns stay this rank's own (``layout.column_tile``). The
    default (``None``) is ``layout.DEFAULT_OWN_FRONT`` (4), at most the column tiles per
    destination - 1, and 0 with ``skew=2`` or ``order=0`` (``layout.resolve_own_front``);
    0 turns it off.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        configs=None,
        war_credit: bool = True,
        order: int = 1,
        skew: int = 1,
        persistent: int = 1,
        own_front: int | None = None,
    ):
        self._closed = True  # a failed constructor leaves close() a no-op
        self.mem = self.win = self._recv = None
        arch = device_arch()
        if arch and not arch.startswith("gfx1250"):
            raise RuntimeError(f"this op is built for gfx1250, the device is {arch}")
        self.configs = tuple(configs or DEFAULT_CONFIGS)
        his = [hi for hi, _ in self.configs]
        if not self.configs or his[-1] is not None or any(h is None for h in his[:-1]):
            raise ValueError(
                "configs: ((largest M, GemmConfig), ...), the last bound None"
            )
        if any(a >= b for a, b in zip(his[:-1], his[1:-1])):
            raise ValueError("configs: the bucket bounds must ascend")
        if order not in (0, 1):
            raise ValueError(f"order must be 0 or 1, got {order}")
        if skew not in (0, 1, 2) or (skew and order != 1):
            raise ValueError(
                f"skew must be 0, 1 or 2 (1 and 2 with order=1), got {skew}"
            )
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else 0
        self.world_size, self.rank = comm.nranks, comm.rank
        self.n, self.k = n, k
        self.war_credit, self.order, self.skew = war_credit, order, skew
        if persistent < 1 or any((n // c.tile_n) % persistent for _, c in self.configs):
            raise ValueError(
                f"persistent must be >= 1 and divide every config's n / tile_n, "
                f"got {persistent}"
            )
        self.persistent = persistent
        tpd = min(n // self.world_size // c.tile_n for _, c in self.configs)
        self.own_front = resolve_own_front(
            own_front, tiles_per_dest=tpd, order=order, skew=skew
        )
        self.m_max = self.padded_m(m_max)
        for _, cfg in self.configs:
            why = shape_problem(self.world_size, granule(cfg), n, k, cfg)
            if why is not None:
                raise ValueError(f"unsupported shape for {cfg!r}: {why}")
        self.layout: WindowLayout = window_layout(self.world_size, self.m_max, n)
        self._gemm = _Launch(launch_gemm_ar_gfx1250)
        self._done = _Launch(build_done(self.world_size))
        self._specs = {cfg: self._spec(cfg) for _, cfg in self.configs}
        self.comm = comm
        try:
            self.mem = comm.alloc_mem(self.layout.total)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # the counters, flags and credits are read before they are first written
            from_gpu_ptr(self.mem.ptr, (self.layout.total,), torch.uint8).zero_()
            self._recv = from_gpu_ptr(
                self.win.local_ptr + self.layout.recv,
                (self.m_max * n,),
                torch.bfloat16,
            )
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def _spec(self, cfg: GemmConfig) -> tuple:
        """The GEMM launch's compile-time arguments (``launch_gemm_ar_gfx1250``)."""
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
            self.persistent,  # persistent_n_tiles
            False,  # fused_splitk
            False,  # bounded_m: M is a whole number of tiles
            False,  # a_scale_preshuffled
            self.world_size,
            self.n // self.world_size,
            1,  # epilogue: the all-to-all's
            self.order,
            self.war_credit,
            self.skew,
            self.own_front,
        )

    @staticmethod
    def window_bytes_for(world_size: int, *, n: int, m_max: int, configs=None) -> int:
        """Window bytes the constructor allocates, for sizing the communicator's VMM."""
        return window_layout(
            world_size, padded_m(m_max, tuple(configs or DEFAULT_CONFIGS)), n
        ).total

    def padded_m(self, m: int) -> int:
        """Rows a call with ``m`` logical rows runs with (its bucket's granule).

        Pad before quantising; the added rows give zero rows in every source's block of
        the result, which the caller slices off per source.
        """
        return padded_m(m, self.configs)

    def config(self, m: int) -> GemmConfig:
        """The GEMM build a call with ``m`` rows (padded or not) uses."""
        return config_for(self.padded_m(m), self.configs)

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
        why = shape_problem(self.world_size, m, self.n, self.k, self.config(m))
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
        spec = self._specs[self.config(m)]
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
        self._done((), self.win.handle, self.rank, lay.ctrl, stream)
        return self.output(m)

    def output(self, m: int) -> torch.Tensor:
        """The window's ``[W * m, n / W]`` result of the last call with ``m`` rows."""
        if self._recv is None:
            raise RuntimeError("the op is closed")
        s = self.n // self.world_size
        return self._recv[: self.world_size * m * s].view(self.world_size * m, s)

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
        still be in flight. The communicator stays the caller's."""
        if self._closed:
            return
        self._closed = True
        self._recv = None
        self._pad_in = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> GemmA2AGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["GemmA2AGfx1250Op", "OUT_BYTES"]
