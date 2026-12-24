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
"""Host op-layer of the gfx1250 decode GEMM + all-reduce. See ``README.md``."""

from __future__ import annotations

import flydsl.expr as fx
import torch

from mori.tensor_utils import from_gpu_ptr

from ._gemm_decode import launch_gemm_ar_decode_gfx1250
from .decode_layout import (
    DEFAULT_CONFIGS,
    SCALE_BLOCK_K,
    DecodeConfig,
    DecodeWindowLayout,
    config_for,
    decode_window_layout,
    used_configs,
)
from .op import _E8M0, _FP8, _Launch, _ptr, _raw_stream, device_arch


class GemmAllReduceDecodeGfx1250Op:
    """``out = all_reduce(a @ w.T)`` over the communicator's ranks at decode M, on
    gfx1250, in one kernel per call.

    One instance owns a cco window and serves one ``(n, k)`` weight shape and any
    ``m`` from 1 to ``m_max`` (no padding). Operands per rank, as for
    :class:`GemmAllReduceGfx1250Op` (one weight preparation serves both):

    ``a``        ``[m, k]`` float8 e4m3, row major (this rank's activation)
    ``a_scale``  ``[m, k/32]`` ue8m0 (uint8 or float8_e8m0fnu), row major
    ``w``        ``[n, k]`` float8 e4m3 through :func:`preshuffle_weight`
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through :func:`preshuffle_w_scale`

    A call returns ``[m, n]`` bf16, the sum of every rank's ``a @ w.T``, as a view of
    the window that the next call overwrites. Launches go to the current stream and
    a call can be captured in a graph. One instance must not be used concurrently.

    ``configs`` maps a bucket's largest M to its GEMM build (``DecodeConfig``); the
    default is ``DEFAULT_CONFIGS``. Only the buckets calls of up to ``m_max`` rows use
    (``used_configs``) must serve ``n`` and ``k``. ``poll_group`` forces how many of a thread's
    exchange lines it polls together, all peers at once, in every bucket (0: one peer
    after another); None takes each bucket's ``DecodeConfig.poll_group``.
    ``transport`` forces the exchange's format in every bucket (0 LL lines, 1 plain
    packs and a flag per sender, 2 LL lines in two rounds, 3 no exchange: each
    rank's own product, the GEMM alone); None takes each bucket's
    ``DecodeConfig.transport``.
    ``plain_counter`` forces plain (True) or volatile (False) accesses to the
    workgroups' flag counters in every bucket; None takes each bucket's
    ``DecodeConfig.plain_counter``. ``line_words`` forces the one-shot format's
    payload per 16-byte line (2 or 3 words); None takes ``DecodeConfig.line_words``.
    ``poll_sleep`` forces the back-off between poll rounds (s_sleep units); None
    takes ``DecodeConfig.poll_sleep``.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int = 256,
        configs: dict[int, DecodeConfig] | None = None,
        poll_group: int | None = None,
        transport: int | None = None,
        plain_counter: bool | None = None,
        line_words: int | None = None,
        poll_sleep: int | None = None,
    ):
        self._closed = True  # so a failed constructor leaves close() a no-op
        self.mem = self.win = self._out = None
        arch = device_arch()
        if arch and not arch.startswith("gfx1250"):
            raise RuntimeError(f"this op is built for gfx1250, the device is {arch}")
        self.configs = dict(configs or DEFAULT_CONFIGS)
        if poll_group is not None and poll_group < 0:
            raise ValueError(f"poll_group must be None or >= 0, got {poll_group}")
        self.poll_group = poll_group
        if transport not in (None, 0, 1, 2, 3):
            raise ValueError(
                f"transport must be None, 0 (LL), 1 (flag), 2 (two-stage) or 3 (the GEMM "
                f"alone), got {transport}"
            )
        # the buckets calls of up to m_max rows use: only they must serve n and k
        used = used_configs(m_max, self.configs)
        for bound, cfg in used.items():
            fmt = cfg.transport if transport is None else transport
            if fmt == 2 and cfg.tile_n % (4 * comm.nranks):
                raise ValueError(
                    f"bucket <= {bound}: the two-stage format needs tile_n a multiple of "
                    f"{4 * comm.nranks}, got {cfg.tile_n}"
                )
        self.transport = transport
        self.plain_counter = plain_counter
        if line_words not in (None, 2, 3):
            raise ValueError(f"line_words must be None, 2 or 3, got {line_words}")
        self.line_words = line_words
        if poll_sleep is not None and not 0 <= poll_sleep <= 127:
            raise ValueError(f"poll_sleep must be None or 0..127, got {poll_sleep}")
        self.poll_sleep = poll_sleep
        self.world_size, self.rank = comm.nranks, comm.rank
        self.n, self.k, self.m_max = n, k, m_max
        for bound, cfg in used.items():
            why = cfg.problem(n, k)
            if why is not None:
                raise ValueError(f"bucket <= {bound}: {why}")
        self.layout: DecodeWindowLayout = decode_window_layout(
            self.world_size, m_max, n, self.configs
        )
        if torch.cuda.is_available():
            cus = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            if self.layout.max_wg > cus:
                raise ValueError(
                    f"a call can launch {self.layout.max_wg} workgroups, more than the "
                    f"device's {cus} CUs; each waits for its peers' copies of its tile, "
                    "so the grid must be resident at once: use larger tiles"
                )
        self._gemm = _Launch(launch_gemm_ar_decode_gfx1250)
        # Everything a call's launch takes but its operands and M is fixed here: the
        # specialization of every row count (index m), the device, the window's part.
        specs = {bound: self._spec(cfg) for bound, cfg in used.items()}
        bounds = sorted(specs)
        self._spec_of_m = [None] + [
            specs[next(b for b in bounds if m <= b)] for m in range(1, m_max + 1)
        ]
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else 0
        self.comm = comm
        try:
            self.mem = comm.alloc_mem(self.layout.total)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # Counters and flags are read before they are first written: zero.
            from_gpu_ptr(self.mem.ptr, (self.layout.total,), torch.uint8).zero_()
            lay = self.layout
            self._window_args = (
                self.win.handle,
                lay.inbox,
                lay.region_bytes,
                lay.max_wg,
                lay.counters,
                lay.out,
                self.rank,
                lay.dflags,
            )
            # the result's view of the window, built once (a call slices it)
            self._out = from_gpu_ptr(
                self.win.local_ptr + lay.out, (self.m_max, self.n), torch.bfloat16
            )
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def config(self, m: int) -> DecodeConfig:
        """The GEMM build a call with ``m`` rows uses."""
        return config_for(m, self.configs)

    def _spec(self, cfg: DecodeConfig) -> tuple:
        """The launch's specialization for a bucket's build, the op's switches applied."""
        pick = lambda own, forced: own if forced is None else forced  # noqa: E731
        return cfg.spec + (
            self.world_size,
            pick(cfg.poll_group, self.poll_group),
            pick(cfg.transport, self.transport),
            bool(pick(cfg.plain_counter, self.plain_counter)),
            pick(cfg.line_words, self.line_words),
            pick(cfg.poll_sleep, self.poll_sleep),
        )

    def _check(self, a, a_scale, w, w_scale) -> int:
        if self._closed:
            raise RuntimeError("the op is closed")
        if a.dim() != 2 or a.shape[1] != self.k or a.dtype not in _FP8:
            raise ValueError(
                f"a must be [m, {self.k}] float8, got {tuple(a.shape)} {a.dtype}"
            )
        m = a.shape[0]
        if not 1 <= m <= self.m_max:
            raise ValueError(f"m={m} must be in 1..m_max={self.m_max}")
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
        spec = self._spec_of_m[m]
        self._gemm(
            spec,
            _ptr(a),
            _ptr(w),
            _ptr(a_scale),
            _ptr(w_scale),
            m,
            fx.Stream(_raw_stream(self._device)),
            self.n,
            self.k,
            a.stride(0),
            *self._window_args,
            *spec,
        )
        return self.output(m)

    def output(self, m: int) -> torch.Tensor:
        """The window's ``[m, n]`` result of the last call."""
        if self._out is None:
            raise RuntimeError("the op is closed")
        return self._out[:m]

    def close(self) -> None:
        """Release the window and its memory. Idempotent.

        Synchronise first if a call may still be in flight. The communicator
        stays the caller's.
        """
        if self._closed:
            return
        self._closed = True
        self._out = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> GemmAllReduceDecodeGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
