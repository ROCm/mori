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
"""Host op-layer of the gfx1250 fused mxfp8 GEMM + all-reduce. See ``README.md``."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from mori.tensor_utils import from_gpu_ptr

from ._gemm import launch_gemm_ar_gfx1250
from .kernels_tail import build_tail
from .layout import (
    SCALE_BLOCK_K,
    GemmConfig,
    WindowLayout,
    shape_problem,
    window_layout,
)

#: Tail grid: blocks x threads. The blocks must all be resident at once.
DEFAULT_TAIL_BLOCKS = 256
DEFAULT_TAIL_THREADS = 256

#: gfx1250 reads OCP e4m3.
_FP8 = (torch.float8_e4m3fn,)
_E8M0 = tuple(
    [torch.uint8] + ([torch.float8_e8m0fnu] if hasattr(torch, "float8_e8m0fnu") else [])
)

#: torch's current stream of a device as a raw handle (what FlyDSL's ``Stream`` takes),
#: without the Python stream object ``torch.cuda.current_stream()`` builds on every
#: call; Triton gets its launch stream the same way. Both ops launch on it.
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None) or (
    lambda device: torch.cuda.current_stream(device).cuda_stream
)


def _ptr(t: torch.Tensor):
    """A tensor's device address as a launch argument."""
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def device_arch(device: int | None = None) -> str:
    """The gfx target of a GPU, e.g. ``gfx1250`` (empty without a GPU)."""
    if not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(
        torch.cuda.current_device() if device is None else device
    )
    return getattr(props, "gcnArchName", "").split(":", 1)[0]


def supports(
    world_size: int, m: int, n: int, k: int, config: GemmConfig | None = None
) -> bool:
    """Whether the op runs ``[m, k] x [n, k]`` over ``world_size`` ranks (shape only)."""
    return shape_problem(world_size, m, n, k, config) is None


class _Launch:
    """Compile a FlyDSL jit function once per specialization, then dispatch the
    compiled function directly (re-deriving the specialization on every call
    costs host time)."""

    def __init__(self, fn):
        self.fn = fn
        self.compiled: dict[tuple, object] = {}

    def __call__(self, key: tuple, *args):
        cf = self.compiled.get(key)
        if cf is not None:
            cf(*args)
            return
        # flyc.compile compiles and runs once, and returns the compiled function.
        try:
            self.compiled[key] = flyc.compile(self.fn, *args)
        except Exception:
            # A failed compile leaves its MLIR context entered; pop it so the
            # next attempt does not build inside it.
            from flydsl._mlir import ir

            try:
                while ir.Context.current is not None:
                    ir.Context.current.__exit__(None, None, None)
            except Exception:  # noqa: BLE001, S110
                pass
            raise


class GemmAllReduceGfx1250Op:
    """``out = all_reduce(a @ w.T)`` over the communicator's ranks, on gfx1250.

    One instance owns a cco window and serves one ``(n, k)`` weight shape and any
    ``m`` up to ``m_max`` (a multiple of :meth:`padded_m`'s granule). Operands per
    rank:

    ``a``        ``[m, k]`` float8 e4m3, row major (this rank's activation)
    ``a_scale``  ``[m, k/32]`` ue8m0 (uint8 or float8_e8m0fnu), row major
    ``w``        ``[n, k]`` float8 e4m3 through :func:`preshuffle_weight`
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through :func:`preshuffle_w_scale`

    A call returns ``[m, n]`` bf16, the sum of every rank's ``a @ w.T``. It is a
    view of the window and is overwritten by the next call; clone it to keep it.
    Launches go to the current stream, and a call can be captured in a graph.
    One instance must not be used concurrently.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        config: GemmConfig | None = None,
        tail_blocks: int = DEFAULT_TAIL_BLOCKS,
        tail_threads: int = DEFAULT_TAIL_THREADS,
    ):
        self._closed = True  # so a failed constructor leaves close() a no-op
        self.mem = self.win = self._out = None
        arch = device_arch()
        if arch and not arch.startswith("gfx1250"):
            raise RuntimeError(f"this op is built for gfx1250, the device is {arch}")
        self.config = config or GemmConfig()
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else 0
        self.world_size, self.rank = comm.nranks, comm.rank
        self.n, self.k = n, k
        self.m_max = self.padded_m(m_max)
        why = shape_problem(self.world_size, self.m_max, n, k, self.config)
        if why is not None:
            raise ValueError(f"unsupported shape: {why}")
        if tail_blocks < 1 or tail_blocks & (tail_blocks - 1):
            raise ValueError(f"tail_blocks must be a power of two, got {tail_blocks}")
        if torch.cuda.is_available():
            cus = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            if tail_blocks > cus:
                raise ValueError(
                    f"tail_blocks={tail_blocks} exceeds the device's {cus} CUs; the tail's "
                    "barrier needs every block resident at once"
                )
        self.tail_blocks, self.tail_threads = tail_blocks, tail_threads
        self.layout: WindowLayout = window_layout(self.world_size, self.m_max, n)
        # Every argument of the tail is a run-time value, so one compiled function
        # serves every call (key ``()``); calling the flyc.jit function itself would
        # re-derive its specialization on every call.
        self._tail = _Launch(
            build_tail(
                self.world_size,
                n,
                self.config.tile_m,
                self.config.tile_n,
                tail_blocks,
                tail_threads,
            )
        )
        self._gemm = _Launch(launch_gemm_ar_gfx1250)
        self._spec = (
            self.config.tile_m,
            self.config.tile_n,
            self.config.tile_k,
            self.config.m_warp,
            self.config.n_warp,
            0,  # out_is_f16: bf16 out
            self.config.num_buffers,
            self.config.cluster_m,
            self.config.cluster_n,
            True,  # is_mxscale
            SCALE_BLOCK_K,
            1,  # split_k
            False,  # a_preshuffle
            1,  # persistent_n_tiles
            False,  # fused_splitk
            False,  # bounded_m: M is a whole number of tiles
            False,  # a_scale_preshuffled
            self.world_size,
            n // self.world_size,
        )
        self.comm = comm
        try:
            self.mem = comm.alloc_mem(self.layout.total)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # The barrier state is read before it is first written: start at zero.
            from_gpu_ptr(self.mem.ptr, (self.layout.total,), torch.uint8).zero_()
            # the result's view of the window, built once (a call slices it)
            self._out = from_gpu_ptr(
                self.win.local_ptr + self.layout.out,
                (self.m_max, self.n),
                torch.bfloat16,
            )
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def padded_m(self, m: int) -> int:
        """Rows a call with ``m`` logical rows must be padded to.

        Pad before quantising (the added rows produce zero rows of the output,
        which the caller slices off).
        """
        g = self.config.tile_m * self.config.cluster_m
        return (m + g - 1) // g * g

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
        why = shape_problem(self.world_size, m, self.n, self.k, self.config)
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
        lay = self.layout
        stream = fx.Stream(_raw_stream(self._device))
        self._gemm(
            self._spec,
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
            lay.stage,
            lay.slot_bytes,
            self.rank,
            *self._spec,
        )
        self._launch_tail(m, stream)
        return self.output(m)

    def _launch_tail(self, m: int, stream) -> None:
        """A call's second launch: the barrier, the reduction of this rank's tiles,
        the all-gather into every rank's ``out``."""
        lay = self.layout
        self._tail(
            (),
            self.win.handle,
            self.rank,
            m,
            lay.stage,
            lay.slot_bytes,
            lay.out,
            lay.counters,
            lay.signals,
            stream,
        )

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

    def __enter__(self) -> GemmAllReduceGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
