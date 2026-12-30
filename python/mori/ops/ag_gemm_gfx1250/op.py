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
"""Host op-layer of the gfx1250 all-gather + mxfp8 GEMM. See ``README.md``."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.tensor_utils import from_gpu_ptr

from ..gemm_ar_gfx1250._gemm import launch_gemm_ar_gfx1250
from ..gemm_ar_gfx1250.layout import SCALE_BLOCK_K
from ..gemm_ar_gfx1250.op import _E8M0, _FP8, _Launch, _ptr, _raw_stream, device_arch
from .kernels import build_arm, build_done, build_post, build_wait, check_armed
from .layout import (
    CTRL_DEVCOMM,
    SDMA_QUEUES,
    Bucket,
    WindowLayout,
    bands,
    bucket_for,
    call_run,
    padded_rows,
    resolve_buckets,
    row_pitch,
    shape_problem,
    window_layout,
)

#: The GEMM's epilogue: this rank's own rows by one TDM store a wave.
_EPILOGUE_OWN_ROWS = 4


def _addr(address: int):
    """A device address as a launch argument."""
    return flyc.from_c_void_p(fx.Uint8, address)


class AgGemmGfx1250Op:
    """The gfx950 op's all-gather + GEMM (``mori.ops.ag_gemm``) on gfx1250, mxfp8.

    Under sequence parallelism every rank passes its own ``m`` tokens' rows (``[m, k]``)
    and its own weight shard (``[n, k]``); every rank gets back ``[W*m, n]`` bf16, every
    rank's tokens times its shard, rows ``[s*m, (s+1)*m)`` from rank ``s``. One instance
    owns a cco window and serves one ``(n, k)`` shard and any ``m`` up to ``m_max``
    (padded, :meth:`padded_m`).

    ``a``        ``[m, k]`` float8 e4m3, row major: this rank's tokens
    ``a_scale``  ``[m, k/32]`` ue8m0 (uint8 or float8_e8m0fnu), row major (1x32 along K)
    ``w``        ``[n, k]`` float8 e4m3 through ``preshuffle_weight``: this rank's shard
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through ``preshuffle_w_scale``

    :meth:`local_rows` returns the window's views ``a`` and ``a_scale`` live in; a caller
    that quantises into them saves the copy a call otherwise makes. A call is three
    launches on the current stream (the copy-engine puts, the GEMM, a one-block closing
    barrier) and can be captured in a graph. The result is the op's buffer for ``m``
    (overwritten by the next call with the same ``m``; clone it to keep it), or ``out``:
    ``[W*m, n]`` bf16 with its rows :attr:`row_pitch` elements apart (``n``, or where
    ``n`` bf16 values are not a whole number of ``layout.ROW_ALIGN`` bytes, ``n`` rounded
    up to whole column tiles: a strided view, whose columns past ``n`` are never
    written). ``out`` must have that layout: ``out.stride() == (row_pitch, 1)``, e.g.
    ``torch.empty(W*m, row_pitch, dtype=torch.bfloat16, device=...)[:, :n]``. Every rank
    calls with the same ``m`` in the same order. One instance must not be used
    concurrently.

    ``buckets``: ``(layout.Bucket(largest m, GemmConfig, ...), ...)`` ascending, the last
    bound ``None``: the GEMM build, the bands and the launch's z-slices per bucket of rows
    a rank (default ``layout.default_buckets(n)``). :meth:`pad_rows` pads a rank's
    activation rows to :meth:`padded_m` before its quantisation.

    The op asks the communicator for a device communicator with ``layout.SDMA_QUEUES``
    copy-engine queues and refuses one with fewer: a put on a queue that does not exist
    moves nothing. The signal counters it waits on (one per source) are its own: they are
    in the signal pool of the device communicator the op creates, which only this op's
    puts signal, so other ops on the same communicator (on the same queue too) do not
    move them. The queues are the communicator's: the first device communicator that asks
    for queues fixes their count, so on a communicator shared with ``GemmAgGfx1250Op``'s
    ``sdma`` or ``split`` transport, which needs more, build that op first.
    """

    def __init__(self, comm, *, n: int, k: int, m_max: int, buckets=None):
        self._closed = True  # a failed constructor leaves close() a no-op
        self.mem = self.win = self.dev_comm = None
        self._out = None
        arch = device_arch()
        if arch and not arch.startswith("gfx1250"):
            raise RuntimeError(f"this op is built for gfx1250, the device is {arch}")
        self.buckets = resolve_buckets(buckets, n)
        self._device = torch.cuda.current_device()
        self.world_size, self.rank = comm.nranks, comm.rank
        self.n, self.k = n, k
        for b in self.buckets:
            cfg = b.config
            why = shape_problem(self.world_size, cfg.tile_m * cfg.cluster_m, n, k, cfg)
            if why is not None:
                raise ValueError(f"unsupported shape for {b!r}: {why}")
        self.m_max = self.padded_m(m_max)
        why = shape_problem(
            self.world_size, self.m_max, n, k, self.bucket(self.m_max).config
        )
        if why is not None:
            raise ValueError(f"unsupported m_max={m_max}: {why}")
        #: elements from one row of the result to the next (``layout.row_pitch``)
        self.row_pitch = row_pitch(n, self.buckets)
        self.layout: WindowLayout = window_layout(self.world_size, self.m_max, k)
        self._gemm = _Launch(launch_gemm_ar_gfx1250)
        self._done = _Launch(build_done(self.world_size))
        self._posts: dict[int, _Launch] = {}
        self._specs: dict[tuple, tuple] = {}
        self._pad_in = None
        self.comm = comm
        try:
            self.mem = comm.alloc_mem(self.layout.total)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # the counters and flags are read before they are first written
            from_gpu_ptr(self.mem.ptr, (self.layout.total,), torch.uint8).zero_()
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = SDMA_QUEUES
            self.dev_comm = comm.create_dev_comm(reqs)
            have = getattr(self.dev_comm, "sdma_num_queue", None)
            if have is not None and have < SDMA_QUEUES:
                raise RuntimeError(
                    f"the op needs {SDMA_QUEUES} SDMA queue per peer, the communicator "
                    f"has {have}: build mori with BUILD_CCO_SDMA=ON and set "
                    "MORI_ENABLE_SDMA=1"
                )
            if self.dev_comm.lsa_size != self.world_size:
                raise RuntimeError(
                    "the op needs every rank in one LSA domain (one node); "
                    f"lsa_size={self.dev_comm.lsa_size}, world_size={self.world_size}"
                )
            self._dc_ptr = int(self.dev_comm.ptr)
            ctrl = self.win.local_ptr + self.layout.ctrl
            from_gpu_ptr(ctrl + CTRL_DEVCOMM, (1,), torch.int64).fill_(self._dc_ptr)
            torch.cuda.synchronize()
            comm.barrier()
            # count this op's bands from where its counters stand (its own device
            # communicator's, zero when new), with nothing in flight anywhere
            _Launch(build_arm(self.world_size))(
                (),
                self.win.handle,
                self.rank,
                self.layout.ctrl,
                self._dc_ptr,
                fx.Stream(_raw_stream(self._device)),
            )
            torch.cuda.synchronize()
            # a communicator without the queue (an older mori has no sdma_num_queue to
            # check above): the arm stored a 0 address for it
            check_armed(
                self.win.local_ptr + self.layout.ctrl, self.world_size, self.rank
            )
            comm.barrier()
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def _spec(self, b: Bucket, run: int) -> tuple:
        """The GEMM launch's compile-time arguments (``launch_gemm_ar_gfx1250``): its
        A-side mode ``agg``, the bucket's bands, z-slices of ``run`` row tiles."""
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
            self.row_pitch,  # cols_per_owner: the output's row pitch
            _EPILOGUE_OWN_ROWS,
            1,  # a2a_order (unused)
            False,  # a2a_credit: the closing barrier's epoch instead
            0,  # a2a_skew
            0,  # a2a_own_front
            0,  # ag_chunk_m_tiles
            1,  # ag_queues
            0,  # a2ag: the all-to-all + GEMM's mode off
            b.band0,  # a2ag_band0, a2ag_band: the bands
            b.band,
            run,  # a2ag_run: the z-slices
            1,  # agg: the all-gather + GEMM's A side
            self.n % cfg.tile_n != 0,  # n_bound: the last column tile partial
        )

    @staticmethod
    def window_bytes_for(world_size: int, *, n: int, k: int, m_max: int, buckets=None):
        """Window bytes the constructor allocates (``buckets`` as the constructor's), for
        sizing the communicator's VMM."""
        m = padded_rows(m_max, resolve_buckets(buckets, n))
        return window_layout(world_size, m, k).total

    def bucket(self, m: int) -> Bucket:
        """The bucket a call with ``m`` rows a rank (padded or not) runs in."""
        return bucket_for(self.padded_m(m), self.buckets)

    def padded_m(self, m: int) -> int:
        """Rows a rank a call with ``m`` logical rows runs with (its bucket's granule,
        ``layout.padded_rows``). Pad the rows before quantising; the padding rows give
        zero rows of the result."""
        return padded_rows(m, self.buckets)

    def pad_rows(self, x: torch.Tensor, m_pad: int) -> torch.Tensor:
        """``x`` (``[m, k]``, any dtype) zero-extended to ``m_pad`` rows in a buffer the op
        reuses (the next ``pad_rows`` overwrites it): pad a rank's activation rows to
        :meth:`padded_m` before quantising them."""
        if x.dim() != 2:
            raise ValueError(f"expected a 2-D [m, k] tensor, got {tuple(x.shape)}")
        m = x.shape[0]
        if m_pad < m:
            raise ValueError(f"m_pad={m_pad} is smaller than the input's m={m}")
        buf = self._pad_in
        if (
            buf is None
            or buf.shape[0] < m_pad
            or buf.shape[1] != x.shape[1]
            or buf.dtype != x.dtype
            or buf.device != x.device
        ):
            buf = self._pad_in = torch.zeros(
                (m_pad, x.shape[1]), dtype=x.dtype, device=x.device
            )
        buf = buf[:m_pad]
        buf[:m].copy_(x)
        buf[m:].zero_()
        return buf

    def local_rows(self, m: int) -> tuple:
        """The window's ``[m, k]`` e4m3 and ``[m, k/32]`` uint8 views a call of ``m`` rows
        reads this rank's ``a`` and ``a_scale`` from (``m`` padded)."""
        if self.win is None:
            raise RuntimeError("the op is closed")
        lay = self.layout
        at, at_s = lay.rows(m, self.rank)
        a = from_gpu_ptr(self.win.local_ptr + at, (m, self.k), torch.float8_e4m3fn)
        s = from_gpu_ptr(self.win.local_ptr + at_s, (m, lay.ks), torch.uint8)
        return a, s

    def gathered(self, m: int) -> tuple:
        """The window's gathered ``[W*m, k]`` e4m3 and ``[W*m, k/32]`` uint8 of a call of
        ``m`` rows (the GEMM's operand; for tests and probes)."""
        if self.win is None:
            raise RuntimeError("the op is closed")
        lay, rows = self.layout, self.world_size * m
        a = from_gpu_ptr(self.win.local_ptr + lay.a(m), (rows, self.k), torch.uint8)
        s = from_gpu_ptr(self.win.local_ptr + lay.a_s(m), (rows, lay.ks), torch.uint8)
        return a, s

    def _check(self, a, a_scale, w, w_scale, out) -> int:
        if self._closed:
            raise RuntimeError("the op is closed")
        lay = self.layout
        if a.dim() != 2 or a.shape[1] != self.k or a.dtype not in _FP8:
            raise ValueError(
                f"a must be [m, {self.k}] float8, got {tuple(a.shape)} {a.dtype}"
            )
        m = a.shape[0]
        if m > self.m_max:
            raise ValueError(f"m={m} exceeds m_max={self.m_max}")
        if m != self.padded_m(m):
            raise ValueError(f"m={m} must be padded: use padded_m()")
        why = shape_problem(self.world_size, m, self.n, self.k, self.bucket(m).config)
        if why is not None:
            raise ValueError(why)
        if tuple(a_scale.shape) != (m, lay.ks) or a_scale.dtype not in _E8M0:
            raise ValueError(
                f"a_scale must be [{m}, {lay.ks}] ue8m0, got "
                f"{tuple(a_scale.shape)} {a_scale.dtype}"
            )
        kb = self.k // SCALE_BLOCK_K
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
        if out is not None and (
            tuple(out.shape) != (self.world_size * m, self.n)
            or out.dtype != torch.bfloat16
            or tuple(out.stride()) != (self.row_pitch, 1)
            or not out.is_cuda
        ):
            raise ValueError(
                f"out must be a [{self.world_size * m}, {self.n}] bfloat16 GPU tensor "
                f"with strides ({self.row_pitch}, 1) (rows row_pitch={self.row_pitch} "
                f"elements apart), got {tuple(out.shape)} {out.dtype} strides "
                f"{tuple(out.stride())}"
            )
        # the GEMM stores the result at its offset from this rank's window: on the op's
        # device, from a 16-byte aligned start
        if out is not None and (
            out.device.index != self._device or out.data_ptr() % 16
        ):
            raise ValueError(
                f"out must be on the op's device cuda:{self._device} with a 16-byte "
                f"aligned start, got {out.device} with its start "
                f"{out.data_ptr() % 16} bytes past a 16-byte boundary"
            )
        return m

    def _post(self, m: int, b: Bucket) -> _Launch:
        launch = self._posts.get(m)
        if launch is None:
            launch = self._posts[m] = _Launch(
                build_post(self.world_size, self.k, m, tuple(bands(m, b)))
            )
        return launch

    def _spec_for(self, m: int, b: Bucket) -> tuple:
        run = call_run(m, b)
        spec = self._specs.get((b, run))
        if spec is None:
            spec = self._specs[b, run] = self._spec(b, run)
        return spec

    def output(self, m: int) -> torch.Tensor:
        """The op's ``[W*m, n]`` result buffer for calls of ``m`` (padded) rows, its rows
        :attr:`row_pitch` elements apart: the first ``W*m`` rows of one ``[W*m_max,
        row_pitch]`` buffer, made on first use, which every call without ``out``
        overwrites (pass ``out`` to keep a result past the next call)."""
        if self._closed:
            raise RuntimeError("the op is closed")
        if not 1 <= m <= self.m_max:
            raise ValueError(f"m={m} must be in [1, m_max={self.m_max}]")
        if self._out is None:
            self._out = torch.empty(
                self.world_size * self.m_max,
                self.row_pitch,
                dtype=torch.bfloat16,
                device=torch.device("cuda", self._device),
            )
        return self._out[: self.world_size * m, : self.n]

    def __call__(self, a, a_scale, w, w_scale, out=None) -> torch.Tensor:
        m = self._check(a, a_scale, w, w_scale, out)
        b = self.bucket(m)
        spec = self._spec_for(m, b)
        lay = self.layout
        base = self.win.local_ptr
        mine, mine_s = self.local_rows(m)
        # this rank's rows where the copy engines and the GEMM read them, unless the
        # caller quantised there (this copy is part of the call)
        if a.data_ptr() != mine.data_ptr():
            mine.view(torch.uint8).copy_(a.view(torch.uint8))
        if a_scale.data_ptr() != mine_s.data_ptr():
            mine_s.copy_(a_scale.view(torch.uint8))
        c = self.output(m) if out is None else out
        stream = fx.Stream(_raw_stream(self._device))
        self._post(m, b)((), self.win.handle, self.rank, lay.oper, self._dc_ptr, stream)
        # the GEMM on the gathered [W*m, k]: its epilogue writes row r of the result at
        # stage_off + r * row_pitch elements of this rank's window, so stage_off is the
        # result's address less the window's
        self._gemm(
            spec,
            _addr(base + lay.a(m)),
            _ptr(w),
            _addr(base + lay.a_s(m)),
            _ptr(w_scale),
            self.world_size * m,
            stream,
            self.n,
            self.k,
            self.k // SCALE_BLOCK_K,
            self.k,
            self.win.handle,
            c.data_ptr() - base,
            lay.ctrl,
            self.rank,
            *spec,
        )
        self._done((), self.win.handle, self.rank, lay.ctrl, self._dc_ptr, stream)
        return c

    def self_test(self) -> None:
        """Check that the copy engines move this op's rows; raise if they do not. A
        collective: every rank calls it, with no call of the op in flight.

        A mori built without ``BUILD_CCO_SDMA`` or run without ``MORI_ENABLE_SDMA=1``
        refuses in the constructor; this checks the rest: every rank's rows and scales
        (the byte ``rank + 1``) posted as a call of the smallest ``m``, a wait for every
        source's bands in place of the GEMM, the closing barrier, then every source's
        rows and scales as it sent them."""
        if self._closed:
            raise RuntimeError("the op is closed")
        m = min(self.padded_m(1), self.m_max)
        b = self.bucket(m)
        ws, rank, lay = self.world_size, self.rank, self.layout
        a, s = self.gathered(m)
        a.fill_(0)
        s.fill_(0)
        a[rank * m : (rank + 1) * m].fill_(rank + 1)
        s[rank * m : (rank + 1) * m].fill_(rank + 1)
        torch.cuda.synchronize()
        self.comm.barrier()
        stream = fx.Stream(_raw_stream(self._device))
        nb = len(bands(m, b))
        self._post(m, b)((), self.win.handle, rank, lay.oper, self._dc_ptr, stream)
        _Launch(build_wait(ws))((), self.win.handle, rank, lay.ctrl, nb, stream)
        self._done((), self.win.handle, rank, lay.ctrl, self._dc_ptr, stream)
        torch.cuda.synchronize()
        bad = [
            src
            for src in range(ws)
            if not (
                bool((a[src * m : (src + 1) * m] == src + 1).all())
                and bool((s[src * m : (src + 1) * m] == src + 1).all())
            )
        ]
        self.comm.barrier()
        if bad:
            raise RuntimeError(
                f"rank {rank}: the rows of ranks {bad} did not arrive (the copy engines "
                "moved nothing: check BUILD_CCO_SDMA=ON and MORI_ENABLE_SDMA=1)"
            )

    def close(self) -> None:
        """Release the window and its memory. Idempotent; synchronise first if a call may
        still be in flight. A device communicator the op created is left to the
        communicator, which destroys it with itself (as the family's other ops do)."""
        if self._closed:
            return
        self._closed = True
        self._out = None
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> AgGemmGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["AgGemmGfx1250Op"]
