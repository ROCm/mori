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
"""Host op-layer of the gfx1250 all-to-all + mxfp8 GEMM. See ``README.md``."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.tensor_utils import from_gpu_ptr

from ..gemm_ar_gfx1250._gemm import launch_gemm_ar_gfx1250
from ..gemm_ar_gfx1250.layout import SCALE_BLOCK_K
from ..gemm_ar_gfx1250.op import _E8M0, _FP8, _Launch, _ptr, _raw_stream, device_arch
from .kernels import build_arm, build_done, build_post, check_armed
from .kernels_push import build_push
from .layout import (
    CTRL_DEVCOMM,
    CTRL_PUSH,
    K_STEP,
    SDMA_QUEUES,
    Bucket,
    WindowLayout,
    bands,
    bucket_for,
    padded_rows,
    resolve_buckets,
    shape_problem,
    split_rows,
    window_layout,
)

#: The GEMM's epilogue: this rank's own rows by one TDM store a wave.
_EPILOGUE_OWN_ROWS = 4


def _addr(address: int):
    """A device address as a launch argument."""
    return flyc.from_c_void_p(fx.Uint8, address)


class A2aGemmGfx1250Op:
    """The gfx950 op's all-to-all + GEMM (``mori.ops.a2a_gemm``) on gfx1250, mxfp8.

    Under Ulysses sequence parallelism every rank passes every token's rows (``W * m``)
    for its own head shard (``k / W`` columns) and the same weight; every rank gets back
    ``[m, n]`` bf16, its own ``m`` tokens over all of ``k`` times the weight. One instance
    owns a cco window and serves one ``(n, k)`` weight and any ``m`` up to ``m_max``
    (padded, :meth:`padded_m`).

    ``a``        ``[W * m, k / W]`` float8 e4m3, row major: rows ``[d*m, (d+1)*m)`` are
                 rank ``d``'s tokens
    ``a_scale``  ``[W * m, k / (32 W)]`` ue8m0 (uint8 or float8_e8m0fnu), row major (each
                 rank quantises its own shard, 1x32 along K)
    ``w``        ``[n, k]`` float8 e4m3 through ``preshuffle_weight``, the same on every rank
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through ``preshuffle_w_scale``

    :meth:`send_buffers` returns the window's views ``a`` and ``a_scale`` live in; a
    caller that quantises into them saves the copy a call otherwise makes. A call on the
    fused path is three launches on the current stream (the copy-engine puts, the GEMM, a
    one-block closing barrier), on the split path two (the CU push, the GEMM); either can
    be captured in a graph, and calls on the two paths follow each other in any order. The
    result is a view of the window that the next call overwrites; clone it to keep it.
    Every rank calls with the same ``m`` in the same order. One instance must not be used
    concurrently.

    ``buckets``: ``(layout.Bucket(largest M, GemmConfig, ...), ...)`` ascending, the last
    bound ``None``: the GEMM build, the path, the bands and the launch's z-slices per M
    bucket (default ``layout.DEFAULT_BUCKETS``).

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
        self.buckets = resolve_buckets(buckets)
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
        self.layout: WindowLayout = window_layout(
            self.world_size, self.m_max, n, k, split_rows(self.m_max, self.buckets)
        )
        self._gemm = _Launch(launch_gemm_ar_gfx1250)
        self._done = _Launch(build_done(self.world_size))
        self._posts: dict[int, _Launch] = {}
        self._pushes: dict[int, _Launch] = {}
        self._specs = {b: self._spec(b) for b in self.buckets}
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
            self._out = from_gpu_ptr(
                self.win.local_ptr + self.layout.out,
                (self.m_max * n,),
                torch.bfloat16,
            )
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def _spec(self, b: Bucket) -> tuple:
        """The GEMM launch's compile-time arguments (``launch_gemm_ar_gfx1250``): its
        A-side mode on the fused path, its plain mode on the split path."""
        cfg = b.config
        # the A-side mode's K-tile pairs a segment, bands and z-slices; the split path's
        # GEMM runs in its plain mode
        a2ag = (
            (0, 0, 0, 0)
            if b.path == "split"
            else (self.k // self.world_size // K_STEP, b.band0, b.band, b.run)
        )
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
            self.n,  # cols_per_owner: the output row
            _EPILOGUE_OWN_ROWS,
            1,  # a2a_order (unused)
            False,  # a2a_credit: the closing barrier's epoch instead
            0,  # a2a_skew
            0,  # a2a_own_front
            0,  # ag_chunk_m_tiles
            1,  # ag_queues
            *a2ag,
        )

    @staticmethod
    def window_bytes_for(
        world_size: int, *, n: int, k: int, m_max: int, buckets=None
    ) -> int:
        """Window bytes the constructor allocates (``buckets`` as the constructor's), for
        sizing the communicator's VMM."""
        bk = resolve_buckets(buckets)
        m = padded_rows(m_max, bk)
        return window_layout(world_size, m, n, k, split_rows(m, bk)).total

    def bucket(self, m: int) -> Bucket:
        """The bucket a call with ``m`` rows (padded or not) runs in."""
        return bucket_for(self.padded_m(m), self.buckets)

    def padded_m(self, m: int) -> int:
        """Tokens per rank a call with ``m`` logical tokens runs with (its bucket's
        granule, ``layout.padded_rows``). Pad each destination's rows before quantising;
        the padding rows give zero rows of the result."""
        return padded_rows(m, self.buckets)

    def send_buffers(self, m: int) -> tuple:
        """The window's ``[W * m, k / W]`` e4m3 and ``[W * m, k / (32 W)]`` uint8 views a
        call of ``m`` rows reads ``a`` and ``a_scale`` from (``m`` padded)."""
        if self.win is None:
            raise RuntimeError("the op is closed")
        lay = self.layout
        rows = self.world_size * m
        a = from_gpu_ptr(
            self.win.local_ptr + lay.send(m), (rows, lay.ks), torch.float8_e4m3fn
        )
        s = from_gpu_ptr(
            self.win.local_ptr + lay.send_s(m), (rows, lay.ss), torch.uint8
        )
        return a, s

    def _check(self, a, a_scale, w, w_scale) -> int:
        if self._closed:
            raise RuntimeError("the op is closed")
        ws, lay = self.world_size, self.layout
        if (
            a.dim() != 2
            or a.shape[1] != lay.ks
            or a.shape[0] % ws
            or a.dtype not in _FP8
        ):
            raise ValueError(
                f"a must be [{ws} * m, {lay.ks}] float8, got {tuple(a.shape)} {a.dtype}"
            )
        m = a.shape[0] // ws
        if m > self.m_max:
            raise ValueError(f"m={m} exceeds m_max={self.m_max}")
        if m != self.padded_m(m):
            raise ValueError(f"m={m} must be padded: use padded_m()")
        why = shape_problem(ws, m, self.n, self.k, self.bucket(m).config)
        if why is not None:
            raise ValueError(why)
        if tuple(a_scale.shape) != (ws * m, lay.ss) or a_scale.dtype not in _E8M0:
            raise ValueError(
                f"a_scale must be [{ws * m}, {lay.ss}] ue8m0, got "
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
        return m

    def _post(self, m: int, b: Bucket) -> _Launch:
        launch = self._posts.get(m)
        if launch is None:
            launch = self._posts[m] = _Launch(
                build_post(self.world_size, self.layout.ks, m, tuple(bands(m, b)))
            )
        return launch

    def _push(self, m: int) -> _Launch:
        launch = self._pushes.get(m)
        if launch is None:
            launch = self._pushes[m] = _Launch(
                build_push(self.world_size, self.layout.ks, m)
            )
        return launch

    def __call__(self, a, a_scale, w, w_scale) -> torch.Tensor:
        m = self._check(a, a_scale, w, w_scale)
        b = self.bucket(m)
        spec = self._specs[b]
        lay = self.layout
        base = self.win.local_ptr
        send, send_s = self.send_buffers(m)
        # the shards where the push or the copy engines and the GEMM read them, unless
        # the caller quantised there (this copy is part of the call)
        if a.data_ptr() != send.data_ptr():
            send.view(torch.uint8).copy_(a.view(torch.uint8))
        if a_scale.data_ptr() != send_s.data_ptr():
            send_s.copy_(a_scale.view(torch.uint8))
        stream = fx.Stream(_raw_stream(self._device))
        if b.path == "split":
            self._split(m, spec, w, w_scale, stream)
            return self.output(m)
        self._post(m, b)((), self.win.handle, self.rank, lay.oper, self._dc_ptr, stream)
        self._gemm(
            spec,
            _addr(base + lay.send(m)),
            _ptr(w),
            _addr(base + lay.send_s(m)),
            _ptr(w_scale),
            m,
            stream,
            self.n,
            self.k,
            self.k // SCALE_BLOCK_K,
            lay.ks,
            self.win.handle,
            lay.out,
            lay.ctrl,
            self.rank,
            *spec,
        )
        self._done((), self.win.handle, self.rank, lay.ctrl, self._dc_ptr, stream)
        return self.output(m)

    def _split(self, m: int, spec: tuple, w, w_scale, stream) -> None:
        """The split path: the push into every rank's ``A`` (the window's ``split``
        region), then the GEMM in its plain mode on ``A [m, k]`` and its scales; its
        own-rows epilogue writes ``[rank * m + r]`` from ``stage_off``, so ``stage_off``
        points ``rank * m`` rows before the output."""
        lay = self.layout
        base = self.win.local_ptr
        self._push(m)(
            (),
            self.win.handle,
            self.rank,
            lay.oper,
            lay.split,
            lay.split_s,
            lay.ctrl + CTRL_PUSH,
            stream,
        )
        self._gemm(
            spec,
            _addr(base + lay.split),
            _ptr(w),
            _addr(base + lay.split_s),
            _ptr(w_scale),
            m,
            stream,
            self.n,
            self.k,
            self.k // SCALE_BLOCK_K,
            self.k,
            self.win.handle,
            lay.out - self.rank * m * self.n * 2,
            lay.ctrl,
            self.rank,
            *spec,
        )

    def output(self, m: int) -> torch.Tensor:
        """The window's ``[m, n]`` result of the last call with ``m`` rows."""
        if self._out is None:
            raise RuntimeError("the op is closed")
        return self._out[: m * self.n].view(m, self.n)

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

    def __enter__(self) -> A2aGemmGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["A2aGemmGfx1250Op"]
