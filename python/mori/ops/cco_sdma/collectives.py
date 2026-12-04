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

"""CCO SDMA collectives sharing one device epoch and credit protocol per inbox."""

from __future__ import annotations

from threading import Lock
from typing import Any

import torch

from .layout import PACK_BYTES, RS_DTYPES, inbox_per_rank_vmm, window_bytes

_THREADS = 256
_RS_KERNELS = dict(zip(RS_DTYPES, ("bf16", "fp16", "fp32")))


_COMPILED_HSACO: str | None = None
_LOADED_MODULES: dict[int, Any] = {}
_MODULE_LOCK = Lock()


def _load_module(device_index: int):
    """Load a module for the caller's active HIP device."""
    global _COMPILED_HSACO
    from mori.jit.core import compile_genco
    from mori.jit.hip_driver import HipModule

    with _MODULE_LOCK:
        if _COMPILED_HSACO is None:
            _COMPILED_HSACO = compile_genco("cco_sdma_collectives")
        if device_index not in _LOADED_MODULES:
            _LOADED_MODULES[device_index] = HipModule(_COMPILED_HSACO)
        return _LOADED_MODULES[device_index]


def _check_tensor(tensor, device):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device != device
        or tensor.layout != torch.strided
        or tensor.ndim == 0
        or not tensor.is_contiguous()
        or tensor.is_conj()
        or tensor.is_neg()
        or tensor.data_ptr() % PACK_BYTES
    ):
        raise ValueError("expected a contiguous 16-byte-aligned HIP tensor")


class CcoSdmaInbox:
    """Own a symmetric window and its device communicator, not the host ``comm``.

    Construct collectively outside capture on 2–8 ranks in one LSA team. Use
    matching capacity, queue count, and cache setting on every rank. This needs
    BUILD_CCO_SDMA and MORI_ENABLE_SDMA=1; the actual queue count must match the
    request (the first SDMA user on a communicator fixes it). Use the default
    uncached mapping for coherent peer accesses unless the platform supports
    peer SDMA and credit polling through cached mappings.

    Use one host submitter and the configured stream for all ops sharing this
    inbox, with matching collective order, shape, and dtype across ranks. Order
    producers before that stream and consumers after it. Serialize graph replays
    in the same stream order as eager calls. Keep the inbox and captured tensors
    alive until graphs are retired. Do not concurrently submit other work to the
    same (peer, queue) SDMA queues from another stream.

    ``agree(local_ok)`` is an optional CPU collective vote after each setup step.
    It propagates failures that return from that step; it cannot recover peers
    already stuck inside a native collective. Without a vote, the caller must
    coordinate setup success across ranks before using the inbox.
    """

    per_rank_vmm = staticmethod(inbox_per_rank_vmm)

    def __init__(
        self,
        comm,
        max_shard_bytes,
        *,
        sdma_queue_count=2,
        agree=None,
        stream,
        cached=False,
    ):
        if agree is not None and not callable(agree):
            raise TypeError("agree must be callable or None")
        self.comm, self.stream = comm, stream
        self.capacity = max_shard_bytes
        self.mem = self.win = self.dev_comm = None
        self._closed = self._tainted = False

        def preflight():
            if not comm.is_valid:
                raise RuntimeError("CCO communicator is not valid")
            from mori.cco import CCODevCommRequirements, GDA_CONNECTION_NONE

            self.rank, self.world_size = comm.rank, comm.nranks
            size = window_bytes(self.world_size, self.capacity)
            if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
                raise ValueError("invalid communicator rank")
            if type(sdma_queue_count) is not int or sdma_queue_count not in (1, 2, 4):
                raise ValueError("sdma_queue_count must be 1, 2, or 4")
            if getattr(
                getattr(stream, "device", None), "type", None
            ) != "cuda" or not hasattr(stream, "cuda_stream"):
                raise ValueError("stream must be a HIP stream")
            if type(cached) is not bool:
                raise ValueError("cached must be a bool")
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_context_count = reqs.gda_signal_count = reqs.gda_counter_count = 0
            reqs.sdma_queue_count = sdma_queue_count
            return size, reqs

        try:
            size, reqs = self._step(preflight, agree)

            # Include context entry in the voted local phase, before any native
            # collective. Native CCO calls run on the stream's device.
            def prepare():
                with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("create CcoSdmaInbox outside graph capture")
                    self._module = _load_module(stream.device.index)
                    self._kernels = {}
                    self._get_kernel("init_kernel")
                    self.mem = comm.alloc_mem(size, cached=cached)
                    if not cached and not self.mem.uncached:
                        raise RuntimeError(
                            "CcoSdmaInbox requires uncached VMM (ROCm >= 7.14) "
                            "when cached=False; pass cached=True only if the platform "
                            "supports coherent peer SDMA on cached mappings"
                        )

            self._step(prepare, agree)
            with torch.cuda.device(stream.device):

                def register():
                    self.win = comm.register_window(self.mem.ptr, size)

                def create_dev():
                    self.dev_comm = comm.create_dev_comm(reqs)

                self._step(register, agree)
                self._step(create_dev, agree)
                self._step(lambda: self._init(sdma_queue_count), agree)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    @staticmethod
    def _step(fn, agree):
        if agree is None:
            return fn()
        try:
            result = fn()
        except Exception:
            agree(False)
            raise
        if not agree(True):
            raise RuntimeError("CCO SDMA setup failed on another rank")
        return result

    def _init(self, queues):
        dev = self.dev_comm
        if not dev.ptr:
            raise RuntimeError("CCO SDMA device communicator has a null pointer")
        if dev.lsa_size != self.world_size or dev.lsa_rank != self.rank:
            raise RuntimeError("CCO SDMA needs all ranks in one LSA team in rank order")
        if dev.sdma_num_queue == 0:
            raise RuntimeError(
                "CCO SDMA has no queues; check BUILD_CCO_SDMA and MORI_ENABLE_SDMA=1"
            )
        if dev.sdma_num_queue != queues:
            raise RuntimeError(
                f"CCO SDMA requested {queues} queues per peer, but the existing "
                f"DevComm has a fixed queue count of {dev.sdma_num_queue}"
            )
        self._uncached = bool(self.mem.uncached)
        self._sdma_queue_count = dev.sdma_num_queue
        self._win_ptr, self._dev_ptr = self.win.handle, dev.ptr
        with torch.cuda.stream(self.stream):
            ok = torch.empty(1, dtype=torch.int32, device=self.stream.device)
            self._launch("init_kernel", 1, 1, ok.data_ptr())
            self.stream.synchronize()
            if not ok.item():
                raise RuntimeError("disconnected CCO SDMA peer pair")

    @property
    def uncached(self) -> bool:
        return self._uncached

    @property
    def sdma_queue_count(self) -> int:
        return self._sdma_queue_count

    def _get_kernel(self, name):
        if name not in self._kernels:
            self._kernels[name] = self._module.get_function(f"cco_sdma_{name}")
        return self._kernels[name]

    def _launch(self, name, blocks, threads, *args):
        self._kernels[name].launch(
            (blocks,),
            (threads,),
            0,
            self.stream.cuda_stream,
            self._win_ptr,
            self._dev_ptr,
            *args,
        )

    def _check_open(self):
        if self._closed or not self.comm.is_valid:
            raise RuntimeError("CCO SDMA inbox is closed")
        if self._tainted:
            raise RuntimeError("CCO SDMA inbox is tainted")

    def close(self):
        """Local release; normal context exit has the same precondition.

        All ranks must retire graphs, drain work, and rendezvous before any close.
        """
        if self._closed:
            return
        self._closed = True
        if self.mem is not None or self.win is not None or self.dev_comm is not None:
            first_error = None
            with torch.cuda.device(self.stream.device):
                try:
                    self.stream.synchronize()
                except BaseException:
                    self._tainted = True
                    self._closed = False
                    raise
                for name in ("dev_comm", "win", "mem"):
                    resource = getattr(self, name)
                    if resource is not None:
                        setattr(self, name, None)
                        try:
                            resource.close()
                        except Exception as exc:
                            if first_error is None:
                                first_error = exc
            if first_error is not None:
                raise first_error

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        if exc[0] is not None:
            self._tainted = True
        elif not self._tainted:
            self.close()


class _Collective:
    def __init__(
        self,
        comm,
        max_shard_bytes=None,
        *,
        inbox=None,
        record_streams=True,
        stream=None,
        sdma_queue_count=None,
        agree=None,
        cached=None,
    ):
        if agree is not None and not callable(agree):
            raise TypeError("agree must be callable or None")
        if type(record_streams) is not bool:
            if inbox is None and agree is not None:
                agree(False)
            raise TypeError("record_streams must be a bool")
        self._owns_inbox = inbox is None
        if inbox is None:
            inbox = CcoSdmaInbox(
                comm,
                max_shard_bytes,
                sdma_queue_count=2 if sdma_queue_count is None else sdma_queue_count,
                agree=agree,
                stream=stream,
                cached=False if cached is None else cached,
            )
        else:
            if any(value is not None for value in (sdma_queue_count, cached, agree)):
                raise ValueError(
                    "sdma_queue_count, cached, and agree apply only without an inbox"
                )
            if (
                not isinstance(inbox, CcoSdmaInbox)
                or inbox.comm is not comm
                or (stream is not None and stream != inbox.stream)
                or (max_shard_bytes is not None and max_shard_bytes != inbox.capacity)
            ):
                raise ValueError(
                    "inbox must match the communicator, stream, and capacity"
                )
            inbox._check_open()
        self.inbox = inbox
        self._record_streams = record_streams
        self._closed = False

    def close(self):
        """Close this op, freeing its inbox only if the op created it."""
        if not self._closed:
            if self._owns_inbox:
                self.inbox.close()
            self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        if self._owns_inbox:
            self.inbox.__exit__(*exc)
            self._closed = self.inbox._closed
        else:
            self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("CCO SDMA collective is closed")
        self.inbox._check_open()

    def _check_stream(self, stream):
        self._check_open()
        expected = self.inbox.stream
        if (
            stream is not None and stream != expected
        ) or torch.cuda.current_device() != expected.device.index:
            raise ValueError("use the inbox stream and its current HIP device")
        if (
            torch.cuda.is_current_stream_capturing()
            and torch.cuda.current_stream() != expected
        ):
            with torch.cuda.stream(expected):
                if not torch.cuda.is_current_stream_capturing():
                    raise ValueError(
                        "fork the inbox stream into the current capture before launch"
                    )

    def _load_kernels(self, *names, agree=None):
        def load():
            with torch.cuda.device(self.inbox.stream.device):
                for name in names:
                    self.inbox._get_kernel(name)

        try:
            self.inbox._step(load, agree)
        except BaseException:
            if self._owns_inbox:
                try:
                    self.close()
                except Exception:
                    pass
            raise

    def _check_shard(self, shard_bytes):
        if not 0 < shard_bytes <= self.inbox.capacity or shard_bytes % PACK_BYTES:
            raise ValueError("expected nonempty 16-byte-aligned shards within capacity")

    def _enqueue(self, post, consume, output, input, shard_bytes, packs, consume_size):
        inbox = self.inbox
        src, dst = input.data_ptr(), output.data_ptr()
        blocks = min((packs + _THREADS - 1) // _THREADS, 2048)
        if self._record_streams:
            input.record_stream(inbox.stream)
            output.record_stream(inbox.stream)
        try:
            inbox._launch(post, 1, 64, src, inbox.capacity, shard_bytes)
            inbox._launch(
                consume, blocks, _THREADS, src, dst, inbox.capacity, consume_size
            )
        except BaseException:
            # A launch may have enqueued work before failing. Never reuse this
            # signal/credit timeline, including through another op sharing it.
            inbox._tainted = True
            raise


class CcoSdmaReduceScatter(_Collective):
    """Sum BF16/FP16/FP32 shards with FP32 accumulation, then scatter along dim 0.

    Pass an existing ``inbox`` to share its stream/epochs; other setup options
    apply only when this op constructs its own inbox. With ``record_streams=False``
    the caller is responsible for retaining both buffers until the stream is done.
    """

    def __init__(self, comm, max_shard_bytes=None, *, agree=None, **kwargs):
        super().__init__(comm, max_shard_bytes, agree=agree, **kwargs)
        self._load_kernels(
            "rs_post_and_wait_kernel",
            *(f"rs_reduce_and_release_{t}" for t in _RS_KERNELS.values()),
            agree=agree,
        )

    def reduce_scatter(self, output, input, stream=None):
        """Enqueue a reduction and scatter; output is ready in inbox stream order."""
        self._check_stream(stream)
        _check_tensor(input, self.inbox.stream.device)
        _check_tensor(output, self.inbox.stream.device)
        ranks = self.inbox.world_size
        if input.dtype not in _RS_KERNELS or input.shape[0] % ranks:
            raise ValueError("expected BF16/FP16/FP32 input with equal dim-0 shards")
        rows = input.shape[0] // ranks
        shard_bytes = input.nbytes // ranks
        self._check_shard(shard_bytes)
        if output.shape != (rows, *input.shape[1:]) or output.dtype != input.dtype:
            raise ValueError("output must match one input shard in shape and dtype")
        local = input.data_ptr() + self.inbox.rank * shard_bytes
        if 0 < abs(output.data_ptr() - local) < shard_bytes:
            raise ValueError("output must not partially overlap the local input shard")
        packs = shard_bytes // PACK_BYTES
        self._enqueue(
            "rs_post_and_wait_kernel",
            f"rs_reduce_and_release_{_RS_KERNELS[input.dtype]}",
            output,
            input,
            shard_bytes,
            packs,
            packs,
        )


class CcoSdmaAllGather(_Collective):
    """Gather along dim 0 via a peer inbox followed by a vectorized copy-out.

    Pass an existing ``inbox`` to share its stream/epochs; other setup options
    apply only when this op constructs its own inbox. With ``record_streams=False``
    the caller is responsible for retaining both buffers until the stream is done.
    """

    def __init__(self, comm, max_shard_bytes=None, *, agree=None, **kwargs):
        super().__init__(comm, max_shard_bytes, agree=agree, **kwargs)
        self._load_kernels(
            "ag_post_and_wait_kernel", "ag_copy_and_release_kernel", agree=agree
        )

    def all_gather(self, output, input, stream=None):
        """Enqueue a gather; output is ready in inbox stream order."""
        self._check_stream(stream)
        _check_tensor(input, self.inbox.stream.device)
        _check_tensor(output, self.inbox.stream.device)
        ranks = self.inbox.world_size
        shard_bytes = input.nbytes
        self._check_shard(shard_bytes)
        if (
            output.shape != (ranks * input.shape[0], *input.shape[1:])
            or output.dtype != input.dtype
        ):
            raise ValueError("output must match all input shards in shape and dtype")
        src, dst = input.data_ptr(), output.data_ptr()
        local = dst + self.inbox.rank * shard_bytes
        if src != local and src < dst + ranks * shard_bytes and dst < src + shard_bytes:
            raise ValueError("input may overlap output only as the exact local shard")
        self._enqueue(
            "ag_post_and_wait_kernel",
            "ag_copy_and_release_kernel",
            output,
            input,
            shard_bytes,
            ranks * (shard_bytes // PACK_BYTES),
            shard_bytes,
        )
