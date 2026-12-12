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

from .layout import per_rank_vmm, window_bytes


_COMPILED_HSACO: str | None = None
_LOADED_MODULES: dict[int, Any] = {}
_MODULE_LOCK = Lock()


def _is_capturing(stream):
    if torch.cuda.is_current_stream_capturing():
        return True
    with torch.cuda.device(stream.device), torch.cuda.stream(stream):
        return torch.cuda.is_current_stream_capturing()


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

    per_rank_vmm = staticmethod(per_rank_vmm)

    def __init__(
        self,
        comm,
        max_shard_bytes,
        *,
        stream,
        sdma_queue_count=2,
        agree=None,
        cached=False,
    ):
        if agree is not None and not callable(agree):
            raise TypeError("agree must be callable or None")
        self.comm, self.stream = comm, stream
        self.capacity = max_shard_bytes
        self.mem = self.win = self.dev_comm = None
        self._closed = self._tainted = False

        try:
            size, reqs = self._step(
                lambda: self._preflight(sdma_queue_count, cached), agree
            )
            self._step(lambda: self._prepare(size, cached), agree)
            with torch.cuda.device(stream.device):
                self._step(lambda: self._register(size), agree)
                self._step(lambda: self._create_dev(reqs), agree)
                self._step(lambda: self._init(sdma_queue_count), agree)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _preflight(self, sdma_queue_count, cached):
        comm, stream = self.comm, self.stream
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
        if stream.device.index != torch.cuda.current_device():
            raise ValueError("stream must be on the communicator's current HIP device")
        if type(cached) is not bool:
            raise ValueError("cached must be a bool")
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_context_count = reqs.gda_signal_count = reqs.gda_counter_count = 0
        reqs.sdma_queue_count = sdma_queue_count
        return size, reqs

    def _prepare(self, size, cached):
        # Include context entry in the voted local phase, before any native
        # collective. Native CCO calls run on the stream's device.
        stream = self.stream
        if _is_capturing(stream):
            raise RuntimeError("create CcoSdmaInbox outside graph capture")
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            self._module = _load_module(stream.device.index)
            self._kernels = {}
            self._get_kernel("init_kernel")
            self.mem = self.comm.alloc_mem(size, cached=cached)
            if not cached and not self.mem.uncached:
                raise RuntimeError(
                    "CcoSdmaInbox requires uncached VMM (ROCm >= 7.14) "
                    "when cached=False; pass cached=True only if the platform "
                    "supports coherent peer SDMA on cached mappings"
                )

    def _register(self, size):
        self.win = self.comm.register_window(self.mem.ptr, size)

    def _create_dev(self, reqs):
        self.dev_comm = self.comm.create_dev_comm(reqs)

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
        if (
            self._closed
            or not self.comm.is_valid
            or self.mem is None
            or not self.mem.is_valid
            or self.win is None
            or not self.win.is_valid
            or self.dev_comm is None
            or not self.dev_comm.is_valid
        ):
            raise RuntimeError("CCO SDMA inbox is closed")
        if self._tainted:
            raise RuntimeError("CCO SDMA inbox is tainted")

    def close(self):
        """Local release; normal context exit has the same precondition.

        All ranks must retire graphs, drain work, and rendezvous before any close.
        """
        if self._closed:
            return
        has_resources = (
            self.mem is not None or self.win is not None or self.dev_comm is not None
        )
        if has_resources and _is_capturing(self.stream):
            raise RuntimeError("close CcoSdmaInbox outside graph capture")
        self._closed = True
        if has_resources:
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
