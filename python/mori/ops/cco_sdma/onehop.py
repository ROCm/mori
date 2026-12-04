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

"""Eager one-hop CCO SDMA all-gather into borrowed dense slots (see onehop.hpp)."""

from __future__ import annotations

import torch

from . import collectives as _collectives
from .layout import ONEHOP_CTRL_BYTES, PACK_BYTES, onehop_data_bytes

_KERNELS = ("init", "post", "self_copy", "wait", "release_credit")


class _CudaArray:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _as_uint8_view(ptr, nbytes, device):
    view = torch.as_tensor(_CudaArray(ptr, nbytes), device=device)
    if view.device != device or view.dtype != torch.uint8 or view.data_ptr() != ptr:
        raise RuntimeError("expected a zero-copy uint8 view of the data window")
    return view


class CcoSdmaOneHopAllGather:
    """Gather along dim 0 straight into one of two dense slots, with no copy-out.

    Construct collectively outside capture, with the requirements of
    ``CcoSdmaInbox``; ``agree`` votes the same way. The op owns an uncached
    control window, a cached data window, and a device communicator (so its
    signal counters are its own), never the host ``comm``. It may share ``comm``
    and ``stream`` with a ``CcoSdmaInbox``.

    The op is eager-only: all ranks enqueue matching gathers from one host
    submitter, with producers ordered before ``stream``. ``post_sdma`` returns a
    view of the slot that is complete in ``stream`` order. Enqueue
    ``release_credit`` after the last read of the view; peers may overwrite it two
    posts later. Do not use the view after release or keep it across ``close``.
    With ``record_streams=False`` the caller retains the input until the stream
    is done.
    """

    def __init__(
        self,
        comm,
        max_shard_bytes,
        *,
        stream,
        sdma_queue_count=2,
        agree=None,
        record_streams=True,
        cached=False,
    ):
        if agree is not None and not callable(agree):
            raise TypeError("agree must be callable or None")
        if type(cached) is not bool:
            raise TypeError("cached must be a bool")
        self.comm, self.stream = comm, stream
        self.capacity = max_shard_bytes
        self.buf_views = ()
        self._ctrl_mem = self.data_mem = self.ctrl_win = self.data_win = None
        self.dev_comm = None
        self._record_streams = record_streams
        self._closed = self._failed = self._pending = False
        self._release_stream = None
        self._host_epoch = 1  # Match device init; never replayed in a graph.
        step = _collectives.CcoSdmaInbox._step

        def preflight():
            if type(record_streams) is not bool:
                raise TypeError("record_streams must be a bool")
            from mori.cco import CCODevCommRequirements, GDA_CONNECTION_NONE

            self.rank, self.world_size = comm.rank, comm.nranks
            size = onehop_data_bytes(self.world_size, self.capacity)
            if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
                raise ValueError("invalid communicator rank")
            if type(sdma_queue_count) is not int or sdma_queue_count not in (1, 2, 4):
                raise ValueError("sdma_queue_count must be 1, 2, or 4")
            if getattr(
                getattr(stream, "device", None), "type", None
            ) != "cuda" or not hasattr(stream, "cuda_stream"):
                raise ValueError("stream must be a HIP stream")
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_context_count = reqs.gda_signal_count = reqs.gda_counter_count = 0
            reqs.sdma_queue_count = sdma_queue_count
            return size, reqs

        try:
            size, reqs = step(preflight, agree)

            def prepare():
                with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "create CcoSdmaOneHopAllGather outside graph capture"
                        )
                    module = _collectives._load_module(stream.device.index)
                    self._kernels = {
                        name: module.get_function(f"cco_sdma_onehop_{name}_kernel")
                        for name in _KERNELS
                    }
                    # Credits are polled across ranks; the slots are read locally.
                    self._ctrl_mem = comm.alloc_mem(ONEHOP_CTRL_BYTES, cached=False)
                    if not self._ctrl_mem.uncached:
                        raise RuntimeError(
                            "CcoSdmaOneHopAllGather requires uncached control VMM "
                            "(ROCm >= 7.14) for peer credit polling"
                        )
                    self._ctrl_uncached = True
                    self.data_mem = comm.alloc_mem(size, cached=cached)
                    self._data_ptr = self.data_mem.ptr
                    self.buf_views = tuple(
                        _as_uint8_view(
                            self._data_ptr + slot * (size // 2),
                            size // 2,
                            stream.device,
                        )
                        for slot in range(2)
                    )

            step(prepare, agree)
            with torch.cuda.device(stream.device):

                def register_ctrl():
                    self.ctrl_win = comm.register_window(
                        self._ctrl_mem.ptr, ONEHOP_CTRL_BYTES
                    )

                def register_data():
                    self.data_win = comm.register_window(self._data_ptr, size)

                def create_dev():
                    self.dev_comm = comm.create_dev_comm(reqs)

                step(register_ctrl, agree)
                step(register_data, agree)
                step(create_dev, agree)
                step(lambda: self._init(sdma_queue_count), agree)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    @property
    def ctrl_uncached(self) -> bool:
        return self._ctrl_uncached

    def _init(self, queues):
        dev = self.dev_comm
        if dev.lsa_size != self.world_size or dev.lsa_rank != self.rank:
            raise RuntimeError("CCO SDMA needs all ranks in one LSA team in rank order")
        if not dev.ptr or dev.sdma_num_queue != queues:
            raise RuntimeError(
                f"CCO SDMA needs {queues} queues per peer, got {dev.sdma_num_queue}; "
                "check BUILD_CCO_SDMA and MORI_ENABLE_SDMA=1"
            )
        self._ctrl_ptr, self._data_win_ptr = self.ctrl_win.handle, self.data_win.handle
        self._dev_ptr = dev.ptr
        with torch.cuda.stream(self.stream):
            ok = torch.empty(1, dtype=torch.int32, device=self.stream.device)
            self._launch(
                "init", 1, 1, self.stream, self._ctrl_ptr, self._dev_ptr, ok.data_ptr()
            )
            self.stream.synchronize()
            if not ok.item():
                raise RuntimeError("disconnected CCO SDMA peer pair")

    def _launch(self, name, blocks, threads, stream, *args):
        self._kernels[name].launch((blocks,), (threads,), 0, stream.cuda_stream, *args)

    def _check_open(self, stream=None):
        if self._closed or not self.comm.is_valid:
            raise RuntimeError("one-hop CCO SDMA all-gather is closed")
        if self._failed:
            raise RuntimeError("one-hop CCO SDMA all-gather is tainted")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("one-hop CCO SDMA all-gather is eager-only")
        target = self.stream if stream is None else stream
        with torch.cuda.stream(target):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("one-hop CCO SDMA all-gather is eager-only")

    def post_sdma(self, input, stream=None):
        """Enqueue a gather; return a borrowed view of all shards along dim 0."""
        self._check_open()
        if (
            stream is not None and stream != self.stream
        ) or torch.cuda.current_device() != self.stream.device.index:
            raise ValueError("use the configured stream and its current HIP device")
        if self._pending:
            raise RuntimeError("unreleased one-hop CCO SDMA gather")
        _collectives._check_tensor(input, self.stream.device)
        ranks, shard_bytes = self.world_size, input.nbytes
        if not 0 < shard_bytes <= self.capacity or shard_bytes % PACK_BYTES:
            raise ValueError(
                "expected a nonempty 16-byte-aligned shard within capacity"
            )
        src = input.data_ptr()
        if (
            src < self._data_ptr + 2 * ranks * self.capacity
            and self._data_ptr < src + shard_bytes
        ):
            raise ValueError("input must not alias the one-hop data window")
        slot = self._host_epoch & 1
        view = self.buf_views[slot][: ranks * shard_bytes]
        view = view.view(input.dtype).view(ranks * input.shape[0], *input.shape[1:])
        if self._record_streams:
            input.record_stream(self.stream)
        ctrl, data, dev = self._ctrl_ptr, self._data_win_ptr, self._dev_ptr
        post = (ctrl, data, dev, src, self.capacity, shard_bytes)
        copy = (ctrl, data, self.rank, ranks, src, self.capacity, shard_bytes)
        try:
            self._launch("post", 1, 64, self.stream, *post)
            # The device slot comes from wait_epoch, which only the wait advances.
            self._launch("self_copy", 16, 256, self.stream, *copy)
            self._launch("wait", 1, 64, self.stream, ctrl, dev)
        except BaseException:
            # A launch may have enqueued work before failing; the host and device
            # epochs can no longer be trusted to match.
            self._failed = True
            raise
        self._host_epoch += 1
        self._pending = True
        return view

    def release_credit(self, stream=None):
        """Enqueue the credit return, after the last read of the borrowed view.

        When releasing on another stream, the caller must order that stream
        after the gather and after every reader of the borrowed view.
        """
        self._check_open()
        stream = self.stream if stream is None else stream
        if (
            getattr(stream, "device", None) != self.stream.device
            or torch.cuda.current_device() != self.stream.device.index
        ):
            raise ValueError("release credit on the gather's current HIP device")
        if stream != self.stream:
            with torch.cuda.stream(stream):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("one-hop CCO SDMA all-gather is eager-only")
        if not self._pending:
            raise RuntimeError("no one-hop CCO SDMA gather to release")
        try:
            last = self._release_stream
            if last is not None and last != stream:
                # The device consume epoch is shared across release streams.
                stream.wait_stream(last)
            self._launch("release_credit", 1, 64, stream, self._ctrl_ptr, self._dev_ptr)
        except BaseException:
            self._failed = True
            raise
        self._release_stream = stream
        self._pending = False

    def close(self):
        """Local release; normal context exit has the same precondition.

        All ranks must drain work and stop reading borrowed views before any close.
        """
        if self._closed:
            return
        if self._pending and not self._failed:
            raise RuntimeError("unreleased one-hop CCO SDMA gather")
        self._closed = True
        names = ("dev_comm", "data_win", "ctrl_win", "data_mem", "_ctrl_mem")
        if any(getattr(self, name) is not None for name in names):
            first_error = None
            with torch.cuda.device(self.stream.device):
                for s in (self.stream, self._release_stream):
                    if s is not None:
                        try:
                            s.synchronize()
                        except BaseException:
                            self._failed = True
                            self._closed = False
                            raise
                self.buf_views = ()
                for name in names:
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
        self.buf_views = ()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        if exc[0] is not None:
            self._failed = True
        elif not self._failed:
            self.close()
