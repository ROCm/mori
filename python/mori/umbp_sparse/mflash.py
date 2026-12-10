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
"""Two-phase MFlashKV HIP reads over a provisioned, exclusive namespace range."""

import ctypes
import importlib
import math
import os
import struct
import time
from pathlib import Path

import torch

from .refill import PAGE

# An unsuccessful transport teardown leaves DMA ownership with the transport.
# Keep the descriptor storage and GPU allocation alive until process exit.
_quarantined = []


class MFlashTier:
    def __init__(
        self,
        name,
        device,
        *,
        block_count,
        provider=None,
        target=None,
        target_index=0,
        queue_id=None,
        first_block=None,
        capacity_pages=256,
        exchange_directory=None,
        hca=None,
        rd_atomic=None,
        connect_timeout=30,
        timeout=5.0,
    ):
        import mori_mflashkv_hip as bridge

        if rd_atomic is not None and (
            name != "mflashkv"
            or provider is not None
            or type(rd_atomic) is not int
            or not 1 <= rd_atomic <= 16
        ):
            raise ValueError(
                "rd_atomic requires a native RDMA link and an integer from 1 to 16"
            )
        if block_count <= 0 or capacity_pages <= 0:
            raise ValueError(
                "the granted block range and scratch capacity must be positive"
            )
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("MFlashKV completion timeout must be finite and positive")
        self.timeout = timeout
        self.bridge = bridge
        self.direct = name == "xio"
        self.device = torch.device(device)
        self.free = [(0, block_count)]
        self.active = None
        self.fault = False
        self.descriptors = None
        self.closed = False
        with torch.cuda.device(self.device):
            self.stream = torch.cuda.Stream()
            raw = torch.empty(
                capacity_pages * PAGE + PAGE - 1, dtype=torch.uint8, device=self.device
            )
            self.scratch = raw.narrow(
                0, -raw.data_ptr() % PAGE, capacity_pages * PAGE
            ).view(-1, PAGE)
            if provider is not None:
                # A trusted worker-side factory completes the remote handshake
                # and registers this allocation. Block IDs are link-relative.
                module, factory = provider.split(":")
                self.link = getattr(importlib.import_module(module), factory)(
                    self.scratch, block_count, name
                )
            elif (
                self.direct
                and target
                and queue_id
                and first_block is not None
                and first_block >= 0
            ):
                self.link = bridge.DirectLink()
                try:
                    self.link.open(
                        target,
                        target_index,
                        queue_id,
                        first_block,
                        block_count,
                        self.scratch.device.index,
                        self.scratch.data_ptr(),
                        self.scratch.numel(),
                    )
                except BaseException:
                    self.close()
                    raise
            elif (
                not self.direct
                and exchange_directory
                and hca
                and first_block is not None
                and first_block >= 0
            ):
                directory = Path(exchange_directory)
                ack = directory / "connected"
                if ack.exists():
                    raise ValueError(
                        "use a fresh endpoint exchange directory for this worker"
                    )
                self.link = bridge.RemoteLink()
                try:
                    peer = self.link.prepare(
                        hca,
                        (directory / "target.bin").read_bytes(),
                        first_block,
                        block_count,
                        self.scratch.device.index,
                        self.scratch.data_ptr(),
                        self.scratch.numel(),
                        1 if rd_atomic is None else rd_atomic,
                    )
                    # Publish the complete descriptor exactly once. The target
                    # creates 'connected' after its connect operation succeeds.
                    with (directory / "peer.tmp").open("xb") as f:
                        f.write(peer)
                    os.link(directory / "peer.tmp", directory / "peer.bin")
                    deadline = time.monotonic() + connect_timeout
                    while not ack.is_file():
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "target did not acknowledge the MFlashKV peer"
                            )
                        time.sleep(0.05)
                    self.link.activate()
                except BaseException:
                    self.close()
                    raise
            else:
                raise ValueError(
                    "supply a provisioned link provider or a dedicated local target and granted extent"
                )

    def _settle(self):
        if self.active is not None:
            self.active.finish()
        if self.fault or self.closed:
            raise OSError("MFlashKV link unavailable")

    def _transfer(self, pages, write=None):
        self._settle()
        with torch.cuda.device(self.device):
            self.stream.wait_stream(torch.cuda.current_stream())
        operation = _Transfer(self, pages, write)
        self.active = operation
        operation.start()
        return operation

    def seal(self, data):
        self._settle()
        size = data.numel() // PAGE
        for i, (first, count) in enumerate(self.free):
            if count >= size:
                break
        else:
            raise MemoryError("granted MFlashKV extent exhausted")
        self.free[i : i + 1] = [(first + size, count - size)] if count > size else []
        try:
            self._transfer(range(first, first + size), data.view(-1, PAGE)).finish()
        except BaseException:
            if not self.fault:
                self._release(first, size)
            raise
        return _Extent(self, first, size)

    def _release(self, first, count):
        if self.fault:
            return
        spans = sorted([*self.free, (first, count)])
        self.free = []
        for start, length in spans:
            if self.free and sum(self.free[-1]) == start:
                old, n = self.free[-1]
                self.free[-1] = (old, n + length)
            else:
                self.free.append((start, length))

    def close(self):
        if self.closed:
            return
        try:
            if self.active is not None and not self.fault:
                self.active.finish()
        finally:
            try:
                if self.fault and not self.stream.query():
                    raise TimeoutError(
                        "MFlashKV stream is still active; retaining registration"
                    )
                self.link.close()
            except BaseException:
                self.fault = True
                if self not in _quarantined:
                    _quarantined.append(self)
                raise
            self.descriptors = None
            self.active = None
            self.closed = True
            if self in _quarantined:
                _quarantined.remove(self)


class _Extent:
    def __init__(self, tier, first, size):
        self.tier = tier
        self.first = first
        self.size = size

    def submit(self, pages):
        if any(not 0 <= p < self.size for p in pages):
            raise ValueError("read exceeds sealed extent")
        return self.tier._transfer(tuple(self.first + p for p in pages)).finish

    def close(self):
        self.tier._release(self.first, self.size)


class _Descriptors:
    """Storage for one serialized link, kept alive through transport teardown."""

    def __init__(self, tier, request_bytes):
        capacity = tier.scratch.size(0)
        # Reserve one request-sized prefix for the uint32 count. This keeps
        # the following IoRequest array aligned and allows a single upload.
        self.items_offset = request_bytes
        self.host = torch.empty(
            (capacity + 1) * request_bytes,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=tier.device.type == "cuda",
        )
        # self.host owns the pinned allocation for the lifetime of this view.
        byte_array = (ctypes.c_ubyte * self.host.numel()).from_address(
            self.host.data_ptr()
        )
        self.host_bytes = memoryview(byte_array).cast("B")
        self.device = torch.empty_like(self.host, device=tier.device)
        self.status = torch.empty(
            (capacity, tier.bridge.status_bytes // 4),
            dtype=torch.int32,
            device=tier.device,
        )
        base = self.device.data_ptr()
        raw = tier.bridge.batch(
            tier.link.device_link,
            base + self.items_offset,
            base,
            capacity,
            self.status.data_ptr(),
        )
        self.batch = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(tier.device)

    def update(self, count, requests):
        end = self.items_offset + len(requests)
        struct.pack_into("=I", self.host_bytes, 0, count)
        self.host_bytes[self.items_offset : end] = requests
        self.device[:end].copy_(self.host[:end], non_blocking=True)
        self.status[:count].fill_(-1)


class _Transfer:
    def __init__(self, tier, pages, write):
        self.tier = tier
        self.pages = pages
        self.write = write
        self.offset = 0
        self.count = 0
        self.done = False
        self.output = None

    def _enqueue(self):
        t = self.tier
        remaining = len(self.pages) - self.offset
        self.count = min(t.scratch.size(0), remaining)
        batch_pages = self.pages[self.offset : self.offset + self.count]
        if self.write is not None:
            t.scratch[: self.count].copy_(
                self.write[self.offset : self.offset + self.count]
            )

        requests = t.bridge.requests(batch_pages, t.scratch.data_ptr(), t.link.lkey)
        if t.descriptors is None:
            t.descriptors = _Descriptors(t, len(requests) // self.count)
        t.descriptors.update(self.count, requests)
        if t.bridge.submit(
            t.direct,
            t.descriptors.batch.data_ptr(),
            t.stream.cuda_stream,
            self.write is not None,
        ):
            raise OSError("MFlashKV submit failed")

    def start(self):
        t = self.tier
        try:
            with torch.cuda.device(t.device), torch.cuda.stream(t.stream):
                if self.write is None:
                    self.output = torch.empty(
                        (len(self.pages), PAGE), dtype=torch.uint8, device=t.device
                    )
                if self.pages:
                    self._enqueue()
        except BaseException:
            t.fault = True
            raise

    def finish(self):
        if self.done:
            return self.output
        t = self.tier
        if t.fault:
            raise OSError("MFlashKV link quarantined")
        try:
            with torch.cuda.device(t.device), torch.cuda.stream(t.stream):
                while self.offset < len(self.pages):
                    status = t.descriptors.status[: self.count]
                    batch = t.descriptors.batch
                    if t.bridge.finish(
                        t.direct, batch.data_ptr(), t.stream.cuda_stream
                    ):
                        raise OSError("MFlashKV finish failed")
                    # The upstream RDMA drain can keep polling the NIC in a GPU
                    # kernel. Bound the host wait without freeing active descriptors.
                    deadline = time.monotonic() + t.timeout
                    while not t.stream.query():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("MFlashKV completion timed out")
                        time.sleep(0.00005)
                    if not (status[:, 0] == t.bridge.success).all().item():
                        raise OSError("MFlashKV page completion failed")
                    if self.output is not None:
                        self.output[self.offset : self.offset + self.count].copy_(
                            t.scratch[: self.count]
                        )
                    self.offset += self.count
                    if self.offset < len(self.pages):
                        self._enqueue()
                t.stream.synchronize()
        except BaseException:
            t.fault = True
            raise
        self.done = True
        t.active = None
        return self.output
