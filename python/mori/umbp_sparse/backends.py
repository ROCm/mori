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
"""Sealed page sources for the eager HiSparse adapter."""

import math
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

import torch

from .refill import PAGE


class DramTier:
    """Keep sealed pages in worker memory and gather into private staging."""

    def __init__(self, pin_memory):
        self.pin_memory = pin_memory

    def seal(self, data):
        size = data.numel()
        snapshot = torch.empty(
            size + (-size % PAGE),
            device="cpu",
            dtype=torch.uint8,
            pin_memory=self.pin_memory,
        )
        snapshot[:size].copy_(data.flatten())
        snapshot[size:].zero_()
        return _DramSegment(snapshot.view(-1, PAGE), self.pin_memory)

    # Accept an unpadded device tensor directly, avoiding an intermediate CPU copy.
    seal_blocks = seal

    def bind_window(self, destination, history):
        from .mapped import DeviceWindow

        return DeviceWindow(destination, history)

    def close(self):
        pass


class _DramSegment:
    def __init__(self, data, pin_memory):
        self.data = data
        self.pin_memory = pin_memory
        self._mapping = None
        self._readers = {}

    def gather(self, rows, count, width):
        from .mapped import device_pointer, gather

        if self._mapping is None:
            self._mapping = device_pointer(self.data)
        stream = torch.cuda.current_stream(rows.device)
        ready = torch.cuda.Event()
        values = gather(self._mapping, rows, count, width, width)
        rows.record_stream(stream)
        ready.record(stream)
        # HIP doesn't track PyTorch's pinned allocator for raw pointer reads.
        # The last event in each stream covers every earlier read there.
        self._readers[stream] = ready

        def join():
            consumer = torch.cuda.current_stream(rows.device)
            consumer.wait_event(ready)
            values.record_stream(consumer)
            return values

        return join

    def submit(self, pages):
        batch = torch.empty(
            (len(pages), PAGE),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        indices = torch.tensor(pages, dtype=torch.long, device="cpu")
        torch.index_select(self.data, 0, indices, out=batch)
        return lambda: batch

    def close(self):
        for event in self._readers.values():
            event.synchronize()
        self._readers.clear()
        self.data = None


class FileTier:
    """One reader thread per coordinator. Each live layer owns a private, unlinked file."""

    def __init__(
        self,
        directory,
        device=None,
        *,
        native_io=None,
        via_cco=False,
        direct=False,
        timeout=5.0,
    ):
        self.directory = directory
        self.device = device
        self.read_gpu = None
        self.direct = direct
        self.reader = None
        self.timed_out = False
        self.timeout = timeout
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("storage timeout must be finite and positive")
        if native_io is not None:
            from mori.cpp import SparseFileReader

            if native_io not in ("posix", "io_uring", "linux_aio"):
                raise ValueError("storage reader must be posix, io_uring or linux_aio")
            with torch.cuda.device(device):
                driver = (
                    "linux_aio" if native_io == "linux_aio" else native_io == "io_uring"
                )
                self.reader = SparseFileReader(via_cco, driver)
        elif device is not None:
            self.direct = True
            from mori.cpp import umbp_hipfile_available, umbp_read_hipfile_pages

            if not umbp_hipfile_available():
                raise RuntimeError("hipFile runtime unavailable")
            self.read_gpu = umbp_read_hipfile_pages
            self.io_stream = torch.cuda.Stream(device=device)
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="umbp-refill"
        )

    def seal(self, data):
        if self.timed_out:
            raise OSError("storage worker timed out")
        # Ownership passes to the segment after the write completes.
        f = tempfile.TemporaryFile(dir=self.directory)  # noqa: SIM115
        try:
            if f.write(memoryview(data.numpy())) != data.numel():
                raise OSError("short KV segment write")
            f.flush()
            return _FileSegment(self, f, data.numel())
        except BaseException:
            f.close()
            raise

    def close(self):
        self.worker.shutdown(wait=not self.timed_out, cancel_futures=self.timed_out)
        self.reader = None


class _FileSegment:
    def __init__(self, tier, file, size):
        self.tier = tier
        self.file = file
        self.size = size
        self.direct_fd = None
        if tier.direct:
            self.direct_fd = os.open(
                f"/proc/self/fd/{file.fileno()}", os.O_RDONLY | os.O_DIRECT
            )

    def submit(self, pages):
        reader = self.tier.reader
        if self.tier.timed_out:
            raise OSError("storage worker timed out")
        if self.tier.read_gpu is None and reader is None:
            return self.tier.worker.submit(self._read, pages).result
        # A timed-out native call still owns its fd and scratch until it returns.
        fd = os.dup(self.file.fileno() if self.direct_fd is None else self.direct_fd)
        deadline = time.monotonic() + self.tier.timeout
        try:
            if reader is None:
                future = self.tier.worker.submit(self._read_gpu, pages, fd)
            else:
                future = self.tier.worker.submit(self._read_native, pages, fd, reader)
        except BaseException:
            os.close(fd)
            raise
        future.add_done_callback(lambda _: os.close(fd))

        def finish():
            try:
                return future.result(timeout=max(0, deadline - time.monotonic()))
            except FutureTimeoutError:
                self.tier.timed_out = True
                raise

        return finish

    def _read_native(self, pages, fd, reader):
        with torch.cuda.device(self.tier.device):
            size = len(pages) * PAGE
            backing = torch.empty(
                size + PAGE - 1, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            data = backing.narrow(0, -backing.data_ptr() % PAGE, size).view(-1, PAGE)
            reader.read(fd, self.size, pages, data.numpy())
            return data

    def _read(self, pages):
        data = torch.empty((len(pages), PAGE), dtype=torch.uint8, device="cpu")
        for i, page in enumerate(pages):
            self.file.seek(page * PAGE)
            if self.file.readinto(memoryview(data[i].numpy())) != PAGE:
                raise OSError(f"short KV page read at {page}")
        return data

    def _read_gpu(self, pages, fd):
        # Order allocator reuse before DMA without joining the default
        # stream, which may be running the engine's independent compute.
        with (
            torch.cuda.device(self.tier.device),
            torch.cuda.stream(self.tier.io_stream),
        ):
            # The external DMA engine requires a page-aligned destination.
            allocation = torch.empty(
                len(pages) * PAGE + PAGE - 1,
                dtype=torch.uint8,
                device=self.tier.device,
            )
            offset = -allocation.data_ptr() % PAGE
            data = allocation.narrow(0, offset, len(pages) * PAGE).view(-1, PAGE)
            self.tier.io_stream.synchronize()
            self.tier.read_gpu(fd, self.size, pages, data.data_ptr(), data.device.index)
            return data

    def close(self):
        if self.direct_fd is not None:
            os.close(self.direct_fd)
            self.direct_fd = None
        self.file.close()


class UmbpTier:
    """Use an existing UMBP client and its configured storage and routing policy."""

    def __init__(self, client):
        if not client.supports_ranged_io():
            raise ValueError("UMBP sparse refill requires ranged reads")
        self.client = client
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="umbp-ranges"
        )

    def seal(self, data):
        key = "sparse-kv/" + uuid.uuid4().hex
        if not self.client.put_from_ptr(key, data.data_ptr(), data.numel()):
            raise OSError("UMBP failed to publish sealed KV")
        return _ObjectSegment(self, key)

    def close(self):
        self.worker.shutdown(wait=True)


class _ObjectSegment:
    def __init__(self, tier, key):
        self.tier = tier
        self.key = key

    def submit(self, pages):
        return self.tier.worker.submit(self._read, pages).result

    def _read(self, pages):
        data = torch.empty((len(pages), PAGE), dtype=torch.uint8, device="cpu")
        ptrs = [data[i].data_ptr() for i in range(len(pages))]
        ok = self.tier.client.batch_get_ranges_into_ptr(
            [self.key], [ptrs], [[PAGE] * len(pages)], [[p * PAGE for p in pages]]
        )
        if list(ok) != [True]:
            raise OSError("UMBP sparse range read failed")
        return data

    def close(self):
        self.tier.client.batch_remove([self.key])


class CcoTier:
    """Rank-local CCO LSA window. Registration never rendezvous with serving peers."""

    def __init__(self, device):
        from mori.cco import Communicator
        from mori.ir.triton import cco

        from .cco import gather_pages

        self.device = device
        with torch.cuda.device(device):
            self.gather = gather_pages
            self.extern_libs = cco.get_extern_libs()
            self.comm = Communicator.init(1, 0, Communicator.get_unique_id())

    def seal(self, data):
        from mori.tensor_utils import from_gpu_ptr

        with torch.cuda.device(self.device):
            try:
                allocation = self.comm.alloc_mem(data.numel())
            except RuntimeError as exc:
                raise OSError("CCO could not allocate a sealed KV window") from exc
            window = None
            try:
                try:
                    window = self.comm.register_window(allocation.ptr, data.numel())
                except RuntimeError as exc:
                    raise OSError("CCO could not register the KV allocation") from exc
                view = from_gpu_ptr(
                    window.local_ptr, (data.numel() // PAGE, PAGE), torch.uint8
                )
                view.copy_(data.view(-1, PAGE))
                torch.cuda.current_stream().synchronize()
                return _WindowSegment(self, allocation, window)
            except BaseException:
                if window is not None:
                    window.close()
                allocation.close()
                raise

    def close(self):
        with torch.cuda.device(self.device):
            self.comm.destroy()


class _WindowSegment:
    def __init__(self, tier, allocation, window):
        self.tier = tier
        self.allocation = allocation
        self.window = window

    def submit(self, pages):
        if any(not 0 <= page < self.window.size // PAGE for page in pages):
            raise IndexError("page outside CCO window")
        with torch.cuda.device(self.tier.device):
            indices = torch.tensor(pages, device=self.tier.device, dtype=torch.int64)
            data = torch.empty(
                (len(pages), PAGE), device=self.tier.device, dtype=torch.uint8
            )
            self.tier.gather[(len(pages),)](
                self.window.handle,
                0,
                0,
                indices,
                data,
                PAGE,
                extern_libs=self.tier.extern_libs,
            )
            event = torch.cuda.Event()
            event.record()

        def finish():
            event.synchronize()
            return data

        return finish

    def close(self):
        with torch.cuda.device(self.tier.device):
            self.window.close()
            self.allocation.close()


def make_tier(config, device):
    options = dict(config)
    name = options.pop("backend")
    if name == "dram" and not options:
        return DramTier(torch.device(device).type == "cuda")
    if name in (
        "hipfile",
        "xio-native",
        "mflashkv",
        "xio",
        "cco",
        "cco-proxy",
        "spdk",
        "io_uring",
        "linux_aio",
        "posix",
    ):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            # Worker threads start with their own HIP current device.
            device = torch.device("cuda", torch.cuda.current_device())
    if name == "file" and set(options) == {"directory"}:
        return FileTier(options["directory"])
    if name in ("posix", "io_uring", "linux_aio", "cco-proxy"):
        directory = options.pop("directory")
        io = options.pop("io", "posix") if name == "cco-proxy" else name
        direct = options.pop("direct", io == "linux_aio")
        timeout = options.pop("timeout", 5.0)
        if options or not isinstance(direct, bool):
            raise ValueError(f"invalid {name} options")
        return FileTier(
            directory,
            device,
            native_io=io,
            via_cco=name == "cco-proxy",
            direct=direct,
            timeout=timeout,
        )
    if (
        name == "hipfile"
        and "directory" in options
        and options.keys() <= {"directory", "timeout"}
    ):
        return FileTier(**options, device=device)
    if name == "cco" and not options:
        return CcoTier(device)
    if name == "spdk":
        from mori.cpp import SparseSpdkStore

        from .spdk import SpdkTier

        return SpdkTier(SparseSpdkStore(**options), device)
    if name == "umbp" and not options:
        from mori.umbp import UMBPClient, UMBPConfig

        return UmbpTier(UMBPClient(UMBPConfig.from_environment()))
    if name in ("mflashkv", "xio"):
        from .mflash import MFlashTier

        return MFlashTier(name, device, **options)
    if name == "xio-native":
        from .xio import NativeXioTier

        return NativeXioTier(device, **options)
    raise ValueError(f"invalid sparse refill configuration for {name!r}")
