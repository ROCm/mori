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
# SPDX-License-Identifier: MIT
"""io_uring over one private O_DIRECT file per rank. No Python during graph replay."""

import ctypes as C
import fcntl
import os
import tempfile

import torch
import triton
import triton.language as tl

from .mapped import device_pointer


@triton.jit
def _move(ids, count, address, tensor, pitch, fault, WRITE: tl.constexpr):
    if tl.load(fault) != 0:
        return
    host = address.to(tl.pointer_type(tl.int32))
    gpu = tensor.to(tl.pointer_type(tl.int32))
    x = tl.arange(0, 1024)
    for i in range(tl.program_id(0), tl.load(count), tl.num_programs(0)):
        block = tl.load(ids + i).to(tl.int64)
        p = host + i.to(tl.int64) * 1024 + x
        if WRITE:
            tl.store(p, tl.load(gpu + block // 4 * pitch + block % 4 * 1024 + x))
        else:
            tl.store(gpu + block * 1024 + x, tl.load(p))


def _library(path):
    lib = C.CDLL(path)
    lib.mori_uring_create.argtypes = [C.c_int] * 4 + [C.c_void_p] * 3
    lib.mori_uring_create.restype = C.c_void_p
    lib.mori_uring_destroy.argtypes = [C.c_void_p]
    lib.mori_uring_destroy.restype = None
    lib.mori_uring_step.argtypes = [C.c_void_p]
    lib.mori_uring_step.restype = None
    return lib


def async_enabled():
    mode = os.environ.get("MORI_UMBP_SSD_PREFETCH", "1")
    if mode not in ("0", "1"):
        raise ValueError("MORI_UMBP_SSD_PREFETCH must be 0 or 1")
    return mode == "1"


def _private_file(directory, size):
    file = tempfile.TemporaryFile(
        dir=directory, buffering=0
    )  # noqa: SIM115 - queue owns file
    try:
        fd = file.fileno()
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_DIRECT)
        if not (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT):
            raise OSError("direct I/O unavailable")
        os.posix_fallocate(fd, 0, size)
        return file
    except BaseException:
        file.close()
        raise


def _prefetch_library(path):
    lib = C.CDLL(path)
    ptr, num = C.c_void_p, C.c_int
    lib.mori_prefetch_abi.restype = num
    if lib.mori_prefetch_abi() != 1:
        raise RuntimeError("incompatible MoRI prefetch library")
    lib.mori_prefetch_create.argtypes = [num] * 5 + [ptr] * 2
    lib.mori_prefetch_create.restype = ptr
    for method, args in (
        (lib.mori_prefetch_prepare, [ptr, ptr, num, ptr]),
        (lib.mori_prefetch_post, [ptr, ptr, num, num, ptr, ptr, ptr, ptr]),
        (lib.mori_prefetch_join, [ptr, ptr, num, num, ptr]),
        (lib.mori_prefetch_routed, [ptr]),
    ):
        method.argtypes = args
        method.restype = num
    lib.mori_prefetch_destroy.argtypes = [ptr]
    lib.mori_prefetch_destroy.restype = None
    return lib


class _Flight:
    """One descriptor, one pinned stage and disjoint device indices per flight."""

    def __init__(self, device, limit, index):
        self.index, self.device = index, device
        self.counts = torch.zeros(2, dtype=torch.int32, device=device)
        self.planned = torch.empty(limit // 4, device=device, dtype=torch.int32)
        self.reads, self.writes, self.dest = torch.empty(
            (3, limit), device=device, dtype=torch.int32
        ).unbind()
        raw = torch.empty(4096 * limit + 4095, dtype=torch.uint8, pin_memory=True)
        self.data = raw.narrow(0, -raw.data_ptr() % 4096, 4096 * limit)
        self.addr = device_pointer(self.data)
        self.grid = (min(512, limit),)

    def _launch(self, method, *args):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if not self.ctx or method(self.ctx, stream, self.index, *args):
            raise OSError("SSD prefetch kernel launch failed")

    def submit(self, row, source, error):
        # Check ownership before overwriting pinned bytes, even after a timeout.
        self._launch(self.lib.mori_prefetch_prepare, error.data_ptr())
        _move[self.grid](
            self.writes,
            self.counts[1:],
            self.addr,
            source,
            source.stride(0) // 4,
            error,
            True,
        )
        self._launch(
            self.lib.mori_prefetch_post,
            row,
            self.counts.data_ptr(),
            self.reads.data_ptr(),
            self.writes.data_ptr(),
            error.data_ptr(),
        )

    def acquire(self, row, out, error):
        self._launch(self.lib.mori_prefetch_join, row, error.data_ptr())
        _move[self.grid](self.dest, self.counts, self.addr, out, 0, error, False)


class PrefetchQueue:
    """One private worker file, two graph flights and eight rolling QD64 rings."""

    def __init__(self, device, pages, rank, layers, limit):
        directory = os.environ.get("MORI_UMBP_SSD_DIR", "")
        path = os.environ.get("MORI_UMBP_URING_LIBRARY", "")
        if not os.path.isabs(directory) or not os.path.isabs(path):
            raise ValueError(
                "set absolute MORI_UMBP_SSD_DIR and MORI_UMBP_URING_LIBRARY"
            )
        policy = os.environ.get("MORI_UMBP_URING_ROUTE", "auto")
        routes = {"auto": 0, "raid0": 1, "round_robin": 2}
        if policy not in routes:
            raise ValueError("unknown io_uring routing policy")
        self.device = device
        self.lib = _prefetch_library(path)
        self.flights = [_Flight(device, limit, i) for i in range(2)]
        self.file = _private_file(directory, pages * len(layers) * 16384)
        self.ctx = None
        try:
            self.ctx = self.lib.mori_prefetch_create(
                self.file.fileno(),
                4 * pages,
                len(layers),
                limit,
                routes[policy],
                *(flight.data.data_ptr() for flight in self.flights),
            )
            if not self.ctx:
                raise OSError("cannot provision 8 io_uring rings, staging or routing")
            self.routed = bool(self.lib.mori_prefetch_routed(self.ctx))
            for flight in self.flights:
                flight.lib, flight.ctx = self.lib, self.ctx
            import logging

            logging.getLogger(__name__).info(
                "SSD rank %d uses two flights, 8 x QD64, routing=%s",
                rank,
                "raid0" if self.routed else "round_robin",
            )
        except BaseException:
            self.close()
            raise

    def native_storage(self):
        """Service admission only. Never infer queue storage from logical KV."""
        report = getattr(self.lib, "mori_prefetch_storage", None)
        if not self.ctx or report is None:
            raise RuntimeError(
                "rebuild the MoRI prefetch library for service accounting"
            )
        word = C.c_uint64
        report.argtypes = [C.c_void_p, C.POINTER(word), C.POINTER(word)]
        report.restype = C.c_int
        host, device = word(), word()
        if (
            report(self.ctx, C.byref(host), C.byref(device))
            or not host.value
            or not device.value
        ):
            raise RuntimeError("missing SSD native allocation receipt")
        return host.value, device.value

    def close(self):
        if self.ctx:
            torch.cuda.synchronize(self.device)
            self.lib.mori_prefetch_destroy(self.ctx)
            self.ctx = None
            for flight in self.flights:
                flight.ctx = None
        self.file.close()


class FileQueue:
    def __init__(self, device, pages, rank, layers, limit):
        from mori.jit.hip_driver import _get_hip_lib

        directory = os.environ.get("MORI_UMBP_SSD_DIR", "")
        path = os.environ.get("MORI_UMBP_URING_LIBRARY", "")
        if not os.path.isabs(directory) or not os.path.isabs(path):
            raise ValueError(
                "set absolute MORI_UMBP_SSD_DIR and MORI_UMBP_URING_LIBRARY"
            )
        self.lib = _library(path)
        self.launch = _get_hip_lib().hipLaunchHostFunc
        self.launch.argtypes = [C.c_void_p] * 3
        self.launch.restype = C.c_int
        self.device, self.limit = device, limit
        self.meta = torch.zeros(4 + 2 * limit, dtype=torch.int32, device=device)
        self.counts = self.meta[:2]
        self.reads, self.writes = self.meta[4:].chunk(2)
        self.host = torch.empty_like(self.meta, device="cpu", pin_memory=True)
        self.status = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.completed = torch.zeros(1, dtype=torch.int32, device=device)
        raw = torch.empty(4096 * limit + 4095, dtype=torch.uint8, pin_memory=True)
        self.data = raw.narrow(0, -raw.data_ptr() % 4096, 4096 * limit)
        self.addr = device_pointer(self.data)
        self.file = _private_file(directory, pages * len(layers) * 16384)
        try:
            fd = self.file.fileno()
            self.ctx = self.lib.mori_uring_create(
                fd,
                pages * 4,
                len(layers),
                limit,
                self.host.data_ptr(),
                self.data.data_ptr(),
                self.status.data_ptr(),
            )
            if not self.ctx:
                raise OSError("io_uring initialization failed")
        except BaseException:
            self.file.close()
            raise

    def transfer(self, start, source, dest, out, error):
        grid = (min(self.limit, 512),)
        _move[grid](
            self.writes,
            self.counts[1:],
            self.addr,
            source,
            source.stride(0) // 4,
            error,
            True,
        )
        self.meta[2:3].copy_(error.view(1))
        self.meta[3:4].fill_(start)
        self.host.copy_(self.meta, non_blocking=True)
        if self.launch(
            torch.cuda.current_stream().cuda_stream, self.lib.mori_uring_step, self.ctx
        ):
            raise OSError("io_uring graph host node enqueue failed")
        self.completed.copy_(self.status, non_blocking=True)
        error.view(1).bitwise_or_(self.completed)
        _move[grid](dest, self.counts, self.addr, out, 0, error, False)

    def close(self):
        if self.ctx:
            torch.cuda.synchronize(self.device)
            self.lib.mori_uring_destroy(self.ctx)
            self.ctx = None
            self.file.close()
