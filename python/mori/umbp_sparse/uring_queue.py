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
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)
        try:
            fd = self.file.fileno()
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_DIRECT)
            if not (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT):
                raise OSError("direct I/O unavailable")
            os.posix_fallocate(fd, 0, pages * len(layers) * 16384)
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
