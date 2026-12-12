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
"""Read sealed extents using the standalone ROCm XIO NVMe C shim."""

import ctypes
import hashlib
import importlib
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from .refill import PAGE

# Keep faulted queues and leases alive if the external owner cannot quiesce DMA.
_quarantined = []
logger = logging.getLogger(__name__)


def _bind(library):
    api = ctypes.CDLL(library)
    ptr = ctypes.c_void_p
    signatures = {
        "rxio_lba_size": (ctypes.c_uint, [ptr]),
        "rxio_ns_capacity_lbas": (ctypes.c_uint64, [ptr]),
        "rxio_submit": (
            ctypes.c_int,
            [
                ptr,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ],
        ),
        "rxio_poll": (ctypes.c_int, [ptr]),
        "rxio_copy_from_gpu": (ctypes.c_int, [ptr, ptr, ctypes.c_size_t, ctypes.c_int]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(api, name)
        fn.argtypes = args
        fn.restype = result
    return api


class NativeXioTier:
    """One exclusive stateful queue, private 4 KiB slot zero, one reader thread.

    The provisioning owner writes and publishes immutable namespace extents.
    The rxio shim reports HIP synchronization and copies its registered GPU
    buffer back to the caller. Check every page against its sealed digest.
    """

    def __init__(self, device, *, library, provider, timeout=5.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("XIO completion timeout must be positive and finite")
        self.timeout = timeout
        self.api = _bind(library)
        module, name = provider.split(":")
        self.device = device
        self.owner = getattr(importlib.import_module(module), name)(device)
        self.queue = self.owner.queue
        self.fault = False
        self.deferred = []
        try:
            if not self.queue:
                raise ValueError("a provisioned XIO queue is required")
            if self.api.rxio_poll(self.queue) != 1:
                self.fault = True
                raise OSError("the provisioned XIO queue must be idle")
            size = self.api.rxio_lba_size(self.queue)
            if size not in (512, 1024, 2048, PAGE):
                raise ValueError("unsupported XIO logical block size")
            self.lbas = PAGE // size
            self.capacity = self.api.rxio_ns_capacity_lbas(self.queue)
            self.worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="umbp-xio"
            )
        except BaseException:
            self._close_queue()
            raise

    def seal(self, data):
        if self.fault:
            raise OSError("XIO queue unavailable")
        raw = memoryview(data.numpy())
        hashes = tuple(
            hashlib.sha256(raw[i : i + PAGE]).digest() for i in range(0, len(raw), PAGE)
        )
        # The owner uses its independent storage write path. Publication and
        # the reader use the same namespace and the owner's exclusive range.
        lease = self.owner.publish(data)
        if (
            lease.byte_length != len(raw)
            or not 0 <= lease.first_lba <= self.capacity - len(hashes) * self.lbas
        ):
            self.release_extent(lease)
            raise ValueError("published XIO extent outside namespace")
        return _XioExtent(self, lease, hashes)

    def release_extent(self, lease):
        if not self.fault:
            try:
                lease.release()
                return
            except Exception:
                logger.warning(
                    "Deferring XIO extent release until close", exc_info=True
                )
        self.deferred.append(lease)

    def read(self, first_lba, hashes, pages):
        if self.fault:
            raise OSError("XIO queue unavailable")
        result = torch.empty((len(pages), PAGE), dtype=torch.uint8, device="cpu")
        with torch.cuda.device(self.device):
            for index, page in enumerate(pages):
                lba = first_lba + page * self.lbas
                if self.api.rxio_submit(self.queue, lba, self.lbas, 0, 0, 1):
                    self.fault = True
                    raise OSError("XIO submission failed")
                deadline = time.monotonic() + self.timeout
                while True:
                    status = self.api.rxio_poll(self.queue)
                    if status == 1:
                        break
                    if status < 0 or time.monotonic() >= deadline:
                        self.fault = True
                        raise OSError("XIO completion error or timeout")
                    time.sleep(0.0001)
                if self.api.rxio_copy_from_gpu(
                    self.queue, result[index].data_ptr(), PAGE, 0
                ):
                    self.fault = True
                    raise OSError("XIO page copy failed")
                if (
                    hashlib.sha256(memoryview(result[index].numpy())).digest()
                    != hashes[page]
                ):
                    raise OSError("XIO page did not match its sealed contents")
        return result

    def close(self):
        self.worker.shutdown(wait=True)
        self._close_queue()

    def _close_queue(self):
        try:
            if self.owner is not None and self.fault:
                quiesce = getattr(self.owner, "try_quiesce", None)
                if quiesce is None or not quiesce():
                    if self not in _quarantined:
                        _quarantined.append(self)
                    logger.error(
                        "Retaining faulted XIO queue and extents until DMA is quiescent"
                    )
                    return
            if self.owner is not None:
                self.owner.close()
                self.owner = None
            while self.deferred:
                self.deferred[-1].release()
                self.deferred.pop()
        except BaseException:
            if self not in _quarantined:
                _quarantined.append(self)
            raise
        if self in _quarantined:
            _quarantined.remove(self)


class _XioExtent:
    def __init__(self, tier, lease, hashes):
        self.tier = tier
        self.lease = lease
        self.hashes = hashes

    def submit(self, pages):
        if any(not 0 <= p < len(self.hashes) for p in pages):
            raise ValueError("invalid XIO page")
        return self.tier.worker.submit(
            self.tier.read, self.lease.first_lba, self.hashes, pages
        ).result

    def close(self):
        self.tier.release_extent(self.lease)
