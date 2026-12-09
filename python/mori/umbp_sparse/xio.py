# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Read sealed extents using the standalone ROCm XIO NVMe C shim."""

import ctypes
import hashlib
import importlib
from concurrent.futures import ThreadPoolExecutor

import torch

from .refill import PAGE

# Keep faulted queues and leases alive if the external owner cannot quiesce DMA.
_quarantined = []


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
        "rxio_sync": (ctypes.c_int, [ptr]),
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

    def __init__(self, device, *, library, provider):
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
            size = self.api.rxio_lba_size(self.queue)
            if size not in (512, 1024, 2048, PAGE):
                raise ValueError("unsupported XIO logical block size")
            self.lbas = PAGE // size
            self.capacity = self.api.rxio_ns_capacity_lbas(self.queue)
            self.worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="umbp-xio"
            )
        except BaseException:
            self.owner.close()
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
        if not 0 <= lease.first_lba <= self.capacity - len(hashes) * self.lbas:
            lease.release()
            raise ValueError("published XIO extent outside namespace")
        return _XioExtent(self, lease, hashes)

    def read(self, first_lba, hashes, pages):
        if self.fault:
            raise OSError("XIO queue unavailable")
        result = torch.empty((len(pages), PAGE), dtype=torch.uint8, device="cpu")
        with torch.cuda.device(self.device):
            for index, page in enumerate(pages):
                lba = first_lba + page * self.lbas
                if self.api.rxio_submit(
                    self.queue, lba, self.lbas, 0, 0, 1
                ) or self.api.rxio_sync(self.queue):
                    self.fault = True
                    raise OSError("XIO submission or synchronization failed")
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
        try:
            self.owner.close()
        except BaseException:
            _quarantined.append(self)
            raise
        for lease in self.deferred:
            lease.release()
        self.deferred.clear()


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
        if self.tier.fault:
            self.tier.deferred.append(self.lease)
        else:
            self.lease.release()
