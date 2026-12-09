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
"""Read 4 KiB objects through a provisioned UMBP SPDK proxy tenant."""

import uuid
from concurrent.futures import ThreadPoolExecutor

import torch

from .refill import PAGE


class SpdkTier:
    def __init__(self, proxy):
        self.proxy = proxy
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="umbp-spdk")
        self.cleanup = set()

    def seal(self, data):
        pages = data.view(-1, PAGE)
        prefix = uuid.uuid4().hex
        keys = tuple(f"{prefix}/{page}" for page in range(len(pages)))
        segment = _SpdkSegment(self, keys)
        self.cleanup.add(segment)
        try:
            status = self.proxy.transfer(keys, pages.numpy(), True)
            if len(status) != len(keys) or not all(status):
                raise OSError("SPDK could not publish every page")
        except BaseException:
            segment.close()
            raise
        return segment

    def close(self):
        self.worker.shutdown(wait=True)
        for segment in tuple(self.cleanup):
            segment.close()
        self.proxy = None


class _SpdkSegment:
    def __init__(self, tier, keys):
        self.tier = tier
        self.keys = keys

    def submit(self, pages):
        if any(not 0 <= page < len(self.keys) for page in pages):
            raise IndexError("page outside SPDK segment")
        keys = [self.keys[page] for page in pages]
        return self.tier.worker.submit(self._read, keys).result

    def _read(self, keys):
        data = torch.empty((len(keys), PAGE), dtype=torch.uint8, device="cpu")
        status = self.tier.proxy.transfer(keys, data.numpy(), False)
        if len(status) != len(keys) or not all(status):
            raise OSError("incomplete SPDK page read")
        return data

    def close(self):
        if self in self.tier.cleanup:
            status = self.tier.proxy.remove(self.keys)
            if len(status) != len(self.keys) or not all(status):
                raise OSError("SPDK could not release every page")
            self.tier.cleanup.remove(self)
