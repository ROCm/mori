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
"""Fixed partition shared by the connector and the rank-local device arena.

Only HBM primaries and the mapped extension provide logical capacity.
Transient KV, hot copies and sealed mirrors never add logical pages.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageLayout:
    """One KV group. Page zero is padding, layer indices are local ordinals."""

    primary: int
    extension: int
    layers: int
    page_bytes: int

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 0
                for x in (self.primary, self.extension, self.layers, self.page_bytes)
            )
            or not self.capacity
            or not self.layers
            or not self.page_bytes
            or self.capacity * self.layers * self.page_bytes >= 2**63
        ):
            raise ValueError("invalid primary or extension geometry")

    @property
    def capacity(self):
        return self.primary + self.extension

    @property
    def primary_bytes(self):
        return self.primary * self.layers * self.page_bytes

    @property
    def extension_bytes(self):
        return self.extension * self.layers * self.page_bytes

    def check_binding(self, *, pages, primary_bytes, extension_bytes):
        if (
            pages != self.capacity + 1
            or primary_bytes != self.primary_bytes
            or extension_bytes != self.extension_bytes
        ):
            raise ValueError("logical pages or physical binding size mismatch")

    def targets(self, pages, layers, *, primary_base, extension_base):
        """Vectorized producer-side destinations for an already authorized transfer.

        Inputs are unsigned, zero-copy host arrays. The connector must first
        validate its registration, grant, group, generations and writable set.
        No per-page calls on the decode path.
        """
        import numpy as np

        if (
            any(x.ndim != 1 or x.dtype != np.uint64 for x in (pages, layers))
            or pages.shape != layers.shape
            or (pages == 0).any()
            or (pages > self.capacity).any()
            or (layers >= self.layers).any()
        ):
            raise ValueError("invalid page or layer")
        ranges = []
        for base, size in (
            (primary_base, self.primary_bytes),
            (extension_base, self.extension_bytes),
        ):
            if size:
                if type(base) is not int or not 0 < base < base + size <= 2**64:
                    raise ValueError("invalid destination range")
                ranges.append((base, base + size))
        if len(ranges) == 2 and max(x[0] for x in ranges) < min(x[1] for x in ranges):
            raise ValueError("overlapping destination ranges")
        home = pages <= self.primary
        target = np.empty_like(pages)
        # Compute on each subset to avoid underflow in the unused branch.
        if self.primary:
            target[home] = (
                np.uint64(primary_base)
                + (layers[home] * self.primary + pages[home] - 1) * self.page_bytes
            )
        if self.extension:
            target[~home] = (
                np.uint64(extension_base)
                + ((pages[~home] - self.primary - 1) * self.layers + layers[~home])
                * self.page_bytes
            )
        if len(np.unique(target)) != len(target):
            raise ValueError("duplicate destination")
        return home, target
