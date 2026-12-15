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
"""Device-indexed read of pinned DRAM. Imported only on ROCm."""

import ctypes

import torch
import triton
import triton.language as tl


def device_pointer(snapshot):
    # Use the HIP runtime that owns the pinned allocation. ROCm wheels
    # may expose only its versioned path, without a libamdhip64.so alias.
    from mori.jit.hip_driver import _get_hip_lib

    ptr = ctypes.c_void_p()
    status = _get_hip_lib().hipHostGetDevicePointer(
        ctypes.byref(ptr), ctypes.c_void_p(snapshot.data_ptr()), 0
    )
    if status or not ptr.value:
        raise RuntimeError(f"hipHostGetDevicePointer failed ({status})")
    return ptr.value


@triton.jit
def _gather(addr, rows, out, count, stride, width, TILE: tl.constexpr):
    src = addr.to(tl.pointer_type(tl.uint8))
    i = tl.program_id(0)
    offset = tl.program_id(1) * TILE + tl.arange(0, TILE)
    row = tl.load(rows + i).to(tl.int64)
    valid = (row >= 0) & (row < count)
    values = tl.load(src + row * stride + offset, valid & (offset < width), other=0)
    tl.store(out + i.to(tl.int64) * width + offset, values, offset < width)


def gather(addr, rows, count, stride, width):
    out = torch.empty((*rows.shape, width), device=rows.device, dtype=torch.uint8)
    tile = min(triton.next_power_of_2(width), 4096)
    _gather[(rows.numel(), triton.cdiv(width, tile))](
        addr, rows, out, count, stride, width, tile
    )
    return out


@triton.jit
def _refill(
    addr,
    ids,
    out,
    stride,
    count,
    slots,
    tags,
    step,
    step_stride,
    reuse,
    stats,
    K: tl.constexpr,
):
    i = tl.program_id(0)
    row = i // K
    block = tl.load(ids + row * stride + i % K).to(tl.int64)
    if (block < 0) | (block >= count):
        return
    # Exactly one writer per immutable slot, even for duplicated picks.
    # Stamp 0 is cold. The engine increments the zero-based ordinal only
    # after the join, including on graph replay.
    stamp = tl.load(step + row * step_stride) + 2
    old = tl.atomic_xchg(tags + row * count + block, stamp, sem="relaxed")
    if old == stamp:
        return
    hit = (old == stamp - 1) & (tl.load(reuse) != 0)
    tl.atomic_add(stats + 2 * row + hit.to(tl.int32), 1, sem="relaxed")
    if hit:
        return
    src = addr.to(tl.pointer_type(tl.int32))
    x = tl.arange(0, 1024)
    value = tl.load(src + (row * count + block) * 1024 + x)
    tl.store(
        out.to(tl.pointer_type(tl.int32)) + (row * slots + block) * 1024 + x, value
    )


class DeviceWindow:
    """One exclusive engine destination and a stable immutable publication.

    Publish at a quiescent cohort boundary. The engine must order producers
    and consumers across streams and keep ids alive until refill completes.
    Padding, mutable blocks and unselected slots are left untouched.
    """

    def __init__(self, destination, history):
        if destination.data_ptr() % 4:
            raise ValueError("unaligned destination")
        self.out = destination
        self.history = history
        self.source = torch.zeros(
            (len(destination), history, 4096),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )
        self.addr = device_pointer(self.source)
        self.batch = 0
        self.tags = torch.zeros(
            (len(destination), history), device=destination.device, dtype=torch.int32
        )
        self.stats = self.tags.new_zeros((len(destination), 2))  # misses, hits
        self.reuse = self.tags.new_zeros(1)
        self.building = False

    def reset(self, *, reuse=False, building=False):
        """Drain old work and invalidate every tag, retaining captured addresses.

        building=True permits warmup/capture on zeroed dummy data before
        publication. Never replay until reset() and publish() have completed.
        """
        if self.source is None:
            raise RuntimeError("closed window")
        torch.cuda.synchronize(self.out.device)
        self.tags.zero_()
        self.stats.zero_()
        self.reuse.fill_(int(reuse))
        self.batch = 0
        self.building = building
        if building:
            self.source.zero_()

    def publish(self, blocks):
        if self.source is None or self.batch or self.building:
            raise RuntimeError("closed or active window")
        if (
            not 0 < len(blocks) <= len(self.source)
            or blocks.shape[1:] != self.source.shape[1:]
            or blocks.dtype != torch.uint8
        ):
            raise ValueError("invalid publication")
        self.source[: len(blocks)].copy_(blocks)
        self.batch = len(blocks)

    def refill(self, ids, ordinal):
        """Read at most once per slot per step. A hit must date from step N-1.

        ordinal is a device int32 vector, starting at zero, strictly increasing
        once per visit. Reset between cohorts. The engine exclusively owns
        ordering including replays, and must destroy graphs before close().
        """
        if (
            self.source is None
            or ids.ndim != 2
            or not 0 < len(ids) <= len(self.out)
            or (not self.building and len(ids) != self.batch)
            or ordinal.device != self.out.device
            or ordinal.ndim != 1
            or ordinal.dtype != torch.int32
            or len(ordinal) != len(ids)
            or ids.device != self.out.device
            or ids.stride(1) != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or not ids.size(1)
        ):
            raise ValueError("invalid device selection or ordinal")
        # Launch on the device that owns the mapping and its consumer stream.
        with torch.cuda.device(self.out.device):
            _refill[(ids.numel(),)](
                self.addr,
                ids,
                self.out,
                ids.stride(0),
                self.history,
                self.out.size(1),
                self.tags,
                ordinal,
                ordinal.stride(0),
                self.reuse,
                self.stats,
                ids.size(1),
            )

    def close(self):
        if self.source is not None:
            torch.cuda.synchronize(self.out.device)
            self.source = None
            self.batch = 0
