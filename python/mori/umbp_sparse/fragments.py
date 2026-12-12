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

"""Copy page fragments to private, compact KV rows with one launch per segment."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_unavailable = set()


@triton.jit
def _copy_fragments(source, destination, descriptors, BLOCK: tl.constexpr):
    fragment = tl.program_id(0).to(tl.int64)
    source_start = tl.load(descriptors + 3 * fragment)
    destination_start = tl.load(descriptors + 3 * fragment + 1)
    length = tl.load(descriptors + 3 * fragment + 2)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(source + source_start + offsets, mask=offsets < length, other=0)
    tl.store(destination + destination_start + offsets, values, mask=offsets < length)


def copy_fragments(pages, destination, fragments):
    page_bytes = pages.size(1)
    row_bytes = destination.size(1)
    block = triton.next_power_of_2(min(row_bytes, page_bytes))
    specialization = (destination.device, block)
    if specialization in _unavailable:
        return False
    descriptors = [
        (page * page_bytes + offset, row * row_bytes + out_offset, size)
        for row, out_offset, page, offset, size in fragments
    ]
    with torch.cuda.device(destination.device):
        metadata = torch.tensor(descriptors, dtype=torch.int64, device="cpu").to(
            destination.device, non_blocking=True
        )
        grid = (len(fragments), 1, 1)
        args = (pages, destination, metadata, block)
        try:
            kernel = _copy_fragments.warmup(*args, grid=grid)
            launch = kernel[grid]
        except Exception:
            # Compile and load only. The reference copy is safe before dispatch.
            logger.warning(
                "Using reference KV copies for %s, block %d",
                *specialization,
                exc_info=True,
            )
            _unavailable.add(specialization)
            return False
        launch(*args)
    return True
