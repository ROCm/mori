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
"""Gather immutable pages through CCO's GPU-side LSA window translation."""

import triton
import triton.language as tl

from mori.ir.triton import cco


@triton.jit
def gather_pages(window, peer, byte_offset, pages, result, PAGE_BYTES: tl.constexpr):
    index = tl.program_id(0).to(tl.int64)
    page = tl.load(pages + index).to(tl.int64)
    address = cco.Window.lsa_ptr(window, peer, byte_offset + page * PAGE_BYTES)
    offsets = tl.arange(0, PAGE_BYTES)
    data = tl.load(address.to(tl.pointer_type(tl.uint8)) + offsets)
    tl.store(result + index * PAGE_BYTES + offsets, data)
