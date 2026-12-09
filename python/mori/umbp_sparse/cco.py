# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Gather immutable pages through CCO's GPU-side LSA window translation."""

import triton
import triton.language as tl

from mori.ir.triton import cco


@triton.jit
def gather_pages(window, peer, byte_offset, pages, result, PAGE_BYTES: tl.constexpr):
    index = tl.program_id(0)
    page = tl.load(pages + index).to(tl.int64)
    address = cco.Window.lsa_ptr(window, peer, byte_offset + page * PAGE_BYTES)
    offsets = tl.arange(0, PAGE_BYTES)
    data = tl.load(address.to(tl.pointer_type(tl.uint8)) + offsets)
    tl.store(result + index * PAGE_BYTES + offsets, data)
