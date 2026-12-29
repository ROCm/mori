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
"""A failed fabric_alloc must not leave its HIP error for the next torch launch.

HIP keeps a failed call's error until hipGetLastError() reads it, and torch reads it
after each kernel launch, so a stale one fails that launch.
"""

import pytest
import torch

from mori.io import fabric_alloc
from mori.jit.hip_driver import _get_hip_lib

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def test_failed_fabric_alloc_leaves_no_hip_error():
    torch.cuda.set_device(0)
    x = torch.ones(1024, device="cuda")
    hip = _get_hip_lib()
    hip.hipGetLastError()
    try:
        assert fabric_alloc(1 << 50, 0) == 0
        assert hip.hipPeekAtLastError() == 0
        assert (x + 1).sum().item() == 2 * x.numel()
    finally:
        hip.hipGetLastError()  # a failure here must not fail the tests after it
