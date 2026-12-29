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
"""The deprecated version attributes of the native extension keep their values.

ATOM main compares NATIVE_L1_FABRIC_VERSION with 2 for equality: any other
value stops an engine with `transport: fabric` from starting. Needs the built
extension on PYTHONPATH; skipped without it. No GPU is touched.
"""

import pytest

native = pytest.importorskip("mori_umbp_l1")


def test_fabric_version_is_the_value_atom_main_compares_with():
    # The check as ATOM main writes it must not be true.
    assert not (getattr(native, "NATIVE_L1_FABRIC_VERSION", None) != 2)
    assert type(native.NATIVE_L1_FABRIC_VERSION) is int


def test_named_layout_version_is_a_nonzero_flag():
    assert native.NATIVE_L1_NAMED_LAYOUT_VERSION == 1
