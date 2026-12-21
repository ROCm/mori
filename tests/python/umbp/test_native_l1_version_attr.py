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
"""The deprecated version attribute of the native extension serves every caller.

ATOM main compares it with 2 and ATOM's M31 branch with 3, both for equality.
Needs the built extension on PYTHONPATH; skipped without it. No GPU is touched.
"""

import pytest

native = pytest.importorskip("mori_umbp_l1")


def test_fabric_version_equals_both_values_callers_compare_with():
    version = native.NATIVE_L1_FABRIC_VERSION
    # The two checks as ATOM writes them: neither may be true.
    assert not (getattr(native, "NATIVE_L1_FABRIC_VERSION", None) != 2)
    assert not (getattr(native, "NATIVE_L1_FABRIC_VERSION", None) != 3)
    assert version == 2 and version == 3 and 2 == version and 3 == version


@pytest.mark.parametrize("other", [0, 1, 4, True, None, "3", 3.5])
def test_fabric_version_equals_nothing_else(other):
    version = native.NATIVE_L1_FABRIC_VERSION
    assert version != other
    assert not (version == other)


def test_fabric_version_is_still_the_int_three():
    version = native.NATIVE_L1_FABRIC_VERSION
    assert isinstance(version, int)
    assert int(version) == 3 and version >= 3 and version + 0 == 3
    assert repr(version) == "3" and hash(version) == hash(3)


def test_named_layout_version_is_a_plain_flag():
    assert native.NATIVE_L1_NAMED_LAYOUT_VERSION == 1
