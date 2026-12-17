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
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""cco device-side bindings for DSL kernels.

Sub-packages target a specific DSL:

  * :mod:`mori.cco.device.flydsl` — FlyDSL (``@flyc.kernel``) bindings.

All bindings link against the cco device bitcode located by
:mod:`mori.cco.device.bitcode`.
"""

from mori.cco.device.bitcode import (
    find_cco_bitcode,
    find_cco_link_libs,
    get_bitcode_path,
    needs_nic_params,
)
from mori.cco.device.ops import (
    CCO_DEVICE_FUNCTIONS,
    CoopScope,
    SignalOp,
    ThreadMode,
    SdmaOptFlags,
    SdmaFlags,
)

__all__ = [
    "find_cco_bitcode",
    "find_cco_link_libs",
    "needs_nic_params",
    "get_bitcode_path",
    "CCO_DEVICE_FUNCTIONS",
    "CoopScope",
    "SignalOp",
    "ThreadMode",
    "SdmaOptFlags",
    "SdmaFlags",
]
