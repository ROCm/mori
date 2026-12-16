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
#
# This file is vendored from aiter (the aiter file carries no notice of its own).
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/kernels_common.py (only the definitions the small kernel uses: LOG2E, ceildiv, get_warp_size).

"""Common helpers shared by kernel modules.

Keep helper naming consistent with other kernel helpers (e.g. `mfma_preshuffle_pipeline.py`),
but this module is intentionally small and MLIR-dialect facing.
"""

from flydsl.runtime.device import get_rocm_arch, is_rdna_arch


LOG2E = 1.4426950408889634


def ceildiv(numer, denom):
    """Ceiling division preserving Python-int or DSL-scalar operand types."""
    return (numer + denom - 1) // denom


def get_warp_size(arch=None):
    """Return the wavefront/warp size for the given GPU architecture.

    CDNA (gfx9xx) uses wave64, RDNA (gfx10xx/gfx11xx/gfx12xx) uses wave32.
    NOTE: we do not defer the gfx12 case to ``flydsl.runtime.device.is_rdna_arch``:
    that helper only matches ``gfx120*`` and so misclassifies gfx1250 (which is
    wave32, RDNA-family) as CDNA, yielding wave64. Building a kernel for wave64
    while gfx1250 dispatches wave32 corrupts every >1-warp-per-block kernel
    (the phantom upper lanes silently drop their work). Classify all gfx10/11/12
    as wave32 directly here so the kernel body matches the wave32 dispatch.
    """
    if arch is None:
        arch = get_rocm_arch()
    arch_l = (arch or "").lower()
    if arch_l.startswith(("gfx10", "gfx11", "gfx12")):
        return 32
    return 32 if is_rdna_arch(arch) else 64
