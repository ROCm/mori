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
# This file is vendored from aiter, where it carries the notice below. It is
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: MIT (aiter's repository license; the file carries no notice)
#     Copyright (C) Advanced Micro Devices, Inc.

"""Vendored from aiter ``aiter/ops/flydsl/kernels/kernels_common.py`` at bc55ab2cc and, for the small-path kernel, 66f3ad1ee5: only the definitions the
MegaMoE operator uses, unchanged. mori does not depend on aiter, so they are
copied rather than imported."""


LOG2E = 1.4426950408889634


_SLP_VECTORIZE_ONCE_USED = "slp-vectorize-once-used"


_slp_once_used_available = None


def set_slp_vectorize_once_used(jit_fn, enabled):
    """Set LLVM slp-vectorize-once-used on this JIT.

    ``enabled`` is the value the kernel wants. flydsl 0.4.1 defaults the flag
    on. flydsl 0.4.0 has no such option, and passing it would fail compilation,
    so the hint is attached only when the cl::opt exists.
    """
    global _slp_once_used_available
    if _slp_once_used_available is None:
        try:
            from flydsl._mlir._mlir_libs import _mlirDialectsFly as fly

            previous = fly.set_llvm_option_bool(_SLP_VECTORIZE_ONCE_USED, False)
            fly.set_llvm_option_bool(_SLP_VECTORIZE_ONCE_USED, previous)
            _slp_once_used_available = True
        except RuntimeError:
            _slp_once_used_available = False
    if _slp_once_used_available:
        options = jit_fn.compile_hints.setdefault("llvm_options", {})
        options[_SLP_VECTORIZE_ONCE_USED] = bool(enabled)
    return jit_fn


def ceildiv(numer, denom):
    """Ceiling division preserving Python-int or DSL-scalar operand types."""
    return (numer + denom - 1) // denom
