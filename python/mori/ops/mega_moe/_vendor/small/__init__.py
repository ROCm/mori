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
"""aiter's small-input MegaMoE kernel (66f3ad1ee5 mega_moe_small_m.py, with parts of b5d9d1bac9's), vendored for
MegaMoeOp's small path.

Self-contained: nothing here imports from the parent ``_vendor`` (the big path's JIT keys stay as they are).
``kernel.compile_mega_moe_stage1`` is aiter's compile function plus mori's compile kwargs: ``swiglu_alpha``,
``coh``, ``w2_args``, the settings in config.EXTRA_KWARGS, and the test-only ``stamps`` / ``skew_rows`` / ``g1_pf`` /
``prod_spread``;
config.py (host side) holds the per-bucket kwargs.
"""
