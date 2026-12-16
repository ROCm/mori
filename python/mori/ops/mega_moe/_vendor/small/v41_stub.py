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
"""Stand-ins for aiter's v41_shared_expert (66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/v41_shared_expert.py).

The small kernel is vendored without its V4.1-Flash shared-expert variant (v41_shared stays 0).
compile_mega_moe_stage1 calls v41_shared_units unconditionally; the rest exist only under v41_shared.
"""


def v41_shared_units(model_dim, inter_dim, g1_cols=0, g2_cols=0):
    # Read only under v41_shared.
    return 0, 0


def _absent(*args, **kwargs):
    raise NotImplementedError("v41_shared is not vendored into mori's small path")


v41_shared_in_layout = _absent
v41_shared_lds_bytes = _absent
make_v41_shared_gemm1 = _absent
make_v41_shared_gemm2 = _absent
