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
"""The layer shapes with a tuning of their own (``tuning``, ``small_config``)."""

from typing import NamedTuple


class Layout(NamedTuple):
    """One layer shape on one node."""

    world: int  # ranks
    epr: int  # experts a rank
    hidden: int
    inter: int
    topk: int


MINIMAX_M3_EP8 = Layout(8, 16, 6144, 3072, 4)
MINIMAX_M3_EP4 = Layout(4, 32, 6144, 3072, 4)
V4_PRO_EP8 = Layout(8, 48, 7168, 3072, 6)
V4_PRO_EP4 = Layout(4, 96, 7168, 3072, 6)
V41_FLASH_EP8 = Layout(8, 48, 5120, 2304, 6)
V41_FLASH_EP4 = Layout(4, 96, 5120, 2304, 6)
KIMI_K3_EP8 = Layout(8, 112, 3584, 3072, 16)

NAMES = {
    MINIMAX_M3_EP8: "MiniMax M3 EP8",
    MINIMAX_M3_EP4: "MiniMax M3 EP4",
    V4_PRO_EP8: "DeepSeek V4 Pro EP8",
    V4_PRO_EP4: "DeepSeek V4 Pro EP4",
    V41_FLASH_EP8: "DeepSeek V4.1 Flash EP8",
    V41_FLASH_EP4: "DeepSeek V4.1 Flash EP4",
    KIMI_K3_EP8: "Kimi K3 EP8",
}

#: GEMM1's activation of each layout's model
ACT = {
    MINIMAX_M3_EP8: "swigluoai",
    MINIMAX_M3_EP4: "swigluoai",
    V4_PRO_EP8: "silu",
    V4_PRO_EP4: "silu",
    V41_FLASH_EP8: "silu",
    V41_FLASH_EP4: "silu",
    KIMI_K3_EP8: "situv2",
}

#: the fused MXFP8 shared expert's formats: (rows and columns a weight scale covers, group of the x and activation quants)
SHARED_MX = {
    MINIMAX_M3_EP8: ("1x32", 32),
    MINIMAX_M3_EP4: ("1x32", 32),
    V4_PRO_EP8: ("128x128", 128),
    V4_PRO_EP4: ("128x128", 128),
    V41_FLASH_EP8: ("32x32", 32),
    V41_FLASH_EP4: ("32x32", 32),
}

#: a BF16 shared expert on the full hidden states, a second output: (shared_hidden, shared_inter)
SHARED_BF16 = {KIMI_K3_EP8: (7168, 6144)}
