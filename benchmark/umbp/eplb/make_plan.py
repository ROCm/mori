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

# Old/new physical->logical maps for L layers of DSv4.1-Flash (384 experts, EP8, no redundancy),
# from upstream SGLang's EPLB (deepseek) on two load windows; window B = A with noise.
import json
import sys
import torch
from sglang.srt.eplb.eplb_algorithms import deepseek

L, E, G = 4, 384, 8
torch.manual_seed(0)
base = torch.rand(L, E) ** 3 * 1000 + 1
win_b = base * torch.exp(0.3 * torch.randn(L, E))
old = deepseek.rebalance_experts(base, E, 1, 1, G, False)[0]
new = deepseek.rebalance_experts(win_b, E, 1, 1, G, False)[0]
json.dump(
    {"num_ranks": G, "old": old.tolist(), "new": new.tolist()}, open(sys.argv[1], "w")
)
print(
    "layers",
    L,
    "moved per layer",
    [
        sum(
            1
            for r in range(G)
            for x in set(new[layer, r * 48 : (r + 1) * 48].tolist())
            - set(old[layer, r * 48 : (r + 1) * 48].tolist())
        )
        for layer in range(L)
    ],
)
