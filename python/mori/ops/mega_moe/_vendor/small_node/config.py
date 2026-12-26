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
"""Settings of the node kernel (``kernel.build``) by network and row count. The sizes are aiter 095b681f9's
(``mega_moe_config``, 8 ranks over a node's half of the experts), the rest is mori's."""

#: ranks a node
WORLD = 8
#: QPs a leg of a call goes over
QPS = 2
#: row chunks of a QP's exchanged rows, each with its own word, from 1024 kernel rows
CHUNKS = 4
#: columns of the first of a cut call's two column parts
CUT = 2048
#: workgroups that send this rank's rows
PRODUCERS = 128

# fmt: off
#: experts: of both nodes; rows: the most rows a rank of a call
NETS = {
    "flash": dict(hidden=5120, inter=2304, experts=384, topk=6, act="silu", swiglu_limit=10.0, rows=1536),
    "v4_pro": dict(hidden=7168, inter=3072, experts=384, topk=6, act="silu", swiglu_limit=10.0, rows=1024),
    "m3": dict(hidden=6144, inter=3072, experts=128, topk=4, act="swigluoai", swiglu_limit=7.0, rows=1024),
    "k3": dict(hidden=3584, inter=3072, experts=896, topk=16, act="situv2", situ_betas=(4.0, 25.0), swiglu_limit=0.0, rows=512),
}
#: runtime capacities, in kernel rows a rank: own and relayed ones
CAPS = (128, 256, 512, 1024, 2048, 4096)
#: from so many rows (to 256, "m3" 128) GEMM1's units are pairs of m-tiles: a rank has more of them than a round of the
#: grid
PAIR_FROM = {"flash": 225, "v4_pro": 241, "m3": 109, "k3": 217}


def runtime_cap(n: int) -> int:
    """The runtime of a call of ``n`` rows a rank."""
    return next(c for c in CAPS if c >= 2 * n)


def caps_for(network: str, m_max: int) -> tuple:
    """The runtimes of an instance of ``m_max`` rows a rank."""
    if not 1 <= m_max <= NETS[network]["rows"]:
        raise ValueError(f"{network}: 1 to {NETS[network]['rows']} rows a rank, got {m_max}")
    return tuple(c for c in CAPS if c <= runtime_cap(m_max))


def kernel_kwargs(network: str, n: int) -> dict:
    """``kernel.build``'s settings of a call of ``n`` rows a rank."""
    net, cap = {k: v for k, v in NETS[network].items() if k != "rows"}, runtime_cap(n)
    rail = network != "k3"  # the rail is the call's limit (Kimi K3's: the GEMMs)
    m3 = network == "m3"
    return dict(
        net, experts=net["experts"] // (2 * WORLD), cap=cap, per_cu=1 if m3 and n <= 128 else 2,
        w_cm=0 if n == 1 else 3, runs=n >= 192, pair=PAIR_FROM[network] <= n <= (128 if m3 else 256),
        early=rail and cap == 512, cut=rail and n <= 256, relayed_first=rail and n > 256,
    )
