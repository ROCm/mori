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
"""Configs of the node kernel (``kernel.compile_mega_moe_stage1``) on the internode layouts.

Resolved once from aiter 095b681f9's ``mega_moe_config`` (``select_fused_config`` of the node layouts: EP8 over a
node's half of the experts) with the decode overrides on top, per (network, runtime capacity, token bucket). Pure
Python: imports nothing.
"""

from bisect import bisect_left

#: node layer of each network: hidden, inter, experts (both nodes), topk, act, (betas,) swiglu_limit, largest runtime
#: (max_rows: the most rows a rank of it, else half)
NETS = {
    "flash": dict(
        hidden=5120,
        inter=2304,
        experts=384,
        topk=6,
        act="silu",
        swiglu_limit=10.0,
        max_cap=4096,
        max_rows=1536,
    ),
    "v4_pro": dict(
        hidden=7168,
        inter=3072,
        experts=384,
        topk=6,
        act="silu",
        swiglu_limit=10.0,
        max_cap=2048,
    ),
    "m3": dict(
        hidden=6144,
        inter=3072,
        experts=128,
        topk=4,
        act="swigluoai",
        swiglu_limit=7.0,
        max_cap=2048,
    ),
    "k3": dict(
        hidden=3584,
        inter=3072,
        experts=896,
        topk=16,
        act="situv2",
        situ_betas=(4.0, 25.0),
        swiglu_limit=0.0,
        max_cap=1024,
    ),
}
#: ranks a node
WORLD = 8
#: runtime capacities (rows a rank per launch: own + relayed)
CAPS = (128, 256, 512, 1024, 2048, 4096)
#: token buckets of the configs (aiter FUSED_TOKEN_BUCKETS)
BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
#: compile tag of the relay launch and of its in-kernel return (bf16 rows, live bound / split / tag)
RELAY = 1
SMRET = 141002
#: calls of fewer rows a rank build the kernel without the W1 warm-up
DSA_MIN_ROWS = 8
#: (network) -> (cap) -> (bucket) -> (sort_block_m, grid_mult, waves_per_eu_hint, num_dispatch_cu, b_nt, flags);
#: flags: "e" en_order 7
ROWS = {
    "flash": {
        128: {
            1: (32, 1, 1, 64, 0, ""),
            4: (32, 1, 1, 128, 3, ""),
            8: (32, 2, 2, 128, 3, ""),
            16: (32, 2, 2, 96, 3, ""),
            32: (64, 2, 2, 128, 3, ""),
            64: (64, 2, 2, 224, 3, ""),
            128: (64, 2, 2, 224, 3, ""),
        },
        256: {128: (64, 2, 2, 224, 3, ""), 256: (64, 2, 2, 224, 3, "")},
        512: {256: (64, 2, 2, 224, 3, ""), 512: (64, 2, 2, 224, 3, "e")},
        1024: {512: (64, 2, 2, 224, 3, "e"), 1024: (64, 2, 2, 224, 3, "e")},
        2048: {1024: (64, 2, 2, 224, 3, "e"), 2048: (64, 2, 2, 224, 3, "e")},
        4096: {2048: (64, 2, 2, 224, 3, "e"), 4096: (64, 2, 2, 224, 3, "e")},
    },
    "v4_pro": {
        128: {
            1: (32, 1, 1, 64, 0, ""),
            4: (32, 1, 1, 128, 3, ""),
            8: (32, 2, 2, 128, 3, ""),
            16: (32, 2, 2, 96, 3, ""),
            32: (64, 2, 2, 128, 3, ""),
            64: (64, 2, 2, 224, 3, ""),
            128: (64, 2, 2, 224, 3, ""),
        },
        256: {128: (64, 2, 2, 224, 3, ""), 256: (64, 2, 2, 224, 3, "")},
        512: {256: (64, 2, 2, 224, 3, ""), 512: (64, 2, 2, 224, 3, "e")},
        1024: {512: (64, 2, 2, 224, 3, "e"), 1024: (64, 2, 2, 224, 3, "e")},
        2048: {1024: (64, 2, 2, 224, 3, "e"), 2048: (64, 2, 2, 224, 3, "e")},
    },
    "m3": {
        128: {
            1: (32, 1, 1, 8, 0, ""),
            4: (32, 1, 1, 128, 3, ""),
            8: (32, 1, 1, 8, 3, ""),
            16: (32, 1, 1, 96, 3, ""),
            32: (64, 1, 1, 128, 3, ""),
            64: (64, 1, 1, 224, 3, ""),
            128: (64, 1, 1, 224, 3, ""),
        },
        256: {128: (64, 1, 1, 224, 3, ""), 256: (64, 1, 1, 224, 3, "")},
        512: {256: (64, 2, 2, 224, 3, ""), 512: (64, 2, 2, 224, 3, "e")},
        1024: {512: (64, 2, 2, 224, 3, "e"), 1024: (64, 2, 2, 224, 3, "e")},
        2048: {1024: (64, 2, 2, 224, 3, "e"), 2048: (64, 2, 2, 224, 3, "e")},
    },
    "k3": {
        128: {
            1: (32, 2, 2, 64, 0, ""),
            4: (32, 1, 1, 128, 3, ""),
            8: (32, 2, 2, 128, 3, ""),
            16: (32, 2, 2, 96, 3, ""),
            32: (64, 2, 2, 128, 3, ""),
            64: (64, 2, 2, 224, 3, ""),
            128: (64, 2, 2, 224, 3, ""),
        },
        256: {128: (64, 2, 2, 224, 3, ""), 256: (64, 2, 2, 224, 3, "")},
        512: {256: (64, 2, 2, 224, 3, ""), 512: (64, 2, 2, 224, 3, "")},
        1024: {512: (64, 2, 2, 224, 3, "e"), 1024: (64, 2, 2, 224, 3, "e")},
    },
}
#: GEMM1 / GEMM2 ring of the prefetch variant, and the bucket rule that takes it
_PF = {"v4_pro": ((2, 4, 2, 6), "sbm32"), "m3": ((3, 5, 2, 6), "gm1")}
#: two m-tiles of an expert as one GEMM1 unit (``pair_plan``): (first, last rows a rank, kernel settings)
_PAIR = {
    "flash": (225, 256, dict(pair_plan=497, en_order=6)),
    "v4_pro": (225, 256, dict(pair_plan=497, en_order=6)),
    "m3": (97, 128, dict(pair_plan=497, pair_ring=(3, 5))),
    "k3": (208, 256, dict(pair_plan=241, en_order=6)),
}
#: the relayed rows in column parts (``front_split``): (first, last rows a rank, cuts in 1024-value chunks)
_SPLIT = {
    "flash": ((81, 256, (2,)),),
    "v4_pro": ((97, 224, (2,)), (225, 256, (1,))),
    "m3": ((57, 256, (2,)),),
    "k3": (),
}
#: runtimes whose grid_mult-2 kernels claim with the spread (None: all)
_SPREAD = {"m3": (512,)}


def nearest_token_bucket(tokens: int, buckets=BUCKETS) -> int:
    """aiter's: the nearest bucket, the upper one on a tie."""
    if tokens <= 0:
        raise ValueError(f"tokens must be positive, got {tokens}")
    i = bisect_left(buckets, tokens)
    if i == 0:
        return buckets[0]
    if i == len(buckets):
        return buckets[-1]
    lo, up = buckets[i - 1], buckets[i]
    return up if up - tokens <= tokens - lo else lo


def runtime_cap(n: int) -> int:
    """The runtime of a call of ``n`` rows a rank (2 n kernel rows): the smallest capacity >= 2 n."""
    return next(c for c in CAPS if c >= 2 * n)


def caps_for(network: str, m_max: int) -> tuple:
    """The runtimes an instance of ``m_max`` rows a rank builds."""
    top = runtime_cap(m_max)
    if top > NETS[network]["max_cap"]:
        raise ValueError(
            f"{network}: at most {NETS[network]['max_cap'] // 2} rows a rank, got {m_max}"
        )
    return tuple(c for c in CAPS if c <= top)


def kernel_kwargs(network: str, n: int) -> dict:
    """compile_mega_moe_stage1's kwargs of a call of ``n`` rows a rank (runtime, bucket, per-call warm-up)."""
    net = NETS[network]
    cap = runtime_cap(n)
    bucket = nearest_token_bucket(2 * n)
    sbm, gm, wpe, ndcu, b_nt, fl = ROWS[network][cap][bucket]
    epr = net["experts"] // (2 * WORLD)
    kw = dict(
        model_dim=net["hidden"],
        inter_dim=net["inter"],
        experts_per_rank=epr,
        fuse_npes=WORLD,
        fuse_topk=net["topk"],
        fuse_cap=WORLD * cap,
        fuse_mtpr=cap,
        fuse_scale_dim=net["hidden"] // 32,
        fused=(256, 256, WORLD * cap, 256),
        num_cu=256,
        sort_block_m=sbm,
        tile_n=256,
        num_waves=4,
        grid_mult=gm,
        num_dispatch_cu=ndcu,
        waves_per_eu_hint=wpe,
        b_nt=b_nt,
        swiglu_limit=net["swiglu_limit"],
        a_dtype="fp8",
        act=net["act"],
        situ_betas=net.get("situ_betas", ()),
        relay=RELAY,
        smret=SMRET,
        bf16_rows_always=True,  # a token's rows go back to its rank as bf16, whatever the routing
        tok_counters=True,  # route counters and slots by launch parity: a node peer can be one call ahead
    )
    if cap >= 1024:
        kw["local_counts"] = True
    if "e" in fl:
        kw["en_order"] = 7
    if n < DSA_MIN_ROWS:
        kw["dsa_off"] = True
    pf = _PF.get(network)
    if pf is not None and (sbm == 32 if pf[1] == "sbm32" else gm == 1):
        kw["pf_ring"] = pf[0]
    sp = _SPREAD.get(network)
    kw["spread"] = sp is None or cap in sp
    lo, hi, pair = _PAIR[network]
    if lo <= n <= hi:
        kw.update(pair)
    for lo, hi, cuts in _SPLIT[network]:
        if lo <= n <= hi:
            kw["front_split"] = cuts
    return kw
