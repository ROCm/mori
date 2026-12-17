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
"""The DeepSeek V4 blocks of ``_vendor/small/config.py``: aiter's compile kwargs of the small-input kernel at
V4 Pro / V4.1 Flash, EP8 and EP4 (a8w4), i.e. ``_fused_config(bucket, cap, W, E, H, I, "a8w4")`` turned into
``compile_mega_moe_stage1`` kwargs as aiter's ``SmallMRuntime._launcher`` and ``_kernel_knobs`` do
(``mega_moe_small_m.py``, aiter 0832c584ee), with ``v41_shared`` 0 (the routed kernel).

The shared-mode keys (``shared_dispatch_cu``, ``shared_tile``, ``shared_dispatch_xcd``: aiter maps them to
``num_dispatch_cu`` / ``v41_shared_tile`` / ``sh_prod_xcd`` only with ``v41_shared``) are not compile kwargs of the
routed kernel: they go to ``SH_AITER_ROWS_<N>``.

CPU only::

    python3 gen_small_config_dsv4.py <aiter mega_moe_config.py> --out snippet.py   # emit the blocks
    python3 gen_small_config_dsv4.py <aiter mega_moe_config.py> --check            # compare with config.py
"""

import argparse
import importlib.util
import os
import sys

NUM_CU, REDUCERS = 256, 256  # aiter's _COMBINE_REDUCERS
LAYS = {
    "V4P8": (8, 48, 7168, 3072, 6),
    "V41F8": (8, 48, 5120, 2304, 6),
    "V41F4": (4, 96, 5120, 2304, 6),
    "V4P4": (4, 96, 7168, 3072, 6),
}
NOTE = {
    "V4P8": "DeepSeek V4 Pro EP8: _tune_v41_flash_ep8_small + _V4_PRO_EP8_SMALL_KNOBS",
    "V41F8": "DeepSeek V4.1 Flash EP8: _tune_v41_flash_ep8_small + _V41_FLASH_EP8_SMALL_KNOBS + a8w4 + cap-512 set",
    "V41F4": "DeepSeek V4.1 Flash EP4: _tune_v41_flash_ep4_small + _V41_FLASH_EP4_SMALL_KNOBS",
    "V4P4": "DeepSeek V4 Pro EP4: no aiter tune (staged-only layout in aiter): _fused_config's base rows, untuned",
}


#: mori's knobs on aiter's rows, {layout: {cap: ((buckets or None for all, kwargs), ...)}}, applied in order (a
#: later rule wins); each one measured alone (config.py states the gains). Emitted as OVERRIDES_<N>.
_LEAN = dict(
    plan_fast=3,
    prod_lean=True,
    comb_lean=3,
    comb_flag_first=True,
    prod_ptr=True,
    prod_early=7,
)
_W2S = dict(w2s_touch=3, en_order=0)
_SMALL = (1, 4, 8, 16, 32, 64, 128)
_PAIRS = dict(
    stream_w=True,
    n_major=0,
    n_major_halves=False,
    g1_pair=False,
    en_order=2,
)
_V4P8 = ((None, {**_LEAN, "g2_pf": 2}), (_SMALL, _W2S), ((256,), dict(prod_early=3)))
_V41F8 = (
    (None, _LEAN),
    ((32,), dict(num_dispatch_cu=64)),
    (_SMALL, _W2S),
    ((256,), dict(prod_early=3)),
)
_NO_LC = dict(local_counts=False, prod_cnt_first=False, g2_spread=False)
_V41F4 = (
    (None, {**_LEAN, "plan_fast": 2}),
    ((32,), dict(num_dispatch_cu=64)),
    ((64,), dict(num_dispatch_cu=128)),
    ((128,), dict(num_dispatch_cu=224)),
    ((4, 8, 16, 32, 64, 128, 256), _W2S),
    ((256,), dict(prod_early=3)),
)
_V4P4 = (
    (None, dict(plan_fast=2, prod_lean=True, comb_lean=3)),
    ((1, 4), dict(g2_pf=2)),
    ((8, 16, 32, 64, 128, 256), _W2S),
)
MORI_ROWS = {
    "V4P8": {
        256: _V4P8,
        512: _V4P8
        + (((512,), dict(prod_early=3, **_PAIRS, pair_plan=241, g2_steal=False)),),
    },
    "V41F8": {
        256: _V41F8 + (((256,), _W2S),),
        512: ((None, _NO_LC),)
        + _V41F8
        + (((512,), dict(prod_early=3, **_PAIRS, pair_plan=209, front_split=19)),),
    },
    "V41F4": {256: _V41F4, 512: _V41F4 + (((512,), dict(prod_early=3)),)},
    "V4P4": {256: _V4P4, 512: _V4P4},
}
#: the gains of MORI_ROWS, written above OVERRIDES_<N> as comments, {layout: (line, ...)}
MORI_NOTES = {
    "V4P8": (
        "against aiter's rows (chain 8, both build orders): warm -5..-9 us at T 1-16 and 64-128, -21 at T 512;",
        "cold -4..-18 at T 1-128, -27 at T 512; T 192-384 level",
    ),
    "V41F8": (
        "against aiter's rows (chain 8, both build orders): warm -2..-4 us at T 1-128, -17..-26 at T 448-512;",
        "cold -4..-14 at T 1-128, -21..-35 at T 448-512; T 192-384 level",
    ),
    "V41F4": (
        "against aiter's rows (chain 8, both build orders): warm -3..-5 us at T 24-512; cold -4..-22 at T 4-240,",
        "-2..-3 at T 384-512; bucket 1 without the W2-scale touch (with it: cold +5 us at T 1-2)",
    ),
    "V4P4": (
        "against aiter's rows (chain 8, both build orders): warm -4..-14 us at T 1-4, -1..-4 at T 32-512;",
        "cold -3..-17 at T 1-256, -2 at T 384-512",
    ),
}
#: the layouts whose default cache scope is 1 (config.COH)
MORI_COH = ("V4P8", "V41F8", "V41F4", "V4P4")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def kernel_knobs(config):
    """aiter's ``_kernel_knobs``."""
    k1, k2 = config.fused_stage1, config.fused_stage2
    return dict(
        g2_early=(k2.early_k, k2.early_p if k2.early_k else 0),
        head_uniform=k1.head_uniform,
        g2_epi_lean=k1.g2_epi_lean,
        direct_done=k1.direct_done,
        tok_done=k1.tok_done,
        tok_counters=k1.tok_counters,
        bf16_head_tokens=k1.bf16_head_tokens,
        stream_w=k1.stream_w,
        n_major=k1.n_major,
        comb_fp8_flat=k2.comb_fp8_flat,
        local_counts=k1.local_counts,
        g1_pair=k1.g1_pair,
        g2_wide_fp8=k2.wide_fp8,
        n_major_halves=k1.n_major_halves,
        comb_hot_reducers=k2.comb_hot_reducers,
        **({"comb_flag_first": True} if k2.comb_flag_first else {}),
        **({"g2_spread": True} if k2.g2_spread else {}),
        **({"prod_cnt_first": True} if k1.prod_cnt_first else {}),
        **({"g1_pair_first": True} if k1.g1_pair_first else {}),
        **({"sh_slice_w": k1.sh_slice_w} if k1.sh_slice_w else {}),
        **({"g1_cache_follow": True} if k1.g1_cache_follow else {}),
        **({"epi_tight": k1.epi_tight} if k1.epi_tight else {}),
        **({"g2_steal": True} if k1.g2_steal else {}),
        **({"bf16_rows_always": True} if k1.bf16_rows_always else {}),
        **({"en_order": k1.en_order} if k1.en_order else {}),
    )


def shared_keys(config):
    """The keys aiter's launcher reads only with ``v41_shared``."""
    k1 = config.fused_stage1
    return {
        **(
            {"shared_dispatch_cu": k1.shared_dispatch_cu}
            if k1.shared_dispatch_cu
            else {}
        ),
        **({"shared_tile": tuple(k1.shared_tile)} if k1.shared_tile else {}),
        **({"shared_dispatch_xcd": True} if k1.shared_dispatch_xcd else {}),
    }


def launcher_kwargs(config, cap, W, E, H, I, K):  # noqa: E741
    """aiter's ``SmallMRuntime._launcher`` with ``v41_shared`` 0; swiglu_limit / act / num_cu are the op's."""
    s1, s2 = config.stage1, config.stage2
    assert config.p2p_quant == "none" and s2.block_m == s1.sort_block_m
    fuse_cap = -(-(W * cap) // 64) * 64
    fused = (
        s2.block_n,
        s2.block_k,
        W * cap,
        config.fused_stage2.comb_reducers or REDUCERS,
    )
    return dict(
        model_dim=H,
        inter_dim=I,
        experts_per_rank=E,
        fuse_npes=W,
        fuse_topk=K,
        fuse_cap=fuse_cap,
        fuse_mtpr=cap,
        fuse_scale_dim=H // 32,
        fused=fused,
        num_cu=NUM_CU,
        sort_block_m=s1.sort_block_m,
        tile_n=s1.tile_n,
        num_waves=s1.num_waves,
        grid_mult=min(s1.grid_mult, 2),
        num_dispatch_cu=s1.num_dispatch_cu,
        waves_per_eu_hint=s1.waves_per_eu_hint,
        b_nt=s1.b_nt,
        swiglu_limit=10.0,
        a_dtype="fp8",
        act="silu",
        **kernel_knobs(config),
    )


def generate(C):
    """{name: (PROTOCOL, KERNEL_KWARGS, SH_AITER_ROWS)} from aiter's mega_moe_config module ``C``."""
    out = {}
    for name, (W, E, H, I, K) in LAYS.items():  # noqa: E741
        proto, rows, sh_rows = {}, {}, {}
        for cap in (256, 512):
            bks = tuple(b for b in C.FUSED_TOKEN_BUCKETS if b <= cap)
            cfgs = {b: C._fused_config(b, cap, W, E, H, I, "a8w4") for b in bks}
            p = {
                (
                    bool(c.fused_stage1.direct_done),
                    c.fused_stage1.tok_counters,
                    c.fused_stage1.bf16_head_tokens,
                    c.fused_stage1.local_counts,
                )
                for c in cfgs.values()
            }
            assert len(p) == 1, (name, cap, p)
            proto[cap] = p.pop()
            rows[cap] = {
                b: launcher_kwargs(c, cap, W, E, H, I, K) for b, c in cfgs.items()
            }
            sh = {b: shared_keys(c) for b, c in cfgs.items()}
            sh = {b: v for b, v in sh.items() if v}
            if sh:
                sh_rows[cap] = sh
        out[name] = (proto, rows, sh_rows)
    return out


def overrides(name, rows):
    """OVERRIDES_<name>: {cap: {bucket: kwargs}} from MORI_ROWS over the buckets of ``rows`` (KERNEL_KWARGS)."""
    out = {}
    for cap, rules in MORI_ROWS.get(name, {}).items():
        o = {}
        for bks, kw in rules:
            for b in rows[cap] if bks is None else bks:
                assert b in rows[cap], (name, cap, b)
                o.setdefault(b, {}).update(kw)
        # a key at the row's value (absent from the row: the kernel's default, 0) changes nothing
        o = {
            b: {
                k: v
                for k, v in kw.items()
                if not (rows[cap][b][k] == v if k in rows[cap][b] else not v)
            }
            for b, kw in o.items()
        }
        out[cap] = {b: o[b] for b in sorted(o) if o[b]}
    return out


def _fmt_kw(kw, ind):
    pad = " " * ind
    body = "".join(f"{pad}    {k}={v!r},\n" for k, v in kw.items())
    return f"dict(\n{body}{pad})"


def emit(gen, path):
    with open(path, "w") as f:
        for name, lay in LAYS.items():
            proto, rows, sh_rows = gen[name]
            f.write(f"# --- {NOTE[name]} ---\n")
            f.write(f"LAYOUT_{name} = {lay!r}\n")
            f.write(f"PROTOCOL_{name} = {proto!r}\n")
            f.write(f"KERNEL_KWARGS_{name} = {{\n")
            for cap, rs in rows.items():
                f.write(f"    {cap}: {{\n")
                for b, kw in rs.items():
                    f.write(f"        {b}: {_fmt_kw(kw, 8)},\n")
                f.write("    },\n")
            f.write("}\n")
            f.write(f"SH_AITER_ROWS_{name} = {sh_rows!r}\n")
        f.write(
            "# --- DeepSeek V4: mori's knobs on aiter's rows (gen_small_config_dsv4.py MORI_ROWS) ---\n"
        )
        for name in LAYS:
            ovr = overrides(name, gen[name][1])
            for line in MORI_NOTES.get(name, ()):
                f.write(f"#: {line}\n")
            f.write(f"OVERRIDES_{name} = {{\n")
            for cap, rs in ovr.items():
                f.write(f"    {cap}: {{\n")
                for b, kw in rs.items():
                    f.write(f"        {b}: {_fmt_kw(kw, 8)},\n")
                f.write("    },\n")
            f.write("}\n")
        f.write(f"COH_DSV4 = ({''.join(f'LAYOUT_{n}, ' for n in MORI_COH)})\n")


def check(gen):
    """Compare with the tree's _vendor/small/config.py; returns the mismatches."""
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = os.path.join(
        here, "..", "..", "..", "python", "mori", "ops", "mega_moe", "_vendor", "small"
    )
    T = _load("mm_small_config", os.path.join(cfg, "config.py"))
    bad = []
    for name, lay in LAYS.items():
        proto, rows, sh_rows = gen[name]
        got = (
            getattr(T, f"LAYOUT_{name}"),
            getattr(T, f"PROTOCOL_{name}"),
            getattr(T, f"KERNEL_KWARGS_{name}"),
            getattr(T, f"SH_AITER_ROWS_{name}"),
            getattr(T, f"OVERRIDES_{name}"),
            lay in T.COH_DSV4,
        )
        for what, a, b in zip(
            (
                "LAYOUT",
                "PROTOCOL",
                "KERNEL_KWARGS",
                "SH_AITER_ROWS",
                "OVERRIDES",
                "COH",
            ),
            got,
            (lay, proto, rows, sh_rows, overrides(name, rows), name in MORI_COH),
        ):
            if a != b:
                bad.append(f"{what}_{name}")
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("aiter_config", help="aiter's mega_moe_config.py (0832c584ee)")
    p.add_argument("--out", default="", help="write the blocks here")
    p.add_argument("--check", action="store_true", help="compare with config.py")
    args = p.parse_args()
    gen = generate(_load("aiter_mega_moe_config", args.aiter_config))
    if args.out:
        emit(gen, args.out)
        print("wrote", args.out)
    if args.check:
        bad = check(gen)
        print("config.py DSv4 tables:", "equal" if not bad else f"DIFFER {bad}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
