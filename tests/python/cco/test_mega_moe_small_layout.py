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
"""CPU checks of the MegaMoE small path's window layout, capacity rules and bucket table, and that the op reads no
environment switches.

Loads ``mega_moe/small.py`` and ``_vendor/small/config.py`` by path: they import nothing heavy, so this runs without
a GPU, torch or a built mori.
"""

import importlib.util
import itertools
import os
import re
import sys

import pytest

_PKG = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "python", "mori", "ops", "mega_moe"
)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_PKG, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load("mm_small", "small.py")
C = _load("mm_small_config", os.path.join("_vendor", "small", "config.py"))
W, E, H, NI, K = 8, 16, 6144, 3072, 4
#: MiniMax M3 at EP8 and EP4
EP4 = (4, 32, H, NI, K)
#: DeepSeek V4 Pro / V4.1 Flash at EP8 and EP4 (aiter's DSv4 rows; V4 Pro EP4: aiter's untuned base rows)
V4P8, V41F8, V41F4, V4P4 = (
    (8, 48, 7168, 3072, 6),
    (8, 48, 5120, 2304, 6),
    (4, 96, 5120, 2304, 6),
    (4, 96, 7168, 3072, 6),
)
M3_LAYOUTS = [(W, E, H, NI, K), EP4]
DSV4 = [V4P8, V41F8, V41F4, V4P4]
#: Kimi K3 at EP8 (routed experts only, no aiter rows)
K3 = (8, 112, 3584, 3072, 16)
LAYOUTS = M3_LAYOUTS + DSV4 + [K3]
#: aiter's u32 bound on the token-row regions (mega_moe_small_m.py _TOKEN_REGION_END)
_TOKEN_REGION_END = (1 << 31) - (1 << 16)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("cap", [256, 512])
def test_layout_sizes(cap, layout):
    W, E, H, _, K = layout
    lay = S.small_window_layout(W, E, K, H, cap)
    slots = W * cap
    meta = 2 * E * slots + 256
    need = dict(
        rows=W * cap * H,
        scales=W * cap * H // 32,
        srcmap=4 * meta,
        wts=4 * meta,
        running=4 * 2 * E * W,
        count_done=4 * 2 * W,
        comb_inp=max(W * cap, cap * K) * 2 * H,
        tok_done=4 * 2 * cap,
        xdb=8 * W,
    )
    if layout in S.ARRIVE_LAYOUTS:
        need.update(headers=4 * 2 * W * E, arrived=4 * 2 * E * slots)
    names = list(need)
    offs = [lay[n] for n in names] + [lay["total"]]
    assert offs == sorted(offs) and offs[0] == 0
    for i, n in enumerate(names):
        assert lay[n] % 256 == 0, n
        assert offs[i + 1] - offs[i] >= need[n], n
        assert offs[i + 1] - offs[i] - need[n] < 256, n
    assert lay["total"] % 256 == 0
    assert (lay["slots"], lay["nvm"], lay["meta_rows"]) == (
        slots,
        E * slots + 256,
        meta,
    )
    assert S.small_window_bytes(cap, world=W, epr=E, topk=K, hidden=H) == lay["total"]
    # M3 ~37 / ~74 MiB at EP8 (aiter's comb_inp size), ~19 / ~38 at EP4; DSv4 by layout
    want = {
        M3_LAYOUTS[0]: (37.1, 74.3),
        EP4: (18.9, 37.9),
        V4P8: (44.7, 89.4),
        V41F8: (32.6, 65.1),
        V41F4: (21.7, 43.3),
        V4P4: (29.7, 59.4),
        K3: (38.7, 77.5),
    }[layout][cap // 512]
    assert abs(lay["total"] / 2**20 - want) < 0.1, lay["total"] / 2**20
    # aiter's u32 offsets from the row / scale bases; 16 B aligned rows
    assert need["rows"] <= _TOKEN_REGION_END and need["scales"] <= _TOKEN_REGION_END
    assert H % 16 == 0 and (H // 32) % 16 == 0


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("cap", [256, 512])
def test_tok_done_in_window(cap, layout):
    W, E, H, _, K = layout
    lay = S.small_window_layout(W, E, K, H, cap)
    off = lay["tok_done"] - lay["comb_inp"]
    # tok_done is reached from every peer's comb_inp base at one offset: one window, past comb_inp
    assert off >= max(W * cap, cap * K) * 2 * H
    assert lay["tok_done"] + 8 * cap <= lay["total"]
    # both srcmap / wts parity halves (E * slots apart) fit
    assert 2 * E * lay["slots"] <= lay["meta_rows"]


def test_small_window_bytes_zero():
    assert S.small_window_bytes(0) == 0


def _grid():
    for world, epr, hidden, inter, topk in itertools.product(
        (2, 4, 8), (8, 16, 32, 48, 96), (5120, 6144, 7168), (2304, 3072), (4, 6)
    ):
        for m_max in (1 << i for i in range(0, 14)):
            for small, act, limit, arch, num_cu, unc in itertools.product(
                (None, 0, 256, 512, 128),
                ("silu", "swigluoai"),
                (0.0, 7.0, 10.0),
                ("gfx950", "gfx942"),
                (256, 304),
                (True, False),
            ):
                yield dict(
                    world=world,
                    epr=epr,
                    hidden=hidden,
                    inter=inter,
                    topk=topk,
                    m_max=m_max,
                    small=small,
                    act=act,
                    swiglu_limit=limit,
                    arch=arch,
                    num_cu=num_cu,
                    uncached=unc,
                )


def test_cap_rule_subset_of_window_rule():
    """The constructor allocates the small window => window_bytes_for counted it."""
    n_on = 0
    for g in _grid():
        try:
            cap = S.small_cap_rule(
                g["small"],
                m_max=g["m_max"],
                world=g["world"],
                epr=g["epr"],
                hidden=g["hidden"],
                inter=g["inter"],
                topk=g["topk"],
                act=g["act"],
                swiglu_limit=g["swiglu_limit"],
                arch=g["arch"],
                num_cu=g["num_cu"],
                uncached=g["uncached"],
            )
        except ValueError:
            assert g["small"] not in (None, 0)
            continue
        wcap = S.small_window_cap(
            g["small"],
            m_max=g["m_max"],
            world=g["world"],
            epr=g["epr"],
            hidden=g["hidden"],
            topk=g["topk"],
        )
        if cap:
            n_on += 1
            assert wcap == cap, g
            assert S.small_window_bytes(wcap) >= S.small_window_bytes(cap)
    assert n_on > 0


def test_cap_rule_values():
    m3 = dict(
        world=8,
        epr=16,
        hidden=6144,
        inter=3072,
        topk=4,
        act="swigluoai",
        swiglu_limit=7.0,
        arch="gfx950",
        num_cu=256,
        uncached=True,
    )
    rule = S.small_cap_rule
    assert [rule(None, m_max=m, **m3) for m in (1, 64, 256, 512, 1024, 4096)] == [
        256,
        256,
        256,
        512,
        0,
        0,
    ]
    assert rule(0, m_max=256, **m3) == 0
    assert rule(512, m_max=4096, **m3) == 512
    assert rule(256, m_max=4096, **m3) == 256
    # auto needs the M3 activation; explicit takes silu
    assert rule(None, m_max=256, **{**m3, "act": "silu"}) == 0
    assert rule(256, m_max=256, **{**m3, "act": "silu"}) == 256
    for bad in (
        dict(uncached=False),
        dict(num_cu=304),
        dict(arch="gfx942"),
        dict(topk=6),
        dict(inter=2304),
    ):
        assert rule(None, m_max=256, **{**m3, **bad}) == 0
        with pytest.raises(ValueError):
            rule(256, m_max=256, **{**m3, **bad})
    with pytest.raises(ValueError):
        rule(128, m_max=256, **m3)
    # MiniMax M3 at EP4: the same rules
    ep4 = {**m3, "world": 4, "epr": 32}
    assert [rule(None, m_max=m, **ep4) for m in (1, 256, 512, 1024)] == [
        256,
        256,
        512,
        0,
    ]
    assert rule(512, m_max=32768, **ep4) == 512
    for bad in (dict(epr=16), dict(world=2, epr=64), dict(num_cu=304)):
        assert rule(None, m_max=256, **{**ep4, **bad}) == 0
        with pytest.raises(ValueError):
            rule(256, m_max=256, **{**ep4, **bad})
    wcap = S.small_window_cap
    assert wcap(None, m_max=512, world=4, epr=32, hidden=H, topk=K) == 512
    assert wcap(None, m_max=512, world=4, epr=16, hidden=H, topk=K) == 0
    # DeepSeek V4: auto takes silu with a limit; swigluoai, no limit, or a shape off the tables stays off
    for lay in DSV4:
        dw, de, dh, di, dk = lay
        v4 = dict(
            m3,
            world=dw,
            epr=de,
            hidden=dh,
            inter=di,
            topk=dk,
            act="silu",
            swiglu_limit=10.0,
        )
        assert [rule(None, m_max=m, **v4) for m in (1, 256, 512, 1024)] == [
            256,
            256,
            512,
            0,
        ]
        assert rule(512, m_max=16384, **v4) == 512
        assert rule(None, m_max=256, **{**v4, "act": "swigluoai"}) == 0
        assert rule(None, m_max=256, **{**v4, "swiglu_limit": 0.0}) == 0
        # explicit: the layout's act (silu, also without a limit); swigluoai is refused
        assert rule(256, m_max=256, **{**v4, "swiglu_limit": 0.0}) == 256
        with pytest.raises(ValueError):
            rule(256, m_max=256, **{**v4, "act": "swigluoai"})
        for bad in (
            dict(inter=2048),
            dict(topk=8),
            dict(epr=de // 2),
            dict(num_cu=304),
        ):
            assert rule(None, m_max=256, **{**v4, **bad}) == 0
            with pytest.raises(ValueError):
                rule(256, m_max=256, **{**v4, **bad})
        assert wcap(None, m_max=512, world=dw, epr=de, hidden=dh, topk=dk) == 512
    # Kimi K3: auto takes situv2, which has no limit; EP4 (224 experts a rank) is no small-path shape
    k3 = {
        **m3,
        **dict(zip(("world", "epr", "hidden", "inter", "topk"), K3)),
        "act": "situv2",
        "swiglu_limit": 0.0,
    }
    assert [rule(None, m_max=m, **k3) for m in (1, 256, 512, 1024)] == [
        256,
        256,
        512,
        0,
    ]
    assert rule(512, m_max=16384, **k3) == 512
    assert rule(None, m_max=256, **{**k3, "act": "silu"}) == 0
    for bad in (
        dict(act="swigluoai"),
        dict(world=4, epr=224),
        dict(topk=8),
        dict(uncached=False),
    ):
        with pytest.raises(ValueError):
            rule(256, m_max=256, **{**k3, **bad})
    assert (
        wcap(None, m_max=512, world=K3[0], epr=K3[1], hidden=K3[2], topk=K3[4]) == 512
    )


def test_layouts_agree():
    assert tuple(S.LAYOUTS) == tuple(C.LAYOUTS) == tuple(map(tuple, LAYOUTS))
    assert S.LAYOUT == C.LAYOUT == LAYOUTS[0] and C.LAYOUT_EP4 == EP4
    assert (C.LAYOUT_V4P8, C.LAYOUT_V41F8, C.LAYOUT_V41F4, C.LAYOUT_V4P4) == tuple(DSV4)
    assert C.LAYOUT_K3 == K3
    # small.py's copy of the activations (it imports no config)
    assert S.LAYOUT_ACT == C.LAYOUT_ACT
    assert {S.LAYOUT_ACT[lay] for lay in M3_LAYOUTS} == {"swigluoai"}
    assert {S.LAYOUT_ACT[lay] for lay in DSV4} == {"silu"}
    assert S.LAYOUT_ACT[K3] == "situv2"
    # EP8's table is the default of every entry point
    assert C.buckets(512) == C.buckets(512, LAYOUTS[0])
    assert C.kernel_kwargs(
        512, 8, swiglu_limit=7.0, act="swigluoai"
    ) == C.kernel_kwargs(512, 8, swiglu_limit=7.0, act="swigluoai", layout=LAYOUTS[0])


def test_selection_rule():
    sel = S.small_selected
    assert sel(256, 256, None) and sel(256, 256, 0) and sel(256, 256, 256)
    assert not sel(0, 256, None) and not sel(0, 256, 1)
    assert not sel(512, 4096, None) and sel(512, 4096, 512) and not sel(512, 4096, 513)


_SWITCH = re.compile(r"\b(?:MORI_)?MM_[A-Z0-9_]+\b")
#: the package files that read the environment: vendored FlyDSL / aiter helpers
_ENV_OK = {
    os.path.join("_vendor", "buffer_ops.py"),
    os.path.join("_vendor", "small", "buffer_ops.py"),
    os.path.join("_vendor", "small", "tensor_shim.py"),
}


def test_no_env_switches():
    """The op reads no environment variable (only the vendored helpers do), and neither the package, its README
    nor docs/fused-mega-moe.md names an MM_* / MORI_MM_* switch."""
    docs = os.path.join(_PKG, "..", "..", "..", "..", "docs", "fused-mega-moe.md")
    paths = [docs]
    for d, _, files in os.walk(_PKG):
        paths += [os.path.join(d, f) for f in files if f.endswith((".py", ".md"))]
    for path in paths:
        rel = os.path.relpath(path, _PKG)
        src = open(path).read()
        if path.endswith(".py") and rel not in _ENV_OK:
            assert not re.search(r"os\.environ|getenv", src), rel
        assert not _SWITCH.findall(src), (rel, sorted(set(_SWITCH.findall(src))))


@pytest.mark.parametrize("cap", [256, 512])
def test_k3_rows(cap):
    # Kimi K3: mori's own rows: its shape, BF16 rows on every rank, no per-token done counts (top-16), one protocol
    W, E, H, NI, K = K3
    rows = C.TABLES[K3][1][cap]
    assert C.buckets(cap, K3) == tuple(
        b for b in (1, 4, 8, 16, 32, 64, 128, 256, 512) if b <= cap
    )
    for b in C.buckets(cap, K3):
        kw = C.kernel_kwargs(cap, b, swiglu_limit=0.0, act="situv2", layout=K3)
        assert (
            kw["model_dim"],
            kw["inter_dim"],
            kw["experts_per_rank"],
            kw["fuse_npes"],
            kw["fuse_topk"],
        ) == (H, NI, E, W, K)
        assert (kw["fuse_mtpr"], kw["fuse_cap"], kw["fuse_scale_dim"]) == (
            cap,
            W * cap,
            H // 32,
        )
        assert kw["bf16_rows_always"] and not kw["tok_done"] and kw["tok_counters"]
        # plan_fast bit 1 holds at most 64 experts a rank
        assert not kw["plan_fast"] & 1
    assert len({C.protocol(kw) for kw in rows.values()}) == 1
    # the shared expert's units: every count has a row; workgroups of 4 waves whose rings fit two workgroups a CU; units by
    # index (take None) within the workgroups that send no token
    side = C.SIDE_ROWS[K3]
    assert set(side) == set(C.buckets(512, K3))
    for b, up in zip(sorted(side), (1, 5, 11, 23, 47, 95, 191, 383, 512)):
        assert [r[0] for r in side[b]] == sorted(r[0] for r in side[b])
        assert side[b][-1][0] >= up
        for top, g1, g2, take in side[b]:
            assert take is None or (g1 and take[0] >= 0 and take[1] in (0, 1))
            for t, K, cols in ((g1, 7168, 2 * 6144), (g2, 6144, 7168)):
                if t is None:
                    continue
                bm, bn, kc, st, mw, nw, kw, ks = (*t, 1)[:8]
                assert mw * nw * kw == 4 and st * (bm + bn) * kc * 2 * kw <= 72 << 10
                assert K % (ks * kw * kc) == 0 and cols % bn == 0
                units = -(-top // bm) * (cols // bn) * ks
                assert take or units <= 511 - min(
                    top, C.TABLES[K3][1][512][b]["num_dispatch_cu"]
                )


@pytest.mark.parametrize("layout", LAYOUTS[:-1])
@pytest.mark.parametrize("cap", [256, 512])
def test_bucket_table(cap, layout):
    W, E, H, NI, K = layout
    m3 = layout in M3_LAYOUTS
    rows = C.TABLES[layout][1][cap]
    aiter_buckets = tuple(b for b in (1, 4, 8, 16, 32, 64, 128, 256, 512) if b <= cap)
    assert tuple(sorted(rows)) == aiter_buckets
    # mori's extra buckets, {bucket: the bucket whose build it runs}, routed and shared: EP8 cap 512's 176 and EP4's
    # 192 (routed only) on bucket 128's; at capacity 512, M3 EP8 416 / V4 Pro EP8 370 routed, M3 EP4 384 both and M3
    # EP8 / V4 Pro EP4 385, V4 Pro EP8 448 shared on bucket 512's, V4 Pro EP8 258 / 340 / 366 routed on bucket 256's,
    # V4.1 Flash EP4 66 shared on bucket 128's
    ro = {
        (M3_LAYOUTS[0], 512): {176: 128, 416: 512},
        (EP4, 256): {192: 128},
        (EP4, 512): {192: 128, 384: 512},
        (V4P8, 512): {258: 256, 340: 256, 366: 256, 370: 512},
    }
    sh = {
        (M3_LAYOUTS[0], 512): {176: 128, 385: 512},
        (EP4, 512): {384: 512},
        (V4P8, 512): {448: 512},
        (V41F4, 512): {66: 128},
        (V4P4, 512): {385: 512},
    }
    extra, sh_extra = ro.get((layout, cap), {}), sh.get((layout, cap), {})
    assert (
        C._extra(cap, layout, False) == extra
        and C._extra(cap, layout, True) == sh_extra
    )
    assert C._extra(cap, layout) == {**extra, **sh_extra}
    assert C.buckets(cap, layout) == tuple(sorted({*aiter_buckets, *extra}))
    assert C.buckets(cap, layout, True) == tuple(sorted({*aiter_buckets, *sh_extra}))
    tuned = layout != V4P4
    for b, kw in rows.items():
        # aiter's capacity-512 V4.1 Flash EP8 buckets 256 / 512: 512 combine reducers
        red = 512 if (layout, cap) == (V41F8, 512) and b >= 256 else 256
        assert (
            kw["fuse_mtpr"] == cap
            and kw["fuse_cap"] == W * cap
            and kw["fused"] == (256, 256, W * cap, red)
        )
        assert (
            kw["model_dim"],
            kw["inter_dim"],
            kw["experts_per_rank"],
            kw["fuse_npes"],
            kw["fuse_topk"],
        ) == (H, NI, E, W, K)
        assert (
            kw["fuse_scale_dim"] == H // 32
            and kw["num_cu"] == 256
            and kw["grid_mult"] <= 2
        )
        # aiter's _small_m_block_m: 32-row m-tiles up to 128 tokens an EP group
        assert kw["sort_block_m"] == (32 if b * W <= 128 else 64)
        assert kw["tok_done"] == (tuned and b <= 4) and kw["tok_counters"] == tuned
        # M3: BF16 rows always; DSv4: BF16 rows but FP8 from a rank with many rows (aiter's rule)
        assert kw.get("bf16_rows_always", False) == m3
        # aiter's shared-mode keys are no routed compile kwargs
        assert not {"shared_dispatch_cu", "shared_tile", "shared_dispatch_xcd"} & set(
            kw
        )
    # one launch protocol per capacity
    assert (
        len(
            {
                (
                    bool(kw["direct_done"]),
                    kw["tok_counters"],
                    kw["bf16_head_tokens"],
                    kw["local_counts"],
                )
                for kw in rows.values()
            }
        )
        == 1
    )
    if m3:
        assert rows[64] == rows[256]  # one kernel
        assert rows[128]["b_nt"] == 0 and rows[128]["g2_early"] == (2, 2)
    act0 = "swigluoai" if m3 else "silu"
    assert rows[1]["act"] == act0 and rows[1]["swiglu_limit"] == (7.0 if m3 else 10.0)
    kw = C.kernel_kwargs(cap, 1, swiglu_limit=10.0, act="silu", layout=layout)
    assert kw["act"] == "silu" and kw["swiglu_limit"] == 10.0
    # kwargs order kept (aiter's _launcher order), mori's knobs after
    assert list(kw)[: len(rows[1])] == list(rows[1])


def test_dsv4_rows():
    """Spot values of aiter's DSv4 small tunes (aiter 0832c584ee mega_moe_config.py)."""

    def row(layout, cap, b):
        return C.TABLES[layout][1][cap][b]

    for cap in (256, 512):
        # V4 Pro EP8: _V4_PRO_EP8_SMALL_KNOBS over the V4.1 Flash EP8 tune
        assert (
            row(V4P8, cap, 1)["g2_steal"] and row(V4P8, cap, 4)["num_dispatch_cu"] == 96
        )
        assert row(V4P8, cap, 32)["g2_steal"] and row(V4P8, cap, 32)["en_order"] == 7
        p256 = row(V4P8, cap, 256)
        assert (p256["n_major"], p256["comb_fp8_flat"], p256["g2_wide_fp8"]) == (
            2,
            True,
            True,
        )
        # V4.1 Flash EP4: 32-row m-tiles and 32 producers in bucket 32
        f32 = row(V41F4, cap, 32)
        assert (f32["sort_block_m"], f32["num_dispatch_cu"], f32["head_uniform"]) == (
            32,
            32,
            True,
        )
        # V4 Pro EP4: _fused_config's base rows (aiter serves it staged only)
        assert not any(row(V4P4, cap, b).get("en_order") for b in C.buckets(cap, V4P4))
        assert C.TABLES[V4P4][0][cap] == (False, False, 0, False)
    p512 = row(V4P8, 512, 512)
    assert p512["g1_pair"] and p512["n_major_halves"] and p512["g2_early"] == (2, 12)
    assert p512["comb_hot_reducers"] == 512
    # V4.1 Flash EP8 capacity 512: local counts in every bucket, comb_flag_first in buckets 256 / 512 only
    assert C.TABLES[V41F8][0] == {
        256: (True, True, 4, False),
        512: (True, True, 4, True),
    }
    for b in C.buckets(512, V41F8):
        kw = row(V41F8, 512, b)
        assert kw["local_counts"] and kw["prod_cnt_first"] and kw["g2_spread"]
        assert kw.get("comb_flag_first", False) == (b >= 256)
    assert (
        row(V41F8, 512, 512)["g1_pair"] == 2
        and row(V41F8, 512, 512)["sh_slice_w"] == 60
    )
    assert not any(
        row(V41F8, 256, b).get("local_counts") for b in C.buckets(256, V41F8)
    )
    # the shared-mode keys, for the shared mode
    sh = {
        "shared_dispatch_cu": 160,
        "shared_tile": (128, 64, 128),
        "shared_dispatch_xcd": True,
    }
    assert C.SH_AITER_ROWS[V41F8] == {512: {256: sh, 512: sh}}
    assert not any(C.SH_AITER_ROWS[lay] for lay in (V4P8, V41F4, V4P4))


@pytest.mark.parametrize("layout", LAYOUTS[:-1])
@pytest.mark.parametrize("cap", [256, 512])
def test_overrides(cap, layout):
    # mori's overrides on top of aiter's table
    def kw_of(b):
        return C.kernel_kwargs(cap, b, swiglu_limit=7.0, act="swigluoai", layout=layout)

    _, table, ovr = C.TABLES[layout]
    if layout in DSV4:
        # DSv4: mori's knobs on aiter's rows; each orders, caches or fences
        # the same math, so the outputs stay aiter's
        same_math = {
            *C.EXTRA_KWARGS,
            *C.DEFAULT_KWARGS,
            "fused",
            "num_dispatch_cu",
            "local_counts",
            "prod_cnt_first",
            "g2_spread",
            "stream_w",
            "n_major",
            "n_major_halves",
            "g1_pair",
            "g2_steal",
        }
        for b in C.buckets(cap, layout):
            if b not in table[cap]:
                # an extra bucket runs its source's row
                assert kw_of(b) == kw_of(C._extra(cap, layout)[b])
                continue
            own = ovr.get(cap, {}).get(b, {})
            assert set(own) <= same_math, (b, set(own) - same_math)
            assert all(table[cap][b].get(k, 0) != v for k, v in own.items())
            assert kw_of(b) == {
                **table[cap][b],
                **own,
                "swiglu_limit": 7.0,
                "act": "swigluoai",
            }
        if layout in (V4P8, V41F8) and cap == 512:
            # bucket 512: 128-row GEMM1 pairs over streamed weights
            assert kw_of(512)["pair_plan"] & 1 and kw_of(512)["stream_w"]
        if layout == V4P4:
            # V4 Pro EP4 (aiter's untuned rows, no token counters): the lean fences, two W2 steps in flight in
            # buckets 1 / 4, the W2-scale touch in 8-256
            lean = {"plan_fast": 2, "prod_lean": True, "comb_lean": 3}
            w2s = {"w2s_touch": 3}
            assert {b: o for b, o in ovr[cap].items()} == {
                b: {
                    **lean,
                    **({"g2_pf": 2} if b in (1, 4) else w2s if b <= 256 else {}),
                }
                for b in C.buckets(cap, V4P4)
            }
        return
    assert kw_of(128)["b_nt"] == 3
    # the arrive dispatch: every producer sends the headers and arrival words, buckets 8 up read them
    assert all(
        kw_of(b)["arrive"] == (1 if b <= 4 else 3) for b in C.buckets(cap, layout)
    )
    pairs = {b for b in C.buckets(cap, layout) if kw_of(b).get("pair_plan")}
    assert (
        pairs
        == {
            (M3_LAYOUTS[0], 256): {256},
            (M3_LAYOUTS[0], 512): {256, 416, 512},
            (EP4, 256): set(),
            (EP4, 512): {512},
        }[(layout, cap)]
    )
    # 128-column GEMM2 units
    assert {b for b in C.buckets(cap, layout) if kw_of(b)["fused"][0] == 128} == {
        (M3_LAYOUTS[0], 256): {128, 256},
        (M3_LAYOUTS[0], 512): {128, 176, 256},
        (EP4, 256): {64, 256},
        (EP4, 512): {64, 256, 384, 512},
    }[(layout, cap)]
    for b in (1, 4):
        assert (kw_of(b)["g2_pf"], kw_of(b)["g1_sk"], kw_of(b)["g1_sk_alt"]) == (
            3,
            4,
            True,
        )
    # two W2 steps in flight in bucket 128: EP8 cap 512 and EP4
    assert kw_of(128).get("g2_pf") == (2 if (layout == EP4 or cap == 512) else None)
    if layout == EP4:
        # the producers take each XCD slice's first m-tiles (g1_rev); bucket 128 = bucket 64 + g_deal, two W2 steps and
        # 256 columns
        assert all(kw_of(b)["g1_rev"] == 64 for b in (64, 128, 256))
        assert kw_of(128) == {
            **kw_of(64),
            "g_deal": 1,
            "g2_pf": 2,
            "fused": (256, *kw_of(64)["fused"][1:]),
        }
    else:
        assert not any(kw_of(b).get("g1_rev") for b in C.buckets(cap, layout))
        assert not any(kw_of(b).get("front_split") for b in C.buckets(cap, layout))
    for b in C.buckets(cap, layout):
        src = C._extra(cap, layout).get(b, b)
        kw, row = kw_of(b), table[cap][src]
        own = ovr[cap].get(b, {}) if src != b else {}
        if src != b:
            assert kw == {**kw_of(src), **own}
        # aiter's kwargs in aiter's order, then mori's
        assert list(kw)[: len(row)] == list(row)
        assert set(kw) - set(row) <= {*C.EXTRA_KWARGS, *C.DEFAULT_KWARGS}
        assert {k for k in kw if k not in row or kw[k] != row[k]} <= set(
            ovr[cap].get(src, {})
        ) | set(own)
    # EP4: aiter's producer CTAs (not EP8's extra ones)
    if layout == EP4:
        assert all(kw_of(b)["num_dispatch_cu"] <= 224 for b in C.buckets(cap, layout))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("cap", [256, 512])
def test_protocol_knobs(cap, layout):
    # the flag / fence knobs are kept equal in every bucket, also at coh 0 (rank-local ones excepted)
    rows = [
        C.kernel_kwargs(cap, b, swiglu_limit=7.0, act="swigluoai", layout=layout)
        for b in C.buckets(cap, layout)
    ]
    assert len({C.protocol(kw) for kw in rows}) == 1
    # PROTOCOL is aiter's; OVERRIDES drop V4.1 Flash EP8 capacity 512's local counts in every bucket
    head = C.TABLES[layout][0][cap]
    if (layout, cap) == (V41F8, 512):
        head = head[:3] + (False,)
    assert C.protocol(rows[0])[:4] == head
    assert set(C.PROTOCOL_KWARGS) <= set(C.EXTRA_KWARGS)
    assert set(C.RANK_LOCAL_KWARGS) <= set(C.PROTOCOL_KWARGS)
    coh0 = [{**kw, **C.coh0_kwargs(kw)} for kw in rows]
    assert len({C.protocol(kw) for kw in coh0}) == 1
    assert not any(kw.get("prod_lean") or kw.get("comb_lean", 0) & 1 for kw in coh0)


def test_rank_local_protocol():
    # comb_flag_first orders a rank's own counter reset against its publish: free per bucket with double-buffered
    # counters (aiter's V4.1 Flash EP8 capacity-512 rows), a protocol field without them
    kw = dict(C.TABLES[V41F8][1][512][128])
    assert kw["tok_counters"] and not kw.get("comb_flag_first")
    assert C.protocol({**kw, "comb_flag_first": True}) == C.protocol(kw)
    assert C.protocol({**kw, "plan_fast": 2}) != C.protocol(kw)
    single = {**kw, "tok_counters": False}
    assert C.protocol({**single, "comb_flag_first": True}) != C.protocol(single)


def test_default_coh():
    want = {
        M3_LAYOUTS[0]: (1, 1),
        EP4: (1, 1),
        V4P8: (1, 1),
        V41F8: (1, 1),
        V41F4: (1, 1),
        V4P4: (1, 1),
        K3: (1, 1),
    }
    for layout, (c256, c512) in want.items():
        assert (C.default_coh(256, layout), C.default_coh(512, layout)) == (c256, c512)
        for cap in (256, 512):
            wide = any(
                kw.get("g2_wide_fp8") for kw in C.TABLES[layout][1][cap].values()
            )
            assert C.wide_fp8(cap, layout) == wide
            assert C.default_coh(cap, layout) == C.COH.get(layout, 0)
    # wide FP8 rows (written through at coh >= 1): V4 Pro EP8 at both caps, V4.1 Flash EP8 at 512
    assert {
        (lay, cap) for lay in LAYOUTS for cap in (256, 512) if C.wide_fp8(cap, lay)
    } == {
        (V4P8, 256),
        (V4P8, 512),
        (V41F8, 512),
    }
    assert set(C.COH) == set(M3_LAYOUTS) | set(C.COH_DSV4) | {K3}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("cap", [256, 512])
def test_prod_early_bound(cap, layout):
    extra = C._extra(cap, layout, False)
    # prod_early bit 4 gives every token of a launch its own producer CTA: num_dispatch_cu >= the bucket's largest T
    for b in C.buckets(cap, layout):
        kw = C.kernel_kwargs(cap, b, swiglu_limit=7.0, act="swigluoai", layout=layout)
        assert max(
            t
            for t in range(1, cap + 1)
            if C.nearest_token_bucket(t, C.buckets(cap, layout)) == b
        ) == C.max_tokens(cap, b, layout)
        if kw.get("prod_early", 0) & 4:
            assert kw["num_dispatch_cu"] >= C.max_tokens(cap, b, layout)
        C.check_kwargs(cap, b, kw, layout)
    kw = C.kernel_kwargs(cap, cap, swiglu_limit=7.0, act="swigluoai")
    with pytest.raises(ValueError, match="prod_early bit 4"):
        C.check_kwargs(cap, cap, {**kw, "prod_early": 7})
    tops = {b: C.max_tokens(cap, b, layout) for b in (1, 128, *extra, cap)}
    want = {
        (M3_LAYOUTS[0], 512): {128: 151, 176: 215, 416: 463},
        (EP4, 256): {128: 159, 192: 223},
        (EP4, 512): {128: 159, 192: 223, 384: 447},
        (V4P8, 512): {258: 298, 340: 352, 366: 367, 370: 440},
    }
    assert tops == {1: 2, 128: 191, cap: cap, **want.get((layout, cap), {})}
    assert C.max_tokens(cap, 128, layout, shared=True) == (151 if 176 in extra else 191)
    sh_want = {
        (M3_LAYOUTS[0], 512): {256: 320, 385: 448},
        (V4P8, 512): {256: 351, 448: 479},
        (V41F4, 512): {64: 64, 66: 96},
        (V4P4, 512): {256: 320, 385: 448},
    }
    for b, top in sh_want.get((layout, cap), {}).items():
        assert C.max_tokens(cap, b, layout, shared=True) == top


def test_config_kwargs_are_kernel_kwargs():
    # every kwarg config passes is a keyword of the vendored compile function (SmallPath raises otherwise)
    import ast

    with open(os.path.join(_PKG, "_vendor", "small", "kernel.py")) as f:
        tree = ast.parse(f.read())
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "compile_mega_moe_stage1"
    )
    args = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    assert set(C.EXTRA_KWARGS) <= args
    for layout in C.LAYOUTS:
        for cap in C.caps(layout):
            for b in C.buckets(cap, layout):
                kw = C.kernel_kwargs(
                    cap, b, swiglu_limit=7.0, act="swigluoai", layout=layout
                )
                assert set(kw) <= args, (cap, b, set(kw) - args)


def test_nearest_bucket():
    bl = C.buckets(256)
    got = {
        t: C.nearest_token_bucket(max(t, 1), bl)
        for t in (0, 1, 2, 3, 5, 6, 11, 12, 23, 24, 47, 48, 95, 96, 191, 192, 256)
    }
    assert got == {
        0: 1,
        1: 1,
        2: 1,
        3: 4,
        5: 4,
        6: 8,
        11: 8,
        12: 16,
        23: 16,
        24: 32,
        47: 32,
        48: 64,
        95: 64,
        96: 128,
        191: 128,
        192: 256,
        256: 256,
    }
    assert C.nearest_token_bucket(512, C.buckets(512)) == 512
    with pytest.raises(ValueError):
        C.nearest_token_bucket(0, bl)


def test_shared_format():
    # the shared expert's dense format: M3 1x32, V4.1 Flash 32x32 blocks, V4 Pro 128x128 blocks + group-128 quants
    assert set(C.SH_FORMAT) == set(LAYOUTS) - {K3}
    assert all(C.SH_FORMAT[lay] == ("1x32", 32) for lay in M3_LAYOUTS)
    assert C.SH_FORMAT[V41F8] == C.SH_FORMAT[V41F4] == ("32x32", 32)
    assert C.SH_FORMAT[V4P8] == C.SH_FORMAT[V4P4] == ("128x128", 128)


def _shared_bucket(cap, b, layout):
    """A shared-mode bucket's kwargs as SmallPath assembles them (no env knobs, no shared tiles)."""
    kw = C.kernel_kwargs(cap, b, swiglu_limit=10.0, act="silu", layout=layout)
    row = C.TABLES[layout][1][cap][C._extra(cap, layout).get(b, b)]
    for bb, keys in C.SH_AITER_KEYS.get(layout, {}).items():
        for k in keys:
            if bb in (0, b) and k in kw:
                if k in row:
                    kw[k] = row[k]
                else:
                    kw.pop(k)
    # shared_kwargs' rows without its tiles (shared_expert.py needs FlyDSL)
    kw.update(C.SH_CAP_KWARGS.get(layout, {}).get(cap, {}).get(b, {}), tok_done=False)
    kw.update(C.SH_KWARGS.get(layout, {}).get(b, {}))
    return kw


@pytest.mark.parametrize("layout", LAYOUTS[:-1])
@pytest.mark.parametrize("cap", [256, 512])
def test_shared_rows(cap, layout):
    # every shared bucket can take the shared units: none of the keys the kernel refuses next to them, one protocol;
    # the routed rows' keys exist for the routed-only variant
    proto = set()
    for b in C.buckets(cap, layout, shared=True):
        kw = _shared_bucket(cap, b, layout)
        assert not any(
            kw.get(k) for k in ("front_split", "w2s_touch", "g1_hand", "g_deal")
        ), (b, kw)
        assert not kw["tok_done"], (b, kw)
        proto.add(C.protocol(kw))
    assert len(proto) == 1, proto
    assert set(C.SH_ROUTED_KEYS) >= {"tok_done", "pg_touch", "w2s_touch"}
    own = C.SH_ROUTED_ROWS.get(layout, {}).get(cap, {})
    assert set(own) <= set(C.buckets(cap, layout, shared=True))
    assert {k for row in own.values() for k in row} <= set(C.SH_ROUTED_KEYS)


@pytest.mark.parametrize("cap", [256, 512])
def test_shared_tall_rows(cap):
    # MXFP8 weights, unsplit K: the 128-row tile with its rings, the same protocol; producers on whole XCDs take no
    # claims by shard or by the free CTA's index and send no rows early
    for lay, rows in C.SH_TALL_ROWS.items():
        assert set(rows) <= set(C.buckets(512, lay, shared=True))
        for b in set(rows) & set(C.buckets(cap, lay, shared=True)):
            row = _shared_bucket(cap, b, lay)
            kw = {**row, **rows[b]}
            assert kw["v41_shared_tile"][0] == 128
            assert kw["v41_sh_ring"] == C._SH_RING_128 and kw["grid_mult"] == 2
            assert C.protocol(kw) == C.protocol(row)
            if kw.get("sh_prod_xcd"):
                assert kw["num_dispatch_cu"] % 32 == 0, (b, kw)
                assert not (kw["sh_shard"] or kw["sh_xq_fix"]), (b, kw)
                assert not int(kw.get("prod_early", 0)) & 1, (b, kw)


def test_dsv4_shared_cap_rows():
    # per-capacity shared rows: 128-row tiles with aiter's rings, keys the routed-only variant drops; M3 keeps one
    # turn of producer-free CTAs
    assert all(C.SH_FREE.get(lay, 1) == 1 for lay in M3_LAYOUTS)
    for lay, by_cap in C.SH_CAP_KWARGS.items():
        for cap, rows in by_cap.items():
            for b, kw in rows.items():
                assert set(kw) - {"num_dispatch_cu", "pg_touch"} <= set(
                    C.SH_ONLY_KWARGS
                ), (lay, b)
                if kw.get("v41_shared_tile", (0,))[0] == 128:
                    assert kw["v41_sh_ring"] == C._SH_RING_128, (lay, b)
    # the routed + dense token ranges: shared-expert layouts, inside every capacity
    for lay, ranges in C.SH_DENSE_TOKENS.items():
        assert lay in DSV4 or lay in (C.LAYOUT, C.LAYOUT_EP4)
        for lo, hi in ranges:
            assert 1 <= lo <= hi <= min(C.caps(lay)), (lay, lo, hi)


def test_shared_extra_buckets():
    # a shared-only extra bucket runs its source's shared row (when GEMM2 starts is its own) and front rows
    for lay, by_cap in C.SH_EXTRA_BUCKETS.items():
        fr = C.front_rows(lay, True)
        for cap, extra in by_cap.items():
            for b, src in extra.items():
                assert b not in C.buckets(cap, lay) and b in C.buckets(cap, lay, True)
                row, own = _shared_bucket(cap, src, lay), _shared_bucket(cap, b, lay)
                assert {**own, "g2_early": 0} == {**row, "g2_early": 0}
                assert fr.get(b) == fr.get(src)
