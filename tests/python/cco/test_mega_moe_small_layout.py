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
"""CPU checks of MegaMoE's tables: ``warmup()`` reaches every big-path build a call can choose; on the small path every
token count lands in a bucket that holds it, the buckets' settings are the kernel's keywords, the window's regions do
not overlap, and the capacity rule refuses the shapes the tables do not cover; the op reads no environment switches.

Loads ``layouts.py``, ``tuning.py``, ``small_config.py`` and ``small.py`` without the package: no GPU, torch or built
mori.
"""

import ast
import importlib
import itertools
import os
import re
import sys
import types

import pytest

_PKG = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "python", "mori", "ops", "mega_moe"
)


# the package without mega_moe/__init__
_pkg = types.ModuleType("mm_pkg")
_pkg.__path__ = [_PKG]
sys.modules["mm_pkg"] = _pkg
L = importlib.import_module("mm_pkg.layouts")
T = importlib.import_module("mm_pkg.tuning")
C = importlib.import_module("mm_pkg.small_config")
S = importlib.import_module("mm_pkg.small")
#: the most tokens of a merging call (receive_layout.MERGE_MAX_TOKENS)
_MERGE_TO = 1 << 14
_LAYOUTS = pytest.mark.parametrize("layout", list(L.NAMES), ids=list(L.NAMES.values()))
#: tokens a rank per pass, bf16 / fp8 rows (docs/fused-mega-moe.md)
_PASS = {
    L.MINIMAX_M3_EP8: (16384, 16384),
    L.MINIMAX_M3_EP4: (16384, 32768),
    L.V41_FLASH_EP8: (8192, 16384),
    L.V41_FLASH_EP4: (8192, 32768),
    L.V4_PRO_EP8: (8192, 8192),
    L.V4_PRO_EP4: (8192, 16384),
    L.KIMI_K3_EP8: (4096, 4096),
}
_CAPS = pytest.mark.parametrize("cap", C.CAPACITIES)
#: aiter's u32 bound on the token-row regions
_TOKEN_REGION_END = (1 << 31) - (1 << 16)


@_LAYOUTS
@_CAPS
def test_window_regions(cap, layout):
    """Each region starts 256-aligned past the previous one's end; tok_done sits at one offset from every peer's
    comb_inp; the token rows fit aiter's u32 offsets."""
    W, E, H, _, K = layout
    lay = S.small_window_layout(layout, cap)
    slots = W * cap
    meta = 2 * E * slots + 256
    need = dict(
        rows=slots * H, scales=slots * H // 32, srcmap=4 * meta, wts=4 * meta, running=8 * E * W, count_done=8 * W,
        comb_inp=cap * K * 2 * H, tok_done=8 * cap, xdb=8 * W,
    )  # fmt: skip
    if E <= C.ARRIVE_MAX_EPR:
        need.update(headers=8 * W * E, arrived=8 * E * slots)
    offs = [lay[n] for n in need] + [lay["total"]]
    assert offs == sorted(offs) and offs[0] == 0 and lay["total"] % 256 == 0
    for n, a, b in zip(need, offs, offs[1:]):
        assert a % 256 == 0 and need[n] <= b - a < need[n] + 256, n
    assert (
        S.small_window_bytes(layout, cap) == lay["total"]
        and S.small_window_bytes(layout, 0) == 0
    )
    assert need["rows"] <= _TOKEN_REGION_END and H % 512 == 0


def test_cap_rule_within_window_rule():
    """Wherever the constructor takes a small path, ``window_bytes_for`` sized its window."""
    on = 0
    for world, epr, hidden, inter, topk in itertools.product((4, 8), (16, 32, 48, 96, 112), (3584, 5120, 6144, 7168),
                                                             (2304, 3072), (4, 6, 16)):  # fmt: skip
        for m_max, small, act, limit, arch, num_cu, unc, b16, shared in itertools.product(
            (1, 256, 512, 1024, 16384), (None, 0, 256, 512, 1024), ("silu", "swigluoai", "situv2"), (0.0, 7.0),
            ("gfx950", "gfx942"), (256, 304), (True, False), (True, False), (True, False),
        ):  # fmt: skip
            layout = L.Layout(world, epr, hidden, inter, topk)
            try:
                cap = S.small_cap_rule(small, layout, m_max=m_max, act=act, swiglu_limit=limit, arch=arch,
                                       num_cu=num_cu, uncached=unc, b16=b16, shared=shared)  # fmt: skip
            except ValueError:
                assert small, (small, layout)
                continue
            if cap:
                on += 1
                assert S.small_window_cap(small, layout, m_max, b16, shared) == cap
                # the inter that window_bytes_for may not know
                assert (
                    S.small_window_cap(
                        small, layout._replace(inter=0), m_max, b16, shared
                    )
                    >= cap
                )
    assert on


def test_cap_rule_refusals():
    """Automatic: the layout's own capacity at any m_max; an explicit one the tables do not cover raises."""
    ok = dict(
        act="swigluoai",
        swiglu_limit=7.0,
        arch="gfx950",
        num_cu=256,
        uncached=True,
        b16=True,
        shared=True,
    )
    m3 = L.MINIMAX_M3_EP8

    def rule(small, m_max=256, layout=m3, **kw):
        return S.small_cap_rule(small, layout, m_max=m_max, **{**ok, **kw})

    assert [rule(None, m) for m in (1, 256, 512)] == [256, 256, 512]
    assert T.small_top(m3, True, True, 1 << 14) > 512
    assert rule(None, 1024) == rule(None, 1 << 14) == 1024
    assert rule(0) == 0 and rule(512, 4096) == 512
    k3 = dict(layout=L.KIMI_K3_EP8, act="situv2")
    assert rule(None, 4096, **k3) == rule(512, 4096, **k3) == 512
    with pytest.raises(ValueError):
        rule(1024, 4096, **k3)
    bad = [
        dict(uncached=False), dict(num_cu=304), dict(arch="gfx942"), dict(layout=m3._replace(topk=6)),
        dict(layout=m3._replace(inter=2304)), dict(layout=m3._replace(epr=32)), dict(layout=m3._replace(world=4)),
        dict(layout=L.KIMI_K3_EP8._replace(world=4, epr=224), act="situv2"), dict(layout=L.V41_FLASH_EP8),
    ]  # fmt: skip
    for kw in bad:
        assert rule(None, **kw) == 0, kw
        with pytest.raises(ValueError):
            rule(256, **kw)
    with pytest.raises(ValueError):
        rule(128)


@_LAYOUTS
@_CAPS
@pytest.mark.parametrize("shared", [False, True], ids=["routed", "shared"])
def test_every_token_count_has_a_bucket(cap, layout, shared):
    """A rank's T goes to the nearest bucket; ``prod_early`` 2 has a producer for each token of the bucket's calls."""
    if shared and layout not in C.SHARED:
        pytest.skip("no shared expert in the launch")
    bl = C.buckets(cap)
    assert list(bl) == sorted(bl) and bl[0] == 1 and bl[-1] == min(cap, 512)
    kws = {b: C.kernel_kwargs(layout, cap, b, ksplit=int(shared)) for b in bl}
    got = [C.nearest_bucket(t, bl) for t in range(1, cap + 1)]
    assert all(kws[b]["most_tok"] == cap - got[::-1].index(b) for b in bl)
    for t in range(1, cap + 1):
        b = got[t - 1]
        assert abs(b - t) == min(abs(c - t) for c in bl), (t, b)
        assert kws[b]["prod_early"] < 2 or t <= kws[b]["producers"], (t, b)


def test_settings_are_kernel_keywords():
    """The tables' settings and the op's are together the keywords of ``compile_small_kernel``."""
    with open(os.path.join(_PKG, "_vendor", "small", "kernel.py")) as f:
        tree = ast.parse(f.read())
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "compile_small_kernel"
    )
    op = {
        *("act", "swiglu_limit", "swiglu_alpha", "situ_betas", "bf16_rows"),
        *("peer_off", "sh_rec", "side", "side_take"),
    }
    args = {a.arg for a in fn.args.args + fn.args.kwonlyargs} - op
    for shared, table in enumerate((C.ROUTED, C.SHARED)):
        for layout, cap in itertools.product(table, C.CAPACITIES):
            for b in C.buckets(cap):
                for ks, fp4 in ((1, False), (2, False), (1, True))[: 3 * shared] or (
                    (0, False),
                ):
                    kw = C.kernel_kwargs(layout, cap, b, ksplit=ks, fp4=fp4)
                    assert set(kw) == args, (layout, cap, b)


@_LAYOUTS
@_CAPS
def test_token_counts_agree(cap, layout):
    """The ranks of a call run different buckets: those that count a token's returned rows (``tok_done``) cut GEMM2
    alike, so a count means the same at every rank."""
    cols = {
        kw["g2_cols"]
        for shared in range(1 + (layout in C.SHARED))
        for b in C.buckets(cap)
        if (kw := C.kernel_kwargs(layout, cap, b, ksplit=shared))["tok_done"]
    }
    assert len(cols) <= 1


_SWITCH = re.compile(r"\b(?:MORI_)?MM_[A-Z0-9_]+\b")
#: the package file that reads the environment (FlyDSL's own FLYDSL_GPU_ARCH)
_ENV_OK = {os.path.join("_vendor", "buffer_ops.py")}


def test_no_env_switches():
    """Only the vendored buffer helpers read the environment, and neither the package, its README nor
    docs/fused-mega-moe.md names an MM_* / MORI_MM_* switch."""
    paths = [os.path.join(_PKG, "..", "..", "..", "..", "docs", "fused-mega-moe.md")]
    for d, _, files in os.walk(_PKG):
        paths += [os.path.join(d, f) for f in files if f.endswith((".py", ".md"))]
    for path in paths:
        rel = os.path.relpath(path, _PKG)
        with open(path) as f:
            src = f.read()
        if path.endswith(".py") and rel not in _ENV_OK:
            assert not re.search(r"os\.environ|getenv", src), rel
        assert not _SWITCH.findall(src), (rel, sorted(set(_SWITCH.findall(src))))


def _spans(b, lo, top):
    """The spans of ``max_tokens`` in [lo, top] that :meth:`Builds.of` cannot tell apart: it reads ``max_tokens`` through
    the tuning's early-GEMM2 spans and threshold, the merge's span, and a rank's load (its tokens, or 3/4 of
    ``max_tokens``) and whether that load is ``max_tokens``."""
    t = b.tuning
    cuts = {s.lo for s in t.early} | {s.hi + 1 for s in t.early} | {lo, top + 1}
    if b.early_from:
        cuts.add(b.early_from)
    if b.merge:
        cuts |= {b.merge.lo, b.merge_to + 1}
    cuts = sorted(c for c in cuts if lo <= c <= top + 1)
    return list(zip(cuts, (c - 1 for c in cuts[1:])))


@_LAYOUTS
@pytest.mark.parametrize("b16", [True, False], ids=["bf16", "fp8"])
@pytest.mark.parametrize("shared", [False, True], ids=["routed", "shared"])
def test_warmup_reaches_every_build(layout, b16, shared):
    """For every (tokens, max_tokens) of a call with or without a small path (``lo``: the smallest ``max_tokens`` of the
    big path), the build of ``of()`` is one ``warm_calls()`` reaches: no call compiles after ``warmup()``.
    """
    top = _PASS[layout][0 if b16 else 1]
    b = T.Builds(layout, b16, m_max=top, max_tok=top, num_cu=256, comb_blocks=512, fits64=True, fits_narrow=True,
                 merge_to=_MERGE_TO, uncached=True, shared=shared)  # fmt: skip
    for lo in (1, T.small_top(layout, b16, shared, top) + 1):
        warm = {b.of(t, mt) for t, mt in b.warm_calls(lo)}
        miss = [t for t in range(1, top + 1) if b.of(t, None) not in warm]
        for a, z in _spans(b, lo, top):
            for load in range(max(1, a * 3 // 4), z + 1):
                # the calls of this load in the span: max_tokens from max(a, load) to the most whose 3/4 is the load
                first, last = max(a, load), min(z, (16 * load + 15) // 12)
                for mt in {first, first + 1, last} & set(range(first, last + 1)):
                    if b.of(load, mt) not in warm:
                        miss.append((load, mt))
        assert not miss, (lo, len(miss), miss[:8])
