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
"""The cco fusion hooks: the host helpers, the walks' and tails' arithmetic, the
signatures, and the device hooks against them.

The hooks live in the device bitcode (``src/cco/device/cco_fusion_hooks.hpp``).
This file mirrors their index arithmetic in Python and checks what the fused ops
rely on: every walk visits each tile once, in the order its op needs; every
counter's target is the number of tiles that count on it, so the last arrival
posts; and the chunk plan finds every row tile's chunk. It holds the registry
(ops.py) to the C++ signatures and the ABI version to both, and checks the
keyword binding. With a GPU and the SDMA bitcode, a Triton kernel evaluates the
device hooks over whole grids and must agree with the mirrors, and hooks built
from a changed copy of the source run next to the installed ones, in Triton and
FlyDSL kernels of one process.
"""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mori.cco.device import fusion, fusion_abi
from mori.cco.device.ops import FUSION_ABI_VERSION

# ---- mirrors of the pure hooks (cco_fusion_hooks.hpp) ----


def gemm_ar_tile(linear, nb, ws, rank, mtpp):
    """cco_fusion_gemm_ar_tile_m / _n: destination-rotated, chunk-major."""
    rest = linear // nb
    return ((rest % ws + rank) % ws) * mtpp + rest // ws, linear % nb


def rowmajor_tile(linear, nb):
    return linear // nb, linear % nb


def gemm_a2a_tile(linear, nbp, ws, rank, stripe):
    """cco_fusion_gemm_a2a_tile_m / _n: stripe, destination (rotated), shard, row."""
    s = min(stripe, nbp)
    rest = linear // s
    m = linear // s // ws // (nbp // s)
    n = ((rest % ws + rank) % ws) * nbp + ((rest // ws) % (nbp // s)) * s + linear % s
    return m, n


def ag_gemm_tile(t, local_tiles, nb, mtpc, ws, rank, mt_local):
    """cco_fusion_ag_gemm_tile_m / _n: own rows first, then (chunk, source)."""
    if t < local_tiles:
        return rank * mt_local + t // nb, t % nb
    rest = (t - local_tiles) // nb
    k = rest // mtpc
    src = (rank + 1 + k % (ws - 1)) % ws
    m = src * mt_local + (k // (ws - 1)) * mtpc + rest % mtpc
    return m, (t - local_tiles) % nb


def ag_gemm_walk_band(t, local_tiles, nb, mtpc, ws, rank):
    """(src, chunk) of the band the agg walk visits at position t, in arrival
    order, or None for an own tile."""
    if t < local_tiles:
        return None
    k = (t - local_tiles) // nb // mtpc
    return (rank + 1 + k % (ws - 1)) % ws, k // (ws - 1)


def ag_gemm_wait_tile_band(block_m, rank, mt_local, mtpc):
    """(src, chunk) cco_fusion_ag_gemm_wait_tile waits on, or None for an own tile."""
    src = block_m // mt_local
    return None if src == rank else (src, (block_m % mt_local) // mtpc)


def a2a_gemm_tile(t, tiles, nb):
    """cco_fusion_a2a_gemm_tile_m / _n: row-major, block 0 on the last tile."""
    u = (t + tiles - 1) % tiles
    return u // nb, u % nb


def plan_chunk(block_m, sizes):
    """cco_fusion_gemm_a2a_tile_done's chunk plan lookup: (chunk, rows, first row)."""
    chunk, rows, start, nxt = 0, sizes[0], 0, sizes[0]
    for i in range(1, len(sizes)):
        if block_m >= nxt:
            chunk, rows, start = i, sizes[i], nxt
        nxt += sizes[i]
    return chunk, rows, start


def gemm_ar_targets(block_m, m, slice_rows, block_rows, nb, mtpc, fold=True):
    """cco_fusion_gemm_ar_tile_done: the (dest, chunk, expected, rows) a tile counts
    on. With whole-tile slices the hook folds both loops to one pass (fold);
    fold=False is the general loop, for checking that the fold is exact."""
    whole = fold and slice_rows % block_rows == 0
    chunk_rows = mtpc * block_rows
    row_lo = block_m * block_rows
    row_hi = min(row_lo + block_rows, m)
    dest_lo = row_lo // slice_rows
    dest_hi = dest_lo if whole else (row_hi - 1) // slice_rows
    out = []
    for dest in range(dest_lo, dest_hi + 1):
        local_lo = max(row_lo - dest * slice_rows, 0)
        local_hi = min(row_hi - dest * slice_rows, slice_rows)
        chunk_lo = local_lo // chunk_rows
        chunk_hi = chunk_lo if whole else (local_hi - 1) // chunk_rows
        for chunk in range(chunk_lo, chunk_hi + 1):
            seg_lo = chunk * chunk_rows
            seg_hi = min(seg_lo + chunk_rows, slice_rows)
            tile_lo = (dest * slice_rows + seg_lo) // block_rows
            tile_hi = (dest * slice_rows + seg_hi + block_rows - 1) // block_rows
            out.append((dest, chunk, (tile_hi - tile_lo) * nb, seg_hi - seg_lo))
    return out


# ---- the walks ----


def _is_permutation(cells, rows, cols):
    return sorted(cells) == [(m, n) for m in range(rows) for n in range(cols)]


@pytest.mark.parametrize("ws,mtpp,nb", [(8, 1, 28), (8, 4, 28), (4, 8, 20), (2, 3, 5)])
def test_ar_walk_visits_every_tile_rotated_and_chunk_major(ws, mtpp, nb):
    for rank in range(ws):
        cells = [gemm_ar_tile(i, nb, ws, rank, mtpp) for i in range(ws * mtpp * nb)]
        assert _is_permutation(cells, ws * mtpp, nb)
        # The first ws * nb tiles hold every destination's first row band,
        # starting at this rank's own index and rotating from there.
        firsts = [cells[d * nb][0] // mtpp for d in range(ws)]
        assert firsts == [(rank + d) % ws for d in range(ws)]
        # A destination's row bands come in order, so chunks complete in order.
        for d in range(ws):
            ms = [m for m, _ in cells if m // mtpp == d]
            assert ms == sorted(ms)


@pytest.mark.parametrize("ws,nbp,stripe,mt", [(8, 9, 1, 4), (8, 9, 3, 2), (4, 6, 6, 3)])
def test_a2a_walk_visits_every_tile_rotated(ws, nbp, stripe, mt):
    for rank in range(ws):
        cells = [gemm_a2a_tile(i, nbp, ws, rank, stripe) for i in range(mt * ws * nbp)]
        assert _is_permutation(cells, mt, ws * nbp)
        assert cells[0][1] // nbp == rank
        assert [m for m, _ in cells] == sorted(m for m, _ in cells)


@pytest.mark.parametrize(
    "ws,mt_local,chunks,nb", [(8, 4, 1, 50), (8, 4, 2, 7), (4, 6, 3, 5)]
)
def test_agg_walk_own_rows_first_and_gates_agree(ws, mt_local, chunks, nb):
    mtpc = mt_local // chunks
    local = mt_local * nb
    for rank in range(ws):
        tiles = ws * mt_local * nb
        cells = [
            ag_gemm_tile(t, local, nb, mtpc, ws, rank, mt_local) for t in range(tiles)
        ]
        assert _is_permutation(cells, ws * mt_local, nb)
        assert all(m // mt_local == rank for m, _ in cells[:local])
        # The tile-keyed gate waits on the band the walk visits each tile for.
        for t, (m, _) in enumerate(cells):
            assert ag_gemm_walk_band(
                t, local, nb, mtpc, ws, rank
            ) == ag_gemm_wait_tile_band(m, rank, mt_local, mtpc)
        # Remote tiles come in band (arrival) order: chunk-major, then source.
        order = [
            ag_gemm_walk_band(t, local, nb, mtpc, ws, rank) for t in range(local, tiles)
        ]
        keys = [(c, (s - rank - 1) % ws) for s, c in order]
        assert keys == sorted(keys)


@pytest.mark.parametrize("tiles,nb", [(64, 8), (7, 7), (30, 5)])
def test_a2ag_walk_gives_block0_the_last_tile(tiles, nb):
    cells = [a2a_gemm_tile(t, tiles, nb) for t in range(tiles)]
    assert _is_permutation(cells, tiles // nb, nb)
    assert cells[0] == ((tiles - 1) // nb, (tiles - 1) % nb)


# ---- the tails' arithmetic ----


@pytest.mark.parametrize(
    "sizes", [(4, 4), (3, 4, 3, 4, 3, 4, 3, 4, 4), (1, 3, 8, 3, 1), (5,)]
)
def test_chunk_plan_lookup_finds_every_row_tiles_chunk(sizes):
    starts = list(itertools.accumulate((0,) + sizes[:-1]))
    for block_m in range(sum(sizes)):
        chunk, rows, start = plan_chunk(block_m, sizes)
        assert start <= block_m < start + rows
        assert (rows, start) == (sizes[chunk], starts[chunk])


@pytest.mark.parametrize("mtpp,mtpc,nb", [(5, 2, 28), (8, 8, 7), (8, 4, 7), (7, 3, 3)])
def test_ar_whole_slices_count_once_with_short_chunks(mtpp, mtpc, nb):
    ws, rank, block_rows = 4, 1, 256
    slice_rows = mtpp * block_rows
    m = ws * slice_rows
    counts, targets = {}, {}
    for i in range(ws * mtpp * nb):
        block_m, _ = gemm_ar_tile(i, nb, ws, rank, mtpp)
        hits = gemm_ar_targets(block_m, m, slice_rows, block_rows, nb, mtpc)
        # Whole-tile slices: one (dest, chunk) per tile, the folded pass is the
        # general loop's, and it is the tile's own (dest, chunk) ...
        assert hits == gemm_ar_targets(
            block_m, m, slice_rows, block_rows, nb, mtpc, False
        )
        ((dest, chunk, expected, rows),) = hits
        assert (dest, chunk) == (block_m // mtpp, (block_m % mtpp) // mtpc)
        # ... and the target is the live row tiles of a possibly short chunk.
        live = min(mtpc, mtpp - chunk * mtpc)
        assert (expected, rows) == (live * nb, live * block_rows)
        counts[(dest, chunk)] = counts.get((dest, chunk), 0) + 1
        targets[(dest, chunk)] = expected
    assert counts == targets


@pytest.mark.parametrize(
    "m,ws,block_rows,mtpc",
    [(8200, 8, 256, 1), (8200, 8, 256, 2), (4200, 4, 256, 1), (1000, 2, 64, 3)],
)
def test_ar_relaxed_rows_counters_meet_their_targets(m, ws, block_rows, mtpc):
    slice_rows = m // ws
    nb = 3
    seen, rows_moved = {}, {}
    for block_m in range(-(-m // block_rows)):
        for dest, chunk, expected, rows in gemm_ar_targets(
            block_m, m, slice_rows, block_rows, nb, mtpc
        ):
            got = seen.setdefault((dest, chunk), [expected, 0])
            assert got[0] == expected
            got[1] += nb  # every column tile of the row band counts once
            rows_moved[(dest, chunk)] = rows
    # Each counter's target is the number of tiles that count on it ...
    assert all(target == count for target, count in seen.values())
    # ... and the chunks' rows add up to every destination's slice.
    for dest in range(ws):
        assert sum(r for (d, _), r in rows_moved.items() if d == dest) == slice_rows


# ---- host helpers ----


def test_chunk_plan_args_round_trip_and_limits():
    sizes = (3, 7, 7, 4, 3, 4, 4, 3, 4, 3, 4, 3, 4, 3, 6, 2)
    words = fusion.chunk_plan_args(sizes)
    back = [(words[i // 4] >> (16 * (i % 4))) & 0xFFFF for i in range(len(sizes))]
    assert tuple(back) == sizes
    assert fusion.chunk_plan_args((65535,)) == (65535, 0, 0, 0)
    for bad in ((), (1,) * 17, (0, 1), (65536,)):
        with pytest.raises(ValueError):
            fusion.chunk_plan_args(bad)


def test_segment_args_and_validation():
    data = fusion.Segment(src=10, dst=20, width=30, chunk=40, src_peer=50)
    scales = fusion.Segment(src=1, dst=2, width=3, height=4, pitch=5)
    assert fusion.segment_args(data, scales) == (
        10,
        50,
        20,
        40,
        30,
        1,
        0,
        1,
        0,
        2,
        0,
        3,
        4,
        5,
    )
    assert fusion.segment_args(data)[7:] == fusion.NO_SEGMENT.args()
    with pytest.raises(ValueError):
        fusion.Segment(src=0, dst=0, width=8, height=2, pitch=4)
    with pytest.raises(ValueError):
        fusion.segment_args(fusion.NO_SEGMENT)
    # Keyword-only: the fields' order is not the hooks' order.
    with pytest.raises(TypeError):
        fusion.Segment(10, 20, 30)


# ---- the signatures ----

# The hooks' signature fingerprint at each ABI version. A change to a signature
# fails test_abi_version_covers_the_signatures until the version is bumped (here,
# in ops.py's FUSION_ABI_VERSION and in the C++'s CCO_FUSION_ABI_VERSION) and the
# new fingerprint is recorded under it.
ABI_FINGERPRINTS = {1: "2f46f3f51c21ea71", 2: "d3d0769105a86374"}


def _hooks_source():
    from mori.cco.device.bitcode import fusion_hooks_source

    path = fusion_hooks_source()
    if not path.is_file():
        pytest.skip(f"no hooks source at {path}")
    return path


def test_registry_matches_the_hooks_source():
    assert fusion_abi.registry_mismatches(_hooks_source().read_text()) == []


def test_abi_version_covers_the_signatures():
    got = fusion_abi.abi_fingerprint()
    assert ABI_FINGERPRINTS.get(FUSION_ABI_VERSION) == got, (
        f"the hooks' signatures are {got} at FUSION_ABI_VERSION "
        f"{FUSION_ABI_VERSION}; a signature changed: bump the version in ops.py "
        "and cco_fusion_hooks.hpp and record the fingerprint in ABI_FINGERPRINTS"
    )


def test_keywords_bind_in_order_with_defaults_and_composites():
    spec = fusion_abi.HOOKS["gemm_ar_tile_done"]
    required = {
        p: i
        for i, p in enumerate(spec.params)
        if p not in spec.defaults and not p.startswith("s0_")
    }
    data = fusion.Segment(src=101, src_peer=102, dst=103, chunk=104, width=105)
    got = fusion_abi.bind(spec, {**required, "seg0": data})
    want = [spec.defaults.get(p) for p in spec.params]
    for p, i in required.items():
        want[spec.params.index(p)] = i
    want[spec.params.index("s0_src") : spec.params.index("s0_pitch") + 1] = data.args()
    assert got == tuple(want)
    # The scalars name the same arguments; seg1 defaults to no segment.
    scalars = dict(zip((f"s0_{f}" for f in fusion_abi.SEGMENT_FIELDS), data.args()))
    assert fusion_abi.bind(spec, {**required, **scalars}) == got
    assert got[spec.params.index("s1_src") :] == fusion.NO_SEGMENT.args()
    # plan= packs a chunk plan.
    a2a = fusion_abi.HOOKS["gemm_a2a_tile_done"]
    kw = {p: 0 for p in a2a.params if p not in a2a.defaults}
    del kw["plan0"], kw["plan1"], kw["plan2"], kw["plan3"]
    bound = fusion_abi.bind(a2a, {**kw, "plan": (3, 4, 5)})
    i = a2a.params.index("plan0")
    assert bound[i : i + 4] == fusion.chunk_plan_args((3, 4, 5))


def test_keywords_refuse_mistakes():
    spec = fusion_abi.HOOKS["credit_begin"]
    ok = dict(win=1, rank=2, ws=3, credit_off=4, flag_off=5)
    assert fusion_abi.bind(spec, ok) == (1, 2, 3, 4, 5)
    with pytest.raises(TypeError, match="did you mean credit_off"):
        fusion_abi.bind(spec, {**ok, "creditoff": 4})
    with pytest.raises(TypeError, match="missing keyword argument.*flag_off"):
        fusion_abi.bind(spec, {k: v for k, v in ok.items() if k != "flag_off"})
    post = fusion_abi.HOOKS["a2a_gemm_post"]
    seg = fusion.Segment(src=1, dst=2, width=3)
    with pytest.raises(TypeError, match="not both"):
        fusion_abi.bind(post, {"seg0": seg, "s0_src": 1})
    with pytest.raises(TypeError, match="expected a Segment"):
        fusion_abi.bind(post, {"seg0": (1, 2, 3)})
    with pytest.raises(ValueError, match="must move something"):
        fusion_abi.bind(post, {"seg0": fusion.NO_SEGMENT})


def test_parse_a_changed_source():
    text = _hooks_source().read_text()
    old = "CCO_DEV int cco_fusion_gemm_ar_tile_n(int linear, int nBlocks) {"
    assert old in text
    changed = text.replace(
        old,
        "CCO_DEV int cco_fusion_gemm_ar_tile_n(int linear, int nBlocks, int skewBy) {",
    )
    changed += "\nCCO_DEV int cco_fusion_gemm_ar_probe(uint64_t win, CCO_FUSION_SEG_PARAMS(0)) {\n  return 0;\n}\n"
    version, hooks = fusion_abi.parse_hooks(changed)
    assert version == FUSION_ABI_VERSION
    assert hooks["gemm_ar_tile_n"].params == ("linear", "n_blocks", "skew_by")
    # A hook keeps the registry's purity only with the registry's signature.
    assert not hooks["gemm_ar_tile_n"].pure
    assert hooks["gemm_ar_tile_m"].pure
    probe = hooks["gemm_ar_probe"]
    assert probe.params[:2] == ("win", "s0_src") and len(probe.params) == 8
    assert probe.types == ("uint64",) * 8 and not probe.pure and not probe.defaults
    # Defaults follow the parameters a hook keeps.
    assert (
        hooks["gemm_ar_tile_done"].defaults
        == fusion_abi.HOOKS["gemm_ar_tile_done"].defaults
    )
    mismatches = fusion_abi.registry_mismatches(changed)
    assert len(mismatches) == 2 and "gemm_ar_probe is in the source" in mismatches[0]


def test_the_segment_fields_come_from_the_sources_macro():
    text = _hooks_source().read_text()
    old = "uint64_t s##n##SrcPeer, uint64_t s##n##Dst"
    assert old in text
    swapped = text.replace(old, "uint64_t s##n##Dst, uint64_t s##n##SrcPeer")
    _, hooks = fusion_abi.parse_hooks(swapped)
    params = hooks["gemm_ar_tile_done"].params
    i = params.index("s0_src")
    assert params[i : i + 3] == ("s0_src", "s0_dst", "s0_src_peer")
    # Every hook that takes a segment now differs from the registry.
    assert [m.split(":")[0] for m in fusion_abi.registry_mismatches(swapped)] == [
        "cco_fusion_a2a_gemm_post",
        "cco_fusion_ag_gemm_post",
        "cco_fusion_gemm_ar_tile_done",
    ]
    # Without the macro there is no order to read.
    renamed = text.replace(
        "#define CCO_FUSION_SEG_PARAMS(n)", "#define CCO_FUSION_SEGMENT_PARAMS(n)"
    )
    with pytest.raises(fusion_abi.FusionAbiError, match="no `#define CCO_FUSION_SEG"):
        fusion_abi.parse_hooks(renamed)


def test_compile_hooks_overrides_purity(tmp_path):
    source = tmp_path / "cco_fusion_hooks.hpp"
    source.write_text(_hooks_source().read_text())
    lib = fusion.compile_hooks(source, name="cand")
    assert {n: h.pure for n, h in lib.hooks.items()} == {
        n: h.pure for n, h in fusion_abi.HOOKS.items()
    }
    # A walk that now takes its tile from a counter, say.
    impure = fusion.compile_hooks(source, name="cand", pure={"gemm_a2a_tile_m": False})
    assert not impure.hooks["gemm_a2a_tile_m"].pure
    changed = {n for n, h in impure.hooks.items() if h.pure != lib.hooks[n].pure}
    assert changed == {"gemm_a2a_tile_m"}
    # Triton's kernel cache keys on the bitcodes' paths, so the symbols differ.
    assert impure.prefix != lib.prefix
    with pytest.raises(ValueError, match="gemm_a2a_tile_x"):
        fusion.compile_hooks(source, pure={"gemm_a2a_tile_x": False})


def test_a_bitcode_carries_its_abi_version(tmp_path):
    good = tmp_path / "good.bc"
    good.write_bytes(
        b"BC\xc0\xde...cco_fusion_gemm_ar_tile_mcco_fusion_abi_v1_Z3foov..."
    )
    assert fusion_abi.bitcode_abi_version(good) == 1
    fusion_abi.check_bitcode(good, version=1)
    with pytest.raises(fusion_abi.FusionAbiError, match="ABI v1, the bindings v2"):
        fusion_abi.check_bitcode(good, version=2)
    pref = tmp_path / "cand.bc"
    pref.write_bytes(b"...candx_cco_fusion_abi_v7candx_cco_fusion_gemm_ar...")
    assert fusion_abi.bitcode_abi_version(pref, "candx_") == 7
    none = tmp_path / "none.bc"
    none.write_bytes(b"BC\xc0\xde cco_gda_put__iw__inc")
    with pytest.raises(fusion_abi.FusionAbiError, match="no fusion hooks"):
        fusion_abi.check_bitcode(none)


def test_triton_hooks_check_the_bitcode_the_kernel_links(monkeypatch, tmp_path):
    pytest.importorskip("triton")
    from types import SimpleNamespace

    from mori.cco.device import bitcode
    from mori.ir.triton.cco import ops as triton_ops

    checked = []

    class Checked(Exception):
        """Ends the call after the check: no kernel is being compiled here."""

    def check(path, *, prefix, version):
        checked.append((path, prefix))
        raise Checked

    def compiling(arch, **extern_libs):
        """What a builtin sees of the kernel Triton compiles: HIPOptions' arch
        (TRITON_OVERRIDE_ARCH included) and extern_libs, as (name, path) pairs."""
        options = SimpleNamespace(arch=arch, extern_libs=tuple(extern_libs.items()))
        return SimpleNamespace(builder=SimpleNamespace(options=options))

    monkeypatch.setattr(triton_ops, "_check_fusion_bitcode", check)
    monkeypatch.setattr(
        bitcode, "find_cco_bitcode", lambda cov=None, *, arch=None: f"/{arch}/cco.bc"
    )
    monkeypatch.setattr(
        fusion.HookLibrary,
        "bitcode",
        lambda self, cov=None, *, arch=None: f"/{arch}/cand.bc",
    )
    lib = fusion.compile_hooks(_candidate_source(tmp_path), name="cand")
    launch = {"cco": "/linked/cco.bc", lib.prefix: "/linked/cand.bc"}
    for hook in (triton_ops.fusion_gemm_ar_tile_n, lib.triton.fusion_gemm_ar_tile_n):
        # The launch's extern_libs entry, else the bitcode of the arch Triton
        # compiles for, which need not be this machine's.
        for semantic in (compiling("gfx942", **launch), compiling("gfx942")):
            with pytest.raises(Checked):
                hook(linear=0, n_blocks=7, _semantic=semantic)
    assert checked == [
        ("/linked/cco.bc", ""),
        ("/gfx942/cco.bc", ""),
        ("/linked/cand.bc", lib.prefix),
        ("/gfx942/cand.bc", lib.prefix),
    ]


# ---- the device hooks against the mirrors ----


def _device_available():
    try:
        import torch

        from mori.cco.device.bitcode import _sdma_enabled
    except Exception:  # noqa: BLE001 - no GPU stack here
        return False
    return torch.cuda.is_available() and _sdma_enabled()


@pytest.mark.skipif(not _device_available(), reason="needs a GPU and the SDMA bitcode")
def test_device_walk_hooks_match_the_mirrors():
    import torch
    import triton
    import triton.language as tl

    from mori.ir.triton import cco

    @triton.jit
    def walks(
        out, total, KIND: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
        C: tl.constexpr, D: tl.constexpr, E: tl.constexpr, F: tl.constexpr,
        BLOCK: tl.constexpr,
    ):  # fmt: skip
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = i < total
        if KIND == 0:
            m = cco.fusion_gemm_ar_tile_m(
                linear=i, n_blocks=A, ws=B, rank=C, m_tiles_per_peer=D
            )
            n = cco.fusion_gemm_ar_tile_n(linear=i, n_blocks=A)
        elif KIND == 1:
            m = cco.fusion_rowmajor_tile_m(linear=i, n_blocks=A)
            n = cco.fusion_rowmajor_tile_n(linear=i, n_blocks=A)
        elif KIND == 2:
            m = cco.fusion_gemm_a2a_tile_m(linear=i, nbp=A, ws=B, rank=C, stripe=D)
            n = cco.fusion_gemm_a2a_tile_n(linear=i, nbp=A, ws=B, rank=C, stripe=D)
        elif KIND == 3:
            m = cco.fusion_ag_gemm_tile_m(
                t=i, local_tiles=A, nb=B, mtpc=C, ws=D, rank=E, mt_local=F
            )
            n = cco.fusion_ag_gemm_tile_n(t=i, local_tiles=A, nb=B)
        else:
            m = cco.fusion_a2a_gemm_tile_m(t=i, tiles=A, nb=B)
            n = cco.fusion_a2a_gemm_tile_n(t=i, tiles=A, nb=B)
        tl.store(out + 2 * i, m, mask=ok)
        tl.store(out + 2 * i + 1, n, mask=ok)

    def run(kind, total, *p):
        p = (list(p) + [0] * 6)[:6]
        out = torch.full((2 * total,), -1, dtype=torch.int32, device="cuda")
        walks[(triton.cdiv(total, 256),)](
            out, total, kind, *p, BLOCK=256, extern_libs=cco.get_extern_libs()
        )
        torch.cuda.synchronize()
        v = out.view(-1, 2).tolist()
        return [tuple(x) for x in v]

    ws, rank = 8, 3
    nb, mtpp = 28, 4
    total = ws * mtpp * nb
    assert run(0, total, nb, ws, rank, mtpp) == [
        gemm_ar_tile(i, nb, ws, rank, mtpp) for i in range(total)
    ]
    assert run(1, 300, 12) == [rowmajor_tile(i, 12) for i in range(300)]
    nbp, stripe, mt = 9, 3, 4
    total = mt * ws * nbp
    assert run(2, total, nbp, ws, rank, stripe) == [
        gemm_a2a_tile(i, nbp, ws, rank, stripe) for i in range(total)
    ]
    mt_local, mtpc, nb = 4, 2, 7
    local = mt_local * nb
    total = ws * local
    assert run(3, total, local, nb, mtpc, ws, rank, mt_local) == [
        ag_gemm_tile(t, local, nb, mtpc, ws, rank, mt_local) for t in range(total)
    ]
    assert run(4, 64, 64, 8) == [a2a_gemm_tile(t, 64, 8) for t in range(64)]


# ---- candidate hooks next to the installed ones ----

# The candidate: the installed source with one walk changed, so a kernel that
# calls both tells them apart.
_SKEW = 1000


def _candidate_source(tmp_path):
    text = _hooks_source().read_text()
    old = "CCO_DEV int cco_fusion_gemm_ar_tile_n(int linear, int nBlocks) { return linear % nBlocks; }"
    assert old in text
    path = tmp_path / "cco_fusion_hooks.hpp"
    path.write_text(
        text.replace(
            old,
            "CCO_DEV int cco_fusion_gemm_ar_tile_n(int linear, int nBlocks) {\n"
            f"  return linear % nBlocks + {_SKEW};\n}}",
        )
    )
    return path


_CANDIDATE = None  # the candidate's Triton module: a kernel reads it as a global


@pytest.mark.skipif(not _device_available(), reason="needs a GPU and the SDMA bitcode")
def test_device_candidate_hooks_run_next_to_the_installed_ones_triton(tmp_path):
    import torch
    import triton
    import triton.language as tl

    from mori.ir.triton import cco

    global _CANDIDATE
    lib = fusion.compile_hooks(_candidate_source(tmp_path), name="cand")
    _CANDIDATE = lib.triton

    @triton.jit
    def both(out, NB: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(out + 2 * i, cco.fusion_gemm_ar_tile_n(linear=i, n_blocks=NB))
        tl.store(
            out + 2 * i + 1, _CANDIDATE.fusion_gemm_ar_tile_n(linear=i, n_blocks=NB)
        )

    @triton.jit
    def installed(out, NB: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(out + i, cco.fusion_gemm_ar_tile_n(linear=i, n_blocks=NB))

    out = torch.full((128,), -1, dtype=torch.int32, device="cuda")
    both[(1,)](out, 7, BLOCK=64, extern_libs=lib.extern_libs())
    torch.cuda.synchronize()
    assert [tuple(p) for p in out.view(-1, 2).tolist()] == [
        (i % 7, i % 7 + _SKEW) for i in range(64)
    ]
    # A kernel of the installed hooks alone, in the same process, is untouched.
    out = torch.full((64,), -1, dtype=torch.int32, device="cuda")
    installed[(1,)](out, 7, BLOCK=64, extern_libs=cco.get_extern_libs())
    torch.cuda.synchronize()
    assert out.tolist() == [i % 7 for i in range(64)]


# FlyDSL reads a kernel's source back, so its kernel lives in a file.
_FLYDSL_WORKER = r"""
import json, sys
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int64
from mori.cco.device.flydsl import _bindings as raw_cco, buffer
from mori.cco.device.fusion import compile_hooks

H = compile_hooks(sys.argv[1], name="cand").flydsl

@flyc.kernel(known_block_size=[64, 1, 1])
def both(addr: Int64):
    rsrc = buffer.create_buffer_resource_from_addr(fx.Int64(addr))
    b = fx.Int32(fx.block_idx.x)
    mine = fx.Int32(raw_cco.cco_fusion_gemm_ar_tile_n(linear=b, n_blocks=7))
    cand = fx.Int32(H.cco_fusion_gemm_ar_tile_n(linear=b, n_blocks=7))
    buffer.buffer_store(mine, rsrc, b * fx.Int32(2))
    buffer.buffer_store(cand, rsrc, b * fx.Int32(2) + fx.Int32(1))

@flyc.jit
def run(addr: Int64, stream=fx.Stream(None)):
    both(addr).launch(grid=(32, 1, 1), block=[64, 1, 1], stream=stream)

x = torch.full((64,), -1, dtype=torch.int32, device="cuda")
run(x.data_ptr())
torch.cuda.synchronize()
print("RESULT " + json.dumps(x.view(-1, 2).tolist()))
"""


@pytest.mark.skipif(not _device_available(), reason="needs a GPU and the SDMA bitcode")
def test_device_candidate_hooks_run_next_to_the_installed_ones_flydsl(tmp_path):
    pytest.importorskip("flydsl")
    worker = tmp_path / "worker.py"
    worker.write_text(_FLYDSL_WORKER)
    run = subprocess.run(
        [sys.executable, str(worker), str(_candidate_source(tmp_path))],
        capture_output=True,
        text=True,
        timeout=600,
        env=os.environ.copy(),
    )
    lines = [x for x in run.stdout.splitlines() if x.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stdout[-3000:] + run.stderr[-3000:]
    got = [tuple(p) for p in json.loads(lines[-1][len("RESULT ") :])]
    assert got == [(b % 7, b % 7 + _SKEW) for b in range(32)]


# ---- candidate hooks: what a kernel builds and links, without a GPU ----


def _stub_hooks_build(monkeypatch, tmp_path):
    """build_hooks_bitcode without a compiler: one file per (prefix, arch) that
    carries the ABI marker. Returns the archs it was asked for."""
    from mori.cco.device import bitcode

    asked = []

    def build(source, *, prefix, symbols, arch=None, **_kwargs):
        asked.append(arch)
        path = tmp_path / "built" / f"{prefix}{arch}.bc"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(f"{prefix}cco_fusion_abi_v{FUSION_ABI_VERSION}".encode())
        return str(path)

    monkeypatch.setattr(bitcode, "build_hooks_bitcode", build)
    return asked


def test_flydsl_candidate_hooks_link_the_bitcode_of_the_arch_flydsl_compiles_for(
    monkeypatch, tmp_path
):
    pytest.importorskip("flydsl")
    from mori.cco.device.flydsl import _internal

    lib = fusion.compile_hooks(_candidate_source(tmp_path), name="cand")
    asked = _stub_hooks_build(monkeypatch, tmp_path)
    linked = []

    def link_extern(proto, bitcode_path, module_init_fn):
        return lambda *args: linked.append(bitcode_path)

    monkeypatch.setattr(
        _internal, "_load_flydsl", lambda: (lambda *a, **k: None, link_extern)
    )
    spec = lib.hooks["gemm_ar_tile_n"]
    extern = _internal._ffi(
        lib.prefix + spec.symbol, spec.types, spec.ret, bitcode=lib.bitcode
    )
    monkeypatch.delenv("ARCH", raising=False)  # FlyDSL <= 0.4 reads it first
    for arch in ("gfx950", "gfx1250", "gfx950"):
        monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
        extern(1, 7)
    # The hooks of the arch the kernel is compiled for, as the cco bitcode beside
    # them, not this machine's; built once per arch.
    assert asked == ["gfx950", "gfx1250"]
    assert linked == [lib.bitcode(arch=a) for a in ("gfx950", "gfx1250", "gfx950")]


def _stub_compiler(monkeypatch, tmp_path, includes=()):
    """build_hooks_bitcode with its compiler stubbed: hipcc records its command
    and the text it compiles, reports (-H) that text and then ``includes`` as
    what it included, and makes a module that defines every renamed symbol,
    which is what the build checks; opt passes it on."""
    from mori.cco.device import bitcode

    monkeypatch.setenv("MORI_JIT_CACHE_DIR", str(tmp_path / "jit"))
    monkeypatch.setattr(bitcode, "_toolchain", lambda rocm_path=None: ("hipcc", "opt"))
    builds = []

    def run(cmd):
        out = Path(cmd[cmd.index("-o") + 1])
        if cmd[0] != "hipcc":  # opt [-S] <in> -o <out>
            out.write_text(Path(cmd[-3]).read_text())
            return ""
        tu = Path(cmd[cmd.index("-o") - 1])
        included = Path(tu.read_text().split('"')[1])
        builds.append({"cmd": cmd, "text": included.read_text()})
        renamed = [a.partition("=")[2] for a in cmd if a.startswith("-Dcco_fusion_")]
        out.write_text(
            "".join(f"define i32 @{s}() {{\n  ret i32 0\n}}\n" for s in renamed)
        )
        return "".join(
            f"{'.' if i == 0 else '..'} {path}\n"
            for i, path in enumerate([included, *includes])
        )

    monkeypatch.setattr(bitcode, "_run", run)
    return builds


def test_a_candidate_builds_the_text_compile_hooks_read(monkeypatch, tmp_path):
    source = _candidate_source(tmp_path)
    builds = _stub_compiler(monkeypatch, tmp_path)
    read = source.read_text()
    a = fusion.compile_hooks(source, name="cand")
    # The file changes after compile_hooks and before a's first build.
    edited = read.replace(f"+ {_SKEW};", f"+ {2 * _SKEW};")
    source.write_text(edited)
    b = fusion.compile_hooks(source, name="cand")
    assert a.prefix != b.prefix
    a.bitcode(arch="gfx950")
    b.bitcode(arch="gfx950")
    # Each builds the text its bindings come from, not the file as it is now.
    assert [build["text"] for build in builds] == [read, edited]
    # A header beside the source still comes before the installed one.
    cmd = builds[0]["cmd"]
    assert cmd[cmd.index("-iquote") + 1] == str(source.parent.resolve())


def test_a_candidate_refuses_a_header_its_key_does_not_hash(monkeypatch, tmp_path):
    import tempfile

    from mori.cco.device import bitcode
    from mori.jit.config import get_mori_source_root

    source = _candidate_source(tmp_path)
    beside = tmp_path / "cco_device_common.hpp"
    beside.write_text("")
    nested = tmp_path / "sub" / "extra.hpp"
    nested.parent.mkdir()
    nested.write_text("")
    installed = bitcode.fusion_hooks_source().with_name("cco_device_common.hpp")
    system = Path("/opt/rocm/include/hip/hip_runtime.h")
    includes = [beside, installed, system]
    _stub_compiler(monkeypatch, tmp_path, includes)
    # The build's own copy of the text lands under the source's directory when
    # that is where temporary files go (a source in /tmp): it is hashed.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    fusion.compile_hooks(source, name="cand").bitcode(arch="gfx950")
    # Deeper in the source's directory, or in mori's sources outside the device
    # bitcode's key: an edit there would leave the cached bitcode in place.
    unhashed = get_mori_source_root() / "src" / "unhashed" / "x.hpp"
    for n, header in enumerate((nested, unhashed)):
        includes.append(header)
        with pytest.raises(RuntimeError, match=f"{header.name} is included by"):
            fusion.compile_hooks(source, name=f"cand{n}").bitcode(arch="gfx950")
        includes.remove(header)
