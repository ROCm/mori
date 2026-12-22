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
"""``mori.ops.ag_gemm_gfx1250``: the gfx1250 all-gather + mxfp8 GEMM.

The host-only tests run anywhere: the buckets, padding, z-slices and bands, the launch
order of the row tiles, the window layout, the result's row pitch and the shape rules. The GPU tests need gfx1250
and run ``ag_gemm_gfx1250_worker.py`` under torchrun (``MORI_AGG_TEST_WORLDS``, default
"2,4": the world sizes to run). Correctness is every rank's rel L2 against an fp32
reference computed on the CPU for sampled rows of every source, at most 6e-3; no bit
equality is asked.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

from mori.ops.ag_gemm_gfx1250 import (  # noqa: E402
    MAX_RUN,
    ROW_ALIGN,
    Bucket,
    bands,
    bucket_for,
    call_run,
    column_tiles,
    default_buckets,
    granule,
    padded_m,
    padded_rows,
    resolve_buckets,
    row_pitch,
    shape_problem,
    window_layout,
)
from mori.ops.ag_gemm_gfx1250.layout import (  # noqa: E402
    CTRL_BYTES,
    CTRL_SIGADDR,
    CTRL_SIGBASE,
    REGION_ALIGN,
    WORLD_SIZES,
)
from mori.ops.gemm_ar_gfx1250 import GemmConfig  # noqa: E402

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("ag_gemm_gfx1250_worker.py")

#: the correctness bound: every rank within 6e-3 of the fp32 reference
REL_L2_LIMIT = 6e-3
#: Kimi-K3's column-parallel shards at TP4, padded to whole 256-wide tiles (KDA, MLA)
MODEL_N = (12800, 7424)
#: Kimi-K3's real widths (the GEMM bounded at N, the last column tile partial)
MODEL_N_REAL = (12576, 7296)
MODEL_K = 7168


def _cfg(cm, cn):
    return GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=cm, cluster_n=cn)


# --- host-only: buckets, padding, z-slices, bands, launch order ---------------------


@pytest.mark.parametrize("n", [1024, 12800, 7424, 1280, 12576, 7296, 1040])
def test_default_buckets(n):
    bs = default_buckets(n)
    assert resolve_buckets(None, n) == bs
    assert bs[-1].hi is None
    for b in bs:
        cfg = b.config
        assert cfg.problem() is None
        assert (cfg.tile_m, cfg.tile_n, cfg.num_buffers) == (256, 256, 2)
        assert column_tiles(n) % cfg.cluster_n == 0
    assert bucket_for(1, bs) == bs[0] and bucket_for(1 << 20, bs) == bs[-1]


def test_resolve_buckets_checks():
    cfg = _cfg(4, 1)
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(2048, cfg),))  # the last bound must be None
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(4096, cfg), Bucket(2048, cfg), Bucket(None, cfg)))
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, band0=4),))  # band0 needs band
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, band0=2, band=4),))  # whole cluster rows
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, run=6),))  # whole cluster rows
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, run=2 * MAX_RUN),))
    with pytest.raises(ValueError):
        resolve_buckets()  # neither buckets nor n
    # run 0 takes a power of two of row tiles per call: whole clusters only for a
    # power-of-two cluster_m
    with pytest.raises(ValueError, match="power of two"):
        resolve_buckets((Bucket(None, _cfg(3, 1)),))
    resolve_buckets((Bucket(None, _cfg(3, 1), run=3),))


@pytest.mark.parametrize("n", MODEL_N)
@pytest.mark.parametrize("m", [1, 700, 1024, 2048, 3000, 4096, 5000, 8192, 16384])
def test_padded_m_rounds_up_to_whole_groups(n, m):
    b = bucket_for(m, default_buckets(n))
    p = padded_m(m, b)
    assert p % granule(b) == 0 and p - m < granule(b)
    assert granule(b) == b.config.tile_m * b.config.cluster_m
    assert bucket_for(p, default_buckets(n)) == b  # padding stays in the bucket


def _check_padded_rows(buckets, top):
    """``padded_rows(m)`` for ``m`` up to ``top`` is the fewest rows, ``m`` or more, that
    the bucket holding them runs (``padded_m`` under that bucket keeps them)."""
    ps = {m: padded_rows(m, buckets) for m in range(1, top + 1)}
    fewest = None
    for r in range(max(ps.values()), 0, -1):
        if padded_m(r, bucket_for(r, buckets)) == r:
            fewest = r
        if r in ps:
            assert ps[r] == fewest, (r, ps[r], fewest)


@pytest.mark.parametrize("n", MODEL_N)
def test_padded_rows_run_in_the_bucket_holding_them(n):
    """A call runs with the fewest rows a rank, ``m`` or more, that the bucket holding them
    runs: ``m`` padded under its own bucket or, past a bound that is no whole number of
    the bucket's granule, the next bucket's rows. The default bounds are whole: there no
    call leaves its bucket. With z-slices of 8 row tiles in every bucket (granules of
    2048 rows) the first bound is not, and its calls run in the second bucket."""
    bs = default_buckets(n)
    for m in range(1, 10000):
        assert padded_rows(m, bs) == padded_m(m, bucket_for(m, bs))
    z8 = resolve_buckets(tuple(Bucket(b.hi, b.config, b.band0, b.band, 8) for b in bs))
    assert {padded_rows(m, z8) for m in range(1, 2049)} == {2048}
    assert bucket_for(2048, z8) == z8[1]
    for buckets in (bs, z8):
        _check_padded_rows(buckets, 10000)


def test_padded_rows_past_a_bound_the_bucket_does_not_run():
    """The review's case: 900 rows pad to 1024 under the first bucket, past its bound, so
    the call takes the second bucket's rows (whole z-slices of 2048)."""
    odd = resolve_buckets((Bucket(1000, _cfg(2, 2)), Bucket(None, _cfg(4, 1), run=8)))
    assert padded_rows(900, odd) == 2048 and padded_rows(512, odd) == 512
    _check_padded_rows(odd, 10000)


@pytest.mark.parametrize("m", [512, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 24576])
def test_z_slices_hold_whole_slices_of_a_ranks_rows(m):
    """The launch's z-slices: a power of two of row tiles dividing a rank's, at most
    MAX_RUN, so this rank's own row tiles fill whole z-slices."""
    b = Bucket(None, _cfg(2, 1))
    run = call_run(m, b)
    tiles = m // 256
    assert tiles % run == 0 and run <= MAX_RUN and run & (run - 1) == 0
    assert run == min(MAX_RUN, tiles & -tiles)
    assert run % b.config.cluster_m == 0 or tiles % b.config.cluster_m
    fixed = Bucket(None, _cfg(4, 1), run=8)
    assert call_run(m, fixed) == 8 and granule(fixed) == 8 * 256


def test_bands_cover_the_rows_in_order():
    cfg = _cfg(4, 1)
    assert bands(4096, Bucket(None, cfg)) == [(0, 4096)]
    assert bands(1024, Bucket(None, cfg, band0=4, band=4)) == [(0, 1024)]
    b = Bucket(None, cfg, band0=8, band=4)
    got = bands(8192, b)
    assert got[0] == (0, 8 * 256)
    assert sum(r for _, r in got) == 8192
    assert all(a + r == c for (a, r), (c, _) in zip(got, got[1:]))
    assert len(bands(3 * 1024, Bucket(None, cfg, band0=4, band=8))) == 2  # the rest


def _launch_order(lt, mt, world, rank, band0, band):
    """The A-side mode ``agg``'s launch row tile -> (row tile, source, band), as
    ``launch_gemm_ar_gfx1250`` computes it (its ``_agg_tile``), in Python."""
    if lt < mt:
        return rank * mt + lt, rank, 0
    lr = lt - mt
    if band0 == 0:
        start, size, bnd = 0, mt, 0
    else:
        s0 = min(mt, band0)
        u = lr // (world - 1)
        if u >= s0:
            bnd = 1 + (u - s0) // band
            start = s0 + (bnd - 1) * band
            size = min(band, mt - start)
        else:
            bnd, start, size = 0, 0, s0
    q = lr - (world - 1) * start
    j = q // size
    src = (rank + 1 + j) % world
    return src * mt + start + (q - j * size), src, bnd


@pytest.mark.parametrize("world", WORLD_SIZES)
@pytest.mark.parametrize(
    "mt,band0,band", [(4, 0, 0), (16, 0, 0), (8, 4, 4), (32, 12, 8), (16, 4, 12)]
)
def test_launch_order_is_own_first_then_band_major(world, mt, band0, band):
    """Every row tile once; this rank's own first; then the bands in order, each band's
    sources rotated by rank, each source's row tiles of the band in order."""
    for rank in range(world):
        order = [
            _launch_order(lt, mt, world, rank, band0, band) for lt in range(world * mt)
        ]
        assert sorted(r for r, _, _ in order) == list(range(world * mt))
        assert [s for _, s, _ in order[:mt]] == [rank] * mt
        remote = order[mt:]
        bands_seen = [b for _, _, b in remote]
        assert bands_seen == sorted(bands_seen)
        for r, s, b in order:
            assert r // mt == s  # a tile's rows are its source's
            local = r - s * mt
            want = 0 if (band0 == 0 or local < band0) else 1 + (local - band0) // band
            assert b == (want if s != rank else 0)
        for b in set(bands_seen):
            srcs = [s for _, s, bb in remote if bb == b]
            firsts = [
                srcs[i] for i in range(len(srcs)) if i == 0 or srcs[i - 1] != srcs[i]
            ]
            assert firsts == [(rank + 1 + j) % world for j in range(world - 1)]


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_window_regions_are_aligned_and_disjoint(world_size):
    k = 7168
    lay = window_layout(world_size, 8192, k)
    assert lay.ctrl == 0 and CTRL_BYTES <= lay.oper and lay.oper % REGION_ALIGN == 0
    for m in (512, 1024, 4096, 8192):
        assert lay.a(m) == lay.oper
        assert lay.a_s(m) == lay.a(m) + world_size * m * k and lay.a_s(m) % 16 == 0
        assert lay.a_s(m) + world_size * m * lay.ks <= lay.total
        for src in range(world_size):
            d, s = lay.rows(m, src)
            assert d == lay.oper + src * m * k and s == lay.a_s(m) + src * m * lay.ks
    assert lay.total % REGION_ALIGN == 0
    assert lay.total - lay.oper < world_size * 8192 * (k + lay.ks) + REGION_ALIGN


@pytest.mark.parametrize(
    "n,pitch",
    [
        (12576, 12800),  # KDA: 25152-byte rows, padded to whole column tiles
        (7296, 7296),  # MLA: 14592-byte rows, a whole number of 256 bytes
        (12800, 12800),
        (7424, 7424),
        (1040, 1280),
        (1024, 1024),
        (1152, 1152),
        (1088, 1280),
    ],
)
def test_row_pitch_pads_rows_that_are_not_whole_256_bytes(n, pitch):
    """The result's row pitch: ``n`` where ``n`` bf16 values are a whole number of
    ``ROW_ALIGN`` bytes, else ``n`` rounded up to whole column tiles."""
    bs = default_buckets(n)
    got = row_pitch(n, bs)
    assert got == pitch
    assert got >= n and got % 16 == 0 and got * 2 % ROW_ALIGN == 0
    assert got == n or got % max(b.config.tile_n for b in bs) == 0


def test_row_pitch_rounds_to_the_widest_tile():
    t128 = GemmConfig(tile_m=128, tile_n=128, num_buffers=4, cluster_m=2, cluster_n=1)
    assert t128.problem() is None
    assert row_pitch(12576, (Bucket(None, t128),)) == 12672  # whole 128-wide tiles
    mixed = (Bucket(1024, t128), Bucket(None, _cfg(4, 1)))
    assert row_pitch(12576, mixed) == 12800  # whole tiles of either width


def test_control_offsets_match_the_kernels():
    from mori.ops.gemm_ar_gfx1250 import _gfx1250_common as c

    assert (CTRL_SIGBASE, CTRL_SIGADDR) == (c.A2AG_CTRL_SIGBASE, c.A2AG_CTRL_SIGADDR)


def test_shape_rules():
    cfg = _cfg(4, 2)
    assert shape_problem(4, 2048, 12800, 7168, cfg) is None
    assert shape_problem(2, 1024, 1024, 2048, cfg) is None
    assert shape_problem(4, 1000, 12800, 7168, cfg) is not None  # m not whole groups
    assert shape_problem(4, 1024 + 256, 12800, 7168, cfg) is not None  # cluster rows
    assert shape_problem(4, 2048, 12576, 7168, cfg) is None  # the last tile partial
    assert shape_problem(4, 2048, 12568, 7168, cfg) is not None  # n not whole 16s
    assert shape_problem(4, 2048, 7424, 7168, cfg) is not None  # odd column tiles
    assert shape_problem(4, 2048, 7296, 7168, cfg) is not None  # odd column tiles
    assert shape_problem(4, 2048, 7424, 7168, _cfg(4, 1)) is None
    assert shape_problem(4, 2048, 7296, 7168, _cfg(4, 1)) is None
    assert shape_problem(4, 1024, 1040, 2048, _cfg(2, 1)) is None  # a 16-column tile
    assert shape_problem(4, 2048, 12800, 7000, cfg) is not None  # scale rows
    assert shape_problem(3, 2048, 12800, 7168, cfg) is not None  # world size
    assert shape_problem(8, 65536, 12800, 7168, cfg) is not None  # 2 GiB of A


# --- GPU: the worker under torchrun --------------------------------------------


def _gfx1250() -> bool:
    if not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return arch.split(":", 1)[0].startswith("gfx1250")


requires_gfx1250 = pytest.mark.skipif(not _gfx1250(), reason="needs gfx1250")


def _world_sizes():
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    want = [
        int(x) for x in os.environ.get("MORI_AGG_TEST_WORLDS", "2,4").split(",") if x
    ]
    return [w for w in want if w <= have] or [
        pytest.param(2, marks=pytest.mark.skip("needs 2 GPUs"))
    ]


#: seconds one torchrun launch may take (compiles included) before the test fails
TIMEOUT = int(os.environ.get("MORI_AGG_TEST_TIMEOUT", "900"))


def _run(world_size: int, case: str, *extra: str, env=None, timeout: int = TIMEOUT):
    full = os.environ.copy()
    full.setdefault("MORI_SOCKET_IFNAME", "lo")
    full.update(env or {})
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world_size}",
            str(WORKER),
            "--case",
            case,
            *extra,
        ],
        cwd=REPO_ROOT,
        env=full,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-6000:]
    rows = [
        json.loads(line.removeprefix("RESULT_JSON "))
        for line in output.splitlines()
        if line.startswith("RESULT_JSON ")
    ]
    assert rows, output[-6000:]
    return rows


def _model(n, m_max="8192", rows="1024,2048,4096,8192"):
    return (
        "--shape-n",
        str(n),
        "--shape-k",
        str(MODEL_K),
        "--m-max",
        m_max,
        "--rows",
        rows,
    )


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("bands", ["", "4:8"])
def test_the_puts_land_and_count_their_bands(world_size, bands):
    """The copy-engine puts without the GEMM: every source's counter counts exactly the
    call's bands (a bounded probe, no hang), and every source's rows and scales arrive as
    sent, across calls with other band counts."""
    extra = ("--bands", bands) if bands else ()
    rows = _run(world_size, "signals", "--m-max", "8192", *extra)
    assert len(rows) == 4, rows
    for row in rows:
        assert row["rel_l2"] == 0.0, row
    if bands:
        assert max(row["bands"] for row in rows) > 2, rows


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_self_test(world_size):
    (row,) = _run(world_size, "selftest")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_refuses_a_communicator_without_copy_engine_queues(world_size):
    (row,) = _run(world_size, "refuse", env={"MORI_ENABLE_SDMA": "0"})
    assert row["refused"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("how", ["copy", "inplace", "out"])
def test_matches_the_fp32_reference_at_several_m(world_size, how):
    """Every bucket, a call with one row and one with 700 (padded rows must give zero
    rows); the rows copied in, quantised straight into the window, or the result written
    into the caller's tensor."""
    extra = {"copy": (), "inplace": ("--inplace",), "out": ("--out",)}[how]
    for row in _run(world_size, "correct", *extra):
        assert row["rel_l2"] <= REL_L2_LIMIT, row
        assert row["padding_zero"] and row["guard_untouched"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("n", MODEL_N)
def test_the_model_shapes(world_size, n):
    """Kimi-K3's column-parallel shards (KDA, MLA; N padded) at the target M, the buckets'
    own bands."""
    for row in _run(world_size, "correct", "--inplace", *_model(n)):
        assert row["rel_l2"] <= REL_L2_LIMIT, row


def _check_pitched(rows, n, how):
    """Every row of a ``correct`` run at N = ``n``: within the rule, the result's rows
    ``row_pitch`` apart, nothing written past N in any row nor after the last, an ``out``
    of another layout refused."""
    pitch = row_pitch(n, default_buckets(n))
    assert {row["n"] for row in rows} == {n}, rows
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row
        assert row["row_pitch"] == pitch and row["strides"] == [pitch, 1], row
        assert row["padding_zero"] and row["row_pad_untouched"], row
        assert row["guard_untouched"], row
        if how == "out":
            assert row["refuses_other_layouts"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("n", MODEL_N_REAL)
@pytest.mark.parametrize("how", ["own", "out"])
def test_the_model_shapes_at_the_real_n(world_size, n, how):
    """The shard as is (N not a whole number of tiles: the GEMM bounded at N, its last
    column tile partial): the result ``[W*m, N]`` matches the reference in every column,
    its rows ``row_pitch`` apart (KDA's 12576 padded to 12800, MLA's 7296 contiguous),
    and nothing lands past N in any row (the padded pitch's columns, poisoned) nor after
    the last row (the caller's tensor, guard elements after it), in the op's buffer or
    the caller's tensor."""
    extra = ("--out",) if how == "out" else ()
    _check_pitched(_run(world_size, "correct", "--inplace", *extra, *_model(n)), n, how)


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("how", ["own", "out"])
def test_a_last_column_tile_of_16_columns(world_size, how):
    """N = 1040: the last column tile holds 16 columns and the last scale super-row of
    the weight half of one (``preshuffle_w_scale`` pads it); the rows' pitch 1280;
    several M per bucket, the result in the op's buffer or the caller's tensor with
    guard elements after every row and after the last."""
    extra = ("--out",) if how == "out" else ()
    _check_pitched(_run(world_size, "correct", "--shape-n", "1040", *extra), 1040, how)


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("opts", [("4:4", "4"), ("8:4", "0"), ("4:12", "8")])
def test_bands_with_z_slices_at_the_model_shape(world_size, opts):
    """Bands of whole row tiles (band 0, then the later ones) with z-slices of whole
    slices of a rank's rows: every remote tile waits for its own rows' band from its
    source, at every bucket."""
    b, zs = opts
    rows = _run(world_size, "correct", *_model(7424), "--bands", b, "--zslices", zs)
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_back_to_back_calls_switching_buckets(world_size):
    (row,) = _run(world_size, "repeat", "--calls", "8", "--m-max", "8192")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_graph_replays_with_new_rows(world_size):
    (row,) = _run(world_size, "graph", "--calls", "4")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_calls_across_the_counters_wrap(world_size):
    (row,) = _run(world_size, "wrap", "--calls", "6")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("mixed", [False, True])
def test_back_to_back_calls_with_a_held_rank(world_size, mixed):
    """No host sync between calls, a different rank held 50 ms before each call (one
    bucket); mixed: the calls alternate between two buckets (8192 and 1024 rows, other
    bands)."""
    extra = ("--mixed", "--m-max", "8192") if mixed else ()
    (row,) = _run(world_size, "skew", "--calls", "6", *extra)
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    assert row["buckets"] == (2 if mixed else 1), row
