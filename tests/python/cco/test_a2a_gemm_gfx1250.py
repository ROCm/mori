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
"""``mori.ops.a2a_gemm_gfx1250``: the gfx1250 all-to-all + mxfp8 GEMM.

The host-only tests run anywhere: the buckets, padding and bands, the window layout and
the shape rules. The GPU tests need gfx1250 and run ``a2a_gemm_gfx1250_worker.py`` under
torchrun (``MORI_A2AG_TEST_WORLDS``, default "2,4": the world sizes to run). Correctness
is every rank's rel L2 against an fp32 reference computed on the CPU for sampled rows, at
most 6e-3; no bit equality is asked.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

from mori.ops.a2a_gemm_gfx1250 import (  # noqa: E402
    DEFAULT_BUCKETS,
    PATHS,
    Bucket,
    bands,
    bucket_for,
    padded_m,
    padded_rows,
    resolve_buckets,
    shape_problem,
    split_rows,
    window_layout,
)
from mori.ops.a2a_gemm_gfx1250.layout import (  # noqa: E402
    CTRL_BYTES,
    CTRL_DEVCOMM,
    CTRL_FLAG,
    CTRL_PUSH,
    CTRL_SIG,
    CTRL_SIGADDR,
    CTRL_SIGBASE,
    MAX_WORLD,
    PUSH_BLOCKS,
    PUSH_LINE,
    REGION_ALIGN,
    WORLD_SIZES,
)
from mori.ops.gemm_ar_gfx1250 import GemmConfig  # noqa: E402

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("a2a_gemm_gfx1250_worker.py")

#: the correctness bound: every rank within 6e-3 of the fp32 reference
REL_L2_LIMIT = 6e-3


# --- host-only: buckets, padding, bands ----------------------------------------


def test_default_buckets():
    for b in DEFAULT_BUCKETS:
        assert b.path in PATHS and b.config.problem() is None
        assert (b.config.tile_m, b.config.tile_n, b.config.num_buffers) == (256, 256, 2)
    assert DEFAULT_BUCKETS[-1].hi is None
    assert bucket_for(1) == DEFAULT_BUCKETS[0]
    assert bucket_for(16384) == DEFAULT_BUCKETS[-1]


def test_resolve_buckets_checks():
    cfg = GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=4, cluster_n=4)
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(2048, cfg),))  # the last bound must be None
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(4096, cfg), Bucket(2048, cfg), Bucket(None, cfg)))
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, path="tdm"),))
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, band0=4),))  # band0 needs band
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, run=3),))  # whole cluster rows


@pytest.mark.parametrize("m", [1, 700, 1024, 2048, 3000, 4096, 5000, 8192, 16384])
def test_padded_m_rounds_up_to_whole_groups(m):
    b = bucket_for(m)
    p = padded_m(m, b)
    assert p >= m and p % (b.config.tile_m * b.config.cluster_m) == 0
    assert p - m < b.config.tile_m * b.config.cluster_m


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


def test_padded_rows_run_in_the_bucket_holding_them():
    """A call runs with the fewest rows, ``m`` or more, that the bucket holding them runs:
    ``m`` padded under its own bucket or, past a bound that is no whole number of the
    bucket's granule, the next bucket's rows. The default bounds are whole: there no
    call leaves its bucket."""
    for m in range(1, 12000):
        assert padded_rows(m) == padded_m(m, bucket_for(m))
    c2 = GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=2, cluster_n=4)
    c4 = GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=4, cluster_n=4)
    odd = resolve_buckets((Bucket(1000, c2), Bucket(None, c4, run=8)))
    got = [padded_rows(m, odd) for m in (1, 512, 513, 1000, 1001, 2049)]
    assert got == [512, 512, 2048, 2048, 2048, 4096]
    # a first bucket whose granule passes its bound runs no call: its calls take the
    # second bucket's rows from its first row, so fewer rows never pad to more
    wide = resolve_buckets((Bucket(1000, c4, run=8), Bucket(None, c2)))
    assert padded_rows(1, wide) == padded_rows(1001, wide) == 1024
    for buckets in (DEFAULT_BUCKETS, odd, wide):
        _check_padded_rows(buckets, 12000)


def test_bands_cover_the_rows_in_order():
    cfg = GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=4, cluster_n=4)
    assert bands(4096, Bucket(None, cfg)) == [(0, 4096)]
    b = Bucket(None, cfg, band0=11, band=8, run=4)
    got = bands(16384, b)
    assert got[0] == (0, 11 * 256)
    assert sum(r for _, r in got) == 16384
    assert all(a + r == c for (a, r), (c, _) in zip(got, got[1:]))
    assert padded_m(5000, b) % (4 * 256) == 0


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_window_regions_are_aligned_and_disjoint(world_size):
    k = 6144 if world_size != 8 else 8192
    lay = window_layout(world_size, 16384, 6144, k)
    assert lay.ctrl == 0 and CTRL_BYTES <= lay.oper
    for m in (1024, 4096, 16384):
        offs = [lay.send(m), lay.recv(m), lay.send_s(m), lay.recv_s(m)]
        assert all(o % 16 == 0 for o in offs)
        assert lay.recv(m) == lay.send(m) + world_size * m * lay.ks
        assert lay.recv_s(m) + world_size * m * lay.ss <= lay.out
    assert lay.out % REGION_ALIGN == 0 and lay.total % REGION_ALIGN == 0
    assert lay.out + 16384 * 6144 * 2 <= lay.total
    assert lay.split_m == 0 and lay.split == lay.total  # no split region
    # the split path's A and its scales, after the output
    sp = window_layout(world_size, 16384, 6144, k, split_m=4096)
    assert sp.oper == lay.oper and sp.out == lay.out
    assert sp.split % REGION_ALIGN == 0 and sp.split >= sp.out + 16384 * 6144 * 2
    assert sp.split_s == sp.split + 4096 * k and sp.split_s % 16 == 0
    assert sp.split_s + 4096 * (k // 32) <= sp.total
    with pytest.raises(ValueError):
        window_layout(world_size, 4096, 6144, k, split_m=8192)


def test_split_rows_is_the_largest_m_on_the_split_path():
    cfg = GemmConfig(tile_m=256, tile_n=256, num_buffers=2, cluster_m=4, cluster_n=4)
    fused = tuple(dataclasses.replace(b, path="fused") for b in resolve_buckets(None))
    assert split_rows(16384, fused) == 0
    low = (Bucket(2048, cfg, path="split"), Bucket(4096, cfg), Bucket(None, cfg))
    assert split_rows(16384, low) == 2048 and split_rows(1024, low) == 1024
    top = (Bucket(2048, cfg), Bucket(None, cfg, path="split"))
    assert split_rows(16384, top) == 16384


def test_control_offsets_match_the_kernels():
    from mori.ops.gemm_ar_gfx1250 import _gfx1250_common as c

    assert (CTRL_SIG, CTRL_FLAG) == (c.A2A_CTRL_SIG, c.A2A_CTRL_FLAG)
    assert (CTRL_SIGBASE, CTRL_SIGADDR, CTRL_DEVCOMM) == (
        c.A2AG_CTRL_SIGBASE,
        c.A2AG_CTRL_SIGADDR,
        c.A2AG_CTRL_DEVCOMM,
    )
    assert MAX_WORLD == c.A2AG_MAX_WORLD
    assert CTRL_SIG + 4 * MAX_WORLD <= CTRL_FLAG < CTRL_SIGBASE
    assert CTRL_SIGBASE + 4 * MAX_WORLD <= CTRL_SIGADDR
    assert CTRL_SIGADDR + 8 * MAX_WORLD <= CTRL_DEVCOMM
    assert CTRL_DEVCOMM + 8 <= CTRL_PUSH
    # the push's call counts, then its credit lines and flag lines (a u32 per rank)
    assert MAX_WORLD * 4 <= PUSH_LINE and CTRL_PUSH % PUSH_LINE == 0
    assert CTRL_PUSH + PUSH_BLOCKS * 4 + 2 * PUSH_BLOCKS * PUSH_LINE == CTRL_BYTES


def test_shape_rules():
    cfg = DEFAULT_BUCKETS[0].config
    assert shape_problem(4, 2048, 6144, 6144, cfg) is None
    assert shape_problem(2, 2048, 1024, 2048, cfg) is None
    assert shape_problem(4, 1000, 6144, 6144, cfg) is not None  # m not whole groups
    assert shape_problem(4, 2048, 6000, 6144, cfg) is not None  # n not whole tiles
    assert shape_problem(4, 2048, 6144, 6400, cfg) is not None  # shard scale rows
    assert shape_problem(3, 2048, 6144, 6144, cfg) is not None  # world size
    assert shape_problem(8, 2048, 6144, 4096, cfg) is None  # 2 K-tile pairs a shard
    assert shape_problem(8, 2048, 6144, 2048, cfg) is not None  # 1 K-tile pair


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
        int(x) for x in os.environ.get("MORI_A2AG_TEST_WORLDS", "2,4").split(",") if x
    ]
    return [w for w in want if w <= have] or [
        pytest.param(2, marks=pytest.mark.skip("needs 2 GPUs"))
    ]


#: seconds one torchrun launch may take (compiles included) before the test fails
TIMEOUT = int(os.environ.get("MORI_A2AG_TEST_TIMEOUT", "900"))


def _run(world_size: int, case: str, *extra: str, timeout: int = TIMEOUT, env=None):
    env = {**os.environ, **(env or {})}
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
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
        env=env,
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


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_refuses_a_communicator_without_copy_engine_queues(world_size):
    (row,) = _run(world_size, "refuse", env={"MORI_ENABLE_SDMA": "0"})
    assert row["refused"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("bands", ["", "2:8"])
def test_the_puts_land_and_count_their_bands(world_size, bands):
    """The copy-engine puts without the GEMM: every source's counter counts exactly the
    call's bands (a bounded probe, no hang), and every receive slab and its scales hold
    what the source sent, across calls with other band counts."""
    extra = ("--bands", bands) if bands else ()
    rows = _run(world_size, "signals", "--m-max", "8192", *extra)
    assert len(rows) == 4, rows
    for row in rows:
        assert row["rel_l2"] == 0.0, row
    if bands:
        assert max(row["bands"] for row in rows) > 2, rows


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("inplace", [False, True])
def test_matches_the_fp32_reference_at_several_m(world_size, inplace):
    """Every bucket, a call with one row and one with 700 (padded rows must be zero);
    the shards copied in, or quantised straight into the send buffers."""
    extra = ("--inplace",) if inplace else ()
    for row in _run(world_size, "correct", *extra):
        assert row["rel_l2"] <= REL_L2_LIMIT, row
        assert row["padding_zero"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_the_model_shape(world_size):
    """MiniMax-M3's o-projection (N = K = 6144) at the target M."""
    rows = _run(
        world_size,
        "correct",
        "--shape-n",
        "6144",
        "--shape-k",
        "6144",
        "--m-max",
        "16384",
        "--rows",
        "2048,4096,8192,16384",
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("bands", ["12:12", "4:4"])
def test_bands_with_z_slices_at_the_model_shape(world_size, bands):
    """Bands of whole row tiles (band 0, then the later ones) with z-slices of 4 row
    tiles: every tile waits for its own rows' band from every source, at every bucket.
    """
    rows = _run(
        world_size,
        "correct",
        "--shape-n",
        "6144",
        "--shape-k",
        "6144",
        "--m-max",
        "16384",
        "--rows",
        "2048,4096,8192,16384",
        "--bands",
        bands,
        "--zslices",
        "4",
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_the_split_path(world_size):
    """Every bucket on the split path (the CU push into the split region, then the GEMM
    in its plain mode) at the model shape; then calls switching between the split path
    (up to 4096 rows) and the fused path (above)."""
    rows = _run(
        world_size,
        "correct",
        "--shape-n",
        "6144",
        "--shape-k",
        "6144",
        "--m-max",
        "16384",
        "--rows",
        "2048,4096,8192,16384",
        "--split-upto",
        "-1",
    )
    assert {row["path"] for row in rows} == {"split"}, rows
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row
    (row,) = _run(
        world_size, "repeat", "--calls", "8", "--m-max", "8192", "--split-upto", "4096"
    )
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_back_to_back_calls_switching_buckets(world_size):
    (row,) = _run(world_size, "repeat", "--calls", "8", "--m-max", "8192")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


#: the worker's options per path: every bucket fused, every bucket split
_PATH_OPTS = {"fused": ("--split-upto", "0"), "split": ("--split-upto", "-1")}


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("path", sorted(_PATH_OPTS))
def test_graph_replays_with_new_operands(world_size, path):
    (row,) = _run(world_size, "graph", "--calls", "4", *_PATH_OPTS[path])
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("path", sorted(_PATH_OPTS))
def test_calls_across_the_counters_wrap(world_size, path):
    (row,) = _run(world_size, "wrap", "--calls", "6", *_PATH_OPTS[path])
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("mixed", [False, True])
def test_back_to_back_calls_with_a_held_rank(world_size, mixed):
    """No host sync between calls, a different rank held 50 ms before each call (every
    bucket fused); mixed: the calls alternate between the fused path (8192 rows) and the
    split path (1024)."""
    extra = (
        ("--mixed", "--m-max", "8192", "--split-upto", "4096")
        if mixed
        else _PATH_OPTS["fused"]
    )
    (row,) = _run(world_size, "skew", "--calls", "6", *extra)
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    if mixed:
        assert row["paths"] == ["fused", "split"], row
