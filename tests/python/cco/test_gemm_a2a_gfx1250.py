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
"""``mori.ops.gemm_a2a_gfx1250``: the gfx1250 fused mxfp8 GEMM + all-to-all.

The host-only tests run anywhere: the tile order, the M buckets and padding, the window
layout and the shape rules. The GPU tests need gfx1250 and run
``gemm_a2a_gfx1250_worker.py`` under torchrun (``MORI_A2A_TEST_WORLDS``, default "2,4":
the world sizes to run). Correctness is every rank's rel L2 against an fp32 reference
computed on the CPU for sampled rows, at most 6e-3; no bit equality is asked.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from itertools import product

import pytest

torch = pytest.importorskip("torch")

from mori.ops.gemm_a2a_gfx1250 import (  # noqa: E402
    DEFAULT_CONFIGS,
    DEFAULT_OWN_FRONT,
    column_tile,
    config_for,
    dest_of,
    granule,
    padded_m,
    resolve_own_front,
    shape_problem,
    window_layout,
)
from mori.ops.gemm_a2a_gfx1250.layout import (  # noqa: E402
    CREDIT_LINES,
    CTRL_BYTES,
    CTRL_CREDIT,
    CTRL_FLAG,
    CTRL_SIG,
    LINE,
    MAX_WORLD,
    REGION_ALIGN,
    WORLD_SIZES,
)
from mori.ops.gemm_ar_gfx1250 import GemmConfig  # noqa: E402

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("gemm_a2a_gfx1250_worker.py")

#: the correctness bound: every rank within 6e-3 of the fp32 reference
REL_L2_LIMIT = 6e-3


# --- host-only: the tile order -----------------------------------------------


@pytest.mark.parametrize("world_size,tpd", [(2, 3), (4, 9), (4, 2), (8, 1)])
@pytest.mark.parametrize("order,skew", [(0, 0), (1, 0), (1, 1), (1, 2)])
def test_every_column_tile_is_computed_once(world_size, tpd, order, skew):
    for rank, mc in product(range(world_size), range(37)):
        tiles = [
            column_tile(y, rank, world_size, tpd, order, mc, skew)
            for y in range(world_size * tpd)
        ]
        assert sorted(tiles) == list(range(world_size * tpd)), (rank, mc, tiles)


@pytest.mark.parametrize("world_size,tpd", [(2, 3), (4, 9), (8, 2)])
@pytest.mark.parametrize("skew", [1, 2])
def test_skew_sends_consecutive_m_clusters_to_different_ranks(world_size, tpd, skew):
    remote = (world_size - 1) * tpd
    for rank, y in product(range(world_size), range(world_size * tpd)):
        dests = [
            dest_of(column_tile(y, rank, world_size, tpd, 1, mc, skew), tpd)
            for mc in range(4 * world_size)
        ]
        if skew == 1 and y >= remote:
            assert set(dests) == {rank}  # the own block stays last
            continue
        for a, b in zip(dests, dests[1:]):
            if skew == 2 or world_size > 2:
                assert a != b, (rank, y, dests)
        if skew == 1:
            assert rank not in dests
        else:  # every rank, this one included, once per world_size clusters
            assert set(dests[:world_size]) == set(range(world_size))


@pytest.mark.parametrize("world_size,tpd", [(2, 3), (4, 9), (8, 2)])
def test_own_block_last_and_peers_rotated(world_size, tpd):
    remote = (world_size - 1) * tpd
    for rank in range(world_size):
        dests = [
            dest_of(column_tile(y, rank, world_size, tpd, 1), tpd)
            for y in range(world_size * tpd)
        ]
        assert all(d != rank for d in dests[:remote])
        assert all(d == rank for d in dests[remote:])
        # consecutive launch columns go to different peers
        for y in range(remote - 1):
            if world_size > 2:
                assert dests[y] != dests[y + 1], (rank, y, dests)
    # at one launch column, the ranks target different peers
    for y in range(min(remote, 6)):
        first = [
            dest_of(column_tile(y, r, world_size, tpd, 1), tpd)
            for r in range(world_size)
        ]
        assert len(set(first)) == world_size, (y, first)


@pytest.mark.parametrize("world_size,tpd", [(2, 3), (4, 9), (4, 2), (8, 2)])
@pytest.mark.parametrize("skew", [0, 1])
def test_own_front_keeps_every_tile_once_and_the_own_tail_last(world_size, tpd, skew):
    """own_front=F: launch columns 0..F-1 compute this rank's own column tiles 0..F-1,
    the last tpd - F launch columns the rest of its own, and every tile once."""
    for front in range(1, tpd):
        for rank, mc in product(range(world_size), range(2 * world_size + 1)):
            tiles = [
                column_tile(y, rank, world_size, tpd, 1, mc, skew, front)
                for y in range(world_size * tpd)
            ]
            assert sorted(tiles) == list(range(world_size * tpd)), (front, rank, mc)
            assert tiles[:front] == [rank * tpd + y for y in range(front)]
            tail = tiles[world_size * tpd - (tpd - front) :]
            assert tail == [rank * tpd + y for y in range(front, tpd)], (front, tail)


def test_own_front_default_and_rules():
    """None asks for DEFAULT_OWN_FRONT, clamped below the column tiles per destination
    and 0 where the launch map does not take it; explicit values are checked."""
    assert DEFAULT_OWN_FRONT == 4
    assert resolve_own_front(None, tiles_per_dest=9, order=1, skew=1) == 4
    assert resolve_own_front(None, tiles_per_dest=9, order=1, skew=0) == 4
    assert resolve_own_front(None, tiles_per_dest=3, order=1, skew=1) == 2
    assert resolve_own_front(None, tiles_per_dest=1, order=1, skew=1) == 0
    assert resolve_own_front(None, tiles_per_dest=9, order=1, skew=2) == 0
    assert resolve_own_front(None, tiles_per_dest=9, order=0, skew=0) == 0
    assert resolve_own_front(0, tiles_per_dest=9, order=1, skew=1) == 0
    assert resolve_own_front(0, tiles_per_dest=9, order=1, skew=2) == 0
    assert resolve_own_front(8, tiles_per_dest=9, order=1, skew=1) == 8
    for bad, kw in [
        (9, dict(order=1, skew=1)),
        (-1, dict(order=1, skew=1)),
        (2, dict(order=1, skew=2)),
        (2, dict(order=0, skew=0)),
    ]:
        with pytest.raises(ValueError):
            resolve_own_front(bad, tiles_per_dest=9, **kw)


# --- host-only: buckets and padding ------------------------------------------


def test_buckets_pick_the_measured_configs():
    small, large = DEFAULT_CONFIGS[0][1], DEFAULT_CONFIGS[1][1]
    assert config_for(1) == small and config_for(2048) == small
    assert config_for(2049) == large and config_for(16384) == large
    assert (small.tile_m, small.tile_n, large.tile_m, large.tile_n) == (256,) * 4
    assert (small.cluster_m, small.cluster_n) == (1, 2)
    assert (large.cluster_m, large.cluster_n) == (2, 2)
    assert granule(small) == 256 and granule(large) == 512


@pytest.mark.parametrize("m", [1, 255, 256, 700, 2048, 2049, 4096, 4097, 8192, 9000])
def test_padded_m_rounds_up_inside_the_bucket(m):
    p = padded_m(m)
    assert p >= m and p % granule(config_for(m)) == 0
    assert config_for(p) == config_for(m)
    assert p - m < granule(config_for(m))


def test_padded_m_takes_the_fewest_rows_a_bucket_runs():
    """A call runs with the fewest rows, ``m`` or more, that are whole granules of the
    bucket holding them: ``m`` rounded up in its own bucket or, past a bound that is no
    whole number of the bucket's granule, the next bucket's rows. The review's case:
    900 rows pad to 1024 under the first bucket, past its bound, so the call takes the
    second bucket's 1536 (granules of 768)."""
    small = DEFAULT_CONFIGS[0][1]
    c3 = GemmConfig(tile_m=256, tile_n=256, cluster_m=3, cluster_n=1)
    odd = ((1000, small), (None, c3))
    assert padded_m(900, odd) == 1536 and config_for(1536, odd) == c3
    for configs in (DEFAULT_CONFIGS, odd):
        ps = {m: padded_m(m, configs) for m in range(1, 10000)}
        fewest = None
        for r in range(max(ps.values()), 0, -1):
            if r % granule(config_for(r, configs)) == 0:
                fewest = r
            if r in ps:
                assert ps[r] == fewest, (r, ps[r], fewest)


# --- host-only: the window and the shape rules -------------------------------


@pytest.mark.parametrize(
    "world_size,m_max,n", [(2, 256, 1024), (4, 16384, 9216), (8, 512, 4096)]
)
def test_window_regions_are_aligned_and_disjoint(world_size, m_max, n):
    lay = window_layout(world_size, m_max, n)
    assert lay.recv % REGION_ALIGN == 0 and lay.ctrl % REGION_ALIGN == 0
    assert lay.recv + m_max * n * 2 <= lay.ctrl
    assert lay.ctrl + CTRL_BYTES == lay.total
    assert CTRL_SIG + 4 * MAX_WORLD <= CTRL_FLAG < CTRL_FLAG + 4 <= CTRL_CREDIT
    assert CTRL_CREDIT + CREDIT_LINES * LINE <= CTRL_BYTES and 4 * MAX_WORLD <= LINE
    s = n // world_size
    for m, src in product((256, m_max), range(world_size)):
        assert lay.recv_slot(src, m) == lay.recv + src * m * s * 2


def test_control_offsets_match_the_kernels():
    from mori.ops.gemm_ar_gfx1250 import _gfx1250_common as kc

    assert (CTRL_SIG, CTRL_FLAG, CTRL_CREDIT) == (
        kc.A2A_CTRL_SIG,
        kc.A2A_CTRL_FLAG,
        kc.A2A_CTRL_CREDIT,
    )
    assert (CREDIT_LINES, LINE) == (kc.A2A_CREDIT_LINES, kc.A2A_LINE)


def test_window_rejects_unsupported_world_sizes():
    for world_size in (1, 3, 6, 16):
        with pytest.raises(ValueError):
            window_layout(world_size, 256, 1024)


def test_shape_rules():
    cfg = GemmConfig()
    assert shape_problem(4, 2048, 9216, 6144, cfg) is None
    assert shape_problem(4, 2048, 9216, 6144, DEFAULT_CONFIGS[1][1]) is None
    assert "world_size" in shape_problem(3, 2048, 9216, 6144, cfg)
    assert shape_problem(4, 2048, 9216 + 256, 6144, cfg) is not None  # a tile straddles
    assert shape_problem(4, 2000, 9216, 6144, cfg) is not None  # m not padded
    assert shape_problem(4, 2048, 9216, 6000, cfg) is not None  # k
    assert WORLD_SIZES == (2, 4, 8)


# --- GPU: the op under torchrun ----------------------------------------------


def _gfx1250() -> bool:
    if not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return arch.split(":", 1)[0].startswith("gfx1250")


requires_gfx1250 = pytest.mark.skipif(not _gfx1250(), reason="needs gfx1250")


def _world_sizes():
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    want = [
        int(x) for x in os.environ.get("MORI_A2A_TEST_WORLDS", "2,4").split(",") if x
    ]
    return [w for w in want if w <= have] or [
        pytest.param(2, marks=pytest.mark.skip("needs 2 GPUs"))
    ]


def _run(world_size: int, case: str, *extra: str, timeout: int = 1800):
    env = os.environ.copy()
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
def test_matches_the_fp32_reference_at_several_m(world_size):
    """Both buckets, a call with one row and one with 700 (padded rows must be zero)."""
    for row in _run(world_size, "correct"):
        assert row["rel_l2"] <= REL_L2_LIMIT, row
        assert row["padding_zero"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("skew", [0, 1, 2])
def test_the_model_shape(world_size, skew):
    """MiniMax-M3's QKV width and hidden size: one call in each bucket, with every launch
    map."""
    rows = _run(
        world_size,
        "correct",
        "--shape-n",
        "9216",
        "--shape-k",
        "6144",
        "--m-max",
        "8192",
        "--rows",
        "2048,8192",
        "--skew",
        str(skew),
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_own_tiles_first(world_size):
    """own_front: the model shape in both buckets with it set (4, the default) and off
    (0), graph replays, the counters' wrap and the credit race."""
    for front in ("4", "0"):
        rows = _run(
            world_size,
            "correct",
            "--shape-n",
            "9216",
            "--shape-k",
            "6144",
            "--m-max",
            "8192",
            "--rows",
            "2048,8192",
            "--own-front",
            front,
        )
        for row in rows:
            assert row["rel_l2"] <= REL_L2_LIMIT, (front, row)
    (row,) = _run(world_size, "graph", "--calls", "4", "--own-front", "1")
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    (row,) = _run(world_size, "wrap", "--calls", "6", "--own-front", "1")
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    (row,) = _run(world_size, "race", "--own-front", "1")
    assert row["victim_rel_l2"] <= REL_L2_LIMIT, row
    assert row["others_rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_persistent_workgroups(world_size):
    """Two column tiles per workgroup: the model shape in both buckets, graph replays and
    the credit race."""
    rows = _run(
        world_size,
        "correct",
        "--shape-n",
        "9216",
        "--shape-k",
        "6144",
        "--m-max",
        "8192",
        "--rows",
        "2048,8192",
        "--skew",
        "1",
        "--persistent",
        "2",
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row
    (row,) = _run(world_size, "graph", "--calls", "4", "--persistent", "2")
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    (row,) = _run(world_size, "race", "--persistent", "2")
    assert row["victim_rel_l2"] <= REL_L2_LIMIT, row
    assert row["others_rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("skew", [0, 2])
def test_other_launch_maps_replay_and_keep_a_slow_reader_intact(world_size, skew):
    """The launch maps other than the default (skew=1) through graph replays and the
    credit race."""
    (row,) = _run(world_size, "graph", "--calls", "4", "--skew", str(skew))
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    (row,) = _run(world_size, "race", "--skew", str(skew))
    assert row["victim_rel_l2"] <= REL_L2_LIMIT, row
    assert row["others_rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_back_to_back_calls_switching_buckets(world_size):
    (row,) = _run(world_size, "repeat", "--calls", "8")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_graph_replays_with_new_operands(world_size):
    (row,) = _run(world_size, "graph", "--calls", "4")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_calls_across_the_counters_wrap(world_size):
    (row,) = _run(world_size, "wrap", "--calls", "6")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_credit_keeps_a_slow_reader_intact(world_size):
    """The last rank reads call 1's result 50 ms late while its peers run call 2."""
    (row,) = _run(world_size, "race")
    assert row["victim_rel_l2"] <= REL_L2_LIMIT, row
    assert row["others_rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_without_the_credit_the_race_is_real(world_size):
    """Negative control: the same schedule without the credit must corrupt the late
    read; if it does not, the test above proves nothing."""
    (row,) = _run(world_size, "race", "--no-credit")
    assert row["victim_rel_l2"] > 10 * REL_L2_LIMIT, row
