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
"""``mori.ops.gemm_ar_gfx1250``: the gfx1250 fused mxfp8 GEMM + all-reduce.

The host-only tests run anywhere: the ownership map, the window layout, the shape
rules and the operand preshuffles. The GPU tests need gfx1250 and two or more
GPUs, and run ``gemm_ar_gfx1250_worker.py`` under torchrun.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from itertools import product

import pytest

torch = pytest.importorskip("torch")

from mori.ops.gemm_ar_gfx1250 import (  # noqa: E402
    GemmConfig,
    column_tile,
    owner_of,
    preshuffle_w_scale,
    preshuffle_weight,
    shape_problem,
    slot_tile,
    window_layout,
)
from mori.ops.gemm_ar_gfx1250.layout import (  # noqa: E402
    BARRIERS,
    GEMM_PROFILES,
    MAX_WORLD,
    REGION_ALIGN,
    WORLD_SIZES,
)

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("gemm_ar_gfx1250_worker.py")

#: bf16 output of an fp32-accumulated GEMM, summed over ranks in fp32.
REL_L2_LIMIT = 1e-2


# --- host-only: ownership ---------------------------------------------------


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_every_group_of_column_tiles_goes_to_every_rank_once(world_size):
    """Within one row tile, the W column tiles of a group have W distinct owners,
    so each rank owns the same number of tiles and a group's stores fan out to
    every peer."""
    for tm, group in product(range(3 * world_size), range(5)):
        owners = {
            owner_of(tm, group * world_size + j, world_size) for j in range(world_size)
        }
        assert owners == set(range(world_size)), (tm, group, owners)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_column_tile_inverts_owner_of(world_size):
    for rank, tm, group in product(range(world_size), range(2 * world_size), range(5)):
        y = column_tile(rank, tm, group, world_size)
        assert y // world_size == group
        assert owner_of(tm, y, world_size) == rank


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_neighbouring_tiles_of_a_row_reach_every_owner(world_size):
    """The rotation: the tiles of a row with the same in-group position (what a
    persistent workgroup walks) do not all go to one owner."""
    for tm, j in product(range(world_size), range(world_size)):
        owners = {
            owner_of(tm, g * world_size + j, world_size) for g in range(world_size)
        }
        assert owners == set(range(world_size))


@pytest.mark.parametrize("world_size,m_tiles,groups", [(2, 4, 3), (4, 6, 5), (8, 3, 2)])
def test_slot_tiles_fill_each_owners_slot_exactly_once(world_size, m_tiles, groups):
    n_tiles = groups * world_size
    seen = {r: [] for r in range(world_size)}
    for tm, y in product(range(m_tiles), range(n_tiles)):
        seen[owner_of(tm, y, world_size)].append(slot_tile(tm, y, world_size, groups))
    for rank, tiles in seen.items():
        assert sorted(tiles) == list(range(m_tiles * groups)), rank


# --- host-only: the window ---------------------------------------------------


@pytest.mark.parametrize(
    "world_size,m_max,n", [(2, 128, 1024), (4, 4096, 5120), (8, 512, 4096)]
)
def test_window_regions_are_aligned_and_disjoint(world_size, m_max, n):
    lay = window_layout(world_size, m_max, n)
    assert lay.slot_bytes >= m_max * (n // world_size) * 2
    regions = [
        (lay.stage, world_size * lay.slot_bytes),
        (lay.out, m_max * n * 2),
        (lay.counters, 4 * BARRIERS),
        (lay.signals, 4 * BARRIERS * MAX_WORLD),
    ]
    for start, size in regions:
        assert start % REGION_ALIGN == 0
        assert start + size <= lay.total
    ends = sorted((s, s + z) for s, z in regions)
    for (_, end), (start, _) in zip(ends, ends[1:]):
        assert end <= start
    assert lay.slot(world_size - 1) + lay.slot_bytes <= lay.out
    assert lay.signal(BARRIERS - 1, MAX_WORLD - 1) + 4 <= lay.total


def test_window_rejects_unsupported_world_sizes():
    for world_size in (1, 3, 6, 16):
        with pytest.raises(ValueError):
            window_layout(world_size, 128, 1024 * 16)


# --- host-only: shapes and configs ------------------------------------------


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_the_model_like_shape_is_supported(world_size):
    assert shape_problem(world_size, 4096, 256 * world_size * 5, 2048) is None


@pytest.mark.parametrize(
    "world_size,m,n,k,needle",
    [
        (3, 128, 768 * 4, 1024, "world_size"),
        (4, 100, 4096, 1024, "multiple of tile_m"),
        (4, 128 * 3, 4096, 1024, "cluster_m"),
        (4, 256, 1536, 1024, "tile_n * world_size"),
        (4, 256, 4096, 256, "minimum"),
        (4, 256, 4096, 1000, "multiple of"),
        (4, 256, 4096, 640, "K tiles"),
    ],
)
def test_shape_problem_names_the_rule(world_size, m, n, k, needle):
    why = shape_problem(world_size, m, n, k)
    assert why is not None and needle in why, why


def test_every_listed_gemm_profile_builds_a_config():
    for tile_m, tile_n, tile_k, mw, nw, nb in GEMM_PROFILES:
        cfg = GemmConfig(tile_m, tile_n, tile_k, mw, nw, nb, cluster_m=2, cluster_n=1)
        assert cfg.problem() is None


@pytest.mark.parametrize(
    "cfg",
    [
        GemmConfig(tile_m=64),
        GemmConfig(num_buffers=2),  # (128, 256) has no two-buffer profile
        GemmConfig(cluster_m=1, cluster_n=1),  # the kernel multicasts within a cluster
        GemmConfig(cluster_m=8, cluster_n=4),
    ],
)
def test_config_problem_rejects(cfg):
    assert cfg.problem() is not None


# --- host-only: the operand preshuffles -------------------------------------


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def test_preshuffle_weight_matches_its_definition():
    """Element (n, k) lands at slab n//16, 32-K block k//32, half (k%32)//16, row
    n%16, byte k%16 -- the layout the GEMM's B tiles are loaded in."""
    n, k = 48, 96
    w = torch.arange(n * k, dtype=torch.int32).remainder(251).to(torch.uint8).view(n, k)
    got = _bytes(preshuffle_weight(w)).view(-1)
    want = torch.empty(n * k, dtype=torch.uint8)
    for r, c in product(range(n), range(k)):
        dst = (
            (((r // 16) * (k // 32) + c // 32) * 2 + (c % 32) // 16) * 256
            + (r % 16) * 16
            + c % 16
        )
        want[dst] = w[r, c]
    assert torch.equal(got, want)


def test_preshuffle_weight_keeps_the_dtype_and_rejects_bad_shapes():
    w = torch.zeros(32, 64, dtype=torch.float8_e4m3fn)
    out = preshuffle_weight(w)
    assert out.dtype == w.dtype and tuple(out.shape) == (32, 64)
    for shape in ((24, 64), (32, 48)):
        with pytest.raises(ValueError):
            preshuffle_weight(torch.zeros(shape, dtype=torch.uint8))


def test_preshuffle_w_scale_pads_rows_and_tiles_32_by_4():
    n, kb = 40, 8
    s = (
        torch.arange(n * kb, dtype=torch.int32)
        .remainder(200)
        .to(torch.uint8)
        .view(n, kb)
    )
    got = preshuffle_w_scale(s)
    assert tuple(got.shape) == (64, kb)
    padded = torch.full((64, kb), 0x7F, dtype=torch.uint8)
    padded[:n] = s
    want = torch.empty(64 * kb, dtype=torch.uint8)
    for r, c in product(range(64), range(kb)):
        dst = ((r // 32) * (kb // 4) + c // 4) * 128 + (r % 32) * 4 + c % 4
        want[dst] = padded[r, c]
    assert torch.equal(got.view(-1), want)


def test_preshuffle_w_scale_rejects_k_blocks_not_a_multiple_of_four():
    with pytest.raises(ValueError):
        preshuffle_w_scale(torch.zeros(32, 6, dtype=torch.uint8))


# --- GPU: the op under torchrun ---------------------------------------------


def _gfx1250() -> bool:
    if not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return arch.split(":", 1)[0].startswith("gfx1250")


requires_gfx1250 = pytest.mark.skipif(not _gfx1250(), reason="needs gfx1250")


def _world_sizes():
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [w for w in (2, 4) if w <= have] or [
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
    assert result.returncode == 0, output
    rows = [
        json.loads(line.removeprefix("RESULT_JSON "))
        for line in output.splitlines()
        if line.startswith("RESULT_JSON ")
    ]
    assert rows, output
    return rows


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_matches_the_fp32_reference_for_several_m(world_size):
    for row in _run(world_size, "correct"):
        assert row["rel_l2"] < REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_back_to_back_calls_with_new_operands(world_size):
    (row,) = _run(world_size, "repeat", "--calls", "12")
    assert row["rel_l2"] < REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_graph_replays_with_new_operands(world_size):
    (row,) = _run(world_size, "graph", "--calls", "6")
    assert row["rel_l2"] < REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_calls_across_the_barrier_counters_wrap(world_size):
    """The arrival counters start three calls short of wrapping past 2**32."""
    (row,) = _run(world_size, "wrap", "--calls", "6")
    assert row["rel_l2"] < REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_every_gemm_profile(world_size):
    for row in _run(world_size, "configs"):
        assert row["rel_l2"] < REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_a_model_like_shape_over_four_ranks():
    """[M, 2048] x [5120, 2048] at M = 4096: whole cluster rows, a full-width N."""
    rows = _run(
        4, "correct", "--m-max", "4096", "--shape-n", "5120", "--shape-k", "2048"
    )
    for row in rows:
        assert row["rel_l2"] < REL_L2_LIMIT, row
