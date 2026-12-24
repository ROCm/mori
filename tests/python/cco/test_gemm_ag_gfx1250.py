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
"""``mori.ops.gemm_ag_gfx1250``: the gfx1250 fused mxfp8 GEMM + all-gather.

The host-only tests run anywhere: the buckets and padding, the chunks of the copy-engine
transport, the window layout and the shape rules. The GPU tests need gfx1250 and run
``gemm_ag_gfx1250_worker.py`` under torchrun (``MORI_AG_TEST_WORLDS``, default "2,4": the
world sizes to run), on each path (``cu``, ``sdma``, ``split``). Correctness is every
rank's rel L2 against an
fp32 reference computed on the CPU for sampled rows, at most 6e-3; no bit equality is
asked.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

from mori.ops.gemm_ag_gfx1250 import (  # noqa: E402
    DEFAULT_BUCKETS,
    SDMA_QUEUES,
    TRANSPORTS,
    Bucket,
    bucket_for,
    chunk_m_tiles,
    chunks,
    padded_m,
    padded_rows,
    resolve_buckets,
    shape_problem,
    window_layout,
)
from mori.ops.gemm_ag_gfx1250.layout import (  # noqa: E402
    CREDIT_LINES,
    CTRL_BYTES,
    CTRL_CHUNK,
    CTRL_CREDIT,
    CTRL_DEVCOMM,
    CTRL_FLAG,
    CTRL_SIG,
    LINE,
    MAX_CHUNKS,
    MAX_WORLD,
    REGION_ALIGN,
    WORLD_SIZES,
)
from mori.ops.gemm_ar_gfx1250 import GemmConfig  # noqa: E402

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("gemm_ag_gfx1250_worker.py")

#: the correctness bound: every rank within 6e-3 of the fp32 reference
REL_L2_LIMIT = 6e-3
#: the GPU tests' variants: one per path
VARIANTS = {t: ("--transport", t) for t in TRANSPORTS}
#: a CU count for the host-only chunk tests (an example: the op reads the device's)
CUS = 304


# --- host-only: buckets, padding and chunks ----------------------------------


def test_default_buckets():
    small, mid, large = DEFAULT_BUCKETS
    assert (small.hi, mid.hi, large.hi) == (2048, 4096, None)
    assert (small.config.tile_m, small.config.tile_n) == (128, 128)
    assert (mid.config.tile_m, mid.config.tile_n) == (128, 256)
    assert (large.config.tile_m, large.config.tile_n) == (128, 256)
    assert (small.transport, mid.transport, large.transport) == ("cu", "split", "sdma")
    assert bucket_for(1) == small and bucket_for(2048) == small
    assert bucket_for(2049) == mid and bucket_for(4096) == mid
    assert bucket_for(4097) == large and bucket_for(16384) == large
    for b in DEFAULT_BUCKETS:
        assert b.transport in TRANSPORTS and b.config.problem() is None


def test_resolve_buckets_forces_a_transport_and_checks():
    for t in TRANSPORTS:
        assert all(b.transport == t for b in resolve_buckets(None, t))
    cfg = GemmConfig()
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(2048, cfg, "cu"),))  # the last bound must be None
    with pytest.raises(ValueError):
        resolve_buckets(
            (Bucket(4096, cfg, "cu"), Bucket(2048, cfg, "cu"), Bucket(None, cfg, "cu"))
        )
    with pytest.raises(ValueError):
        resolve_buckets((Bucket(None, cfg, "tdm"),))


@pytest.mark.parametrize(
    "n,cus,want", [(2048, CUS, (16, 32)), (1024, CUS, (32, 32)), (2048, 64, (4, 8))]
)
def test_chunks_are_about_one_round_of_whole_clusters(n, cus, want):
    small, _, large = DEFAULT_BUCKETS
    got = (chunk_m_tiles(small.config, n, cus), chunk_m_tiles(large.config, n, cus))
    assert got == want
    for b, t in zip((small, large), got):
        assert t % b.config.cluster_m == 0 and t <= 32


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize(
    "m", [1, 511, 512, 700, 2048, 2049, 4096, 4224, 5000, 8192, 9000, 16384]
)
def test_padded_m_rounds_up_to_whole_groups_and_chunks(transport, m):
    b = bucket_for(m, resolve_buckets(None, transport))
    tiles = chunk_m_tiles(b.config, 2048, CUS)
    p = padded_m(m, b, tiles)
    cfg = b.config
    assert p >= m and p % (cfg.tile_m * cfg.cluster_m) == 0
    if transport == "sdma":
        gx = p // cfg.tile_m
        nch = chunks(p, cfg, tiles)
        assert gx % nch == 0 and (gx // nch) % cfg.cluster_m == 0
        assert gx // nch <= tiles and nch <= MAX_CHUNKS
    else:
        assert p - m < cfg.tile_m * cfg.cluster_m


def _tiles(buckets, n=2048):
    """Each SDMA bucket's ``chunk_m_tiles``, by bucket."""
    return {
        b: chunk_m_tiles(b.config, n, CUS) for b in buckets if b.transport == "sdma"
    }


def _check_padded_rows(buckets, top):
    """``padded_rows(m)`` for ``m`` up to ``top`` is the fewest rows, ``m`` or more, that
    the bucket holding them runs (``padded_m`` under that bucket keeps them)."""
    tiles = _tiles(buckets)
    ps = {m: padded_rows(m, buckets, tiles) for m in range(1, top + 1)}
    fewest = None
    for r in range(max(ps.values()), 0, -1):
        b = bucket_for(r, buckets)
        if padded_m(r, b, tiles.get(b, 0)) == r:
            fewest = r
        if r in ps:
            assert ps[r] == fewest, (r, ps[r], fewest)


@pytest.mark.parametrize("transport", (None,) + TRANSPORTS)
def test_padded_rows_stay_in_the_default_buckets(transport):
    """The default bounds are row counts their buckets run: no call leaves its bucket."""
    bk = resolve_buckets(None, transport)
    tiles = _tiles(bk)
    for m in range(1, 10000):
        b = bucket_for(m, bk)
        assert padded_rows(m, bk, tiles) == padded_m(m, b, tiles.get(b, 0))
    _check_padded_rows(bk, 10000)


def test_padded_rows_past_a_bound_the_bucket_does_not_run():
    """A call runs with the fewest rows, ``m`` or more, that the bucket holding them runs:
    past a bound its bucket does not run, the next bucket's from its first row."""
    cfg = DEFAULT_BUCKETS[0].config
    g = cfg.tile_m * cfg.cluster_m
    cu_odd = (Bucket(4 * g - 1, cfg, "cu"), Bucket(None, cfg, "sdma"))
    want = padded_m(4 * g, cu_odd[1], chunk_m_tiles(cfg, 2048, CUS))
    assert padded_rows(4 * g - 1, cu_odd, _tiles(cu_odd)) == want
    # on sdma the rows also split into whole chunks of whole clusters: some whole
    # number of groups is no row count of the bucket
    sdma, tiles = Bucket(None, cfg, "sdma"), chunk_m_tiles(cfg, 2048, CUS)
    hi = next(h for h in range(g, 64 * g, g) if padded_m(h, sdma, tiles) != h)
    sdma_odd = (Bucket(hi, cfg, "sdma"), Bucket(None, cfg, "cu"))
    assert padded_rows(hi, sdma_odd, _tiles(sdma_odd)) == hi + g
    for buckets in (cu_odd, sdma_odd):
        _check_padded_rows(buckets, 10000)


def test_the_model_shape_runs_whole_chunks_without_padding():
    """wkv_gate (N=2048) with every bucket on ``sdma`` (chunks of 16 and 32 row tiles): one
    chunk at M <= 4096, two at 8192, four at 16384."""
    for m, want in [(2048, 1), (4096, 1), (8192, 2), (16384, 4)]:
        b = bucket_for(m, resolve_buckets(None, "sdma"))
        tiles = chunk_m_tiles(b.config, 2048, CUS)
        assert padded_m(m, b, tiles) == m
        assert chunks(m, b.config, tiles) == want


# --- host-only: the window and the shape rules -------------------------------


@pytest.mark.parametrize(
    "world_size,m_max,n", [(2, 512, 1024), (4, 16384, 2048), (8, 512, 4096)]
)
def test_window_regions_are_aligned_and_disjoint(world_size, m_max, n):
    lay = window_layout(world_size, m_max, n)
    assert lay.recv % REGION_ALIGN == 0 and lay.ctrl % REGION_ALIGN == 0
    assert lay.recv + world_size * m_max * n * 2 <= lay.ctrl
    assert lay.ctrl + CTRL_BYTES == lay.total
    assert CTRL_SIG + 4 * MAX_WORLD <= CTRL_DEVCOMM < CTRL_DEVCOMM + 8 <= CTRL_FLAG
    assert CTRL_FLAG + 4 <= CTRL_CHUNK
    assert CTRL_CHUNK + MAX_CHUNKS * LINE <= CTRL_CREDIT
    assert CTRL_CREDIT + CREDIT_LINES * LINE <= CTRL_BYTES and 4 * MAX_WORLD <= LINE
    for m in (512, m_max):
        for src in range(world_size):
            assert lay.recv_slot(src, m) == lay.recv + src * m * n * 2


def test_control_offsets_match_the_kernels():
    from mori.ops.gemm_ar_gfx1250 import _gfx1250_common as kc

    assert (CTRL_SIG, CTRL_FLAG, CTRL_CREDIT) == (
        kc.A2A_CTRL_SIG,
        kc.A2A_CTRL_FLAG,
        kc.A2A_CTRL_CREDIT,
    )
    assert (CREDIT_LINES, LINE) == (kc.A2A_CREDIT_LINES, kc.A2A_LINE)
    assert (CTRL_DEVCOMM, CTRL_CHUNK, MAX_CHUNKS) == (
        kc.AG_CTRL_DEVCOMM,
        kc.AG_CTRL_CHUNK,
        kc.AG_MAX_CHUNKS,
    )
    assert 1 <= SDMA_QUEUES <= 8


def test_window_rejects_unsupported_world_sizes():
    for world_size in (1, 3, 6, 16):
        with pytest.raises(ValueError):
            window_layout(world_size, 512, 1024)


def test_shape_rules():
    small, _, large = (b.config for b in DEFAULT_BUCKETS)
    assert shape_problem(4, 2048, 2048, 7168, small) is None
    assert shape_problem(4, 4096, 2048, 7168, large) is None
    assert "world_size" in shape_problem(3, 2048, 2048, 7168, small)
    assert (
        shape_problem(4, 2048, 2048 + 128, 7168, small) is not None
    )  # column clusters
    assert shape_problem(4, 2000, 2048, 7168, small) is not None  # m not padded
    assert shape_problem(4, 2048, 2048, 7000, small) is not None  # k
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
        int(x) for x in os.environ.get("MORI_AG_TEST_WORLDS", "2,4").split(",") if x
    ]
    return [w for w in want if w <= have] or [
        pytest.param(2, marks=pytest.mark.skip("needs 2 GPUs"))
    ]


#: seconds one torchrun launch may take (compiles included) before the test fails
TIMEOUT = int(os.environ.get("MORI_AG_TEST_TIMEOUT", "900"))


def _run(world_size: int, case: str, *extra: str, timeout: int = TIMEOUT):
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
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_matches_the_fp32_reference_at_several_m(world_size, variant):
    """Every bucket, a call with one row and one with 700 (padded rows must be zero)."""
    for row in _run(world_size, "correct", *VARIANTS[variant]):
        assert row["rel_l2"] <= REL_L2_LIMIT, row
        assert row["padding_zero"], row
        assert row["transport"] == variant, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_model_shape(world_size, variant):
    """DeepSeek-V4-Pro's wkv_gate (N=2048, K=7168) at the target M: every bucket, and with
    ``sdma`` one, one, two and four chunks (every queue)."""
    rows = _run(
        world_size,
        "correct",
        "--shape-n",
        "2048",
        "--shape-k",
        "7168",
        "--m-max",
        "16384",
        "--rows",
        "2048,4096,8192,16384",
        *VARIANTS[variant],
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_back_to_back_calls_switching_buckets(world_size, variant):
    (row,) = _run(world_size, "repeat", "--calls", "8", *VARIANTS[variant])
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_graph_replays_with_new_operands(world_size, variant):
    (row,) = _run(world_size, "graph", "--calls", "4", *VARIANTS[variant])
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_calls_across_the_counters_wrap(world_size, variant):
    (row,) = _run(world_size, "wrap", "--calls", "6", *VARIANTS[variant])
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_credit_keeps_a_slow_reader_intact(world_size, variant):
    """The last rank reads call 1's result 50 ms late while its peers run call 2."""
    (row,) = _run(world_size, "race", *VARIANTS[variant])
    assert row["victim_rel_l2"] <= REL_L2_LIMIT, row
    assert row["others_rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_without_the_credit_the_race_is_real(world_size, variant):
    """Negative control: the same schedule without the credit must corrupt the late
    read; if it does not, the test above proves nothing."""
    (row,) = _run(world_size, "race", "--no-credit", *VARIANTS[variant])
    assert row["victim_rel_l2"] > 10 * REL_L2_LIMIT, row
