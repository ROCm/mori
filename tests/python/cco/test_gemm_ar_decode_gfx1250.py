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
"""``GemmAllReduceDecodeGfx1250Op``: the gfx1250 decode GEMM + all-reduce.

The host-only tests run anywhere: the configs, the buckets and the window layout.
The GPU tests need gfx1250 and two or more GPUs, and run
``gemm_ar_decode_gfx1250_worker.py`` under torchrun.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

from mori.ops.gemm_ar_gfx1250 import (  # noqa: E402
    DECODE_CONFIGS,
    DecodeConfig,
    decode_window_layout,
)
from mori.ops.gemm_ar_gfx1250.decode_layout import (  # noqa: E402
    REGION_ALIGN,
    WORLD_SIZES,
    config_for,
    used_configs,
)

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("gemm_ar_decode_gfx1250_worker.py")

#: The tolerance for the decode op (the gfx950 gemm_ar cases'): every rank's
#: output within this relative L2 error of the fp32 reference.
REL_L2_LIMIT = 6e-3
N, K = 5120, 2048


# --- host-only: configs, buckets, layout ------------------------------------------


@pytest.mark.parametrize("bound", sorted(DECODE_CONFIGS))
def test_every_default_config_serves_the_model_shape(bound):
    assert DECODE_CONFIGS[bound].problem(N, K) is None


@pytest.mark.parametrize(
    "cfg, needle",
    [
        (DecodeConfig(tile_m=8), "tile_m"),
        (DecodeConfig(tile_n=48), "tile_n"),
        (DecodeConfig(tile_k=64), "tile_k"),
        (DecodeConfig(num_buffers=6), "num_buffers"),
        (DecodeConfig(poll_group=-1), "poll_group"),
        (DecodeConfig(m_warp=1, n_warp=1), "m_warp * n_warp"),
        (DecodeConfig(tile_m=16, m_warp=2, n_warp=2), "whole 16x16"),
    ],
)
def test_config_problem_names_the_rule(cfg, needle):
    assert needle in cfg.problem(N, K)


def test_k_needs_whole_pipeline_stages():
    # num_buffers - 1 K tiles is the fewest: all of them in flight before computing
    assert DecodeConfig(tile_k=1024, num_buffers=3).problem(N, 2048) is None
    assert "num_buffers" in DecodeConfig(tile_k=1024, num_buffers=4).problem(N, 2048)


def test_each_m_takes_its_buckets_config():
    bounds = sorted(DECODE_CONFIGS)
    for m in range(1, bounds[-1] + 1):
        bound = next(b for b in bounds if m <= b)
        assert config_for(m, DECODE_CONFIGS) is DECODE_CONFIGS[bound]
    with pytest.raises(ValueError):
        config_for(bounds[-1] + 1, DECODE_CONFIGS)


def test_only_the_buckets_up_to_m_max_must_serve_the_shape():
    """A decode op uses the buckets up to the one that holds ``m_max``, and only those
    must serve ``n`` and ``k``. The review's case: n = 2880 with m_max = 16, which the
    16-row bucket serves and the 128-column buckets above it do not."""
    used = used_configs(16, DECODE_CONFIGS)
    assert list(used) == [16]
    assert list(used_configs(17, DECODE_CONFIGS)) == [16, 32]
    assert list(used_configs(max(DECODE_CONFIGS), DECODE_CONFIGS)) == sorted(
        DECODE_CONFIGS
    )
    with pytest.raises(ValueError):
        used_configs(max(DECODE_CONFIGS) + 1, DECODE_CONFIGS)
    assert all(c.problem(2880, 2048) is None for c in used.values())
    assert any(c.problem(2880, 2048) is not None for c in DECODE_CONFIGS.values())
    lay = decode_window_layout(4, 16, 2880, DECODE_CONFIGS)
    assert lay.max_wg == DECODE_CONFIGS[16].grid(16, 2880)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("m_max", [1, 16, 100, 256])
def test_window_regions_are_aligned_disjoint_and_hold_every_grid(world_size, m_max):
    lay = decode_window_layout(world_size, m_max, N, DECODE_CONFIGS)
    for off in (lay.inbox, lay.counters, lay.out, lay.total):
        assert off % REGION_ALIGN == 0
    assert lay.inbox < lay.counters < lay.out < lay.total
    # the last region of the last sender ends before the counters
    assert lay.region(world_size - 1, 1, lay.max_wg - 1) + lay.region_bytes <= (
        lay.counters
    )
    assert lay.dflag(world_size - 1, 1, lay.max_wg - 1) + 4 <= lay.out
    assert lay.counters + lay.max_wg * 4 <= lay.dflags
    assert lay.out + m_max * N * 2 <= lay.total
    for m in range(1, m_max + 1):
        cfg = config_for(m, DECODE_CONFIGS)
        assert cfg.grid(m, N) <= lay.max_wg
        assert cfg.region_bytes <= lay.region_bytes


# --- GPU: the op under torchrun ---------------------------------------------------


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
def test_matches_the_fp32_reference_at_every_bucket_and_odd_m(world_size):
    rows = _run(
        world_size, "correct", "--ms", "1,2,3,5,8,16,17,32,33,64,100,128,200,256"
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
@pytest.mark.parametrize("transport, words", [(0, 2), (0, 3), (1, 2), (2, 2)])
def test_every_exchange_format_in_every_bucket(world_size, transport, words):
    rows = _run(
        world_size,
        "correct",
        "--ms",
        "1,5,16,17,64,100,256",
        "--transport",
        str(transport),
        "--line-words",
        str(words),
    )
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_formats_alternating_call_after_call(world_size):
    """Buckets with different formats (LL, flag, two-stage) share the inbox
    regions and the counters."""
    (row,) = _run(world_size, "mixed", "--ms", "1,256,17,64,128,3", "--calls", "12")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_back_to_back_calls_changing_bucket(world_size):
    (row,) = _run(world_size, "repeat", "--ms", "1,256,17,64,3,128,33", "--calls", "14")
    assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_graph_replays_with_new_operands(world_size):
    for row in _run(world_size, "graph", "--ms", "1,64,256", "--calls", "5"):
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_calls_across_the_flag_counters_wrap(world_size):
    """Every workgroup's counter starts three calls short of wrapping past 2**32."""
    (row,) = _run(world_size, "wrap", "--ms", "16,256,1", "--calls", "6")
    assert row["rel_l2"] <= REL_L2_LIMIT, row
    assert row["wrapped"] == row["used_by_every_call"], row
