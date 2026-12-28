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
"""``GemmAllReduceAutoGfx1250Op``: one object routing each call by its rows to the
decode op (up to the crossover) or the prefill op (above it).

The host-only tests run anywhere: the padding rule and the default crossover. The
GPU tests need gfx1250 and two or more GPUs, and run
``gemm_ar_auto_gfx1250_worker.py`` under torchrun. The two ops' own tests are
``test_gemm_ar_decode_gfx1250.py`` and ``test_gemm_ar_gfx1250.py``.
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
    GemmConfig,
    decode_window_layout,
)
from mori.ops.gemm_ar_gfx1250.auto import (  # noqa: E402
    DEFAULT_CROSSOVER,
    fitting_crossover,
    padded_rows,
)

from . import kfd_settle  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("gemm_ar_auto_gfx1250_worker.py")

REL_L2_LIMIT = 6e-3
N, K = 5120, 2048
GRANULE = GemmConfig().tile_m * GemmConfig().cluster_m


def test_rows_up_to_the_crossover_stay_as_they_are():
    for m in (1, 2, 17, 255, 256, 511, DEFAULT_CROSSOVER - 1, DEFAULT_CROSSOVER):
        assert padded_rows(m, DEFAULT_CROSSOVER, GRANULE) == m


def test_rows_above_the_crossover_pad_to_whole_prefill_groups():
    for m in range(DEFAULT_CROSSOVER + 1, DEFAULT_CROSSOVER + 3 * GRANULE):
        p = padded_rows(m, DEFAULT_CROSSOVER, GRANULE)
        assert p % GRANULE == 0 and m <= p < m + GRANULE
        assert p > DEFAULT_CROSSOVER  # so a call routes on its padded rows


def test_padding_follows_the_crossover_given():
    assert padded_rows(257, 256, GRANULE) == 2 * GRANULE
    assert padded_rows(300, 512, GRANULE) == 300
    with pytest.raises(ValueError):
        padded_rows(0, 256, GRANULE)


def test_the_decode_op_has_a_bucket_for_the_default_crossover():
    assert max(DECODE_CONFIGS) >= DEFAULT_CROSSOVER
    for bound, cfg in DECODE_CONFIGS.items():
        assert cfg.problem(N, K) is None, bound
    lay = decode_window_layout(4, DEFAULT_CROSSOVER, N, DECODE_CONFIGS)
    assert lay.out + DEFAULT_CROSSOVER * N * 2 <= lay.total


def _wg(m, n):
    """Workgroups the decode op for calls of up to ``m`` rows launches (4 ranks)."""
    return decode_window_layout(4, m, n, DECODE_CONFIGS).max_wg


def test_the_crossover_fits_the_device():
    """The decode op needs its launch resident at once. A crossover whose decode op
    launches more workgroups than the device holds gives way to the largest decode
    bucket below it whose launch fits; a smaller m_max builds the decode op for fewer
    rows; without a device to ask the crossover stays."""
    big = 1 << 20
    cus = _wg(DEFAULT_CROSSOVER, N)  # the default's launch just fits
    fit = fitting_crossover(DEFAULT_CROSSOVER, big, 4, N, DECODE_CONFIGS, cus)
    assert fit == DEFAULT_CROSSOVER
    n = 2 * N  # a wider n: the default's launch does not fit
    cus = _wg(DEFAULT_CROSSOVER, n) - 1
    got = fitting_crossover(DEFAULT_CROSSOVER, big, 4, n, DECODE_CONFIGS, cus)
    assert got in DECODE_CONFIGS and got < DEFAULT_CROSSOVER and _wg(got, n) <= cus
    assert all(_wg(b, n) > cus for b in DECODE_CONFIGS if got < b < DEFAULT_CROSSOVER)
    small = fitting_crossover(DEFAULT_CROSSOVER, 100, 4, n, DECODE_CONFIGS, _wg(100, n))
    assert small == DEFAULT_CROSSOVER
    assert fitting_crossover(DEFAULT_CROSSOVER, big, 4, n, DECODE_CONFIGS, None) == (
        DEFAULT_CROSSOVER
    )
    with pytest.raises(ValueError):
        fitting_crossover(DEFAULT_CROSSOVER, big, 4, n, DECODE_CONFIGS, 1)


# --- GPU: the dispatcher under torchrun -------------------------------------------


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


def _side(m: int, crossover: int = DEFAULT_CROSSOVER) -> str:
    return "decode" if m <= crossover else "prefill"


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_both_sides_of_the_crossover_match_the_fp32_reference(world_size):
    ms = [1, 17, 256, 500, 512, 700, 768, 769, 1000, 1024, 1536]
    rows = _run(world_size, "correct", "--ms", ",".join(map(str, ms)))
    assert [row["m"] for row in rows] == ms
    for row in rows:
        assert row["op"] == _side(row["m"]), row
        assert row["rel_l2"] <= REL_L2_LIMIT, row
        assert row["output"], row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_routes_by_the_crossover_given(world_size):
    rows = _run(world_size, "correct", "--crossover", "256", "--ms", "200,256,257,512")
    for row in rows:
        assert row["op"] == _side(row["m"], 256), row
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_one_graph_mixing_both_ops_replays_with_new_operands(world_size):
    rows = _run(world_size, "graph", "--ms", "64,1024", "--calls", "4")
    assert [row["op"] for row in rows] == ["decode", "prefill"]
    for row in rows:
        assert row["rel_l2"] <= REL_L2_LIMIT, row


@requires_gfx1250
@pytest.mark.parametrize("world_size", _world_sizes())
def test_back_to_back_calls_switching_op(world_size):
    (row,) = _run(world_size, "repeat", "--ms", "1,1024,256,769,768,3", "--calls", "12")
    assert row["rel_l2"] <= REL_L2_LIMIT, row
