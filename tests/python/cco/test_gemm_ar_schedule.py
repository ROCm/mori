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
"""Public scheduling contracts: the planner without GPU resources, then its plans
on real ranks through gemm_ar_schedule_worker.py."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("torch")
pytest.importorskip("flydsl")
from mori.ops.gemm_ar import GemmAllReduceOp  # noqa: E402
from mori.ops.gemm_ar.layout import GATHER_BANDS, pipe_counter_slots  # noqa: E402
from mori.ops.gemm_ar.op import padded_m, supports  # noqa: E402


@pytest.fixture
def make_op(monkeypatch):
    monkeypatch.setattr("mori.ops.gemm_ar.op.from_gpu_ptr", Mock())

    def make(world=8, **kwargs):
        comm = Mock(nranks=world, rank=0)
        comm.alloc_mem.side_effect = lambda size: SimpleNamespace(
            ptr=4096, size=size, close=Mock()
        )
        defaults = dict(
            n=7168 if world == 8 else 5120,
            k=2048,
            m_max=16384,
            quant="blockscale" if world == 8 else "mxfp8",
            schedule="wo_b",
        )
        defaults.update(kwargs)
        return GemmAllReduceOp(comm, **defaults)

    return make


@pytest.mark.parametrize("world", [8, 4])
@pytest.mark.parametrize("m_max", [4200, 8200, 11264, 16384])
def test_capacity_covers_all_plans_and_matches_allocation(make_op, world, m_max):
    op = make_op(world, m_max=m_max)
    assert op.window_bytes == GemmAllReduceOp.window_bytes_for(
        world, n=op.n, k=op.k, m_max=m_max, quant=op.quant, schedule="wo_b"
    )
    cfgs = []
    # All legacy physical shapes and all measured logical shapes can coexist.
    ms = list(range(world * op.block_m, op.m_max + 1, world * op.block_m))
    ms += [m for m in (4200, 8200, 11264, 13312) if m <= m_max]
    for m in ms:
        mp = op.padded_m(m)
        cfgs.append(op._make_cfg(mp, m))
    assert (
        len(
            {
                (c.lock_off, c.input_off, c.output_off, c.recv_off, c.window_bytes)
                for c in cfgs
            }
        )
        == 1
    )
    assert all(c.counter_chunks <= c.counter_capacity_eff for c in cfgs)
    assert all(c.window_bytes == op.window_bytes for c in cfgs)
    ranges = sorted(
        set((c.counter_off, c.counter_off + c.counter_set_bytes) for c in cfgs)
    )
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))


def test_same_padded_m_different_chunk_protocols_have_disjoint_slots(make_op):
    op = make_op()
    tuned = op._make_cfg(op.padded_m(8200), 8200)
    fallback = op._make_cfg(9216)
    assert tuned.m == fallback.m == 9216
    assert (tuned.counter_chunks, fallback.counter_chunks) == (5, 3)
    assert tuned.counter_off != fallback.counter_off
    assert op._row_plan(9216, 8200) != op._row_plan(9216)
    assert op._make_cfg(9216, 8200) == tuned


def test_preparation_order_does_not_select_the_next_call(make_op):
    op = make_op(4)
    m1, m2 = op.padded_m(4200), op.padded_m(8200)
    assert (m1, m2) == (4224, 8256)
    assert op._make_cfg(m1, 4200).counter_chunks == 5
    assert op._make_cfg(m2, 8200).counter_chunks == 9
    with pytest.raises(ValueError, match="logical_m"):
        op._row_plan(m1)
    with pytest.raises(ValueError, match="logical_m"):
        op._row_plan(m1, 8200)


@pytest.mark.parametrize("world", [8, 4])
def test_unmeasured_inputs_keep_legacy_policy(make_op, world):
    op = make_op(world)
    for m in (1, 4096, 4201, 8199, 11265, 16384):
        plan = op._row_plan(op.padded_m(m), m)
        assert plan == (padded_m(m, world, op.block_m), 0, False)
    for kwargs in (
        dict(k=4096),
        dict(n=8192),
        dict(schedule="default"),
        dict(gather_dtype="fp8"),
    ):
        other = make_op(world, **kwargs)
        assert not other._schedule.overrides
        assert other._schedule.counter_capacity == 8


@pytest.mark.parametrize("world", [8, 4])
def test_profile_applies_only_on_the_arch_it_was_fitted_on(make_op, monkeypatch, world):
    """The wo_b plans are MI355X timings; MI300X/MI308X keep the default plan."""
    monkeypatch.setattr("mori.ops.gemm_ar.op._device_arch", lambda: "gfx950")
    assert make_op(world)._schedule.overrides
    for arch in ("gfx942", None):
        monkeypatch.setattr("mori.ops.gemm_ar.op._device_arch", lambda arch=arch: arch)
        op = make_op(world)
        assert not op._schedule.overrides
        assert op._row_plan(op.padded_m(4200), 4200) == (
            padded_m(4200, world, op.block_m),
            0,
            False,
        )


@pytest.mark.parametrize("gather", ["bf16", "fp8"])
def test_fp8_wire_has_explicit_storage_and_profile(make_op, gather):
    op = make_op(4, scatter_dtype="fp8", gather_dtype=gather)
    cfg = op._make_cfg(op.padded_m(8200), 8200)
    assert cfg.fp8_scatter and cfg.counter_chunks == 9
    assert op.window_bytes == GemmAllReduceOp.window_bytes_for(
        4,
        n=op.n,
        k=op.k,
        m_max=16384,
        quant=op.quant,
        schedule="wo_b",
        scatter_dtype="fp8",
        gather_dtype=gather,
    )
    assert op._row_plan(op.padded_m(11264), 11264).chunk_bands == 0
    assert supports(
        8200,
        op.n,
        op.k,
        4,
        quant=op.quant,
        scatter_dtype="fp8",
        gather_dtype=gather,
        schedule="wo_b",
    )


@pytest.mark.parametrize("kwargs", [dict(schedule="typo"), dict(scatter_dtype="FP8")])
def test_invalid_modes_fail_before_allocation(make_op, kwargs):
    assert not supports(4200, 5120, 2048, 4, quant="mxfp8", **kwargs)
    with pytest.raises(ValueError):
        make_op(4, **kwargs)


@pytest.mark.parametrize(
    "schedule,expect",
    [
        # wo_b's Flash plans at 4200/8200 relax the rows and 11264's chunk bands do
        # not divide its 11 bands: those keep the default schedule.
        ("wo_b", {4200: 0, 8200: 0, 11264: 0, 16384: 2}),
        # 5, 3 and 1 chunks would take 1 group, which pipelines nothing: those keep
        # the default schedule too. 16384's 8 chunks take 2.
        ("default", {4200: 0, 8200: 0, 11264: 0, 16384: 2}),
        # 2, 4, 6 and 8 chunks (padded to 2048, 4096, 12288 and 16384): every M
        # pipelines, as in the tp4-mxfp8-pipe-default case below.
        ("default", {2000: 2, 4000: 2, 12000: 2, 16384: 2}),
    ],
)
def test_pipe_groups_per_plan(make_op, schedule, expect):
    op = make_op(4, schedule=schedule, pipe_groups=2)
    for m, groups in expect.items():
        mp = op.padded_m(m)
        plan = op._row_plan(mp, m)
        assert op._pipe_groups_for(op._make_cfg(mp, m), plan) == groups, m
    assert (
        make_op(4, schedule=schedule)._pipe_groups_for(
            op._make_cfg(16384, 16384), op._row_plan(16384, 16384)
        )
        == 0
    )


@pytest.mark.parametrize(
    "world,kwargs,match",
    [
        (4, dict(pipe_groups=5), r"0 \(off\) or 2-4"),
        (4, dict(pipe_groups=1), r"0 \(off\) or 2-4, got 1 \(one group pipelines"),
        (4, dict(pipe_groups=2, gather_dtype="fp8"), "BF16 on both"),
        (4, dict(pipe_groups=2, scatter_dtype="fp8"), "BF16 on both"),
        (8, dict(pipe_groups=2, gather_dtype="fp8"), "BF16 on both"),
        (4, dict(pipe_groups=2, quant="bf16", schedule="default"), "fp8 quantisation"),
    ],
)
def test_pipe_groups_constraints_fail_before_allocation(make_op, world, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_op(world, **kwargs)
    n = 7168 if world == 8 else 5120
    quant = kwargs.get("quant", "blockscale" if world == 8 else "mxfp8")
    rest = {k: v for k, v in kwargs.items() if k != "quant"}
    assert not supports(16384, n, 2048, world, quant=quant, **rest)
    assert supports(16384, 5120, 2048, 4, quant="mxfp8", pipe_groups=2)
    assert supports(16384, 7168, 2048, 8, quant="blockscale", pipe_groups=2)


def test_pipe_groups_does_not_change_the_window_up_to_four_ranks(make_op):
    op = make_op(4, pipe_groups=2)
    sizing = dict(n=op.n, k=op.k, m_max=16384, quant=op.quant, schedule="wo_b")
    assert (
        op.window_bytes
        == GemmAllReduceOp.window_bytes_for(4, **sizing)
        == GemmAllReduceOp.window_bytes_for(4, pipe_groups=2, **sizing)
    )
    assert op._make_cfg(16384, 16384).gather_bands == GATHER_BANDS


@pytest.mark.parametrize("schedule", ["wo_b", "default"])
def test_pipe_groups_widens_the_counters_above_four_ranks(make_op, schedule):
    """At 8 ranks the pipe's counters (4 tickets, 8 posted counts) outgrow the
    default 8 band counters: a pipelined op takes 12 per shape, every M of it
    alike, and the window grows by exactly those bytes, as sized ahead."""
    op = make_op(8, pipe_groups=2, schedule=schedule)
    plain = make_op(8, schedule=schedule)
    sizing = dict(n=op.n, k=op.k, m_max=16384, quant=op.quant, schedule=schedule)
    assert op.window_bytes == GemmAllReduceOp.window_bytes_for(
        8, pipe_groups=2, **sizing
    )
    assert plain.window_bytes == GemmAllReduceOp.window_bytes_for(8, **sizing)
    cfg, base = op._make_cfg(16384, 16384), plain._make_cfg(16384, 16384)
    assert cfg.gather_bands == pipe_counter_slots(8) == 12
    assert base.gather_bands == GATHER_BANDS
    assert op.window_bytes - plain.window_bytes == (
        cfg.gather_counter_bytes - base.gather_counter_bytes
    )
    # Only the counters move the payload: the same regions, shifted alike.
    assert cfg.output_off - cfg.input_off == base.output_off - base.input_off
    # Every M plans as at 4 ranks: 2 or more chunks that 2 divides pipeline.
    for m, groups in {2048: 2, 4096: 2, 8192: 2, 16384: 2}.items():
        mp = op.padded_m(m)
        if op._row_plan(mp, m) != (mp, 0, False):
            continue  # a fitted wo_b plan: the per-plan test's business
        assert op._pipe_groups_for(op._make_cfg(mp, m), op._row_plan(mp, m)) == groups


def test_sizing_requires_target_k_and_positive_slots():
    with pytest.raises(ValueError, match="k is required"):
        GemmAllReduceOp.window_bytes_for(8, m_max=16384, n=7168, schedule="wo_b")
    with pytest.raises(ValueError, match="positive"):
        GemmAllReduceOp.window_bytes_for(8, m_max=16384, n=7168, max_shapes=0)


def test_tuned_self_test_rejects_nonfinite_output(make_op, monkeypatch):
    import torch

    op = make_op(4)
    plan = SimpleNamespace(
        input=Mock(), output=torch.full((1,), float("nan")), parts={"order": ()}
    )
    monkeypatch.setattr(op, "_compiled", lambda *args: plan)
    # Preserve injected output through the self-test's zeroing operation.
    monkeypatch.setattr(plan.output, "zero_", lambda: None)
    monkeypatch.setattr("mori.ops.gemm_ar.op.fx.Stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    with pytest.raises(RuntimeError, match="self-test failed"):
        op.self_test(4200)


# ── the public op on real ranks (gemm_ar_schedule_worker.py) ─────────────────

_WORKER = Path(__file__).resolve().parent / "gemm_ar_schedule_worker.py"


@pytest.mark.parametrize(
    "world,args",
    [
        # wo_b has fitted blockscale plans for TP8 only (_Schedule in op.py), so a
        # pull request keeps this case; a TP4 blockscale one would get the default.
        pytest.param(8, ["--quant", "blockscale"], id="tp8-blockscale"),
        pytest.param(
            8,
            ["--quant", "blockscale", "--schedule", "default"],
            id="tp8-blockscale-default",
            marks=pytest.mark.ci_full,
        ),
        pytest.param(
            4,
            ["--quant", "mxfp8"],
            id="tp4-mxfp8",
            marks=pytest.mark.gpu_group,
        ),
        pytest.param(
            4,
            ["--quant", "mxfp8", "--scatter", "fp8"],
            id="tp4-fp8-scatter",
            marks=pytest.mark.gpu_group,
        ),
        # pipe_groups beside wo_b's relaxed-row plans (mixed pipelined and default
        # calls on one op), and with every M pipelined, at 2-8 chunks: at the
        # worker's own M values the default schedule pipelines only 16384.
        pytest.param(
            4,
            ["--quant", "mxfp8", "--pipe-groups", "2"],
            id="tp4-mxfp8-pipe",
            marks=pytest.mark.gpu_group,
        ),
        pytest.param(
            4,
            [
                "--quant",
                "mxfp8",
                "--schedule",
                "default",
                "--pipe-groups",
                "2",
                "--ms",
                "2000,4000,12000,16384",
            ],
            id="tp4-mxfp8-pipe-default",
            marks=pytest.mark.gpu_group,
        ),
        # pipe_groups at 8 ranks, whose counters outgrow the gather's default 8 band
        # counters (12): every M pipelined, at 2-8 chunks. Not gpu_group, whose
        # launches get 4 GPUs: a pull request runs it with the 8-rank cases.
        pytest.param(
            8,
            [
                "--quant",
                "blockscale",
                "--schedule",
                "default",
                "--pipe-groups",
                "2",
                "--ms",
                "2048,4096,8192,16384",
            ],
            id="tp8-blockscale-pipe-default",
        ),
        # More than one queue per peer: a peer's signals land in its queue's slot.
        pytest.param(
            4,
            ["--quant", "mxfp8", "--pipe-groups", "2", "--sdma-queues", "8"],
            id="tp4-mxfp8-pipe-q8",
            marks=pytest.mark.gpu_group,
        ),
        pytest.param(
            4,
            ["--quant", "mxfp8", "--scatter", "fp8", "--gather", "fp8"],
            id="tp4-fp8-both",
            marks=pytest.mark.gpu_group,
        ),
    ],
)
def test_schedule_worker_on_real_ranks(world, args):
    """The planner's plans executed: mixed-M graph replay, changed inputs, the
    window guards and the FP8 wire payloads, which the host tests above cannot
    reach."""
    import torch

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(_WORKER),
            *args,
        ],
        cwd=_WORKER.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-4000:]
    assert "RESULT_JSON " in output, output[-4000:]
