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
"""``GemmA2AOp``, the public wrapper, on 8 ranks.

``test_gemm_a2a.py`` covers the layout on the CPU; the kernels are exercised by
``bench_gemm_a2a.py``, which calls the builders directly and so says nothing
about this layer. The race test is the one this file exists for: it provokes
the recv-reuse race and shows the credit is what stops it, with the credit
switched off as the negative control.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import pytest

from . import kfd_settle

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("gemm_a2a_op_worker.py")
WORLD = 8

#: SDMA queues from the previous 8-rank launch are not always reclaimed at
#: once (anvil.cpp:237). That is a resource race in the harness, not a defect
#: in the op, and the only failure worth one retry.
_QUEUE_EXHAUSTED = "anvil.cpp"
_SETTLE_SECONDS = 20

requires_world = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)


def _spawn(*args: str, timeout: int = 900, last: bool = False, env=None):
    env = {**os.environ, **(env or {})}
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={WORLD}",
            str(WORKER),
            *args,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = result.stdout + result.stderr
    if result.returncode != 0:
        if _QUEUE_EXHAUSTED in output and not last:
            return None
        raise AssertionError(output[-4000:])
    lines = [ln for ln in output.splitlines() if ln.startswith("RESULT_JSON ")]
    assert lines, output[-4000:]
    return {
        r["case"]: r["ranks"]
        for r in (json.loads(ln.removeprefix("RESULT_JSON ")) for ln in lines)
    }


def _run_cases(*args: str, env=None):
    """{case: per-rank results} of one launch."""
    recs = _spawn(*args, env=env)
    if recs is None:
        time.sleep(_SETTLE_SECONDS * 3)
        recs = _spawn(*args, last=True, env=env)
    return recs


def _run(*args: str, env=None):
    return next(iter(_run_cases(*args, env=env).values()))


@pytest.fixture(scope="module")
def cases():
    """Every case but reject, keyed "case/mode[/quant|/no-credit]", from one
    8-rank launch."""
    return _run_cases("--case", "all")


@requires_world
def test_self_test_sees_every_peer(cases):
    assert all(r["ok"] for r in cases["self_test"])


@requires_world
@pytest.mark.parametrize("quant", ["ptpc", "mxfp8"])
@pytest.mark.parametrize("mode", ["fused", "split"])
def test_op_lands_at_the_fp8_floor(mode, quant, cases):
    """Two M values on one instance, alternating, then graph replays with fresh
    inputs: every received block, from every source, against fp32."""
    ranks = cases[f"correct/{mode}/{quant}"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad


def _waves_key(waves: int) -> str:
    return "/4w" if waves == 4 else ""


@requires_world
@pytest.mark.parametrize("waves", [8, 4])
@pytest.mark.parametrize("mode", ["fused", "split"])
def test_bf16_op_lands_with_a_ragged_shard_and_a_partial_tile(mode, waves, cases):
    """quant="bf16", on the 8- and the 4-wave GEMM: a shard of 1.5 tiles
    (ragged) and an M of 3.5 row tiles (partial), alternating with a whole-tile
    M, then graph replays at the partial M; every received block, from every
    source, against fp32."""
    ranks = cases[f"correct/{mode}/bf16{_waves_key(waves)}"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    for r in ranks:
        assert sorted(r["plans"]) == ["2048", "896"], r["plans"]
        if mode == "fused":
            # One chunk per wave over the partial M's 4 row tiles of 256.
            assert sum(r["plans"]["896"]) == 4, r["plans"]
        else:
            assert all(p == [] for p in r["plans"].values()), r["plans"]


@requires_world
@pytest.mark.parametrize("waves", [8, 4])
def test_bf16_op_lands_in_several_chunks(waves, cases):
    """quant="bf16" at MiniMax-H3's shard, 2688 columns (88 N tiles over 8
    destinations), on the 8- and the 4-wave GEMM: more than one wave at both M,
    so the wave rule cuts several chunks, at the partial M too, where the last
    ends in the partial tile."""
    ranks = cases[f"correct/fused/bf16/wide{_waves_key(waves)}"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    for r in ranks:
        plans = r["plans"]
        assert sorted(plans) == ["2048", "896"], plans
        assert sum(plans["2048"]) == 8 and sum(plans["896"]) == 4, plans
        assert all(len(p) > 1 for p in plans.values()), plans


@requires_world
def test_an_explicit_chunks_above_16_is_capped_and_lands(cases):
    """chunks=32 at M=4096, 32 row tiles of 128: a fused chunk plan holds at
    most 16 chunks, so the op cuts 16 rather than refusing in the kernel build,
    and at M=2048 one per row tile; eager and replayed, every block lands."""
    ranks = cases["correct/fused/ptpc/chunks32"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    for r in ranks:
        assert r["chunks"] == {"4096": 16, "2048": 16}, r["chunks"]
        assert all(p == [] for p in r["plans"].values()), r["plans"]


@requires_world
def test_fused_default_runs_one_chunk_per_wave(cases):
    """The fused default is the wave rule: uneven chunks at M=2048 (16 row tiles,
    2.5 waves on 256 CUs). The split mode has no chunk plan."""
    for r in cases["correct/fused/ptpc"]:
        plan = r["plans"]["2048"]
        assert sum(plan) == 2048 // 128 and len(set(plan)) > 1, r["plans"]
        assert r["chunks"]["2048"] == len(plan), r
    for r in cases["correct/split/ptpc"]:
        assert all(p == [] for p in r["plans"].values()), r["plans"]


@requires_world
def test_even_chunks_and_the_acq_rel_counter_still_land(cases):
    """chunk_rule="even" with ctr_order="acq_rel" is the configuration before
    the wave rule; it stays selectable, so it stays tested."""
    ranks = cases["correct/fused/ptpc/even"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    assert all(p == [] for r in ranks for p in r["plans"].values())


@requires_world
def test_the_boundary_schedule_lands(cases):
    """schedule="boundary": a host-built tile order read from the window. It
    applies at both M here (16 and 8 row tiles of 128, 40 N tiles), so every
    tile was found through the table, and every block still landed."""
    ranks = cases["correct/fused/ptpc/boundary"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    assert all(all(r["scheduled"].values()) for r in ranks), [
        r["scheduled"] for r in ranks
    ]
    assert not any(any(r["scheduled"].values()) for r in cases["correct/fused/ptpc"])


@requires_world
def test_the_4_wave_bf16_gemm_takes_the_boundary_schedule(cases):
    """waves=4 with schedule="boundary" at MiniMax-H3's shard: the host-built
    order applies at both M (2.75 and 1.4 waves of 256x256 tiles), so every
    tile of the 4-wave GEMM was found through the table, and every block
    still landed."""
    ranks = cases["correct/fused/bf16/wide/boundary/4w"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    assert all(all(r["scheduled"].values()) for r in ranks), [
        r["scheduled"] for r in ranks
    ]


@requires_world
def test_a_first_call_under_capture_keeps_the_kernels_own_order():
    """The first call at an M, captured into a CUDA graph: its host-built order
    would be copied from the host, which a capture cannot record. Under "auto"
    (made to pick the boundary schedule) the M keeps the kernel's own order, with
    a warning, and two replays and a later eager call land; schedule="boundary"
    refuses the call. Its own launch: a capture that goes wrong can leave the
    process unusable for the other cases."""
    ranks = _run("--case", "capture_first")
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad
    for r in ranks:
        assert r["warned"] and not r["scheduled"], r
        assert r["boundary"].startswith("rejected: the first call with M="), r


@requires_world
@pytest.mark.parametrize(
    "quant, waves",
    [("ptpc", 8), ("bf16", 8), ("bf16", 4)],
    ids=["ptpc", "bf16", "bf16-4w"],
)
def test_the_fenced_publication_still_lands(quant, waves, cases):
    """peer_uncached=False, fence="leader": cached staging and thread 0's system
    fence on every tile, the publication before write-through; it stays
    selectable, so it stays tested, bf16 on both GEMMs."""
    ranks = cases[f"correct/fused/{quant}/fenced{_waves_key(waves)}"]
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad


@requires_world
@pytest.mark.parametrize(
    "quant, waves",
    [("ptpc", 8), ("bf16", 8), ("bf16", 4)],
    ids=["ptpc", "bf16", "bf16-4w"],
)
def test_write_through_lands_on_a_cached_window(quant, waves):
    """CCO_UNCACHED_WINDOW=0 puts the window in L2-cached memory, where a cached
    store stays in this XCD's L2 until it is written back. The default
    publication stores the staged C write-through and fences nothing, so every
    block must still land there."""
    ranks = _run(
        "--case",
        "correct",
        "--mode",
        "fused",
        "--quant",
        quant,
        "--waves",
        str(waves),
        env={"CCO_UNCACHED_WINDOW": "0"},
    )
    assert not any(r["window_uncached"] for r in ranks), ranks
    bad = [(i, r["checks"]) for i, r in enumerate(ranks) if not r["ok"]]
    assert not bad, bad


@requires_world
@pytest.mark.parametrize(
    "quant, waves",
    [("ptpc", 8), ("bf16", 8), ("bf16", 4)],
    ids=["ptpc", "bf16", "bf16-4w"],
)
def test_write_through_holds_over_back_to_back_calls_on_a_cached_window(quant, waves):
    """400 back-to-back calls at a production shape (MiniMax-H3's QKV in bf16,
    Llama-3.1-70B's in ptpc), alternating two input sets, on a cached window:
    every output must equal its set's first bit for bit. A tile counted before
    its stores reached memory hands the copy engine the previous call's data.
    The test above can miss that in ptpc; this one does not."""
    ranks = _run(
        "--case",
        "stress",
        "--quant",
        quant,
        "--waves",
        str(waves),
        env={"CCO_UNCACHED_WINDOW": "0"},
    )
    assert not any(r["window_uncached"] for r in ranks), ranks
    bad = [
        (i, r["bad_calls"], r["first_worst"])
        for i, r in enumerate(ranks)
        if not r["ok"]
    ]
    assert not bad, bad


@requires_world
def test_without_a_publication_the_stale_read_is_real():
    """Negative control: cached staging with no fence, on a cached window, is the
    hazard the stress above looks for, and should fail it. Whether a stale line
    is still in L2 when the copy engine reads it depends on timing and on when
    the cache writes lines back, not on the code, so a clean run skips: on that
    machine the stress above proves nothing."""
    ranks = _run(
        "--case",
        "stress",
        "--quant",
        "bf16",
        "--publication",
        "cached-none",
        env={"CCO_UNCACHED_WINDOW": "0"},
    )
    assert not any(r["window_uncached"] for r in ranks), ranks
    if all(r["ok"] for r in ranks):
        pytest.skip(
            f"no stale read in {ranks[0]['calls']} calls without a publication: "
            "the write-through stress cannot catch one on this machine"
        )


@requires_world
@pytest.mark.parametrize("mode", ["fused", "split"])
def test_credit_keeps_a_slow_reader_intact(mode, cases):
    """The victim reads call 1's result 50 ms late while its peers run call 2."""
    victim = next(r for r in cases[f"race/{mode}"] if r["victim"])
    assert victim["ok"], victim


@requires_world
@pytest.mark.parametrize("mode", ["fused", "split"])
def test_without_the_credit_the_race_is_real(mode, cases):
    """Negative control: the same schedule with the credit off must corrupt the
    victim's unread recv. If this passes cleanly, the race test above proves
    nothing."""
    victim = next(r for r in cases[f"race/{mode}/no-credit"] if r["victim"])
    assert not victim["ok"], victim


@requires_world
def test_constructor_refuses_what_would_return_wrong_bytes():
    """K below two K blocks, and more SDMA queues than a GPU pair can have: both
    used to construct fine and return relL2 ~1.0 on every rank. waves=4 is
    bf16's only, and takes A and B under 2^31 elements each."""
    for r in _run("--case", "reject"):
        assert r["queues_on_comm"] == 1, r
        assert r["k128"].startswith("rejected: ValueError"), r
        assert r["one_queue"] == "accepted", r
        assert r["two_queues"] == "accepted", r  # the communicator adds one
        assert r["nine_queues"].startswith("rejected: RuntimeError"), r
        assert r["bf16_ragged"] == "accepted", r
        assert r["bf16_n_not_granules"].startswith("rejected: ValueError"), r
        assert r["bf16_k64"].startswith("rejected: ValueError"), r
        assert r["bf16_waves4"] == "accepted", r
        assert r["ptpc_waves4"].startswith("rejected: ValueError"), r
        assert r["bf16_waves6"].startswith("rejected: ValueError"), r
        assert r["bf16_waves4_big_a"].startswith("rejected: ValueError"), r
        assert r["bf16_waves4_big_b"].startswith("rejected: ValueError"), r
        assert r["bad_fence"].startswith("rejected: ValueError"), r
        assert r["fenced"] == "accepted", r
        # Cached staging with no fence publishes only on an uncached window.
        want = "accepted" if r["window_uncached"] else "rejected: ValueError"
        assert r["none_cached"] == want, r


@requires_world
def test_constructor_refuses_unpublished_staging_on_a_cached_window():
    """fence="none" with peer_uncached=False would leave the staged C in L2."""
    for r in _run("--case", "reject", env={"CCO_UNCACHED_WINDOW": "0"}):
        assert not r["window_uncached"], r
        assert r["none_cached"] == "rejected: ValueError", r
        assert r["fenced"] == "accepted", r


@requires_world
def test_constructor_refuses_a_communicator_without_sdma():
    for r in _run("--case", "reject", env={"MORI_ENABLE_SDMA": "0"}):
        assert r["queues_on_comm"] == 0, r
        assert r["one_queue"].startswith("rejected: RuntimeError"), r
