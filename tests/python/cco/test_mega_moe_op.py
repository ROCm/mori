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
"""``MegaMoeOp`` on 8 ranks (and 4 and 2), against a torch reference (``mega_moe_op_worker.py``):
several token counts on one instance (up to 8192), ``warmup()``, a graph
captured at a new token count into an ``out`` allocated in the capture and replayed with fresh
inputs, back-to-back calls with a late rank and a different token count per rank, without and with
``max_tokens``, every route on one rank's experts, ``-1`` ids, a rank with no tokens, merged return rows, the P2P
fallback, two layers through one instance with ``out=``, the SDMA self-test, and what the constructor
refuses. MiniMax M3's small path (``small=``, ``max_tokens=``), alone and mixed with the big
one on an instance, and the shared expert in the op (``shared_inter=``) on both paths, in MiniMax M3's MXFP8 and MXFP4 and
DeepSeek V4.1 Flash's and V4 Pro's block-scaled formats; skipped where the path is off. DeepSeek V4.1 Flash with its 384 experts: 96 a rank
on 4 ranks through every big-path case, and its small path at EP4 and EP8. Kimi K3's routed experts (112 a
rank, top-16, ``act="situv2"``) on both paths, and its shared expert as a second output.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from . import kfd_settle

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("mega_moe_op_worker.py")
WORLD = 8

_gpus = kfd_settle.need_gpus
requires_world = _gpus(WORLD)


def _run_cases(*args: str, env=None, world: int = WORLD):
    """The worker's ``RESULT_JSON`` records by case: ``{case: [one record a rank]}``."""
    output = kfd_settle.torchrun(
        WORKER, *args, world=world, env=env, timeout=600, cwd=REPO_ROOT
    )
    lines = [ln for ln in output.splitlines() if ln.startswith("RESULT_JSON ")]
    assert lines, output[-4000:]
    return {
        r["case"]: r["ranks"]
        for r in (json.loads(ln.removeprefix("RESULT_JSON ")) for ln in lines)
    }


def _every_ok(recs):
    """Every record a launch returned (every case, every rank) is ok: misplaced rows included."""
    bad = [
        (key, i, r)
        for key, ranks in recs.items()
        for i, r in enumerate(ranks)
        if not r["ok"]
    ]
    assert not bad, bad


@pytest.fixture(scope="module")
def cases():
    """Every case but reject, from one 8-rank launch."""
    return _run_cases("--case", "all")


@pytest.fixture(scope="module")
def k3_cases():
    """Kimi K3 with BF16 rows: every case, ``case_edges`` and calls of two passes, from one 8-rank launch."""
    return _run_cases("--case", "all", "--net", "k3")


@requires_world
def test_self_test_sees_every_peer(cases):
    assert all(r["ok"] for r in cases["self_test"])


@requires_world
def test_token_counts_and_graph_replay_match_the_reference(cases):
    """1 to 4096 tokens on one instance (both GEMM1 tile heights), then a graph captured at a
    token count never called before (``out`` allocated in the capture), replayed with fresh
    inputs. Each check is [tokens, rows over tolerance, worst row, relL2]."""
    bad = [(i, r["checks"]) for i, r in enumerate(cases["correct"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_back_to_back_with_a_late_rank_and_uneven_tokens(cases):
    """Each input without and with ``max_tokens`` (the largest count), which picks other builds."""
    bad = [(i, r["checks"]) for i, r in enumerate(cases["skew"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_uneven_tokens_across_the_build_thresholds(cases):
    """Back-to-back calls in which the ranks run 0 to 4096 tokens, so that they take different builds in one
    call (GEMM1 tile height, single-workgroup or grid layout, GEMM2 item, streamed weights); each input without and
    with ``max_tokens``, where a rank with few tokens takes the build of 3/4 of the largest count.
    """
    bad = [(i, r["checks"]) for i, r in enumerate(cases["spread"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_warmup_compiles_every_variant(cases):
    """No call after ``warmup()`` compiled a new kernel variant, uneven ones with ``max_tokens`` included."""
    assert all(r["ok"] for r in cases["warmup"]), cases["warmup"]


@requires_world
def test_no_row_overflows_the_send_buffer(cases):
    recs = cases["overflow_rows"]
    assert all(r["rows"] == 0 and r["ok"] for r in recs), recs


@requires_world
def test_hot_rank_minus1_ids_and_an_empty_rank(cases):
    """Every route on rank 0's experts (it receives every row), 30 % ``-1`` slots plus whole
    ``-1`` tokens, and the last rank calling with T = 0 (without and with ``max_tokens``).
    """
    bad = [(i, r["checks"]) for i, r in enumerate(cases["routes"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_a_nan_input_stays_in_its_token(cases):
    """NaNs in one rank's first tokens leave every other token's output as it is (``case_nan``)."""
    bad = [(i, r["checks"]) for i, r in enumerate(cases["nan"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_one_instance_serves_two_layers_with_out(cases):
    bad = [(i, r["checks"]) for i, r in enumerate(cases["layers"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_noncontiguous_weights_are_copied_before_they_are_read(cases):
    """The op copies such weights itself: on the call's stream, or before the constructor returns."""
    bad = [(i, r["checks"]) for i, r in enumerate(cases["streams"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_rows_past_the_send_buffer_take_the_p2p_fallback(cases):
    """``send_slack=0.25``: some rows must take the fallback, and the output stays right, each row summed in its slot."""
    recs = cases["p2p"]
    assert sum(r["rows"] for r in recs) > 0, recs
    assert all(r["misplaced"] == 0 for r in recs), recs
    bad = [(i, r["checks"]) for i, r in enumerate(recs) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_fp8_combine_rows():
    """The FP8 version (``comb_rows="fp8"``: 1x32 MX fp8 return rows): every case of the default launch, checked
    against the reference with fp8 expert rows."""
    recs = _run_cases("--case", "all", "--comb-rows", "fp8")
    _every_ok(recs)
    assert sum(r["rows"] for r in recs["p2p"]) > 0, recs["p2p"]


@requires_world
def test_large_calls():
    """``m_max=8192``: ``warmup()`` (every build, with nothing routed), then
    8192 and 5000 tokens per rank."""
    recs = _run_cases("--case", "big")
    bad = [(i, r["checks"]) for i, r in enumerate(recs["big"]) if not r["ok"]]
    assert not bad, bad


@pytest.mark.ci_full
@_gpus(4)
def test_96_experts_per_rank():
    """V4.1 Flash on 4 ranks (384 experts, 96 a rank: two experts a lane in the per-expert wave tables)
    through ``test_two_ranks``'s cases: ``warmup()``, 1 to 4096 tokens and a graph, a late rank with uneven
    counts, every route on one rank, ``-1`` ids, an empty rank, the P2P fallback and two layers with ``out=``.
    Then merged FP8 rows, which the ranks choose on the device: an uneven call has them and an even one does not,
    in the tokens the rule names and no others (``case_merged``).
    """
    recs = _run_cases("--case", "all", "--net", "flash", world=4)
    assert {"merged", "merge_rule", "merged_nan"} <= set(recs), sorted(recs)
    _every_ok(recs)
    assert sum(r["rows"] for r in recs["p2p"]) > 0, recs["p2p"]


@requires_world
@pytest.mark.parametrize(
    "net", ["v4_pro", pytest.param("k3", marks=pytest.mark.ci_full)]
)
def test_merged_rows_of_uneven_calls_and_repeated_ids(net):
    """V4 Pro and Kimi K3 (up to 16 rows of a token on one rank) on 8 ranks with merged BF16 rows and a repeated
    expert id in every third token: an uneven call against the reference, and an even one bit for bit by the merge rule
    (README, "Merged return rows"), by which those tokens merge nothing (the reference's tolerance is wider than what a
    merge of BF16 rows changes)."""
    recs = _run_cases("--case", "merged", "--net", net)
    skips = [r["skip"] for r in recs["merged"] if "skip" in r]
    if skips:
        pytest.skip(skips[0])
    for key in ("merged", "merge_rule", "merged_nan"):
        bad = [(i, r["checks"]) for i, r in enumerate(recs[key]) if not r["ok"]]
        assert not bad, (key, bad)


@requires_world
@pytest.mark.parametrize(
    "net, world, rows",
    [
        ("m3", 8, "fp8"),
        pytest.param("m3", 8, "bf16", marks=pytest.mark.ci_full),
        ("flash", 4, "fp8"),
        pytest.param("flash", 4, "bf16", marks=pytest.mark.ci_full),
        pytest.param("k3", 8, "fp8", marks=pytest.mark.ci_full),
        pytest.param("k3", 8, "bf16", marks=pytest.mark.ci_full),
    ],
)
def test_a_hot_expert_spreads_its_tiles_over_the_sources(net, world, rows):
    """zipf routing with 16, 96 (V4.1 Flash on 4 ranks) and 112 experts a rank, both ``comb_rows``: even and uneven calls,
    one that only some ranks spread, and all of them with rows past the return send buffer: against the reference, and bit
    for bit the calls without the spreading (``case_spread``)."""
    recs = _run_cases(
        "--case", "spread", "--net", net, "--comb-rows", rows, world=world
    )
    bad = [(i, r["checks"]) for i, r in enumerate(recs["spread"]) if not r["ok"]]
    assert not bad, bad


@pytest.mark.ci_full
@requires_world
def test_swigluoai_activation():
    """MiniMax M3's ``act="swigluoai"`` (alpha 1.702, limit 7) through every case."""
    _every_ok(_run_cases("--case", "all", "--act", "swigluoai"))


@pytest.mark.ci_full
@requires_world
def test_kimi_k3(k3_cases):
    """Kimi K3's routed experts on 8 ranks (896 experts, 112 a rank, top-16, hidden 3584, ``act="situv2"``)
    through every case, both ``comb_rows``."""
    fp8 = _run_cases("--case", "all", "--net", "k3", "--comb-rows", "fp8")
    for rows, recs in (("bf16", k3_cases), ("fp8", fp8)):
        for key in (
            "correct",
            "skew",
            "spread",
            "routes",
            "layers",
            "p2p",
            "warmup",
            "overflow_rows",
        ):
            bad = [(i, r) for i, r in enumerate(recs[key]) if not r["ok"]]
            assert not bad, (rows, key, bad)
        assert sum(r["rows"] for r in recs["p2p"]) > 0, recs["p2p"]


@pytest.mark.ci_full
@requires_world
def test_kimi_k3_calls_of_two_passes(k3_cases):
    """One pass holds 4096 K3 tokens: on an ``m_max`` 8192 instance 8192 and 5000 tokens per rank run as two."""
    bad = [(i, r["checks"]) for i, r in enumerate(k3_cases["big"]) if not r["ok"]]
    assert not bad, bad


@pytest.mark.ci_full
@requires_world
def test_more_experts_than_threads_and_a_full_combine(k3_cases):
    """K3's 896 experts exceed a workgroup's 512 threads: ranks with at most 256 tokens, which sort nothing, must
    write every expert's ``need`` for a rank with a larger call. And the combine at its limit of 128 inv
    slots a block (4096 tokens, top-16), even and uneven (``case_edges``)."""
    for key in ("need", "stale", "full"):
        assert key in k3_cases, sorted(k3_cases)
        bad = [(i, r["checks"]) for i, r in enumerate(k3_cases[key]) if not r["ok"]]
        assert not bad, (key, bad)


@_gpus(4)
def test_the_largest_token_count():
    """``T == m_max == 1 << 15`` on 4 ranks (hidden 2048, inter 256, 16 experts, top-1): the
    token count fills the 16 bits of the kernel argument it is packed into."""
    recs = _run_cases("--case", "max_tokens", world=4)
    bad = [(i, r["checks"]) for i, r in enumerate(recs["max_tokens"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_rows_of_8192_values():
    """hidden 8192 (4 experts a rank, inter 2048, top-2), which an instance of up to 1024 tokens takes: both ``comb_rows``."""
    recs = _run_cases("--case", "wide")
    assert set(recs) == {"wide_bf16", "wide_fp8"}, sorted(recs)
    _every_ok(recs)


@requires_world
def test_items_do_not_read_scales_that_are_not_written_yet():
    """Two layers in turn, 100 calls in all, with 0 to 3 rows an expert: a GEMM2 item covers 256 rows, its expert has 64 with
    the padding, and the scales of the next experts' rows may still be those of the call before.
    """
    recs = _run_cases("--case", "stale", "--comb-rows", "fp8")
    bad = [
        (i, r["wrong_rows"], r["checks"])
        for i, r in enumerate(recs["stale"])
        if not r["ok"]
    ]
    assert not bad, bad


@pytest.mark.ci_full
@_gpus(2)
def test_two_ranks():
    _every_ok(_run_cases("--case", "all", world=2))


def _small_ran(recs):
    """The small path's capacity of each rank; a skip only on a node without the small path (not gfx950 with 256 CUs and
    uncached cco windows): any other refusal fails the launch."""
    skips = [r["skip"] for r in recs["path"] if "skip" in r]
    if skips:
        pytest.skip(skips[0])
    return [r["cap"] for r in recs["path"]]


@pytest.mark.parametrize(
    "world,net",
    [
        pytest.param(8, "m3", marks=_gpus(8)),
        pytest.param(4, "m3", marks=[_gpus(4), pytest.mark.ci_full]),
        pytest.param(8, "k3", marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(8, "flash", marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(4, "flash", marks=_gpus(4)),
        pytest.param(8, "v4_pro", marks=_gpus(8)),
        pytest.param(4, "v4_pro", marks=[_gpus(4), pytest.mark.ci_full]),
    ],
)
def test_small_path(world, net):
    """An m_max 256 instance (the small path, automatic), each layout on its own tables: ``warmup()`` builds every
    kernel the calls use; every token bucket, graphs at 1, 256 and uneven counts, calls mixing every size class on the
    ranks (0 included), uneven counts with a late rank, the same after a call that names one expert in every slot, hot /
    ``-1`` / zipf routes (DeepSeek: sizes whose ranks keep BF16 rows), two layers into an ``out=`` with a NaN tail that
    must stay NaN, and 200 back-to-back calls of 0-16 tokens with no host sync, against the reference with BF16 expert
    rows. Kimi K3 runs the same kernels with ``comb_rows="fp8"`` (``test_small_and_big_calls_on_one_instance``).
    """
    recs = _run_cases("--case", "small", "--net", net, world=world)
    assert all(c == 256 for c in _small_ran(recs)), recs["path"]
    for key in (
        "correct",
        "uneven",
        "skew",
        "repeated_ids",
        "routes",
        "layers",
        "stress",
        "warmup",
    ):
        bad = [(i, r.get("checks", r)) for i, r in enumerate(recs[key]) if not r["ok"]]
        assert not bad, (key, bad)


@pytest.mark.ci_full
@pytest.mark.parametrize(
    "world", [pytest.param(8, marks=_gpus(8)), pytest.param(4, marks=_gpus(4))]
)
@pytest.mark.parametrize("rows", ["fp8", "bf16"])
@pytest.mark.parametrize("net", ["flash", "v4_pro"])
def test_small_path_fp8_rows(net, world, rows):
    """DeepSeek V4.1 Flash and V4 Pro on an m_max 256 instance, calls in which some rank sends FP8 rows at ``comb_rows="fp8"`` (a zipf
    expert of 256 rows or more, every route on rank 0, uneven zipf with ranks at 0-3 tokens; each call has an FP8
    sender): each output against the reference with those ranks' rows in MX fp8 and the rest in BF16, at 2 % a row
    plus twice the row's own FP8 rounding, relL2 2 %, and no farther from it than from the BF16-row reference. At
    the default ``comb_rows="bf16"`` the same calls send BF16 rows only, against the BF16-row reference.
    """
    recs = _run_cases(
        "--case", "fp8rows", "--net", net, "--comb-rows", rows, world=world
    )
    assert all(c == 256 for c in _small_ran(recs)), recs["path"]
    bad = [(i, r["checks"]) for i, r in enumerate(recs["fp8rows"]) if not r["ok"]]
    assert not bad, bad


@pytest.mark.parametrize(
    "world,net,rows",
    [
        pytest.param(8, "m3", "bf16", marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(8, "k3", "fp8", marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(4, "m3", "bf16", marks=[_gpus(4), pytest.mark.ci_full]),
        pytest.param(4, "m3", "fp8", marks=_gpus(4)),
        pytest.param(4, "flash", "bf16", marks=[_gpus(4), pytest.mark.ci_full]),
        pytest.param(8, "flash", "bf16", marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(8, "flash", "fp8", marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(8, "v4_pro", "fp8", marks=[_gpus(8), pytest.mark.ci_full]),
    ],
)
def test_small_and_big_calls_on_one_instance(world, net, rows):
    """An m_max 4096 instance: small and big calls back to back, uneven ones with ranks on both sides of 512 tokens, the
    path picked by ``max_tokens=``, a late rank, then one graph holding a small and a big call,
    captured after ``warmup()`` with no earlier call, into ``out`` buffers allocated inside the
    capture; plus what a call and the constructor refuse. MiniMax M3 on 8 ranks and on 4 (EP4); Kimi K3 on 8; V4.1 Flash
    on 4 (96 experts a rank on both paths). Only MiniMax M3 on 8
    ranks calls ``warmup()``, which compiles many times the builds the calls use.
    """
    warm = [] if (world, net) == (8, "m3") else ["--no-warmup"]
    recs = _run_cases(
        "--case", "mixed", "--net", net, "--comb-rows", rows, *warm, world=world
    )
    assert all(_small_ran(recs)), recs["path"]
    for key in ("mixed", "mixed_graph"):
        bad = [(i, r["checks"]) for i, r in enumerate(recs[key]) if not r["ok"]]
        assert not bad, (key, bad)
    paths, top = [c[2] for c in recs["mixed"][0]["checks"]], recs["path"][0]["top"]
    last = ["small" if t <= top else "big" for t in (320, 512, 513, 700, 700)]
    assert paths == ["small", "big", "small", "big", "small", "small", *last], paths
    for key in ("hint_rejects", "small_reject"):
        for r in recs[key]:
            assert all(v.startswith("rejected: ValueError") for v in r.values()), r


@pytest.mark.parametrize(
    "world,net,fmt",
    [
        pytest.param(8, "m3", None, marks=_gpus(8)),
        pytest.param(4, "m3", None, marks=[_gpus(4), pytest.mark.ci_full]),
        pytest.param(8, "flash", None, marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(8, "v4_pro", None, marks=[_gpus(8), pytest.mark.ci_full]),
        pytest.param(8, "m3", "mxfp4", marks=_gpus(8)),
    ],
)
def test_shared_expert_against_a_torch_reference(world, net, fmt):
    """The shared expert in the op (``shared_inter=``, weights made in torch) on an m_max 4096 instance, in each
    checkpoint format: MiniMax M3's MXFP8 1x32 and MXFP4 weights, DeepSeek V4.1 Flash's 32x32 and
    V4 Pro's 128x128 block scales (x and activation quantized in groups of 32, 128 on V4 Pro, E2M1 with MXFP4). Calls
    on the small and the big path, uneven ones with an empty rank, each without and with ``shared_dense=`` (in one call
    some ranks run it and the routed-only kernel, the others the fused one; MXFP4 always fuses), and one graph of a
    small and a big call, against the routed reference plus a torch-only shared expert at each format's rounding
    points; calls of only ``-1`` ids against the shared expert alone. Needs neither aiter nor Triton (with aiter the
    GEMM1 K split follows its table); lazy builds, no ``warmup()``.
    """
    fmt_args = ("--shared-fmt", fmt) if fmt else ()
    recs = _run_cases("--case", "shared", "--net", net, *fmt_args, world=world)
    assert all(_small_ran(recs)), recs["path"]
    bad = [(i, r["checks"]) for i, r in enumerate(recs["shared"]) if not r["ok"]]
    assert not bad, bad
    eager = [[c for c in r["checks"] if isinstance(c[0], int)] for r in recs["shared"]]
    top = recs["path"][0]["top"]
    assert all((c[2] == "small") == (c[1] <= top) for c in eager[0]), eager[0]
    # the first uneven call with shared_dense: ranks of both kinds, but MXFP4 weights always fuse
    hows = {r[-3][4] for r in eager}
    if fmt == "mxfp4":
        assert "dense" not in hows and "fused" in hows, hows
    else:
        assert {"dense", "fused"} <= hows, hows
    only = {c[0] for c in recs["shared"][0]["checks"] if str(c[0]).startswith("only/")}
    assert only == {"only/small", "only/big"}, only


@requires_world
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("--no-warmup",), id="decode"),
        pytest.param(("--m-max", "8192"), id="both_paths", marks=pytest.mark.ci_full),
        pytest.param(
            ("--m-max", "8192", "--comb-rows", "fp8", "--no-warmup"),
            id="fp8_rows",
            marks=pytest.mark.ci_full,
        ),
    ],
)
def test_kimi_k3_shared_expert(args):
    """Kimi K3's shared expert as the op's second output (``shared_hidden=7168, shared_inter=6144``, BF16 weights,
    ``shared_x=``): 1 to 512 tokens on an m_max 512 instance, or 1 to 6000 (two passes) on an m_max 8192 one, uneven
    calls with an empty rank, two layers' weights, into the op's buffer and a caller's ``shared_out=``, and a graph
    replayed with new inputs. The routed rows are a routed-only op's bit for bit, up to 256 tokens also checked against
    the torch reference, the shared ones a torch reference's within one BF16 rounding or so; after ``warmup()`` (``both_paths``) no call builds a kernel. And what a call
    refuses."""
    recs = _run_cases("--case", "shared2", "--net", "k3", *args)
    assert all(c == 512 for c in _small_ran(recs)), recs["path"]
    for key in ("shared2", "warmup"):
        bad = [(i, r) for i, r in enumerate(recs[key]) if not r["ok"]]
        assert not bad, (key, bad)
    for r in recs["refusals"]:
        assert all(v.startswith("rejected: ValueError") for v in r.values()), r


@requires_world
def test_calls_past_one_pass():
    """MiniMax M3 at m_max 32768 on 8 ranks: one pass holds 16384 tokens, so larger calls run as two
    (``case_passes``)."""
    recs = _run_cases("--case", "passes", "--net", "m3")
    bad = [(i, r["checks"]) for i, r in enumerate(recs["passes"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_constructor_refuses_what_the_kernel_cannot_express():
    for r in next(iter(_run_cases("--case", "reject").values())):
        assert r["ok_args"] == r["send_slack_tiny"] == "accepted", r
        for key in (
            "hidden_not_512",
            "hidden_too_large",
            "hidden_7680_with_128_row_tiles",
            "shared_fp8_no_scales",
            "inter_too_large",
            "experts_not_divisible",
            "topk_zero",
            "experts_zero",
            "hidden_negative",
            "send_slack_zero",
            "weights_wrong_size",
            "m_max_not_pow2",
            "m_max_too_large",
            "swiglu_limit_zero",
            "situ_no_betas",
            "situ_with_limit",
            "situ_betas_for_silu",
            "k3_ep4",
            "k3_small_wrong_act",
            "k3_shared",
            "k3_shared_inter_alone",
            "k3_shared_hidden_alone",
            "k3_shared_hidden_latent",
            "k3_shared_hidden_swigluoai",
            "k3_shared_hidden_other_betas",
            "shared_hidden_other_shape",
            "ranks_differ_shared_hidden",
            "ranks_differ_m_max_same_pass",
            "from_aiter_bad_shape",
            "experts_over_128_per_rank",
            "w1_2gib",
            "w1_2gib_98",
            "ranks_differ_comb_rows",
            "ranks_differ_m_max",
            "ranks_differ_send_slack",
        ):
            assert r[key].startswith("rejected: ValueError"), r
        assert r["weights_not_preshuffled_type"].startswith("rejected: TypeError"), r
        assert r["two_nodes"].startswith("rejected: RuntimeError"), r
        assert r["from_aiter_ok"] == "accepted", r
        assert r["experts_128_per_rank"] == "accepted", r
        assert r["k3"] == r["k3_small"] == r["k3_shared_hidden"] == "accepted", r
        assert "shared_hidden=7168" in r["k3_shared"], r
        assert r["small_wide_fp8"] == "accepted", r
        for key in ("small_wrong_act", "small_shared_v4_pro"):
            assert r[key].startswith("rejected: ValueError"), (key, r)


@requires_world
def test_call_records():
    """With the traffic metrics on: a record of every call of both paths, and the series."""
    on = {"MORI_METRICS_ENABLE": "1", "MORI_METRICS_EP_TOKENS": "4"}
    for r in _run_cases("--case", "records", "--net", "m3", env=on)["records"]:
        assert r["ok"] and r["samples"] == 4, r


@requires_world
def test_constructor_refuses_a_communicator_without_sdma():
    """With SDMA off every put is a no-op and every wait would hang."""
    recs = _run_cases("--case", "reject", env={"MORI_ENABLE_SDMA": "0"})
    for r in next(iter(recs.values())):
        assert r["ok_args"].startswith("rejected: RuntimeError"), r
