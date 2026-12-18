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
"""``MegaMoeOp`` on 8 ranks (and 2), against a torch reference (``mega_moe_op_worker.py``):
several token counts on one instance (up to 8192, ``inv_pipe``), ``warmup()``, a graph
captured at a new token count into an ``out`` allocated in the capture and replayed with fresh
inputs, back-to-back calls with a late rank and a different token count per rank, every
route on one rank's experts, ``-1`` ids, a rank with no tokens, the P2P fallback, two
layers through one instance with ``out=``, the SDMA self-test, and what the constructor
refuses.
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
WORKER = pathlib.Path(__file__).with_name("mega_moe_op_worker.py")
WORLD = 8

#: SDMA queues from the previous 8-rank launch are not always reclaimed at once
#: (anvil.cpp); the only failure worth one retry.
_QUEUE_EXHAUSTED = "anvil.cpp"
_SETTLE_SECONDS = 20

requires_world = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)


def _spawn(
    *args: str, timeout: int = 1200, last: bool = False, env=None, world: int = WORLD
):
    env = {**os.environ, **(env or {})}
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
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


def _run_cases(*args: str, env=None, world: int = WORLD):
    recs = _spawn(*args, env=env, world=world)
    if recs is None:
        time.sleep(_SETTLE_SECONDS * 3)
        recs = _spawn(*args, last=True, env=env, world=world)
    return recs


@pytest.fixture(scope="module")
def cases():
    """Every case but reject, from one 8-rank launch."""
    return _run_cases("--case", "all")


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
    bad = [(i, r["checks"]) for i, r in enumerate(cases["skew"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_warmup_compiles_every_variant(cases):
    """No call after ``warmup()`` compiled a new kernel variant."""
    assert all(r["ok"] for r in cases["warmup"]), cases["warmup"]


@requires_world
def test_no_row_overflows_the_send_buffer(cases):
    recs = cases["overflow_rows"]
    assert all(r["rows"] == 0 and r["ok"] for r in recs), recs


@requires_world
def test_hot_rank_minus1_ids_and_an_empty_rank(cases):
    """Every route on rank 0's experts (it receives every row), 30 % ``-1`` slots plus whole
    ``-1`` tokens, and the last rank calling with T = 0."""
    bad = [(i, r["checks"]) for i, r in enumerate(cases["routes"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_one_instance_serves_two_layers_with_out(cases):
    bad = [(i, r["checks"]) for i, r in enumerate(cases["layers"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_rows_past_the_send_buffer_take_the_p2p_fallback(cases):
    """``send_slack=0.25``: some rows must take the fallback, and the output stays right."""
    recs = cases["p2p"]
    assert sum(r["rows"] for r in recs) > 0, recs
    assert all(r["misplaced"] == 0 for r in recs), recs
    bad = [(i, r["checks"]) for i, r in enumerate(recs) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_large_calls_with_inv_pipe():
    """``m_max=8192``: ``warmup()`` (every build, ``inv_pipe`` included, with nothing routed), then
    8192 and 5000 tokens per rank (the ``inv_pipe`` build)."""
    recs = _run_cases("--case", "big")
    bad = [(i, r["checks"]) for i, r in enumerate(recs["big"]) if not r["ok"]]
    assert not bad, bad


@requires_world
def test_16k_tokens_per_rank():
    """``m_max=16384`` on 8 ranks: ``warmup()``, then 16384 and 12000 tokens per rank (the
    scheduler's tile table in the comm workgroup's LDS pool)."""
    recs = _run_cases("--case", "16k")
    bad = [(i, r["checks"]) for i, r in enumerate(recs["16k"]) if not r["ok"]]
    assert not bad, bad


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4,
    reason="needs 4 GPUs",
)
def test_the_largest_token_count():
    """``T == m_max == 1 << 15`` on 4 ranks (hidden 2048, inter 256, 16 experts, top-1): the
    token count fills the 16 bits of the kernel argument it is packed into."""
    recs = _run_cases("--case", "max_tokens", world=4)
    bad = [(i, r["checks"]) for i, r in enumerate(recs["max_tokens"]) if not r["ok"]]
    assert not bad, bad


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2 GPUs",
)
def test_two_ranks():
    recs = _run_cases("--case", "all", world=2)
    for key in ("correct", "skew", "routes", "layers", "p2p", "warmup"):
        bad = [(i, r["checks"]) for i, r in enumerate(recs[key]) if not r["ok"]]
        assert not bad, (key, bad)


@requires_world
def test_constructor_refuses_what_the_kernel_cannot_express():
    for r in next(iter(_run_cases("--case", "reject").values())):
        assert r["ok_args"] == "accepted", r
        for key in (
            "hidden_not_256",
            "experts_not_divisible",
            "topk_zero",
            "weights_wrong_size",
            "m_max_not_pow2",
            "m_max_too_large",
            "swiglu_limit_zero",
            "from_aiter_bad_shape",
        ):
            assert r[key].startswith("rejected: ValueError"), r
        assert r["weights_not_preshuffled_type"].startswith("rejected: TypeError"), r
        assert r["from_aiter_ok"] == "accepted", r


@requires_world
def test_constructor_refuses_a_communicator_without_sdma():
    """With SDMA off every put is a no-op and every wait would hang."""
    recs = _run_cases("--case", "reject", env={"MORI_ENABLE_SDMA": "0"})
    for r in next(iter(recs.values())):
        assert r["ok_args"].startswith("rejected: RuntimeError"), r
