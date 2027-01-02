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
"""Different cco ops on one :class:`mori.group.Group`, in either build order."""

import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from . import kfd_settle

WORKER = Path(__file__).with_name("group_worker.py")
WORLD = 8

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)


@pytest.fixture(scope="module")
def results():
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    r = kfd_settle.run(
        [*cmd, f"--nproc_per_node={WORLD}", str(WORKER)],
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1200,
    )
    assert r.returncode == 0, r.stdout[-8000:]
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    rows = [json.loads(ln.removeprefix("RESULT_JSON ")) for ln in lines]
    return {row["case"]: row["ranks"] for row in rows}


@pytest.mark.parametrize("case", ["order", "reversed"])
def test_four_ops_share_one_communicator(results, case):
    assert [r["comms"] for r in results[case]] == [1] * WORLD


def test_different_orders_raise_on_every_rank(results):
    for r in results["mismatch"]:
        assert "different orders" in r["error"]


def test_a_failed_hip_call_raises_and_the_process_goes_on(results):
    for r in results["refused"]:
        assert "hipMemAddressReserve" in r["error"]


def test_twin_process_groups_share_a_group(results):
    for rank, r in enumerate(results["shared"]):
        assert r == {"same": True, "sub": 2 if rank < 2 else WORLD - 2}


# A wait limit in the worker; rank 3 is the late one.
LATE, LIMIT = 3, 1.0
KINDS = ["hip", "flydsl", "async_ll", "async_ll_late", "v2_sdma"]
faults = pytest.mark.parametrize("kind", KINDS)


@faults
def test_ranks_give_up_on_a_late_dispatch(results, kind):
    for rank, rounds in enumerate(results[f"late_dispatch-{kind}"]):
        for r in rounds:
            kind, peer, where = r["fault"]
            assert kind == "timeout"
            if (
                rank == LATE
            ):  # it finds the counts sent before, but nobody joins its combine
                assert where == "ep.comb" and peer != LATE
            else:
                assert (peer, where) == (LATE, "ep.count")
                assert LIMIT * 0.8 < r["took"] < LIMIT * 3
            assert r["received"] == 0
            assert r["recovers"]


@faults
def test_a_late_combine_is_right_or_gives_up(results, kind):
    ranks = results[f"late_combine-{kind}"]
    for rank, r in enumerate(ranks):
        if rank == LATE:
            assert r["err"] == 0
            assert r["faults"][0] is None
            assert r["faults"][1][0] == "timeout"
        else:
            assert r["faults"] == [["timeout", LATE, "ep.comb"]]
        assert r["recovers"]


@faults
def test_abort_ends_a_wait_without_a_limit(results, kind):
    for rank, r in enumerate(results[f"abort-{kind}"]):
        if rank == LATE:
            assert r["fault"] is None
        else:
            assert r["fault"] == ["aborted", LATE, "ep.count"]
            assert 0.8 < r["took"] < 3
        assert r["recovers"]


VICTIM, KILL_LIMIT = 5, 2.0  # as in group_kill_worker.py


@pytest.mark.parametrize("kind", ["hip", "flydsl"])
def test_a_routing_handle_from_before_a_skip_is_refused(results, kind):
    for rank, r in enumerate(results[f"old_routing-{kind}"]):
        refused = 0 if rank == LATE else 2
        assert r == {"refused": refused, "error": 0.0, "recovers": True}


@faults
def test_killing_a_rank_does_not_hang_the_others(kind, tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ | {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": str(WORLD),
        "EP_KIND": kind,
    }
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    logs = [tmp_path / f"rank{r}.log" for r in range(WORLD)]
    worker = WORKER.with_name("group_kill_worker.py")
    procs = []
    try:
        for r, log in enumerate(logs):
            with open(log, "w") as out:
                rank_env = env | {"RANK": str(r), "LOCAL_RANK": str(r)}
                cmd = [sys.executable, str(worker)]
                procs.append(
                    subprocess.Popen(cmd, env=rank_env, stdout=out, stderr=out)
                )
        codes = [p.wait(timeout=300) for p in procs]
    finally:
        for p in procs:
            p.kill()
            p.wait()
    text = [log.read_text() for log in logs]
    tails = "\n".join(t[-1500:] for t in text)
    expected = [-signal.SIGKILL if r == VICTIM else 0 for r in range(WORLD)]
    assert codes == expected, tails
    for r, t in enumerate(text):
        if r == VICTIM:
            continue
        lines = [ln for ln in t.splitlines() if ln.startswith("RESULT_JSON ")]
        row = json.loads(lines[-1].removeprefix("RESULT_JSON "))
        assert row["fault"][0] == "timeout"
        # Killed after 1 s; a rank waits for it, or for one that gave up first.
        assert row["seen"] < 1 + 3 * KILL_LIMIT, row
        assert row["closed"] < 10, row
        assert row["gpu_ok"]
