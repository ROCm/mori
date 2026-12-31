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
"""EP v2 on real GPUs while processes are killed and replaced: 8 seats, 7, and 8 again."""

import json
import os
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch

WORLD, VICTIM = 8, 5

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)


class Seats:
    """The launcher's part: one process per seat, the store and the coordinator."""

    def __init__(self, kind, logs, **env):
        import torch.distributed as dist

        from mori.group import Coordinator

        self.store = dist.TCPStore(
            "127.0.0.1",
            0,
            is_master=True,
            wait_for_workers=False,
            timeout=timedelta(seconds=60),
        )
        self.coordinator = Coordinator(self.store, WORLD, dead_after=2.0).start()
        self.logs, self.procs, self.files = logs, {}, []
        self.env = os.environ | {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(self.store.port),
            "EP_KIND": kind,
            **env,
        }
        self.env.setdefault("MORI_SOCKET_IFNAME", "lo")
        self.env.setdefault("MORI_ENABLE_SDMA", "1")
        self.env.setdefault("MORI_BOOTSTRAP_TIMEOUT", "60")
        self.env.setdefault("MORI_BOOTSTRAP_IO_TIMEOUT", "60")

    def start(self, seat):
        path = self.logs / f"{len(self.files)}_seat{seat}.log"
        self.files.append(path)
        with open(path, "w") as out:
            self.procs[seat] = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("elastic_worker.py"))],
                env=self.env | {"SEAT": str(seat)},
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        return path

    def step(self):
        return int(self.store.get("step")) if self.store.check(["step"]) else 0

    def rows(self, path):
        lines = path.read_text().splitlines()
        return [json.loads(ln) for ln in lines if ln.startswith("{")]

    def wait_for(self, what, ready, timeout=180):
        end = time.monotonic() + timeout
        while not ready():
            ended = {s: p.poll() for s, p in self.procs.items() if p.poll() is not None}
            if ended or time.monotonic() > end:
                tails = "\n".join(
                    f"== {f.name}\n{f.read_text()[-1500:]}" for f in self.files
                )
                pytest.fail(f"no {what}; ended: {ended}\n{tails}")
            time.sleep(0.05)

    def close(self):
        for p in self.procs.values():
            p.kill()
            p.wait()
        self.coordinator.stop()


@pytest.mark.parametrize("kind", ["hip", "flydsl", "async_ll", "v2_sdma"])
def test_ep_goes_on_without_a_killed_rank_and_takes_a_new_one(kind, tmp_path):
    lose_and_replace(kind, tmp_path)


@pytest.mark.parametrize("graph", ["0", "1"])
@pytest.mark.parametrize("kind", ["hip", "flydsl"])
def test_a_killed_rank_is_skipped_on_the_same_ops(kind, graph, tmp_path):
    for joins in lose_and_replace(kind, tmp_path, SKIP="1", GRAPH=graph):
        assert [r["rebuilt"] for r in joins] == [True, False, True]


def test_a_rank_killed_while_the_others_build_again(tmp_path):
    """One rank is killed in a step, and another while the ops are built for the 7 left."""
    second = 2
    job = Seats("hip", tmp_path, DIE=f"{second}:{WORLD - 1}")
    try:
        logs = [job.start(seat) for seat in range(WORLD)]
        job.wait_for("30 steps on 8 ranks", lambda: job.step() > 30)
        dying = job.procs.pop(second)
        victim = job.procs.pop(VICTIM)
        victim.send_signal(signal.SIGKILL)
        assert victim.wait() == dying.wait(timeout=60) == -signal.SIGKILL
        at = job.step()
        job.wait_for("30 steps on 6 ranks", lambda: job.step() > at + 30)
        job.store.set("last", str(job.step() + 100))
        codes = {seat: p.wait(timeout=180) for seat, p in job.procs.items()}
        assert codes == dict.fromkeys(job.procs, 0), logs[0].read_text()[-3000:]
    finally:
        job.close()
    left = [s for s in range(WORLD) if s not in (VICTIM, second)]
    for seat in left:
        rows = job.rows(logs[seat])
        assert [r["joined"] for r in rows if "joined" in r] == [
            list(range(WORLD)),
            left,
        ]
        assert all(r["error"] == 0 for r in rows if r.get("counts"))


def lose_and_replace(kind, tmp_path, **env):
    """8 seats, 7 after a kill, 8 again. Returns each survivor's joins."""
    job = Seats(kind, tmp_path, **env)
    try:
        logs = [job.start(seat) for seat in range(WORLD)]
        job.wait_for("30 steps on 8 ranks", lambda: job.step() > 30)

        victim = job.procs.pop(VICTIM)
        victim.send_signal(signal.SIGKILL)
        victim.wait()
        at = job.step()
        job.wait_for("30 steps on 7 ranks", lambda: job.step() > at + 30)

        new = job.start(VICTIM)
        joined = lambda: any("joined" in r for r in job.rows(new))  # noqa: E731
        job.wait_for("new process in the group", joined)
        job.store.set("last", str(job.step() + 200))
        codes = {seat: p.wait(timeout=180) for seat, p in job.procs.items()}
        assert codes == dict.fromkeys(range(WORLD), 0), new.read_text()[-3000:]
    finally:
        job.close()

    everyone = list(range(WORLD))
    rest, survivors = [s for s in everyone if s != VICTIM], []
    for seat, log in enumerate(logs):
        rows = job.rows(log)
        steps = [r for r in rows if "step" in r]
        assert all(r["error"] == 0 for r in steps if r["counts"])
        if seat == VICTIM:
            continue
        joins = [r for r in rows if "joined" in r]
        void = [round(r["took"], 2) for r in steps if not r["counts"]]
        built = [(len(r["joined"]), round(r["took"], 2)) for r in joins]
        print(
            f"{kind} {env or ''} seat {seat}: void step {void} s, (ranks, s to build) {built}"
        )
        assert [r["joined"] for r in joins] == [everyone, rest, everyone]
        survivors.append(joins)
        # Each step counts once; only the one the loss cut short ran twice.
        counted = [r["step"] for r in steps if r["counts"]]
        assert counted == list(range(len(counted)))
        assert len([r for r in steps if not r["counts"]]) == 1
    rows = job.rows(new)
    assert all(r["counts"] and r["error"] == 0 for r in rows if "step" in r)
    return survivors
