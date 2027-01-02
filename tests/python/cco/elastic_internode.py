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
"""Elastic EP v2 over two nodes: 16 ranks, 14 while one GPU's process is gone, 16 again.

Run it once on each node (a script, not a pytest file):

    python elastic_internode.py --node-rank 0 --master-addr <ip> --kinds nodes_v2,nodes_v2_ll
    python elastic_internode.py --node-rank 1 --master-addr <ip> --kinds nodes_v2,nodes_v2_ll

MORI_SOCKET_IFNAME names the interface of <ip>. For each kind: a rank is late once, so a step runs
again; seat 13 (node 1) is killed, which also takes out seat 5, the same position on node 0; then a
new process takes seat 13 and seat 5 comes back. Every step's result is checked on every rank.

With --nic-error seat 13 is killed in the first step, which has no limit on its waits, after it has
sent its tokens. Seat 5 comes late: it finds them all, but what it sends to seat 13 is never
acknowledged. A silent seat has 30 s, so the NIC of seat 5 is the first to tell.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch.distributed as dist
from mori.group import Coordinator, whole_columns

PER_NODE, SEATS, VICTIM, LATE_SEAT, LATE_STEP = 8, 16, 13, 3, 15
PARTNER = VICTIM - PER_NODE  # EP v2 reaches a seat of the other node through this one


class Node:
    """The launcher's part on one node: its seats, and on node 0 the store and coordinator."""

    def __init__(self, kind, rank, addr, port, logs, nic_error):
        self.kind, self.rank, self.logs, self.nic_error = kind, rank, logs, nic_error
        minute = timedelta(seconds=120)
        self.store = dist.TCPStore(
            addr, port, is_master=rank == 0, wait_for_workers=False, timeout=minute
        )
        self.coordinator = None
        if rank == 0:
            dead_after, keep = 30.0 if nic_error else 3.0, whole_columns(PER_NODE)
            self.coordinator = Coordinator(
                self.store, SEATS, dead_after=dead_after, keep=keep
            ).start()
        self.env = os.environ | {
            "MASTER_ADDR": addr,
            "MASTER_PORT": str(port),
            "EP_KIND": kind,
            "GPUS_PER_NODE": str(PER_NODE),
        }
        # For the first process on a seat only.
        self.once = {"LATE": f"{LATE_SEAT}:{LATE_STEP}"}
        if nic_error:
            self.once = {"QUIT": str(VICTIM), "LATE": f"{PARTNER}:0"}
        self.env.setdefault("MORI_BOOTSTRAP_TIMEOUT", "60")
        self.env.setdefault("MORI_BOOTSTRAP_IO_TIMEOUT", "60")
        self.env.setdefault("MORI_ENABLE_SDMA", "1")
        self.procs, self.files = {}, []

    def start(self, seat, again=False):
        path = self.logs / f"{self.kind}_{len(self.files)}_seat{seat}.log"
        self.files.append((seat, path))
        env = self.env | {"SEAT": str(seat)} | ({} if again else self.once)
        with open(path, "w") as out:
            worker = Path(__file__).with_name("elastic_worker.py")
            cmd = [sys.executable, str(worker)]
            self.procs[seat] = subprocess.Popen(cmd, env=env, stdout=out, stderr=out)
        return path

    def step(self):
        return int(self.store.get("step")) if self.store.check(["step"]) else 0

    def wait_for(self, what, ready, timeout=240):
        end = time.monotonic() + timeout
        while not ready():
            ended = {s: p.poll() for s, p in self.procs.items() if p.poll() is not None}
            if ended or time.monotonic() > end:
                raise RuntimeError(f"no {what}; ended: {ended}")
            time.sleep(0.05)

    def close(self):
        for p in self.procs.values():
            p.kill()
            p.wait()
        # Its thread must not be inside a store call when the interpreter exits: the process
        # then ends with "terminate called without an active exception".
        if self.coordinator is not None:
            self.coordinator.stop()


def rows(path):
    lines = path.read_text().splitlines()
    return [json.loads(ln) for ln in lines if ln.startswith("{")]


def check(node):
    everyone = list(range(SEATS))
    rest = [s for s in everyone if s % PER_NODE != VICTIM % PER_NODE]
    for seat, path in node.files:
        mine = rows(path)
        joins = [r["joined"] for r in mine if "joined" in r]
        steps = [r for r in mine if "step" in r]
        void = [(r["step"], round(r["took"], 1)) for r in steps if not r["counts"]]
        built = [(len(r["joined"]), round(r["took"], 1)) for r in mine if "joined" in r]
        print(f"{node.kind} seat {seat}: void {void} built {built}", flush=True)
        assert all(r["error"] == 0 for r in steps if r["counts"]), "wrong result"
        if seat in rest:
            late = [] if node.nic_error else [everyone]
            assert joins == [everyone, *late, rest, everyone], joins
            counted = [r["step"] for r in steps if r["counts"]]
            assert counted == list(range(len(counted)))
            first = LATE_STEP if late else 0
            assert len(void) == 1 + len(late) and void[0][0] == first, void
        if node.nic_error and seat == PARTNER:
            assert "ended by network" in path.read_text(), "the NIC told nothing"


def run(kind, args, port, logs):
    node = Node(kind, args.node_rank, args.master_addr, port, logs, args.nic_error)
    try:
        mine = range(args.node_rank * PER_NODE, (args.node_rank + 1) * PER_NODE)
        for seat in mine:
            node.start(seat)
        if not args.nic_error:
            node.wait_for("40 steps on 16 ranks", lambda: node.step() > 40)
        if VICTIM in mine:
            victim = node.procs.pop(VICTIM)
            if not args.nic_error:
                victim.send_signal(signal.SIGKILL)
            assert victim.wait(timeout=240) == -signal.SIGKILL
            at = node.step()
            node.wait_for("30 steps on 14 ranks", lambda: node.step() > at + 30)
            new = node.start(VICTIM, again=True)
            joined = lambda: any("joined" in r for r in rows(new))  # noqa: E731
            node.wait_for("new process in the group", joined)
            node.store.set("last", str(node.step() + 200))
        codes = {seat: p.wait(timeout=400) for seat, p in node.procs.items()}
        assert codes == dict.fromkeys(mine, 0), codes
        check(node)
        node.store.add("done", 1)
        while args.node_rank == 0 and node.store.add("done", 0) < 2:
            time.sleep(0.1)  # node 1 may still read the store
    except BaseException:
        for _, path in node.files:
            print(f"== {path.name}\n{path.read_text()[-1500:]}", flush=True)
        raise
    finally:
        node.close()
    print(f"PASS {kind} on node {args.node_rank}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--master-addr", required=True)
    p.add_argument("--master-port", type=int, default=29530)
    p.add_argument("--kinds", default="nodes_v2,nodes_v2_ll,nodes_async_ll")
    p.add_argument("--nic-error", action="store_true")
    p.add_argument("--logs", type=Path)
    args = p.parse_args()
    logs = args.logs or Path(tempfile.mkdtemp(prefix="elastic_"))
    logs.mkdir(parents=True, exist_ok=True)
    for i, kind in enumerate(args.kinds.split(",")):
        run(kind, args, args.master_port + i, logs)


if __name__ == "__main__":
    main()
