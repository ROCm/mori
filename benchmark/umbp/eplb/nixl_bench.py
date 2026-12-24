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

# EPLB expert move with NIXL (nixl_rocm, UCX backend), the way vLLM's NixlEplbCommunicator does it:
# every rank registers its expert weights and its receive buffer, and per received expert posts one
# READ of 4 descriptors from the source rank; then it polls all handles and ends with a barrier.
# Same DSv4.1-Flash sizes, plan_v41.json moves, fill pattern and timing as eplb_layer_bench.py.
#
# Arms (ARMS env):
#   nixl_vllm  as vLLM: descriptor lists and xfer handles built inside the timed region, polled with 0.5 ms sleep
#   nixl_pre   same xfers (one per expert) prepared before the timed region, busy poll
#   nixl_src   one xfer per source rank holding all its experts' descriptors, prepared before, busy poll
# PAIR=n (with 2 ranks): rank 0 -> rank 1 moves n experts, rows 0..n-1 (single-pair test).
import json
import os
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist
from nixl_rocm import nixl_agent, nixl_agent_config

SIZES = [11796480, 5898240, 737280, 368640]
ITERS = int(os.environ.get("ITERS", "5"))
ARMS = os.environ.get("ARMS", "nixl_vllm,nixl_pre,nixl_src").split(",")
PAIR = os.environ.get("PAIR")
PLAN = json.load(
    open(
        os.environ.get("PLAN", os.path.join(os.path.dirname(__file__), "plan_v41.json"))
    )
)

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
P = len(PLAN["old"][0])
local = P // (world if not PAIR else PLAN["num_ranks"])
if PAIR:
    assert world == 2
    PLAN = {"old": [list(range(P))], "new": None}
else:
    assert world == PLAN["num_ranks"]


def fill_byte(expert, t):
    return (expert * 7 + t * 13 + 1) % 251


def moves_of(layer):
    """(expert, src_rank, src_row, dst_rank, dst_row) per expert a rank gains (one holder per expert)."""
    if PAIR:
        return [(r, 0, r, 1, r) for r in range(int(PAIR))]
    old, new = PLAN["old"][layer], PLAN["new"][layer]
    holders = {}
    for x, e in enumerate(old):
        holders.setdefault(e, []).append(x)
    out = []
    for r in range(world):
        have = set(old[r * local : (r + 1) * local])
        seen = set()
        for x in range(r * local, (r + 1) * local):
            e = new[x]
            if e in have or e in seen:
                continue
            seen.add(e)
            srcs = holders[e]
            out.append((e, srcs[0] // local, srcs[0] % local, r, x % local))
    return out


w = [torch.empty((local, s), dtype=torch.uint8, device="cuda") for s in SIZES]
buf = [torch.zeros((local, s), dtype=torch.uint8, device="cuda") for s in SIZES]

agent = nixl_agent(f"eplb-{rank}", nixl_agent_config(capture_telemetry=False))
reg = agent.get_reg_descs(w + buf)
agent.register_memory(reg)
metas = [None] * world
dist.all_gather_object(metas, agent.get_agent_metadata())
remote = {r: agent.add_remote_agent(metas[r]) for r in range(world) if r != rank}
bases = [None] * world
dist.all_gather_object(bases, [t.data_ptr() for t in w])
dev = rank


def descs_of(ms):
    loc, rem = [], []
    for e, s, sr, d, dr in ms:
        for t in range(4):
            loc.append((buf[t][dr].data_ptr(), SIZES[t], dev))
            rem.append((bases[s][t] + sr * SIZES[t], SIZES[t], s))
    return loc, rem


def make_xfer(src, ms):
    loc, rem = descs_of(ms)
    lh = agent.prep_xfer_dlist("NIXL_INIT_AGENT", agent.get_xfer_descs(loc, "VRAM"))
    rh = agent.prep_xfer_dlist(remote[src], agent.get_xfer_descs(rem, "VRAM"))
    idx = np.arange(len(loc), dtype=np.int32)
    return lh, rh, agent.make_prepped_xfer("READ", lh, idx, rh, idx)


def release(entries):
    for lh, rh, xh in entries:
        agent.release_xfer_handle(xh)
        agent.release_dlist_handle(lh)
        agent.release_dlist_handle(rh)


def wait_all(handles, sleep):
    pending = set(handles)
    while pending:
        done = []
        for h in pending:
            st = agent.check_xfer_state(h)
            if st == "DONE":
                done.append(h)
            elif st != "PROC":
                raise RuntimeError(f"NIXL transfer state {st}")
        for h in done:
            pending.remove(h)
        if pending and sleep:
            time.sleep(sleep)


def run_vllm(mine):
    entries = []
    for m in mine:
        e = make_xfer(m[1], [m])
        agent.transfer(e[2])
        entries.append(e)
    wait_all([e[2] for e in entries], 0.0005)
    release(entries)


def run_prepped(entries):
    for e in entries:
        st = agent.transfer(e[2])
        assert st in ("PROC", "DONE"), st
    wait_all([e[2] for e in entries], 0)


def load_layer(layer):
    old = PLAN["old"][layer]
    for t, x in enumerate(w):
        for row in range(local):
            x[row].fill_(fill_byte(old[rank * local + row], t))
    torch.cuda.synchronize()
    dist.barrier()


def check(moves):
    ok = all(
        bool((buf[t][dr] == fill_byte(e, t)).all())
        for e, s, sr, d, dr in moves
        if d == rank
        for t in range(4)
    )
    flag = torch.tensor([int(ok)])
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def timed(fn):
    for t in buf:
        t.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    fn()  # vLLM then runs _post_read_barrier; left out here as in eplb_layer_bench.py (slowest rank = max)
    dt = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
    dist.all_reduce(dt, op=dist.ReduceOp.MAX)
    return dt.item()


results = {a: [] for a in ARMS}
for layer in range(len(PLAN["old"])):
    moves = moves_of(layer)
    mine = [m for m in moves if m[3] == rank]
    load_layer(layer)
    per_expert = [make_xfer(m[1], [m]) for m in mine]
    by_src = {}
    for m in mine:
        by_src.setdefault(m[1], []).append(m)
    per_src = [make_xfer(s, ms) for s, ms in by_src.items()]
    if rank == 0:
        pair = {}
        for m in moves:
            pair[(m[1], m[3])] = pair.get((m[1], m[3]), 0) + 1
        print(
            f"layer {layer}: moved {len(moves)}, max per pair {max(pair.values())}",
            flush=True,
        )
    fns = {
        "nixl_vllm": lambda: run_vllm(mine),
        "nixl_pre": lambda: run_prepped(per_expert),
        "nixl_src": lambda: run_prepped(per_src),
    }
    for arm in ARMS:
        timed(fns[arm])  # warm-up
        ok = check(moves)
        ts = [timed(fns[arm]) for _ in range(ITERS)]
        results[arm].append((statistics.median(ts), ok))
        if rank == 0:
            print(
                f"  {arm:10s} {statistics.median(ts)*1e3:8.2f} ms (min {min(ts)*1e3:7.2f}) ok={int(ok)}",
                flush=True,
            )
    release(per_expert + per_src)

if rank == 0:
    print("== per layer, median over layers")
    for arm in ARMS:
        med = statistics.median(t for t, _ in results[arm])
        print(
            f"  {arm:10s} {med*1e3:8.2f} ms  all ok={all(ok for _, ok in results[arm])}"
        )
agent.deregister_memory(reg)
dist.destroy_process_group()
