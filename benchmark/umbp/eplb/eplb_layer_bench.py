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

# One EPLB rebalance of DSv4.1-Flash MoE layers on 8 GPUs (EP8, 48 experts per rank, 17.93 MiB each),
# with the placements in plan_v41.json (upstream SGLang deepseek algorithm). Every rank moves the
# experts it gains into a receive buffer, as SGLang's temp buffer / vLLM's expert_buffer.
#
# Arms (ARMS env, comma separated):
#   rccl_c7      SGLang: batch_isend_irecv in chunks of 7 logical expert ids (cookbook MI355X)
#   rccl_layer   SGLang with one chunk for the whole layer (the setting that hangs on ROCm)
#   hbm_layer    whole layer at once: each rank pulls from all its sources in parallel (UMBPHbmCopy)
#   hbm_layer_r  same, with every other GPU as relay
#   hbm_layer_p  same, half of each pull on the receiver's own engine ("pull")
#   hbm_layer_t  same, relaying only what overloads a link (targeted_relays)
#   rccl_mb      vLLM migration batching (each rank talks to at most one peer per batch), RCCL
#   hbm_mb       vLLM migration batching, UMBPHbmCopy pull
#   hbm_mb_r     same, relays = ranks that are not a source in that batch (their engines are free)
#   hbm_layer_e  targeted plan as store-and-forward, emulated by plain pushes (same link loads, no
#                dependency between the hops, data not delivered: an upper bound)
# Time per layer = from a common barrier to the slowest rank done; median over ITERS.
#
# Other env: PLAN (placements file), SYNTH="base,heavy" (synthetic all-pairs load), WARM, ITERS,
# PAIRT=1 (per pair landed times), POOL=fixed (one thread per source; "tpe" = ThreadPoolExecutor,
# which sometimes runs two sources on one thread).  Run with HSA_SDMA_LINEAR_B2B=1, and with
# UMBP_HSA_WAIT_SLEEP_US=20 for the relay arms (spinning waits take a core per call).
# torchrun --nproc-per-node 8 eplb_layer_bench.py
import json
import os
import statistics
import threading
import time
import queue
from concurrent.futures import Future, ThreadPoolExecutor

import torch
import torch.distributed as dist
from torch.distributed import P2POp
from torch.multiprocessing.reductions import reduce_tensor

from mori.umbp import UMBPHbmCopy as H

SIZES = [11796480, 5898240, 737280, 368640]
ITERS = int(os.environ.get("ITERS", "5"))
ARMS = os.environ.get(
    "ARMS", "rccl_c7,hbm_layer,hbm_layer_r,rccl_mb,hbm_mb,hbm_mb_r"
).split(",")
PLAN = json.load(
    open(
        os.environ.get("PLAN", os.path.join(os.path.dirname(__file__), "plan_v41.json"))
    )
)

# SYNTH="base,heavy": every ordered pair moves `base` experts, pair 0 -> 1 moves `heavy` (3 identical layers).
SYNTH = os.environ.get("SYNTH")

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
cpu = dist.new_group(backend="gloo")
assert world == PLAN["num_ranks"]
P = len(PLAN["old"][0])
local = P // world
if SYNTH:
    PLAN = {"num_ranks": world, "old": [list(range(P))] * 3, "new": None}
H.enable_peer_access(list(range(world)))


def fill_byte(expert, t):
    return (expert * 7 + t * 13 + 1) % 251


def moves_of(layer):
    """(expert, src_rank, src_row, dst_rank, dst_row) per expert a rank gains; SGLang/vLLM source choice
    (dst ranks chunked over the ranks that hold the expert; with no redundancy, the one holder).
    """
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


def synth_moves():
    """Every ordered pair `base` experts, pair 0 -> 1 `heavy`; logical id = old physical index."""
    base, heavy = map(int, SYNTH.split(","))
    pat = os.environ.get(
        "SYNTH_PAT", "all"
    )  # all | rev: base only on (r, 0) | fwd: base only on (0, r), r >= 2
    out, sent, recv = [], [0] * world, [0] * world
    for s in range(world):
        for d in range(world):
            if s == d:
                continue
            if (s, d) == (0, 1):
                n = heavy
            elif pat == "all":
                n = base
            elif pat == "rev":
                n = base if d == 0 and s >= 2 else 0
            else:
                n = base if s == 0 and d >= 2 else 0
            for _ in range(n):
                sr, dr = sent[s], recv[d]
                assert (
                    sr < local and dr < local
                ), "synthetic load exceeds 48 experts per rank"
                out.append((s * local + sr, s, sr, d, dr))
                sent[s] += 1
                recv[d] += 1
    return out


def mb_batches(moves):
    """vLLM schedule_migration_batches: flows per (src, dst), first-fit so a rank is in one flow per batch."""
    pairs = {}
    for m in sorted(moves):
        pairs.setdefault((m[1], m[3]), []).append(m)
    batches, used = [], []
    for (s, d), ms in pairs.items():
        mask = (1 << s) | (1 << d)
        for i in range(len(batches)):
            if not mask & used[i]:
                batches[i].append(ms)
                used[i] |= mask
                break
        else:
            batches.append([ms])
            used.append(mask)
    return batches


# Weights of one layer, refilled per layer so a row holds its expert's byte; receive buffer.
w = [torch.empty((local, s), dtype=torch.uint8, device="cuda") for s in SIZES]
buf = [torch.zeros((local, s), dtype=torch.uint8, device="cuda") for s in SIZES]
handles = [None] * world
dist.all_gather_object(handles, [reduce_tensor(t) for t in w], group=cpu)
peer = [w if r == rank else [fn(*a) for fn, a in handles[r]] for r in range(world)]


class Workers:
    """One thread per slot, each with its own queue: work for slot i always runs on thread i.
    (ThreadPoolExecutor sometimes ran two sources of one call on the same thread, one after the
    other, so the last source started ~1.9 ms late.)"""

    def __init__(self, n):
        self.q = [queue.SimpleQueue() for _ in range(n)]
        for q in self.q:
            threading.Thread(target=self._run, args=(q,), daemon=True).start()

    @staticmethod
    def _run(q):
        while True:
            f, fn, a, k = q.get()
            try:
                f.set_result(fn(*a, **k))
            except BaseException as e:
                f.set_exception(e)

    def submit(self, slot, fn, *a, **k):
        f = Future()
        self.q[slot].put((f, fn, a, k))
        return f


POOL = os.environ.get(
    "POOL", "fixed"
)  # fixed: Workers, one thread per (source, part); tpe: ThreadPoolExecutor
pool = ThreadPoolExecutor(max_workers=2 * world)
workers = Workers(4 * world)


def load_layer(layer):
    old = PLAN["old"][layer]
    for t, x in enumerate(w):
        for row in range(local):
            x[row].fill_(fill_byte(old[rank * local + row], t))
    torch.cuda.synchronize()
    dist.barrier(group=cpu)


RCCL_CACHE = {}


def rccl_ops(moves):
    """P2POps for `moves`, built once per layer (outside the timed iterations, like the pull lists)."""
    key = tuple(moves)
    if key not in RCCL_CACHE:
        RCCL_CACHE[key] = _rccl_ops(moves)
    return RCCL_CACHE[key]


def _rccl_ops(moves):
    ops = []
    for e, s, sr, d, dr in moves:
        if s == rank:
            ops += [P2POp(dist.isend, w[t][sr], d) for t in range(4)]
        if d == rank:
            ops += [P2POp(dist.irecv, buf[t][dr], s) for t in range(4)]
    return ops


def run_rccl_chunks(moves, chunk):
    by_e = {}
    for m in moves:
        by_e.setdefault(m[0], []).append(m)
    for start in range(0, P, chunk):
        ms = [m for e in range(start, min(start + chunk, P)) for m in by_e.get(e, [])]
        ops = rccl_ops(ms)
        if ops:
            for r in dist.batch_isend_irecv(ops):
                r.wait()
    torch.cuda.synchronize()


def pull_lists(moves):
    """Pointer lists for pulling `moves` into this rank's buffer; built outside the timed region
    (building them per call holds the GIL ~0.3 ms and staggers the parallel pulls)."""
    src_ptr, dst_ptr, size = [], [], []
    for e, s, sr, d, dr in moves:
        for t in range(4):
            src_ptr.append(peer[s][t][sr].data_ptr())
            dst_ptr.append(buf[t][dr].data_ptr())
            size.append(buf[t][dr].nbytes)
    return src_ptr, dst_ptr, size


PULL_CACHE = {}
HEAVY_T = []  # rank 1: time from submission until pair 0 -> 1 has landed


def pull(src, moves, relays):
    key = (src, tuple(moves))
    if key not in PULL_CACHE:
        PULL_CACHE[key] = pull_lists(moves)
    return H.batch_copy(src, rank, *PULL_CACHE[key], relays=relays)


def targeted_relays(moves):
    """Relay only the excess of the links above a target T.  A pair (s, d) of n experts over k
    relays at x experts each is two calls: (n - (k+1)x) direct, and (k+1)x with the k relays, which
    HsaBatchCopy shares evenly, so (s, d) keeps n - kx = T and each relay leg (s, r), (r, d) takes x
    (needs x <= n/(k+1)).  Smallest T (step 0.25 expert) whose greedy plan fits, heaviest pairs first;
    the same on every rank.  Returns ({(s, d): (relays, relay_part_experts)}, T, direct max).
    """
    pair = {}
    for m in moves:
        pair[(m[1], m[3])] = pair.get((m[1], m[3]), 0) + 1
    direct_max = max(pair.values())

    def plan(T):
        load = {(a, b): 0.0 for a in range(world) for b in range(world) if a != b}
        for k, n in pair.items():
            load[k] += n
        out = {}
        for (s, d), n in sorted(pair.items(), key=lambda x: (-x[1], x[0])):
            if n <= T:
                continue
            excess = n - T
            for k in range(1, world - 1):
                x = excess / k
                if x > n / (k + 1):
                    continue
                cand = sorted(
                    (max(load[(s, r)], load[(r, d)]), r)
                    for r in range(world)
                    if r not in (s, d)
                )[:k]
                if all(
                    load[(s, r)] + x <= T and load[(r, d)] + x <= T for _, r in cand
                ):
                    load[(s, d)] = T
                    for _, r in cand:
                        load[(s, r)] += x
                        load[(r, d)] += x
                    out[(s, d)] = ([r for _, r in cand], (k + 1) * x)
                    break
            else:
                return None
        return out

    T, best = float(direct_max), {}
    while T > 0.25:
        p = plan(T - 0.25)
        if p is None:
            break
        T, best = T - 0.25, p
    return best, T, direct_max


def split_lists(lists, relay_experts, n_experts):
    """Cut a pair's pointer lists by bytes: the first part goes direct, the rest (relay_experts of
    n_experts) with the relays; the cut falls on a 4 KiB boundary inside a fragment."""
    sp, dp, sz = lists
    total = sum(sz)
    first = total - int(total * relay_experts / n_experts) // 4096 * 4096
    a, b, pos = ([], [], []), ([], [], []), 0
    for x, y, n in zip(sp, dp, sz):
        if pos + n <= first:
            part = [(a, x, y, n)]
        elif pos >= first:
            part = [(b, x, y, n)]
        else:
            c = first - pos
            part = [(a, x, y, c), (b, x + c, y + c, n - c)]
        for dst, xx, yy, nn in part:
            dst[0].append(xx)
            dst[1].append(yy)
            dst[2].append(nn)
        pos += n
    return a, b


def run_hbm_layer(
    moves, relay
):  # relay: False, True (every other GPU) or "pull" (this rank's engine)
    by_src = {}
    for m in moves:
        if m[3] == rank:
            by_src.setdefault(m[1], []).append(m)
    by_src = dict(sorted(by_src.items()))  # source 0 first, so its futures come first
    heavy_futs = 0
    if rank == 1 and 0 in by_src:
        heavy_futs = 2 if isinstance(relay, dict) and (0, 1) in relay else 1

    def relays_for(s):
        if relay == "pull":
            return [rank]
        return [r for r in range(world) if r not in (s, rank)] if relay else []

    t_start = time.perf_counter()
    if PAIRT:
        PAIR_T.append({})
        THREADS.append([])

    def submit(
        key, fn, *a, **k
    ):  # with PAIRT, records when this part of the pull landed
        slot = key[0] + (world if key[1] == "r" else 0)
        run = (
            (lambda g: pool.submit(g))
            if POOL == "tpe"
            else (lambda g: workers.submit(slot, g))
        )
        if not PAIRT:
            return run(lambda: fn(*a, **k))

        def call():
            t_begin = time.perf_counter() - t_start
            r = fn(*a, **k)
            PAIR_T[-1][key] = (t_begin, time.perf_counter() - t_start)
            THREADS[-1].append(threading.get_ident())
            return r

        return run(call)

    if isinstance(relay, dict):
        futs = []
        for s, ms in by_src.items():
            if (s, rank) not in relay:
                futs.append(submit((s, "d"), pull, s, ms, []))
                continue
            key = ("split", s, tuple(ms))
            if key not in PULL_CACHE:
                PULL_CACHE[key] = split_lists(
                    pull_lists(ms), relay[(s, rank)][1], len(ms)
                )
            direct, relayed = PULL_CACHE[key]
            futs.append(submit((s, "d"), H.batch_copy, s, rank, *direct))
            futs.append(
                submit(
                    (s, "r"),
                    H.batch_copy,
                    s,
                    rank,
                    *relayed,
                    relays=relay[(s, rank)][0],
                )
            )
    else:
        futs = [
            submit((s, "d"), pull, s, ms, relays_for(s)) for s, ms in by_src.items()
        ]
    for f in futs:
        assert f.result() == "done"
        if rank == 1 and f is futs[heavy_futs - 1] and heavy_futs:
            HEAVY_T.append(time.perf_counter() - t_start)


EXPERT = sum(SIZES)
scratch = None  # emulated relay hops land here (hbm_layer_e)


def byte_lists(src, nbytes, at):
    """`nbytes` from the start of GPU src's w[0] into scratch at byte `at`, in <= 8 MiB pieces."""
    sp, dp, sz = [], [], []
    base, piece, pos = peer[src][0].data_ptr(), 8 << 20, 0
    while pos < nbytes:
        n = min(piece, nbytes - pos)
        sp.append(base + pos)
        dp.append(scratch.data_ptr() + at + pos)
        sz.append(n)
        pos += n
    return sp, dp, sz


def emulate_lists(moves, relay):
    """Store-and-forward relay emulated by plain pushes, same link loads, data not delivered:
    pair (s, d) with k relays and relay part (k+1)x sends n - kx direct; for each relay r a hop
    s -> r (pulled by r) and a hop r -> d (pulled by d), x experts each.  Returns this rank's pulls
    [(src, lists)]."""
    global scratch
    pulls, at = [], 0
    by_src = {}
    for m in moves:
        if m[3] == rank:
            by_src.setdefault(m[1], []).append(m)
    for s, ms in sorted(by_src.items()):
        if (s, rank) in relay:
            rl, part = relay[(s, rank)]
            x = part / (len(rl) + 1)
            direct, _ = split_lists(pull_lists(ms), x * len(rl), len(ms))
            pulls.append((s, direct, "d"))
        else:
            pulls.append((s, pull_lists(ms), "d"))
    hops = []
    for (s, d), (rl, part) in relay.items():
        nbytes = int(part / (len(rl) + 1) * EXPERT) // 4096 * 4096
        for r in rl:
            if r == rank:
                hops.append((s, nbytes))  # hop 1: s -> r
            if d == rank:
                hops.append((r, nbytes))  # hop 2: r -> d
    need = sum(n for _, n in hops)
    if scratch is None or scratch.numel() < need:
        scratch = torch.empty(max(need, 1), dtype=torch.uint8, device="cuda")
    for src, n in hops:
        pulls.append((src, byte_lists(src, n, at), "h"))
        at += n
    return pulls


def run_emulated(pulls):
    t_start = time.perf_counter()
    if PAIRT:
        PAIR_T.append({})
        THREADS.append([])
    futs = []
    for i, (src, lists, kind) in enumerate(pulls):

        def call(src=src, lists=lists, key=(src, kind if kind == "d" else f"h{i}")):
            b = time.perf_counter() - t_start
            r = H.batch_copy(src, rank, *lists)
            if PAIRT:
                PAIR_T[-1][key] = (b, time.perf_counter() - t_start)
                THREADS[-1].append(threading.get_ident())
            return r

        futs.append(workers.submit(i, call))
    for f in futs:
        assert f.result() == "done"


LOCAL_T = []  # this rank: time of the buffer -> weight copy
PAIRT = bool(int(os.environ.get("PAIRT", "0")))
THREADS = []  # per call: idents of the pool threads that ran its parts
PAIR_T = (
    []
)  # per call of run_hbm_layer on this rank: {(src, "d" direct | "r" relayed part): landed s}


def report_pairs(arm, moves, relay):
    """Median landed time per (src, dst, part) over the timed calls; rank 0 prints the slowest ones
    with the experts in that part and the GB/s it got from the start."""
    mine = {}
    for rec in PAIR_T:
        for k, v in rec.items():
            mine.setdefault(k, []).append(v)
    # median landed time, and the start (submission thread began) of that same call
    mine = {k: sorted(v, key=lambda x: x[1])[len(v) // 2] for k, v in mine.items()}
    # per call: the part that landed last, and when it started
    last = []
    for rec in PAIR_T:
        k, (b, e) = max(rec.items(), key=lambda x: x[1][1])
        last.append((e, b, k))
    dup = sum(len(t) - len(set(t)) for t in THREADS)
    if dup:
        print(
            f"    [rank {rank}] parts that shared a thread with another part of the same call: {dup} over {len(THREADS)} calls",
            flush=True,
        )
    allr = [None] * world
    dist.all_gather_object(allr, mine, group=cpu)
    lasts = [None] * world
    dist.all_gather_object(lasts, last, group=cpu)
    if rank != 0:
        return
    # per call, the slowest rank's last part: (landed, started, src, part, dst)
    calls = [
        max(
            (lasts[d][i][0], lasts[d][i][1], lasts[d][i][2][0], lasts[d][i][2][1], d)
            for d in range(world)
        )
        for i in range(len(last))
    ]
    print(
        f"    {arm} per call, last part: "
        + "  ".join(
            f"{s}>{d}{p} start {b*1e3:.2f} end {e*1e3:.2f}" for e, b, s, p, d in calls
        ),
        flush=True,
    )
    n = {}
    for m in moves:
        n[(m[1], m[3])] = n.get((m[1], m[3]), 0) + 1
    rows = []
    for d, rec in enumerate(allr):
        for (s, part), (b, t) in rec.items():
            k = n.get((s, d), 0) if part in ("d", "r") else 0.0
            if isinstance(relay, dict) and (s, d) in relay:
                k = relay[(s, d)][1] if part == "r" else k - relay[(s, d)][1]
            rows.append((t, s, d, part, k))
    rows.sort(reverse=True)
    print(
        f"    {arm} per pair part (slowest first): "
        + "  ".join(
            f"{s}>{d}{p}:{k:.1f}e {t*1e3:.2f}ms {k*sum(SIZES)/t/1e9:.0f}GB/s"
            for t, s, d, p, k in rows[:10]
        ),
        flush=True,
    )
    print(
        f"    {arm} fastest: "
        + "  ".join(
            f"{s}>{d}{p}:{k:.1f}e {t*1e3:.2f}ms" for t, s, d, p, k in rows[-4:]
        ),
        flush=True,
    )


def run_local_copy(moves, style):
    """Pull the layer into the buffer, wait until every rank has read this rank's old rows, then
    copy the received rows into the weights: SGLang's copy_ per expert per tensor, or one indexed
    copy per tensor."""
    run_hbm_layer(moves, False)
    dist.barrier(group=cpu)
    t1 = time.perf_counter()
    rows = [m[4] for m in moves if m[3] == rank]
    if style == "sgl":
        for dr in rows:
            for t in range(4):
                w[t][dr].copy_(buf[t][dr])
    else:
        key = ("idx", tuple(rows))
        if key not in PULL_CACHE:
            PULL_CACHE[key] = torch.tensor(rows, dtype=torch.long, device="cuda")
        idx = PULL_CACHE[key]
        for t in range(4):
            w[t].index_copy_(0, idx, buf[t].index_select(0, idx))
    torch.cuda.synchronize()
    LOCAL_T.append(time.perf_counter() - t1)


def run_mb(batches, kind, relay):
    for batch in batches:
        if kind == "rccl":
            ops = rccl_ops([m for ms in batch for m in ms])
            if ops:
                for r in dist.batch_isend_irecv(ops):
                    r.wait()
            torch.cuda.synchronize()
        else:
            srcs = {ms[0][1] for ms in batch}
            for ms in batch:
                if ms[0][3] == rank:
                    relays = (
                        [r for r in range(world) if r not in srcs and r != rank]
                        if relay
                        else []
                    )
                    assert pull(ms[0][1], ms, relays) == "done"
        dist.barrier(
            group=cpu
        )  # vLLM: NIXL execute() ends a batch with a group all_reduce


def check(moves):
    ok = all(
        bool((buf[t][dr] == fill_byte(e, t)).all())
        for e, s, sr, d, dr in moves
        if d == rank
        for t in range(4)
    )
    flag = torch.tensor([int(ok)])
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu)
    return bool(flag.item())


def timed(fn):
    for t in buf:
        t.zero_()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    dt = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
    dist.all_reduce(dt, op=dist.ReduceOp.MAX, group=cpu)
    return dt.item()


results = {a: [] for a in ARMS}
for layer in range(len(PLAN["old"])):
    PULL_CACHE.clear()
    RCCL_CACHE.clear()
    moves = synth_moves() if SYNTH else moves_of(layer)
    batches = mb_batches(moves)
    load_layer(layer)
    if rank == 0:
        per = [sum(1 for m in moves if m[3] == r) for r in range(world)]
        pair = {}
        for m in moves:
            pair[(m[1], m[3])] = pair.get((m[1], m[3]), 0) + 1
        print(
            f"layer {layer}: moved {len(moves)}, recv per rank {per}, max per pair {max(pair.values())}, "
            f"mb batches {len(batches)}",
            flush=True,
        )
    heavy = [m for m in moves if (m[1], m[3]) == (0, 1)]
    h_relays, _, _ = targeted_relays(heavy)
    t_relays, t_max, d_max = targeted_relays(moves)
    if rank == 0:
        print(f"  heavy-only relay plan: {h_relays}", flush=True)
        print(f"  full-load relay plan for (0, 1): {t_relays.get((0, 1))}", flush=True)
        print(
            f"  targeted relay plan: max link load {d_max} -> {t_max:.2f} experts, "
            f"{len(t_relays)} pairs relayed over {sum(len(v[0]) for v in t_relays.values())} relay legs",
            flush=True,
        )
    e_pulls = emulate_lists(moves, t_relays) if "hbm_layer_e" in ARMS else None
    fns = {
        "rccl_c7": lambda: run_rccl_chunks(moves, 7),
        "rccl_layer": lambda: run_rccl_chunks(moves, P),
        "hbm_layer": lambda: run_hbm_layer(moves, False),
        "hbm_layer_r": lambda: run_hbm_layer(moves, True),
        "hbm_layer_p": lambda: run_hbm_layer(moves, "pull"),
        "hbm_layer_t": lambda: run_hbm_layer(moves, t_relays),
        "hbm_layer_e": lambda: run_emulated(e_pulls),
        "hbm_layer_h": lambda: run_hbm_layer(moves, h_relays),
        "hbm_layer_sgl": lambda: run_local_copy(moves, "sgl"),
        "hbm_layer_idx": lambda: run_local_copy(moves, "idx"),
        "heavy_only": lambda: run_hbm_layer(heavy, False),
        "heavy_only_t": lambda: run_hbm_layer(heavy, h_relays),
        "rccl_mb": lambda: run_mb(batches, "rccl", False),
        "hbm_mb": lambda: run_mb(batches, "hbm", False),
        "hbm_mb_r": lambda: run_mb(batches, "hbm", True),
    }
    for arm in ARMS:
        for _ in range(
            int(os.environ.get("WARM", "1"))
        ):  # warm-up (every pool thread's HsaBatchCopy state)
            timed(fns[arm])
        ok = (
            check(heavy if arm.startswith("heavy") else moves)
            if arm != "hbm_layer_e"
            else None
        )  # e: no data
        HEAVY_T.clear()
        LOCAL_T.clear()
        PAIR_T.clear()
        THREADS.clear()
        ts = [timed(fns[arm]) for _ in range(ITERS)]
        if PAIRT and PAIR_T:
            report_pairs(
                arm,
                heavy if arm.startswith("heavy") else moves,
                (
                    t_relays
                    if arm == "hbm_layer_t"
                    else (
                        h_relays
                        if arm.endswith("_h") or arm == "heavy_only_t"
                        else False
                    )
                ),
            )
        if LOCAL_T:
            lt = torch.tensor([statistics.median(LOCAL_T)], dtype=torch.float64)
            dist.all_reduce(lt, op=dist.ReduceOp.MAX, group=cpu)
            if rank == 0:
                print(
                    f"    {arm}: buffer -> weight copy {lt.item()*1e3:.2f} ms (slowest rank, median)",
                    flush=True,
                )
            load_layer(
                layer
            )  # the copy rewrote this rank's weights; restore them for the next arm
        if rank == 1 and HEAVY_T:
            print(
                f"    [rank 1] {arm}: pair 0->1 landed after {statistics.median(HEAVY_T)*1e3:.2f} ms (median)",
                flush=True,
            )
        results[arm].append((statistics.median(ts), ok))
        if rank == 0:
            print(
                f"  {arm:12s} {statistics.median(ts)*1e3:8.2f} ms (min {min(ts)*1e3:7.2f}) ok={'-' if ok is None else int(ok)}",
                flush=True,
            )

if rank == 0:
    print("== per layer, median over layers")
    base = statistics.median(t for t, _ in results[ARMS[0]])
    for arm in ARMS:
        med = statistics.median(t for t, _ in results[arm])
        print(
            f"  {arm:12s} {med*1e3:8.2f} ms  x{base/med:5.2f} vs {ARMS[0]}  all ok={all(ok is not False for _, ok in results[arm])}"
        )
pool.shutdown()
dist.destroy_process_group()
