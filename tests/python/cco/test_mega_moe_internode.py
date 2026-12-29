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
"""``MegaMoeInternodeOp`` (``mori.ops.mega_moe``) on 2 nodes x 8 MI355X (gfx950, ionic rails).

Run on both nodes, once a network and shared expert:

    torchrun --nnodes 2 --nproc-per-node 8 --node-rank <0|1> --master-addr <host> --master-port <port> \\
        tests/python/cco/test_mega_moe_internode.py --net <flash|v4_pro|m3|k3> [--shared <fp8|fp4|bf16>] [--t 1,512] [--bench]

A ``RESULT`` line a row count ``T`` (``max_tokens = T``, from rank 0): eager calls and a CUDA graph's replays give the
same bits on every rank; sampled rows match a torch reference (``mega_moe_op_worker``'s layers, weights and rounding
points) at relL2 <= ``L2_TOL``; with a shared expert the output is the routed-only op's plus the shared rows, in bits.
Then a ``CASE`` line for each of :data:`CASES`. Under pytest (one process) only the host-side checks run.

``--bench``: times only. ``us``: the slowest rank's median replay; ``p50_us`` / ``p95_us``: of each replay's slowest rank;
``chain_us``: a call in a graph of 8 with 4 layers' weights in turn. ``--ranks uneven``: rank r passes T - T r / 30 rows
under ``max_tokens = T``; ``default``: without ``max_tokens``. ``--stress N``: N graph replays, each with another row
count and new inputs, every output compared. ``--draw N --seed S``: N more row counts, log-uniform in [1, ``--m-max``], for
``--t``, ``--stress`` and the uneven calls.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mega_moe_op_worker as W  # noqa: E402

WORLD = 16
#: relL2 of the routed rows, of the shared rows by weight format
L2_TOL, SH_TOL = 0.01, {"fp8": 5e-3, "fp4": 1e-6, "bf16": 2e-3}
#: rows of each rank the reference recomputes
REF_ROWS = 64
T_LIST = "1,4,16,32,64,100,128,256,512,1024,1100,1536,2048,4096,8192,16384"


# fmt: off
def bits_eq(a, b) -> bool:
    return all(u.shape == v.shape and torch.equal(u.view(torch.int16), v.view(torch.int16)) for u, v in zip(tup(a), tup(b)))


def tup(y) -> tuple:
    return y if isinstance(y, tuple) else (y,)


def clone(y) -> tuple:
    return tuple(v.clone() for v in tup(y))


def uneven(n: int) -> tuple:
    """Every rank's T of an uneven call of ``max_tokens`` n."""
    return tuple(min(t, n) for t in (n, 1, 0, 17, n // 2, 3, n - 1, 128, 0, n, 5, n // 3, 2, max(n - 7, 0), 64, 1))


def draw(n: int, seed: int, m_max: int) -> list:
    """``n`` row counts, log-uniform in [1, ``m_max``], the same on every rank."""
    return [round(m_max**v) for v in torch.rand(n, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)).tolist()]


def gather(values) -> list:
    """Every rank's list of floats."""
    t = torch.tensor([float(v) for v in values], dtype=torch.float64)
    out = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(out, t)
    return [u.tolist() for u in out]


class Run:
    """One launch: a network's op, layers and inputs on this rank."""

    def __init__(self, net: str, shared: str, m_max: int, layers: int = 1, drawn=()):
        from mori.ops.mega_moe import MegaMoeInternodeOp
        from mori.ops.mega_moe.internode import op as I

        self.I, self.net, self.shared, self.m_max, self.rank, self.drawn = I, net, shared, m_max, dist.get_rank(), drawn
        cfg = W.use(net)
        self.kw = dict(W.op_args(cfg), m_max=m_max)
        shape = {k: self.kw[k] for k in ("experts", "topk", "hidden", "inter", "m_max")}
        self.comms = MegaMoeInternodeOp.init_communicators(**shape)
        self.vmm = [b >> 20 for b in MegaMoeInternodeOp.vmm_bytes_for(WORLD, **shape)]
        self.models = [W.Model(self.rank, WORLD, seed=100 * i) for i in range(layers)]
        self.two, self.big = shared == "bf16", None
        self.sh_kw, self.experts = {}, [None]
        if shared:
            fmts = [shared] + (["fp4" if shared == "fp8" else "fp8"] if net == "m3" else [])  # one op serves both
            names = dict(fp8=W.SH_NET_FMT.get(net), fp4="mxfp4")
            self.experts = [W.SharedExpert2()] if self.two else [W.SharedExpert(i, names[f]) for i, f in enumerate(fmts)]
            self.sh_kw = {k: cfg[k] for k in ("shared_inter", "shared_hidden") if k in cfg}
        #: layers' weights: every model with the first shared expert, the first model with the others
        self.weights = [m.packed._replace(shared=self.experts[0] and self.experts[0].packed) for m in self.models]
        self.weights += [self.weights[0]._replace(shared=e.packed) for e in self.experts[1:]]

    def make(self, shared: bool = True, weights=None):
        from mori.ops.mega_moe import MegaMoeInternodeOp

        return MegaMoeInternodeOp(*self.comms, **self.kw, **(self.sh_kw if shared else {}), expert_weights=weights)

    def inputs(self, t: int, salt: int = 0, kind: str = "uniform") -> tuple:
        x, ids, wts = self.models[0].inputs(self.rank, t, salt, kind)
        return (x, wts, ids, self.experts[0].inputs(self.rank, t, salt)) if self.two else (x, wts, ids)

    def call(self, op, ins, n: int | None, w=None, out=None):
        """One call; ``out``: a list of buffers."""
        kw = dict(zip(("out", "shared_out"), out or ()), max_tokens=n, expert_weights=self.weights[0] if w is None else w)
        if op.shared2:
            kw["shared_x"] = ins[3]
        return tup(op(*ins[:3], **kw))

    def buffers(self, ins) -> list:
        """Output buffers for a call of ``ins``."""
        return [torch.empty_like(ins[i]) for i in ((0, 3) if self.two else (0,))]

    def capture(self, op, ins, n: int, w=None, out=None):
        """(graph, its output) of a call; ``w`` may be a list: a call a layer, back to back."""
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for v in w if isinstance(w, list) else [w]:
                y = self.call(op, ins, n, v, out)
        return g, y

    def shared_rows(self, x, w):
        """The shared expert of bf16 rows ``x`` by the large calls' launch."""
        from mori.ops.mega_moe.internode import shared

        if self.big is None:
            self.big = shared.SharedMxP(self.net, 4096, x.device)
        out = torch.empty_like(x)
        self.big.run(x, out, w.shared)
        return out

    def routed_l2(self, y, ts, salt: int = 0, kind: str = "uniform", shared=None) -> float:
        """relL2 over all ranks of ``y``'s sampled rows against the reference (plus ``shared``: the output's shared
        rows)."""
        m, cfg = self.models[0], W.NET
        rows = [torch.linspace(0, t - 1, min(t, REF_ROWS)).round().long().unique().cuda() if t else [] for t in ts]
        ref = torch.zeros((WORLD, REF_ROWS, cfg["hidden"]), device="cuda")
        for src, r in enumerate(rows):
            if not len(r):
                continue
            x, ids, wts = (v[r] for v in m.inputs(src, ts[src], salt, kind))
            xq = W.mx_fp8(x.float())
            for e, (w1, w2) in enumerate(zip(m.w1, m.w2)):
                t, k = (ids == self.rank * m.epr + e).nonzero(as_tuple=True)
                if t.numel():
                    h = xq[t] @ w1.float().T
                    a = W.mx_fp8(W.act_ref(h[:, : cfg["inter"]], h[:, cfg["inter"] :], cfg))
                    ref[src].index_add_(0, t, (a @ w2.float().T) * wts[t, k, None])
        host = ref.cpu()
        dist.all_reduce(host)
        r = rows[self.rank]
        want = host[self.rank, : len(r)].cuda()
        got = y[r].float() if len(r) else want
        if shared is not None and len(r):
            want = want + shared[r].float()
        d = torch.tensor([float((got - want).square().sum()), float(want.square().sum())], dtype=torch.float64)
        dist.all_reduce(d)
        return float((d[0] / d[1].clamp_min(1e-30)) ** 0.5)


# --- a row count --------------------------------------------------------------------------------------------------


def replay_us(g, iters: int) -> list:
    b, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    v = []
    for _ in range(iters):
        b.record()
        g.replay()
        e.record()
        e.synchronize()
        v.append(b.elapsed_time(e) * 1000.0)
    return v


def times(v) -> dict:
    """The first fifth of the replays left out."""
    ranks = [r[len(v) // 5 :] for r in gather(v)]
    steps = sorted(max(r) for r in zip(*ranks))
    mid = lambda s: sorted(s)[len(s) // 2]  # noqa: E731
    return dict(us=round(max(map(mid, ranks)), 1), p50_us=round(mid(steps), 1), p95_us=round(steps[len(steps) * 95 // 100], 1))


def point(R: Run, op, T: int, a) -> dict:
    """Row count ``T``: bits and times."""
    n, t = (R.m_max, T - T * R.rank // 30) if a.ranks == "default" else (T, T - T * R.rank // 30 if a.ranks == "uneven" else T)
    ins, reg = R.inputs(t), op.regime_of(n)
    y = clone(R.call(op, ins, n))
    ok = [bits_eq(R.call(op, ins, n), y)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            R.call(op, ins, n)
        s.synchronize()
        dist.barrier()
        g, out = R.capture(op, ins, n)
        [v.fill_(float("nan")) for v in out]
        g.replay()
        torch.cuda.synchronize()
        ok.append(bits_eq(out, y))
        for _ in range(10):
            g.replay()
        dist.barrier()
        rec = times(replay_us(g, a.iters))
        torch.cuda.synchronize()
        ok.append(bits_eq(out, y))
        del g
        if a.bench and a.ranks != "default":  # (every layer's tables before the capture)
            last = [clone(R.call(op, ins, n, w)) for w in R.weights[: len(R.models)]]
            g, out = R.capture(op, ins, n, [R.weights[i % len(R.models)] for i in range(8)])
            for _ in range(3):
                g.replay()
            dist.barrier()
            rec["chain_us"] = round(times(replay_us(g, max(a.iters // 4, 20)))["p50_us"] / 8, 1)
            torch.cuda.synchronize()
            ok.append(bits_eq(out, last[7 % len(R.models)]))
            del g
    torch.cuda.synchronize()
    bits = [int(sum(v)) for v in zip(*gather(ok))]
    return dict(net=R.net, shared=R.shared, T=T, ranks=a.ranks, regime=reg, **rec, bits=bits), y


def verify(R: Run, T: int, y, routed) -> dict:
    """The outputs ``y`` of ``T`` rows against the references; ``routed``: the routed-only op's."""
    ins, rec, sh, same = R.inputs(T), {}, None, True
    if R.shared:
        r = torch.linspace(0, T - 1, min(T, REF_ROWS)).long().cuda()
        if R.two:
            rows, want = y[1][r].float(), R.experts[0](ins[3][r])
        else:
            sh = R.shared_rows(ins[0], R.weights[0])
            rows, want = sh[r].float(), R.experts[0](ins[0][r]).float()
        rec["shared_L2"] = max(v[0] for v in gather([(rows - want).norm() / want.norm()]))
        same = bits_eq(y[0], routed if sh is None else routed.add_(sh))
    rec["L2"] = R.routed_l2(y[0], [T] * WORLD, shared=sh)
    rec["same"] = int(sum(r[0] for r in gather([same])))
    ok = rec["L2"] <= L2_TOL and rec["same"] == WORLD and rec.get("shared_L2", 0) <= SH_TOL.get(R.shared, 0)
    return dict({k: round(v, 7) for k, v in rec.items()}, ok=ok)


# --- cases --------------------------------------------------------------------------------------------------------


def rows_of(R: Run, op, *ns) -> list:
    return [n for n in ns if n <= R.m_max]


def case_recreate(R, op) -> dict:
    """The op built, used and closed three times on communicators sized for one: the same memory, the same bits."""
    same, at, ref = [], [], {}
    for i in range(3):
        with R.make(weights=R.weights[0] if i % 2 else None) as o:
            at.append([o._decode.rail.wl, *(v for nd in o._nodes for v in (nd.mem.ptr, nd.state.mem.ptr))])
            for n in rows_of(R, o, 16, 100, 2100):
                y = clone(R.call(o, R.inputs(n), n))
                same.append(bits_eq(ref.setdefault(n, y), y))
                for _ in range(8):  # close() right behind them
                    R.call(o, R.inputs(n), n)
    return dict(bits=all(same), memory=all(a == at[0] for a in at))


def case_warmup(R, op) -> dict:
    """A new op, ``warmup`` of row counts and layers (both shared formats), then at once a graph of each with uneven rows:
    nothing compiles in a capture, and the replays give the eager calls' bits."""
    from mori.ops.mega_moe._vendor import tensor_shim

    ns, late, run = rows_of(R, op, 16, 200, 1024, 1100, 5000), [], tensor_shim._compile_and_run
    graphs = {}
    with R.make() as o:
        o.warmup(ns, expert_weights=R.weights)
        try:
            tensor_shim._compile_and_run = lambda exe, *a, **k: (late.append(exe), run(exe, *a, **k))[1]
            for j, w in enumerate(R.weights):
                for n in ns:
                    ins = R.inputs(uneven(n)[(R.rank + j) % WORLD], j)
                    graphs[j, n] = (*R.capture(o, ins, n, w, R.buffers(ins)), ins)
        finally:
            tensor_shim._compile_and_run = run
        for g, _, _ in [*graphs.values()] * 2:
            g.replay()
        torch.cuda.synchronize()
        bits = [bits_eq(R.call(o, ins, n, R.weights[j]), out) for (j, n), (_, out, ins) in graphs.items()]
        o.check()
        graphs.clear()
    return dict(compiled=not late, bits=all(bits))


def case_uneven(R, op) -> dict:
    """Uneven rows (zeros included) under one ``max_tokens``, into a caller's buffers; every layer in turn."""
    res = {}
    for n in rows_of(R, op, 100, 1024, 1536, 4096, *R.drawn):
        ts = uneven(n)
        ins = R.inputs(ts[R.rank], n)
        out = [v.fill_(float("nan")) for v in R.buffers(ins)]
        # (collective calls first, on every rank; then the verdicts)
        same = [R.call(op, ins, n, out=out)[0].data_ptr() == out[0].data_ptr()]
        same.append(bits_eq(clone(R.call(op, ins, n)), tuple(out)))
        for w in R.weights[1:]:
            R.call(op, ins, n, w)
        same.append(bits_eq(R.call(op, ins, n), tuple(out)))
        sh = None if not R.shared or R.two else R.shared_rows(ins[0], R.weights[0])
        res[str(n)] = R.routed_l2(out[0], ts, n, shared=sh) <= L2_TOL and all(same)
    return res


def case_routes(R, op) -> dict:
    """Every route on one rank's experts, dropped slots and rows, repeated ids aside."""
    res = {}
    for kind in ("hot", "minus1"):
        for n in rows_of(R, op, 32, 200, 1100):
            ins = R.inputs(n, 1, kind)
            y, sh = R.call(op, ins, n)[0].clone(), None
            if R.shared and not R.two:
                sh = R.shared_rows(ins[0], R.weights[0])
            res[f"{kind}{n}"] = R.routed_l2(y, [n] * WORLD, 1, kind, sh) <= L2_TOL
    return res


@contextlib.contextmanager
def early_words(R, node: int):
    """Regime D with the exchange's words of node ``node`` posted some 80 us ahead of their rows, what relaxed ordering
    may show the readers on the other node."""
    from mori.ops.mega_moe.internode import decode

    build = decode.build_exchange
    if R.rank // 8 == node:
        decode.build_exchange = functools.partial(build, fault=True)
    try:
        yield
    finally:
        decode.build_exchange = build


@contextlib.contextmanager
def slow_producers(R, op, n: int, node: int):
    """The node kernel of ``n`` rows with producers that come some 300 us late to the second column part, on node ``node``."""
    from flydsl.expr import rocdl
    from mori.ops.mega_moe._vendor.small_node import kernel

    d, send = op._decode, kernel._send_second_part

    def late(*args):
        for _ in range(96):
            rocdl.s_sleep(127)
        return send(*args)

    def rebuild(fn):
        kernel._send_second_part = fn
        torch.cuda.synchronize()
        kernel.build.cache_clear()
        d._fronts.clear()
        d.prepare(n)

    if R.rank // 8 == node:
        rebuild(late)
    try:
        yield
    finally:
        if R.rank // 8 == node:
            rebuild(send)


def filled(op) -> bool:
    """Whether every landed plane holds its fill again, as between any two calls: nothing of a call for a later one."""
    torch.cuda.synchronize()
    dist.barrier()
    ok = []
    for rail in filter(None, (op._decode.rail, op._prefill)):
        landed = (t[rail.M :] for t in (rail.xq, rail.xs, rail.rb))
        ok += [bool((t.view(torch.uint8) == 255).all()) for t in (*landed, rail.wtl)]
        ok.append(bool((rail.ids[rail.M :] == -2).all()))
    dist.barrier()
    return all(ok)


def case_order(R, op) -> dict:
    """A new op, calls of 1, 3 and 2 rows: the second row goes from one QP to the other. A node sees the words of the last
    call ahead of its rows; the row's routes are its own, not those it had in the call before."""
    ok = []
    if R.m_max < 3:
        return {}
    for node in range(2):
        with R.make(weights=R.weights[0]) as o:
            [R.call(o, R.inputs(n, n), n) for n in (1, 3)]
            ins = R.inputs(2, 7)
            with early_words(R, node):
                y = clone(R.call(o, ins, 2))
            ok.append(bits_eq(R.call(o, ins, 2), y))
    return dict(bits=all(ok))


def case_late(R, op) -> dict:
    """Regime D, words ahead of their rows (:func:`early_words`): the same bits. And a call right behind one without a
    route, which a node with :func:`slow_producers` could return before they are through."""
    before, ok, behind = op.stats()["late_d"][1], [], []
    for n in rows_of(R, op, 1, 16, 100, 200, 400):
        ins = [R.inputs(n, i) for i in range(3)]
        ref = [clone(R.call(op, v, n)) for v in ins]
        for node in range(2):
            with early_words(R, node):
                ok += [bits_eq(clone(R.call(op, v, n)), r) for v, r in zip(ins, ref)]
    n = min(64, R.m_max)
    ins = R.inputs(n)
    ref, none = clone(R.call(op, ins, n)), (*ins[:2], torch.full_like(ins[2], -1), *ins[3:])
    for node in range(2):
        with slow_producers(R, op, n, node):
            for _ in range(3):
                R.call(op, none, n)
                behind.append(bits_eq(clone(R.call(op, ins, n)), ref))
    counted = sum(r[0] for r in gather([op.stats()["late_d"][1] - before]))
    return dict(bits=all(ok), behind=all(behind), counted=counted > 0, landed=landed(op))


def case_graphs(R, op) -> dict:
    """A graph a row count, replayed in changing orders with new inputs: the eager calls' bits."""
    ns = rows_of(R, op, 16, 48, 64, 200, 700, 1500, 3000)
    ins = {n: [t.clone() for t in R.inputs(n)] for n in ns}
    [R.call(op, ins[n], n) for n in ns]
    graphs = {n: R.capture(op, ins[n], n, out=R.buffers(ins[n])) for n in ns}
    ok = True
    for i in range(1, 4):
        new = {n: R.inputs(n, i) for n in ns}
        ref = {n: clone(R.call(op, new[n], n)) for n in ns}
        for n in ns:
            [b.copy_(t) for b, t in zip(ins[n], new[n])]
        for n in (ns[i:] + ns[:i])[:: 1 if i % 2 else -1]:
            graphs[n][0].replay()
        torch.cuda.synchronize()
        ok = ok and all(bits_eq(ref[n], graphs[n][1]) for n in ns)
    return dict(bits=ok)


def case_plans(R, op) -> dict:
    """Regime P: other steps of the same rows give the same bits."""
    ok = True
    for n in [n for n in rows_of(R, op, 1500, 3000) if op.regime_of(n) == "P"]:
        ins, a = R.inputs(n), n // 192 * 64
        y = clone(R.call(op, ins, n))
        head = (("w", 32),) if op.shared2 else (("s", n),) if op.shared_inter else ()
        for steps in ((("r", n), ("o", n)), (("o", a), ("r", n - a), ("r", a), ("o", n - a))):
            op._plans = {n: head + steps}
            ok = bits_eq(R.call(op, ins, n), y) and ok
        op._plans = {}
    return dict(bits=ok)


def spread(R, lo: int, hi: int, every: int):
    """The first layer with every ``every``-th output column scaled by 2^[lo, hi]: exponents apart inside the packed
    groups."""
    from mori.ops.mega_moe import preshuffle_weights

    m = R.models[0]
    H = W.NET["hidden"]
    e = torch.randint(lo, hi + 1, (H, 1), generator=torch.Generator().manual_seed(9)) * (torch.arange(H)[:, None] % every == 0)
    q1, q2 = ([W.mx_fp4(w.float() * (torch.exp2(e.float()).cuda() if i else 1.0)) for w in v] for i, v in enumerate((m.w1, m.w2)))
    w = preshuffle_weights(torch.stack([q[0] for q in q1]), torch.cat([q[1] for q in q1]), torch.stack([q[0] for q in q2]),
                           torch.cat([q[1] for q in q2]))
    return w._replace(shared=R.weights[0].shared)


def from_rail_peer(t):
    """The rail peer's tensor of this shape."""
    out, peer = torch.empty(t.shape, dtype=t.dtype), (dist.get_rank() + WORLD // 2) % WORLD
    req = dist.isend(t.cpu().contiguous().view(torch.uint8), peer)
    dist.recv(out.view(torch.uint8), peer)
    req.wait()
    return out.cuda()


def case_wires(R, op) -> dict:
    """The large calls' wire is exact: an output row is bf16(this node's sum + the sum in the rail peer's window) (+ its
    shared row), eager and in a graph: random rows, uneven ones, huge, tiny, zero, denormal, inf and nan rows, wide
    exponent spreads, routes on one node alone, none, some rows without."""
    res, E, rail, own = {}, W.NET["experts"], op._prefill, []
    if rail is None:  # every call is D
        return res
    add = rail.add
    rail.add = lambda j, a, m, y, base, shared=None: (own.append((a, base[a : a + m].clone())), add(j, a, m, y, base, shared))
    try:
        for n in [n for n in rows_of(R, op, 2048, 5000, 8192) if op.regime_of(n) != "D"]:
            x, wts, ids, *sx = R.inputs(n)
            e = torch.randint(-60, 61, (n, 1), generator=torch.Generator("cuda").manual_seed(R.rank), device="cuda")
            v = x.float() * torch.exp2(e)
            v[::7] = 0
            v[1::7] *= 2.0**-130
            v[2::14, 5], v[3::14, 9], v[4::14, 3] = float("inf"), float("nan"), -float("inf")
            v[5::7, 100] *= 2.0**30
            near, some = ids % (E // 2) + R.rank // 8 * (E // 2), torch.arange(n, device="cuda")[:, None] % 3 == 0
            cases = [(R.inputs(n), None), (R.inputs(uneven(n)[R.rank]), None), ((v.bfloat16(), wts, ids, *sx), None),
                     ((x, wts, ids, *sx), spread(R, -20, 20, 1)), ((x, wts, ids, *sx), spread(R, 9, 14, 160))]
            routes = near, (near + E // 2) % E, ids * 0 - 1, torch.where(some, near, ids)
            cases += [((x, wts, i.contiguous(), *sx), None) for i in routes]
            ok, ys = True, []
            for ins, w in cases:
                own.clear()
                ys.append(clone(R.call(op, ins, n, w)))
                # row i of a part came as row pos[i] of its chunk (-1: not at all)
                at = torch.cat([a + torch.arange(len(v), device="cuda") // -(-len(v) // 8) * -(-len(v) // 8) for a, v in own])
                pos, back = rail.pos[:n], from_rail_peer(rail.rb[:n]).float()
                back = torch.where(pos[:, None] < 0, 0.0, back[at + pos.clamp_min(0)])
                want, t = (torch.cat([v for _, v in own]).float() + back).bfloat16(), len(ins[0])
                if op.shared_inter:
                    want[:t] = (want[:t].float() + op._shp[:t].float()).bfloat16()
                got, want = ys[-1][0].view(torch.int16), want[:t]
                ok = ok and bool(((got == want.view(torch.int16)) | (want.isnan() & ys[-1][0].isnan())).all())
            buf = [t.clone() for t in cases[0][0]]
            g, out = R.capture(op, buf, n)
            for i, ((ins, w), y) in enumerate(zip(cases, ys)):
                if w is None and i != 1:  # (1: uneven rows)
                    [b.copy_(t) for b, t in zip(buf, ins)]
                    g.replay()
                    ok = bits_eq(out, y) and ok
            torch.cuda.synchronize()
            res[str(n)] = ok
    finally:
        rail.add = add
    return res


def landed(op) -> bool:
    try:
        op.check()
    except RuntimeError:
        return False
    return True


def case_lost(R, op) -> dict:
    """Data that never lands: the readers of D's return and of P's exchange, run again on rows nobody sent, give up,
    ``stats()`` counts them and ``check()`` raises. The op is of no use after."""
    from mori.ops.mega_moe.internode import decode, prefill, rail

    start, calls, res, builds = decode.start, [], {}, (decode.build_return, prefill.build_land)
    lost = lambda key, i: op.stats()[key][i]  # noqa: E731
    before = lost("lost_d", 0), lost("lost_op", 1)
    try:
        rail.LAND_SPIN = prefill.LAND_SPIN = 4
        [b.cache_clear() for b in builds]
        decode.start = lambda *a: (calls.append(a), start(*a))
        n = min(16, R.m_max)
        R.call(op, R.inputs(n), n)
        start(*calls[-1])  # the return leg: its words are there, its rows read and reset
        res["return"] = lost("lost_d", 0) > before[0] and not landed(op)
        if op._prefill is not None:
            op._prefill.land(0, 0, 64, 64)
            res["exchange"] = lost("lost_op", 1) > before[1] and not landed(op)
    finally:
        rail.LAND_SPIN = prefill.LAND_SPIN = 1 << 16
        decode.start = start
        [b.cache_clear() for b in builds]
    return res


def case_refusals(R, op) -> dict:
    """Calls outside the contract raise before anything runs."""
    ins, res = R.inputs(2), {}
    calls = dict(max_tokens=lambda: R.call(op, ins, R.m_max + 1), tokens=lambda: R.call(op, ins, 1))
    if R.two:
        calls.update(no_shared_x=lambda: op(*ins[:3], max_tokens=2, expert_weights=R.weights[0]),
                     shared_rows=lambda: op(*ins[:3], shared_x=ins[3][:1], max_tokens=2, expert_weights=R.weights[0]))
    for name, fn in calls.items():
        try:
            fn()
            res[name] = False
        except ValueError:
            res[name] = True
    return res


#: in order: ``case_lost`` last
CASES = (
    case_recreate, case_warmup, case_order, case_uneven, case_routes, case_late, case_graphs, case_plans, case_wires, case_refusals,
    case_lost,
)


def stress(R: Run, op, calls: int, seed: int) -> dict:
    """``calls`` graph replays, each of a random row count with one of 4 inputs, every output compared with its eager
    call's."""
    ns = sorted({*rows_of(R, op, 1, 5, 33, 60, 100, 150, 200, 256, 400, 700, 900, 1100, 1500, 2100, 3000, 6000, 8192), *R.drawn})
    ins = {(n, i): [t.clone() for t in R.inputs(n, i)] for n in ns for i in range(4)}
    ref = {k: clone(R.call(op, v, k[0])) for k, v in ins.items()}
    buf = {n: [t.clone() for t in ins[n, 0]] for n in ns}
    graphs = {n: R.capture(op, buf[n], n, out=R.buffers(buf[n])) for n in ns}
    wrong, keys = torch.zeros(len(ins), dtype=torch.int64, device="cuda"), sorted(ins)
    order = torch.randint(0, len(keys), (calls,), generator=torch.Generator().manual_seed(7 + seed)).tolist()
    for c, k in enumerate(order):
        n = keys[k][0]
        [b.copy_(t) for b, t in zip(buf[n], ins[keys[k]])]
        graphs[n][0].replay()
        wrong[k] += sum((a.view(torch.int16) != b.view(torch.int16)).any(1).sum() for a, b in zip(graphs[n][1], ref[keys[k]]))
        if c % 64 == 63:
            torch.cuda.synchronize()
    rows = int(sum(r[0] for r in gather([wrong.sum()])))
    return dict(calls=calls, wrong_rows=rows, ok=not rows)


# --- host-side checks ---------------------------------------------------------------------------------------------


def test_regimes_and_plans():
    from mori.ops.mega_moe import tuning
    from mori.ops.mega_moe.internode import op as I

    ends = {"flash": (1536, 0, 0), "v4_pro": (1024, 0, 0), "m3": (1024, 0, 0), "k3": (512, 1536, 2048)}
    for net, (d, *o) in ends.items():
        for sh in (0, 1):
            assert [I.regime_of(net, n, sh) for n in (d, d + 1, max(d, o[sh]) + 1)] == ["D", "O" if o[sh] else "P", "P"], net
    for net, v in I.NETWORKS.items():
        for n in (max(ends[net]) + 1, 2048 + (net == "k3"), 2304, 4096, 5000, 12000, I.P_MAX):
            for sh in (False, True):
                steps = I.pipe_plan(net, n, sh)
                rows = {k: sum(r for q, r in steps if q == k) for k in "ros"}
                assert rows == {"r": n, "o": n, "s": n * (sh and net not in I.SHARED2)}, (net, n, steps)
                assert min(r for _, r in steps) > 0 and sum(k == "r" for k, _ in steps) <= 4, (net, n, steps)
        lay = tuning.Layout(8, v["experts"] // 16, v["hidden"], v["inter"], v["topk"])
        assert tuning.tuning(lay, True) != tuning.Tuning()
    assert I._sizes("flash", 16384) == (1536, (4096, 8192), 0)
    assert I._sizes("k3", 8192) == (512, (4096, 0), 2048) and I._sizes("k3", 8192, False) == (512, (4096, 0), 1536)
    assert I._sizes("v4_pro", 1024) == (1024, (0, 0), 0)


def test_constructor_refusals():
    import pytest
    from mori.ops.mega_moe import MegaMoeInternodeOp

    flash = dict(experts=384, topk=6, hidden=5120, inter=2304, m_max=1024, swiglu_limit=10.0)
    k3 = dict(experts=896, topk=16, hidden=3584, inter=3072, m_max=64, act="situv2", situ_beta=4.0, situ_linear_beta=25.0)
    bad = (dict(flash, experts=256), dict(flash, shared_inter=1152), dict(flash, act="swigluoai"), dict(flash, swiglu_limit=7.0),
           dict(flash, m_max=16385), dict(flash, m_max=0), dict(flash, shared_inter=2304, shared_hidden=5120),
           dict(k3, shared_inter=3072), dict(k3, shared_inter=6144))
    for kw in bad:
        with pytest.raises(ValueError):
            MegaMoeInternodeOp(None, None, **kw)


def test_closed_and_parts():
    import pytest
    from mori.ops.mega_moe import MegaMoeInternodeOp
    from mori.ops.mega_moe.internode.prefill import Prefill

    op = object.__new__(MegaMoeInternodeOp)
    op._closed = True
    for call in (op.stats, op.check, op.self_test):
        with pytest.raises(RuntimeError, match="closed"):
            call()
    with pytest.raises(ValueError, match="parts"):  # before anything is launched
        object.__new__(Prefill).scan([64] * 5, None)


# --- the 16-rank run ----------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--net", choices=("flash", "v4_pro", "m3", "k3"), default="flash")
    ap.add_argument("--shared", choices=("", "fp8", "fp4", "bf16"), default="", help="the shared expert's weights (k3: bf16)")
    ap.add_argument("--t", default=T_LIST)
    ap.add_argument("--m-max", type=int, default=16384)
    ap.add_argument("--ranks", choices=("full", "uneven", "default"), default="full")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--iters", type=int, default=0, help="timed replays (0: 30, --bench: 200)")
    ap.add_argument("--stress", type=int, default=0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", default="all", help="names, or all; none with --bench or --stress")
    a = ap.parse_args(argv)
    a.iters = a.iters or (200 if a.bench else 30)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    if dist.get_world_size() != WORLD:
        raise SystemExit("needs 2 nodes x 8 ranks")
    R = Run(a.net, a.shared, a.m_max, layers=4 if a.bench else 1, drawn=draw(a.draw, a.seed, a.m_max))
    ts, bad, chain = sorted({*(t for t in map(int, a.t.split(",")) if t <= a.m_max), *R.drawn}), [], {}

    def emit(kind, rec):
        bad.extend([] if rec.get("ok", True) else [f"{kind} {rec.get('case') or rec.get('T')}"])
        if R.rank == 0:
            print(f"{kind} " + json.dumps(rec), flush=True)

    verified, routed = not a.bench and a.ranks == "full" and not a.stress, {}
    if verified and a.shared:
        with R.make(shared=False) as op:
            routed = {T: R.call(op, R.inputs(T), T)[0].clone() for T in ts}
    names = a.cases.split(",") if a.cases != "all" else [c.__name__[5:] for c in CASES]
    names = [] if a.bench or a.stress or a.ranks != "full" else names
    op = None
    for case in [c for c in CASES if c.__name__[5:] in names]:
        if case not in (case_recreate, case_warmup, case_order) and op is None:
            op = R.make(weights=R.weights[0])
            op.self_test()
            emit("INFO", dict(net=a.net, m_max=a.m_max, vmm_mib=R.vmm, node_m_max=op.node_m_max))
            for T in ts:
                rec, y = point(R, op, T, a)
                rec.update(verify(R, T, y, routed.get(T)), bits_ok=rec["bits"] == [WORLD] * len(rec["bits"]))
                rec["ok"] = rec["ok"] and rec.pop("bits_ok")
                emit("RESULT", rec)
        res = case(R, op)
        if op is not None and case is not case_lost:
            res["filled"] = filled(op)
        res = {k: int(v) for k, v in zip(res, map(sum, zip(*gather(res.values()))))} if res else {}
        emit("CASE", dict(net=a.net, shared=a.shared, case=case.__name__[5:], **res, ok=all(v == WORLD for v in res.values())))
    if not names:
        op = R.make(weights=R.weights[0])
        for _ in range(3 if a.bench else 1):
            for T in () if a.stress else ts:
                rec, _ = point(R, op, T, a)
                emit("RESULT", dict(rec, ok=rec["bits"] == [WORLD] * len(rec["bits"])))
                chain.setdefault(T, []).append(rec.get("chain_us"))
        if a.stress:
            emit("CASE", dict(net=a.net, shared=a.shared, case="stress", **stress(R, op, a.stress, a.seed)))
        if a.bench and a.ranks == "full" and R.rank == 0:
            for T, v in chain.items():
                W.record_layer(a.net, a.shared, "2 x 8", T, statistics.median(v))
    if op is not None:
        op.close()
    for c in reversed(R.comms):
        c.destroy()
    if R.rank == 0:
        print(f"CHECK {a.net} {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
