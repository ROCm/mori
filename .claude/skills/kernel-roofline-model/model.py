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
"""Kernel roofline model (AMD Instinct GPUs) as a loop nest: a tree of nodes, loops on nodes, dependency edges between
siblings. Every question is answered the same way: change the structure, re-schedule, compare.

  RES    P_r(a) = min(a * p_unit, P_sat)                                   (R: arch/<gfx>.py, measured)
  LEAF   T = max_r W_r / P_r(a) / eta + waves * alpha,  or t (measured, same config)
  LOOP   n items complete in waves of `par` (1 = continuously), one wave after another; a wave's time is
         its share of T by items, or a full wave if items are atomic on their unit (`whole`: tiles on workers)
  EDGE   dst wave i waits for src wave map(i) ("all": the last; "same": the matching one; "prev": i - 1, loop-
         carried; f: any) + handoff. Scheduled per wave, so loop-carried edges may close a cycle between nodes
  SCHED  each composite schedules its children's waves; T = max(critical path, max_r load_r)
  COUPLE pair (a, b) sharing CUs: while they overlap, every wave but the first is k times slower (steady state)
  TILE   t = n_rt L_rt + bytes_hbm n_conc / P_hbm + n_lds t_lds + q;  dT = rounds (t_after - t_before)
Two nodes, `same` map, c waves -> T = M (1 - 1/c) + S / c (PIPE); "all" maps -> sum (serial).
"""

import copy
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass, field


@dataclass
class Resource:
    """P(a) = min(a * p_unit, P_sat). p_unit: what one unit (CU, queue, link) drives; P_sat: physical ceiling of
    the whole resource; units: what the machine (or the transport as built) has. None = not measured.
    """

    name: str
    P_sat: float | None = None
    p_unit: float | None = None
    units: float | None = None
    src: str = ""
    kind: str = (
        "physical"  # "physical" (HBM, xGMI, MFMA) or "transport" (SDMA queue, LSA)
    )

    def rate(self, a=None):
        a = self.units if a is None else a
        caps = [
            x
            for x in (
                self.P_sat,
                None if self.p_unit is None or a is None else a * self.p_unit,
            )
            if x is not None
        ]
        return min(caps) if caps else None


@dataclass
class Loop:
    n: float  # items: tiles, chunks, steps
    par: int = 1  # items that complete together (1 = continuously)
    whole: bool = False  # an item is atomic on its unit (a tile on a worker): a partial
    # last wave still takes a full wave; T = time of n / par waves


@dataclass
class Edge:
    src: str
    dst: str
    map: object = "all"  # "all" | "same" | "prev" (wave i waits src wave i - 1: a
    # loop-carried edge) | f(dst wave) -> src item needed (-1: none)
    t: float = 0.0  # handoff once, when the src's last wave is needed (tail kernel)
    t_item: float = 0.0  # handoff per dst wave (per-chunk sync)
    hbm: float = 0.0  # intermediate bytes through HBM across the edge (once)
    skew: float = 0.0  # all-ranks dependency: rank skew per dst wave (measured spread)


@dataclass
class Node:
    name: str
    work: dict = field(
        default_factory=dict
    )  # leaf, total over all items: resource -> amount
    alloc: dict = field(default_factory=dict)  # resource -> units held (missing = all)
    eta: float = 1.0
    alpha: float = 0.0  # us per wave (per message, per launch)
    t: float | None = None  # measured total, same config
    loop: Loop | None = None
    children: list = field(default_factory=list)  # composite: scheduled by `edges`
    edges: list = field(default_factory=list)
    couple: dict = field(
        default_factory=dict
    )  # {(a, b): (k_a, k_b)} slowdowns while a and b overlap
    body: dict = field(
        default_factory=dict
    )  # in-node breakdown for display: region -> us per call
    split: bool = True  # a rewrite may chunk it (False: a per-call fixed cost)
    lat: float = 0.0  # of t, us of LEADING async latency an earlier issue hides (hoist)
    lat_inner: float = (
        0.0  # of t, us of latency inside its own loop (per step): only a deeper
    )
    # prefetch inside the node hides it
    waves_shared: bool = (
        False  # composite whose children run on the SAME waves: they never
    )
    # overlap; a hoist or a deeper prefetch hides only `lat`
    cu: bool = True  # runs on CUs (False: copy engine); only CU users couple
    unknown: str = ""  # ledger/unknowns.jsonl id of what its ceiling lacks
    # capacity (space, not rate): caps on a composite are the limits its subtree runs under (per shape); use = what
    # this node occupies; over = the measured cost (us, of t) of an overflow (registers spilled, occupancy lost)
    caps: dict = field(default_factory=dict)
    use: dict = field(default_factory=dict)
    over: dict = field(default_factory=dict)
    # prices = single-removal probes: {probe: {"us": saved (of t), "over": {capacity: change}}} - marginal, never
    # summed; a probe that also changes an overflow is confounded and prices nothing
    prices: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------- time
def waves(n):
    return math.ceil(n.loop.n / n.loop.par - 1e-9) if n.loop else 1


def leaf_time(n, R, ideal=False):
    """LEAF, us. ideal: eta 1, alpha 0, no t (its own roofline). None if a ceiling is unmeasured."""
    if n.t is not None and not ideal:
        return n.t
    ts = []
    for r, W in n.work.items():
        P = R[r].rate(n.alloc.get(r))
        if P is None:
            return None
        ts.append(W / P * 1e6)
    t = max(ts, default=0.0)
    return t if ideal else t / n.eta + waves(n) * n.alpha


def node_time(n, R):
    if n.children:
        s = schedule(n, R)
        return None if s is None else s["T"]
    return leaf_time(n, R)


def load(n, R):
    """us each resource is busy at its full ceiling over the subtree; None = ceiling not measured."""
    out = {}
    for x in leaves(n):
        for r, W in x.work.items():
            v = None if R[r].rate() is None else W / R[r].rate() * 1e6
            out[r] = None if v is None or out.get(r, 0) is None else out.get(r, 0) + v
    return out


def _wave_times(n, T, nw):
    """Durations of nw waves: share of the time by items (the last wave may be partial; U10)."""
    if n.loop and nw == waves(n):
        full, par = int(n.loop.n // n.loop.par), n.loop.par
        items = [par] * full + (
            [n.loop.n - full * par] if n.loop.n > full * par + 1e-9 else []
        )
    else:
        items = [1.0] * nw  # no loop: split evenly (a 'same' edge asks for nw parts)
    A = (
        waves(n) * n.alpha if n.t is None and not n.children else 0.0
    )  # alpha is in T only for a roofline leaf
    if n.loop and n.loop.whole and nw == waves(n):
        return [(T - A) * n.loop.par / n.loop.n + A / nw] * nw
    tot = sum(items)
    return [(T - A) * i / tot + A / nw for i in items]


def _overlaps(xs, ys):
    """Do two lists of (start, end) intervals, each sorted by start, overlap anywhere? Two pointers."""
    i = j = 0
    while i < len(xs) and j < len(ys):
        if xs[i][0] < ys[j][1] and ys[j][0] < xs[i][1]:
            return True
        if xs[i][1] <= ys[j][1]:
            i += 1
        else:
            j += 1
    return False


def _spans(tasks):
    out = {}
    for t in tasks:
        out.setdefault(t["node"], []).append((t["start"], t["end"]))
    return {k: sorted(v) for k, v in out.items()}


def schedule(P, R):
    """Schedule P's children wave by wave. Returns T, the tasks (node, wave, start, end, why), the critical path
    and the per-name exposed time on it (handoffs as 'a->b', a resource floor as 'r (floor)').
    """
    kids = {c.name: c for c in P.children}
    T = {k: node_time(c, R) for k, c in kids.items()}
    if any(v is None for v in T.values()):
        return None
    ins = {k: [e for e in P.edges if e.dst == k] for k in kids}
    nw = {k: waves(c) for k, c in kids.items()}
    for e in P.edges:  # a node without a loop splits to match a 'same' consumer
        if e.map == "same" and kids[e.src].loop is None:
            nw[e.src] = max(nw[e.src], nw[e.dst])

    def need(e, i):  # src wave that dst wave i waits for (-1: none)
        if e.map == "all":
            return nw[e.src] - 1
        if e.map == "same":
            return min(
                nw[e.src] - 1, math.ceil((i + 1) * nw[e.src] / nw[e.dst] - 1e-9) - 1
            )
        if e.map == "prev":  # loop-carried: wave i waits for src wave i - 1
            return min(nw[e.src] - 1, i - 1)
        x = e.map(i)
        return (
            -1
            if x < 0
            else min(
                nw[e.src] - 1,
                int(x // (kids[e.src].loop.par if kids[e.src].loop else 1)),
            )
        )

    kmul = {k: 1.0 for k in kids}
    for _ in range(3):  # couple: re-schedule with the slowdowns of overlapping pairs
        d = {k: _wave_times(kids[k], T[k], nw[k]) for k in kids}
        d = {
            k: [x * (kmul[k] if i else 1.0) for i, x in enumerate(v)]
            for k, v in d.items()
        }
        end, tasks, moved = {k: [] for k in kids}, [], True
        while moved:  # wave-level worklist: loop-carried edges are fine, cycles are not
            moved = False
            for k in kids:
                while len(end[k]) < nw[k]:
                    i, start, why, ready = len(end[k]), 0.0, None, True
                    for e in ins[k]:
                        j = need(e, i)
                        if j < 0:
                            continue
                        if len(end[e.src]) <= j:
                            ready = False
                            break
                        last = j == nw[e.src] - 1
                        cost = (
                            e.t_item
                            + e.skew
                            + (
                                (
                                    e.t
                                    + (e.hbm / R["hbm"].rate() * 1e6 if e.hbm else 0.0)
                                )
                                if last
                                else 0.0
                            )
                        )
                        if end[e.src][j] + cost > start:
                            start, why = end[e.src][j] + cost, ("edge", e.src, j, cost)
                    if not ready:
                        break
                    if i and end[k][i - 1] >= start:
                        start, why = end[k][i - 1], ("prev", k, i - 1, 0.0)
                    end[k].append(start + d[k][i])
                    tasks.append(
                        dict(node=k, wave=i, start=start, end=start + d[k][i], why=why)
                    )
                    moved = True
        if any(len(end[k]) < nw[k] for k in kids):
            raise ValueError(f"{P.name}: dependency cycle at the wave level")
        new, sp = {k: 1.0 for k in kids}, _spans(tasks)
        for (a, b), (ka, kb) in P.couple.items():
            if _overlaps(sp.get(a, []), sp.get(b, [])):
                new[a], new[b] = max(new[a], ka), max(new[b], kb)
        if new == kmul:
            break
        kmul = new
    span = max((t["end"] for t in tasks), default=0.0)
    exposed, path = {k: 0.0 for k in kids}, []
    cur = max(tasks, key=lambda t: t["end"]) if tasks else None
    byk = {(t["node"], t["wave"]): t for t in tasks}
    while cur:
        path.append(cur)
        exposed[cur["node"]] += cur["end"] - cur["start"]
        w = cur["why"]
        if w is None:
            break
        if w[3]:
            exposed[f"{w[1]}->{cur['node']}"] = (
                exposed.get(f"{w[1]}->{cur['node']}", 0.0) + w[3]
            )
        cur = byk[(w[1], w[2])]
    L = load(P, R)
    floor = max(((v, r) for r, v in L.items() if v), default=(0.0, None))
    if floor[0] > span:
        exposed[f"{floor[1]} (floor)"] = floor[0] - span
    busy = {
        k: sum(t["end"] - t["start"] for t in tasks if t["node"] == k) for k in kids
    }
    return dict(
        T=max(span, floor[0]),
        tasks=tasks,
        path=path,
        exposed=exposed,
        T_node=busy,
        k=kmul,
    )


def op(root, R, T_fix=0.0):
    t = node_time(root, R)
    return None if t is None else T_fix + t


def bound(root, R):
    """BOUND: multi-resource roofline over the whole tree; resources with no measured ceiling are listed."""
    L = load(root, R)
    known = {r: v for r, v in L.items() if v is not None}
    by = max(known, key=known.get) if known else None
    return dict(
        T=known.get(by, 0.0),
        by=by,
        load=known,
        unmeasured=[r for r, v in L.items() if v is None],
    )


def breakdown(root, R, T_fix=0.0, depth=0):
    """The tree: a row per node (depth, name, T, exposed on the critical path, hidden = T - exposed), handoffs and
    a resource floor as their own rows, body regions under their node, then T_fix. `exposed` at depth 0 sums to op().
    """
    s, rows = schedule(root, R), []
    for name, e in s["exposed"].items():
        if name in s["T_node"]:
            n = next(c for c in root.children if c.name == name)
            rows.append(
                dict(
                    depth=depth,
                    name=name,
                    T=s["T_node"][name],
                    exposed=e,
                    hidden=s["T_node"][name] - e,
                )
            )
            if n.children:
                rows += breakdown(n, R, depth=depth + 1)
            for reg, us in n.body.items():
                rows.append(
                    dict(depth=depth + 1, name=reg, T=us, exposed=None, hidden=None)
                )
        else:
            rows.append(dict(depth=depth, name=name, T=e, exposed=e, hidden=0.0))
    if depth == 0:
        rows.append(dict(depth=0, name="T_fix", T=T_fix, exposed=T_fix, hidden=0.0))
    return rows


# --------------------------------------------------------------------------------------- structure edits
def find(root, name):
    if root.name == name:
        return root
    for c in root.children:
        x = find(c, name)
        if x:
            return x
    return None


def parent_of(root, name):
    for c in root.children:
        if c.name == name:
            return root
        x = parent_of(c, name)
        if x:
            return x
    return None


def edit(root, changes):
    """Copy of the tree with node fields replaced: changes = {name: {field: value}}."""
    new = copy.deepcopy(root)
    for name, kw in changes.items():
        n = find(new, name)
        for f, v in kw.items():
            setattr(n, f, v)
    return new


def pipeline(root, src, dst, c):
    """Rewrite: dst stops waiting for all of src and runs chunk by chunk (map 'same', c chunks); the chain of
    'all' edges below dst follows, down to a node that cannot split."""
    new = copy.deepcopy(root)
    P = parent_of(new, dst)
    e = next(x for x in P.edges if x.src == src and x.dst == dst)
    while True:
        n = find(P, e.dst)
        if not n.split or n.children:
            break
        e.map = "same"
        if n.loop is None:
            n.loop = Loop(c)
        nxt = [x for x in P.edges if x.src == n.name and x.map == "all"]
        if len(nxt) != 1:
            break
        e = nxt[0]
    return new


def hoist(root, src, dst, levels=1):
    """Rewrite (software pipelining across iterations): the loop-carried edge src -prev-> dst moves `levels` steps
    up src's chain of 'same' predecessors, so iteration i + 1 of dst starts while src(i) still runs.
    In a `waves_shared` composite the phases cannot run at once: dst is issued earlier instead, which hides its
    `lat` (up to the time of the steps it moves over); the chain stays serial."""
    new = copy.deepcopy(root)
    P = parent_of(new, dst)
    e = next(x for x in P.edges if x.src == src and x.dst == dst and x.map == "prev")
    if P.waves_shared:
        over, cur = 0.0, e.src
        for _ in range(levels):
            over += node_time(find(P, cur), None) if find(P, cur).t is not None else 0.0
            up = [x for x in P.edges if x.dst == cur and x.map == "same"]
            if not up or up[0].src == dst:
                return None
            cur = up[0].src
        budget, k, total = (
            over,
            dst,
            0.0,
        )  # dst, then its 'same' successors, until the chain wraps
        while k and k != e.src and budget > 0:
            d = find(P, k)
            h = min(d.lat, budget)
            d.t, d.lat, budget, total = d.t - h, d.lat - h, budget - h, total + h
            nxt = [x.dst for x in P.edges if x.src == k and x.map == "same"]
            k = nxt[0] if nxt else None
        return new if total > 0 else None
    for _ in range(levels):
        up = [x for x in P.edges if x.dst == e.src and x.map == "same"]
        if not up or up[0].src == dst:
            return None
        e.src = up[0].src
    return new


def fuse(root, a, b):
    """Rewrite: leaves a -> b become one leaf (one kernel): the handoff on the edge goes, the work adds up."""
    new = copy.deepcopy(root)
    P = parent_of(new, a)
    na, nb = find(P, a), find(P, b)
    m = Node(
        f"{a}+{b}",
        {r: na.work.get(r, 0) + nb.work.get(r, 0) for r in {**na.work, **nb.work}},
        t=None if na.t is None or nb.t is None else na.t + nb.t,
        alpha=max(na.alpha, nb.alpha),
        split=na.split and nb.split,
    )
    P.children = [m if c.name == a else c for c in P.children if c.name != b]
    P.edges = [
        Edge(
            **{
                **vars(x),
                "src": m.name if x.src in (a, b) else x.src,
                "dst": m.name if x.dst in (a, b) else x.dst,
            }
        )
        for x in P.edges
        if not (x.src == a and x.dst == b)
    ]
    return new


def evaluate(root, R, changes, noise=0.0, on=None):
    """Gain range (us, negative = faster) of node-time changes {name: (lo, hi)}, by re-scheduling at every corner.
    A clear gain or loss needs the whole range beyond `noise` on one side of zero.
    """
    base = op(root, R)
    T = {k: node_time(find(root, k), R) for k in changes}
    g = [
        op(edit(root, {k: dict(t=T[k] + d) for k, d in zip(changes, ends)}), R) - base
        for ends in itertools.product(*changes.values())
    ]
    lo, hi = min(g), max(g)
    verdict = f"TOO CLOSE: measure {on or 'the change'} first"
    if hi < -noise:
        verdict = "clear gain"
    elif lo > noise:
        verdict = "clear loss"
    return dict(gain=(lo, hi), verdict=verdict)


# ------------------------------------------------------------------------------------------- directions
def leaves(n):
    return [n] if not n.children else [x for c in n.children for x in leaves(c)]


def sensitivity(root, R, name, d=1.0):
    """dT_op / dT_node by re-scheduling (D1 generalised: 1 on the critical path, 1/c behind a pipeline, 0 hidden)."""
    t = node_time(find(root, name), R)
    return (op(edit(root, {name: dict(t=t + d)}), R) - op(root, R)) / d


def _k_star(new, R, T_ref, where=None):
    """Gain of a rewritten tree at k = 1, and the break-even slowdown k* of its most exposed CU node among those
    that now overlap another CU node (coupled with each of them). k* None: loses at k = 1, or no CU overlap.
    """
    g1 = op(new, R) - T_ref
    P = find(new, where) if where else new
    s = schedule(P, R)
    cus = {c.name for c in P.children if c.cu and not c.children}
    sp, ov = _spans(s["tasks"]), {}
    for a, b in itertools.permutations(cus & set(sp), 2):
        if _overlaps(sp[a], sp[b]):
            ov.setdefault(a, set()).add(b)
    crit = max(ov, key=lambda k: s["exposed"].get(k, 0.0), default=None)
    if g1 >= 0 or crit is None:
        return g1, None, crit

    def t(k):
        return op(
            edit(new, {P.name: dict(couple={(crit, o): (k, 1.0) for o in ov[crit]})}), R
        )

    lo, hi = 1.0, 4.0
    for _ in range(24):  # k* to 2e-7
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t(mid) < T_ref else (lo, mid)
    return g1, (lo + hi) / 2, crit


def _composites(n):
    return ([n] if n.children else []) + [x for c in n.children for x in _composites(c)]


def caps_of(root, name):
    """The capacity limits a node runs under: the nearest ancestor's (or its own) caps."""
    n, P = find(root, name), parent_of(root, name)
    return n.caps or (caps_of(root, P.name) if P else {})


def _capacity_levers(root, R, n, base):
    """Overflow costs (remove one), single-removal prices (each alone; confounded ones flagged), full capacities."""
    out = []
    for c, us in n.over.items():
        out.append(
            dict(
                lever=f"remove the {c} overflow in {n.name}",
                weight=1.0,
                gain=op(edit(root, {n.name: dict(t=n.t - us)}), R) - base,
                cond=f"overflow cost priced: {us:.1f} us",
            )
        )
    for probe, pr in n.prices.items():
        mixed = {c: d for c, d in pr.get("over", {}).items() if d}
        if mixed:
            out.append(
                dict(
                    lever=f"{probe} in {n.name}: confounded (also changes the {', '.join(mixed)} overflow)",
                    gain=None,
                    weight=1.0,
                    cond="price the overflow on its own first",
                )
            )
        else:
            out.append(
                dict(
                    lever=f"remove what {probe} removes in {n.name}",
                    weight=1.0,
                    gain=op(edit(root, {n.name: dict(t=n.t - pr["us"])}), R) - base,
                    cond="priced alone",
                )
            )
    return out


def _flag_full(root, n, levers):
    caps = caps_of(root, n.name)
    full = [c for c, u in n.use.items() if c in caps and u >= caps[c]]
    for d in levers if full else []:
        d[
            "cond"
        ] += f"; {', '.join(full)} full: a change that adds to it risks an overflow - measure first"


def headroom(root, R, c_new=8):
    """Directions, by enumerating rewrites; each 'up to' a gain, with its condition and the node's sensitivity:
    shrink a leaf to its roofline or a transport to the physical ceiling; a sensitive leaf with no measured
    ceiling ('?', measure its unknown first); pipeline an 'all' edge (gain at k = 1, break-even slowdown k*);
    fuse two leaves across a handoff; capacity: remove a priced overflow, each single-removal price on its own, a
    confounded price flagged, and a full capacity flagged on every lever of that node. Bytes on the binding resource
    are the only thing that moves the bound (D7)."""
    base, out, spans = op(root, R), [], []
    for n in leaves(root):
        spans.append((n, len(out)))
        out += _capacity_levers(root, R, n, base)
        w = sensitivity(root, R, n.name)
        T, ideal = node_time(n, R), leaf_time(n, R, ideal=True) if n.work else None
        if n.work and ideal is None:
            if w > 0.5:
                out.append(
                    dict(
                        lever=f"{n.name} (sensitivity {w:.2f}): ceiling not measured",
                        gain=None,
                        weight=w,
                        cond=f"measure {n.unknown or 'its ceiling'} first",
                    )
                )
            continue
        if ideal is not None and T - ideal > 0.5:
            out.append(
                dict(
                    lever=f"{n.name} to its roofline",
                    gain=op(edit(root, {n.name: dict(t=ideal)}), R) - base,
                    weight=w,
                    cond="eta 1, alpha 0",
                )
            )
        phys = [
            W / R[r].rate() * 1e6
            for r, W in n.work.items()
            if R[r].kind == "physical" and R[r].rate()
        ]
        if ideal is not None and phys and max(phys) < ideal - 0.5:
            g = op(edit(root, {n.name: dict(t=max(phys))}), R) - op(
                edit(root, {n.name: dict(t=ideal)}), R
            )
            out.append(
                dict(
                    lever=f"{n.name}: beyond its roofline, transport to physical",
                    gain=g,
                    weight=w,
                    cond="needs a transport that reaches the link",
                )
            )
    for (n, a), (_, b) in zip(spans, spans[1:] + [(None, len(out))]):
        _flag_full(root, n, out[a:b])

    def cond(g, ks, crit):
        return (
            f"{crit} slowdown k < {ks:.2f}"
            if ks
            else ("no CU overlap" if g < 0 else "loses at k = 1")
        )

    comps = [P for P in _composites(root)]
    for P in comps:
        for e in [x for x in P.edges if x.map == "all"]:
            dst = find(P, e.dst)
            if not dst.split or dst.children:
                continue
            src = find(P, e.src)
            c = waves(src) if src.loop and src.loop.par == 1 else c_new
            g, ks, crit = _k_star(pipeline(root, e.src, e.dst, c), R, base, P.name)
            out.append(
                dict(
                    lever=f"pipeline {e.src} -> {e.dst} ({c} chunks)",
                    gain=g,
                    weight=1.0,
                    cond=cond(g, ks, crit),
                )
            )
        if P.waves_shared:
            for n in [c for c in P.children if not c.children and c.lat_inner > 0.5]:
                g = (
                    op(
                        edit(root, {n.name: dict(t=n.t - n.lat_inner, lat_inner=0.0)}),
                        R,
                    )
                    - base
                )
                out.append(
                    dict(
                        lever=f"prefetch deeper inside {n.name}: hide its per-step latency",
                        gain=g,
                        weight=1.0,
                        cond=f"up to {n.lat_inner:.1f} us; needs room (registers / LDS) for the loads in flight",
                    )
                )
        for e in [x for x in P.edges if x.map == "prev"]:
            for lv in range(1, len(P.children)):
                new = hoist(root, e.src, e.dst, lv)
                if new is None:
                    break
                if P.waves_shared:
                    out.append(
                        dict(
                            lever=f"hoist next {e.dst} over {lv} step(s) of {e.src}'s chain",
                            weight=1.0,
                            gain=op(new, R) - base,
                            cond="same waves: hides its latency only",
                        )
                    )
                    continue
                g, ks, crit = _k_star(new, R, base, P.name)
                out.append(
                    dict(
                        lever=f"hoist next {e.dst} over {lv} step(s) of {e.src}'s chain",
                        gain=g,
                        weight=1.0,
                        cond=cond(g, ks, crit),
                    )
                )

    def other_path(
        a, b
    ):  # b reachable from a without the direct edge: fusing makes a cycle
        es = parent_of(root, a).edges
        todo, seen = [x.dst for x in es if x.src == a and x.dst != b], set()
        while todo:
            k = todo.pop()
            if k == b:
                return True
            if k not in seen:
                seen.add(k)
                todo += [x.dst for x in es if x.src == k]
        return False

    for e in [x for P in comps for x in P.edges if x.t or x.hbm or x.t_item]:
        a, b = find(root, e.src), find(root, e.dst)
        if (
            a.cu
            and b.cu
            and not a.children
            and not b.children
            and not other_path(a.name, b.name)
        ):
            out.append(
                dict(
                    lever=f"fuse {e.src} + {e.dst}",
                    gain=op(fuse(root, e.src, e.dst), R) - base,
                    weight=1.0,
                    cond="the fused kernel is not slower than the two",
                )
            )
    return sorted(out, key=lambda d: d["gain"] if d["gain"] is not None else -math.inf)


def curve(build, xs, R, T_fix=0.0):
    """Op curve over a size or knob x: build(x) -> tree. Per x: model, bound, the most exposed node; knees where it
    changes (bisection)."""

    def at(x):
        root = build(x)
        s = schedule(root, R)
        return dict(
            x=x,
            T=op(root, R, T_fix),
            T_bound=bound(root, R)["T"],
            top=max(s["exposed"], key=s["exposed"].get),
        )

    pts, knees = [at(x) for x in xs], []
    for a, b in zip(pts, pts[1:]):
        if a["top"] != b["top"]:
            lo, hi = a["x"], b["x"]
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if at(mid)["top"] == a["top"] else (lo, mid)
            knees.append(dict(x=(lo + hi) / 2, before=a["top"], after=b["top"]))
    return dict(points=pts, knees=knees)


def fog(root, R, T_meas=None, sigma=None, k=3.0):
    """Candidates for ledger/unknowns.jsonl: an unmeasured ceiling, a residual beyond k sigma (a missing mechanism),
    a measurement faster than the bound (a ceiling or a mechanism is wrong)."""
    b = bound(root, R)
    out = [f"ceiling of {r} not measured" for r in b["unmeasured"]]
    if T_meas is not None:
        T = op(root, R)
        if sigma is not None and T is not None and abs(T_meas - T) > k * sigma:
            out.append(f"residual {T_meas - T:+.1f} > {k} sigma: missing mechanism")
        if T_meas < b["T"]:
            out.append(f"measured {T_meas:.1f} < bound {b['T']:.1f} ({b['by']})")
    return out


# ------------------------------------------------------------------------------------------------- TILE
def tile_cost(n_rt=0, bytes_hbm=0.0, n_lds=0, q=0.0, *, L_rt, n_conc, P_hbm, t_lds=0.0):
    """TILE: us per tile for one code region (counts from the agent's counts.json); bytes are its share of HBM with
    n_conc tiles in flight."""
    return n_rt * L_rt + bytes_hbm * n_conc / P_hbm * 1e6 + n_lds * t_lds + q


def delta_tau(before, after, rounds, **cost):
    """Change of a node's time (us) when a region's counts go from `before` to `after` (dicts of tile_cost args)."""
    return rounds * (tile_cost(**after, **cost) - tile_cost(**before, **cost))


def linear_fit(xs, ys):
    """Least squares y = a + b x -> (a, b)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
        (x - mx) ** 2 for x in xs
    )
    return my - b * mx, b


# ---- ledger scoring: `python3 model.py score <ledger>/predictions.jsonl <results>.json ...` ----
# Score agent results against registered predictions.
#
# Prediction (one JSON line in ledger/): {"id", "quantity", "predicted", "band": [lo, hi], "arch", "depends_on": [U..]}
#   quantity: what is compared, e.g. "graph_us", "gain_us"; band: the registered uncertainty; depends_on: ids in
#   ledger/unknowns.jsonl the prediction rests on.
# Result (agent output, results.json): {"id", "machine", "stack", "measured": {<quantity>: value}, "clean_fast": n,
#   "bit_exact": true|false|null}
# Verdict: FALSIFIED if measured is outside the band. Inside: CONFIRMED only if every unknown it depends on is
# `measured: <source>` (no `depends_on` = undeclared = open); else MATCHED: the number fits, the mechanism is not
# proven (open or fitted inputs can cancel).
# UNSCORED if either side lacks a structured field.
def jsonl(path):
    return (
        [json.loads(ln) for ln in open(path) if ln.strip()]
        if os.path.exists(path)
        else []
    )


def score(pred_path, result_paths, expected_ids=None):
    preds = {p["id"]: p for p in jsonl(pred_path)}
    unk = {
        u["id"]: u
        for u in jsonl(
            os.path.join(os.path.dirname(pred_path) or ".", "unknowns.jsonl")
        )
    }
    out = []
    for rp in result_paths:
        data = json.load(open(rp))
        for r in data if isinstance(data, list) else [data]:
            p = preds.get(r.get("id"))
            why = (
                f"no prediction has id {r.get('id')!r}: a result's id is the id of the prediction it scores"
                if p is None
                else (
                    "the prediction has no band"
                    if "band" not in p
                    else (
                        f"measured has no {p.get('quantity')!r}, the prediction's quantity"
                        if p.get("quantity") not in r.get("measured", {})
                        else None
                    )
                )
            )
            if why:
                out.append(dict(id=r.get("id"), verdict="UNSCORED", why=why))
                continue
            m, (lo, hi) = r["measured"][p["quantity"]], p["band"]
            dep = p.get(
                "depends_on", ["undeclared"]
            )  # only an explicit [] means "rests on nothing unknown"
            open_ = [
                u
                for u in dep
                if not unk.get(u, {}).get("status", "").startswith("measured")
            ]
            v = (
                "FALSIFIED"
                if not lo <= m <= hi
                else ("MATCHED" if open_ else "CONFIRMED")
            )
            out.append(
                dict(
                    id=p["id"],
                    quantity=p["quantity"],
                    predicted=p.get("predicted"),
                    band=[lo, hi],
                    measured=m,
                    machine=r.get("machine"),
                    clean_fast=r.get("clean_fast"),
                    bit_exact=r.get("bit_exact"),
                    verdict=v,
                    **({"open": open_} if open_ else {}),
                )
            )
    expected = set(preds if expected_ids is None else expected_ids)
    missing = expected - {r["id"] for r in out}
    out.extend(
        dict(
            id=prediction_id, verdict="MISSING", why="no result for expected prediction"
        )
        for prediction_id in sorted(missing)
    )
    return out


def direction_hits(ledger_dir):
    """Direction hit rate from ledger/directions.jsonl (the measure the model is judged by)."""
    d = [
        r
        for r in jsonl(os.path.join(ledger_dir, "directions.jsonl"))
        if r.get("outcome") in ("hit", "miss")
    ]
    return (sum(r["outcome"] == "hit" for r in d), len(d)) if d else None


if __name__ == "__main__" and sys.argv[1:2] == ["score"]:
    import argparse

    parser = argparse.ArgumentParser(prog=f"{sys.argv[0]} score")
    parser.add_argument("predictions")
    parser.add_argument("results", nargs="+")
    parser.add_argument(
        "--expect", action="append", help="expected prediction ID (repeat per round)"
    )
    args = parser.parse_args(sys.argv[2:])
    rows = score(args.predictions, args.results, args.expect)
    for r in rows:
        print(json.dumps(r))
    h = direction_hits(os.path.dirname(args.predictions) or ".")
    if h:
        print(f"directions: {h[0]} of {h[1]} held")
    sys.exit(
        1
        if any(r["verdict"] in {"FALSIFIED", "MISSING", "UNSCORED"} for r in rows)
        else 0
    )
