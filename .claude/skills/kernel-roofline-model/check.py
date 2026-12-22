#!/usr/bin/env python3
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
"""Self-test of the model, independent of any op: every check builds a small tree on toy resources and compares
the model with the value its definition or closed form gives by hand. `python3 check.py`; exit 1 if a check fails.
Run it after any change to model.py. An op's own evidence (model vs its measurements) lives with that op, e.g.
`examples/gemm_ar.py`."""

import json
import os
import sys
import tempfile

import model as M
from model import Edge, Loop, Node, Resource

FAILS = []


def check(tag, got, want, tol=1e-6):
    ok = got is not None and (abs(got / want - 1) <= tol if want else abs(got) <= tol)
    FAILS.extend([] if ok else [tag])
    print(
        f"  {'OK  ' if ok else 'FAIL'} {tag:58s} model {got if got is None else round(got, 4)!s:>10}  expected {want:.4g}"
    )


# toy machine: 'mem' saturates at 1 TB/s (10 units of 100 GB/s), 'link' is a transport (4 queues of 1 GB/s),
# 'alu' has no measured ceiling
R = {
    "mem": Resource("mem", P_sat=1e12, p_unit=1e11, units=10),
    "link": Resource("link", p_unit=1e9, units=4, kind="transport"),
    "alu": Resource("alu"),
}


def chain(*nodes, maps=None, t=None):
    """Nodes in a line; edge i has map maps[i] (default 'same' into a looped node, else 'all') and handoff t[i]."""
    es = [
        Edge(
            a.name,
            b.name,
            map=(maps or {}).get(i, "same" if b.loop else "all"),
            t=(t or {}).get(i, 0.0),
        )
        for i, (a, b) in enumerate(zip(nodes, nodes[1:]))
    ]
    return Node("op", children=list(nodes), edges=es)


print("== RES / LEAF")
check("rate(5 units) = 5 x p_unit", R["mem"].rate(5), 5e11)
check("rate(20 units) = P_sat", R["mem"].rate(20), 1e12)
leaf = Node("x", {"mem": 1e6}, eta=0.5, alpha=2.0, loop=Loop(4))
check(
    "LEAF: W / P / eta + waves x alpha",
    M.leaf_time(leaf, R),
    1e6 / 1e12 * 1e6 / 0.5 + 4 * 2.0,
)
check(
    "LEAF with an unmeasured ceiling is None",
    0 if M.leaf_time(Node("y", {"alu": 1}), R) is None else 1,
    0,
)
check("waves: Loop(10, par=4) -> 3", M.waves(Node("z", t=1, loop=Loop(10, par=4))), 3)

print("== SCHED: edges and loops")
A, B = Node("A", t=100.0, loop=Loop(4)), Node("B", t=60.0, loop=Loop(4))
check("'all': a sum", M.op(chain(Node("A", t=100.0), Node("B", t=60.0)), R), 160.0)
check(
    "'all' with a handoff t",
    M.op(chain(Node("A", t=100.0), Node("B", t=60.0), t={0: 5.0}), R),
    165.0,
)
check(
    "PIPE 'same', c=4: M (1 - 1/c) + S / c", M.op(chain(A, B), R), 100 * 0.75 + 160 / 4
)
piped = M.pipeline(chain(A, Node("B", t=60.0)), "A", "B", 4)
check("pipeline() rewrite = the PIPE closed form", M.op(piped, R), 100 * 0.75 + 160 / 4)
P = chain(Node("A", t=40.0, loop=Loop(4)), Node("B", t=80.0, loop=Loop(4)))
P.edges.append(Edge("B", "A", map="prev"))
check("'prev' (A(i) waits B(i-1)): fully serial", M.op(P, R), 120.0)
for whole, want in (
    (False, 100.0),
    (True, 160.0),
):  # 5 items, 4 per wave: 2 waves of 4 items' time if atomic
    check(
        f"whole={whole}: {'a partial last wave costs a full one' if whole else 'waves by items'}",
        M.op(
            chain(
                Node("W", t=100.0, loop=Loop(5, par=4, whole=whole)), Node("E", t=0.0)
            ),
            R,
        ),
        want,
    )
check(
    "fuse removes the handoff",
    M.op(M.fuse(chain(Node("A", t=10.0), Node("B", t=20.0), t={0: 5.0}), "A", "B"), R),
    30.0,
)

print("== directions: closed forms of the schedule (D1, D2, D4, knee)")
c = 4
case = chain(Node("A", t=40.0, loop=Loop(c)), Node("B", t=100.0, loop=Loop(c)))
check(
    "D1 non-critical A -20 pays 1/c",
    M.evaluate(case, R, {"A": (-20, -20)})["gain"][0],
    -20 / c,
)
check("D1 by sensitivity()", M.sensitivity(case, R, "A"), 1 / c)
D = 30.0
check(
    "D2 critical B -D: (1-1/c) min(D, T_B - T_A) + D/c",
    M.evaluate(case, R, {"B": (-D, -D)})["gain"][0],
    -((1 - 1 / c) * min(D, 100 - 40) + D / c),
)
tau = 100 - (100 - 50) / c - 40 * (1 - 1 / c)  # B -50, A +tau pays iff tau < tau*
check(
    "D4 trade breaks even at tau*",
    M.evaluate(case, R, {"B": (-50, -50), "A": (tau, tau)})["gain"][0],
    0.0,
)
cv = M.curve(
    lambda x: chain(Node("A", t=x), Node("B", t=100.0, loop=Loop(8))),
    [40, 80, 120, 160],
    R,
)
check(
    "knee where the most exposed node changes: T_A = T_B",
    cv["knees"][0]["x"],
    100.0,
    1e-3,
)

print("== COUPLE: overlapping CU nodes slow each other (steady state)")
base = chain(Node("A", t=60.0), Node("B", t=240.0, loop=Loop(8)))
k1 = chain(Node("A", t=60.0), Node("B", t=240.0, loop=Loop(8)))
k1.couple = {("A", "B"): (1.0, 1.0)}
check("k = 1 is the uncoupled PIPE", M.op(k1, R), M.op(base, R))
kc = chain(Node("A", t=60.0), Node("B", t=240.0, loop=Loop(8)))
kc.couple = {("A", "B"): (1.5, 1.2)}
T_kc = M.op(kc, R)
check(
    "k > 1: between the uncoupled PIPE and serial",
    float(M.op(base, R) < T_kc < 300.0),
    1.0,
)

print("== hoist on shared waves: hides only the hoisted node's leading latency")
tile = Node(
    "tile",
    waves_shared=True,
    children=[
        Node("pro", t=40.0, lat=24.0, loop=Loop(4)),
        Node("k", t=200.0, loop=Loop(4)),
        Node("epi", t=80.0, loop=Loop(4)),
    ],
    edges=[
        Edge("pro", "k", map="same"),
        Edge("k", "epi", map="same"),
        Edge("epi", "pro", map="prev"),
    ],
)
h = M.hoist(tile, "epi", "pro", 1)
check(
    "hoisted gain = -min(lat, time moved over)",
    M.op(h, R) - M.op(tile, R),
    -min(24.0, 80.0),
)

print("== BOUND, BREAKDOWN, fog")
bd = chain(
    Node("m", {"mem": 50e6}, loop=Loop(4)),
    Node("l", {"link": 0.2e6}, loop=Loop(4)),
    Node("a", {"alu": 1}, t=1.0),
)
b = M.bound(bd, R)
check("bound = max over resources of load (mem 50 us vs link 50 us)", b["T"], 50.0)
check("an unmeasured ceiling is listed", float("alu" in b["unmeasured"]), 1.0)
check(
    "breakdown: exposed sums to op (+ T_fix)",
    sum(r["exposed"] for r in M.breakdown(case, R, 7.0) if r["depth"] == 0),
    M.op(case, R, 7.0),
)
check(
    "fog: an unmeasured ceiling and a time below the bound",
    len(M.fog(bd, R, T_meas=1.0)),
    2,
)

print(
    "== headroom: '?' for a sensitive leaf without a ceiling; pipeline lever = the pipelined op"
)
H = {
    d["lever"]: d
    for d in M.headroom(chain(Node("A", t=100.0, loop=Loop(4)), Node("B", t=60.0)), R)
}
check(
    "pipeline lever gain",
    H["pipeline A -> B (4 chunks)"]["gain"],
    (100 * 0.75 + 160 / 4) - 160,
)
Hq = M.headroom(chain(Node("q", {"alu": 1.0}, t=50.0), Node("r", t=10.0)), R)
check(
    "'?' row for the unmeasured sensitive leaf",
    float(any(d["gain"] is None and "q" in d["lever"] for d in Hq)),
    1.0,
)

print(
    "== capacity and prices: each overflow and each single-removal price on its own; confounded; full flagged"
)
k = Node(
    "kloop",
    t=8 * 70.0,
    loop=Loop(8),
    use={"vgpr": 256},
    over={"vgpr": 8 * 7.0},
    prices={"p1": {"us": 8 * 1.5}, "p2": {"us": 8 * 7.0, "over": {"vgpr": -28}}},
)
H = {
    d["lever"]: d
    for d in M.headroom(Node("tiles", children=[k], caps={"vgpr": 256}), R)
}
check(
    "overflow lever = its cost",
    H["remove the vgpr overflow in kloop"]["gain"],
    -8 * 7.0,
)
check("single price alone", H["remove what p1 removes in kloop"]["gain"], -8 * 1.5)
check(
    "a probe that also changes an overflow prices nothing",
    float(
        H["p2 in kloop: confounded (also changes the vgpr overflow)"]["gain"] is None
    ),
    1.0,
)
check(
    "a full capacity is flagged on every lever of the node",
    sum("vgpr full" in d["cond"] for d in H.values()),
    3,
)

print("== evaluate(): a gain range inside the noise is TOO CLOSE")
ev = M.evaluate(case, R, {"A": (-20, -4)}, noise=2.0)
check("non-critical A -4..-20 pays 1/c", ev["gain"][0], -20 / c)
check(
    "-1..-5 vs noise 2 -> TOO CLOSE", float(ev["verdict"].startswith("TOO CLOSE")), 1.0
)
check(
    "-25 vs noise 2 -> clear gain",
    float(M.evaluate(case, R, {"B": (-30, -30)}, noise=2.0)["verdict"] == "clear gain"),
    1.0,
)
check(
    "positive delta beyond noise -> clear loss",
    float(M.evaluate(case, R, {"B": (5, 10)}, noise=2.0)["verdict"] == "clear loss"),
    1.0,
)

print("== TILE: per-tile cost of a code region from its counts")
cost = dict(L_rt=2.0, n_conc=100, P_hbm=1e12, t_lds=0.01)
check(
    "t = n_rt L_rt + bytes n_conc / P_hbm + n_lds t_lds + q",
    M.tile_cost(n_rt=3, bytes_hbm=1e6, n_lds=10, q=0.5, **cost),
    3 * 2.0 + 1e6 * 100 / 1e12 * 1e6 + 10 * 0.01 + 0.5,
)
check(
    "delta_tau = rounds x (after - before)",
    M.delta_tau(dict(n_rt=4), dict(n_rt=1), 14, **cost),
    14 * (1 - 4) * 2.0,
)

print(
    "== ledger scoring: CONFIRMED / MATCHED / FALSIFIED / UNSCORED, direction hit rate"
)
with tempfile.TemporaryDirectory() as d:

    def write(name, rows):
        with open(os.path.join(d, name), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")

    write(
        "unknowns.jsonl",
        [dict(id="U1", status="measured: probe"), dict(id="U2", status="open")],
    )
    write(
        "predictions.jsonl",
        [
            dict(id="P1", quantity="us", band=[1, 3], depends_on=["U1"]),
            dict(id="P2", quantity="us", band=[1, 3], depends_on=["U2"]),
            dict(id="P3", quantity="us", band=[1, 3], depends_on=[]),
            dict(id="P4", quantity="us", band=[1, 3]),
            dict(id="P5", quantity="us", band=[1, 3], depends_on=[]),
            dict(id="P6", quantity="us", band=[1, 3], depends_on=[]),
        ],
    )
    write(
        "directions.jsonl",
        [
            dict(outcome="hit"),
            dict(outcome="hit"),
            dict(outcome="miss"),
            dict(outcome="open"),
        ],
    )
    with open(os.path.join(d, "results.json"), "w") as f:
        json.dump(
            [
                dict(id=i, measured={"us": v})
                for i, v in (("P1", 2), ("P2", 2), ("P3", 5), ("P4", 2))
            ]
            + [dict(id="P5", measured={"other": 2}), dict(id="R1", measured={"us": 2})],
            f,
        )
    rows = M.score(
        os.path.join(d, "predictions.jsonl"), [os.path.join(d, "results.json")]
    )
    v = {r["id"]: r["verdict"] for r in rows}
    want = dict(
        P1="CONFIRMED",
        P2="MATCHED",
        P3="FALSIFIED",
        P4="MATCHED",
        P5="UNSCORED",
        P6="MISSING",
        R1="UNSCORED",
    )
    check(
        "verdicts (in band + measured / + open / out / undeclared / no quantity / no such id)",
        float(v == want),
        1.0,
    )
    why = {r["id"]: r.get("why", "") for r in rows}
    check(
        "UNSCORED says why (the quantity; the id rule)",
        float("'us'" in why["P5"] and "id of the prediction" in why["R1"]),
        1.0,
    )
    check(
        "direction hit rate counts hit and miss only",
        float(M.direction_hits(d) == (2, 3)),
        1.0,
    )

print("\nFAILED:", FAILS or "none")
sys.exit(1 if FAILS else 0)
