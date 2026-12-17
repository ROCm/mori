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
"""Per-phase stamps of the small MegaMoE kernel (test only): analysis of mm_small_probe.py --cases p dumps.

python mm_small_stamps.py <dir> [--fmb 0,1024] [--T 1,4,16,64,128,256] [--world 8]

Each dump p_f<fmb>_T<T>_r<rank>.npz holds, per stamped replay, the CTA words (kernel.ST, 100 MHz clock low 32 bits)
and the GEMM1 / GEMM2 unit logs (cta + 1, start, end, 0) / (cta + 1, start, ready seen, end). Times are us from the
rank's first CTA entry of the replay. Per metric: the per-rank median over replays, then the median and max over ranks;
unit durations pooled over replays.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

ST = dict(
    entry=0,
    xcc=1,
    mt0=2,
    prod=3,
    fin=4,
    src=5,
    plan=6,
    g1x=7,
    pnv=8,
    g2x=9,
    tix=10,
    ticket=11,
    red=12,
    pub=13,
    end=14,
    mt1=15,
)
N_TILES = 24  # GEMM1 units (and GEMM2 units) per m-tile at M3; dumps with meta[8:10] carry their own
PIECE_ROW0 = (
    16384 // 2
)  # g1_sk pieces log at row STAMP_MAX_UNITS / 2 + unit * 8 + piece


def _rel(x, ref):
    """Signed tick difference x - ref (mod 2^32), in us; 0 words (never written) -> nan."""
    x = np.asarray(x, dtype=np.int64)
    d = ((x - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    out = d.astype(np.float64) / 100.0
    return np.where(x == 0, np.nan, out)


def _q(v, fn):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(fn(v)) if v.size else float("nan")


def replay_metrics(cta, g1, g2, ndisp, nt1=N_TILES, nt2=N_TILES):
    """Scalars of one rank's replay (us from the first CTA entry); nt1 / nt2: GEMM1 / GEMM2 units per m-tile."""
    entry_raw = cta[:, ST["entry"]].astype(np.int64)
    ref = int(entry_raw[0])
    e = _rel(entry_raw, ref)
    t0 = np.nanmin(e)
    ref_t = ref + int(round(t0 * 100))

    def w(name, rows=None):
        return _rel(cta[slice(None) if rows is None else rows, ST[name]], ref_t)

    m = {}

    def put(prefix, v):
        m[prefix + ".min"] = _q(v, np.min)
        m[prefix + ".med"] = _q(v, np.median)
        m[prefix + ".max"] = _q(v, np.max)

    put("entry", w("entry"))
    put("prod", w("prod", slice(1, 1 + ndisp)))
    m["fin"] = float(w("fin")[0])
    put("src", w("src"))
    put("plan", w("plan"))
    put("g1x", w("g1x"))
    put("pnv", w("pnv"))
    put("g2x", w("g2x"))
    put("tix", w("tix"))
    put("red", w("red"))
    put("pub", w("pub"))
    put("end", w("end"))
    # clock (MHz) over entry -> end of the CTAs with both s_memtime stamps
    mt0, mt1 = cta[:, ST["mt0"]].astype(np.int64), cta[:, ST["mt1"]].astype(np.int64)
    span = w("end") - w("entry")
    dm = ((mt1 - mt0) & 0xFFFFFFFF).astype(np.float64)
    ok = (mt0 != 0) & (mt1 != 0) & np.isfinite(span) & (span > 1)
    m["clk_mhz"] = _q(dm[ok] / span[ok], np.median)
    xcc = cta[:, ST["xcc"]]
    G = cta.shape[0]
    # GEMM1 units
    v1 = g1[:, 0] != 0
    u1 = np.nonzero(v1)[0]
    m["g1.pieces"] = float((u1 >= PIECE_ROW0).sum())
    u1 = np.where(
        u1 >= PIECE_ROW0, (u1 - PIECE_ROW0) // 8, u1
    )  # g1_sk piece rows -> their unit
    c1 = g1[v1, 0].astype(np.int64) - 1
    s1, e1 = _rel(g1[v1, 1], ref_t), _rel(g1[v1, 2], ref_t)
    d1 = e1 - s1
    m["g1.units"] = float(v1.sum())
    m["g1.mtiles"] = float(len(np.unique(u1 // nt1))) if u1.size else 0.0
    put("g1s", s1)
    put("g1e", e1)
    put("g1d", d1)
    n1 = np.bincount(c1, minlength=G) if c1.size else np.zeros(G, np.int64)
    m["g1n.max"] = float(n1.max())
    m["g1n.ctas"] = float((n1 > 0).sum())
    m["g1n.2plus"] = float((n1 > 1).sum())
    # GEMM2 units
    v2 = g2[:, 0] != 0
    u2 = np.nonzero(v2)[0]
    c2 = g2[v2, 0].astype(np.int64) - 1
    s2, r2, e2 = _rel(g2[v2, 1], ref_t), _rel(g2[v2, 2], ref_t), _rel(g2[v2, 3], ref_t)
    m["g2.units"] = float(v2.sum())
    put("g2s", s2)
    put("g2r", r2)
    put("g2e", e2)
    put("g2w", r2 - s2)  # start -> ready seen (weights prefetched meanwhile)
    put("g2d", e2 - r2)  # ready seen -> unit end (K loop + scatter issue)
    n2 = np.bincount(c2, minlength=G) if c2.size else np.zeros(G, np.int64)
    m["g2n.max"] = float(n2.max())
    m["g2n.ctas"] = float((n2 > 0).sum())
    m["g2n.2plus"] = float((n2 > 1).sum())
    # GEMM1 m-tile end -> GEMM2 ready seen (the m-tile's last unit end, the count, the release, the poll)
    if u1.size and u2.size:
        mt_end = {}
        for u, en in zip(u1 // nt1, e1):
            mt_end[u] = max(mt_end.get(u, -1e9), en)
        lag = np.array([r - mt_end.get(u, np.nan) for u, r in zip(u2 // nt2, r2)])
        put("rdylag", lag)
        # GEMM2 units that started before their m-tile's GEMM1 ended (waited on it)
        early = np.array([s - mt_end.get(u, np.nan) for u, s in zip(u2 // nt2, s2)])
        m["g2early.frac"] = float(np.nanmean(early < 0))
    # per XCD: last GEMM1 end and last GEMM2 end
    if u1.size:
        x1 = xcc[c1]
        for x in range(8):
            sel = x1 == x
            m[f"xcd{x}.g1e"] = _q(e1[sel], np.max)
    if u2.size:
        x2 = xcc[c2]
        for x in range(8):
            sel = x2 == x
            m[f"xcd{x}.g2e"] = _q(e2[sel], np.max)
    # CU sharing (b, b + G/2 assumed on one CU): GEMM1 duration with the sibling CTA busy in GEMM1 vs idle
    if u1.size and G % 2 == 0:
        busy = np.zeros(G, bool)
        busy[c1] = True
        sib = (c1 + G // 2) % G
        m["g1d.sib_busy"] = _q(d1[busy[sib]], np.median)
        m["g1d.sib_idle"] = _q(d1[~busy[sib]], np.median)
    return m, d1, (r2 - s2), (e2 - r2)


def load(dirpath, fmb, T, world, prefix="p_"):
    out = []
    for r in range(world):
        f = os.path.join(dirpath, f"{prefix}f{fmb}_T{T}_r{r}.npz")
        if not os.path.exists(f):
            return None
        out.append(dict(np.load(f)))
    return out


def analyse(ranks):
    """Per rank: median over replays of every scalar, pooled unit durations, event times."""
    res = []
    for d in ranks:
        G, b, ndisp = int(d["meta"][0]), int(d["meta"][1]), int(d["meta"][2])
        n1, n2 = (
            (int(d["meta"][8]), int(d["meta"][9]))
            if len(d["meta"]) > 9
            else (N_TILES, N_TILES)
        )
        ms, d1s, w2s, d2s = [], [], [], []
        for j in range(d["cta"].shape[0]):
            m, d1, w2, d2 = replay_metrics(
                d["cta"][j], d["g1"][j], d["g2"][j], ndisp, n1, n2
            )
            ms.append(m)
            d1s.append(d1), w2s.append(w2), d2s.append(d2)
        keys = sorted(set().union(*ms))
        med = {k: _q([m.get(k, np.nan) for m in ms], np.median) for k in keys}
        med["ev_st"] = float(np.median(d["ev_st"]))
        med["ev_base"] = float(np.median(d["ev_base"]))
        res.append(
            dict(
                med=med,
                d1=np.concatenate(d1s),
                w2=np.concatenate(w2s),
                d2=np.concatenate(d2s),
                G=G,
                bucket=b,
                ndisp=ndisp,
                sbm=int(d["meta"][3]),
            )
        )
    return res


ROWS = [
    ("entry.max", "last CTA entry (launch ramp)"),
    ("prod.med", "producer done (med producer)"),
    ("prod.max", "producer done (last producer)"),
    ("fin", "owner finalize done (CTA 0)"),
    ("src.min", "source flags all seen (first CTA)"),
    ("src.med", "source flags all seen (med CTA)"),
    ("src.max", "source flags all seen (last CTA)"),
    ("plan.med", "plan ready (med CTA)"),
    ("plan.max", "plan ready (last CTA)"),
    ("g1s.min", "first GEMM1 unit start"),
    ("g1s.med", "GEMM1 unit start (med unit)"),
    ("g1s.max", "last GEMM1 unit start"),
    ("g1d.min", "GEMM1 unit dur min"),
    ("g1d.med", "GEMM1 unit dur med"),
    ("g1d.max", "GEMM1 unit dur max"),
    ("g1d.sib_busy", "GEMM1 dur, CU sibling in GEMM1"),
    ("g1d.sib_idle", "GEMM1 dur, CU sibling idle"),
    ("g1e.med", "GEMM1 unit end (med unit)"),
    ("g1e.max", "last GEMM1 unit end"),
    ("g1x.med", "GEMM1 loop exit (med CTA)"),
    ("pnv.max", "PLAN_NV seen (last CTA)"),
    ("g2s.min", "first GEMM2 unit start"),
    ("g2s.med", "GEMM2 unit start (med unit)"),
    ("g2r.min", "first GEMM2 ready seen"),
    ("g2r.med", "GEMM2 ready seen (med unit)"),
    ("g2r.max", "last GEMM2 ready seen"),
    ("g2w.med", "GEMM2 start->ready (med)"),
    ("g2w.max", "GEMM2 start->ready (max)"),
    ("rdylag.med", "m-tile G1 end -> G2 ready seen (med)"),
    ("rdylag.max", "m-tile G1 end -> G2 ready seen (max)"),
    ("g2d.min", "GEMM2 ready->end min"),
    ("g2d.med", "GEMM2 ready->end med"),
    ("g2d.max", "GEMM2 ready->end max"),
    ("g2e.med", "GEMM2 unit end (med unit)"),
    ("g2e.max", "last GEMM2 unit end"),
    ("g2x.max", "GEMM2 loop exit (last CTA)"),
    ("tix.min", "combine ticket (first)"),
    ("tix.med", "combine ticket (med)"),
    ("tix.max", "combine ticket (last)"),
    ("pub.max", "last WG published flags"),
    ("red.min", "reducer flags seen (first)"),
    ("red.med", "reducer flags seen (med)"),
    ("red.max", "reducer flags seen (last)"),
    ("end.med", "CTA end (med)"),
    ("end.max", "kernel end (last CTA)"),
    ("ev_st", "event time, stamps build"),
    ("ev_base", "event time, base build"),
]
COUNTS = [
    "g1.units",
    "g1.pieces",
    "g1.mtiles",
    "g1n.ctas",
    "g1n.2plus",
    "g1n.max",
    "g2.units",
    "g2n.ctas",
    "g2n.2plus",
    "g2n.max",
    "g2early.frac",
    "clk_mhz",
]


def report(dirpath, fmb, T, world, file=None):
    ranks = load(dirpath, fmb, T, world)
    if ranks is None:
        print(f"PSTAMP f{fmb} T{T}: dumps missing", file=file, flush=True)
        return None
    res = analyse(ranks)
    slow = int(np.argmax([r["med"]["ev_st"] for r in res]))
    pr = print

    def cell(k):
        v = [r["med"].get(k, np.nan) for r in res]
        return v

    pr(
        f"\nPSTAMP flush_mb={fmb} T={T} bucket={res[0]['bucket']} grid={res[0]['G']} dcu={res[0]['ndisp']} "
        f"sbm={res[0]['sbm']} replays={ranks[0]['cta'].shape[0]} slowest rank (event) = {slow}  "
        f"[us from the rank's first CTA entry; med over replays; columns: slowest rank | med over ranks | "
        f"max over ranks | per rank]",
        file=file,
        flush=True,
    )
    for k, label in ROWS:
        v = cell(k)
        per = " ".join(f"{x:6.1f}" for x in v)
        pr(
            f"  {label:<38} {v[slow]:7.1f} | {np.nanmedian(v):7.1f} | {np.nanmax(v):7.1f} | {per}",
            file=file,
        )
    for k in COUNTS:
        v = cell(k)
        pr(
            f"  {k:<38} {v[slow]:7.2f} | {np.nanmedian(v):7.2f} | {np.nanmax(v):7.2f} | "
            + " ".join(f"{x:6.1f}" for x in v),
            file=file,
        )
    # cross-rank skew estimate: every rank sees the last source flag at about the same time
    src = np.array(cell("src.max"))
    pr(
        "  entry skew est. (max src.max - src.max) "
        + " ".join(f"{x:6.1f}" for x in (src.max() - src)),
        file=file,
    )
    red = np.array(cell("red.max"))
    pr(
        "  entry skew est. (max red.max - red.max) "
        + " ".join(f"{x:6.1f}" for x in (red.max() - red)),
        file=file,
    )
    sr = res[slow]
    for name, v in (
        ("GEMM1 unit dur", sr["d1"]),
        ("GEMM2 start->ready", sr["w2"]),
        ("GEMM2 ready->end", sr["d2"]),
    ):
        v = v[np.isfinite(v)]
        if v.size:
            p = np.percentile(v, [0, 10, 50, 90, 100])
            pr(
                f"  slowest rank {name:<20} n={v.size:5d} p0 {p[0]:6.1f} p10 {p[1]:6.1f} p50 {p[2]:6.1f} "
                f"p90 {p[3]:6.1f} p100 {p[4]:6.1f}",
                file=file,
            )
    xs = [
        f"{cell(f'xcd{x}.g1e')[slow]:.0f}/{cell(f'xcd{x}.g2e')[slow]:.0f}"
        for x in range(8)
    ]
    pr(
        "  slowest rank per XCD last G1 end / last G2 end: " + " ".join(xs),
        file=file,
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--fmb", default="0,1024")
    ap.add_argument("--T", default="1,4,16,64,128,256")
    ap.add_argument("--world", type=int, default=8)
    a = ap.parse_args()
    for f in (int(v) for v in a.fmb.split(",")):
        for T in (int(v) for v in a.T.split(",")):
            report(a.dir, f, T, a.world)


if __name__ == "__main__":
    main()
