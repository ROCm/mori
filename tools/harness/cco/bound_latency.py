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
"""Fusion bounds where the chain is latency-bound: decode-size GEMM + all-reduce + quant.

A bandwidth-bound split path is a two-stage pipeline of chunks (the loop's
``reference/bounds.md``; the kernel-roofline-model skill models it). At decode sizes the
chain is a few short kernels inside one CUDA graph, so this takes the chain's parts
as measured (each timed as K calls per graph, max over ranks; see the decode case's
``probe.py``) and the chain itself, per M:

* ``T_native``: the chain as measured (GEMM, then the all-reduce, then the quant);
* ``T_fold = gemm + ar``: the quant folded into the all-reduce's epilogue and the kernel
  boundaries gone, with no overlap: the saving any fused kernel should collect;
* ``T_ideal = max(gemm, ar)``: the GEMM hidden under the all-reduce (or the reverse), tile by
  tile, with the quant free: the saving no fused kernel can beat;
* ``T_link = 2 * bytes / world / link_gbps``: the all-reduce's link floor (a two-shot sends
  ``2 * bytes / world`` over each link), to say whether the all-reduce is latency- or
  bandwidth-bound at that M;
* ``T_hw``: the hardware floor, which no kernel can beat however good. Its terms:
  ``max(HBM bytes / HBM bandwidth, FLOPs / peak, T_link)``, plus one kernel's floor in a
  graph, plus one cross-GPU hop per all-reduce stage (one for a one-shot, two for a
  two-shot):
  - the HBM bytes are the weights and activations read, and the three outputs written;
  - ``GEMM floor = max(GEMM bytes / HBM bandwidth, FLOPs / peak)`` is its GEMM part.

  ``T_fold`` and ``T_ideal`` say what today's kernels can give; ``T_hw`` says how far even
  the native kernels are from the hardware. The peaks are the vendor's
  (``--hbm-tbps``, ``--peak-tflops``, unverified here). A hop is one flag store to a peer
  and its poll, measured at 0.44-0.90 µs one way (G950-XGMI-01); the default is the slowest
  measured pair at the fastest ordering (``--hop-us``; 0 gives the pure bandwidth floor).

Go when the ``T_fold`` saving is at least ``min_gain_pct`` of ``T_native``: then even a fused
kernel without overlap pays. The input is the probe's JSON (``rows``: ``m``, ``ar_bytes`` and
the component fields named below); the output is a Markdown table and, optionally, JSON.

    python bound_latency.py probe.json --gemm gemm_aiter_cold --ar ar_aiter \
        --quant quant_aiter --chain chain_aiter_cold --out-md bounds.md
"""

import argparse
import json
import sys

DEFAULTS = {
    "gemm": "gemm_aiter_cold",
    "ar": "ar_aiter",
    "quant": "quant_aiter",
    "chain": "chain_aiter_cold",
    "world": 8,
    "link_gbps": 58.1,  # G950-SDMA-06: one SDMA put per peer
    "min_gain_pct": 5.0,
    # the hardware floor
    "hbm_tbps": 8.0,  # MI355X HBM3E, vendor datasheet (U-07: unverified here)
    "peak_tflops": 5000.0,  # MI355X FP8/MXFP8 dense, vendor datasheet (U-07)
    "kernel_us": 1.87,  # one kernel in a graph (G950-MEAS-08)
    "hop_us": 0.6,  # one cross-GPU hop, one way: 0.59 us on the slowest measured pair (G950-XGMI-01)
    "oneshot_kb": 80.0,  # all-reduces up to this size take one stage (G950-DEC-01, measured in an evaluation case that is not in this repository)
    "w_bytes": 1.0,  # weight element (fp8)
    "a_bytes": 1.0,  # activation element (fp8)
    "out_bytes": 3.0,  # output element: bf16 y and its fp8 quant
    "group": 32,  # elements per e8m0 scale
}


def hw_floor(m, n, k, ar_bytes, cfg):
    """The hardware floor of one call at M (see the module docstring), or None without N, K."""
    if not (n and k):
        return None
    g = cfg["group"]
    flops = 2.0 * m * n * k
    gemm_bytes = (
        n * k * cfg["w_bytes"] + n * k / (g * g) + m * k * cfg["a_bytes"] + m * k / g
    )
    out_bytes = m * n * cfg["out_bytes"] + m * n / g
    hbm = cfg["hbm_tbps"] * 1e6  # bytes per us
    compute_us = flops / (cfg["peak_tflops"] * 1e6)
    gemm_us = max(gemm_bytes / hbm, compute_us)
    link_us = 2.0 * ar_bytes / cfg["world"] / (cfg["link_gbps"] * 1e3)
    hops = 1 if ar_bytes <= cfg["oneshot_kb"] * 1e3 else 2
    floor = max((gemm_bytes + out_bytes) / hbm, compute_us, link_us)
    return {
        "gemm_floor_us": gemm_us,
        "hw_floor_us": floor + cfg["kernel_us"] + hops * cfg["hop_us"],
        "hw_parts": {
            "hbm_us": (gemm_bytes + out_bytes) / hbm,
            "compute_us": compute_us,
            "link_us": link_us,
            "kernel_us": cfg["kernel_us"],
            "hops": hops,
            "hop_us": cfg["hop_us"],
        },
    }


def bucket(row, cfg, n=None, k=None):
    """The bounds of one M, or None when a part is missing."""
    try:
        g, ar, q = (float(row[cfg[k]]) for k in ("gemm", "ar", "quant"))
    except (KeyError, TypeError, ValueError):
        return None
    chain = row.get(cfg["chain"])
    native = float(chain) if isinstance(chain, (int, float)) else g + ar + q
    fold, ideal = g + ar, max(g, ar)
    link = 2.0 * float(row.get("ar_bytes", 0)) / cfg["world"] / (cfg["link_gbps"] * 1e3)
    hw = hw_floor(int(row["m"]), n, k, float(row.get("ar_bytes", 0)), cfg) or {}
    out = {
        "m": row["m"],
        "native_us": native,
        "gemm_us": g,
        "ar_us": ar,
        "quant_us": q,
        "boundary_us": native - (g + ar + q),
        "fold_us": fold,
        "ideal_us": ideal,
        "fold_saving_pct": 100.0 * (native - fold) / native,
        "ideal_saving_pct": 100.0 * (native - ideal) / native,
        "ar_link_floor_us": link,
        "ar_regime": "bandwidth" if link >= 0.5 * ar else "latency",
        "go": 100.0 * (native - fold) / native >= cfg["min_gain_pct"],
    }
    if hw:
        out.update(hw)
        out["hw_saving_pct"] = 100.0 * (native - hw["hw_floor_us"]) / native
        out["gemm_vs_floor"] = g / hw["gemm_floor_us"]
        out["ar_vs_link"] = ar / link if link else None
    return out


def evaluate(data, cfg):
    out = []
    n, k = cfg.get("n") or data.get("n"), cfg.get("k") or data.get("k")
    for row in data.get("rows") or []:
        b = bucket(row, cfg, n, k)
        if b is not None:
            out.append(b)
    return out


def render(results, cfg):
    hw = any("hw_floor_us" in r for r in results)
    lines = [
        f"Parts: GEMM `{cfg['gemm']}`, all-reduce `{cfg['ar']}`, quant `{cfg['quant']}`, chain "
        f"`{cfg['chain']}`; link floor at {cfg['link_gbps']} GB/s per link, {cfg['world']} ranks; "
        f"go at a fold saving of at least {cfg['min_gain_pct']:.0f}%.",
    ]
    if hw:
        lines.append(
            f"Hardware floor T_hw: HBM {cfg['hbm_tbps']} TB/s and {cfg['peak_tflops']:.0f} TFLOPS "
            "(vendor peaks, unverified here), the link floor, plus a kernel's "
            f"{cfg['kernel_us']} µs in a graph and {cfg['hop_us']} µs per cross-GPU hop "
            + (
                "(measured, G950-XGMI-01); "
                if cfg["hop_us"] == DEFAULTS["hop_us"]
                else "(set with --hop-us); "
            )
            + "the GEMM floor is its HBM bytes or FLOPs at those peaks."
        )
    head = (
        "| M | T_native | GEMM | AR | quant | boundaries | T_fold (saving) | T_ideal (saving) "
        + ("| T_hw (saving) | GEMM floor " if hw else "")
        + "| AR link floor | AR regime | go |"
    )
    lines += [
        "",
        head,
        "|---:|---:|---:|---:|---:|---:|---:|---:|"
        + ("---:|---:|" if hw else "")
        + "---:|---|---|",
    ]
    for r in results:
        cells = (
            f"| {r['m']} | {r['native_us']:.2f} | {r['gemm_us']:.2f} | {r['ar_us']:.2f} "
            f"| {r['quant_us']:.2f} | {r['boundary_us']:+.2f} "
            f"| {r['fold_us']:.2f} ({r['fold_saving_pct']:.0f}%) "
            f"| {r['ideal_us']:.2f} ({r['ideal_saving_pct']:.0f}%) "
        )
        if hw:
            cells += (
                f"| {r['hw_floor_us']:.2f} ({r['hw_saving_pct']:.0f}%) "
                f"| {r['gemm_floor_us']:.2f} ({r['gemm_vs_floor']:.1f}x) "
            )
        cells += f"| {r['ar_link_floor_us']:.2f} | {r['ar_regime']} | {'go' if r['go'] else 'no-go'} |"
        lines.append(cells)
    if hw:
        floor = ", ".join(
            f"{r['m']}: {r['hw_floor_us']:.2f}" for r in results if "hw_floor_us" in r
        )
        lines += [
            "",
            f"For a floor target, the contract's `targets.floor.us`: {{{floor}}}",
        ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", help="the probe's JSON (rows of per-M part times)")
    for key in ("gemm", "ar", "quant", "chain"):
        p.add_argument(
            f"--{key}", default=DEFAULTS[key], help=f"field of the {key} time"
        )
    p.add_argument("--world", type=int, default=DEFAULTS["world"])
    p.add_argument("--link-gbps", type=float, default=DEFAULTS["link_gbps"])
    p.add_argument("--min-gain-pct", type=float, default=DEFAULTS["min_gain_pct"])
    p.add_argument(
        "--n", type=int, help="the GEMM's N per rank (default: the input's n)"
    )
    p.add_argument(
        "--k", type=int, help="the GEMM's K per rank (default: the input's k)"
    )
    for key in (
        "hbm_tbps",
        "peak_tflops",
        "kernel_us",
        "hop_us",
        "oneshot_kb",
        "w_bytes",
        "a_bytes",
        "out_bytes",
    ):
        p.add_argument("--" + key.replace("_", "-"), type=float, default=DEFAULTS[key])
    p.add_argument("--out-md")
    p.add_argument("--out-json")
    a = p.parse_args(argv)
    try:
        data = json.loads(open(a.input, encoding="utf-8").read())
    except (OSError, ValueError) as e:
        print(f"bound_latency.py: {e}", file=sys.stderr)
        return 2
    cfg = dict(DEFAULTS)
    cfg.update(
        gemm=a.gemm,
        ar=a.ar,
        quant=a.quant,
        chain=a.chain,
        world=a.world,
        link_gbps=a.link_gbps,
        min_gain_pct=a.min_gain_pct,
        n=a.n,
        k=a.k,
    )
    for key in (
        "hbm_tbps",
        "peak_tflops",
        "kernel_us",
        "hop_us",
        "oneshot_kb",
        "w_bytes",
        "a_bytes",
        "out_bytes",
    ):
        cfg[key] = getattr(a, key)
    results = evaluate(data, cfg)
    if not results:
        print("bound_latency.py: no row has every part", file=sys.stderr)
        return 2
    md = render(results, cfg)
    if a.out_md:
        open(a.out_md, "w", encoding="utf-8").write(md)
    else:
        print(md, end="")
    if a.out_json:
        open(a.out_json, "w", encoding="utf-8").write(
            json.dumps({"config": cfg, "buckets": results}, indent=2) + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
