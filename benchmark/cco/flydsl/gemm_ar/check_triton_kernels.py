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
"""Check the Triton kernels behind the fusion hooks against their originals.

The Triton GEMMs of the fused ops -- ``kernels_triton_bf16.py`` and
``kernels_triton_fp8.py`` (gemm_ar) and the ``kernels_triton.py`` of gemm_ag,
gemm_a2a, ag_gemm and a2a_gemm -- are aiter's, copied with the hook calls added.
Unfused they must *be* the originals: for each shape this runs the original
entry point in the installed aiter (``gemm_a16w16``, ``gemm_a8w8``,
``gemm_a8w8_blockscale``, ``gemm_afp8wfp8``; Triton backend) and the copy with
``fuse=False`` on the same operands, and checks the outputs are bit-identical
and the times equal (interleaved rounds, medians). Each copy runs the entry
point's own launch configuration (``fp8_config``'s table, not the gfx950 tile
the fused ops take where it fits). An entry point the installed aiter lacks is
reported, not failed. It also prints the diff of each copy
against the installed source, so the report shows what was added.

    python3 benchmark/cco/flydsl/gemm_ar/check_triton_kernels.py [--out DIR]

One GPU; prints ``RESULT_JSON {...}`` per shape and ``FORKS-OK`` / ``FORKS-BAD``.
"""

import argparse
import difflib
import inspect
import json
import os
import statistics

import torch
import triton


def _source(kernel):
    """The Python source under triton.heuristics / triton.jit wrappers."""
    while hasattr(kernel, "fn"):
        kernel = kernel.fn
    return inspect.getsource(kernel)


def _diff(ours, theirs, name, out_dir):
    a = _source(theirs).splitlines()
    b = _source(ours).splitlines()
    d = list(difflib.unified_diff(a, b, f"aiter/{name}", f"mori/{name}", lineterm=""))
    plus = sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))
    minus = sum(1 for x in d if x.startswith("-") and not x.startswith("---"))
    if out_dir:
        with open(os.path.join(out_dir, f"{name}.diff"), "w") as f:
            f.write("\n".join(d) + "\n")
    return plus, minus


def _time(fns, rounds, warmup=10, rep=50):
    """Interleaved rounds of triton.testing.do_bench; median us per fn."""
    got = {k: [] for k in fns}
    for r in range(rounds):
        order = list(fns)[r % len(fns) :] + list(fns)[: r % len(fns)]
        for k in order:
            got[k].append(
                1000.0
                * triton.testing.do_bench(
                    fns[k], warmup=warmup, rep=rep, return_mode="median"
                )
            )
    return {k: statistics.median(v) for k, v in got.items()}


def check_a16w16(M, N, K, rounds):
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    from mori.ops.gemm_ar import ArConfig
    from mori.ops.gemm_ar.kernels_triton_bf16 import compile_triton_gemm_scatter_bf16

    g = torch.Generator(device="cuda").manual_seed(7)
    x = (torch.randn(M, K, generator=g, device="cuda") / 8).to(torch.bfloat16)
    w = (torch.randn(N, K, generator=g, device="cuda") / 8).to(torch.bfloat16)
    y_lib = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    y_ours = torch.empty_like(y_lib)
    cfg = ArConfig(world_size=8, m=M, n=N, recv_slots=0, counter_chunks=1)
    ours = compile_triton_gemm_scatter_bf16(cfg, 0, K=K, fuse=False)
    x16, w16, y16 = (
        x.view(torch.int16).view(-1),
        w.view(torch.int16).view(-1),
        y_ours.view(-1),
    )
    none = torch.zeros(1, dtype=torch.int32, device="cuda")

    def lib():
        gemm_a16w16(x, w, dtype=torch.bfloat16, y=y_lib, backend="triton")

    def fork():
        ours(x16, w16, y16, none, none, M, N, 0, 0)

    lib(), fork()
    torch.cuda.synchronize()
    same = torch.equal(y_lib.view(torch.int16), y_ours.view(torch.int16))
    ref = x.float() @ w.float().T
    rel = ((y_ours.float() - ref).norm() / ref.norm()).item()
    t = _time({"aiter": lib, "fork": fork}, rounds)
    return dict(
        gemm="a16w16", m=M, n=N, k=K, bit_identical=same, rel_l2=rel,
        aiter_us=t["aiter"], fork_us=t["fork"], config=ours.config,
    )  # fmt: skip


def check_a8w8(M, N, K, rounds):
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

    from mori.ops.ag_gemm import AgGemmConfig
    from mori.ops.ag_gemm.kernels_triton import compile_triton_ag_gemm
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    g = torch.Generator(device="cuda").manual_seed(7)
    x = (torch.randn(M, K, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    w = (torch.randn(N, K, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    sx = torch.rand(M, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    sw = torch.rand(N, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    y_lib = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    y_ours = torch.empty_like(y_lib)
    cfg = AgGemmConfig(world_size=8, m_local=M // 8, k=K)
    ours = compile_triton_ag_gemm(
        cfg, 0, N=N, fuse=False, config=fp8_config("ptpc", M, N, K)
    )
    x8, w8 = x.view(torch.int8).view(-1), w.view(torch.int8).view(-1)

    def lib():
        gemm_a8w8(
            x, w, sx.view(M, 1), sw.view(1, N), dtype=torch.bfloat16, y=y_lib,
            backend="triton",
        )  # fmt: skip

    def fork():
        ours(x8, w8, y_ours.view(-1), sx, sw, 0, 0)

    lib(), fork()
    torch.cuda.synchronize()
    same = torch.equal(y_lib.view(torch.int16), y_ours.view(torch.int16))
    ref = (x.float() @ w.float().T) * sx[:, None] * sw[None, :]
    rel = ((y_ours.float() - ref).norm() / ref.norm()).item()
    t = _time({"aiter": lib, "fork": fork}, rounds)
    return dict(
        gemm="a8w8", m=M, n=N, k=K, bit_identical=same, rel_l2=rel,
        aiter_us=t["aiter"], fork_us=t["fork"], config=ours.config,
    )  # fmt: skip


def _import_first(*paths):
    """The first of ``module:attr`` paths that imports (aiter moved its modules)."""
    import importlib

    errors = []
    for path in paths:
        mod, attr = path.split(":")
        try:
            return getattr(importlib.import_module(mod), attr)
        except Exception as e:  # noqa: BLE001 - try the next layout
            errors.append(f"{path}: {e!r}")
    raise ImportError("; ".join(errors))


def _fp8_operands(quant, M, N, K):
    """fp8 x [M, K] and the plain w [N, K], with the scales bench_gemm_ar's
    make_operands builds for quant (blockscale's A scale column-major)."""
    g = torch.Generator(device="cuda").manual_seed(7)
    x = (torch.randn(M, K, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    w = (torch.randn(N, K, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)

    def rand(*shape):
        return torch.rand(*shape, generator=g, device="cuda") * 0.01 + 0.01

    def e8m0(*shape):
        return torch.randint(120, 123, shape, generator=g, device="cuda").to(
            torch.uint8
        )

    if quant == "ptpc":
        return x, w, rand(M), rand(N)
    if quant == "blockscale":
        return x, w, rand(M, K // 128).t().contiguous().t(), rand(N // 128, K // 128)
    return x, w, e8m0(M, K // 32), e8m0(N // 32, K // 32)


def _fp8_reference(quant, x, w, sx, sw):
    xf, wf = x.float(), w.float()
    if quant == "ptpc":
        return (xf @ wf.T) * sx[:, None] * sw[None, :]
    g = 128 if quant == "blockscale" else 32
    if quant != "blockscale":
        sx, sw = torch.exp2(sx.float() - 127), torch.exp2(sw.float() - 127)
    out = torch.zeros(x.shape[0], w.shape[0], device="cuda")
    for i in range(x.shape[1] // g):
        ks = slice(i * g, (i + 1) * g)
        out += (
            (xf[:, ks] @ wf[:, ks].T)
            * sx[:, i][:, None]
            * sw[:, i].repeat_interleave(g)[None, :]
        )
    return out


def _fp8_entry(quant):
    """aiter's own entry point for quant, as a call on (x, w, sx, sw, y)."""
    name = {"ptpc": "gemm_a8w8", "blockscale": "gemm_a8w8_blockscale"}.get(
        quant, "gemm_afp8wfp8"
    )
    entry = _import_first(
        f"aiter.ops.triton.gemm.basic.{name}:{name}", f"aiter.ops.triton.{name}:{name}"
    )

    def call(x, w, sx, sw, y):
        M, N = y.shape
        if quant == "ptpc":
            entry(
                x,
                w,
                sx.view(M, 1),
                sw.view(1, N),
                dtype=torch.bfloat16,
                y=y,
                backend="triton",
            )
        elif quant == "blockscale":
            entry(x, w, sx, sw, dtype=torch.bfloat16, y=y, backend="triton")
        else:
            entry(x, w, sx, sw, dtype=torch.bfloat16, y=y, x_scale_group_size=32,
                  w_scale_group_size=(32, 32))  # fmt: skip

    return name, call


def check_fp8_fork(op, quant, M, N, K, rounds):
    """An op's fp8 aiter copy (fuse=False, unstaged) against aiter's entry point."""
    row = dict(gemm=f"{op}-{quant}", m=M, n=N, k=K)
    try:
        name, lib_call = _fp8_entry(quant)
    except ImportError as e:
        return dict(row, available=False, aiter_entry=quant, error=str(e))
    row["aiter_entry"] = name
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    table = fp8_config(quant, M, N, K)
    if op == "ar":
        from mori.ops.gemm_ar import ArConfig
        from mori.ops.gemm_ar.kernels_triton_fp8 import compile_triton_gemm_scatter_fp8

        cfg = ArConfig(world_size=8, m=M, n=N, recv_slots=0, counter_chunks=1)
        ours = compile_triton_gemm_scatter_fp8(
            cfg, 0, K=K, quant=quant, fuse=False, config=table
        )
    elif op == "ag":
        from mori.ops.gemm_ag.kernels_triton import compile_triton_gemm_ag
        from mori.ops.gemm_ag.layout import ag_config

        cfg = ag_config(world_size=8, m=M, n=N, elem_bytes=2)
        ours = compile_triton_gemm_ag(cfg, 0, K=K, fmt=quant, fuse=False)
    else:
        from mori.ops.gemm_a2a.kernels_triton import compile_triton_gemm_a2a
        from mori.ops.gemm_a2a.layout import a2a_config

        cfg = a2a_config(world_size=8, m=M, n=N, staged=False)
        ours = compile_triton_gemm_a2a(
            cfg, 0, K=K, quant=quant, fuse=False, config=table
        )
    x, w, sx, sw = _fp8_operands(quant, M, N, K)
    y_lib = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    y_ours = torch.empty_like(y_lib)
    x8, w8 = x.view(torch.int8).view(-1), w.view(torch.int8).view(-1)

    def lib():
        lib_call(x, w, sx, sw, y_lib)

    def fork():
        ours(x8, w8, y_ours.view(-1), sx, sw, M, N, 0, 0)

    lib(), fork()
    torch.cuda.synchronize()
    same = torch.equal(y_lib.view(torch.int16), y_ours.view(torch.int16))
    ref = _fp8_reference(quant, x, w, sx, sw)
    rel = ((y_ours.float() - ref).norm() / ref.norm()).item()
    t = _time({"aiter": lib, "fork": fork}, rounds)
    return dict(
        row, available=True, bit_identical=same, rel_l2=rel, aiter_us=t["aiter"],
        fork_us=t["fork"], config=ours.config,
    )  # fmt: skip


def check_a2ag(M, N, K, rounds):
    """a2a_gemm's consumer copy (unfused, unsegmented) against aiter's gemm_a8w8."""
    from mori.ops.a2a_gemm.kernels_triton import compile_triton_a2a_gemm
    from mori.ops.a2a_gemm.layout import A2aGemmConfig
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    name, lib_call = _fp8_entry("ptpc")
    x, w, sx, sw = _fp8_operands("ptpc", M, N, K)
    y_lib = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    y_ours = torch.empty_like(y_lib)
    cfg = A2aGemmConfig(8, M, K, 256, 1)
    ours = compile_triton_a2a_gemm(
        cfg, 0, N=N, fuse=False, segmented=False, config=fp8_config("ptpc", M, N, K)
    )
    x8, w8 = x.view(torch.int8).view(-1), w.view(torch.int8).view(-1)

    def lib():
        lib_call(x, w, sx, sw, y_lib)

    def fork():
        ours(x8, w8, y_ours.view(-1), sx, sw, 0, 0)

    lib(), fork()
    torch.cuda.synchronize()
    same = torch.equal(y_lib.view(torch.int16), y_ours.view(torch.int16))
    ref = _fp8_reference("ptpc", x, w, sx, sw)
    rel = ((y_ours.float() - ref).norm() / ref.norm()).item()
    t = _time({"aiter": lib, "fork": fork}, rounds)
    return dict(
        gemm="a2ag-ptpc", aiter_entry=name, m=M, n=N, k=K, available=True,
        bit_identical=same, rel_l2=rel, aiter_us=t["aiter"], fork_us=t["fork"],
        config=ours.config,
    )  # fmt: skip


def check_ar_fp8(quant, M, N, K, rounds):
    """gemm_ar's fp8 copy for quant against aiter's entry point."""
    return check_fp8_fork("ar", quant, M, N, K, rounds)


def check_ag_bf16(M, N, K, out, rounds):
    """gemm_ag's BF16 copy (fuse=False) against aiter's gemm_a16w16, C in out."""
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    from mori.ops.gemm_ag.kernels_triton import compile_triton_gemm_ag
    from mori.ops.gemm_ag.layout import ag_config

    dt = torch.bfloat16 if out == "bf16" else torch.float32
    g = torch.Generator(device="cuda").manual_seed(7)
    x = (torch.randn(M, K, generator=g, device="cuda") / 8).to(torch.bfloat16)
    w = (torch.randn(N, K, generator=g, device="cuda") / 8).to(torch.bfloat16)
    y_lib = torch.empty(M, N, device="cuda", dtype=dt)
    y_ours = torch.empty_like(y_lib)
    cfg = ag_config(world_size=8, m=M, n=N, elem_bytes=2 if out == "bf16" else 4)
    ours = compile_triton_gemm_ag(cfg, 0, K=K, fmt="bf16", out_dtype=out, fuse=False)
    x16, w16 = x.view(torch.int16).view(-1), w.view(torch.int16).view(-1)

    def lib():
        gemm_a16w16(x, w, dtype=dt, y=y_lib, backend="triton")

    def fork():
        ours(x16, w16, y_ours.view(-1), M, N, 0, 0)

    lib(), fork()
    torch.cuda.synchronize()
    same = torch.equal(y_lib, y_ours)
    ref = x.float() @ w.float().T
    rel = ((y_ours.float() - ref).norm() / ref.norm()).item()
    t = _time({"aiter": lib, "fork": fork}, rounds)
    return dict(
        gemm=f"ag-bf16-{out}", aiter_entry="gemm_a16w16", m=M, n=N, k=K,
        available=True, bit_identical=same, rel_l2=rel, aiter_us=t["aiter"],
        fork_us=t["fork"], config=ours.config,
    )  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="", help="directory for the source diffs")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--a16w16-m", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    p.add_argument("--a8w8-m", type=int, nargs="+", default=[4096, 16384])
    p.add_argument(
        "--fp8-m",
        type=int,
        nargs="+",
        default=[4096, 16384],
        help="M of gemm_ar's fp8 copies: ptpc and blockscale at N=7168 K=2048, "
        "mxfp8 at N=5120 K=2048",
    )
    args = p.parse_args()
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    import aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 as a16
    import aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8 as a8

    from mori.ops.ag_gemm import kernels_triton as k8
    from mori.ops.gemm_ar import kernels_triton_bf16 as k16
    from mori.ops.a2a_gemm import kernels_triton as ka2ag
    from mori.ops.gemm_a2a import kernels_triton as ka2a
    from mori.ops.gemm_ag import kernels_triton as kag
    from mori.ops.gemm_ar import kernels_triton_fp8 as kf8

    print(f"aiter at {os.path.dirname(a16.__file__)}", flush=True)
    pairs = [
        (k16._gemm_a16_w16_kernel, a16._gemm_a16_w16_kernel, "gemm_a16w16"),
        (k8._gemm_a8w8_kernel, a8._gemm_a8w8_kernel, "gemm_a8w8"),
        (kf8._gemm_a8w8_kernel, a8._gemm_a8w8_kernel, "ar-gemm_a8w8"),
        (kag._gemm_a8w8_kernel, a8._gemm_a8w8_kernel, "ag-gemm_a8w8"),
        (ka2a._gemm_a8w8_kernel, a8._gemm_a8w8_kernel, "a2a-gemm_a8w8"),
        (kag._gemm_a16_w16_kernel, a16._gemm_a16_w16_kernel, "ag-gemm_a16w16"),
        (ka2ag._gemm_a8w8_kernel, a8._gemm_a8w8_kernel, "a2ag-gemm_a8w8"),
    ]
    base = "aiter.ops.triton._triton_kernels.gemm.basic"
    for mod, tag in ((kf8, "ar"), (kag, "ag"), (ka2a, "a2a")):
        for name in ("gemm_a8w8_blockscale", "gemm_afp8wfp8"):
            try:
                theirs = _import_first(f"{base}.{name}:_{name}_kernel")
            except ImportError as e:
                print(
                    f"DIFF {tag}-{name}: the installed aiter has no such kernel ({e})"
                )
                continue
            pairs.append((getattr(mod, f"_{name}_kernel"), theirs, f"{tag}-{name}"))
    for ours, theirs, name in pairs:
        plus, minus = _diff(ours, theirs, name, args.out)
        print(
            f"DIFF {name}: +{plus} -{minus} lines against the installed aiter",
            flush=True,
        )

    ok = True
    rows = [check_a16w16(m, 7168, 1536, args.rounds) for m in args.a16w16_m]
    rows += [check_a8w8(m, 6400, 7168, args.rounds) for m in args.a8w8_m]
    for quant, n in (("ptpc", 7168), ("blockscale", 7168), ("mxfp8", 5120)):
        rows += [check_ar_fp8(quant, m, n, 2048, args.rounds) for m in args.fp8_m]
    # gemm_ag's and gemm_a2a's copies, one shape each.
    for quant in ("ptpc", "blockscale", "mxfp8"):
        rows.append(check_fp8_fork("ag", quant, 4096, 7168, 2048, args.rounds))
        rows.append(check_fp8_fork("a2a", quant, 4096, 10240, 2048, args.rounds))
    rows += [
        check_ag_bf16(4096, 7168, 2048, out, args.rounds) for out in ("bf16", "fp32")
    ]
    rows.append(check_a2ag(2048, 6144, 6144, args.rounds))
    for r in rows:
        if not r.get("available", True):
            print("RESULT_JSON " + json.dumps(r, sort_keys=True), flush=True)
            print(
                f"{r['gemm']:7} M={r['m']:<6} aiter lacks {r['aiter_entry']}",
                flush=True,
            )
            continue
        print("RESULT_JSON " + json.dumps(r, sort_keys=True), flush=True)
        print(
            f"{r['gemm']:7} M={r['m']:<6} bit_identical={r['bit_identical']} "
            f"relL2={r['rel_l2']:.2e} aiter {r['aiter_us']:.1f}us fork {r['fork_us']:.1f}us "
            f"({100 * (r['fork_us'] / r['aiter_us'] - 1):+.1f}%)",
            flush=True,
        )
        ok = ok and r["bit_identical"] and r["rel_l2"] < 1e-2
    print("FORKS-OK" if ok else "FORKS-BAD", flush=True)


if __name__ == "__main__":
    main()
