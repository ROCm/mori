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
"""MegaMoE soak as a serving framework drives it (MiniMax M3 decode, docs/fused-mega-moe.md).

torchrun, one node, world 8 (EP8) or 4 (EP4). One communicator for the instances of the modes:
- C (the default, the setup a framework takes): ``one``, ``m_max`` 16384, ``small=512``, ``shared_inter=3072``, every call
  with ``max_tokens=`` and ``shared_dense=`` (ATOM's dense shared expert, ``mm_atom_ref``): decode graphs, eager uneven
  calls and prefill, the last also as graphs. Every C call also runs as mode A on the same inputs and must equal it
  bit for bit (the op promises routed-only + dense, ``routed.add_(shared)``).
- A: ``big``, routed only, ``m_max`` 16384, ``small=512``; the model adds ATOM's dense shared expert.
- B: ``fus``, ``m_max`` 512, ``shared_inter=3072`` (fused shared expert, decode only).
``--layers`` layers, each with its own routed and shared weights (routed layer l = the base experts rotated by l and
sign-flipped per 16 / 32 layers, so the reference stays cheap).

Steps, from one plan per step that every rank derives from ``--seed`` (a run is reproducible from its command):
- graph: one CUDA graph per (mode, padded T) holding all layers, layer l + 1 fed rmsnorm(x_l + y_l), captured
  after ``warmup()`` with no earlier call of the op at that T or into those ``out=`` buffers (every other T captured
  without ``out=``: the op's buffer, copied out); a quarter of the steps replay 2-4 padded T back to back before one
  sync; per-rank real rows (0 sometimes), padded rows with ``topk_ids = -1``; uniform / zipf / hot routing, some -1
  slots.
- eager: uneven per-rank T (0 sometimes), ``max_tokens`` = max over ranks (30 %: up to 64 above it; 10 %: 513-2048,
  the big path with decode T), one random layer, ``out=`` or not.
- prefill: T 513-16384 per rank (``--prefill-tokens``), even or uneven, empty and late ranks, on ``one`` and ``big`` (+
  dense shared); and graphs of ``--prefill-layers`` layers at the padded T of ``--prefill-graphs``, replayed with the
  decode graphs in one burst.
Some steps start one rank's GPU ~20 ms late. ``--lives N``: build, soak and close the instances N times on one
communicator (a profiling instance before the serving one; needs ``MORI_FLUSH_L2_ON_UNCACHED_FREE=1``).

Checks: no exception, finite outputs, padded rows of the routed output exactly 0, every mode == mode A bit for bit when
they run the same inputs (with ``--comb-rows fp8``, where A takes the big path and the other mode the small one, A's
rows are FP8 and the other's BF16: their first layer at 8 % a row and relL2 ``FP8_X_L2``), a replay / repeat of the
same inputs bit-identical, a sample against the bench's reference (small path: bf16 rows, 2 % per row, relL2 2 %; big
path: the op's combine rows, bf16 at the op worker's ``B16_ROW_TOL`` / ``B16_L2_TOL``, fp8 at 8 % / relL2 2 % plus the
reference's own FP8 rounding, for merged rows), VRAM stable from step 100
on (allocated +-1 MiB, free 64 MiB), ``stats()`` misplaced_rows 0, a watchdog for hangs (prints the step's plan, exits
42). Prints ``SOAK SUMMARY {json}`` and ``SOAK PASS`` / ``FAIL``. Needs aiter and Triton (the dense shared expert) and
the dev tools ``mega_moe_bench.py`` / ``mm_atom_ref.py`` next to this file.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import threading
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mega_moe_bench as mb  # noqa: E402
import mega_moe_op_worker as wk  # noqa: E402
import mm_atom_ref as ar  # noqa: E402

from mori.cco import Communicator, UniqueId  # noqa: E402
from mori.ops.mega_moe import (  # noqa: E402
    MegaMoeOp,
    preshuffle_shared_weights,
    preshuffle_weights,
)

NET = dict(mb.NETS["m3"])
H, E, K, INTER = NET["hidden"], NET["experts"], NET["topk"], NET["inter"]
LIM, ALPHA, SCALE = NET["swiglu_limit"], NET["swiglu_alpha"], 2.0
#: relL2 of FP8-row against BF16-row output: one E4M3 rounding moves a value by at most 2^-4 of itself
FP8_X_L2 = 2.0**-4


class Watchdog(threading.Thread):
    """Exits the process (42) when no step finishes for ``limit`` s; prints the step in flight."""

    def __init__(self, rank, limit):
        super().__init__(daemon=True)
        self.rank, self.limit, self.t, self.desc = rank, limit, time.time(), "setup"

    def beat(self, desc):
        self.t, self.desc = time.time(), desc

    def run(self):
        while True:
            time.sleep(5)
            if time.time() - self.t > self.limit:
                print(
                    f"WATCHDOG r{self.rank}: no progress for {time.time() - self.t:.0f}s in {self.desc}",
                    flush=True,
                )
                os._exit(42)


def deq8(q, s):
    """MXFP8 1x32 (E4M3, E8M0 uint8) -> fp32."""
    R, C = q.shape
    g = q.view(torch.float8_e4m3fn).float().view(R, C // 32, 32)
    return (g * torch.exp2(s.float() - 127)[..., None]).view(R, C)


def variant(layer, epr):
    """Routed layer = (rotation of the rank's base experts, negate W1, negate W2)."""
    return layer % epr, (layer // epr) % 2, (layer // (2 * epr)) % 2


def build_layers(model, n, epr, seed):
    raw = model.raw
    layers, shared_raw = [], []
    for layer in range(n):
        r, n1, n2 = variant(layer, epr)
        w1, s1 = raw["w1"].roll(-r, 0), raw["w1_scale"].roll(-r, 0)
        w2, s2 = raw["w2"].roll(-r, 0), raw["w2_scale"].roll(-r, 0)
        if n1:
            w1 = w1 ^ 0x88  # e2m1 sign bits of both nibbles
        if n2:
            w2 = w2 ^ 0x88
        g = torch.Generator(device="cuda").manual_seed(seed + 77 + 1000 * layer)
        ws1 = torch.randn((2 * INTER, H), device="cuda", generator=g) * H**-0.25
        ws2 = torch.randn((H, INTER), device="cuda", generator=g) * INTER**-0.25
        a1, b1, _ = mb.mx_fp8_w(ws1)
        a2, b2, _ = mb.mx_fp8_w(ws2)
        sw = preshuffle_shared_weights(a1, b1, a2, b2)
        layers.append(
            preshuffle_weights(
                w1.contiguous(),
                s1.reshape(-1, s1.shape[-1]).contiguous(),
                w2.contiguous(),
                s2.reshape(-1, s2.shape[-1]).contiguous(),
                shared=sw,
            )
        )
        shared_raw.append((a1.view(torch.uint8), b1, a2.view(torch.uint8), b2))
        del ws1, ws2
    torch.cuda.synchronize()
    return layers, shared_raw


def reference(model, shared_raw, layer, epr, x, ids, wts, b16):
    """fp32 expected output of ``layer`` (routed rows bf16 with ``b16``, else MX fp8) + shared."""
    r, n1, n2 = variant(layer, epr)
    T = x.shape[0]
    rt = torch.zeros((T, H), device="cuda")
    if T == 0:
        return rt, rt
    xq = mb.mx_fp8(x.float())
    for e in torch.unique(ids[ids >= 0]).tolist():
        rk, j = divmod(e, epr)
        base = rk * epr + (j + r) % epr
        w1 = model.w1d[base].float() * (-1.0 if n1 else 1.0)
        w2 = model.w2d[base].float() * (-1.0 if n2 else 1.0)
        t, k = (ids == e).nonzero(as_tuple=True)
        h = xq[t] @ w1.T
        a = mb.mx_fp8(mb.act_ref(h[:, :INTER], h[:, INTER:], "swigluoai", LIM, ALPHA))
        y = (a @ w2.T) * wts[t, k, None]
        rt.index_add_(0, t, y.bfloat16().float() if b16 else mb.mx_fp8(y))
    a1, b1, a2, b2 = shared_raw[layer]
    h = (xq @ deq8(a1, b1).T).bfloat16().float()
    a = mb.act_ref(h[:, :INTER], h[:, INTER:], "swigluoai", LIM, ALPHA)
    sr = (mb.mx_fp8(a.bfloat16().float()) @ deq8(a2, b2).T).bfloat16().float()
    return rt, (rt.bfloat16().float() + sr).bfloat16().float()


def gen_inputs(world, L, T, tr, p, g):
    """(x [T, H] bf16, ids [L, T, K] int32, wts [L, T, K] fp32); rows >= ``tr`` padded (ids -1, weights kept)."""
    epr, n = E // world, L * T
    x = torch.randn((T, H), device="cuda", generator=g).bfloat16()
    if n == 0:
        z = torch.zeros((L, 0, K), device="cuda")
        return x, z.int(), z
    if p["route"] == "hot":
        ids = (
            p["hot"] * epr
            + torch.rand((n, epr), device="cuda", generator=g).argsort(
                dim=-1, descending=True, stable=True
            )[:, :K]
        )
    elif p["route"] == "zipf":
        gp = torch.Generator().manual_seed(p["perm"])
        perm = torch.randperm(E, generator=gp).cuda()
        pz = 1.0 / torch.arange(1, E + 1, device="cuda", dtype=torch.float32)
        probs = torch.empty(E, device="cuda").scatter_(0, perm, pz)
        ids = torch.multinomial(probs.expand(n, E), K, replacement=False, generator=g)
    else:
        ids = torch.rand((n, E), device="cuda", generator=g).argsort(
            dim=-1, descending=True, stable=True
        )[:, :K]
    ids = ids.to(torch.int32).view(L, T, K).clone()
    wts = (torch.randn((n, K), device="cuda", generator=g).softmax(-1) * SCALE).view(
        L, T, K
    )
    ids[:, tr:] = -1
    if p["holes"] and tr:
        hole = torch.rand((L, tr, K), device="cuda", generator=g) < 0.05
        ids[:, :tr][hole] = -1
    return x, ids.contiguous(), wts.contiguous()


def next_x(x, y, out):
    v = x.float() + y.float()
    out.copy_((v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)).bfloat16())


def diff_desc(a, b):
    """Where two equal-shape outputs (``[T, H]`` or ``[layers, T, H]``) first differ: layer, rows, columns."""
    if a.dim() == 2:
        a, b = a[None], b[None]
    d = a != b
    rows = d.any(-1)
    lay = int(rows.any(-1).nonzero()[0])
    r = rows[lay].nonzero().flatten()
    c = d[lay, r[0]].nonzero().flatten()
    mx = (a[lay].float() - b[lay].float()).abs().max().item()
    return (
        f"layer {lay}: {r.numel()} rows {r[:8].tolist()}; row {int(r[0])}: {c.numel()} cols "
        f"{c[:8].tolist()}; max |diff| {mx:.3g}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument(
        "--tokens", default="8,16,32,64,88,96,128,144,160,176,192,208,216,256,512"
    )
    ap.add_argument(
        "--modes",
        default="C",
        help="C: one instance with shared_inter= and shared_dense= (checked against A), A: big + dense shared, B: fused "
        "decode instance",
    )
    ap.add_argument("--seconds", type=float, default=200.0, help="loop budget")
    ap.add_argument("--max-steps", type=int, default=1 << 30)
    ap.add_argument(
        "--lives",
        type=int,
        default=1,
        help="build, soak and close both instances this many times on one communicator (loop time split)",
    )
    ap.add_argument(
        "--deadline",
        type=float,
        default=420.0,
        help="the loop also stops this many s after the start (a fresh JIT cache makes warmup() minutes long)",
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--p-eager", type=float, default=0.12)
    ap.add_argument(
        "--prefill-every",
        type=int,
        default=20,
        help="0: no prefill; half the prefill steps eager, half graphs",
    )
    ap.add_argument(
        "--prefill-tokens",
        default="513,16384",
        help="eager prefill: per-rank T range (a third each up to 1024, 4096, the top)",
    )
    ap.add_argument(
        "--prefill-graphs",
        default="1024,4096,16384",
        help="padded T of the prefill graphs (C, A)",
    )
    ap.add_argument(
        "--prefill-layers", type=int, default=2, help="layers in a prefill graph"
    )
    ap.add_argument("--comb-rows", default="bf16", choices=("bf16", "fp8"))
    ap.add_argument("--p-both", type=float, default=0.5)
    ap.add_argument("--p-late", type=float, default=0.08)
    ap.add_argument(
        "--route-w", default="0.8,0.15,0.05", help="uniform, zipf, hot weights"
    )
    ap.add_argument("--p-det", type=float, default=0.15)
    ap.add_argument("--p-ref", type=float, default=0.12)
    ap.add_argument("--hang-s", type=float, default=120.0)
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument(
        "--eager-before-capture",
        action="store_true",
        help="run each graph's body once eagerly before its capture (default: only warmup(), as the doc allows)",
    )
    ap.add_argument(
        "--neg",
        action="store_true",
        help="negative control: modes B and C get the next layer's weights (A != B / C and their reference must fail)",
    )
    args = ap.parse_args()

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])
    epr, L = E // world, args.layers
    tokens = sorted({int(v) for v in args.tokens.split(",")}, reverse=True)
    pf_lo, pf_hi = (int(v) for v in args.prefill_tokens.split(","))
    modes = list(args.modes)
    # C's calls run as A too (its check): A's instance exists whenever C does
    run_modes = sorted(set(modes) | ({"A"} if "C" in modes else set()), key="CAB".index)
    pf_tokens = sorted(
        {int(v) for v in args.prefill_graphs.split(",") if v} - set(tokens),
        reverse=True,
    )
    LP = min(args.prefill_layers, args.layers)
    if "A" not in run_modes:  # B only: no prefill graphs
        pf_tokens = []
    route_w = [float(v) for v in args.route_w.split(",")]
    t_start = time.time()

    def log(*a):
        if rank == 0:
            print(*a, flush=True)

    shape = dict(experts=E, topk=K, hidden=H, small=512, comb_rows=args.comb_rows)
    vmm = (
        MegaMoeOp.vmm_bytes_for(world, **shape, m_max=16384)
        + (
            MegaMoeOp.vmm_bytes_for(world, **shape, m_max=512, shared_inter=INTER)
            if "B" in modes
            else 0
        )
        + (
            MegaMoeOp.vmm_bytes_for(world, **shape, m_max=16384, shared_inter=INTER)
            if "C" in modes
            else 0
        )
        + (512 << 20)
    )
    model = mb.Model(dict(NET), rank, world, seed=args.seed, keep_ref=True)
    layers, shared_raw = build_layers(model, L, epr, args.seed)
    log(
        f"SOAK world={world} layers={L} tokens={tokens} modes={modes} seed={args.seed} "
        f"per_rank_vmm={vmm >> 20} MiB setup {time.time() - t_start:.1f}s"
    )
    okw = dict(
        **shape,
        inter=INTER,
        swiglu_limit=LIM,
        act="swigluoai",
        swiglu_alpha=ALPHA,
    )
    stat = dict(
        steps=0,
        graph_steps=0,
        eager_steps=0,
        prefill_steps=0,
        calls_big_small=0,
        calls_big_prefill=0,
        calls_fus=0,
        calls_one_small=0,
        calls_one_prefill=0,
        prefill_graphs=0,
        cross=0,
        cross_tol=0,
        det=0,
        ref=0,
        zero_rows=0,
        fails=[],
    )
    vram = []
    dog = Watchdog(rank, 1800.0)
    dog.start()

    def fail(step, what, p):
        msg = f"FAIL r{rank} step {step} {what} plan={json.dumps(p)}"
        print(msg, flush=True)
        if len(stat["fails"]) < 20:
            stat["fails"].append(msg)

    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        step0, life_free, loop_s = 0, [], 0.0
        for life in range(args.lives):
            # a framework may build and close instances first (a profiling run): every life after the first
            # reuses the communicator after close()
            vram.clear()
            big = MegaMoeOp(comm, m_max=16384, **okw)
            fus = (
                MegaMoeOp(comm, m_max=512, shared_inter=INTER, **okw)
                if "B" in modes
                else None
            )
            one = (
                MegaMoeOp(comm, m_max=16384, shared_inter=INTER, **okw)
                if "C" in modes
                else None
            )
            ops = [op for op in (big, fus, one) if op is not None]
            by_mode = dict(A=big, B=fus, C=one)

            def small_path(m, mt):
                """Whether mode ``m``'s call of ``max_tokens`` ``mt`` takes its op's small path (BF16 rows)."""
                return mt <= by_mode[m]._small_top

            for op in ops:
                op.self_test()
                op.warmup(expert_weights=layers[0])
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            fr = [None] * world
            dist.all_gather_object(fr, torch.cuda.mem_get_info()[0] >> 20)
            log(
                f"SOAK life {life} ops ready {time.time() - t_start:.1f}s; comb_rows {big.comb_rows}; free MiB per rank {fr}"
            )

            def dense(layer, x):
                sw = layers[layer].shared
                return ar.shared_expert(x, sw.w1, sw.w1_scale, sw.w2, sw.w2_scale)

            def call(mode, layer, x, wts, ids, mt, out=None, rt=None):
                """Mode A: big + dense shared into ``out`` (routed into ``rt``); mode B: fused into ``out``; mode C: one
                instance with ``shared_dense=`` into ``out``."""
                w = layers[(layer + 1) % L if args.neg and mode in "BC" else layer]
                if mode == "B":
                    y = fus(x, wts, ids, expert_weights=w, out=out, max_tokens=mt)
                    return y, None
                if mode == "C":
                    y = one(
                        x, wts, ids, expert_weights=w, out=out, max_tokens=mt,
                        shared_dense=lambda xx, layer=layer: dense(layer, xx),
                    )  # fmt: skip
                    return y, None
                r = big(x, wts, ids, expert_weights=w, out=rt, max_tokens=mt)
                if x.shape[0] == 0:
                    return (r if out is None else out.copy_(r)), r
                return torch.add(r, dense(layer, x), out=out), r

            # --- graphs: one per (mode, padded T), all layers (prefill T: LP), largest T first, one pool -------
            pool = torch.cuda.graph_pool_handle()
            slots = {}
            plan_T = sorted(
                [(T, L) for T in tokens] + [(T, LP) for T in pf_tokens], reverse=True
            )
            for i, (T, nl) in enumerate(plan_T):
                s = dict(
                    ids=torch.full((nl, T, K), -1, dtype=torch.int32, device="cuda"),
                    wts=torch.zeros((nl, T, K), device="cuda"),
                    m={},
                    nl=nl,
                    pf=T in pf_tokens,
                )
                for m in run_modes:
                    if m == "B" and T > 512:
                        continue
                    b = dict(
                        X=torch.zeros((nl, T, H), dtype=torch.bfloat16, device="cuda"),
                        y=torch.zeros((nl, T, H), dtype=torch.bfloat16, device="cuda"),
                        rt=(
                            torch.zeros((nl, T, H), dtype=torch.bfloat16, device="cuda")
                            if m == "A"
                            else None
                        ),
                    )

                    def body(m=m, b=b, s=s, T=T, nl=nl, own=i % 2 == 0):
                        # own: out= into the static buffers; else (every other T) the op's buffer, copied out
                        for layer in range(nl):
                            rt = None if b["rt"] is None else b["rt"][layer]
                            y, r = call(
                                m,
                                layer,
                                b["X"][layer],
                                s["wts"][layer],
                                s["ids"][layer],
                                T,
                                out=b["y"][layer] if own else None,
                                rt=rt if own else None,
                            )
                            if not own:
                                if rt is not None:
                                    rt.copy_(r)
                                b["y"][layer].copy_(y)
                            if layer + 1 < nl:
                                next_x(b["X"][layer], b["y"][layer], b["X"][layer + 1])

                    if args.eager_before_capture:
                        body()  # collective
                    elif m in "AC":
                        # aiter / Triton at this M; the op itself only had warmup()
                        dense(0, b["X"][0])
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        body()
                    b["g"] = g
                    s["m"][m] = b
                slots[T] = s
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.empty_cache()
            vram.append(
                ("setup", torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0])
            )
            log(
                f"SOAK graphs captured {sum(len(s['m']) for s in slots.values())} (prefill T {pf_tokens}, "
                f"{LP} layers) ({time.time() - t_start:.1f}s); "
                f"allocated {vram[0][1] >> 20} MiB free {vram[0][2] >> 20} MiB"
            )

            def check_ref(p, tag, layer, x, ids, wts, y, rt, small):
                """``small``: the call took the op's small path (BF16 rows)."""
                b16 = big.comb_rows == "bf16" and not small  # big path, bf16 rows
                rt_ref, ref = reference(
                    model, shared_raw, layer, epr, x, ids, wts, small or b16
                )
                tol = mb.SMALL_ROW_TOL if small else mb.ROW_TOL
                l2 = {}
                if not small and not b16 and x.shape[0]:
                    # FP8 rows: a merged row is rounded once from its sum (the op worker's with_merges), which moves
                    # it by about its own rounding: relL2 L2_TOL + the reference's FP8 rounding
                    r16 = reference(model, shared_raw, layer, epr, x, ids, wts, True)
                    for nm, a, b in (("y", ref, r16[1]), ("routed", rt_ref, r16[0])):
                        l2[nm] = wk.L2_TOL + float(
                            (a - b).norm() / b.norm().clamp_min(1e-30)
                        )
                stat["ref"] += 1
                for nm, out, want in (("y", y, ref), ("routed", rt, rt_ref)):
                    if out is None:
                        continue
                    if b16:  # the op worker's rule for bf16 rows on the big path
                        r = wk.check(out, want, wk.B16_ROW_TOL, l2=wk.B16_L2_TOL)
                    elif nm in l2:
                        r = wk.check(out, want, tol, l2=l2[nm])
                    else:
                        r = mb.check(out, want, tol)
                    ok, nbad, mx, rel = r[:4]
                    if not ok:
                        fail(
                            p["step"],
                            f"{tag} {nm} vs reference, layer {layer}: bad_rows {nbad} max_row {mx} relL2 {rel} "
                            f"(limit {l2.get(nm, 'bench')})",
                            p,
                        )

            def ncalls(m, small=True):
                if m == "B":
                    return "calls_fus"
                return ("calls_big_" if m == "A" else "calls_one_") + (
                    "small" if small else "prefill"
                )

            def cross(p, tag, ys, mt):
                """Every mode's output == mode A's, bit for bit; ``ys``: mode -> output (several tensors: all). With FP8
                rows, where A takes the big path and the other the small one (``_SMALL_TO``), A's rows are FP8 and the
                other's BF16: their first layer within the reference's tolerance (later ones have other inputs).
                """
                if "A" not in ys:
                    return
                for m, y in ys.items():
                    if m == "A":
                        continue
                    if big.comb_rows == "fp8" and small_path(m, mt) != small_path(
                        "A", mt
                    ):
                        a, o = ys["A"][0], y[0]
                        a, o = (a[0], o[0]) if a.dim() == 3 else (a, o)
                        stat["cross_tol"] += 1
                        ok, nbad, mx, rel = wk.check(o, a, wk.ROW_TOL, l2=FP8_X_L2)[:4]
                        if not ok:
                            fail(
                                p["step"],
                                f"{tag} A ~ {m} (FP8 rows against BF16 rows): bad_rows {nbad} max_row {mx} relL2 {rel}",
                                p,
                            )
                        continue
                    stat["cross"] += 1
                    for a, o in zip(ys["A"], y):
                        if not torch.equal(a, o):
                            fail(p["step"], f"{tag} A != {m}: {diff_desc(a, o)}", p)
                            break

            def run_graph(p, g):
                """A burst of graphs (distinct padded T) launched back to back, then one sync, then the checks."""
                step = p["step"]
                runs = []
                for j, T in enumerate(p["T"]):
                    s, tr = slots[T], p["tr"][j][rank]
                    x0, ids, wts = gen_inputs(world, s["nl"], T, tr, p, g)
                    s["ids"].copy_(ids)
                    s["wts"].copy_(wts)
                    ms = [m for m in p["modes"] if m in s["m"]]
                    for m in ms:
                        b = s["m"][m]
                        b["X"][0].copy_(x0)
                        if p["late"] == rank and j == 0:
                            torch.cuda._sleep(
                                40_000_000
                            )  # this rank's GPU starts ~20 ms late
                        b["g"].replay()
                        stat[ncalls(m, T <= 512)] += s["nl"]
                    stat["prefill_graphs"] += s["pf"] * len(ms)
                    runs.append((T, s, tr, ms))
                torch.cuda.synchronize()
                # the reference: on the burst's prefill T if it has one
                jref = next((j for j, (_, s, _, _) in enumerate(runs) if s["pf"]), 0)
                for j, (T, s, tr, ms) in enumerate(runs):
                    tag = f"graph T={T} rows={tr} late={p['late']}"
                    for m in ms:
                        b = s["m"][m]
                        if not bool(torch.isfinite(b["y"]).all()):
                            fail(step, f"{tag} {m} non-finite output", p)
                        if m == "A" and tr < T:
                            stat["zero_rows"] += 1
                            nz = (b["rt"][:, tr:] != 0).any(-1)
                            if bool(nz.any()):
                                fail(
                                    step,
                                    f"{tag} A padded rows not 0: {int(nz.sum())}",
                                    p,
                                )
                    cross(p, tag, {m: (s["m"][m]["y"], s["m"][m]["X"]) for m in ms}, T)
                    m0 = ms[-1]
                    b = s["m"][m0]
                    if p["det"]:
                        y0 = b["y"].clone()
                        b["g"].replay()
                        torch.cuda.synchronize()
                        stat["det"] += 1
                        stat[ncalls(m0, T <= 512)] += s["nl"]
                        if not torch.equal(y0, b["y"]):
                            fail(
                                step,
                                f"{tag} {m0} replay differs: {diff_desc(y0, b['y'])}",
                                p,
                            )
                    if p["ref"] >= 0 and j == jref:
                        lr = p["ref"] % s["nl"]
                        check_ref(
                            p,
                            f"{tag} {m0}",
                            lr,
                            b["X"][lr],
                            s["ids"][lr],
                            s["wts"][lr],
                            b["y"][lr],
                            None if b["rt"] is None else b["rt"][lr],
                            small_path(m0, T),
                        )

            def run_eager(p, tr, g):
                step, layer = p["step"], p["layer"]
                mt = p.get("mt", max(p["tr"]))
                small = mt <= 512
                x, ids, wts = gen_inputs(world, 1, tr, tr, p, g)
                ids, wts = ids[0], wts[0]
                tag = f"{p['kind']} T={tr} max_tokens={mt} late={p['late']}"

                def run1(m):
                    o = r = None
                    if p.get("out"):
                        o = torch.empty((tr, H), dtype=torch.bfloat16, device="cuda")
                        r = torch.empty_like(o)
                    y, rt = call(m, layer, x, wts, ids, mt, out=o, rt=r)
                    stat[ncalls(m, small)] += 1
                    return y.clone(), None if rt is None else rt.clone()

                if p["late"] == rank:
                    torch.cuda._sleep(40_000_000)
                outs = {m: run1(m) for m in p["modes"]}
                torch.cuda.synchronize()
                for m, (y, rt) in outs.items():
                    if not bool(torch.isfinite(y).all()):
                        fail(step, f"{tag} {m} non-finite output", p)
                if tr:
                    cross(p, tag, {m: (y,) for m, (y, _) in outs.items()}, mt)
                m0 = p["modes"][-1]
                if p["det"]:
                    y2, _ = run1(m0)
                    torch.cuda.synchronize()
                    stat["det"] += 1
                    if not torch.equal(y2, outs[m0][0]):
                        fail(
                            step,
                            f"{tag} {m0} repeat differs: {diff_desc(outs[m0][0], y2)}",
                            p,
                        )
                if p["ref"] >= 0:
                    check_ref(
                        p,
                        f"{tag} {m0}",
                        layer,
                        x,
                        ids,
                        wts,
                        *outs[m0],
                        small_path(m0, mt),
                    )

            # --- loop --------------------------------------------------------------------------------
            dog.limit = args.hang_s
            t_loop, step = time.time(), step0
            while step < args.max_steps:
                # collective: rank 0's clock, or any rank's failure with --stop-on-fail
                stop = torch.tensor(
                    [
                        int(
                            rank == 0
                            and (
                                time.time() - t_loop > args.seconds / args.lives
                                or time.time() - t_start > args.deadline
                            )
                        ),
                        int(bool(stat["fails"]) and args.stop_on_fail),
                    ]
                )
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if bool(stop.any()):
                    break
                rnd = random.Random(args.seed * 1_000_003 + step)

                def tr_graph(T):  # a rank's real rows in a graph of padded T
                    u = rnd.random()
                    if u < 0.06:
                        return 0
                    return T if u < 0.5 else 8 * rnd.randint(1, max(1, T // 8))

                def tr_prefill():  # a third each up to 1024, up to 4096, up to the top
                    bands = [
                        (max(lo, pf_lo), min(hi, pf_hi))
                        for lo, hi in ((0, 1024), (1025, 4096), (4097, 1 << 30))
                    ]
                    lo, hi = rnd.choice([v for v in bands if v[0] <= v[1]])
                    return rnd.randint(lo, hi)

                p = dict(step=step)
                if (
                    args.prefill_every
                    and step % args.prefill_every == args.prefill_every - 1
                ):
                    p["kind"] = "prefill"
                elif rnd.random() < args.p_eager:
                    p["kind"] = "eager"
                else:
                    p["kind"] = "graph"
                p["route"] = rnd.choices(("uniform", "zipf", "hot"), route_w)[0]
                p["hot"], p["perm"] = rnd.randrange(world), rnd.randrange(1 << 30)
                p["holes"] = rnd.random() < 0.1
                both = rnd.random() < args.p_both and len(modes) > 1
                ms = set(rnd.sample(modes, 2) if both else [rnd.choice(modes)])
                ms |= {"A"} if "C" in ms else set()  # C's check
                # the last mode gets the repeat and the reference: C when it runs
                last = "C" if "C" in ms else rnd.choice(sorted(ms))
                p["modes"] = [m for m in "AB" if m in ms and m != last] + [last]
                # the big path: no B (m_max 512)
                big_modes = [m for m in p["modes"] if m != "B"] or (
                    ["A"] if "A" in run_modes else []
                )
                p["det"] = rnd.random() < args.p_det
                p["ref"] = rnd.randrange(L) if rnd.random() < args.p_ref else -1
                p["layer"] = rnd.randrange(L)
                p["late"] = rnd.randrange(world) if rnd.random() < args.p_late else -1
                if p["kind"] == "graph":
                    nb = (
                        1
                        if rnd.random() < 0.75
                        else rnd.randint(2, min(4, len(tokens)))
                    )
                    p["T"] = rnd.sample(tokens, nb)  # a burst of distinct padded T
                    p["tr"] = [[tr_graph(T) for _ in range(world)] for T in p["T"]]
                elif p["kind"] == "eager":
                    if rnd.random() < 0.03:
                        p["tr"] = [0] * world
                    else:
                        p["tr"] = [
                            0 if rnd.random() < 0.12 else rnd.randint(1, 512)
                            for _ in range(world)
                        ]
                    p["out"] = rnd.random() < 0.5
                    u = rnd.random()
                    if (
                        u < 0.3
                    ):  # max_tokens above every rank's T (a padded DP batch size)
                        p["mt"] = min(512, max(p["tr"]) + rnd.randint(0, 64))
                    elif (
                        u < 0.4
                    ):  # max_tokens past the small cap: the big path with decode T
                        p["mt"] = rnd.randint(513, 2048)
                        p["modes"] = big_modes
                else:
                    p["modes"] = big_modes
                    if (
                        p["route"] == "hot"
                    ):  # all prefill rows on one rank: not a serving pattern
                        p["route"] = "uniform"
                    p["late"] = rnd.randrange(world) if rnd.random() < 0.25 else -1
                    if pf_tokens and rnd.random() < 0.5:
                        # graphs: one prefill T and 0-3 decode T, back to back, one sync
                        p["T"] = rnd.sample(tokens, rnd.randint(0, min(3, len(tokens))))
                        p["T"].insert(
                            rnd.randint(0, len(p["T"])), rnd.choice(pf_tokens)
                        )
                        p["tr"] = [[tr_graph(T) for _ in range(world)] for T in p["T"]]
                    else:
                        if rnd.random() < 0.3:  # even
                            p["tr"] = [tr_prefill()] * world
                        else:
                            p["tr"] = [tr_prefill() for _ in range(world)]
                        if (
                            rnd.random() < 0.25
                        ):  # empty or short ranks (one keeps its prefill)
                            for _ in range(rnd.randint(1, world - 1)):
                                p["tr"][rnd.randrange(world)] = (
                                    0 if rnd.random() < 0.5 else rnd.randint(1, 600)
                                )
                        if rnd.random() < 0.2:  # max_tokens above every rank's T
                            p["mt"] = min(16384, max(p["tr"]) + rnd.randint(1, 256))
                        p["out"] = rnd.random() < 0.5
                    p["ref"] = p["layer"] if rnd.random() < 0.5 else -1
                if not p["modes"]:
                    step += 1
                    continue
                dog.beat(f"step {step} plan={json.dumps(p)}")
                g = torch.Generator(device="cuda").manual_seed(
                    args.seed * 7919 + step * 131 + rank
                )
                try:
                    if "T" in p:
                        run_graph(p, g)
                    else:
                        run_eager(p, p["tr"][rank], g)
                except (
                    Exception
                ) as ex:  # the peers wait in the kernel: report and leave
                    print(
                        f"EXCEPTION r{rank} step {step}: {type(ex).__name__}: {ex} plan={json.dumps(p)}",
                        flush=True,
                    )
                    os._exit(43)
                stat["steps"] += 1
                stat[p["kind"] + "_steps"] += 1
                if step % 100 == 99:
                    torch.cuda.empty_cache()
                    vram.append(
                        (
                            f"step{step}",
                            torch.cuda.memory_allocated(),
                            torch.cuda.mem_get_info()[0],
                        )
                    )
                    log(
                        f"SOAK step {step + 1} t={time.time() - t_loop:.0f}s "
                        f"calls one {stat['calls_one_small']}+{stat['calls_one_prefill']} "
                        f"big {stat['calls_big_small']}+{stat['calls_big_prefill']} fus {stat['calls_fus']} "
                        f"alloc {vram[-1][1] >> 20} free {vram[-1][2] >> 20} MiB fails {len(stat['fails'])}"
                    )
                step += 1
            torch.cuda.synchronize()
            dog.beat("end")
            torch.cuda.empty_cache()
            vram.append(
                ("end", torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0])
            )
            st = {}
            for nm, op in (("big", big), ("fus", fus), ("one", one)):
                if op is None:
                    continue
                try:
                    st[nm] = op.stats()
                except Exception as ex:  # local: report, keep going
                    st[nm] = {"error": f"{type(ex).__name__}: {ex}"}
            dist.barrier()
            loop_s += time.time() - t_loop
            for s in slots.values():
                for b in s["m"].values():
                    del b["g"]
            for op in ops:
                op.close()
            ops.clear()
            by_mode.clear()
            torch.cuda.synchronize()
            slots.clear()
            torch.cuda.empty_cache()
            f_nogc = torch.cuda.mem_get_info()[0]
            big = fus = one = None  # drop the closed instances
            gc.collect()  # the closed instances' tensors go with the objects (reference cycles)
            torch.cuda.empty_cache()
            life_free.append(torch.cuda.mem_get_info()[0])
            fr = [None] * world
            dist.all_gather_object(fr, (f_nogc >> 20, life_free[-1] >> 20))
            log(
                f"SOAK life {life} closed: free MiB per rank (before gc, after gc) {fr}"
            )
            dog.limit, step0 = 1800.0, step

    # --- summary --------------------------------------------------------------------------------
    # VRAM baseline: the first checkpoint in the loop (100 steps: every kind of call and check has run once)
    base = vram[1] if len(vram) > 2 else vram[0]
    rest = vram[vram.index(base) :]
    mib = 1 << 20
    mine = dict(
        rank=rank,
        **{k: v for k, v in stat.items() if k != "fails"},
        fails=stat["fails"],
        warm_alloc_mib=round((base[1] - vram[0][1]) / mib, 1),
        alloc_drift_mib=round((max(v[1] for v in rest) - base[1]) / mib, 1),
        free_drift_mib=round((base[2] - min(v[2] for v in rest)) / mib, 1),
        free_last_half_mib=round((rest[len(rest) // 2][2] - rest[-1][2]) / mib, 1),
        op_stats=st,
        closed_free_mib=[round(v / mib) for v in life_free],
    )
    gat = [None] * world
    dist.all_gather_object(gat, mine)
    if rank == 0:
        nfail = sum(len(v["fails"]) for v in gat)
        bad_stats = [
            v["rank"]
            for v in gat
            if any(s.get("misplaced_rows", 0) for s in v["op_stats"].values())
        ]
        vram_bad = [
            v["rank"]
            for v in gat
            if v["alloc_drift_mib"] > 1 or v["free_drift_mib"] > 64
        ]
        summ = dict(
            world=world,
            modes=args.modes,
            comb_rows=args.comb_rows,
            layers=L,
            seed=args.seed,
            loop_s=round(loop_s, 1),
            steps=gat[0]["steps"],
            graph_steps=gat[0]["graph_steps"],
            eager_steps=gat[0]["eager_steps"],
            prefill_steps=gat[0]["prefill_steps"],
            layer_calls_per_rank=dict(
                one_small=gat[0]["calls_one_small"],
                one_prefill=gat[0]["calls_one_prefill"],
                big_small=gat[0]["calls_big_small"],
                big_prefill=gat[0]["calls_big_prefill"],
                fus=gat[0]["calls_fus"],
                prefill_graphs=gat[0]["prefill_graphs"],
            ),
            checks_per_rank=dict(
                cross=gat[0]["cross"],
                cross_tol=gat[0]["cross_tol"],
                det=gat[0]["det"],
                ref=gat[0]["ref"],
                zero=gat[0]["zero_rows"],
            ),
            fails=nfail,
            misplaced_ranks=bad_stats,
            vram_drift_ranks=vram_bad,
            warm_alloc_mib=max(v["warm_alloc_mib"] for v in gat),
            alloc_drift_mib=max(v["alloc_drift_mib"] for v in gat),
            free_drift_mib=max(v["free_drift_mib"] for v in gat),
            free_last_half_mib=max(v["free_last_half_mib"] for v in gat),
            lives=args.lives,
            closed_free_drop_mib=max(
                v["closed_free_mib"][0] - min(v["closed_free_mib"]) for v in gat
            ),
            p2p_rows=sum(
                s.get("p2p_rows", 0) for v in gat for s in v["op_stats"].values()
            ),
        )
        print("SOAK SUMMARY " + json.dumps(summ), flush=True)
        for v in gat:
            for f in v["fails"][:3]:
                print(f, flush=True)
        ok = nfail == 0 and not bad_stats and not vram_bad
        print("SOAK PASS" if ok else "SOAK FAIL", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
