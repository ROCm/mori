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
"""MegaMoE small path probe: aiter's small-input kernel through ``SmallPath`` on our cco window.

torchrun --nproc_per_node=8 tests/python/cco/mm_small_probe.py --kmod aiter|vendored --coh N [--cases abcdef]

Cases:
  a  functional: uniform T 0,1,2,3,5,8,16,64,256; uneven [256,1,0,17,3,0,128,5] rotated over 3 calls; hot 256;
     minus1 128. bf16-row reference (the worker's, without MX fp8 on each expert row), per-row error <= --row-tol.
  b  stress: --stress back-to-back calls, no host sync, T_r = hash(j, r) % 17, rank j % 8 sleeps ~2 ms; every
     output cloned and checked at the end.
  c  slot audit: 20 eager calls (incl. hot 256); after each, the srcmap / wts half of the launch's parity holds
     exactly the expected (src * cap + t) | (k << 24) set per expert (per (expert, source) with local_counts),
     with matching weights, and the launch's counter half is zero again.
  d  graph: captured at T=1 and at the uneven set, 3 replays with fresh inputs, eager calls of other T between.
  e  close + rebuild: close the SmallPath and the op, build both again in this process, 3 calls at T=16.
  f  A/B vs aiter small_m31 (aiter_arm.py): graph replays at --ab-tokens, --rounds x --replays, slowest rank's
     median, warm and cold (--flush-mb list); arm order alternates per round.
  m  mixed: small and big-path calls interleaved on one op, no host sync, the last rank late on call 2 (big T
     values whose fused kernels earlier runs compiled: 0, 1, 4/5, 16/17, 64, 128, 256).
  x  bit-exactness: a second SmallPath with the other kernel module on the same op; outputs compared bit for bit
     (eager, buckets 1 / 8 / 64, uniform + uneven + hot). Needs both modules.
  k  knob A/B: one SmallPath per --arms entry on the same op, built (and its kernels loaded) in arm
     order (--arms-rev: reversed); per arm a functional check at --ab-tokens + uneven (--k-check), then graph
     replays at --ab-tokens, warm and cold, arms interleaved per round (order alternating), slowest rank's
     median; reports the median of rounds and the median of per-round differences against the first arm.
     --arms "name:spec|name:spec": spec items ';'-separated: 'k=v' (every bucket), 'b:k=v' (bucket b),
     'b:@s' (bucket b takes bucket s's kwargs wholesale, then the arm's other items), 'T3=8' (T=3 runs bucket 8),
     'coh=N' (this arm's cache scope instead of --coh).
  q  chain A/B: per --arms entry, bit-exactness vs the first arm (eager, --ab-tokens + 0 + uneven), then
     graphs of 1 and --p-chain back-to-back calls per arm, interleaved per round; per-extra-call time per arm and
     the median per-round difference vs the first arm (QCHAIN lines).
  g  memory A/B: --g-arms built in order (SmallPaths by kernel module and window memory, aiter's layer), one
     weight set a chain layer unless 'w=own' (aiter's tensors must equal the op's bytes); per T eager outputs
     bit-compared with the first arm (each SmallPath arm has its own output), then --g-chain call graphs timed
     with the arm order alternating per round (GAB lines; r = median per-round ratio vs --g-ref).
Prints ``PROBE {json}`` lines from rank 0 and ``PROBE_SUMMARY``.
"""

from __future__ import annotations

import argparse
import ast
import faulthandler
import json
import os
import sys
import time

NETS = dict(
    m3=dict(
        hidden=6144,
        inter=3072,
        experts=128,
        topk=4,
        swiglu_limit=7.0,
        act="swigluoai",
        swiglu_alpha=1.702,
    ),
    flash=dict(
        hidden=5120,
        inter=2304,
        experts=384,
        topk=6,
        swiglu_limit=10.0,
        act="silu",
        swiglu_alpha=1.702,
    ),
    v4_pro=dict(
        hidden=7168,
        inter=3072,
        experts=384,
        topk=6,
        swiglu_limit=10.0,
        act="silu",
        swiglu_alpha=1.702,
    ),
)
NET = NETS["m3"]
UNEVEN = (256, 1, 0, 17, 3, 0, 128, 5)
N_SETS = 8


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--kmod", choices=("aiter", "vendored"), default="aiter")
    p.add_argument("--coh", type=int, default=0)
    p.add_argument(
        "--net",
        choices=tuple(NETS),
        default="m3",
        help="m3; flash / v4_pro (DeepSeek V4, routed)",
    )
    p.add_argument("--cases", default="abcdef")
    p.add_argument("--m-max", type=int, default=256)
    p.add_argument("--cap", type=int, default=256, choices=(256, 512))
    p.add_argument(
        "--knobs",
        default="",
        help="compile-kwarg overrides, ';'-separated: 'local_counts=1' (every bucket), '1:tok_done=0'",
    )
    p.add_argument("--row-tol", type=float, default=0.02)
    p.add_argument("--stress", type=int, default=200)
    p.add_argument("--ab-tokens", default="0,1,4,16,64,256")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument(
        "--flush-mb",
        default="0,1024",
        help="A/B per value: 0 = warm, N = write N MiB before each replay",
    )
    p.add_argument(
        "--aiter-first",
        action="store_true",
        help="f: build the aiter arm before the op (build order)",
    )
    p.add_argument(
        "--watchdog",
        type=int,
        default=0,
        help="dump stacks and exit after N s (0: off)",
    )
    p.add_argument(
        "--arms", default="base:", help="k: 'name:spec|name:spec' (see the docstring)"
    )
    p.add_argument(
        "--arms-rev", action="store_true", help="k: build the arms in reverse order"
    )
    p.add_argument(
        "--k-check", type=int, default=1, help="k: functional check per arm (0: off)"
    )
    p.add_argument(
        "--k-exact",
        type=int,
        default=0,
        help="k: also compare every arm's check outputs bit for bit "
        "with the first arm's",
    )
    p.add_argument(
        "--k-chain",
        type=int,
        default=0,
        help="k: per arm, graphs of 1 and N back-to-back calls (N weight "
        "copies), arms interleaved; per-extra-call time (0: off)",
    )
    p.add_argument(
        "--k-single", type=int, default=1, help="k: the single-call graph A/B (0: off)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--p-out",
        default="/tmp/mm_small_stamps",
        help="p: directory of the per-rank stamp dumps",
    )
    p.add_argument(
        "--p-sets",
        type=int,
        default=0,
        help="p: input sets rotated over the replays (0: 8)",
    )
    p.add_argument(
        "--p-stamps",
        type=int,
        default=1,
        help="p: run the stamped replays (0: only --p-chain)",
    )
    p.add_argument(
        "--p-chain-stamps",
        type=int,
        default=0,
        help="p: --p-chain on the stamps build, dumps of call N",
    )
    p.add_argument(
        "--p-variants",
        default="",
        help="p (with --p-chain-stamps): 'name:knobs|...' stamps builds in turn, "
        "dumps pchainN_<name>_* (test only; knobs of the stamps build only, e.g. front_x=1)",
    )
    p.add_argument(
        "--q-kind",
        default="uniform",
        help="q, k, p: routing of the timed inputs (uniform / hot / minus1 / zipf)",
    )
    p.add_argument(
        "--p-chain",
        type=int,
        default=0,
        help="p: also time graphs of 1 and N back-to-back calls (N weight copies), base build",
    )
    p.add_argument(
        "--g-arms",
        default="",
        help="g: 'name:spec|...', built in this order; spec items ';'-separated: 'aiter' (aiter's layer), "
        "'kmod=aiter|vendored', 'win=cco|heap|cached', 'heap=rows+scales+...' (these regions of a cco window on "
        "the heap), 'hot=OFF' (protocol words in a fresh 2 MiB block from byte OFF), 'w=shared|own', "
        "'align=N' (heap window address alignment, default 2 MiB)",
    )
    p.add_argument("--g-chain", type=int, default=8, help="g: calls a graph (0: 1)")
    p.add_argument(
        "--g-route", default="small", help="g: aiter arm route (small / small_m31)"
    )
    p.add_argument("--g-ref", default="", help="g: ratios against this arm")
    return p.parse_args(argv)


def parse_knobs(spec: str) -> dict:
    """'local_counts=1;1:tok_done=0;4:tok_done=0' -> {0: {'local_counts': 1}, 1: {...}, 4: {...}}."""
    out: dict = {}
    for item in (s.strip() for s in spec.split(";") if s.strip()):
        b, _, kv = item.rpartition(":")
        k, _, v = kv.partition("=")
        out.setdefault(int(b) if b else 0, {})[k.strip()] = ast.literal_eval(v.strip())
    return out


def parse_arms(spec: str, base_kw: dict) -> list:
    """'name:spec|...' -> [(name, knobs, tmap, coh)]; base_kw = {bucket: generated kwargs} for 'b:@s' copies."""
    arms = []
    for a in (s.strip() for s in spec.split("|") if s.strip()):
        name, _, body = a.partition(":")
        knobs, tmap, copies, rest = {}, {}, {}, []
        for it in (s.strip() for s in body.split(";") if s.strip()):
            if it.startswith(
                "E="
            ):  # MM_SMALL_KNOBS while this arm's SmallPath is built ('#' between entries)
                tmap["env"] = it[2:]
                continue
            if it.startswith("T") and it[1:].partition("=")[0].isdigit():
                t, _, b = it[1:].partition("=")
                tmap[int(t)] = int(b)
            elif ":@" in it:
                b, _, s = it.partition(":@")
                copies[int(b)] = int(s)
            else:
                rest.append(it)
        knobs = parse_knobs(";".join(rest))
        coh = knobs.get(0, {}).pop("coh", None)  # arm-level cache scope
        for (
            b,
            s,
        ) in (
            copies.items()
        ):  # wholesale copy, then every-bucket and this bucket's items on top
            src = {
                k: v
                for k, v in base_kw[s].items()
                if k not in ("swiglu_limit", "act", "num_cu")
            }
            knobs[b] = {**src, **knobs.get(0, {}), **knobs.get(b, {})}
        arms.append((name.strip(), knobs, tmap, coh))
    return arms


def parse_g_arms(spec: str) -> list:
    """'name:item;item|...' -> [(name, {key: value})]; a bare item is a flag ('aiter' -> {'aiter': '1'})."""
    out = []
    for a in (s.strip() for s in spec.split("|") if s.strip()):
        name, _, body = a.partition(":")
        opts = {}
        for it in (s.strip() for s in body.split(";") if s.strip()):
            k, _, v = it.partition("=")
            opts[k.strip()] = v.strip() or "1"
        out.append((name.strip(), opts))
    return out


def _hash(j: int, r: int) -> int:
    return ((j * 2654435761) ^ (r * 40503 + 12345)) & 0xFFFFFFFF


def main(argv=None) -> int:
    global NET
    args = parse_args(argv)
    NET = NETS[args.net]
    if args.watchdog:
        faulthandler.dump_traceback_later(args.watchdog, exit=True)

    import inspect

    import torch
    import torch.distributed as dist

    from mori.cco import Communicator, UniqueId
    from mori.cco import cco as _cco
    from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights
    from mori.ops.mega_moe.small import SmallPath, small_window_bytes

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import mega_moe_op_worker as WK  # noqa: E402  (mx_fp4 / mx_fp8: the worker's numerics)

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])
    H, I, E_ALL, K = (  # noqa: E741
        NET["hidden"],
        NET["inter"],
        NET["experts"],
        NET["topk"],
    )  # noqa: E741
    epr, cap = E_ALL // world, args.cap
    tol = args.row_tol
    results = []

    def log(*a):
        if rank == 0:
            print(*a, flush=True)

    def emit(case, ok, **kw):
        rec = dict(case=case, ok=bool(ok), **kw)
        results.append(rec)
        log("PROBE " + json.dumps(rec, default=str))
        log(f"  {case}: {'PASS' if ok else 'FAIL'}")

    def kmod_of(name):
        if name == "aiter":
            from aiter.ops.flydsl.kernels.mega_moe import mega_moe_small_m as m
        else:
            from mori.ops.mega_moe._vendor.small import kernel as m
        return m

    # --- model (the worker's recipe: seed + 1000 + rank; raw MX fp4 kept for the aiter arm) --------------

    class Model:
        def __init__(self, seed=0):
            g = torch.Generator(device="cuda").manual_seed(seed + 1000 + rank)
            q1, s1, q2, s2, self.w1, self.w2 = [], [], [], [], [], []
            for _ in range(epr):
                w1 = torch.randn((2 * I, H), device="cuda", generator=g) * H**-0.25
                w2 = torch.randn((H, I), device="cuda", generator=g) * I**-0.25
                a, b, c = WK.mx_fp4(w1)
                q1.append(a), s1.append(b), self.w1.append(c.float())
                a, b, c = WK.mx_fp4(w2)
                q2.append(a), s2.append(b), self.w2.append(c.float())
            self.raw = dict(
                w1=torch.stack(q1),
                w1_scale=torch.stack(s1),
                w2=torch.stack(q2),
                w2_scale=torch.stack(s2),
            )
            self.packed = preshuffle_weights(
                torch.stack(q1), torch.cat(s1), torch.stack(q2), torch.cat(s2)
            )

        @staticmethod
        def inputs(src, tokens, salt, kind="uniform"):
            # the worker's Model.inputs
            g = torch.Generator(device="cuda").manual_seed(7919 * salt + src)
            x = torch.randn((tokens, H), device="cuda", generator=g).to(torch.bfloat16)
            scores = torch.randn(
                (tokens, epr if kind == "hot" else E_ALL), device="cuda", generator=g
            )
            w, ids = torch.topk(scores, K, dim=-1)
            if (
                kind == "zipf" and tokens
            ):  # the bench's: zipf(1.0), hot order shared by the ranks, per salt
                perm = torch.randperm(
                    E_ALL, generator=torch.Generator().manual_seed(104729 * salt + 17)
                ).cuda()
                zp = 1.0 / torch.arange(
                    1, E_ALL + 1, device="cuda", dtype=torch.float32
                )
                zp = torch.empty(E_ALL, device="cuda").scatter_(0, perm, zp)
                ids = torch.multinomial(
                    zp.expand(tokens, E_ALL), K, replacement=False, generator=g
                )
            ids = ids.to(torch.int32)
            if kind == "minus1":
                drop = torch.rand((tokens, K), device="cuda", generator=g) < 0.3
                drop[::7] = True
                ids = torch.where(drop, torch.full_like(ids, -1), ids)
            return x.contiguous(), ids.contiguous(), w.softmax(-1).contiguous()

        def reference(self, tokens, salt, kind="uniform", rows="bf16"):
            """This rank's rows: MX fp8 input and activation; fp32 expert rows (the small path sums BF16 rows), or
            MX fp8 ones with ``rows="fp8"`` (the big path's three rounding points, the worker's reference).
            """
            lim, alpha = NET["swiglu_limit"], NET["swiglu_alpha"]
            tmax = max(max(tokens), 1)
            out = torch.zeros((world, tmax, H), device="cuda")
            ins = [self.inputs(src, tokens[src], salt, kind) for src in range(world)]
            for le in range(epr):
                ge = rank * epr + le
                for src, (x, ids, wts) in enumerate(ins):
                    t, k = (ids == ge).nonzero(as_tuple=True)
                    if t.numel() == 0:
                        continue
                    h = WK.mx_fp8(x[t].float()) @ self.w1[le].T
                    gate, up = h[:, :I].clamp(max=lim), h[:, I:].clamp(-lim, lim)
                    if NET["act"] == "silu":
                        act = WK.mx_fp8(torch.nn.functional.silu(gate) * up)
                    else:
                        act = WK.mx_fp8(gate * torch.sigmoid(alpha * gate) * (up + 1.0))
                    y = (act @ self.w2[le].T) * wts[t, k, None]
                    out[src].index_add_(0, t, WK.mx_fp8(y) if rows == "fp8" else y)
            host = out.cpu()
            dist.all_reduce(host)
            return host[rank, : tokens[rank]].cuda()

    def check(out, ref, row_tol=None):
        row_tol = tol if row_tol is None else row_tol
        out, ref = out.float(), ref.float()
        if out.shape != ref.shape:
            return [False, -2, None, None]
        if out.numel() == 0:
            return [True, 0, 0.0, 0.0]
        if not torch.isfinite(out).all():
            return [False, -1, None, None]
        zero = ref.norm(dim=1) == 0
        err = (out - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)
        err = torch.where(zero, out.abs().amax(dim=1), err)
        bad = int((err > row_tol).sum())
        rel = float((out - ref).norm() / ref.norm().clamp_min(1e-6))
        return [bad == 0, bad, round(float(err.max()), 5), round(rel, 5)]

    def gather(r):
        gat = [None] * world
        dist.all_gather_object(gat, r)
        return gat

    def verdict(label, rs, extra=None):
        """rs: this rank's list of [ok, bad, maxerr, rel]; all ranks gathered."""
        gat = gather(rs)
        ok = all(r[0] for g in gat for r in g)
        worst = max((r[2] or 0.0) for g in gat for r in g) if gat[0] else 0.0
        rel = max((r[3] or 0.0) for g in gat for r in g) if gat[0] else 0.0
        bad = [
            (i, j, r[1]) for i, g in enumerate(gat) for j, r in enumerate(g) if not r[0]
        ][:8]
        emit(label, ok, max_row_err=worst, relL2=rel, bad=bad, **(extra or {}))
        return ok

    def sync():
        torch.cuda.synchronize()
        dist.barrier()

    # --- build --------------------------------------------------------------------------------------------

    knobs = parse_knobs(args.knobs)
    from mori.ops.mega_moe._vendor.small import config as scfg

    lay = (world, epr, H, I, K)
    eff = {
        b: scfg.kernel_kwargs(
            cap, b, swiglu_limit=NET["swiglu_limit"], act=NET["act"], layout=lay
        )
        for b in scfg.buckets(cap, lay)
    }
    arm_list = (
        parse_arms(args.arms, eff) if ("k" in args.cases or "q" in args.cases) else []
    )
    g_specs = parse_g_arms(args.g_arms) if "g" in args.cases else []
    n_win = len(arm_list) + sum(
        1 for _, o in g_specs if "aiter" not in o and o.get("win", "cco") != "heap"
    )
    kmod = kmod_of(args.kmod)
    t0 = time.time()
    model = Model(args.seed)
    op_sig = inspect.signature(MegaMoeOp.__init__).parameters
    op_kw = dict(
        experts=E_ALL,
        topk=K,
        hidden=H,
        inter=I,
        m_max=args.m_max,
        **{
            (
                "expert_weights"
                if "expert_weights" in inspect.signature(MegaMoeOp.__init__).parameters
                else "weights"
            ): model.packed
        },
        swiglu_limit=NET["swiglu_limit"],
        act=NET["act"],
        swiglu_alpha=NET["swiglu_alpha"],
    )
    if "small" in op_sig:
        op_kw["small"] = 0  # the probe builds its own SmallPaths
    wb = MegaMoeOp.window_bytes_for(
        world, experts=E_ALL, topk=K, hidden=H, m_max=args.m_max
    )
    vmm = (
        wb
        + small_window_bytes(cap, world=world, epr=epr, topk=K, hidden=H) * (1 + n_win)
        + (512 << 20)
    )
    log(
        f"PROBE_START kmod={args.kmod} ({kmod.__name__}) coh={args.coh} cap={cap} m_max={args.m_max} "
        f"knobs={knobs} cases={args.cases} uncached={_cco.window_uncached()} vmm={vmm >> 20} MiB "
        f"flush_l2_on_free={os.environ.get('MORI_FLUSH_L2_ON_UNCACHED_FREE')} model {time.time() - t0:.1f}s"
    )

    def build_aiter():
        import aiter_arm  # noqa: E402

        t1 = time.time()
        f = aiter_arm.make_aiter_layer(
            rank=rank,
            world=world,
            net=dict(NET),
            m_max=args.m_max,
            w1=model.raw["w1"],
            w1_scale=model.raw["w1_scale"],
            w2=model.raw["w2"],
            w2_scale=model.raw["w2_scale"],
            device=torch.device("cuda", torch.cuda.current_device()),
            route="small_m31",
        )
        log(f"NOTE f: aiter small_m31 built in {time.time() - t1:.1f}s")
        return f

    aiter_layer = build_aiter() if args.aiter_first and "f" in args.cases else None
    comm = Communicator.init(world, rank, uid, per_rank_vmm=vmm)
    op = MegaMoeOp(comm, **op_kw)
    t0 = time.time()
    sp = SmallPath(op, cap, args.coh, kmod, knobs)
    log(
        f"PROBE_BUILT small window {sp.layout['total'] >> 10} KiB, buckets {sp.buckets}, "
        f"local_counts={sp.local_counts}, w2_args={sp._w2_args}, {time.time() - t0:.1f}s"
    )
    if rank == 0:
        for b in sp.buckets:
            print(f"PROBE_KW {b} {json.dumps(sp.kwargs(b), default=str)}", flush=True)

    def call(spx, x, ids, wts, out=None):
        T = op._check_inputs(x, ids, wts)
        view = op.out[: T * H].view(T, H) if out is None else out
        spx(x, wts, ids, T, op._weights, view.data_ptr())
        return view

    def run_check(label, tokens, salt, kind="uniform", spx=None):
        x, ids, wts = Model.inputs(rank, tokens[rank], salt, kind)
        out = call(spx or sp, x, ids, wts).clone()
        return check(out, model.reference(tokens, salt, kind))

    t_case = {}

    # --- a: functional ------------------------------------------------------------------------------------

    def case_a():
        rs = [
            run_check("u", [T] * world, 10 + i)
            for i, T in enumerate((0, 1, 2, 3, 5, 8, 16, 64, 256))
        ]
        verdict(
            "a/uniform",
            rs,
            dict(T=[0, 1, 2, 3, 5, 8, 16, 64, 256], per_call=[r[2] for r in rs]),
        )
        rs = [run_check("v", list(UNEVEN[j:] + UNEVEN[:j]), 30 + j) for j in range(3)]
        verdict("a/uneven", rs)
        rs = [
            run_check("h", [256] * world, 40, "hot"),
            run_check("m", [128] * world, 41, "minus1"),
        ]
        verdict("a/hot+minus1", rs)
        # rank 0 at T=256 takes every route (~32 m-tiles: pair_plan pairs) while its peers run other buckets
        rs = [run_check("vh", list(UNEVEN), 42 + j, "hot") for j in range(2)]
        verdict("a/uneven_hot", rs)

    # --- b: stress ----------------------------------------------------------------------------------------

    def case_b():
        n = args.stress
        Ts = [[_hash(j, r) % 17 for r in range(world)] for j in range(n)]
        ins = [Model.inputs(rank, Ts[j][rank], 1000 + j) for j in range(n)]
        sync()
        outs = []
        t1 = time.time()
        for j, (x, ids, wts) in enumerate(ins):
            if j % world == rank:
                torch.cuda._sleep(4_000_000)  # ~2 ms
            outs.append(call(sp, x, ids, wts).clone())
        torch.cuda.synchronize()
        dt = time.time() - t1
        rs = [check(o, model.reference(Ts[j], 1000 + j)) for j, o in enumerate(outs)]
        verdict("b/stress", rs, dict(calls=n, wall_s=round(dt, 2)))

    # --- c: slot audit ------------------------------------------------------------------------------------

    def case_c():
        slots = sp.layout["slots"]
        fails, ok_calls, cnt_max = [], 0, 0
        plan = [
            ([(37 * j + 11 * r) % (cap + 1) for r in range(world)], "uniform")
            for j in range(19)
        ]
        plan.append(([256] * world, "hot"))
        rs = []
        for j, (tokens, kind) in enumerate(plan):
            salt = 2000 + j
            x, ids, wts = Model.inputs(rank, tokens[rank], salt, kind)
            out = call(sp, x, ids, wts).clone()
            torch.cuda.synchronize()
            half = sp.meta_half()
            srcmap = sp.srcmap.cpu()
            wmeta = sp.wts.cpu()
            running = sp.running.cpu()
            ins = [Model.inputs(src, tokens[src], salt, kind) for src in range(world)]
            bad = []
            hc = epr * (world if sp.local_counts else 1)
            if int(running[half * hc : half * hc + hc].abs().sum()) != 0:
                bad.append("running half not zeroed")
            for le in range(epr):
                ge = rank * epr + le
                base = half * epr * slots + le * slots
                want_all = []
                for src, (_, sids, swts) in enumerate(ins):
                    t, k = (sids == ge).nonzero(as_tuple=True)
                    codes = ((src * cap + t) | (k << 24)).tolist()
                    wv = swts[t, k].tolist()
                    want = sorted(zip(codes, wv))
                    if sp.local_counts:
                        lo = base + src * cap
                        got = sorted(
                            zip(
                                srcmap[lo : lo + len(want)].tolist(),
                                wmeta[lo : lo + len(want)].tolist(),
                            )
                        )
                        if got != want:
                            bad.append((le, src, len(want)))
                    want_all += want
                cnt_max = max(cnt_max, len(want_all))
                if not sp.local_counts:
                    n = len(want_all)
                    got = sorted(
                        zip(
                            srcmap[base : base + n].tolist(),
                            wmeta[base : base + n].tolist(),
                        )
                    )
                    if got != sorted(want_all):
                        miss = len(set(want_all) - set(got))
                        bad.append((le, n, miss))
            if bad:
                fails.append((j, half, bad[:4]))
            else:
                ok_calls += 1
            rs.append(check(out, model.reference(tokens, salt, kind)))
        g = gather([fails, ok_calls, cnt_max])
        emit(
            "c/slots",
            all(not f for f, _, _ in g),
            calls=len(plan),
            ok_calls=[o for _, o, _ in g],
            max_count=max(c for _, _, c in g),
            fails=[(r, f) for r, (f, _, _) in enumerate(g) if f][:4],
        )
        verdict("c/outputs", rs)

    # --- d: graph -----------------------------------------------------------------------------------------

    def case_d():
        for label, tokens, kind in (
            ("T1", [1] * world, "uniform"),
            ("uneven", list(UNEVEN), "uniform"),
            ("uneven_hot", list(UNEVEN), "hot"),
        ):
            T = tokens[rank]
            sx, sids, swts = Model.inputs(rank, T, 3000, kind)
            call(sp, sx, sids, swts)
            sync()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = call(sp, sx, sids, swts)
            rs, rs_e = [], []
            for rep in range(3):
                salt = 3001 + rep
                nx, nids, nwts = Model.inputs(rank, T, salt, kind)
                sx.copy_(nx), sids.copy_(nids), swts.copy_(nwts)
                y.fill_(float("nan"))
                sync()
                g.replay()
                torch.cuda.synchronize()
                rs.append(check(y.clone(), model.reference(tokens, salt, kind)))
                T2 = (5, 33, 150)[rep]
                rs_e.append(run_check("e", [T2] * world, 3100 + rep))
            del g
            verdict(f"d/graph_{label}", rs)
            verdict(f"d/eager_between_{label}", rs_e)

    # --- e: close + rebuild -------------------------------------------------------------------------------

    def case_e():
        nonlocal op, sp
        sync()
        sp.close()
        op.close()
        sync()
        op = MegaMoeOp(comm, **op_kw)
        sp = SmallPath(op, cap, args.coh, kmod, knobs)
        rs = [run_check("r", [16] * world, 4000 + j) for j in range(3)]
        rs.append(run_check("r", list(UNEVEN), 4010))
        verdict("e/rebuild", rs)

    # --- m: small and big calls on one op ---------------------------------------------------------------

    def case_m():
        mix = [256, 1, 0, 17, 4, 0, 128, 5]
        seq = [
            ("s", [16] * world),
            ("b", [64] * world),
            ("s", [1] * world),
            ("b", [1] * world),
            ("s", list(UNEVEN)),
            ("b", mix),
            ("s", [0] * world),
            ("b", [256] * world),
            ("s", [256] * world),
            ("b", [0] * world),
            ("s", mix),
        ]
        ins = [
            Model.inputs(rank, tokens[rank], 6000 + j)
            for j, (_, tokens) in enumerate(seq)
        ]
        t1 = time.time()
        for j, (path, _) in enumerate(seq):  # big-path builds, eager and synced
            if path == "b":
                x, ids, wts = ins[j]
                op(x, wts, ids)
                sync()
        log(f"NOTE m: big-path warm calls {time.time() - t1:.1f}s")
        outs = []
        for j, ((path, _), (x, ids, wts)) in enumerate(zip(seq, ins)):
            if j == 2 and rank == world - 1:
                torch.cuda._sleep(20_000_000)
            outs.append(
                (op(x, wts, ids) if path == "b" else call(sp, x, ids, wts)).clone()
            )
        torch.cuda.synchronize()
        rs = {"s": [], "b": []}
        for j, (path, tokens) in enumerate(seq):
            ref = model.reference(
                tokens, 6000 + j, rows="fp8" if path == "b" else "bf16"
            )
            rs[path].append(check(outs[j], ref, 0.08 if path == "b" else None))
        verdict("m/small", rs["s"])
        verdict("m/big", rs["b"], dict(row_tol=0.08, ref="fp8 rows"))

    # --- x: bit-exact against the other kernel module -----------------------------------------------------

    def case_x():
        other = "vendored" if args.kmod == "aiter" else "aiter"
        sp2 = SmallPath(op, cap, 0, kmod_of(other), knobs)
        if args.coh:
            log("NOTE x: the reference module runs coh 0, this one coh", args.coh)
        diffs = []
        for j, (tokens, kind) in enumerate(
            (
                ([1] * world, "uniform"),
                ([8] * world, "uniform"),
                ([64] * world, "uniform"),
                (list(UNEVEN), "uniform"),
                ([64] * world, "hot"),
            )
        ):
            x, ids, wts = Model.inputs(rank, tokens[rank], 5000 + j, kind)
            a = call(sp, x, ids, wts).clone()
            b = call(sp2, x, ids, wts).clone()
            torch.cuda.synchronize()
            diffs.append(int((a.view(torch.int16) != b.view(torch.int16)).sum()))
        sync()
        sp2.close()
        g = gather(diffs)
        emit("x/bitexact", all(d == 0 for r in g for d in r), other=other, diffs=g)

    # --- f: A/B vs aiter small_m31 ------------------------------------------------------------------------

    def case_f():
        layer = aiter_layer or build_aiter()
        try:  # our compile kwargs against the ones aiter's runtime launches
            rts = layer.moe._small_m_runtimes
            rt = rts[0]
            am = sys.modules[type(rt).__module__]
            same = {}
            for b, c in rt._configs.items():
                s1, s2 = c.stage1, c.stage2
                kw = dict(
                    model_dim=rt.model_dim,
                    inter_dim=rt.inter_dim,
                    experts_per_rank=rt.epr,
                    fuse_npes=rt.world_size,
                    fuse_topk=rt.topk,
                    fuse_cap=rt._s1_cap,
                    fuse_mtpr=rt.mtpr,
                    fuse_scale_dim=rt._s1_scale_dim,
                    fused=(
                        s2.block_n,
                        s2.block_k,
                        int(rt.max_recv),
                        c.fused_stage2.comb_reducers or rt._reducers,
                    ),
                    num_cu=rt._s1_num_cu,
                    sort_block_m=s1.sort_block_m,
                    tile_n=s1.tile_n,
                    num_waves=s1.num_waves,
                    grid_mult=min(s1.grid_mult, 2),
                    num_dispatch_cu=s1.num_dispatch_cu,
                    waves_per_eu_hint=s1.waves_per_eu_hint,
                    b_nt=s1.b_nt,
                    swiglu_limit=rt.swiglu_limit,
                    a_dtype=rt._a_dtype,
                    act=rt.act,
                    **am._kernel_knobs(c),
                )
                mine = {
                    k: v
                    for k, v in sp.kwargs(b).items()
                    if k not in ("coh", "swiglu_alpha", "w2_args")
                }
                same[b] = (
                    "same"
                    if kw == mine
                    else {
                        k: (kw.get(k), mine.get(k))
                        for k in set(kw) | set(mine)
                        if kw.get(k) != mine.get(k)
                    }
                )
            log("PROBE_KWCMP " + json.dumps(same, default=str))
        except Exception as e:  # noqa: BLE001
            log(f"NOTE f: kwargs compare skipped ({type(e).__name__}: {e})")

        arms = [("probe", lambda x, w, i: call(sp, x, i, w)), ("aiter", layer)]
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )

        def replay(g, n, sets, statics, flush_buf, k0):
            ts = []
            for k in range(k0, k0 + n):
                for dst, src in zip(statics, sets[k % N_SETS]):
                    dst.copy_(src)
                if flush_buf is not None:
                    flush_buf.fill_(k & 255)
                sync()
                ev[0].record()
                g.replay()
                ev[1].record()
                torch.cuda.synchronize()
                ts.append(ev[0].elapsed_time(ev[1]) * 1000.0)
            return sorted(ts)[len(ts) // 2]

        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            table = {}
            for ti, T in enumerate(int(v) for v in args.ab_tokens.split(",")):
                sets = []
                for s in range(N_SETS):
                    x, ids, wts = Model.inputs(rank, T, 20000 + 100 * ti + s)
                    sets.append((x, wts, ids))
                statics = [t.clone() for t in sets[0]]
                graphs = {}
                for name, fn in arms:
                    fn(*statics)
                    sync()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        fn(*statics)
                    graphs[name] = g
                    sync()
                k = 0
                for name, _ in arms:
                    replay(graphs[name], args.warmup, sets, statics, flush_buf, k)
                    k += args.warmup
                per = {name: [] for name, _ in arms}
                for rd in range(args.rounds):
                    meds = {}
                    for name, _ in arms if rd % 2 == 0 else arms[::-1]:
                        meds[name] = replay(
                            graphs[name], args.replays, sets, statics, flush_buf, k
                        )
                        k += args.replays
                    gm = gather(meds)
                    for name in per:
                        per[name].append(round(max(m[name] for m in gm), 1))
                row = {
                    name: dict(med=sorted(v)[len(v) // 2], rounds=v)
                    for name, v in per.items()
                }
                row["ratio"] = round(row["probe"]["med"] / row["aiter"]["med"], 3)
                table[T] = row
                log("PROBE " + json.dumps(dict(case=f"f/ab_flush{fmb}", T=T, **row)))
                graphs.clear()
                sync()
            if rank == 0:
                print(
                    f"\nAB flush_mb={fmb} (us, slowest-rank median of {args.replays} graph replays, median of "
                    f"{args.rounds} rounds [rounds])"
                )
                for T, r in table.items():
                    print(
                        f"  T={T:>4} probe {r['probe']['med']:>7.1f} {r['probe']['rounds']}  aiter "
                        f"{r['aiter']['med']:>7.1f} {r['aiter']['rounds']}  x{r['ratio']}",
                        flush=True,
                    )
            results.append(dict(case=f"f/ab_flush{fmb}", ok=True, table=table))

    # --- k: knob A/B between SmallPaths of one op ------------------------------------------------------

    def case_k():
        Ts = [v.strip() for v in args.ab_tokens.split(",") if v.strip()]

        def toks(lb):  # '4' = 4 on every rank, '4/5/3/4/2/6/4/1' = per rank
            return [int(t) for t in lb.split("/")] if "/" in lb else [int(lb)] * world

        base_name = arm_list[0][0]
        t1 = time.time()
        sps = []
        for name, kn, tmap, c in arm_list[::-1] if args.arms_rev else arm_list:
            s = SmallPath(op, cap, args.coh if c is None else int(c), kmod, kn)
            if tmap:  # test-only T -> bucket override
                s.bucket = (lambda f, m: lambda tokens: m.get(int(tokens), f(tokens)))(
                    s.bucket, dict(tmap)
                )
            sps.append((name, s))
        for _, s in sps:  # kernel build / load order = arm order
            for T in Ts:
                s._launcher(s.bucket(toks(T)[rank]))
        sync()
        log(
            f"NOTE k: arms {[n for n, _ in sps]} built + compiled in {time.time() - t1:.1f}s"
        )
        sbase = dict(sps)[base_name]
        if rank == 0:
            for name, s in sps:
                for T in Ts:
                    b, b0 = s.bucket(toks(T)[rank]), sbase.bucket(toks(T)[rank])
                    kb = sbase.kwargs(b0)
                    diff = {k: v for k, v in s.kwargs(b).items() if kb.get(k) != v}
                    print(
                        f"PROBE_ARM {name} T={T} bucket={b} (base {b0}) diff={json.dumps(diff, default=str)}",
                        flush=True,
                    )
        if args.k_check:
            refs = {}

            def chk(s, tokens, salt):
                x, ids, wts = Model.inputs(rank, tokens[rank], salt)
                out = call(s, x, ids, wts).clone()
                key = (tuple(tokens), salt)
                if key not in refs:
                    refs[key] = model.reference(tokens, salt)
                return check(out, refs[key])

            plan = [(toks(T), 50 + i) for i, T in enumerate(Ts)]
            plan += [(list(UNEVEN[j:] + UNEVEN[:j]), 70 + j) for j in range(2)]
            outs = {}

            def chk_x(name, s, tk, salt):
                x, ids, wts = Model.inputs(rank, tk[rank], salt)
                out = call(s, x, ids, wts).clone()
                key = (tuple(tk), salt)
                if key not in refs:
                    refs[key] = model.reference(tk, salt)
                outs[(name, key)] = out
                return check(out, refs[key])

            for name, s in sps:
                verdict(
                    f"k/check_{name}", [chk_x(name, s, tk, salt) for tk, salt in plan]
                )
            if args.k_exact:
                for name, _ in sps:
                    if name == base_name:
                        continue
                    rs = []
                    for tk, salt in plan:
                        key = (tuple(tk), salt)
                        o0, o1 = outs[(base_name, key)], outs[(name, key)]
                        same = bool(
                            torch.equal(o0.view(torch.int16), o1.view(torch.int16))
                        )
                        rs.append(
                            [
                                same,
                                0 if same else int((o0 != o1).any(dim=1).sum()),
                                0.0,
                                0.0,
                            ]
                        )
                    verdict(f"k/exact_{name}_vs_{base_name}", rs)
            outs.clear()

        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )

        def replay(g, n, sets, statics, flush_buf, k0):
            ts = []
            for k in range(k0, k0 + n):
                for dst, src in zip(statics, sets[k % N_SETS]):
                    dst.copy_(src)
                if flush_buf is not None:
                    flush_buf.fill_(k & 255)
                sync()
                ev[0].record()
                g.replay()
                ev[1].record()
                torch.cuda.synchronize()
                ts.append(ev[0].elapsed_time(ev[1]) * 1000.0)
            return sorted(ts)[len(ts) // 2]

        def med(v):
            v = sorted(v)
            return v[len(v) // 2]

        if args.k_chain:
            k_chain(Ts, sps, base_name, toks, med)
        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            if not args.k_single:
                break
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            table = {}
            for ti, T in enumerate(Ts):
                sets = []
                for s_ in range(N_SETS):
                    x, ids, wts = Model.inputs(
                        rank, toks(T)[rank], 20000 + 100 * ti + s_, args.q_kind
                    )
                    sets.append((x, wts, ids))
                statics = [t.clone() for t in sets[0]]
                graphs = {}
                for name, s in sps:
                    call(s, statics[0], statics[2], statics[1])
                    sync()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        call(s, statics[0], statics[2], statics[1])
                    graphs[name] = g
                    sync()
                k = 0
                for name, _ in sps:
                    replay(graphs[name], args.warmup, sets, statics, flush_buf, k)
                    k += args.warmup
                per = {name: [] for name, _ in sps}
                for rd in range(args.rounds):
                    meds = {}
                    for name, _ in sps if rd % 2 == 0 else sps[::-1]:
                        meds[name] = replay(
                            graphs[name], args.replays, sets, statics, flush_buf, k
                        )
                        k += args.replays
                    gm = gather(meds)
                    for name in per:
                        per[name].append(round(max(m[name] for m in gm), 1))
                row = {}
                for name, v in per.items():
                    d = [round(a - b, 1) for a, b in zip(v, per[base_name])]
                    row[name] = dict(
                        med=med(v), d=med(d), win=sum(x < 0 for x in d), rounds=v
                    )
                table[T] = row
                log("PROBE " + json.dumps(dict(case=f"k/flush{fmb}", T=T, arms=row)))
                graphs.clear()
                sync()
            if rank == 0:
                print(
                    f"\nKAB flush_mb={fmb} order={[n for n, _ in sps]} (us, slowest-rank median of {args.replays} "
                    f"graph replays, median of {args.rounds} rounds; d = median per-round diff vs {base_name} "
                    f"[rounds faster])"
                )
                for T, r in table.items():
                    cells = [
                        f"{n} {r[n]['med']:.1f}"
                        + (
                            ""
                            if n == base_name
                            else f" d{r[n]['d']:+.1f} " f"[{r[n]['win']}/{args.rounds}]"
                        )
                        for n in per
                    ]
                    print(f"  T={T:>4} " + " | ".join(cells), flush=True)
            results.append(dict(case=f"k/flush{fmb}", ok=True, table=table))
        sync()
        for _, s in sps:
            s.close()

    def k_chain(Ts, sps, base_name, toks, med):
        # per arm graphs of 1 and N back-to-back calls (call l reads weight copy l), arms interleaved per round
        # (order alternating); per round and arm: (slowest rank's median N-call time - 1-call time) / (N - 1)
        from mori.ops.mega_moe import MegaMoeWeights

        N = args.k_chain
        wsets = [op._weights] + [
            MegaMoeWeights(*(None if t is None else t.clone() for t in op._weights))
            for _ in range(N - 1)
        ]
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )

        def timed(g, n_rep, flush_buf):
            ts = []
            for j in range(n_rep):
                if flush_buf is not None:
                    flush_buf.fill_(j & 255)
                sync()
                ev[0].record()
                g.replay()
                ev[1].record()
                torch.cuda.synchronize()
                ts.append(ev[0].elapsed_time(ev[1]) * 1000.0)
            return sorted(ts)[len(ts) // 2]

        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            table = {}
            for ti, T in enumerate(Ts):
                tk = toks(T)
                x, ids, wts = Model.inputs(rank, tk[rank], 40000 + ti)
                view = op.out[: tk[rank] * H].view(tk[rank], H)
                graphs = {}
                for name, s in sps:
                    for w in wsets:
                        s(x, wts, ids, tk[rank], w, view.data_ptr())
                    sync()
                    for n in (1, N):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            for li in range(n):
                                s(x, wts, ids, tk[rank], wsets[li], view.data_ptr())
                        graphs[(name, n)] = g
                        sync()
                for name, _ in sps:
                    for n in (1, N):
                        timed(graphs[(name, n)], args.warmup, flush_buf)
                per = {name: [] for name, _ in sps}
                for rd in range(args.rounds):
                    meds = {}
                    for name, _ in sps if rd % 2 == 0 else sps[::-1]:
                        for n in (1, N) if rd % 2 == 0 else (N, 1):
                            meds[f"{name}/{n}"] = timed(
                                graphs[(name, n)], args.replays, flush_buf
                            )
                    gm = gather(meds)
                    for name in per:
                        one = max(m[f"{name}/1"] for m in gm)
                        many = max(m[f"{name}/{N}"] for m in gm)
                        per[name].append(round((many - one) / (N - 1), 1))
                row = {}
                for name, v in per.items():
                    d = [round(a - b, 1) for a, b in zip(v, per[base_name])]
                    row[name] = dict(
                        med=med(v), d=med(d), win=sum(x_ < 0 for x_ in d), rounds=v
                    )
                table[T] = row
                log(
                    "PROBE "
                    + json.dumps(dict(case=f"k/chain{N}_flush{fmb}", T=T, arms=row))
                )
                graphs.clear()
                sync()
            if rank == 0:
                print(
                    f"\nKCHAIN{N} flush_mb={fmb} order={[n for n, _ in sps]} (us per extra call: (N-call - 1-call) "
                    f"/ {N - 1}, slowest-rank medians of {args.replays} replays, median of {args.rounds} rounds; d = "
                    f"median per-round diff vs {base_name} [rounds faster])"
                )
                for T, r in table.items():
                    cells = [
                        f"{n} {r[n]['med']:.1f}"
                        + (
                            ""
                            if n == base_name
                            else f" d{r[n]['d']:+.1f} " f"[{r[n]['win']}/{args.rounds}]"
                        )
                        for n in per
                    ]
                    print(f"  T={T:>4} " + " | ".join(cells), flush=True)
            results.append(dict(case=f"k/chain{N}_flush{fmb}", ok=True, table=table))
        del wsets

    # --- p: per-phase stamps (test only) -------------------------------------------------------
    def p_chain(Ts, spx=None, sbuf=None, dump=None, erows_fn=None):
        # graphs of 1 and N back-to-back calls (layer l reads weight copy l), so ranks enter calls 2..N about together;
        # spx / sbuf / dump: the stamps build, its buffer and a dump fn of the N-call graph's last call (test only)
        from mori.ops.mega_moe import MegaMoeWeights

        sp_ = spx or sp

        N = args.p_chain
        wsets = [op._weights] + [
            MegaMoeWeights(*(None if t is None else t.clone() for t in op._weights))
            for _ in range(N - 1)
        ]
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            for ti, T in enumerate(Ts):
                x, ids, wts = Model.inputs(rank, T, 40000 + ti, args.q_kind)
                view = op.out[: T * H].view(T, H)
                for w in wsets:
                    sp_(x, wts, ids, T, w, view.data_ptr())
                sync()
                graphs = {}
                for n in (1, N):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for li in range(n):
                            sp_(x, wts, ids, T, wsets[li], view.data_ptr())
                    graphs[n] = g
                    sync()
                times = {1: [], N: []}
                snaps = []
                for rd in range(-1, args.rounds):
                    for n in (1, N) if rd % 2 == 0 else (N, 1):
                        for _j in range(args.warmup if rd < 0 else args.replays):
                            if flush_buf is not None:
                                flush_buf.fill_(_j & 255)
                            if sbuf is not None:
                                sbuf.zero_()
                            sync()
                            ev[0].record()
                            graphs[n].replay()
                            ev[1].record()
                            torch.cuda.synchronize()
                            if rd >= 0:
                                times[n].append(ev[0].elapsed_time(ev[1]) * 1000.0)
                                if sbuf is not None and n == N:
                                    snaps.append(sbuf.clone())
                graphs.clear()
                if dump is not None:
                    dump(
                        snaps,
                        fmb,
                        T,
                        times[N],
                        times[1],
                        f"pchain{N}_",
                        er=[erows_fn(T, 40000 + ti)] * len(snaps),
                    )
                med = {n: sorted(v)[len(v) // 2] for n, v in times.items()}
                gm = gather(med)
                if rank == 0:
                    one = max(m[1] for m in gm)
                    many = max(m[N] for m in gm)
                    print(
                        f"PCHAIN{'_ST' if sbuf is not None else ''} flush_mb={fmb} T={T}: 1 call {one:.1f} us, {N} calls {many:.1f} us -> "
                        f"{many / N:.1f} per call, ({many:.1f} - {one:.1f}) / {N - 1} = {(many - one) / (N - 1):.1f} "
                        f"per extra call (slowest rank medians; per rank 1 / N: "
                        f"{[round(m[1], 1) for m in gm]} / {[round(m[N], 1) for m in gm]})",
                        flush=True,
                    )
                sync()
        del wsets

    def case_p():
        import numpy as np

        import mm_small_stamps as MS  # noqa: E402  (next to this file)

        Ts = [int(v) for v in args.ab_tokens.split(",") if v.strip()]
        if args.p_chain and not args.p_chain_stamps:
            p_chain(Ts)
        if not args.p_stamps:
            return
        if args.p_variants and args.p_chain_stamps:
            # one stamps build per variant, each dumped under its name (eager bit-exactness vs the base build
            # reported per variant; a front_x variant sends no rows, so it is expected to differ).
            os.makedirs(args.p_out, exist_ok=True)
            for vname, vkn, _tm, _c in parse_arms(args.p_variants, {}):
                kn = {b: dict(v) for b, v in knobs.items()}
                for b, v in vkn.items():
                    kn.setdefault(b, {}).update(v)
                kn.setdefault(0, {})["stamps"] = 1
                spv = SmallPath(op, cap, args.coh if _c is None else int(_c), kmod, kn)
                sbv = torch.zeros(kmod.STAMP_WORDS, dtype=torch.int32, device="cuda")
                tpv = spv._template
                tpv += [0] * (kmod.STAMP_SLOT + 1 - len(tpv))
                tpv[kmod.STAMP_SLOT] = sbv.data_ptr()
                rs = []
                for i, T in enumerate(Ts):
                    x, ids, wts = Model.inputs(rank, T, 90 + i)
                    o0 = call(sp, x, ids, wts).clone()
                    sbv.zero_()
                    o1 = call(spv, x, ids, wts).clone()
                    sync()
                    same = bool(torch.equal(o0.view(torch.int16), o1.view(torch.int16)))
                    rs.append(
                        [
                            same,
                            0 if same else int((o0 != o1).any(dim=1).sum()),
                            0.0,
                            0.0,
                        ]
                    )
                verdict(f"p/{vname}_bit_exact_vs_base", rs)
                L1v, L2v, NUv, CWv = (
                    kmod.STAMP_G1_LOG,
                    kmod.STAMP_G2_LOG,
                    kmod.STAMP_MAX_UNITS,
                    kmod.STAMP_CTA_WORDS,
                )

                def usedv(S, base):
                    mark = (
                        S[:, base : base + 4 * NUv].view(S.shape[0], NUv, 4)[:, :, 0]
                        != 0
                    )
                    nz = mark.any(0).nonzero()
                    return int(nz.max().item()) + 1 if nz.numel() else 0

                def dumpv(
                    snaps,
                    fmb,
                    T,
                    ev_st,
                    ev_base,
                    prefix="p_",
                    er=None,
                    spv=spv,
                    vname=vname,
                ):
                    b = spv.bucket(T)
                    kw = spv.kwargs(b)
                    G = kw["num_cu"] * kw["grid_mult"]
                    S = torch.stack(snaps)
                    u1, u2 = usedv(S, L1v), usedv(S, L2v)
                    np.savez_compressed(
                        os.path.join(
                            args.p_out, f"{prefix}{vname}_f{fmb}_T{T}_r{rank}.npz"
                        ),
                        cta=S[:, : G * CWv].reshape(S.shape[0], G, CWv).cpu().numpy(),
                        g1=S[:, L1v : L1v + 4 * u1]
                        .reshape(S.shape[0], u1, 4)
                        .cpu()
                        .numpy(),
                        g2=S[:, L2v : L2v + 4 * u2]
                        .reshape(S.shape[0], u2, 4)
                        .cpu()
                        .numpy(),
                        ev_st=np.array(ev_st),
                        ev_base=np.array(ev_base),
                        meta=np.array(
                            [
                                G,
                                b,
                                kw["num_dispatch_cu"],
                                kw["sort_block_m"],
                                T,
                                fmb,
                                rank,
                                world,
                                2 * I // kw["tile_n"],
                                H // kw["fused"][0],
                            ]
                        ),
                    )

                if rank == 0:
                    print(f"NOTE p: variant {vname}: {vkn}", flush=True)
                p_chain(Ts, spv, sbv, dumpv, lambda T, salt: None)
                spv.close()
                del sbv
                sync()
            return
        kn = {b: dict(v) for b, v in knobs.items()}
        kn.setdefault(0, {})["stamps"] = 1
        spp = SmallPath(op, cap, args.coh, kmod, kn)
        sbuf = torch.zeros(kmod.STAMP_WORDS, dtype=torch.int32, device="cuda")
        tpl = spp._template
        tpl += [0] * (kmod.STAMP_SLOT + 1 - len(tpl))
        assert tpl[kmod.STAMP_SLOT] == 0
        tpl[kmod.STAMP_SLOT] = (
            sbuf.data_ptr()
        )  # table word STAMP_SLOT: the stamp buffer (test only)
        arms = [("base", sp), ("st", spp)]
        t1 = time.time()
        for _, s in arms:
            for T in Ts:
                s._launcher(s.bucket(T))
        sync()
        log(
            f"NOTE p: base + stamps kernels of T {Ts} compiled / loaded in {time.time() - t1:.1f}s"
        )
        # the stamps build computes the same rows: bit-exact against the base build, eager, every T + uneven
        rs = []
        plan = [([T] * world, 90 + i) for i, T in enumerate(Ts)] + [(list(UNEVEN), 99)]
        for tokens, salt in plan:
            x, ids, wts = Model.inputs(rank, tokens[rank], salt)
            o0 = call(sp, x, ids, wts).clone()
            sbuf.zero_()
            o1 = call(spp, x, ids, wts).clone()
            sync()
            same = bool(torch.equal(o0.view(torch.int16), o1.view(torch.int16)))
            rs.append([same, 0 if same else int((o0 != o1).any(dim=1).sum()), 0.0, 0.0])
        verdict("p/stamps_bit_exact_vs_base", rs)
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        os.makedirs(args.p_out, exist_ok=True)
        L1, L2, NU, CW = (
            kmod.STAMP_G1_LOG,
            kmod.STAMP_G2_LOG,
            kmod.STAMP_MAX_UNITS,
            kmod.STAMP_CTA_WORDS,
        )

        def used(S, base):  # unit rows written in any replay
            mark = S[:, base : base + 4 * NU].view(S.shape[0], NU, 4)[:, :, 0] != 0
            nz = mark.any(0).nonzero()
            return int(nz.max().item()) + 1 if nz.numel() else 0

        def erows(
            T, salt
        ):  # rows per local expert of this rank for the input set (all sources' routes)
            ids_all = torch.cat(
                [
                    Model.inputs(src, T, salt, args.q_kind)[1].flatten()
                    for src in range(world)
                ]
            )
            loc = (
                ids_all[(ids_all >= rank * epr) & (ids_all < (rank + 1) * epr)].long()
                - rank * epr
            )
            return torch.bincount(loc, minlength=epr).cpu().numpy()

        def dump(snaps, fmb, T, ev_st, ev_base, prefix="p_", er=None):
            b = spp.bucket(T)
            kw = spp.kwargs(b)
            G = kw["num_cu"] * kw["grid_mult"]
            S = torch.stack(snaps)
            u1, u2 = used(S, L1), used(S, L2)
            np.savez_compressed(
                os.path.join(args.p_out, f"{prefix}f{fmb}_T{T}_r{rank}.npz"),
                cta=S[:, : G * CW].reshape(S.shape[0], G, CW).cpu().numpy(),
                g1=S[:, L1 : L1 + 4 * u1].reshape(S.shape[0], u1, 4).cpu().numpy(),
                g2=S[:, L2 : L2 + 4 * u2].reshape(S.shape[0], u2, 4).cpu().numpy(),
                ev_st=np.array(ev_st),
                ev_base=np.array(ev_base),
                meta=np.array(
                    [
                        G,
                        b,
                        kw["num_dispatch_cu"],
                        kw["sort_block_m"],
                        T,
                        fmb,
                        rank,
                        world,
                        2 * I // kw["tile_n"],
                        H // kw["fused"][0],
                    ]
                ),
                **({} if er is None else dict(erows=np.asarray(er))),
            )

        if args.p_chain_stamps:
            os.makedirs(args.p_out, exist_ok=True)
            p_chain(Ts, spp, sbuf, dump, erows)
            spp.close()
            return

        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            for ti, T in enumerate(Ts):
                sets = []
                for s_ in range(args.p_sets or N_SETS):
                    x, ids, wts = Model.inputs(
                        rank, T, 30000 + 100 * ti + s_, args.q_kind
                    )
                    sets.append((x, wts, ids))
                statics = [t.clone() for t in sets[0]]
                graphs = {}
                for name, s in arms:
                    call(s, statics[0], statics[2], statics[1])
                    sync()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        call(s, statics[0], statics[2], statics[1])
                    graphs[name] = g
                    sync()
                times = {name: [] for name, _ in arms}
                snaps = []
                snap_set = []
                k = 0
                for rd in range(-1, args.rounds):  # round -1: warmup
                    for name, _ in arms if rd % 2 == 0 else arms[::-1]:
                        for _j in range(args.warmup if rd < 0 else args.replays):
                            cur = k % len(sets)
                            for dst, src in zip(statics, sets[cur]):
                                dst.copy_(src)
                            k += 1
                            if flush_buf is not None:
                                flush_buf.fill_(k & 255)
                            if name == "st":
                                sbuf.zero_()
                            sync()
                            ev[0].record()
                            graphs[name].replay()
                            ev[1].record()
                            torch.cuda.synchronize()
                            if rd >= 0:
                                times[name].append(ev[0].elapsed_time(ev[1]) * 1000.0)
                                if name == "st":
                                    snaps.append(sbuf.clone())
                                    snap_set.append(cur)
                graphs.clear()
                ers = [
                    erows(T, 30000 + 100 * ti + s_)
                    for s_ in range(args.p_sets or N_SETS)
                ]
                dump(
                    snaps,
                    fmb,
                    T,
                    times["st"],
                    times["base"],
                    er=[ers[c] for c in snap_set],
                )
                del snaps
                sync()
                if rank == 0:
                    try:
                        MS.report(args.p_out, fmb, T, world)
                    except Exception as e:  # noqa: BLE001
                        print(
                            f"NOTE p: report failed: {type(e).__name__}: {e}",
                            flush=True,
                        )
                sync()
        spp.close()

    # --- q: chain A/B of the --arms (test only) ---------------------------------------------------
    def case_q():
        # Per arm (one SmallPath each, as case k): eager outputs bit-compared with the first arm at every T +
        # uneven (+ T 0); then graphs of 1 and N = --p-chain back-to-back calls (call l reads weight copy l) per
        # arm and T; per round every arm's 1- and N-call graphs (arm order alternating); per-extra-call =
        # (N calls - 1 call) / (N - 1) of the slowest rank's medians; d = median per-round diff vs the first arm.
        # After the rounds one more N-call replay per arm and T is checked against the reference.
        from mori.ops.mega_moe import MegaMoeWeights

        N = max(args.p_chain, 2)
        Ts = [int(v) for v in args.ab_tokens.split(",") if v.strip()]
        sps = []
        for name, kn, tmap, c in arm_list[::-1] if args.arms_rev else arm_list:
            old_env = os.environ.pop("MM_SMALL_KNOBS", None)
            if tmap.get("env"):
                os.environ["MM_SMALL_KNOBS"] = tmap["env"]
            try:
                s = SmallPath(op, cap, args.coh if c is None else int(c), kmod, kn)
            finally:
                os.environ.pop("MM_SMALL_KNOBS", None)
                if old_env is not None:
                    os.environ["MM_SMALL_KNOBS"] = old_env
            sps.append((name, s))
        for _, s in sps:
            for T in Ts + [0]:
                s._launcher(s.bucket(T))
        sync()
        base_name = arm_list[0][0]
        sbase = dict(sps)[base_name]
        rs = {name: [] for name, _ in sps}
        plan = [([T] * world, 60 + i, "uniform") for i, T in enumerate(Ts + [0])]
        plan += [(list(UNEVEN[j:] + UNEVEN[:j]), 80 + j, "uniform") for j in range(2)]
        plan += [
            (list(UNEVEN), 85, "hot")
        ]  # rank 0 pairs (bucket 256, ~32 m-tiles), its peers on other buckets
        for tokens, salt, kind in plan:
            x, ids, wts = Model.inputs(rank, tokens[rank], salt, kind)
            o0 = call(sbase, x, ids, wts).clone()
            for name, s in sps:
                o1 = call(s, x, ids, wts).clone()
                sync()
                same = bool(torch.equal(o0.view(torch.int16), o1.view(torch.int16)))
                rs[name].append(
                    [same, 0 if same else int((o0 != o1).any(dim=1).sum()), 0.0, 0.0]
                )
        for name, _ in sps:
            if name != base_name:
                verdict(f"q/bit_exact_{name}_vs_{base_name}", rs[name])
        # Skewed routings (all to rank 0's experts / 30% dropped routes) at the small Ts: every arm vs the reference.
        rk = {name: [] for name, _ in sps}
        for kind in ("hot", "minus1"):
            for i, T in enumerate([t for t in Ts if t <= 8]):
                x, ids, wts = Model.inputs(rank, T, 90 + i, kind)
                ref = model.reference([T] * world, 90 + i, kind)
                for name, s in sps:
                    rk[name].append(check(call(s, x, ids, wts).clone(), ref))
        for name, _ in sps:
            verdict(f"q/kind_check_{name}", rk[name])
        wsets = [op._weights] + [
            MegaMoeWeights(*(None if t is None else t.clone() for t in op._weights))
            for _ in range(N - 1)
        ]
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        rp, rrefs = {name: [] for name, _ in sps}, {}
        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            for ti, T in enumerate(Ts):
                x, ids, wts = Model.inputs(rank, T, 40000 + ti, args.q_kind)
                view = op.out[: T * H].view(T, H)
                graphs = {}
                for name, s in sps:
                    for w in wsets:
                        s(x, wts, ids, T, w, view.data_ptr())
                    sync()
                    for n in (1, N):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            for li in range(n):
                                s(x, wts, ids, T, wsets[li], view.data_ptr())
                        graphs[(name, n)] = g
                        sync()
                per = {name: [] for name, _ in sps}
                for rd in range(-1, args.rounds):
                    meds = {}
                    for name, _ in sps if rd % 2 == 0 else sps[::-1]:
                        for n in (1, N) if rd % 2 == 0 else (N, 1):
                            ts = []
                            for _j in range(args.warmup if rd < 0 else args.replays):
                                if flush_buf is not None:
                                    flush_buf.fill_(_j & 255)
                                sync()
                                ev[0].record()
                                graphs[(name, n)].replay()
                                ev[1].record()
                                torch.cuda.synchronize()
                                ts.append(ev[0].elapsed_time(ev[1]) * 1000.0)
                            meds[(name, n)] = sorted(ts)[len(ts) // 2]
                    if rd < 0:
                        continue
                    gm = gather({f"{k[0]}|{k[1]}": v for k, v in meds.items()})
                    for name in per:
                        one = max(m[f"{name}|1"] for m in gm)
                        many = max(m[f"{name}|{N}"] for m in gm)
                        per[name].append(
                            (round((many - one) / (N - 1), 1), round(one, 1))
                        )
                # After the timed replays: one more N-call replay per arm, its output vs the reference.
                if (
                    T,
                    ti,
                ) not in rrefs:  # by sample (a T may repeat in --ab-tokens)
                    rrefs[(T, ti)] = model.reference(
                        [T] * world, 40000 + ti, args.q_kind
                    )
                for name, _ in sps:
                    view.zero_()
                    graphs[(name, N)].replay()
                    torch.cuda.synchronize()
                    rp[name].append(check(view.clone(), rrefs[(T, ti)]))
                graphs.clear()
                sync()
                if rank == 0:
                    cells = []
                    for name in per:
                        v = sorted(p[0] for p in per[name])
                        one = sorted(p[1] for p in per[name])
                        d = sorted(
                            a[0] - b[0] for a, b in zip(per[name], per[base_name])
                        )
                        cells.append(
                            f"{name} {v[len(v) // 2]:.1f} (1call {one[len(one) // 2]:.1f})"
                            + (
                                ""
                                if name == base_name
                                else f" d{d[len(d) // 2]:+.1f} [{sum(x < 0 for x in d)}/"
                                f"{len(d)}] rounds {[p[0] for p in per[name]]}"
                            )
                        )
                    print(
                        f"QCHAIN{'' if args.q_kind == 'uniform' else '_' + args.q_kind} flush_mb={fmb} N={N} T={T:>4} "
                        + " | ".join(cells)
                        + f" | {base_name} rounds {[p[0] for p in per[base_name]]}",
                        flush=True,
                    )
                sync()
        for name, _ in sps:
            verdict(f"q/replay_check_{name}", rp[name])
        for name, s in sps:
            if getattr(s, "dc", None) is not None:
                gat = gather(s.tail_report())
                if rank == 0:
                    print(f"DC {name} " + json.dumps(gat), flush=True)
        del wsets
        for _, s in sps:
            s.close()

    # --- g: one kernel and its rows on different memory (window, weights, kernel module) ---------------

    def heap_block(n, align):
        """(raw, ptr): ``n`` bytes of the shmem heap at an ``align``-aligned address (free ``raw``).
        Collective: peers address the block by heap offset, so ``ptr - raw`` must match on every rank.
        """
        import mori.shmem as ms

        raw = ms.shmem_malloc(n + align)
        ptr = -(-raw // align) * align
        pads = [None] * world
        dist.all_gather_object(pads, ptr - raw)
        assert len(set(pads)) == 1, f"heap_block pads by rank: {pads}"
        return raw, ptr

    def g_small_path(kmod_g, win, align):
        """A SmallPath whose window is a cco window (win cco), cached cco memory (cached) or a piece of the
        mori shmem heap (heap: where aiter's buffers live; peer addresses from shmem_ptr_p2p).
        """
        if win == "cco":
            return SmallPath(op, cap, args.coh, kmod_g, knobs)
        import types

        import mori.shmem as ms

        from mori.ops.mega_moe import small as small_mod

        if win == "heap":
            import aiter_arm

            aiter_arm._ensure_shmem()

        class Mem:
            def __init__(self, n):
                self.size = -(-n // align) * align
                self.raw, self.ptr = heap_block(self.size, align)

            def close(self):
                ms.shmem_free(self.raw)

        class Nop:
            def close(self):
                pass

        class GComm:
            def alloc_mem(self, n):
                if win == "cached":
                    return op.comm.alloc_mem(n, cached=True)
                return Mem(n)

            def register_window(self, ptr, n):
                if win == "cached":
                    return op.comm.register_window(ptr, n)
                return Nop()

            def barrier(self):
                op.comm.barrier()

        class OpView:
            comm = GComm()
            dev_comm = (
                op.dev_comm
                if win == "cached"
                else types.SimpleNamespace(lsa_rank=0, per_rank_size=0)
            )

            def __getattr__(self, k):
                return getattr(op, k)

        s = SmallPath(OpView(), cap, args.coh, kmod_g, knobs)
        if win == "heap":
            base, lay = s.mem.ptr, s.layout
            peers = [
                [ms.shmem_ptr_p2p(base + lay[r], rank, p) for p in range(world)]
                for _, r in small_mod._P2P
            ]
            s.p2p.copy_(torch.tensor(peers, dtype=torch.int64))
            for p, slot in enumerate(s._peer_slots[:world]):
                s._template[slot] = ms.shmem_ptr_p2p(base, rank, p)
        torch.cuda.synchronize()
        op.comm.barrier()
        return s

    def g_move(s, regions):
        """Move some window regions of the cco SmallPath ``s`` to a heap block of the same layout (peer and local
        addresses, the rows / scales arguments); comb_inp and tok_done move together (TOK_DONE_OFF).
        """
        import aiter_arm
        import mori.shmem as ms

        from mori.ops.mega_moe import small as small_mod
        from mori.tensor_utils import from_gpu_ptr

        aiter_arm._ensure_shmem()
        lay = s.layout
        if ("comb_inp" in regions) != ("tok_done" in regions):
            raise ValueError("comb_inp and tok_done move together")
        size = -(-lay["total"] // (2 << 20)) * (2 << 20)
        raw, ptr = heap_block(size, 2 << 20)
        from_gpu_ptr(ptr, (size,), torch.uint8).zero_()
        s._g_heap = raw

        def addr(r):
            return ptr + lay[r]

        p2p = s.p2p.cpu()
        for i, (_, r) in enumerate(small_mod._P2P):
            if r in regions:
                p2p[i] = torch.tensor(
                    [ms.shmem_ptr_p2p(addr(r), rank, p) for p in range(world)]
                )
        s.p2p.copy_(p2p)
        for slot, r in (
            ("RUNNING", "running"),
            ("COUNT_DONE", "count_done"),
            ("G2_STIDS", "srcmap"),
            ("G2_SWEIGHTS", "wts"),
            ("FC_XDB", "xdb"),
            ("FC_INP", "comb_inp"),
        ):
            if r in regions:
                s._template[small_mod._SLOT[slot]] = addr(r)
        if "rows" in regions:
            s.rows = from_gpu_ptr(addr("rows"), tuple(s.rows.shape), torch.uint8).view(
                s.rows.dtype
            )
        if "scales" in regions:
            s.scales = (
                from_gpu_ptr(addr("scales"), (s.scales.numel() * 4,), torch.uint8)
                .view(torch.int32)
                .view(s.scales.shape)
            )
        torch.cuda.synchronize()
        op.comm.barrier()

    def g_hot(s, off):
        """Move the SmallPath ``s``'s rank-local protocol words (launch epoch, work heads, GEMM2 counts / ready
        words, plan words, send counts, combine counters, parity / expected) into a fresh 2 MiB-aligned block, packed
        at 512 B steps from byte ``off``; the window stays."""
        from mori.ops.mega_moe import small as small_mod

        pool = torch.zeros(6 << 20, dtype=torch.uint8, device="cuda")
        s._g_pool = pool
        base = -(-pool.data_ptr() // (2 << 20)) * (2 << 20) + off
        cur = base
        for attr, slot in (
            ("launch_epoch", "LAUNCH_EPOCH"),
            ("work_head", "WORK_HEAD"),
            ("group_done", "GROUP_DONE"),
            ("g2_cnt", "G2_CNT"),
            ("g2_ready", "G2_READY"),
            ("plan_nv", "PLAN_NV"),
            ("send_cnt", "SEND_CNT"),
            ("plan_rec", "SH_SYNC"),
            ("parity", None),
            ("expected", None),
            ("fc_cnt", "FC_CNT"),
            ("trecv", "FC_TRECV"),
        ):
            t = getattr(s, attr)
            nb = t.numel() * t.element_size()
            lo = cur - pool.data_ptr()
            v = pool[lo : lo + nb].view(t.dtype)
            v.copy_(t.view(-1))
            setattr(s, attr, v)
            if slot is not None:
                s._template[small_mod._SLOT[slot]] = v.data_ptr()
            cur += -(-nb // 512) * 512
        assert cur - pool.data_ptr() <= pool.numel()
        torch.cuda.synchronize()

    def case_g():
        # arms in --g-arms order, one weight set a chain layer (unless w=own); see --g-arms
        from mori.ops.mega_moe import MegaMoeWeights

        if args.g_ref and args.g_ref not in [n for n, _ in g_specs]:
            raise ValueError(f"--g-ref {args.g_ref!r} is not a --g-arms name")
        N = max(args.g_chain, 1)
        Ts = [int(v) for v in args.ab_tokens.split(",") if v.strip()]
        wsets = [op._weights] + [
            MegaMoeWeights(
                *(t.clone() if torch.is_tensor(t) else t for t in op._weights)
            )
            for _ in range(N - 1)
        ]
        mw = [(w.w1, w.w1_scale, w.w2, w.w2_scale) for w in wsets]
        arms, outs = [], {}
        t1 = time.time()
        for name, o in g_specs:
            if "aiter" in o:
                import aiter_arm

                lay = aiter_arm.make_aiter_layer(
                    rank=rank,
                    world=world,
                    net=dict(NET),
                    m_max=cap,
                    w1=model.raw["w1"],
                    w1_scale=model.raw["w1_scale"],
                    w2=model.raw["w2"],
                    w2_scale=model.raw["w2_scale"],
                    device=torch.device("cuda", torch.cuda.current_device()),
                    route=o.get("route", args.g_route),
                )
                aw0 = lay.moe._construction_weights
                same = [
                    bool(
                        torch.equal(
                            a.view(torch.uint8).flatten(), m.view(torch.uint8).flatten()
                        )
                    )
                    for a, m in zip(aw0, mw[0])
                ]
                own = o.get("w", "shared") == "own"
                if not own and not all(same):
                    raise RuntimeError(
                        f"g: {name}: aiter's weights differ from the op's ({same})"
                    )
                if own:
                    aws = [aw0] + [tuple(t.clone() for t in aw0) for _ in range(N - 1)]
                else:
                    aws = [
                        tuple(
                            m.view(torch.uint8).view(a.shape) for m, a in zip(ws, aw0)
                        )
                        for ws in mw
                    ]
                log(f"NOTE g: {name} aiter route weights equal {same}, own={own}")

                def fn(x, wts, ids, li, lay=lay, aws=aws):
                    lay.moe.bind_weights(*aws[li])
                    return lay(x, wts, ids)

                arms.append((name, fn, lay))
            else:
                km = kmod_of(o.get("kmod", "vendored"))
                s = g_small_path(km, o.get("win", "cco"), int(o.get("align", 2 << 20)))
                if o.get("heap"):
                    g_move(s, set(o["heap"].split("+")))
                if "hot" in o:
                    g_hot(s, int(o["hot"]))

                # own output: a shared op.out would let an arm that writes nothing match
                out = outs[name] = torch.empty(
                    cap * H, dtype=torch.bfloat16, device="cuda"
                )

                def fn(x, wts, ids, li, s=s, out=out):
                    T = int(x.shape[0])
                    view = out[: T * H].view(T, H)
                    s(x, wts, ids, T, wsets[li], view.data_ptr())
                    return view

                arms.append((name, fn, s))
                if rank == 0:
                    print(
                        f"PROBE_G_ARM {name} kmod={km.__name__} win={o.get('win', 'cco')} "
                        f"window {s.mem.ptr:#x} +{s.mem.size >> 20} MiB",
                        flush=True,
                    )
        sync()
        log(f"NOTE g: arms {[a[0] for a in arms]} built in {time.time() - t1:.1f}s")
        names = [a[0] for a in arms]
        ref = args.g_ref or names[-1]
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        bits = {n: [] for n in names}
        for fmb in (int(v) for v in args.flush_mb.split(",") if v.strip()):
            flush_buf = (
                torch.empty(fmb << 20, dtype=torch.uint8, device="cuda")
                if fmb
                else None
            )
            for ti, T in enumerate(Ts):
                sets = [
                    Model.inputs(rank, T, 20000 + 100 * ti + s_, args.q_kind)
                    for s_ in range(N_SETS)
                ]
                statics = [t.clone() for t in sets[0]]
                x, ids, wts = statics
                graphs, o0 = {}, None
                for name, fn, _ in arms:
                    for li in range(N):
                        y = fn(x, wts, ids, li)
                    if name in outs:
                        # the compared call must write it
                        outs[name].fill_(float("nan"))
                    y = fn(x, wts, ids, 0).clone()
                    sync()
                    if o0 is None:
                        o0 = y
                        if not bool(torch.isfinite(o0).all()):
                            raise RuntimeError(
                                f"g: {name} left NaN / inf in its output"
                            )
                    if fmb == 0 or ti == 0:
                        same = bool(
                            torch.equal(o0.view(torch.int16), y.view(torch.int16))
                        )
                        bits[name].append(
                            [same, 0 if same else int((o0 != y).any(dim=1).sum()), 0, 0]
                        )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for li in range(N):
                            fn(x, wts, ids, li)
                    graphs[name] = g
                    sync()

                def replay(g, n, k0):
                    ts = []
                    for k in range(k0, k0 + n):
                        for dst, src in zip(statics, sets[k % N_SETS]):
                            dst.copy_(src)
                        if flush_buf is not None:
                            flush_buf.fill_(k & 255)
                        sync()
                        ev[0].record()
                        g.replay()
                        ev[1].record()
                        torch.cuda.synchronize()
                        ts.append(ev[0].elapsed_time(ev[1]) * 1000.0 / N)
                    return sorted(ts)[len(ts) // 2]

                k = 0
                for name in names:
                    replay(graphs[name], args.warmup, k)
                    k += args.warmup
                per = {n: [] for n in names}
                for rd in range(args.rounds):
                    meds = {}
                    for name in names if rd % 2 == 0 else names[::-1]:
                        meds[name] = replay(graphs[name], args.replays, k)
                        k += args.replays
                    gm = gather(meds)
                    for name in names:
                        per[name].append(round(max(m[name] for m in gm), 2))
                row = {}
                for name in names:
                    v = per[name]
                    r = sorted(a / b for a, b in zip(v, per[ref]))
                    row[name] = dict(
                        med=round(sorted(v)[len(v) // 2], 2),
                        r=round(r[len(r) // 2], 4),
                        rounds=v,
                    )
                log(
                    "PROBE "
                    + json.dumps(
                        dict(case=f"g/flush{fmb}", T=T, N=N, ref=ref, arms=row)
                    )
                )
                if rank == 0:
                    print(
                        f"GAB flush={fmb} N={N} T={T:>4} "
                        + " | ".join(
                            f"{n} {row[n]['med']:.1f} r{row[n]['r']:.4f}" for n in names
                        ),
                        flush=True,
                    )
                graphs.clear()
                sync()
        for name in names[1:]:
            verdict(f"g/bit_exact_{name}_vs_{names[0]}", bits[name])
        import mori.shmem as ms

        for _, _, s in arms:
            if isinstance(s, SmallPath):
                s.close()
                if getattr(s, "_g_heap", None):
                    ms.shmem_free(s._g_heap)
        arms.clear()  # aiter's layers have no close: drop them
        sync()

    cases = dict(
        a=case_a,
        b=case_b,
        c=case_c,
        d=case_d,
        e=case_e,
        m=case_m,
        x=case_x,
        f=case_f,
        k=case_k,
        p=case_p,
        q=case_q,
        g=case_g,
    )
    for c in args.cases:
        t1 = time.time()
        log(f"PROBE_CASE {c} start")
        try:
            cases[c]()
        except Exception as e:  # noqa: BLE001
            emit(f"{c}/error", False, error=f"{type(e).__name__}: {e}")
            import traceback

            traceback.print_exc()
        sync()
        t_case[c] = round(time.time() - t1, 1)
        log(f"PROBE_CASE {c} done {t_case[c]}s")

    sync()
    sp.close()
    op.close()
    sync()
    comm.destroy()
    if rank == 0:
        nf = sum(not r["ok"] for r in results)
        print(
            f"PROBE_SUMMARY {len(results)} checks, {nf} FAIL, case seconds {t_case}",
            flush=True,
        )
    dist.barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
