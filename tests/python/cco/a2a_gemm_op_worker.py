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
"""Ranks for ``test_a2a_gemm_op.py``: exercises ``A2aGemmOp`` itself.

Every check compares this rank's ``C`` against an fp32 reference rebuilt from
every source's seed. Each source owns a K segment, so a band that never
arrived, or arrived stale, moves relL2 far from fp8's floor.

Prints one ``RESULT_JSON`` line from rank 0 with every rank's verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.a2a_gemm import A2aGemmOp
from mori.ops.gemm_ar import preshuffle_b

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "benchmark/cco/flydsl/a2a_gemm")
)
import bench_a2a_gemm as B  # noqa: E402  (operands and reference only)

#: fp8's floor at these operands is ~1.7e-3; a missing segment lands near 1/P.
TOL = 3e-3
#: Spans a single band (P=8 at 1024 and 2048), several bands with ``wait=tile``
#: (P=8 at 4096), and a change of chunk count between consecutive calls.
M_PLAN = (4096, 1024, 2048, 4096)
#: bf16: partial last row tiles (896 and 384 tokens are 3.5 and 1.5 tiles of
#: 256, as MiniMax-H3's 3968 is 15.5), uneven bands, and a change of band count
#: between consecutive calls. The in-place call and the graph run at 896.
BF16_M_PLAN = (1024, 896, 384, 1024)
BF16_M = 896


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


class _Inputs:
    def __init__(self, rank, world, n, k, quant="ptpc"):
        self.rank, self.world, self.k = rank, world, k
        self.bf16 = quant == "bf16"
        self.dt = torch.bfloat16 if self.bf16 else B.FP8
        self.b, self.sb = B.weight(n, k, self.dt)
        # bf16 takes the weight as stored.
        self.b_pre = self.b if self.bf16 else preshuffle_b(self.b)

    def a(self, m, salt):
        return B.head_shard(
            self.rank, self.world * m, self.k // self.world, salt, self.dt
        )

    def sa(self, m, salt):
        r = self.rank
        return B.token_scale(self.world * m, salt)[r * m : (r + 1) * m].contiguous()

    def scales(self, m, salt):
        """The call's scale arguments: none for bf16."""
        return () if self.bf16 else (self.sa(m, salt), self.sb)

    def rel(self, c, m, salt):
        ref = B.reference(self.world, self.rank, m, self.k, self.b, self.sb, salt)
        return ((c.float() - ref).norm() / ref.norm()).item()


def case_correct(op, x: _Inputs):
    """Several M on one instance (and so several chunk counts), one call that
    quantizes (fp8) or writes (bf16) straight into ``send_buffer``, then graph
    replays."""
    out = []
    for i, m in enumerate(BF16_M_PLAN if x.bf16 else M_PLAN):
        salt = 1 + i
        c = op(x.a(m, salt), x.b_pre, *x.scales(m, salt))
        torch.cuda.synchronize()
        out.append(("eager", m, op.chunks_for(m), x.rel(c, m, salt)))
    m, salt = (BF16_M if x.bf16 else 2048), 9
    send = op.send_buffer(m)
    send.copy_(x.a(m, salt))
    c = op(send, x.b_pre, *x.scales(m, salt))
    torch.cuda.synchronize()
    out.append(("in-place", m, op.chunks_for(m), x.rel(c, m, salt)))
    # Graph: capture on static inputs, then refill them and replay. The epoch
    # and the counter snapshot live in the window, so a replay advances them
    # exactly as an eager call does.
    m = BF16_M if x.bf16 else 4096
    a_s = x.a(m, 10).clone()
    sc_s = [t.clone() for t in x.scales(m, 10)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(a_s, x.b_pre, *sc_s)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        c = op(a_s, x.b_pre, *sc_s)
    for salt in (11, 12):
        a_s.copy_(x.a(m, salt))
        for dst, src in zip(sc_s, x.scales(m, salt)):
            dst.copy_(src)
        g.replay()
        torch.cuda.synchronize()
        out.append(("graph", m, op.chunks_for(m), x.rel(c, m, salt)))
    return {"checks": out, "ok": all(r < TOL for *_, r in out)}


def _delay(ms: float):
    """Keep this rank's stream busy for about ``ms`` before the next work."""
    if hasattr(torch.cuda, "_sleep"):
        torch.cuda._sleep(int(ms * 1e6))  # cycles at ~1 GHz; only "long" matters
    else:  # pragma: no cover - a GPU without the sleep kernel
        y = torch.randn(4096, 4096, device="cuda")
        for _ in range(int(ms)):
            y = y @ y / 64


def case_skew(op, x: _Inputs, delay_ms):
    """Back to back with no host sync, one rank late per call, as a slow
    attention would be. Bands from a peer that is ahead must not be counted
    toward the late rank's previous call, nor land in a recv it still reads."""
    m, calls = (BF16_M if x.bf16 else 4096), x.world
    outs = []
    for i in range(calls):
        if x.rank == i % x.world:
            _delay(delay_ms)
        outs.append(op(x.a(m, 20 + i), x.b_pre, *x.scales(m, 20 + i)).clone())
    torch.cuda.synchronize()
    rels = [x.rel(c, m, 20 + i) for i, c in enumerate(outs)]
    return {"rels": rels, "ok": all(r < TOL for r in rels)}


def case_reject(comm, n, k):
    def verdict(**kw):
        kw = {"n": n, "k": k, "m_max": 256, **kw}
        try:
            with A2aGemmOp(comm, **kw) as op:
                op.self_test()
                return "accepted"
        except (ValueError, RuntimeError) as e:
            return f"rejected: {type(e).__name__}"

    def computes(**kw):
        """Built, and a call at ``m_max`` returns the reference."""
        kw = {"n": n, "k": k, "m_max": 256, **kw}
        m = kw["m_max"]
        quant = kw.get("quant", "ptpc")
        x = _Inputs(comm.rank, comm.nranks, kw["n"], kw["k"], quant)
        try:
            with A2aGemmOp(comm, **kw) as op:
                c = op(x.a(m, 30), x.b_pre, *x.scales(m, 30))
                torch.cuda.synchronize()
                rel = x.rel(c, m, 30)
        except (ValueError, RuntimeError) as e:
            return f"rejected: {type(e).__name__}"
        return "computes" if rel < TOL else f"wrong: rel {rel:.3g}"

    return {
        "ok_args": verdict(),
        "k_not_whole_steps": verdict(k=k + 64),
        "n_not_tiled": verdict(n=n + 128),
        "bad_mode": verdict(mode="pull"),
        # bf16 steps K by 64: a segment of 64 more columns per source is whole
        # steps there, 32 more is not.
        "bf16_ok": verdict(quant="bf16", k=k + 64 * 8, m_max=384),
        "bf16_k_not_whole_steps": verdict(quant="bf16", k=k + 32 * 8),
        "bad_quant": verdict(quant="fp16"),
        # waves=4 is the bf16 GEMM's, its fused mode waits per tile only, and 4
        # and 8 are the only counts.
        "bf16_waves4": verdict(quant="bf16", k=k + 64 * 8, m_max=384, waves=4),
        "ptpc_waves4": verdict(waves=4),
        "bf16_waves6": verdict(quant="bf16", waves=6),
        "bf16_waves4_segment": verdict(quant="bf16", waves=4, wait="segment"),
        # Split mode has no band waits, so on 4 waves too it takes either wait.
        "bf16_waves4_split_segment": computes(
            quant="bf16", waves=4, mode="split", wait="segment"
        ),
        # Its B offsets are 32-bit: a B of 2^31 elements is refused before
        # anything is allocated (K in whole 64-wide steps per source at P<=8).
        "bf16_waves4_big_b": verdict(
            quant="bf16", waves=4, k=-(-(1 << 31) // (n * 512)) * 512
        ),
    }


def case_acquire(comm, n, k):
    """What ``acquire`` each op took, and whether the window was uncached: no
    call, so it runs on a cached window too."""

    def built(**kw):
        try:
            with A2aGemmOp(comm, n=n, k=k, m_max=256, **kw) as op:
                return {"acquire": op.acquire, "uncached": op.mem.uncached}
        except ValueError as e:
            return {"rejected": f"ValueError: {e}"}

    return {
        "default": built(),
        "none": built(acquire="none"),
        "none_split": built(acquire="none", mode="split"),
        "inv": built(acquire="inv"),
        "bf16_4w": built(quant="bf16", waves=4),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case",
        choices=("correct", "skew", "self_test", "reject", "acquire", "all"),
        required=True,
    )
    p.add_argument("--mode", default="fused")
    p.add_argument("--quant", default="ptpc", choices=("ptpc", "bf16"))
    p.add_argument("--waves", type=int, default=8, choices=(8, 4))
    p.add_argument("-n", type=int, default=2048)
    p.add_argument("--k-shard", type=int, default=512)
    p.add_argument("--delay-ms", type=float, default=20.0)
    args = p.parse_args()

    rank, world, uid = _setup()
    k = world * args.k_shard
    m_max = max(M_PLAN)
    # "all": every case but reject and acquire, an op each, keyed case/mode,
    # with /bf16 for quant="bf16" and /4w for its 4-wave GEMM. reject stays a
    # launch of its own, as it needs the communicator's first dev-comm, and so
    # does acquire, which also runs on a cached window (CCO_UNCACHED_WINDOW=0).
    if args.case == "all":
        runs = [("self_test", "fused", "ptpc", 8), ("self_test", "fused", "bf16", 8)]
        runs += [
            (case, mode, quant, waves)
            for case in ("correct", "skew")
            for mode in ("fused", "split")
            for quant, waves in (("ptpc", 8), ("bf16", 8), ("bf16", 4))
        ]
    else:
        runs = [(args.case, args.mode, args.quant, args.waves)]
    wb = max(
        A2aGemmOp.window_bytes_for(world, k=k, m_max=m_max, quant=quant)
        for _, _, quant, _ in runs
    )
    vmm = (len(runs) + 1) * wb + (256 << 20)
    results = []
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        for case, mode, quant, waves in runs:
            if case == "reject":
                res = case_reject(comm, args.n, k)
            elif case == "acquire":
                res = case_acquire(comm, args.n, k)
            else:
                x = _Inputs(rank, world, args.n, k, quant)
                with A2aGemmOp(
                    comm,
                    n=args.n,
                    k=k,
                    m_max=m_max,
                    mode=mode,
                    quant=quant,
                    waves=waves,
                ) as op:
                    if case == "self_test":
                        op.self_test()
                        res = {"ok": True}
                    elif case == "correct":
                        res = case_correct(op, x)
                    else:
                        res = case_skew(op, x, args.delay_ms)
                    torch.cuda.synchronize()
            if args.case != "all" or case == "reject":
                key = case
            elif case == "self_test":
                # ptpc keeps the key it always had.
                key = "self_test" + ("/bf16" if quant == "bf16" else "")
            else:
                key = f"{case}/{mode}" + ("/bf16" if quant == "bf16" else "")
                key += "/4w" if waves == 4 else ""
            results.append((key, res))
    for key, res in results:
        gathered = [None] * world
        dist.all_gather_object(gathered, res)
        if rank == 0:
            print("RESULT_JSON " + json.dumps({"case": key, "ranks": gathered}))
    dist.barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
