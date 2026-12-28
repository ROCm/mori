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
"""Ranks for ``test_gemm_a2a_op.py``: exercises ``GemmA2AOp`` itself.

Every check reads what *arrived*, per source rank, against an fp32 reference
rebuilt from that source's seed -- a transport that moves nothing leaves this
rank's own block right and every other one wrong.

Prints one ``RESULT_JSON`` line from rank 0 with every rank's verdict.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import warnings
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist

from mori.cco import (
    GDA_CONNECTION_NONE,
    CCODevCommRequirements,
    Communicator,
    UniqueId,
)
from mori.cco import cco as _cco
from mori.tensor_utils import from_gpu_ptr
from mori.ops.gemm_a2a import GemmA2AOp
from mori.ops.gemm_a2a import op as op_mod
from mori.ops.gemm_ar import preshuffle_a_scale, preshuffle_b

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "benchmark/cco/flydsl/gemm_a2a")
)
import bench_gemm_a2a as B  # noqa: E402  (operands and reference only)

#: Below fp8's own floor (1.66e-3 at these operands) with headroom; a missing or
#: stale block lands near 1.0. bf16's output rounding lands at the same floor.
TOL = 3e-3
#: The bf16 cases' shape: a ragged shard (8 x 384 columns, 1.5 tiles of 256 per
#: destination, as MiniMax-H3's 2688 is 10.5) and, in M_PLAN, a partial last row
#: tile (896 rows, 3.5 tiles of 256, as its 4736 at 5 s is 18.5).
BF16_N, BF16_K = 3072, 1024
#: (M, salt) of the eager calls, then the graph's M, per quant.
M_PLAN = {"bf16": ((2048, 1), (896, 2), (2048, 3))}
DEFAULT_M_PLAN = ((2048, 1), (1024, 2), (2048, 3))
GRAPH_M = {"bf16": 896}
#: bf16 in several chunks: MiniMax-H3's own shard, 2688 columns (10.5 tiles, 88
#: N tiles over 8 destinations), is 2.75 waves of 256x256 tiles at M=2048 and
#: 1.4 at M_PLAN's partial 896 on 256 CUs. BF16_N's is under one wave at both,
#: so one chunk.
BF16_WIDE_N = 8 * 2688
#: An explicit chunks= above the 16 a fused chunk plan holds, at an M whose row
#: tiles have divisors above 16 (4096: 32 tiles of 128), then at 2048 (16).
BIG_CHUNKS = 32
BIG_CHUNKS_M_PLAN = ((4096, 1), (2048, 2), (4096, 3))
#: case_stress's shapes (n, k, m): MiniMax-H3's QKV in bf16 (a ragged shard of
#: 10.5 tiles and a partial last row tile) and Llama-3.1-70B's QKV in ptpc.
STRESS_SHAPE = {"bf16": (21504, 5376, 4736), "ptpc": (10240, 8192, 4096)}
STRESS_CALLS = 400
#: The publications case_stress runs. "cached-none" is the negative control:
#: cached staging with no fence, which GemmA2AOp refuses on a cached window; the
#: worker lifts that refusal for it alone.
STRESS_PUBLICATIONS = {
    "default": {},
    "cached-none": {"fence": "none", "peer_uncached": False},
}


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _seed(src: int, salt: int) -> int:
    # make_operands seeds A from its rank argument and B from a constant, so a
    # different "rank" gives different A against the same, replicated B.
    return src + 64 * salt


def _inputs(src, salt, m, n, k, quant):
    a, b, sa, sb = B.make_operands(_seed(src, salt), m, n, k, quant)
    if quant == "bf16":
        # bf16 takes the weight as stored and no scales.
        return a, b
    if quant == "mxfp8":
        sa_arg, sb_arg = preshuffle_a_scale(sa), sb.to(torch.int32).t().contiguous()
    else:
        sa_arg, sb_arg = sa, sb
    return a, preshuffle_b(b), sa_arg, sb_arg


def _worst(recv, rank, world, salt, m, n, k, quant):
    """Worst per-source relL2 of this rank's received block, and all of them."""
    shard = n // world
    cols = slice(rank * shard, (rank + 1) * shard)
    rels = []
    for src in range(world):
        a, b, sa, sb = B.make_operands(_seed(src, salt), m, n, k, quant)
        ref = B.reference_gemm(a, b, sa, sb, quant)[:, cols]
        got = recv[src * m : (src + 1) * m].float()
        rels.append(((got - ref).norm() / ref.norm()).item())
    return max(rels), rels


def case_correct(op, rank, world, n, k, quant, m_plan=None, graph_m=None):
    """Two M values on one instance, alternating, then a captured graph."""
    out = []
    for m, salt in m_plan or M_PLAN.get(quant, DEFAULT_M_PLAN):
        recv = op(*_inputs(rank, salt, m, n, k, quant))
        torch.cuda.synchronize()
        out.append(("eager", m, _worst(recv, rank, world, salt, m, n, k, quant)[0]))
    # Graph: capture on static inputs, then refill them and replay. The call
    # counter lives on the device, so the credit and the barrier advance per
    # replay exactly as they do per eager call.
    m = graph_m or GRAPH_M.get(quant, 2048)
    static = [t.clone() for t in _inputs(rank, 4, m, n, k, quant)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(*static)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        recv = op(*static)
    for salt in (5, 6):
        for dst, src in zip(static, _inputs(rank, salt, m, n, k, quant)):
            dst.copy_(src)
        g.replay()
        torch.cuda.synchronize()
        out.append(("graph", m, _worst(recv, rank, world, salt, m, n, k, quant)[0]))
    # Every call puts its election counters back to zero; one left running is
    # one that will cross 2^31 and elect the wrong tile.
    left = 0
    for m, slot in op._shape_slot.items():
        cfg = op._cfg(m, slot=slot)
        ctr = from_gpu_ptr(
            op.mem.ptr + cfg.counter_off, (cfg.counter_set_bytes // 4,), torch.int32
        )
        left += int(ctr.count_nonzero())
    return {
        "checks": out,
        "counters_left": left,
        # The chunks each M ran with: the wave rule's plan, or [] for even ones.
        "plans": {str(m): list(op.chunk_plan_for(m)) for m in op._shape_slot},
        "scheduled": {str(m): op.order_for(m) is not None for m in op._shape_slot},
        "chunks": {str(m): op.chunks_for(m) for m in op._shape_slot},
        "window_uncached": bool(op.mem.uncached),
        "ok": all(w < TOL for *_, w in out) and left == 0,
    }


def case_stress(op, rank, world, n, k, quant, m, calls):
    """Back-to-back calls alternating two input sets, each output compared bit
    for bit with its set's first, which is checked against fp32. A block the
    copy engine read before its tile's stores reached memory holds the previous
    call's data, the other set's, so it cannot pass."""
    salts = (7, 8)
    ins = [_inputs(rank, salt, m, n, k, quant) for salt in salts]
    first = []
    for x, salt in zip(ins, salts):
        recv = op(*x)
        torch.cuda.synchronize()
        first.append((recv.clone(), _worst(recv, rank, world, salt, m, n, k, quant)[0]))
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    for c in range(calls):
        bad += (op(*ins[c % 2]) != first[c % 2][0]).any().to(torch.int64)
    torch.cuda.synchronize()
    return {
        "first_worst": [w for _, w in first],
        "bad_calls": int(bad),
        "calls": calls,
        "window_uncached": bool(op.mem.uncached),
        "ok": all(w < TOL for _, w in first) and int(bad) == 0,
    }


def case_reject(comm, n, k):
    """What the constructor must refuse rather than return wrong bytes from.

    The communicator's first dev-comm fixes its SDMA queue count (one here, or
    none with SDMA off); a later request for more only logs.
    """
    reqs = CCODevCommRequirements()
    reqs.gda_connection_type = GDA_CONNECTION_NONE
    reqs.gda_signal_count = 0
    reqs.gda_counter_count = 0
    reqs.sdma_queue_count = 1
    first = comm.create_dev_comm(reqs)
    # What an op's window will be: a default allocation, as the op makes.
    probe = comm.alloc_mem(1 << 21)
    uncached = bool(probe.uncached)
    probe.close()

    def verdict(**kw):
        kw = {"n": n, "m_max": 256, **kw}
        try:
            with GemmA2AOp(comm, **kw):
                return "accepted"
        except (ValueError, RuntimeError) as e:
            return f"rejected: {type(e).__name__}"

    out = {
        "queues_on_comm": first.sdma_num_queue,
        "window_uncached": uncached,
        "k128": verdict(k=128),
        # The publication: an unknown fence, and cached staging with no fence,
        # which only an uncached window publishes.
        "bad_fence": verdict(k=k, fence="sometimes"),
        "none_cached": verdict(k=k, fence="none", peer_uncached=False),
        "fenced": verdict(k=k, fence="leader", peer_uncached=False),
        "one_queue": verdict(k=k, sdma_queues=1),
        "two_queues": verdict(k=k, sdma_queues=2),
        # bf16: a ragged shard is fine, a shard that is not whole 128-column
        # granules or K below two 64-wide steps is not.
        "bf16_ragged": verdict(k=k, quant="bf16", n=BF16_N),
        "bf16_n_not_granules": verdict(k=k, quant="bf16", n=BF16_N + 8 * 64),
        "bf16_k64": verdict(k=64, quant="bf16", n=BF16_N),
        # waves=4 is the bf16 GEMM's, and 4 and 8 are the only counts.
        "bf16_waves4": verdict(k=k, quant="bf16", n=BF16_N, waves=4),
        "ptpc_waves4": verdict(k=k, waves=4),
        "bf16_waves6": verdict(k=k, quant="bf16", n=BF16_N, waves=6),
        # Its offsets are 32-bit: an A (m_max rows) or B of 2^31 elements is
        # refused before anything is allocated.
        "bf16_waves4_big_a": verdict(
            k=k, quant="bf16", n=BF16_N, waves=4, m_max=-(-(1 << 31) // k)
        ),
        "bf16_waves4_big_b": verdict(
            k=-(-(1 << 31) // (BF16_N * 64)) * 64, quant="bf16", n=BF16_N, waves=4
        ),
    }
    first.close()
    return out


def _delay(ms: float):
    """Keep this rank's stream busy for about ``ms`` before the next work."""
    if hasattr(torch.cuda, "_sleep"):
        torch.cuda._sleep(int(ms * 1e6))  # cycles at ~1 GHz; only "long" matters
    else:  # pragma: no cover - a GPU without the sleep kernel
        x = torch.randn(4096, 4096, device="cuda")
        for _ in range(int(ms)):
            x = x @ x / 64


def case_race(op, rank, world, n, k, quant, victim_delay_ms):
    """The recv-reuse race, provoked.

    Everyone runs call 1. The victim (rank 0) then keeps its stream busy before
    it reads the result, as a slow attention would; everyone else goes straight
    into call 2 with different inputs. Without the credit their pushes land in
    the victim's recv while it is still unread. With it, they wait for the
    victim to start call 2 -- which its stream only does after the read.
    """
    m = 2048
    recv = op(*_inputs(rank, 1, m, n, k, quant))
    if rank == 0:
        _delay(victim_delay_ms)
        snap = recv.clone()  # the "consumer": ordered before call 2 on this stream
    op(*_inputs(rank, 2, m, n, k, quant))
    torch.cuda.synchronize()
    if rank != 0:
        return {"victim": False}
    worst, rels = _worst(snap, rank, world, 1, m, n, k, quant)
    return {"victim": True, "worst": worst, "per_source": rels, "ok": worst < TOL}


def case_capture_first(comm, rank, world, n, k, quant, m=2048):
    """The first call at an M, captured into a CUDA graph. A host-built order is
    copied into the window from the host, which a capture cannot record: under
    "auto" (made to pick the boundary schedule here) the M keeps the kernel's own
    order, with a warning, and the replays and a later eager call land;
    schedule="boundary" refuses the call."""
    out = []
    picked = []
    real_pick = op_mod.default_schedule

    def boundary(*args, **kw):
        picked.append(real_pick(*args, **kw))
        return "boundary"

    op_mod.default_schedule = boundary
    try:
        with GemmA2AOp(comm, n=n, k=k, m_max=m, quant=quant, mode="fused") as op:
            static = [t.clone() for t in _inputs(rank, 7, m, n, k, quant)]
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with torch.cuda.graph(g):
                    recv = op(*static)
            for salt in (8, 9):
                for dst, src in zip(static, _inputs(rank, salt, m, n, k, quant)):
                    dst.copy_(src)
                g.replay()
                torch.cuda.synchronize()
                worst = _worst(recv, rank, world, salt, m, n, k, quant)[0]
                out.append(("graph", m, worst))
            recv = op(*_inputs(rank, 10, m, n, k, quant))
            torch.cuda.synchronize()
            out.append(("eager", m, _worst(recv, rank, world, 10, m, n, k, quant)[0]))
            warned = any("under CUDA graph capture" in str(w.message) for w in caught)
            scheduled = op.order_for(m) is not None
            del g
    finally:
        op_mod.default_schedule = real_pick
    with GemmA2AOp(
        comm, n=n, k=k, m_max=m, quant=quant, mode="fused", schedule="boundary"
    ) as op:
        static = [t.clone() for t in _inputs(rank, 11, m, n, k, quant)]
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                op(*static)
            refused = "accepted"
        except RuntimeError as e:
            refused = f"rejected: {e}"
        torch.cuda.synchronize()
        del g
    return {
        "checks": out,
        "warned": warned,
        "scheduled": scheduled,
        "auto_would_pick": picked[:1],
        "boundary": refused,
        "ok": all(w < TOL for *_, w in out),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case",
        choices=(
            "correct",
            "race",
            "self_test",
            "reject",
            "stress",
            "capture_first",
            "all",
        ),
        required=True,
    )
    p.add_argument("--mode", default="fused")
    p.add_argument("--quant", default="ptpc")
    p.add_argument("--no-credit", action="store_true")
    # -n / -k default to the quant's shape: BF16_N x BF16_K for bf16.
    p.add_argument("-n", type=int, default=None)
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--victim-delay-ms", type=float, default=50.0)
    # stress only: M defaults to STRESS_SHAPE's, as -n / -k do there.
    p.add_argument("-m", type=int, default=None)
    p.add_argument("--calls", type=int, default=STRESS_CALLS)
    p.add_argument(
        "--publication", choices=tuple(STRESS_PUBLICATIONS), default="default"
    )
    # correct and stress: the GEMM's waves, 4 for bf16's 4-wave GEMM.
    p.add_argument("--waves", type=int, choices=(8, 4), default=8)
    args = p.parse_args()
    bf16 = args.quant == "bf16"
    if args.case == "stress":
        # Another quant runs at the shape given: -n, -k and -m.
        n, k, m = STRESS_SHAPE.get(args.quant, (None, None, None))
        args.n = n if args.n is None else args.n
        args.k = k if args.k is None else args.k
        args.m = m if args.m is None else args.m
        if None in (args.n, args.k, args.m):
            p.error(
                f"--case stress has no shape for --quant {args.quant}: pass -n, -k, -m"
            )
    if args.n is None:
        args.n = BF16_N if bf16 else 10240
    if args.k is None:
        args.k = BF16_K if bf16 else 2048

    rank, world, uid = _setup()
    m_max = args.m if args.case == "stress" else 2048
    # "all": every case but reject, an op each, keyed case/mode[/quant|/no-credit].
    # reject stays a launch of its own: it needs the communicator's first dev-comm.
    # The op's defaults run the wave rule's chunks and the relaxed counter;
    # correct/fused/ptpc/even runs the earlier even chunks and acq_rel counter,
    # correct/fused/ptpc/chunks32 asks for more chunks than a fused plan holds,
    # correct/fused/bf16/wide runs bf16 in several chunks, and the /4w keys
    # run the bf16 cases on the 4-wave GEMM, its host-built order included.
    waves = {"waves": args.waves} if args.waves != 8 else {}
    if args.case == "all":
        runs = [("self_test", "fused", "ptpc", False, "self_test", {})]
        runs += [
            ("correct", mode, quant, False, f"correct/{mode}/{quant}", {})
            for mode in ("fused", "split")
            for quant in ("ptpc", "mxfp8")
        ]
        runs += [
            (
                "correct",
                mode,
                "bf16",
                False,
                f"correct/{mode}/bf16" + ("/4w" if waves == 4 else ""),
                {"n": BF16_N, "k": BF16_K, "waves": waves},
            )
            for mode in ("fused", "split")
            for waves in (8, 4)
        ]
        runs += [
            (
                "correct",
                "fused",
                "ptpc",
                False,
                "correct/fused/ptpc/even",
                {"chunk_rule": "even", "ctr_order": "acq_rel"},
            ),
            (
                "correct",
                "fused",
                "ptpc",
                False,
                "correct/fused/ptpc/boundary",
                {"schedule": "boundary"},
            ),
            (
                "correct",
                "fused",
                "ptpc",
                False,
                "correct/fused/ptpc/chunks32",
                {
                    "chunks": BIG_CHUNKS,
                    "m_max": 4096,
                    "m_plan": BIG_CHUNKS_M_PLAN,
                    "graph_m": 4096,
                },
            ),
            (
                "correct",
                "fused",
                "bf16",
                False,
                "correct/fused/bf16/wide",
                {"n": BF16_WIDE_N, "k": BF16_K},
            ),
            (
                "correct",
                "fused",
                "bf16",
                False,
                "correct/fused/bf16/wide/4w",
                {"n": BF16_WIDE_N, "k": BF16_K, "waves": 4},
            ),
            (
                "correct",
                "fused",
                "bf16",
                False,
                "correct/fused/bf16/wide/boundary/4w",
                {"n": BF16_WIDE_N, "k": BF16_K, "waves": 4, "schedule": "boundary"},
            ),
        ]
        # The publication before write-through: cached staging and thread 0's
        # system fence on every tile. It stays selectable, so it stays tested.
        runs += [
            (
                "correct",
                "fused",
                quant,
                False,
                f"correct/fused/{quant}/fenced{key}",
                {**shape, "fence": "leader", "peer_uncached": False},
            )
            for quant, key, shape in (
                ("ptpc", "", {}),
                ("bf16", "", {"n": BF16_N, "k": BF16_K}),
                ("bf16", "/4w", {"n": BF16_N, "k": BF16_K, "waves": 4}),
            )
        ]
        runs += [
            (
                "race",
                mode,
                "ptpc",
                nc,
                f"race/{mode}" + ("/no-credit" if nc else ""),
                {},
            )
            for mode in ("fused", "split")
            for nc in (False, True)
        ]
    elif args.case == "stress":
        pub = STRESS_PUBLICATIONS[args.publication]
        runs = [("stress", "fused", args.quant, False, "stress", {**pub, **waves})]
    else:
        runs = [(args.case, args.mode, args.quant, args.no_credit, args.case, waves)]
    wb = max(
        GemmA2AOp.window_bytes_for(
            world,
            n=kw.get("n", args.n),
            m_max=kw.get("m_max", m_max),
            quant=quant,
            chunks=kw.get("chunks"),
        )
        for _, _, quant, _, _, kw in runs
    )
    vmm = (len(runs) + 1) * wb + (256 << 20)
    results = []
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        for case, mode, quant, no_credit, key, kw in runs:
            if case == "reject":
                results.append((key, case_reject(comm, args.n, args.k)))
                continue
            if case == "capture_first":
                res = case_capture_first(comm, rank, world, args.n, args.k, quant)
                results.append((key, res))
                continue
            kw = dict(kw)
            n, k = kw.pop("n", args.n), kw.pop("k", args.k)
            op_m_max = kw.pop("m_max", m_max)
            plan = {
                "m_plan": kw.pop("m_plan", None),
                "graph_m": kw.pop("graph_m", None),
            }
            lift = case == "stress" and args.publication == "cached-none"
            with (
                mock.patch.object(_cco, "mem_is_uncached", lambda *_: True)
                if lift
                else contextlib.nullcontext()
            ):
                op = GemmA2AOp(
                    comm,
                    n=n,
                    k=k,
                    m_max=op_m_max,
                    quant=quant,
                    mode=mode,
                    war_credit=not no_credit,
                    **kw,
                )
            with op:
                # What window_bytes_for sized is what the op allocated, an
                # explicit chunks= included.
                assert op.window_bytes == GemmA2AOp.window_bytes_for(
                    world, n=n, m_max=op_m_max, quant=quant, chunks=kw.get("chunks")
                ), (key, op.window_bytes)
                if case == "self_test":
                    op.self_test()
                    res = {"ok": True}
                elif case == "correct":
                    res = case_correct(op, rank, world, n, k, quant, **plan)
                elif case == "stress":
                    res = case_stress(op, rank, world, n, k, quant, args.m, args.calls)
                else:
                    res = case_race(op, rank, world, n, k, quant, args.victim_delay_ms)
                torch.cuda.synchronize()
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
