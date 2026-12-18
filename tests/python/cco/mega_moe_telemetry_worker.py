# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""8-GPU integration check & A/B latency benchmark for MegaMoeOp straggler telemetry.

Run on an MI355X compute node with:
    export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
    torchrun --nproc_per_node=8 tests/python/cco/mega_moe_telemetry_worker.py --tokens 2048 --iters 50
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import (
    CallTelemetry,
    DetectorConfig,
    JsonlSink,
    MegaMoeOp,
    StragglerDetector,
    StragglerKind,
)

from mega_moe_op_worker import NET, Model, check


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _gather_samples(local: CallTelemetry, world: int) -> list[CallTelemetry]:
    out: list[CallTelemetry | None] = [None] * world
    dist.all_gather_object(out, local)
    return [s for s in out if s is not None]


def _bench(op: MegaMoeOp, x, wts, ids, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        op(x, wts, ids)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        op(x, wts, ids)
    torch.cuda.synchronize()
    dist.barrier()
    return (time.perf_counter() - t0) * 1e6 / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--jsonl", type=str, default="")
    args = ap.parse_args()

    rank, world, uid = _setup()
    m_max = max(2048, 1 << (args.tokens - 1).bit_length())
    net = dict(NET, m_max=m_max)
    # Two op instances (telemetry off vs on) need 2x VMM budget.
    vmm = 2 * MegaMoeOp.vmm_bytes_for(
        world, experts=net["experts"], topk=net["topk"], hidden=net["hidden"], m_max=m_max
    )

    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        model = Model(rank, world, seed=7)
        x, ids, wts = model.inputs(rank, args.tokens, salt=11, kind="uniform")
        x_hot, ids_hot, wts_hot = model.inputs(rank, args.tokens, salt=22, kind="hot")

        with (
            MegaMoeOp(
                comm,
                experts=net["experts"],
                topk=net["topk"],
                hidden=net["hidden"],
                inter=net["inter"],
                m_max=m_max,
                expert_weights=model.packed,
                swiglu_limit=net["swiglu_limit"],
                telemetry=False,
            ) as op_base,
            MegaMoeOp(
                comm,
                experts=net["experts"],
                topk=net["topk"],
                hidden=net["hidden"],
                inter=net["inter"],
                m_max=m_max,
                expert_weights=model.packed,
                swiglu_limit=net["swiglu_limit"],
                telemetry=True,
                telemetry_ring=64,
            ) as op_tel,
        ):
            op_base.warmup()
            op_tel.warmup()
            out = op_tel(x, wts, ids).clone()
            torch.cuda.synchronize()
            chk = check(out, model.reference([args.tokens] * world, salt=11))
            assert chk[0], f"rank {rank} numerical mismatch: {chk}"

            # Interleaved A/B rounds to cancel background node jitter (take median).
            base_rounds, tel_rounds = [], []
            for _ in range(3):
                base_rounds.append(_bench(op_base, x, wts, ids, warmup=5, iters=args.iters))
                tel_rounds.append(_bench(op_tel, x, wts, ids, warmup=5, iters=args.iters))
            base_us = sorted(base_rounds)[1]
            tel_us = sorted(tel_rounds)[1]

            # Attach async reporter and test real-time draining + JSONL sink.
            sink = JsonlSink(args.jsonl) if (args.jsonl and rank == 0) else None
            seen_async: list[CallTelemetry] = []
            reporter = op_tel.attach_telemetry_reporter(
                snapshot_every=1,
                poll_interval_ms=5.0,
                on_sample=seen_async.append,
            )
            with reporter:
                det_skew = StragglerDetector(world, DetectorConfig(enter_streak=3))
                last_seq = op_tel.read_telemetry(0)[1]

                # 0. Balanced uniform baseline -> zero false positives
                det_bal = StragglerDetector(world, DetectorConfig(enter_streak=3))
                bal_report = None
                for _ in range(5):
                    op_tel(x, wts, ids)
                    recs, last_seq = op_tel.read_telemetry(last_seq)
                    assert recs
                    bal_report = det_bal.update(_gather_samples(recs[-1], world))

                # 1. Arrival skew on rank 1 (~3 ms GPU sleep)
                skew_report = None
                for _ in range(5):
                    if rank == 1:
                        torch.cuda._sleep(6_000_000)
                    op_tel(x, wts, ids)
                    recs, last_seq = op_tel.read_telemetry(last_seq)
                    assert recs, f"rank {rank}: expected committed telemetry record"
                    gathered = _gather_samples(recs[-1], world)
                    skew_report = det_skew.update(gathered)

                # 2. Routing hot-spot on rank 0
                det_hot = StragglerDetector(world, DetectorConfig(enter_streak=3))
                hot_report = None
                for _ in range(5):
                    op_tel(x_hot, wts_hot, ids_hot)
                    recs, last_seq = op_tel.read_telemetry(last_seq)
                    assert recs
                    gathered = _gather_samples(recs[-1], world)
                    hot_report = det_hot.update(gathered)

                reporter.flush(synchronize_copy=True)
                if sink is not None and skew_report is not None and hot_report is not None:
                    sink(skew_report)
                    sink(hot_report)

            if rank == 0:
                overhead_pct = (tel_us - base_us) / base_us * 100.0
                summary = {
                    "tokens": args.tokens,
                    "base_us": round(base_us, 2),
                    "tel_us": round(tel_us, 2),
                    "overhead_pct": round(overhead_pct, 3),
                    "async_samples_seen": len(seen_async),
                    "sample_eff_clock_mhz": round(seen_async[-1].eff_clock_mhz, 1) if seen_async else 0.0,
                    "base_rounds_us": [round(v, 2) for v in base_rounds],
                    "tel_rounds_us": [round(v, 2) for v in tel_rounds],
                    "balanced_stragglers": list(bal_report.straggler_ranks) if bal_report else [],
                    "skew_stragglers": list(skew_report.straggler_ranks) if skew_report else [],
                    "skew_r1_kinds": (
                        skew_report.ranks[1].to_dict()["kinds"] if skew_report else []
                    ),
                    "hot_stragglers": list(hot_report.straggler_ranks) if hot_report else [],
                    "hot_r0_kinds": (
                        hot_report.ranks[0].to_dict()["kinds"] if hot_report else []
                    ),
                }
                print(json.dumps(summary, indent=2))
                assert skew_report is not None and StragglerKind.ARRIVAL_SKEW in skew_report.ranks[1].kinds
                assert hot_report is not None and StragglerKind.ROUTE_HOT in hot_report.ranks[0].kinds


if __name__ == "__main__":
    main()
