# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""End-to-end example: SGLang EPLB-style GPU-buffer straggler reporting -> Scheduler input.

Demonstrates the zero-sync forward pipeline on 8x MI355X:
  1. ModelRunner forward pass: MegaMoeOp(telemetry=True) + GpuStragglerRecorder
     (pure GPU extraction -> GPU collective all_gather -> GPU circular buffer -> StragglerMetrics).
  2. GenerationBatchResult.copy_to_cpu(): piggybacks StragglerMetrics.map_device_tensors(_async_d2h)
     onto the batch's existing async pinned D2H + copy_done event.
  3. Scheduler step: reads metrics.to_scheduler_input() -> per-rank capacity weights,
     DP token budgets (allocate_dp_tokens), and EPLB target weights (eplb_capacity_weights).

Run on 8 GPUs:
    export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
    torchrun --nproc_per_node=8 examples/cco/python/mega_moe_straggler_scheduler_example.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import (
    GpuStragglerRecorder,
    MegaMoeOp,
    SchedulerStragglerInput,
    StragglerMetrics,
    preshuffle_weights,
)


def _mx_fp4_random(rows: int, cols: int, g: torch.Generator):
    """Tiny synthetic MXFP4 weight + e8m0 scale pair for example runs."""
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.full((rows, cols // 32), 127, dtype=torch.uint8, device="cuda")
    return w, s


@dataclass
class MockGenerationBatchResult:
    """Minimal replica of SGLang's GenerationBatchResult.copy_to_cpu() contract."""

    straggler_metrics: StragglerMetrics
    copy_done: torch.cuda.Event

    def copy_to_cpu(self, copy_stream: torch.cuda.Stream) -> None:
        compute_stream = torch.cuda.current_stream()
        copy_stream.wait_stream(compute_stream)

        def _async_d2h(t: torch.Tensor) -> torch.Tensor:
            t.record_stream(copy_stream)
            dst = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            dst.copy_(t, non_blocking=True)
            return dst

        with torch.cuda.stream(copy_stream):
            self.straggler_metrics.map_device_tensors(_async_d2h)
            self.copy_done.record(copy_stream)


def _setup():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        backend = os.environ.get("STRAGGLER_DIST_BACKEND", "cpu:gloo")
        dist.init_process_group(backend=backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _print_scheduler_decision(tag: str, sched_in: SchedulerStragglerInput, total_dp_tokens: int):
    dp_budget = sched_in.allocate_dp_tokens(total_dp_tokens, min_tokens=32)
    eplb_w = sched_in.eplb_capacity_weights()
    kinds_str = [
        [k.name for k in type(rk) if k.value and k in rk] for rk in sched_in.rank_kinds
    ]
    print(f"\n[{tag}] pass={sched_in.forward_pass_id} stragglers={list(sched_in.straggler_ranks)}")
    print(f"  rank_weights : {[round(w, 3) for w in sched_in.rank_weights]}")
    print(f"  dp_tokens    : {list(dp_budget)} (sum={sum(dp_budget)})")
    print(f"  eplb_weights : {eplb_w}")
    for r in range(sched_in.world_size):
        print(
            f"  r{r}: clk={sched_in.rank_eff_clock_mhz[r]:6.1f}MHz "
            f"(minXCD={sched_in.rank_min_xcd_clock_mhz[r]:6.1f}) "
            f"comp={sched_in.rank_compute_us[r]:7.1f}us "
            f"rows={sched_in.rank_num_valid[r]:7.0f} "
            f"arr={sched_in.rank_arrival_wait_us[r]:7.1f}us "
            f"kinds={kinds_str[r]}"
        )


def main():
    rank, world, uid = _setup()
    experts, topk, hidden, inter = 64, 6, 5120, 2304
    epr = experts // world
    tokens = 1024
    num_layers = 4
    m_max = 2048

    g = torch.Generator(device="cuda").manual_seed(100 + rank)
    w1, s1 = _mx_fp4_random(epr * 2 * inter, hidden, g)
    w2, s2 = _mx_fp4_random(epr * hidden, inter, g)
    packed = preshuffle_weights(
        w1.view(epr, 2 * inter, hidden // 2),
        s1,
        w2.view(epr, hidden, inter // 2),
        s2,
    )

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda", generator=g) * 0.1
    wts = torch.full((tokens, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
    ids_uniform = torch.randint(0, experts, (tokens, topk), dtype=torch.int32, device="cuda", generator=g)
    ids_hot_r0 = torch.randint(0, epr, (tokens, topk), dtype=torch.int32, device="cuda", generator=g)

    vmm = MegaMoeOp.vmm_bytes_for(world, experts=experts, topk=topk, hidden=hidden, m_max=m_max)
    copy_stream = torch.cuda.Stream(priority=0)

    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        with MegaMoeOp(
            comm,
            experts=experts,
            topk=topk,
            hidden=hidden,
            inter=inter,
            m_max=m_max,
            expert_weights=packed,
            swiglu_limit=10.0,
            telemetry=True,
            telemetry_ring=64,
        ) as op:
            op.warmup()

            # SGLang EPLB-style GPU buffer recorder (window of 4 passes on GPU, 100% NCCL GPU gather)
            recorder = GpuStragglerRecorder(
                rank=rank,
                world_size=world,
                num_layers=num_layers,
                buffer_size=4,
            )
            recorder.bind_op(op)

            def run_scenario(tag: str, ids: torch.Tensor, *, sleep_rank: int = -1, passes: int = 4):
                recorder.reset()
                last_sched_in = None
                for step in range(passes):
                    # 1. ModelRunner forward pass (pure GPU, zero host sync)
                    with recorder.with_forward_pass(step) as outputs:
                        for _ in range(num_layers):
                            if rank == sleep_rank:
                                torch.cuda._sleep(6_000_000)  # ~3 ms arrival skew
                            op(x, wts, ids)

                    # 2. GenerationBatchResult.copy_to_cpu() (async pinned D2H)
                    res = MockGenerationBatchResult(
                        straggler_metrics=outputs["straggler_metrics"],
                        copy_done=torch.cuda.Event(),
                    )
                    res.copy_to_cpu(copy_stream)

                    # 3. Scheduler consumes input after existing copy_done event
                    res.copy_done.synchronize()
                    last_sched_in = res.straggler_metrics.to_scheduler_input()

                if rank == 0 and last_sched_in is not None:
                    _print_scheduler_decision(tag, last_sched_in, total_dp_tokens=world * tokens)

            run_scenario("1. Balanced Baseline", ids_uniform)
            run_scenario("2. Rank 1 Arrival Skew", ids_uniform, sleep_rank=1)
            run_scenario("3. Rank 0 Routing Hot-Spot", ids_hot_r0)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
