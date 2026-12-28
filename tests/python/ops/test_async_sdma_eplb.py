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
"""8-GPU torchrun test & benchmark for asynchronous GPU-initiated SDMA hot-expert migration.

Run:
    MORI_ENABLE_SDMA=1 torchrun --nproc_per_node=8 tests/python/ops/test_async_sdma_eplb.py
    MORI_ENABLE_SDMA=1 torchrun --nproc_per_node=8 tests/python/ops/test_async_sdma_eplb.py --small
"""


import argparse
import functools
import os

os.environ.setdefault("MORI_ENABLE_SDMA", "1")

import torch
import torch.distributed as dist

from mori.cco import (
    CCODevCommRequirements,
    Communicator,
    GDA_CONNECTION_NONE,
    UniqueId,
)
from mori.ops.mega_moe import AsyncExpertMigrator
from mori.ops.mega_moe.async_eplb import (
    MIG_COPYING,
    MIG_F_DST_RANK,
    MIG_F_HOT_LOGICAL,
    MIG_F_SRC_RANK,
    MIG_F_SRC_SLOT,
    MIG_F_COPY_ACTIVE,
    MIG_F_STATE,
    MIG_F_WG_DONE,
    MIG_F_VICTIM_LOGICAL,
    MIG_F_COOLDOWN_UNTIL,
    MIG_F_SKEW_STREAK,
    MIG_F_VICTIM_SLOT,
    MIG_IDLE,
    MIG_QUIESCED,
)
from mori.ops.mega_moe.route_state import (
    fast_eplb_route,
    make_route_state,
    route_state_ema,
    route_state_lut,
)
from mori.tensor_utils import from_gpu_ptr


# ---------------------------------------------------------------------------
# Helpers: GPU busy-wait bubble & q=0,1 isolation probe (FlyDSL)
# ---------------------------------------------------------------------------


@functools.cache
def _build_busy_wait_kernel():
    """Spin on AMD 100 MHz ``s_memrealtime`` for ``ticks`` (~10 ns/tick). Graph-safe."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from mori.ops.mega_moe._vendor import comm_ops

    @flyc.kernel(name="async_eplb_busy_wait", known_block_size=[64, 1, 1])
    def _spin(ticks: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            t0 = comm_ops.memrealtime()
            while (comm_ops.memrealtime() - t0) < ticks:
                fx.rocdl.s_sleep(2)

    @flyc.jit
    def launch(ticks: fx.Int64, stream: fx.Stream):
        _spin(ticks).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def gpu_busy_wait_us(us: float, stream: torch.cuda.Stream | None = None) -> None:
    import flydsl.expr as fx
    from mori.ops.mega_moe._vendor.tensor_shim import _run_compiled

    st = torch.cuda.current_stream() if stream is None else stream
    # s_memrealtime ticks at 100 MHz on gfx950 (100 ticks per microsecond).
    ticks = max(1, int(round(us * 100.0)))
    _run_compiled(_build_busy_wait_kernel(), fx.Int64(ticks), fx.Stream(st.cuda_stream))


@functools.cache
def _build_q01_probe_kernel(rank: int, world_size: int):
    """Exercise SDMA queues q=0 and q=1 to verify isolation from migrator's q=2."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import mori.cco.device.flydsl as cco

    @flyc.kernel(name=f"async_eplb_q01_probe_r{rank}_w{world_size}", known_block_size=[64, 1, 1])
    def _probe(dev_comm: fx.Int64, win: fx.Int64, src_off: fx.Int64, dst_off: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            sdma = cco.DevComm(dev_comm).sdma()
            peer = fx.Int32((rank + 1) % world_size)
            sdma.put(
                peer,
                win,
                dst_off,
                win,
                src_off,
                fx.Int64(256),
                fx.Int32(0),
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
            )
            sdma.put(
                peer,
                win,
                dst_off + fx.Int64(256),
                win,
                src_off + fx.Int64(256),
                fx.Int64(256),
                fx.Int32(1),
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
            )
            sdma.quiet_queue(peer, fx.Int32(0))
            sdma.quiet_queue(peer, fx.Int32(1))

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        src_off: fx.Int64,
        dst_off: fx.Int64,
        stream: fx.Stream,
    ):
        _probe(dev_comm, win, src_off, dst_off).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


# ---------------------------------------------------------------------------
# Helpers: deterministic MXFP4 weights & placement tables
# ---------------------------------------------------------------------------


def make_expert_pattern(
    rank: int,
    slot: int,
    region_id: int,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Deterministic non-repeating uint8 byte pattern uniquely identifying (rank, slot, region)."""
    numel = 1
    for d in shape:
        numel *= d
    idx = torch.arange(numel, dtype=torch.int64, device=device)
    seed = (rank * 37 + slot * 17 + region_id * 53 + 11) & 0xFF
    vals = ((idx * 131 + (idx >> 8) * 19 + seed) & 0xFF).to(torch.uint8)
    return vals.view(shape)


def make_layer_weights(
    rank: int,
    epr: int,
    hidden: int,
    inter: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create contiguous MXFP4 weight tensors (w1, w1_scale, w2, w2_scale) for one rank."""
    shapes = (
        (2 * inter, hidden // 2),
        (2 * inter, hidden // 32),
        (hidden, inter // 2),
        (hidden, inter // 32),
    )
    tensors = []
    for region_id, sh in enumerate(shapes):
        t = torch.empty((epr, *sh), dtype=torch.uint8, device=device)
        for s in range(epr):
            t[s].copy_(make_expert_pattern(rank, s, region_id, sh, device))
        tensors.append(t.contiguous())
    return tensors[0], tensors[1], tensors[2], tensors[3]


def make_initial_placement(
    e_log: int,
    world_size: int,
    epr: int,
    max_rep: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic placement: all logical experts get 1 primary replica; extra slots become
    2nd replicas on a distinct rank from the primary replica."""
    total_phy = world_size * epr
    assert total_phy > e_log, "Need at least 1 redundant physical slot for EPLB migration"
    log2phy = torch.full((e_log, max_rep), -1, dtype=torch.int32)
    replica_count = torch.zeros(e_log, dtype=torch.int32)

    # Assign primary replicas round-robin by rank so every rank owns a balanced share.
    next_slot = [0] * world_size
    for e in range(e_log):
        r = e % world_size
        pid = r * epr + next_slot[r]
        next_slot[r] += 1
        log2phy[e, 0] = pid
        replica_count[e] = 1

    # Collect leftover physical slots as redundant replicas on a distinct rank.
    extra_pids: list[int] = []
    for r in range(world_size):
        while next_slot[r] < epr:
            extra_pids.append(r * epr + next_slot[r])
            next_slot[r] += 1

    cand_e = 0
    for pid in extra_pids:
        dst_r = pid // epr
        # Find a logical expert with rc == 1 whose primary replica is not on dst_r.
        while True:
            assert cand_e < e_log, "Ran out of logical experts for redundant placement"
            if int(replica_count[cand_e]) == 1 and (int(log2phy[cand_e, 0]) // epr) != dst_r:
                break
            cand_e += 1
        log2phy[cand_e, 1] = pid
        replica_count[cand_e] = 2
        cand_e += 1

    return log2phy.to(device=device), replica_count.to(device=device)


def init_dist_and_cco(backend: str) -> tuple[int, int, torch.device, Communicator]:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # Materialize HIP context before CCO init.
    _ = torch.empty(1, device=device)

    dist.init_process_group(backend=backend)
    uid_box = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid_box, src=0)
    uid = UniqueId.from_bytes(uid_box[0])
    comm = Communicator.init(world_size, rank, uid, per_rank_vmm=512 << 20)
    return rank, world_size, device, comm


def all_ranks_equal(t: torch.Tensor, world_size: int) -> bool:
    gathered = [None] * world_size
    dist.all_gather_object(gathered, t.detach().cpu().tolist())
    return all(g == gathered[0] for g in gathered[1:])


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


def run_test_1_bit_exactness(
    migrator: AsyncExpertMigrator,
    comm: Communicator,
    rank: int,
    world_size: int,
    epr: int,
    e_log: int,
    max_rep: int,
    hidden: int,
    inter: int,
    device: torch.device,
) -> None:
    """Test 1: Bit-exactness of all 4 tensors + untouched non-victim slots across 2 slots."""
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    rs = make_route_state(log2phy, rc, world_size=world_size)
    w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
    migrator.register_layer(0, w1, w1s, w2, w2s)

    orig = tuple(t.clone() for t in (w1, w1s, w2, w2s))
    shapes = (
        (2 * inter, hidden // 2),
        (2 * inter, hidden // 32),
        (hidden, inter // 2),
        (hidden, inter // 32),
    )

    # Pick a single-replica hot expert and a 2-replica victim on a distinct rank.
    l2p_cpu = log2phy.cpu()
    rc_cpu = rc.cpu()
    hot_e = int(torch.nonzero(rc_cpu == 1, as_tuple=False)[0].item())
    src_pid = int(l2p_cpu[hot_e, 0].item())
    src_rank, src_slot = src_pid // epr, src_pid % epr

    vic_candidates = torch.nonzero(rc_cpu >= 2, as_tuple=False).reshape(-1).tolist()
    vic_e, dst_rank, vic_slot = -1, -1, -1
    for ve in vic_candidates:
        for r_idx in range(int(rc_cpu[ve].item())):
            p = int(l2p_cpu[ve, r_idx].item())
            if (p // epr) != src_rank:
                vic_e, dst_rank, vic_slot = int(ve), p // epr, p % epr
                break
        if vic_e >= 0:
            break
    assert vic_e >= 0, "Failed to find valid victim slot for Test 1"

    migrator.quiesce_slot(
        rs,
        layer_id=0,
        hot_logical=hot_e,
        victim_logical=vic_e,
        src_rank=src_rank,
        src_slot=src_slot,
        dst_rank=dst_rank,
        victim_slot=vic_slot,
        commit_step=0,
    )
    migrator.submit_async(layer_id=0)
    gpu_busy_wait_us(500.0)
    migrator.commit_async(rs, layer_id=0, force=True)
    torch.cuda.synchronize()
    comm.barrier()

    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
    for region_id, (cur_t, orig_t, sh) in enumerate(zip((w1, w1s, w2, w2s), orig, shapes)):
        if rank == dst_rank:
            expected = make_expert_pattern(src_rank, src_slot, region_id, sh, device)
            assert torch.equal(cur_t[vic_slot], expected), (
                f"Test 1 mismatch on dst_rank={dst_rank} region={region_id} slot={vic_slot}"
            )
            for s in range(epr):
                if s != vic_slot:
                    assert torch.equal(cur_t[s], orig_t[s]), (
                        f"Test 1 corrupted non-victim slot {s} on dst_rank={dst_rank} region={region_id}"
                    )
        else:
            assert torch.equal(cur_t, orig_t), (
                f"Test 1 unexpectedly modified weights on non-dst rank={rank} region={region_id}"
            )

    # Second migration (exercises double-buffered staging_slot=1 and a different (src, dst) pair).
    hot_e2 = int(torch.nonzero(rc_cpu == 1, as_tuple=False)[1].item())
    src_pid2 = int(l2p_cpu[hot_e2, 0].item())
    src_rank2, src_slot2 = src_pid2 // epr, src_pid2 % epr
    vic_e2, dst_rank2, vic_slot2 = -1, -1, -1
    for ve in vic_candidates:
        if int(ve) == vic_e:
            continue
        for r_idx in range(int(rc_cpu[ve].item())):
            p = int(l2p_cpu[ve, r_idx].item())
            if (p // epr) != src_rank2:
                vic_e2, dst_rank2, vic_slot2 = int(ve), p // epr, p % epr
                break
        if vic_e2 >= 0:
            break
    assert vic_e2 >= 0

    migrator.quiesce_slot(
        rs,
        layer_id=0,
        hot_logical=hot_e2,
        victim_logical=vic_e2,
        src_rank=src_rank2,
        src_slot=src_slot2,
        dst_rank=dst_rank2,
        victim_slot=vic_slot2,
        commit_step=0,
    )
    migrator.submit_async(layer_id=0)
    migrator.commit_async(rs, layer_id=0, force=True)
    torch.cuda.synchronize()
    comm.barrier()

    if rank == dst_rank2:
        for region_id, (cur_t, sh) in enumerate(zip((w1, w1s, w2, w2s), shapes)):
            expected = make_expert_pattern(src_rank2, src_slot2, region_id, sh, device)
            assert torch.equal(cur_t[vic_slot2], expected), (
                f"Test 1 (2nd mig, slot=1) mismatch on dst_rank={dst_rank2} region={region_id}"
            )
    if rank == 0:
        print(
            f"[PASS] Test 1: Bit-exactness & non-victim preservation "
            f"(mig1: r{src_rank}:s{src_slot}->r{dst_rank}:s{vic_slot}, "
            f"mig2: r{src_rank2}:s{src_slot2}->r{dst_rank2}:s{vic_slot2})",
            flush=True,
        )


def run_test_2_election_consensus(
    migrator: AsyncExpertMigrator,
    comm: Communicator,
    rank: int,
    world_size: int,
    epr: int,
    e_log: int,
    max_rep: int,
    hidden: int,
    inter: int,
    device: torch.device,
) -> None:
    """Test 2: Deterministic 8-rank consensus in elect_and_quiesce + LUT/routing invariants."""
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    rs = make_route_state(log2phy, rc, world_size=world_size)
    w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
    migrator.register_layer(0, w1, w1s, w2, w2s)

    l2p_cpu = log2phy.cpu()
    rc_cpu = rc.cpu()
    hot_e = int(torch.nonzero(rc_cpu == 1, as_tuple=False)[0].item())
    hot_rank = int(l2p_cpu[hot_e, 0].item()) // epr

    cold_e = -1
    for ve in torch.nonzero(rc_cpu >= 2, as_tuple=False).reshape(-1).tolist():
        pids = [int(l2p_cpu[ve, r].item()) for r in range(int(rc_cpu[ve].item()))]
        if any((p // epr) != hot_rank for p in pids):
            cold_e = int(ve)
            break
    assert cold_e >= 0

    ema = route_state_ema(rs)
    # Gate 4a (low volume): total_ema below min_total_ema must NOT trigger.
    ema.fill_(1)
    ema[hot_e] = 100
    ema[cold_e] = 1
    rs[7] = 12  # aligned to default update_mask=3 (12 & 3 == 0)
    migrator.elect_and_quiesce(
        rs, layer_id=0, min_ratio_num=5, min_ratio_den=4, commit_delay=2,
        skew_num=5, skew_den=4, min_skew_streak=3, min_total_ema=4096, cooldown_steps=64,
    )
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
    assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == 0

    # Gate 1 (sustained skew streak): 2 skewed steps (<3) must NOT trigger; balanced step resets streak to 0.
    ema.fill_(1000)
    ema[hot_e] = 80000  # forces hottest_rank > 1.25x mean_rank_load
    ema[cold_e] = 100
    for expected_streak in (1, 2):
        migrator.elect_and_quiesce(
            rs, layer_id=0, min_ratio_num=5, min_ratio_den=4, commit_delay=2,
            skew_num=5, skew_den=4, min_skew_streak=3, min_total_ema=4096, cooldown_steps=64,
        )
        torch.cuda.synchronize()
        assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
        assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == expected_streak

    ema.fill_(1000)  # balanced step must reset streak to 0
    migrator.elect_and_quiesce(
        rs, layer_id=0, min_ratio_num=5, min_ratio_den=4, commit_delay=2,
        skew_num=5, skew_den=4, min_skew_streak=3, min_total_ema=4096, cooldown_steps=64,
    )
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == 0

    # elect_interval gating: step_cnt=12 is not divisible by 8 -> skips scan but still records telemetry.
    ema.fill_(1000)
    ema[hot_e] = 80000
    ema[cold_e] = 100
    calls_before = int(migrator.snapshot_telemetry()["elect_calls"])
    migrator.elect_and_quiesce(
        rs, layer_id=0, min_ratio_num=5, min_ratio_den=4, commit_delay=2,
        skew_num=5, skew_den=4, min_skew_streak=3, min_total_ema=4096,
        cooldown_steps=64, elect_interval=8,
    )
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
    assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == 0
    assert int(migrator.snapshot_telemetry()["elect_calls"]) == calls_before + 1

    # Sustain severe skew for 3 consecutive steps -> triggers deterministically on all 8 ranks.
    for _ in range(3):
        migrator.elect_and_quiesce(
            rs, layer_id=0, min_ratio_num=5, min_ratio_den=4, commit_delay=2,
            skew_num=5, skew_den=4, min_skew_streak=3, min_total_ema=4096, cooldown_steps=64,
        )
    torch.cuda.synchronize()
    comm.barrier()

    assert all_ranks_equal(migrator.mig_state, world_size), "Test 2: mig_state diverged across ranks"
    assert all_ranks_equal(rs, world_size), "Test 2: route_state diverged after elect_and_quiesce"

    ms = migrator.mig_state.cpu().tolist()
    assert ms[MIG_F_STATE] == MIG_QUIESCED, f"Expected QUIESCED, got {ms[MIG_F_STATE]}"
    assert ms[MIG_F_SKEW_STREAK] == 0 and ms[MIG_F_COOLDOWN_UNTIL] == 12 + 64
    assert ms[MIG_F_HOT_LOGICAL] == hot_e, f"Expected hot={hot_e}, got {ms[MIG_F_HOT_LOGICAL]}"
    assert ms[MIG_F_VICTIM_LOGICAL] == cold_e, f"Expected cold={cold_e}, got {ms[MIG_F_VICTIM_LOGICAL]}"
    assert ms[MIG_F_SRC_RANK] != ms[MIG_F_DST_RANK]

    dst_rank = ms[MIG_F_DST_RANK]
    vic_slot = ms[MIG_F_VICTIM_SLOT]
    src_rank = ms[MIG_F_SRC_RANK]
    src_slot = ms[MIG_F_SRC_SLOT]
    victim_pid = dst_rank * epr + vic_slot

    # Verify victim_pid receives ZERO routes during QUIESCED.
    lut_q = route_state_lut(rs)
    assert int((lut_q == victim_pid).sum().item()) == 0, "victim_pid still in LUT during QUIESCED"
    probe_ids = torch.arange(e_log, dtype=torch.int32, device=device).repeat(8, 1)
    routed_q = fast_eplb_route(probe_ids, rs, rank=rank)
    assert int((routed_q == victim_pid).sum().item()) == 0, "victim_pid routed during QUIESCED"

    # Submit async and verify commit_async is gated by commit_step (=12) when force=False.
    migrator.submit_async(layer_id=0)
    migrator.commit_async(rs, layer_id=0, force=False)  # step_cnt=10 < 12 -> must stay COPYING
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_COPYING
    assert int((route_state_lut(rs) == victim_pid).sum().item()) == 0

    # Advance step_cnt to commit_step=14 (step 12 + commit_delay=2) and commit.
    rs[7] = 14
    migrator.commit_async(rs, layer_id=0, force=False)
    torch.cuda.synchronize()
    comm.barrier()

    assert all_ranks_equal(migrator.mig_state, world_size), "Test 2: mig_state diverged after commit"
    assert all_ranks_equal(rs, world_size), "Test 2: route_state diverged after commit"
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE

    # Verify hot_e now routes to victim_pid.
    lut_after = route_state_lut(rs)
    assert int((lut_after[hot_e] == victim_pid).sum().item()) > 0, (
        "hot_logical LUT missing victim_pid after commit"
    )
    hot_probe = torch.full((64, 1), hot_e, dtype=torch.int32, device=device)
    hot_routed = fast_eplb_route(hot_probe, rs, rank=rank)
    assert int((hot_routed == victim_pid).sum().item()) > 0, (
        "fast_eplb_route did not route hot_logical to victim_pid after commit"
    )

    if rank == dst_rank:
        shapes = (
            (2 * inter, hidden // 2),
            (2 * inter, hidden // 32),
            (hidden, inter // 2),
            (hidden, inter // 32),
        )
        for region_id, (cur_t, sh) in enumerate(zip((w1, w1s, w2, w2s), shapes)):
            expected = make_expert_pattern(src_rank, src_slot, region_id, sh, device)
            assert torch.equal(cur_t[vic_slot], expected)

    # Deterministic tie-breaking across all 8 ranks: smaller logical e must win ties for both hot_e and vic_e.
    rs_tie = make_route_state(log2phy, rc, world_size=world_size)
    hot_cands = [
        int(e) for e in torch.nonzero(rc_cpu == 1, as_tuple=False).reshape(-1).tolist()
        if (int(l2p_cpu[int(e), 0].item()) // epr) == hot_rank
    ]
    cold_cands = []
    for ve in torch.nonzero(rc_cpu >= 2, as_tuple=False).reshape(-1).tolist():
        pids = [int(l2p_cpu[ve, r].item()) for r in range(int(rc_cpu[ve].item()))]
        if any((p // epr) != hot_rank for p in pids):
            cold_cands.append(int(ve))
    assert len(hot_cands) >= 2 and len(cold_cands) >= 2
    ema_tie = route_state_ema(rs_tie)
    ema_tie.fill_(1000)
    ema_tie[hot_cands[0]] = 80000
    ema_tie[hot_cands[1]] = 80000
    ema_tie[cold_cands[0]] = 50 * int(rc_cpu[cold_cands[0]].item())
    ema_tie[cold_cands[1]] = 50 * int(rc_cpu[cold_cands[1]].item())
    rs_tie[7] = 128  # past cooldown_until (76) and aligned to update_mask=3
    migrator.elect_and_quiesce(
        rs_tie, layer_id=0, min_ratio_num=5, min_ratio_den=4, commit_delay=2,
        skew_num=5, skew_den=4, min_skew_streak=1, min_total_ema=4096, cooldown_steps=0,
    )
    torch.cuda.synchronize()
    comm.barrier()
    assert all_ranks_equal(migrator.mig_state, world_size), "Test 2 tie: mig_state diverged"
    assert all_ranks_equal(rs_tie, world_size), "Test 2 tie: route_state diverged"
    ms_tie = migrator.mig_state.cpu().tolist()
    assert ms_tie[MIG_F_STATE] == MIG_QUIESCED
    assert ms_tie[MIG_F_HOT_LOGICAL] == hot_cands[0], (
        f"Tie-break hot_e expected {hot_cands[0]}, got {ms_tie[MIG_F_HOT_LOGICAL]}"
    )
    assert ms_tie[MIG_F_VICTIM_LOGICAL] == cold_cands[0], (
        f"Tie-break vic_e expected {cold_cands[0]}, got {ms_tie[MIG_F_VICTIM_LOGICAL]}"
    )
    migrator.submit_async(layer_id=0)
    migrator.commit_async(rs_tie, layer_id=0, force=True)
    torch.cuda.synchronize()
    comm.barrier()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE

    if rank == 0:
        print(
            f"[PASS] Test 2: 8-rank consensus, elect_interval & tie-break invariants "
            f"(hot={hot_e} -> victim_pid={victim_pid} from cold={cold_e}; "
            f"tie hot={hot_cands[0]}, vic={cold_cands[0]})",
            flush=True,
        )


def run_test_3_queue_isolation(
    migrator: AsyncExpertMigrator,
    comm: Communicator,
    rank: int,
    world_size: int,
    epr: int,
    e_log: int,
    max_rep: int,
    hidden: int,
    inter: int,
    device: torch.device,
) -> None:
    """Test 3: Verify migrator's q=2 runs cleanly alongside q=0,1 traffic without hanging."""
    import flydsl.expr as fx
    from mori.ops.mega_moe._vendor.tensor_shim import _run_compiled

    reqs = CCODevCommRequirements()
    reqs.gda_connection_type = GDA_CONNECTION_NONE
    reqs.gda_signal_count = 0
    reqs.gda_counter_count = 0
    reqs.sdma_queue_count = 2
    other_dc = comm.create_dev_comm(reqs)
    scratch_mem = comm.alloc_mem(4096)
    scratch_win = comm.register_window(scratch_mem.ptr, scratch_mem.size)
    try:
        assert getattr(migrator.weight_dev_comm, "sdma_num_queue", 3) >= 3
        assert getattr(other_dc, "sdma_num_queue", 3) >= 3

        buf = from_gpu_ptr(scratch_mem.ptr, (4096,), torch.uint8)
        buf.zero_()
        buf[0:256].fill_((rank + 11) & 0xFF)
        buf[256:512].fill_((rank + 77) & 0xFF)
        torch.cuda.synchronize()
        comm.barrier()

        log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
        rs = make_route_state(log2phy, rc, world_size=world_size)
        w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
        migrator.register_layer(0, w1, w1s, w2, w2s)

        l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
        hot_e = int(torch.nonzero(rc_cpu == 1, as_tuple=False)[0].item())
        src_pid = int(l2p_cpu[hot_e, 0].item())
        src_rank, src_slot = src_pid // epr, src_pid % epr
        vic_e, dst_rank, vic_slot = -1, -1, -1
        for ve in torch.nonzero(rc_cpu >= 2, as_tuple=False).reshape(-1).tolist():
            for r_idx in range(int(rc_cpu[ve].item())):
                p = int(l2p_cpu[ve, r_idx].item())
                if (p // epr) != src_rank:
                    vic_e, dst_rank, vic_slot = int(ve), p // epr, p % epr
                    break
            if vic_e >= 0:
                break

        # Launch migration on q=2, then immediately run q=0 and q=1 traffic concurrently.
        migrator.quiesce_slot(
            rs,
            layer_id=0,
            hot_logical=hot_e,
            victim_logical=vic_e,
            src_rank=src_rank,
            src_slot=src_slot,
            dst_rank=dst_rank,
            victim_slot=vic_slot,
            commit_step=0,
        )
        migrator.submit_async(layer_id=0)

        st = torch.cuda.current_stream(device)
        probe_exe = _build_q01_probe_kernel(rank, world_size)
        for _ in range(4):
            _run_compiled(
                probe_exe,
                fx.Int64(other_dc.ptr),
                fx.Int64(scratch_win.handle),
                fx.Int64(0),
                fx.Int64(1024),
                fx.Stream(st.cuda_stream),
            )

        migrator.commit_async(rs, layer_id=0, force=True)
        torch.cuda.synchronize()
        comm.barrier()

        prev_rank = (rank - 1 + world_size) % world_size
        assert bool((buf[1024:1280] == ((prev_rank + 11) & 0xFF)).all()), "q=0 data mismatch"
        assert bool((buf[1280:1536] == ((prev_rank + 77) & 0xFF)).all()), "q=1 data mismatch"
        if rank == dst_rank:
            exp_w1 = make_expert_pattern(src_rank, src_slot, 0, (2 * inter, hidden // 2), device)
            assert torch.equal(w1[vic_slot], exp_w1), "q=2 weight mismatch during q=0,1 traffic"
        if rank == 0:
            print(
                f"[PASS] Test 3: Queue isolation (q=2 alongside q=0,1, "
                f"sdma_num_queue={getattr(migrator.weight_dev_comm, 'sdma_num_queue', 3)})",
                flush=True,
            )
    finally:
        scratch_win.close()
        scratch_mem.close()
        other_dc.close()


def run_test_4_timing_and_cudagraph(
    migrator: AsyncExpertMigrator,
    comm: Communicator,
    rank: int,
    world_size: int,
    epr: int,
    e_log: int,
    max_rep: int,
    hidden: int,
    inter: int,
    device: torch.device,
    iters: int = 10,
) -> None:
    """Test 4: Async overlap latency breakdown + CUDA Graph capture & multi-replay test."""
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    rs_template = make_route_state(log2phy, rc, world_size=world_size)
    rs = rs_template.clone()
    w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
    migrator.register_layer(0, w1, w1s, w2, w2s)

    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    hot_e = int(torch.nonzero(rc_cpu == 1, as_tuple=False)[0].item())
    src_pid = int(l2p_cpu[hot_e, 0].item())
    src_rank, src_slot = src_pid // epr, src_pid % epr
    vic_e, dst_rank, vic_slot = -1, -1, -1
    for ve in torch.nonzero(rc_cpu >= 2, as_tuple=False).reshape(-1).tolist():
        for r_idx in range(int(rc_cpu[ve].item())):
            p = int(l2p_cpu[ve, r_idx].item())
            if (p // epr) != src_rank:
                vic_e, dst_rank, vic_slot = int(ve), p // epr, p % epr
                break
        if vic_e >= 0:
            break

    migrator.warmup(rs)
    gpu_busy_wait_us(10.0)
    torch.cuda.synchronize()
    comm.barrier()

    def _reset_rs() -> None:
        rs.copy_(rs_template)

    # 4a. Measure raw unhidden (submit_async + immediate commit_async) latency & GB/s.
    raw_us_list: list[float] = []
    for i in range(iters + 2):
        _reset_rs()
        migrator.quiesce_slot(
            rs,
            layer_id=0,
            hot_logical=hot_e,
            victim_logical=vic_e,
            src_rank=src_rank,
            src_slot=src_slot,
            dst_rank=dst_rank,
            victim_slot=vic_slot,
            commit_step=0,
        )
        torch.cuda.synchronize()
        comm.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        migrator.submit_async(layer_id=0)
        migrator.commit_async(rs, layer_id=0, force=True)
        e1.record()
        torch.cuda.synchronize()
        if i >= 2:
            raw_us_list.append(e0.elapsed_time(e1) * 1000.0)

    # 4b. Measure exposed submit_async latency and exposed commit_async after 2 ms bubble.
    submit_us_list: list[float] = []
    commit_after_bubble_us_list: list[float] = []
    for i in range(iters + 2):
        _reset_rs()
        migrator.quiesce_slot(
            rs,
            layer_id=0,
            hot_logical=hot_e,
            victim_logical=vic_e,
            src_rank=src_rank,
            src_slot=src_slot,
            dst_rank=dst_rank,
            victim_slot=vic_slot,
            commit_step=0,
        )
        torch.cuda.synchronize()
        comm.barrier()

        s0 = torch.cuda.Event(enable_timing=True)
        s1 = torch.cuda.Event(enable_timing=True)
        c0 = torch.cuda.Event(enable_timing=True)
        c1 = torch.cuda.Event(enable_timing=True)

        s0.record()
        migrator.submit_async(layer_id=0)
        s1.record()
        gpu_busy_wait_us(2000.0)  # 2 ms compute bubble hiding the SDMA weight transfer
        c0.record()
        migrator.commit_async(rs, layer_id=0, force=True)
        c1.record()
        torch.cuda.synchronize()
        if i >= 2:
            submit_us_list.append(s0.elapsed_time(s1) * 1000.0)
            commit_after_bubble_us_list.append(c0.elapsed_time(c1) * 1000.0)

    # Gather timings from dst_rank (which does wait_signal + 17.93 MiB HBM3E copy) and src_rank.
    total_bytes = sum(migrator.expert_byte_sizes)
    stats_local = {
        "rank": rank,
        "raw_us": sorted(raw_us_list)[len(raw_us_list) // 2],
        "submit_us": sorted(submit_us_list)[len(submit_us_list) // 2],
        "commit_us": sorted(commit_after_bubble_us_list)[len(commit_after_bubble_us_list) // 2],
    }
    all_stats = [None] * world_size
    dist.all_gather_object(all_stats, stats_local)
    if rank == 0:
        src_st = all_stats[src_rank]
        dst_st = all_stats[dst_rank]
        raw_med = max(src_st["raw_us"], dst_st["raw_us"])
        eff_gbps = (total_bytes / (raw_med * 1e-6)) / 1e9
        print(
            f"[PERF] Expert payload={total_bytes / (1024 * 1024):.2f} MiB "
            f"(staging window={migrator.window_bytes / (1024 * 1024):.2f} MiB/GPU)\n"
            f"       Raw unhidden submit+commit : {raw_med:.1f} us ({eff_gbps:.2f} GB/s)\n"
            f"       Exposed submit_async       : src={src_st['submit_us']:.1f} us, "
            f"dst={dst_st['submit_us']:.1f} us\n"
            f"       Exposed commit_async (+2ms): src={src_st['commit_us']:.1f} us, "
            f"dst={dst_st['commit_us']:.1f} us",
            flush=True,
        )

    # 4c. CUDA Graph capture & multi-replay verification.
    capture_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(capture_stream):
        migrator.warmup(rs, stream=capture_stream)
        gpu_busy_wait_us(10.0, stream=capture_stream)
    capture_stream.synchronize()
    comm.barrier()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=capture_stream):
        rs.copy_(rs_template)
        migrator.quiesce_slot(
            rs,
            layer_id=0,
            hot_logical=hot_e,
            victim_logical=vic_e,
            src_rank=src_rank,
            src_slot=src_slot,
            dst_rank=dst_rank,
            victim_slot=vic_slot,
            commit_step=0,
            stream=capture_stream,
        )
        migrator.submit_async(layer_id=0, stream=capture_stream)
        gpu_busy_wait_us(500.0, stream=capture_stream)
        migrator.commit_async(rs, layer_id=0, force=True, stream=capture_stream)

    shapes = (
        (2 * inter, hidden // 2),
        (2 * inter, hidden // 32),
        (hidden, inter // 2),
        (hidden, inter // 32),
    )
    for rep in range(3):
        if rank == dst_rank:
            for t in (w1, w1s, w2, w2s):
                t[vic_slot].zero_()
        torch.cuda.synchronize()
        comm.barrier()

        g.replay()
        torch.cuda.synchronize()
        comm.barrier()

        assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
        if rank == dst_rank:
            for region_id, (cur_t, sh) in enumerate(zip((w1, w1s, w2, w2s), shapes)):
                expected = make_expert_pattern(src_rank, src_slot, region_id, sh, device)
                assert torch.equal(cur_t[vic_slot], expected), (
                    f"CUDA Graph replay {rep} mismatch on dst_rank={dst_rank} region={region_id}"
                )

    if rank == 0:
        print("[PASS] Test 4: Async overlap timing & CUDA Graph capture/replay (3x)", flush=True)



def run_test_5_fused_single_launch_and_cudagraph(
    comm: Communicator,
    rank: int,
    world_size: int,
    epr: int,
    e_log: int,
    max_rep: int,
    hidden: int,
    inter: int,
    device: torch.device,
) -> None:
    """Test 5: Single-launch fused LPLB + kernel-initiated Async SDMA EPLB (zero host scheduling).

    Verifies:
      5A. Multi-layer (2 layers) single fused kernel (`launch_fused_step`) with ZERO host
          EPLB scheduling calls: real election + quiesce + SDMA submit + multi-WG copy +
          publish all happen autonomously inside the GPU kernel, with bit-exact weights and
          8-rank bit-for-bit consensus.
      5B. Full CUDA Graph capture & replay of the single fused kernel: actual migration
          (elect -> quiesce -> SDMA submit -> parallel 64-WG commit) fires and completes
          100% inside CUDA Graph replay with bit-exact weights and clean handshake reset.
    """
    from mori.ops.mega_moe.small import peer_ptrs

    expert_byte_sizes = (
        (2 * inter) * (hidden // 2),
        (2 * inter) * (hidden // 32),
        hidden * (inter // 2),
        hidden * (inter // 32),
    )
    shapes = (
        (2 * inter, hidden // 2),
        (2 * inter, hidden // 32),
        (hidden, inter // 2),
        (hidden, inter // 32),
    )
    pc_stride = ((epr * 4 + 127) // 128) * 128
    pc_mem = comm.alloc_mem(4 * pc_stride)
    pc_win = comm.register_window(pc_mem.ptr, pc_mem.size)

    try:
        with AsyncExpertMigrator(
            comm,
            world_size=world_size,
            epr=epr,
            num_layers=2,
            expert_byte_sizes=expert_byte_sizes,
            queue_id=2,
            device=device,
            min_ratio_num=5,
            min_ratio_den=4,
            commit_delay=2,
            skew_num=5,
            skew_den=4,
            min_skew_streak=2,
            min_total_ema=256,
            cooldown_steps=64,
            elect_interval=1,
        ) as mig:
            p2p_pc = torch.tensor(
                peer_ptrs(mig.weight_dev_comm, pc_mem.ptr, world_size),
                dtype=torch.int64,
                device=device,
            )
            pc_local = from_gpu_ptr(pc_mem.ptr, (4, pc_stride // 4), torch.int32)
            expected_direct = torch.zeros((1,), dtype=torch.int32, device=device)

            # Build 2 layers with identical initial placement and distinctive byte patterns.
            log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
            rs_list = [
                make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(algo="decode", update_mask=0, ema_shift=0),
                )
                for _ in range(2)
            ]
            weights_list = []
            for lid in range(2):
                w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
                mig.register_layer(lid, w1, w1s, w2, w2s)
                weights_list.append((w1, w1s, w2, w2s))

            # Pick a 1-replica expert on rank 0 as the hot expert; populate phys_cnt ring so
            # rank 0 is strongly skewed while cold ranks have low load.
            l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
            hot_e = -1
            hot_slot = -1
            for e in range(e_log):
                if int(rc_cpu[e].item()) == 1:
                    pid = int(l2p_cpu[e, 0].item())
                    if (pid // epr) == 0:
                        hot_e = e
                        hot_slot = pid % epr
                        break
            assert hot_e >= 0, "no 1-replica expert on rank 0"

            pc_local.zero_()
            pc_local[:, :epr] = 16
            if rank == 0:
                pc_local[:, hot_slot] = 4096

            mig.warmup_fused(
                phys_cnt_stride=pc_stride,
                slot_direct=True,
                p2p_phys_cnt_ptr=p2p_pc.data_ptr(),
                expected_ptr=expected_direct.data_ptr(),
            )
            torch.cuda.synchronize()
            comm.barrier()

            # ---- 5A: Multi-layer eager loop with ZERO host scheduling calls ----
            for _step in range(10):
                for lid in range(2):
                    mig.launch_fused_step(
                        rs_list[lid],
                        layer_id=lid,
                        p2p_phys_cnt_ptr=p2p_pc.data_ptr(),
                        expected_ptr=expected_direct.data_ptr(),
                        phys_cnt_stride=pc_stride,
                        slot_direct=True,
                    )
            torch.cuda.synchronize()
            comm.barrier()

            tel = mig.snapshot_telemetry()
            assert tel["elections_ok"] >= 2, f"expected >=2 autonomous multi-layer elections, got {tel}"
            assert tel["commit_active"] >= 2, f"expected >=2 autonomous commits, got {tel}"
            assert int(mig.mig_state[MIG_F_STATE].item()) == MIG_IDLE
            assert int(mig.mig_state[MIG_F_WG_DONE].item()) == 0
            assert int(mig.mig_state[MIG_F_COPY_ACTIVE].item()) == 0

            # Verify 8-rank bit-for-bit consensus + bit-exact weight copy on BOTH layers.
            for lid in range(2):
                rs_all = [torch.empty_like(rs_list[lid]) for _ in range(world_size)]
                dist.all_gather(rs_all, rs_list[lid])
                for r in range(1, world_size):
                    assert torch.equal(rs_all[0], rs_all[r]), f"5A layer {lid} route_state diverged on rank {r}"

                rc_off = int(rs_list[lid][4].item())
                l2p_off = int(rs_list[lid][3].item())
                m_rep = int(rs_list[lid][1].item())
                new_rc = int(rs_list[lid][rc_off + hot_e].item())
                assert new_rc >= 2, f"5A layer {lid} hot_e={hot_e} was not replicated (rc={new_rc})"
                new_pid = int(rs_list[lid][l2p_off + hot_e * m_rep + 1].item())
                dst_r, dst_s = new_pid // epr, new_pid % epr
                if rank == dst_r:
                    for region_id, (cur_t, sh) in enumerate(zip(weights_list[lid], shapes)):
                        expected = make_expert_pattern(0, hot_slot, region_id, sh, device)
                        assert torch.equal(cur_t[dst_s], expected), (
                            f"5A layer {lid} dst_rank={dst_r} slot={dst_s} region={region_id} weight mismatch"
                        )

            # ---- 5B: Full CUDA Graph capture & replay (migration fires inside graph!) ----
            rs_cg = make_route_state(
                log2phy,
                rc,
                world_size=world_size,
                policy=LplbPolicy(algo="decode", update_mask=0, ema_shift=0),
            )
            w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
            mig.register_layer(0, w1, w1s, w2, w2s)
            mig.mig_state.zero_()
            mig.layer_gate_state.zero_()
            mig.telemetry.zero_()
            torch.cuda.synchronize()
            comm.barrier()

            capture_stream = torch.cuda.Stream(device=device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=capture_stream):
                mig.launch_fused_step(
                    rs_cg,
                    layer_id=0,
                    p2p_phys_cnt_ptr=p2p_pc.data_ptr(),
                    expected_ptr=expected_direct.data_ptr(),
                    phys_cnt_stride=pc_stride,
                    slot_direct=True,
                    stream=capture_stream,
                )

            # Replay 10 steps purely via CUDA Graph — ZERO host logic!
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            comm.barrier()

            tel_cg = mig.snapshot_telemetry()
            assert tel_cg["elections_ok"] >= 1, f"5B CUDA Graph election did not fire: {tel_cg}"
            assert tel_cg["commit_active"] >= 1, f"5B CUDA Graph commit did not fire: {tel_cg}"
            assert int(mig.mig_state[MIG_F_STATE].item()) == MIG_IDLE
            assert int(mig.mig_state[MIG_F_WG_DONE].item()) == 0
            assert int(mig.mig_state[MIG_F_COPY_ACTIVE].item()) == 0

            rs_all = [torch.empty_like(rs_cg) for _ in range(world_size)]
            dist.all_gather(rs_all, rs_cg)
            for r in range(1, world_size):
                assert torch.equal(rs_all[0], rs_all[r]), f"5B CUDA Graph route_state diverged on rank {r}"

            rc_off = int(rs_cg[4].item())
            l2p_off = int(rs_cg[3].item())
            m_rep = int(rs_cg[1].item())
            new_rc = int(rs_cg[rc_off + hot_e].item())
            assert new_rc >= 2, f"5B CUDA Graph hot_e={hot_e} not replicated (rc={new_rc})"
            new_pid = int(rs_cg[l2p_off + hot_e * m_rep + 1].item())
            dst_r, dst_s = new_pid // epr, new_pid % epr
            if rank == dst_r:
                for region_id, (cur_t, sh) in enumerate(zip((w1, w1s, w2, w2s), shapes)):
                    expected = make_expert_pattern(0, hot_slot, region_id, sh, device)
                    assert torch.equal(cur_t[dst_s], expected), (
                        f"5B CUDA Graph dst_rank={dst_r} slot={dst_s} region={region_id} weight mismatch"
                    )

            if rank == 0:
                print(
                    f"[PASS] Test 5: Fused single-launch LPLB+AsyncEPLB (5A multi-layer={int(tel['commit_active'])} commits, "
                    f"5B CUDA-Graph={int(tel_cg['commit_active'])} commit, "
                    f"wait={tel_cg['commit_wait_us_avg']:.2f}us, copy={tel_cg['commit_copy_us_avg']:.2f}us)",
                    flush=True,
                )
    finally:
        pc_win.close()
        pc_mem.close()

def main() -> None:
    parser = argparse.ArgumentParser(description="8-GPU Async SDMA EPLB test & benchmark")
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use small shapes (epr=16, hidden=512, inter=256) for fast sanity testing.",
    )
    parser.add_argument(
        "--backend",
        choices=("gloo", "nccl"),
        default="gloo",
        help="torch.distributed rendezvous backend (default: gloo).",
    )
    parser.add_argument("--iters", type=int, default=10, help="Timed benchmark iterations.")
    args = parser.parse_args()

    if args.small:
        epr, hidden, inter, e_log, max_rep = 16, 512, 256, 96, 4
    else:
        # Exact DeepSeek-V4.1-Flash MXFP4 shapes (17.93 MiB / expert).
        epr, hidden, inter, e_log, max_rep = 52, 5120, 2304, 384, 8

    expert_byte_sizes = (
        (2 * inter) * (hidden // 2),
        (2 * inter) * (hidden // 32),
        hidden * (inter // 2),
        hidden * (inter // 32),
    )

    rank, world_size, device, comm = init_dist_and_cco(args.backend)
    try:
        if rank == 0:
            print(
                f"=== Async SDMA EPLB Test (world={world_size}, epr={epr}, "
                f"hidden={hidden}, inter={inter}, expert={sum(expert_byte_sizes) / (1024**2):.2f} MiB) ===",
                flush=True,
            )
        with AsyncExpertMigrator(
            comm,
            world_size=world_size,
            epr=epr,
            num_layers=1,
            expert_byte_sizes=expert_byte_sizes,
            queue_id=2,
            device=device,
        ) as migrator:
            run_test_1_bit_exactness(
                migrator, comm, rank, world_size, epr, e_log, max_rep, hidden, inter, device
            )
            run_test_2_election_consensus(
                migrator, comm, rank, world_size, epr, e_log, max_rep, hidden, inter, device
            )
            run_test_3_queue_isolation(
                migrator, comm, rank, world_size, epr, e_log, max_rep, hidden, inter, device
            )
            run_test_4_timing_and_cudagraph(
                migrator,
                comm,
                rank,
                world_size,
                epr,
                e_log,
                max_rep,
                hidden,
                inter,
                device,
                iters=args.iters,
            )
        run_test_5_fused_single_launch_and_cudagraph(
            comm, rank, world_size, epr, e_log, max_rep, hidden, inter, device
        )
        comm.barrier()
        if rank == 0:
            print("=== ALL ASYNC SDMA EPLB TESTS PASSED ===", flush=True)
    finally:
        comm.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
