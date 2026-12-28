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
from mori.ops.mega_moe import AsyncExpertMigrator, LplbPolicy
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

    @flyc.kernel(
        name=f"async_eplb_q01_probe_r{rank}_w{world_size}", known_block_size=[64, 1, 1]
    )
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
    assert (
        total_phy > e_log
    ), "Need at least 1 redundant physical slot for EPLB migration"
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
            if (
                int(replica_count[cand_e]) == 1
                and (int(log2phy[cand_e, 0]) // epr) != dst_r
            ):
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
    for region_id, (cur_t, orig_t, sh) in enumerate(
        zip((w1, w1s, w2, w2s), orig, shapes)
    ):
        if rank == dst_rank:
            expected = make_expert_pattern(src_rank, src_slot, region_id, sh, device)
            assert torch.equal(
                cur_t[vic_slot], expected
            ), f"Test 1 mismatch on dst_rank={dst_rank} region={region_id} slot={vic_slot}"
            for s in range(epr):
                if s != vic_slot:
                    assert torch.equal(
                        cur_t[s], orig_t[s]
                    ), f"Test 1 corrupted non-victim slot {s} on dst_rank={dst_rank} region={region_id}"
        else:
            if not torch.equal(cur_t, orig_t):
                diff = cur_t != orig_t
                bad_slots = diff.view(epr, -1).any(dim=1).nonzero().reshape(-1).tolist()
                nb = int(diff.sum().item())
                raise AssertionError(
                    f"Test 1 unexpectedly modified weights on non-dst rank={rank} "
                    f"region={region_id} (diff_bytes={nb}, slots={bad_slots[:8]})"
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
            assert torch.equal(
                cur_t[vic_slot2], expected
            ), f"Test 1 (2nd mig, slot=1) mismatch on dst_rank={dst_rank2} region={region_id}"
    # Standalone direct-IPC remote-reader drain verification:
    # dst_rank delays 500 us and snapshots its old victim slot BEFORE calling submit_async,
    # while src_rank calls submit_async immediately with NO host barrier.
    # The epoch-tagged drain_ack handshake must hold src_rank's direct SDMA write until
    # dst_rank finishes reading its old weights.
    rs3 = make_route_state(log2phy, rc, world_size=world_size)
    old_vic_ref = w1[vic_slot].clone() if rank == dst_rank else None
    read_during_gemm = torch.empty_like(w1[vic_slot]) if rank == dst_rank else None
    migrator.quiesce_slot(
        rs3,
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
    if rank == dst_rank:
        gpu_busy_wait_us(500.0)
        read_during_gemm.copy_(w1[vic_slot])
    migrator.submit_async(layer_id=0)
    gpu_busy_wait_us(500.0)
    migrator.commit_async(rs3, layer_id=0, force=True)
    torch.cuda.synchronize()
    comm.barrier()
    if rank == dst_rank:
        assert torch.equal(
            read_during_gemm, old_vic_ref
        ), "Test 1 drain_ack failed: src_rank overwrote dst_rank slot while dst_rank GEMM was still reading!"

    if rank == 0:
        print(
            f"[PASS] Test 1: Bit-exactness, non-victim preservation & standalone drain_ack "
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
        rs,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=2,
        skew_num=5,
        skew_den=4,
        min_skew_streak=3,
        min_total_ema=4096,
        cooldown_steps=64,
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
            rs,
            layer_id=0,
            min_ratio_num=5,
            min_ratio_den=4,
            commit_delay=2,
            skew_num=5,
            skew_den=4,
            min_skew_streak=3,
            min_total_ema=4096,
            cooldown_steps=64,
        )
        torch.cuda.synchronize()
        assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
        assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == expected_streak

    ema.fill_(1000)  # balanced step must reset streak to 0
    migrator.elect_and_quiesce(
        rs,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=2,
        skew_num=5,
        skew_den=4,
        min_skew_streak=3,
        min_total_ema=4096,
        cooldown_steps=64,
    )
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == 0

    # elect_interval gating: step_cnt=12 is not divisible by 8 -> skips scan but still records telemetry.
    ema.fill_(1000)
    ema[hot_e] = 80000
    ema[cold_e] = 100
    calls_before = int(migrator.snapshot_telemetry()["elect_calls"])
    migrator.elect_and_quiesce(
        rs,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=2,
        skew_num=5,
        skew_den=4,
        min_skew_streak=3,
        min_total_ema=4096,
        cooldown_steps=64,
        elect_interval=8,
    )
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
    assert int(migrator.mig_state[MIG_F_SKEW_STREAK].item()) == 0
    assert int(migrator.snapshot_telemetry()["elect_calls"]) == calls_before + 1

    # Sustain severe skew for 3 consecutive steps -> triggers deterministically on all 8 ranks.
    for _ in range(3):
        migrator.elect_and_quiesce(
            rs,
            layer_id=0,
            min_ratio_num=5,
            min_ratio_den=4,
            commit_delay=2,
            skew_num=5,
            skew_den=4,
            min_skew_streak=3,
            min_total_ema=4096,
            cooldown_steps=64,
        )
    torch.cuda.synchronize()
    comm.barrier()

    assert all_ranks_equal(
        migrator.mig_state, world_size
    ), "Test 2: mig_state diverged across ranks"
    assert all_ranks_equal(
        rs, world_size
    ), "Test 2: route_state diverged after elect_and_quiesce"

    ms = migrator.mig_state.cpu().tolist()
    assert ms[MIG_F_STATE] == MIG_QUIESCED, f"Expected QUIESCED, got {ms[MIG_F_STATE]}"
    assert ms[MIG_F_SKEW_STREAK] == 0 and ms[MIG_F_COOLDOWN_UNTIL] == 12 + 64
    assert (
        ms[MIG_F_HOT_LOGICAL] == hot_e
    ), f"Expected hot={hot_e}, got {ms[MIG_F_HOT_LOGICAL]}"
    assert (
        ms[MIG_F_VICTIM_LOGICAL] == cold_e
    ), f"Expected cold={cold_e}, got {ms[MIG_F_VICTIM_LOGICAL]}"
    assert ms[MIG_F_SRC_RANK] != ms[MIG_F_DST_RANK]

    dst_rank = ms[MIG_F_DST_RANK]
    vic_slot = ms[MIG_F_VICTIM_SLOT]
    src_rank = ms[MIG_F_SRC_RANK]
    src_slot = ms[MIG_F_SRC_SLOT]
    victim_pid = dst_rank * epr + vic_slot

    # Verify victim_pid receives ZERO routes during QUIESCED.
    lut_q = route_state_lut(rs)
    assert (
        int((lut_q == victim_pid).sum().item()) == 0
    ), "victim_pid still in LUT during QUIESCED"
    probe_ids = torch.arange(e_log, dtype=torch.int32, device=device).repeat(8, 1)
    routed_q = fast_eplb_route(probe_ids, rs, rank=rank)
    assert (
        int((routed_q == victim_pid).sum().item()) == 0
    ), "victim_pid routed during QUIESCED"

    # Submit async and verify commit_async is gated by commit_step (=12) when force=False.
    migrator.submit_async(layer_id=0)
    migrator.commit_async(
        rs, layer_id=0, force=False
    )  # step_cnt=10 < 12 -> must stay COPYING
    torch.cuda.synchronize()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_COPYING
    assert int((route_state_lut(rs) == victim_pid).sum().item()) == 0

    # Advance step_cnt to commit_step=14 (step 12 + commit_delay=2) and commit.
    rs[7] = 14
    migrator.commit_async(rs, layer_id=0, force=False)
    torch.cuda.synchronize()
    comm.barrier()

    assert all_ranks_equal(
        migrator.mig_state, world_size
    ), "Test 2: mig_state diverged after commit"
    assert all_ranks_equal(rs, world_size), "Test 2: route_state diverged after commit"
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE

    # Verify hot_e now routes to victim_pid.
    lut_after = route_state_lut(rs)
    assert (
        int((lut_after[hot_e] == victim_pid).sum().item()) > 0
    ), "hot_logical LUT missing victim_pid after commit"
    hot_probe = torch.full((64, 1), hot_e, dtype=torch.int32, device=device)
    hot_routed = fast_eplb_route(hot_probe, rs, rank=rank)
    assert (
        int((hot_routed == victim_pid).sum().item()) > 0
    ), "fast_eplb_route did not route hot_logical to victim_pid after commit"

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
        int(e)
        for e in torch.nonzero(rc_cpu == 1, as_tuple=False).reshape(-1).tolist()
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
        rs_tie,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=2,
        skew_num=5,
        skew_den=4,
        min_skew_streak=1,
        min_total_ema=4096,
        cooldown_steps=0,
    )
    torch.cuda.synchronize()
    comm.barrier()
    assert all_ranks_equal(
        migrator.mig_state, world_size
    ), "Test 2 tie: mig_state diverged"
    assert all_ranks_equal(rs_tie, world_size), "Test 2 tie: route_state diverged"
    ms_tie = migrator.mig_state.cpu().tolist()
    assert ms_tie[MIG_F_STATE] == MIG_QUIESCED
    assert (
        ms_tie[MIG_F_HOT_LOGICAL] == hot_cands[0]
    ), f"Tie-break hot_e expected {hot_cands[0]}, got {ms_tie[MIG_F_HOT_LOGICAL]}"
    assert (
        ms_tie[MIG_F_VICTIM_LOGICAL] == cold_cands[0]
    ), f"Tie-break vic_e expected {cold_cands[0]}, got {ms_tie[MIG_F_VICTIM_LOGICAL]}"
    migrator.submit_async(layer_id=0)
    migrator.commit_async(rs_tie, layer_id=0, force=True)
    torch.cuda.synchronize()
    comm.barrier()
    assert int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE

    # Cold-rank & predicted-max-load regression:
    # Rank 0 load=1000 (singleton hot_e=600 + other=400), Rank 1 load=900 (above mean!),
    # Rank 2..7 load=100. Only replicated victim sits on Ranks 0 & 1 (ema=20).
    # Moving hot_e to Rank 1 would raise critical rank load from 1000 to 1190; must REJECT.
    l2p_cg = torch.full((e_log, max_rep), -1, dtype=torch.int32)
    rc_cg = torch.ones(e_log, dtype=torch.int32)
    for e in range(e_log):
        r = e % world_size
        l2p_cg[e, 0] = r * epr + (e // world_size)
    # Single replicated victim expert e=0 on ranks 0 and 1 ONLY:
    l2p_cg[0, 1] = 1 * epr + (epr - 1)
    rc_cg[0] = 2
    rs_cg = make_route_state(l2p_cg.to(device), rc_cg.to(device), world_size=world_size)
    ema_cg = route_state_ema(rs_cg)
    ema_cg.zero_()
    ema_cg[0] = 20  # victim replicated on rank 0 & rank 1 (10 each)
    ema_cg[world_size] = 600  # singleton hot expert on rank 0
    ema_cg[2 * world_size] = 390  # rank 0 total = 1000
    ema_cg[1] = 890  # rank 1 total = 900 (> mean ~312.5!)
    for r in range(2, world_size):
        ema_cg[r] = 100
    rs_cg[7] = 256
    migrator.layer_gate_state.zero_()
    migrator.elect_and_quiesce(
        rs_cg,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=1,
        skew_num=5,
        skew_den=4,
        min_skew_streak=1,
        min_total_ema=100,
        cooldown_steps=0,
        elect_interval=1,
    )
    torch.cuda.synchronize()
    assert (
        int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
    ), "Test 2D failed: elected migration onto above-mean rank 1 (raises critical rank load!)"
    comm.barrier()

    # Test 2E: Decode-aware EPLB (1) raw-EMA idle-step filter unaffected by sbm_q4, and
    # (2) HBM active-expert affine cost (sbm_q4 + ema) elects HBM-heavy rank 0 (6 active experts)
    # over token-heavy rank 1 (1 active expert)!
    from mori.ops.mega_moe import LplbPolicy

    rs_dec_idle = make_route_state(
        log2phy,
        rc,
        world_size=world_size,
        policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=64),
    )
    ema_di = route_state_ema(rs_dec_idle)
    ema_di.zero_()
    r0_singles = [
        int(e)
        for e in torch.nonzero(rc_cpu == 1, as_tuple=False).reshape(-1).tolist()
        if (int(l2p_cpu[int(e), 0].item()) // epr) == 0
    ]
    r1_singles = [
        int(e)
        for e in torch.nonzero(rc_cpu == 1, as_tuple=False).reshape(-1).tolist()
        if (int(l2p_cpu[int(e), 0].item()) // epr) == 1
    ]
    assert len(r0_singles) >= 6 and len(r1_singles) >= 1
    # 6 tiny experts on rank 0: raw_ema = 6 * 64 = 384 < min_total_ema(4096), even though
    # Decode affine cost = 6 * (1024 + 64) = 6528 > 4096 -> MUST REJECT idle step!
    for e in r0_singles[:6]:
        ema_di[e] = 64
    rs_dec_idle[7] = 512
    migrator.layer_gate_state.zero_()
    migrator.elect_and_quiesce(
        rs_dec_idle,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=1,
        skew_num=5,
        skew_den=4,
        min_skew_streak=1,
        min_total_ema=4096,
        cooldown_steps=0,
        elect_interval=1,
    )
    torch.cuda.synchronize()
    assert (
        int(migrator.mig_state[MIG_F_STATE].item()) == MIG_IDLE
    ), "Test 2E-1 failed: Decode sbm_q4 bypassed min_total_ema idle-step filter!"

    # Now make rank 0 HBM-bound (6 active experts x ema=500 -> raw=3000, cost=9144) while
    # rank 1 has 1 larger expert (ema=3500 -> raw=3500 > 3000, cost=4524).
    # Decode EPLB must elect from HBM-bottlenecked rank 0 (NOT rank 1)!
    rs_dec_hbm = make_route_state(
        log2phy,
        rc,
        world_size=world_size,
        policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=64),
    )
    ema_dh = route_state_ema(rs_dec_hbm)
    ema_dh.zero_()
    for e in r0_singles[:6]:
        ema_dh[e] = 500
    ema_dh[r1_singles[0]] = 3500
    rs_dec_hbm[7] = 520
    migrator.layer_gate_state.zero_()
    migrator.elect_and_quiesce(
        rs_dec_hbm,
        layer_id=0,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=1,
        skew_num=5,
        skew_den=4,
        min_skew_streak=1,
        min_total_ema=4096,
        cooldown_steps=0,
        elect_interval=1,
    )
    torch.cuda.synchronize()
    assert (
        int(migrator.mig_state[MIG_F_STATE].item()) == MIG_QUIESCED
    ), "Test 2E-2 failed: Decode HBM-bound rank 0 should elect a migration!"
    dec_src_r = int(migrator.mig_state[MIG_F_SRC_RANK].item())
    assert (
        dec_src_r == 0
    ), f"Test 2E-2 failed: expected HBM-bound src_rank=0 (6 active experts), got src_rank={dec_src_r}"
    migrator.mig_state[MIG_F_STATE] = MIG_IDLE
    comm.barrier()

    if rank == 0:
        print(
            f"[PASS] Test 2: 8-rank consensus, elect_interval, tie-break, cold-rank & Decode HBM-cost guard "
            f"(hot={hot_e} -> victim_pid={victim_pid} from cold={cold_e}; "
            f"tie hot={hot_cands[0]}, vic={cold_cands[0]}; hot-dst rejected; decode idle-filtered & HBM src=0)",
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
        assert bool(
            (buf[1024:1280] == ((prev_rank + 11) & 0xFF)).all()
        ), "q=0 data mismatch"
        assert bool(
            (buf[1280:1536] == ((prev_rank + 77) & 0xFF)).all()
        ), "q=1 data mismatch"
        if rank == dst_rank:
            exp_w1 = make_expert_pattern(
                src_rank, src_slot, 0, (2 * inter, hidden // 2), device
            )
            assert torch.equal(
                w1[vic_slot], exp_w1
            ), "q=2 weight mismatch during q=0,1 traffic"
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
        "commit_us": sorted(commit_after_bubble_us_list)[
            len(commit_after_bubble_us_list) // 2
        ],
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
                expected = make_expert_pattern(
                    src_rank, src_slot, region_id, sh, device
                )
                assert torch.equal(
                    cur_t[vic_slot], expected
                ), f"CUDA Graph replay {rep} mismatch on dst_rank={dst_rank} region={region_id}"

    if rank == 0:
        print(
            "[PASS] Test 4: Async overlap timing & CUDA Graph capture/replay (3x)",
            flush=True,
        )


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
    pc_stride = ((epr * 8 + 127) // 128) * 128
    pc_mem = comm.alloc_mem(16 * pc_stride)
    pc_win = comm.register_window(pc_mem.ptr, pc_mem.size)

    try:
        n_layers_5a = 4
        with AsyncExpertMigrator(
            comm,
            world_size=world_size,
            epr=epr,
            num_layers=n_layers_5a,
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
            max_inflight=2,
        ) as mig:
            p2p_pc = torch.tensor(
                peer_ptrs(mig.weight_dev_comm, pc_mem.ptr, world_size),
                dtype=torch.int64,
                device=device,
            )
            pc_local = from_gpu_ptr(pc_mem.ptr, (16, pc_stride // 8), torch.int64)
            expected_direct = torch.ones((1,), dtype=torch.int32, device=device)

            # Build 4 layers with identical initial placement and distinctive byte patterns.
            log2phy, rc = make_initial_placement(
                e_log, world_size, epr, max_rep, device
            )
            rs_list = [
                make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
                )
                for _ in range(n_layers_5a)
            ]
            weights_list = []
            for lid in range(n_layers_5a):
                w1, w1s, w2, w2s = make_layer_weights(rank, epr, hidden, inter, device)
                mig.register_layer(lid, w1, w1s, w2, w2s)
                weights_list.append((w1, w1s, w2, w2s))

            # Pick two 1-replica experts on rank 0 so rank 0 is strongly skewed and hot_e
            # (with slightly higher load than hot_e2) fits on cold ranks under Decode LPT makespan.
            l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
            r0_single_slots = []
            for e in range(e_log):
                if int(rc_cpu[e].item()) == 1:
                    pid = int(l2p_cpu[e, 0].item())
                    if (pid // epr) == 0:
                        r0_single_slots.append((e, pid % epr))
                        if len(r0_single_slots) >= 2:
                            break
            assert len(r0_single_slots) >= 2, "need >=2 1-replica experts on rank 0"
            hot_e, hot_slot = r0_single_slots[0]
            _hot_e2, hot_slot2 = r0_single_slots[1]

            pc_local.zero_()
            # Pack 64-bit (epoch << 32) | count into slot (epoch & 15) matching MegaMoeOp writers.
            epoch_tag = 1 << 32
            pc_local[1, :epr] = epoch_tag | 16
            if rank == 0:
                pc_local[1, hot_slot] = epoch_tag | 1200
                pc_local[1, hot_slot2] = epoch_tag | 1000

            mig.warmup_fused(
                phys_cnt_stride=pc_stride,
                slot_direct=True,
                p2p_phys_cnt_ptr=p2p_pc.data_ptr(),
                expected_ptr=expected_direct.data_ptr(),
            )
            torch.cuda.synchronize()
            comm.barrier()

            assert (
                mig.direct_ipc and mig.window_bytes == 0
            ), "expected zero-staging direct IPC mode"
            # ---- 5A: Multi-layer concurrent inflight & max_inflight throttling ----
            for _step in range(2):
                for lid in range(n_layers_5a):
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
            inf_cap2 = int(mig.inflight_state[0].item())
            assert (
                inf_cap2 == 2
            ), f"5A expected exactly 2 inflight layers under max_inflight=2, got {inf_cap2}"
            assert int(mig.mig_state[MIG_F_STATE].item()) == MIG_COPYING

            mig.set_policy(max_inflight=4)
            for _step in range(6):
                for lid in range(n_layers_5a):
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
            assert (
                tel["elections_ok"] >= n_layers_5a
            ), f"expected >={n_layers_5a} autonomous multi-layer elections, got {tel}"
            assert (
                tel["commit_active"] >= n_layers_5a
            ), f"expected >={n_layers_5a} autonomous commits, got {tel}"
            assert int(mig.inflight_state[0].item()) == 0
            assert int(mig.mig_state[MIG_F_STATE].item()) == MIG_IDLE
            assert int(mig.mig_state[MIG_F_WG_DONE].item()) == 0
            assert int(mig.mig_state[MIG_F_COPY_ACTIVE].item()) == 0

            # Verify 8-rank bit-for-bit consensus + bit-exact weight copy on ALL 4 layers.
            for lid in range(n_layers_5a):
                rs_all = [torch.empty_like(rs_list[lid]) for _ in range(world_size)]
                dist.all_gather(rs_all, rs_list[lid])
                for r in range(1, world_size):
                    assert torch.equal(
                        rs_all[0], rs_all[r]
                    ), f"5A layer {lid} route_state diverged on rank {r}"

                rc_off = int(rs_list[lid][4].item())
                l2p_off = int(rs_list[lid][3].item())
                m_rep = int(rs_list[lid][1].item())
                new_rc = int(rs_list[lid][rc_off + hot_e].item())
                assert (
                    new_rc >= 2
                ), f"5A layer {lid} hot_e={hot_e} was not replicated (rc={new_rc})"
                new_pid = int(rs_list[lid][l2p_off + hot_e * m_rep + 1].item())
                dst_r, dst_s = new_pid // epr, new_pid % epr
                if rank == dst_r:
                    for region_id, (cur_t, sh) in enumerate(
                        zip(weights_list[lid], shapes)
                    ):
                        expected = make_expert_pattern(
                            0, hot_slot, region_id, sh, device
                        )
                        assert torch.equal(
                            cur_t[dst_s], expected
                        ), f"5A layer {lid} dst_rank={dst_r} slot={dst_s} region={region_id} weight mismatch"

            # Verify all 4 layers enter MIG_COPYING concurrently in 1 step under max_inflight=4!
            mig.set_policy(commit_delay=1, min_skew_streak=1, max_inflight=4)
            mig.layer_gate_state.zero_()
            mig.layer_mig_state.zero_()
            mig.inflight_state.zero_()
            for lid in range(n_layers_5a):
                rs_list[lid].copy_(
                    make_route_state(
                        log2phy,
                        rc,
                        world_size=world_size,
                        policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
                    )
                )
            for lid in range(n_layers_5a):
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
            assert (
                int(mig.inflight_state[0].item()) == n_layers_5a
            ), f"5A expected {n_layers_5a} concurrent inflight layers, got {int(mig.inflight_state[0].item())}"
            for lid in range(n_layers_5a):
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
            assert (
                int(mig.inflight_state[0].item()) == 0
            ), f"5A expected all {n_layers_5a} layers committed on step 1, got inflight={int(mig.inflight_state[0].item())}"
            mig.set_policy(commit_delay=2, min_skew_streak=2, max_inflight=8)

            # ---- 5B: Full CUDA Graph capture & replay (migration fires inside graph!) ----
            rs_cg = make_route_state(
                log2phy,
                rc,
                world_size=world_size,
                policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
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

            # Replay 12 steps purely via CUDA Graph — ZERO host logic!
            for _ in range(12):
                g.replay()
            torch.cuda.synchronize()
            comm.barrier()

            tel_cg = mig.snapshot_telemetry()
            assert (
                tel_cg["elections_ok"] >= 1
            ), f"5B CUDA Graph election did not fire: {tel_cg}"
            assert (
                tel_cg["commit_active"] >= 1
            ), f"5B CUDA Graph commit did not fire: {tel_cg}"
            assert int(mig.mig_state[MIG_F_STATE].item()) == MIG_IDLE
            assert int(mig.mig_state[MIG_F_WG_DONE].item()) == 0
            assert int(mig.mig_state[MIG_F_COPY_ACTIVE].item()) == 0

            rs_all = [torch.empty_like(rs_cg) for _ in range(world_size)]
            dist.all_gather(rs_all, rs_cg)
            for r in range(1, world_size):
                assert torch.equal(
                    rs_all[0], rs_all[r]
                ), f"5B CUDA Graph route_state diverged on rank {r}"

            rc_off = int(rs_cg[4].item())
            l2p_off = int(rs_cg[3].item())
            m_rep = int(rs_cg[1].item())
            new_rc = int(rs_cg[rc_off + hot_e].item())
            assert (
                new_rc >= 2
            ), f"5B CUDA Graph hot_e={hot_e} not replicated (rc={new_rc})"
            new_pid = int(rs_cg[l2p_off + hot_e * m_rep + 1].item())
            dst_r, dst_s = new_pid // epr, new_pid % epr
            if rank == dst_r:
                for region_id, (cur_t, sh) in enumerate(
                    zip((w1, w1s, w2, w2s), shapes)
                ):
                    expected = make_expert_pattern(0, hot_slot, region_id, sh, device)
                    assert torch.equal(
                        cur_t[dst_s], expected
                    ), f"5B CUDA Graph dst_rank={dst_r} slot={dst_s} region={region_id} weight mismatch"

            if rank == 0:
                print(
                    f"[PASS] Test 5: Fused single-launch LPLB+AsyncEPLB (5A multi-layer={int(tel['commit_active'])} commits, "
                    f"5B CUDA-Graph={int(tel_cg['commit_active'])} commit, "
                    f"wait={tel_cg['commit_wait_avg_us']:.2f}us, copy={tel_cg['commit_copy_avg_us']:.2f}us)",
                    flush=True,
                )
    finally:
        pc_win.close()
        pc_mem.close()


def run_test_6_megamoe_e2e(
    comm: Communicator,
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    """Test 6: End-to-end MegaMoeOp + LPLB + AsyncExpertMigrator on 8 GPUs.

    6A: Real MegaMoeOp small-path CUDA Graph replay with:
        - Live dispatch counts (64-bit epoch-tagged phys_cnt ring)
        - Intentionally delayed rank 1 (500 us GPU busy-wait before each replay)
        - Reference output equivalence BEFORE, DURING (quiesced/copying), and AFTER migration
        - Bit-exact 8-rank route_state consensus and verified weight migration
    6B: Shared route_state across captured small-path + 2-pass big-path CUDA Graphs with
        route_mode="auto" and header algo="off":
        - Verifies captured graphs honor per-graph route_mode overrides
        - Verifies multi-pass _call_big accumulates telemetry across ALL passes
    """
    from mori.ops.mega_moe import (
        LplbPolicy,
        MegaMoeOp,
        make_route_state,
        preshuffle_weights,
        route_state_ema,
    )

    if world_size != 8:
        if rank == 0:
            print("[SKIP] Test 6 requires world_size == 8", flush=True)
        return

    # Tuned redundant layout: MINIMAX_M3_EP8_E20 (160 physical experts = 128 logical + 32 redundant)
    epr = 20
    experts = world_size * epr  # 160
    e_log = 128
    max_rep = 4
    topk = 4
    hidden = 6144
    inter = 3072

    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    phy2log = [-1] * experts
    for e in range(e_log):
        for j in range(int(rc_cpu[e].item())):
            phy2log[int(l2p_cpu[e, j].item())] = e
    assert all(
        x >= 0 for x in phy2log
    ), "every physical slot must map to a logical expert"

    gen = torch.Generator(device=device).manual_seed(20250410)
    q1_log = torch.randint(
        0,
        256,
        (e_log, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    s1_log = torch.randint(
        123,
        126,
        (e_log, 2 * inter, hidden // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    q2_log = torch.randint(
        0,
        256,
        (e_log, hidden, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    s2_log = torch.randint(
        123,
        126,
        (e_log, hidden, inter // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )

    local_log_ids = [phy2log[rank * epr + s] for s in range(epr)]
    idx_t = torch.tensor(local_log_ids, dtype=torch.long, device=device)
    w = preshuffle_weights(
        q1_log[idx_t].contiguous(),
        s1_log[idx_t].reshape(-1, hidden // 32).contiguous(),
        q2_log[idx_t].contiguous(),
        s2_log[idx_t].reshape(-1, inter // 32).contiguous(),
    )
    expert_byte_sizes = tuple(
        t.numel() * t.element_size() // epr
        for t in (w.w1, w.w1_scale, w.w2, w.w2_scale)
    )

    with AsyncExpertMigrator(
        comm,
        world_size=world_size,
        epr=epr,
        num_layers=1,
        expert_byte_sizes=expert_byte_sizes,
        queue_id=2,
        device=device,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=2,
        skew_num=5,
        skew_den=4,
        min_skew_streak=2,
        min_total_ema=128,
        cooldown_steps=64,
        elect_interval=1,
    ) as mig:
        mig.register_layer(0, w.w1, w.w1_scale, w.w2, w.w2_scale)
        op = MegaMoeOp(
            comm,
            experts=experts,
            topk=topk,
            hidden=hidden,
            inter=inter,
            m_max=1024,
            act="swigluoai",
            swiglu_limit=7.0,
            small=256,
        )
        try:
            op.warmup(expert_weights=w, use_route_state=True, migrator=mig)
            torch.cuda.synchronize()
            comm.barrier()

            # ---- 6A: Small-path CUDA Graph + delayed rank 1 + output equivalence ----
            hot_e = -1
            for e in range(e_log):
                if (
                    int(rc_cpu[e].item()) == 1
                    and (int(l2p_cpu[e, 0].item()) // epr) == 0
                ):
                    hot_e = e
                    break
            assert hot_e >= 0, "no 1-replica logical expert on rank 0"

            r0_others = [
                e
                for e in range(e_log)
                if e != hot_e
                and int(rc_cpu[e].item()) == 1
                and (int(l2p_cpu[e, 0].item()) // epr) == 0
            ]
            other_non_r0 = [
                e
                for e in range(e_log)
                if e != hot_e
                and int(rc_cpu[e].item()) == 1
                and (int(l2p_cpu[e, 0].item()) // epr) != 0
            ]
            T_small = 32
            g_in = torch.Generator(device=device).manual_seed(9001 + rank)
            x_s = (
                torch.randn(
                    (T_small, hidden),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=g_in,
                )
                * 0.25
            )
            wts_s = torch.full(
                (T_small, topk), 1.0 / topk, dtype=torch.float32, device=device
            )

            ids_log_s = torch.empty((T_small, topk), dtype=torch.int32, device=device)
            ids_log_s[:, 0] = hot_e
            ids_log_s[: T_small - 4, 1] = r0_others[0]
            ids_log_s[T_small - 4 :, 1] = r0_others[2]
            ids_log_s[: T_small - 4, 2] = r0_others[1]
            ids_log_s[T_small - 4 :, 2] = r0_others[3]
            for t in range(T_small):
                ids_log_s[t, 3] = other_non_r0[(t + rank) % min(len(other_non_r0), 8)]

            init_pid_map = l2p_cpu[:, 0].to(device=device, dtype=torch.int32)
            ids_phys_ref = init_pid_map[ids_log_s.long()]
            y_ref = op(
                x_s, wts_s, ids_phys_ref, expert_weights=w, max_tokens=T_small
            ).clone()
            torch.cuda.synchronize()
            comm.barrier()

            rs_a = make_route_state(
                log2phy,
                rc,
                world_size=world_size,
                policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
            )
            out_cg = torch.empty_like(y_ref)
            cap_stream = torch.cuda.Stream(device=device)
            g_small = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_small, stream=cap_stream):
                y_cap = op(
                    x_s,
                    wts_s,
                    ids_log_s,
                    expert_weights=w,
                    max_tokens=T_small,
                    route_state=rs_a,
                    route_mode="auto",
                    migrator=mig,
                    layer_id=0,
                    stream=cap_stream,
                )
                out_cg.copy_(y_cap)
            torch.cuda.synchronize()
            comm.barrier()

            saw_copying = False
            saw_migrated = False
            for step in range(12):
                if rank == 1:
                    gpu_busy_wait_us(500.0)
                g_small.replay()
                torch.cuda.synchronize()
                comm.barrier()

                rs_all = [torch.empty_like(rs_a) for _ in range(world_size)]
                dist.all_gather(rs_all, rs_a)
                for r in range(1, world_size):
                    assert torch.equal(
                        rs_all[0], rs_all[r]
                    ), f"6A step={step} route_state diverged on rank {r}"

                diff = (out_cg.float() - y_ref.float()).norm()
                ref_norm = y_ref.float().norm().clamp(min=1e-6)
                rel_l2 = float((diff / ref_norm).item())
                assert (
                    rel_l2 < 1e-2
                ), f"6A step={step} rank={rank} output mismatch rel_l2={rel_l2:.5f}"

                st_now = int(mig.mig_state[MIG_F_STATE].item())
                if st_now == MIG_COPYING:
                    saw_copying = True
                rc_off = int(rs_a[4].item())
                if int(rs_a[rc_off + hot_e].item()) >= 2:
                    saw_migrated = True

            tel_6a = mig.snapshot_telemetry()
            assert (
                tel_6a["elections_ok"] >= 1
            ), f"6A expected >=1 election, got {tel_6a}"
            assert tel_6a["commit_active"] >= 1, f"6A expected >=1 commit, got {tel_6a}"
            assert saw_copying, "6A never observed in-flight MIG_COPYING phase"
            assert saw_migrated, "6A hot_e was not replicated"

            l2p_off = int(rs_a[3].item())
            m_rep = int(rs_a[1].item())
            orig_pid = int(rs_a[l2p_off + hot_e * m_rep + 0].item())
            new_pid = int(rs_a[l2p_off + hot_e * m_rep + 1].item())
            assert new_pid != orig_pid and (new_pid // epr) != (orig_pid // epr)
            ids_orig = torch.full((T_small, topk), -1, dtype=torch.int32, device=device)
            ids_new = torch.full((T_small, topk), -1, dtype=torch.int32, device=device)
            ids_orig[:, 0] = orig_pid
            ids_new[:, 0] = new_pid
            y_orig = op(
                x_s, wts_s, ids_orig, expert_weights=w, max_tokens=T_small
            ).clone()
            y_new = op(
                x_s, wts_s, ids_new, expert_weights=w, max_tokens=T_small
            ).clone()
            torch.cuda.synchronize()
            rel_hot = float(
                (
                    (y_new.float() - y_orig.float()).norm()
                    / y_orig.float().norm().clamp(min=1e-6)
                ).item()
            )
            assert (
                rel_hot < 1e-4
            ), f"6A migrated replica output mismatch rel_l2={rel_hot:.6f}"

            # ---- 6B: Shared route_state (header algo=OFF) across captured small + 2-pass big graphs ----
            op.warmup(expert_weights=w, use_route_state=True, migrator=None)
            torch.cuda.synchronize()
            comm.barrier()

            rs_b = make_route_state(
                log2phy,
                rc,
                world_size=world_size,
                policy=LplbPolicy(algo="off", update_every=1, ema_shift=0),
            )
            T_big = 1024  # max_tok=512 -> 2 passes in _call_big!
            e_a, e_b = 5, 67
            x_b = (
                torch.randn(
                    (T_big, hidden), dtype=torch.bfloat16, device=device, generator=g_in
                )
                * 0.1
            )
            wts_b = torch.full(
                (T_big, topk), 1.0 / topk, dtype=torch.float32, device=device
            )
            ids_b = torch.full((T_big, topk), -1, dtype=torch.int32, device=device)
            ids_b[:512, 0] = e_a
            ids_b[512:, 0] = e_b

            orig_max_tok = op.max_tok
            op.max_tok = 512
            try:
                g_big2 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_big2, stream=cap_stream):
                    op(
                        x_b,
                        wts_b,
                        ids_b,
                        expert_weights=w,
                        max_tokens=T_big,
                        route_state=rs_b,
                        route_mode="auto",
                        stream=cap_stream,
                    )
            finally:
                op.max_tok = orig_max_tok

            g_small_b = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_small_b, stream=cap_stream):
                op(
                    x_s,
                    wts_s,
                    ids_log_s,
                    expert_weights=w,
                    max_tokens=T_small,
                    route_state=rs_b,
                    route_mode="auto",
                    stream=cap_stream,
                )
            torch.cuda.synchronize()
            comm.barrier()

            g_big2.replay()
            torch.cuda.synchronize()
            comm.barrier()
            ema_after_big = route_state_ema(rs_b).cpu()
            step_after_big = int(rs_b[7].item())
            assert (
                step_after_big == 1
            ), f"6B big graph ignored route_mode='auto' (step_cnt={step_after_big})"
            assert (
                int(rs_b[8].item()) == 2
            ), "6B header algo should remain OFF (not clobbered by capture)"
            assert (
                int(ema_after_big[e_a].item()) > 0
            ), f"6B missed pass-1 telemetry for e_a={e_a} (ema={ema_after_big[e_a]})"
            assert (
                int(ema_after_big[e_b].item()) > 0
            ), f"6B missed pass-2 telemetry for e_b={e_b} (ema={ema_after_big[e_b]})"
            assert int(ema_after_big[e_a].item()) == int(
                ema_after_big[e_b].item()
            ), f"6B pass-1 vs pass-2 count mismatch: e_a={ema_after_big[e_a]}, e_b={ema_after_big[e_b]}"

            g_small_b.replay()
            torch.cuda.synchronize()
            comm.barrier()
            step_after_small = int(rs_b[7].item())
            assert (
                step_after_small == 2
            ), f"6B small graph ignored route_mode='auto' (step_cnt={step_after_small})"

            # ---- 6C: Direct-path E2E with update_every=4, elect_interval=4, delayed dst_rank,
            # back-to-back queued CUDA Graph replays with NO host barrier between replays ----
            w_c = preshuffle_weights(
                q1_log[idx_t].contiguous(),
                s1_log[idx_t].contiguous(),
                q2_log[idx_t].contiguous(),
                s2_log[idx_t].contiguous(),
            )
            mig_c = mig
            mig_c.set_policy(
                min_ratio_num=5,
                min_ratio_den=4,
                commit_delay=1,
                skew_num=5,
                skew_den=4,
                min_skew_streak=1,
                min_total_ema=1,
                cooldown_steps=1,
                elect_interval=4,
            )
            mig_c.layer_gate_state.zero_()
            mig_c.layer_mig_state.zero_()
            mig_c.inflight_state.zero_()
            mig_c.telemetry.zero_()
            mig_c.mig_state[MIG_F_STATE] = MIG_IDLE
            try:
                mig_c.register_layer(0, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                op.warmup(expert_weights=w_c, use_route_state=True, migrator=mig_c)
                torch.cuda.synchronize()
                comm.barrier()

                rs_c = make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(algo="decode", update_every=4, ema_shift=0),
                )
                # Identify expected dst_rank (coldest rank holding a redundant replica != rank 0).
                dst_rank_6c = 1
                for ve in (
                    torch.nonzero(rc_cpu >= 2, as_tuple=False).reshape(-1).tolist()
                ):
                    for ri in range(int(rc_cpu[ve].item())):
                        r_cand = int(l2p_cpu[ve, ri].item()) // epr
                        if r_cand != 0:
                            dst_rank_6c = r_cand
                            break
                    if dst_rank_6c != 1:
                        break

                out_cg_c = torch.empty_like(y_ref)
                n_burst = 16
                out_hist_c = torch.empty(
                    (n_burst, *y_ref.shape), dtype=y_ref.dtype, device=device
                )
                cap_stream_c = torch.cuda.Stream(device=device)
                g_6c = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_6c, stream=cap_stream_c):
                    y_cap_c = op(
                        x_s,
                        wts_s,
                        ids_log_s,
                        expert_weights=w_c,
                        max_tokens=T_small,
                        route_state=rs_c,
                        route_mode="auto",
                        migrator=mig_c,
                        layer_id=0,
                        stream=cap_stream_c,
                    )
                    out_cg_c.copy_(y_cap_c)
                torch.cuda.synchronize()
                comm.barrier()

                # Queue 16 back-to-back replays WITHOUT any host sync or barrier between them,
                # with dst_rank intentionally delayed 500 us on every step.
                ev_steps = [
                    torch.cuda.Event(enable_timing=True) for _ in range(n_burst + 1)
                ]
                with torch.cuda.stream(cap_stream_c):
                    ev_steps[0].record(cap_stream_c)
                    for step in range(n_burst):
                        if rank == dst_rank_6c:
                            gpu_busy_wait_us(500.0, stream=cap_stream_c)
                        g_6c.replay()
                        out_hist_c[step].copy_(out_cg_c)
                        ev_steps[step + 1].record(cap_stream_c)
                cap_stream_c.synchronize()
                comm.barrier()

                rs_c_all = [torch.empty_like(rs_c) for _ in range(world_size)]
                dist.all_gather(rs_c_all, rs_c)
                for r in range(1, world_size):
                    assert torch.equal(
                        rs_c_all[0], rs_c_all[r]
                    ), f"6C route_state diverged on rank {r}"

                ref_norm_c = y_ref.float().norm().clamp(min=1e-6)
                for step in range(n_burst):
                    rel_c = float(
                        (
                            (out_hist_c[step].float() - y_ref.float()).norm()
                            / ref_norm_c
                        ).item()
                    )
                    assert (
                        rel_c < 1e-2
                    ), f"6C back-to-back replay step={step} rank={rank} rel_l2={rel_c:.5f}"

                tel_6c = mig_c.snapshot_telemetry()
                assert (
                    tel_6c["elections_ok"] >= 1
                ), f"6C expected >=1 election with update_every=4, elect_interval=4, got {tel_6c}"
                assert (
                    tel_6c["commit_active"] >= 1
                ), f"6C expected >=1 commit, got {tel_6c}"
                rc_off_c = int(rs_c[4].item())
                l2p_off_c = int(rs_c[3].item())
                m_rep_c = int(rs_c[1].item())
                hot_rc_6c = int(rs_c[rc_off_c + hot_e].item())
                hot_r0_6c = int(rs_c[l2p_off_c + hot_e * m_rep_c].item()) // epr
                assert (
                    hot_rc_6c >= 2 or hot_r0_6c != 0
                ), f"6C hot_e was not migrated off rank 0 (rc={hot_rc_6c}, primary_rank={hot_r0_6c})"

                # Measure election-to-first-use end-to-end latency on a clean no-delay burst.
                # With same-step drain_ack submit: step 0 elects + drains + submits direct SDMA,
                # step 1 commits (commit_delay=1), and step 2 routes tokens onto the new replica (3 steps)!
                w_c_init = preshuffle_weights(
                    q1_log[idx_t].contiguous(),
                    s1_log[idx_t].contiguous(),
                    q2_log[idx_t].contiguous(),
                    s2_log[idx_t].contiguous(),
                )
                w_c.w1.copy_(w_c_init.w1)
                w_c.w1_scale.copy_(w_c_init.w1_scale)
                w_c.w2.copy_(w_c_init.w2)
                w_c.w2_scale.copy_(w_c_init.w2_scale)
                mig_c.layer_gate_state.zero_()
                mig_c.layer_mig_state.zero_()
                mig_c.inflight_state.zero_()
                mig_c.mig_state[MIG_F_STATE] = MIG_IDLE
                rs_c.copy_(
                    make_route_state(
                        log2phy,
                        rc,
                        world_size=world_size,
                        policy=LplbPolicy(algo="decode", update_every=4, ema_shift=0),
                    )
                )
                torch.cuda.synchronize()
                comm.barrier()
                ev_t = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                with torch.cuda.stream(cap_stream_c):
                    ev_t[0].record(cap_stream_c)
                    for step in range(3):
                        g_6c.replay()
                        ev_t[step + 1].record(cap_stream_c)
                cap_stream_c.synchronize()
                comm.barrier()
                assert (
                    int(rs_c[rc_off_c + hot_e].item()) >= 2
                ), "6C same-step drain_ack submit should commit & expose new replica within 3 steps!"
                elect_to_first_use_us = ev_t[0].elapsed_time(ev_t[3]) * 1000.0
                tel_6c_after = mig_c.snapshot_telemetry()

                l2p_off_c = int(rs_c[3].item())
                m_rep_c = int(rs_c[1].item())
                new_pid_c = int(rs_c[l2p_off_c + hot_e * m_rep_c + 1].item())
                ids_new_c = torch.full(
                    (T_small, topk), -1, dtype=torch.int32, device=device
                )
                ids_new_c[:, 0] = new_pid_c
                y_new_c = op(
                    x_s, wts_s, ids_new_c, expert_weights=w_c, max_tokens=T_small
                ).clone()
                rel_hot_c = float(
                    (
                        (y_new_c.float() - y_orig.float()).norm()
                        / y_orig.float().norm().clamp(min=1e-6)
                    ).item()
                )
                assert (
                    rel_hot_c < 1e-2
                ), f"6C migrated replica mismatch rel_l2={rel_hot_c:.5f}"
            finally:
                pass

            if rank == 0:
                print(
                    f"[PASS] Test 6: MegaMoeOp E2E (6A delayed-rank CG rel_l2_hot={rel_hot:.2e}, "
                    f"commits={int(tel_6a['commit_active'])}; "
                    f"6B 2-pass big ema[e_a]={int(ema_after_big[e_a])}, ema[e_b]={int(ema_after_big[e_b])}, "
                    f"shared-state auto steps={step_after_small}; "
                    f"6C direct update_every=4 elect_interval=4 16x no-barrier delayed-dst={dst_rank_6c} "
                    f"rel_l2_hot={rel_hot_c:.2e}, elect->first_use(3 steps)={elect_to_first_use_us:.1f}us, "
                    f"commit_wait={tel_6c_after['commit_wait_avg_us']:.1f}us)",
                    flush=True,
                )
        finally:
            op.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="8-GPU Async SDMA EPLB test & benchmark"
    )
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
    parser.add_argument(
        "--iters", type=int, default=10, help="Timed benchmark iterations."
    )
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
            )
            run_test_2_election_consensus(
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
            )
            run_test_3_queue_isolation(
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
        run_test_6_megamoe_e2e(comm, rank, world_size, device)
        comm.barrier()
        if rank == 0:
            print("=== ALL ASYNC SDMA EPLB TESTS PASSED ===", flush=True)
    finally:
        comm.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
