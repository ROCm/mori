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
    Communicator,
    UniqueId,
)
from mori.ops.mega_moe import AsyncExpertMigrator, LplbPolicy
from mori.ops.mega_moe.async_eplb import (
    MIG_COPYING,
    MIG_F_COPY_ACTIVE,
    MIG_F_DST_RANK,
    MIG_F_HOT_LOGICAL,
    MIG_F_SRC_RANK,
    MIG_F_STATE,
    MIG_F_VICTIM_LOGICAL,
    MIG_F_WG_DONE,
    MIG_IDLE,
)
from mori.ops.mega_moe.route_state import (
    make_route_state,
    make_route_state_from_phy2log,
    route_state_lut,
    route_state_ema,
    set_lplb_policy,
    update_route_state_placement,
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


class _SyntheticPhysCntRing:
    """Symmetric 16-slot epoch-tagged phys_cnt ring matching MegaMoeOp's small-path layout."""

    def __init__(
        self,
        comm: Communicator,
        dev_comm,
        epr: int,
        world_size: int,
        device: torch.device,
    ):
        from mori.ops.mega_moe.small import peer_ptrs

        self.epr = epr
        self.stride = epr * 8
        self._mem = comm.alloc_mem(16 * self.stride)
        self._win = comm.register_window(self._mem.ptr, self._mem.size)
        self.local = from_gpu_ptr(self._mem.ptr, (16, epr), torch.int64)
        self.local.zero_()
        self.p2p = torch.tensor(
            peer_ptrs(dev_comm, self._mem.ptr, world_size),
            dtype=torch.int64,
            device=device,
        )
        self.expected = torch.tensor([1], dtype=torch.int32, device=device)
        comm.barrier()

    def set_epoch_counts(self, epoch: int, counts: list[int]) -> None:
        slot = epoch & 15
        tag = int(epoch) << 32
        row = torch.tensor(
            [tag | int(c) for c in counts], dtype=torch.int64, device=self.local.device
        )
        self.local[slot].copy_(row)
        self.expected[0] = int(epoch)

    def close(self) -> None:
        self._win.close()
        self._mem.close()


def _reset_migrator_state(migrator: AsyncExpertMigrator) -> None:
    migrator.mig_state.zero_()
    migrator.layer_mig_state.zero_()
    migrator.layer_mig_sig.zero_()
    migrator.inflight_state.zero_()
    migrator.layer_gate_state.zero_()
    migrator.telemetry.zero_()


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
    """Test 1: Fused direct-IPC bit-exactness, L2 coherency probe, non-victim preservation,
    P1 layer_id/weight validation, and P2 drain() / re-register / placement-update safety.
    """
    shapes = (
        (2 * inter, hidden // 2),
        (2 * inter, hidden // 32),
        (hidden, inter // 2),
        (hidden, inter // 32),
    )
    w0 = make_layer_weights(rank, epr, hidden, inter, device)
    w1_other = make_layer_weights(rank, epr, hidden, inter, device)
    migrator.register_layer(0, *w0)
    migrator.register_layer(1, *w1_other)

    # P1 validation checks on host (out-of-range, unregistered, mismatched pointers).
    try:
        migrator.validate_layer_id(-1)
        raise AssertionError("negative layer_id should fail")
    except ValueError:
        pass
    try:
        migrator.validate_layer_id(migrator.num_layers)
        raise AssertionError("layer_id >= num_layers should fail")
    except ValueError:
        pass

    class _WObj:
        def __init__(self, tup):
            self.w1, self.w1_scale, self.w2, self.w2_scale = tup

    migrator.validate_layer_weights(0, _WObj(w0))
    try:
        migrator.validate_layer_weights(0, _WObj(w1_other))
        raise AssertionError("mismatched layer 0 vs layer 1 weights should fail")
    except ValueError:
        pass

    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    r0_singles = [
        (e, int(l2p_cpu[e, 0].item()) % epr)
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 0
    ]
    assert len(r0_singles) >= 2
    hot_e, hot_slot = r0_singles[0]
    _hot_e2, hot_slot2 = r0_singles[1]

    ring = _SyntheticPhysCntRing(
        comm, migrator.weight_dev_comm, epr, world_size, device
    )
    try:
        migrator.warmup_fused(
            phys_cnt_stride=ring.stride,
            slot_direct=True,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
        )
        torch.cuda.synchronize()
        comm.barrier()

        # ---- 1A: L2 coherency probe + bit-exact direct-IPC migration ----
        # Pre-warm GPU L2 cache on ALL local slots with old patterns before SDMA write!
        old_checksums = [int(t.to(torch.int64).sum().item()) for t in w0]
        assert sum(old_checksums) > 0

        counts = [16] * epr
        if rank == 0:
            counts[hot_slot] = 1200
            counts[hot_slot2] = 1000
        ring.set_epoch_counts(1, counts)

        rs = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            min_ratio_num=5,
            min_ratio_den=4,
            commit_delay=1,
            skew_num=5,
            skew_den=4,
            min_skew_streak=1,
            min_total_ema=128,
            cooldown_steps=0,
            elect_interval=1,
            max_inflight=4,
        )
        torch.cuda.synchronize()
        comm.barrier()

        # Step 0: elect + drain_ack + immediate direct SDMA write (MIG_COPYING).
        migrator.launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        # Step 1: SDMA wait + fence_system_acquire() + publish route_state (MIG_IDLE).
        migrator.launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        # Immediately read destination slot on GPU WITHOUT any extra L2 flush!
        rc_off = int(rs[4].item())
        l2p_off = int(rs[3].item())
        m_rep = int(rs[1].item())
        assert int(rs[rc_off + hot_e].item()) == 2, "Test 1A: hot_e not replicated"
        new_pid = int(rs[l2p_off + hot_e * m_rep + 1].item())
        dst_r, dst_s = new_pid // epr, new_pid % epr
        if rank == dst_r:
            for region_id, (cur_t, sh) in enumerate(zip(w0, shapes)):
                expected_pat = make_expert_pattern(0, hot_slot, region_id, sh, device)
                assert torch.equal(
                    cur_t[dst_s], expected_pat
                ), f"Test 1A L2 coherency / bit-exactness failed dst_r={dst_r} slot={dst_s} reg={region_id}"
            # Verify all non-victim slots preserved bit-for-bit.
            for s in range(epr):
                if s == dst_s:
                    continue
                for region_id, (cur_t, sh) in enumerate(zip(w0, shapes)):
                    orig = make_expert_pattern(rank, s, region_id, sh, device)
                    assert torch.equal(
                        cur_t[s], orig
                    ), f"Test 1A non-victim slot {s} corrupted"
        assert all_ranks_equal(rs, world_size), "Test 1A route_state diverged"

        # ---- 1B: P2 drain() cancels in-flight migration cleanly (also via update_route_state_placement & re-register) ----
        rs_drain = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            commit_delay=4, min_skew_streak=1, elect_interval=1, cooldown_steps=0
        )
        migrator.launch_fused_step(
            rs_drain,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        assert int(migrator.inflight_state[0].item()) == 1

        # Calling update_route_state_placement(..., migrator=migrator, layer_id=0) drains the in-flight move!
        update_route_state_placement(
            rs_drain, log2phy, rc, reset_ema=True, migrator=migrator, layer_id=0
        )
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        assert int(migrator.inflight_state[0].item()) == 0

        # Re-registering layer 0 with fresh weights also drains cleanly and updates tensor refs.
        w0_fresh = make_layer_weights(rank, epr, hidden, inter, device)
        migrator.register_layer(0, *w0_fresh)
        migrator.validate_layer_weights(0, _WObj(w0_fresh))
        # Verify stale migration does NOT commit on the next step when load is balanced.
        ring.set_epoch_counts(2, [16] * epr)
        migrator.launch_fused_step(
            rs_drain,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert (
            int(rs_drain[rc_off + hot_e].item()) == 1
        ), "Drained stale move must not commit"
        comm.barrier()
    finally:
        ring.close()

    if rank == 0:
        print(
            f"[PASS] Test 1: Fused direct-IPC bit-exactness, L2 coherency probe, P1 layer_id/weights "
            f"& P2 drain() (hot={hot_e} r0:s{hot_slot}->r{dst_r}:s{dst_s})",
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
    """Test 2: Fused 8-rank consensus, elect_interval cadence, deterministic tie-break,
    cold-rank/predicted-load guard, Decode raw-EMA idle filter & HBM affine cost,
    stream-ordered set_policy/set_lplb_policy, and same-rank rc==2 (o0==o1) CD solver.
    """
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    r0_singles = [
        (e, int(l2p_cpu[e, 0].item()) % epr)
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 0
    ]
    r1_singles = [
        (e, int(l2p_cpu[e, 0].item()) % epr)
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 1
    ]
    assert len(r0_singles) >= 6 and len(r1_singles) >= 1

    ring = _SyntheticPhysCntRing(
        comm, migrator.weight_dev_comm, epr, world_size, device
    )
    try:
        # ---- 2A: 8-rank consensus + elect_interval=4 cadence + stream-ordered set_policy ----
        aux_stream = torch.cuda.Stream(device=device)
        rs = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="prefill", update_every=1, ema_shift=0),
        )
        # Exercise stream-ordered collective policy updates on a non-default stream.
        set_lplb_policy(
            rs, algo="prefill", update_every=1, ema_shift=0, stream=aux_stream
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            min_ratio_num=5,
            min_ratio_den=4,
            commit_delay=2,
            skew_num=5,
            skew_den=4,
            min_skew_streak=1,
            min_total_ema=128,
            cooldown_steps=0,
            elect_interval=4,
            max_inflight=4,
            stream=aux_stream,
        )
        counts = [4] * epr
        if rank == 0:
            counts[r0_singles[0][1]] = 2000
        ring.set_epoch_counts(1, counts)
        # step_before = 1 (not multiple of 4) -> must NOT elect!
        rs[7] = 1
        migrator.launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
            stream=aux_stream,
        )
        aux_stream.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        ), "Test 2A failed: elect_interval=4 elected on step_before=1"
        # step_before = 4 -> MUST elect identically across all 8 ranks!
        rs[7] = 4
        migrator.launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
            stream=aux_stream,
        )
        aux_stream.synchronize()
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        assert all_ranks_equal(
            migrator.layer_mig_state[0], world_size
        ), "Test 2A consensus diverged"
        hot_2a = int(migrator.layer_mig_state[0, MIG_F_HOT_LOGICAL].item())
        vic_2a = int(migrator.layer_mig_state[0, MIG_F_VICTIM_LOGICAL].item())
        assert hot_2a == r0_singles[0][0]
        migrator.drain(layer_id=0, stream=aux_stream)

        # ---- 2B: Deterministic tie-break (smaller logical expert id wins) ----
        rs_tie = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="prefill", update_every=1, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(elect_interval=1, min_skew_streak=1, min_total_ema=128)
        counts_tie = [4] * epr
        if rank == 0:
            counts_tie[r0_singles[0][1]] = 1000
            counts_tie[r0_singles[1][1]] = 1000
        ring.set_epoch_counts(2, counts_tie)
        migrator.launch_fused_step(
            rs_tie,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        assert (
            int(migrator.layer_mig_state[0, MIG_F_HOT_LOGICAL].item())
            == r0_singles[0][0]
        )
        assert all_ranks_equal(migrator.layer_mig_state[0], world_size)
        migrator.drain(layer_id=0)

        # ---- 2C: Cold-rank guard rejects when only candidate victim rank is above mean ----
        # Construct placement where the ONLY rc==2 expert has replicas on ranks 0 and 1,
        # and both rank 0 and rank 1 are above mean -> must reject!
        l2p_hot = torch.full((e_log, max_rep), -1, dtype=torch.int32, device=device)
        rc_hot = torch.ones(e_log, dtype=torch.int32, device=device)
        for e in range(e_log):
            r = e % world_size
            l2p_hot[e, 0] = r * epr + (e // world_size)
        # Put single redundant replica of expert 1 (on rank 1) onto rank 2; both rank 1
        # and rank 2 are above mean (and max_r=0 has no rc>=2 slot to recycle) -> must reject!
        l2p_hot[1, 1] = 2 * epr + (epr - 1)
        rc_hot[1] = 2
        rs_hot = make_route_state(
            l2p_hot,
            rc_hot,
            world_size=world_size,
            policy=LplbPolicy(algo="prefill", update_every=1, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        counts_hot = [0] * epr
        if rank == 0:
            counts_hot[1] = 1000  # hot expert on rank 0 (max_r=0)
        elif rank == 1:
            counts_hot[0] = 600  # rank 1 above mean
        elif rank == 2:
            counts_hot[0] = 600  # rank 2 above mean
        ring.set_epoch_counts(3, counts_hot)
        migrator.launch_fused_step(
            rs_hot,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        ), "Test 2C failed: cold-rank guard should reject above-mean dst_rank=1"

        # ---- 2D: Decode raw-EMA idle-step filter + Decode HBM affine cost (sbm_q4 + ema) ----
        # 2D-1: 6 tiny experts on rank 0: raw_ema = 6 * 4 * 16 = 384 < min_total_ema(4096),
        # even though Decode affine cost = 6 * (1024 + 64) = 6528 > 4096 -> MUST REJECT!
        rs_di = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=64),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(min_total_ema=4096, elect_interval=1, min_skew_streak=1)
        counts_di = [0] * epr
        if rank == 0:
            for _e, s in r0_singles[:6]:
                counts_di[s] = 4
        ring.set_epoch_counts(4, counts_di)
        migrator.launch_fused_step(
            rs_di,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        ), "Test 2D-1 failed: Decode sbm_q4 bypassed min_total_ema idle-step filter"

        # 2D-2: Rank 0 has 6 active experts x count=32 (raw=3072, cost=6*(1024+512)=9216);
        # Rank 1 has 1 expert x count=220 (raw=3520 > 3072, cost=1024+3520=4544).
        # Decode EPLB must elect from HBM-heavy rank 0 (NOT token-heavy rank 1)!
        rs_dh = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=64),
        )
        _reset_migrator_state(migrator)
        counts_dh = [0] * epr
        if rank == 0:
            for _e, s in r0_singles[:6]:
                counts_dh[s] = 32
        elif rank == 1:
            counts_dh[r1_singles[0][1]] = 220
        ring.set_epoch_counts(5, counts_dh)
        migrator.launch_fused_step(
            rs_dh,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        ), "Test 2D-2 failed: Decode HBM-heavy rank 0 should elect"
        assert int(migrator.layer_mig_state[0, MIG_F_SRC_RANK].item()) == 0, (
            f"Test 2D-2 failed: expected HBM-heavy src_rank=0, got "
            f"{int(migrator.layer_mig_state[0, MIG_F_SRC_RANK].item())}"
        )
        migrator.drain(layer_id=0)

        # ---- 2E: Same-rank rc==2 (o0 == o1) Prefill CD solver regression ----
        l2p_same = log2phy.clone()
        rc_same = rc.clone()
        # Give expert r0_singles[0] two physical slots BOTH on rank 0.
        e_same, s_same0 = r0_singles[0]
        s_same1 = r0_singles[1][1]
        l2p_same[e_same, 0] = s_same0
        l2p_same[e_same, 1] = s_same1
        rc_same[e_same] = 2
        rs_same = make_route_state(
            l2p_same,
            rc_same,
            world_size=world_size,
            policy=LplbPolicy(algo="prefill", update_every=1, cd_rounds=2, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(min_total_ema=1 << 29)  # run LPLB solver only
        counts_same = [10] * epr
        if rank == 0:
            counts_same[s_same0] = 500
            counts_same[s_same1] = 500
        ring.set_epoch_counts(6, counts_same)
        migrator.launch_fused_step(
            rs_same,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert int(route_state_ema(rs_same)[e_same].item()) == 1000 * 16
        assert all_ranks_equal(rs_same, world_size)

        # ---- 2F-1: Pass 3B Zero-Downtime Recycle-Swap breaks full-redundant-slot deadlock ----
        # Only rc==2 expert is expert 0 on {rank 0 (max_r), rank 1 (above mean)}; cold ranks 2..7
        # have NO rc>=2 victim slot. Pass 3B must recycle expert 0's unused slot on rank 0 by
        # copying a cold rc==1 expert from min_r=2 onto rank 0, then Pass 2+3 migrates rank 0's
        # hot rc==1 expert (e=world_size) onto min_r=2!
        l2p_sw = torch.full((e_log, max_rep), -1, dtype=torch.int32, device=device)
        rc_sw = torch.ones(e_log, dtype=torch.int32, device=device)
        for e in range(e_log):
            r = e % world_size
            l2p_sw[e, 0] = r * epr + (e // world_size)
        l2p_sw[0, 1] = 1 * epr + (epr - 1)
        rc_sw[0] = 2
        rs_sw = make_route_state(
            l2p_sw,
            rc_sw,
            world_size=world_size,
            policy=LplbPolicy(algo="prefill", update_every=1, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            min_total_ema=128,
            elect_interval=1,
            min_skew_streak=1,
            commit_delay=1,
            cooldown_steps=32,
        )
        counts_sw = [0] * epr
        if rank == 0:
            counts_sw[1] = 1000  # hot rc==1 expert e=world_size on rank 0
        elif rank == 1:
            counts_sw[epr - 1] = 900  # expert 0 on rank 1 -> rank 1 above mean
        # Step 1: Pass 3B Recycle-Swap fires (cold rc==1 on min_r=2 -> rank 0 slot 0)
        ring.set_epoch_counts(7, counts_sw)
        migrator.launch_fused_step(
            rs_sw,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        tel_sw = migrator.snapshot_telemetry()
        assert (
            tel_sw["recycle_swaps"] >= 1
        ), f"Test 2F-1 failed: expected recycle_swaps>=1, got {tel_sw}"
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        assert int(migrator.layer_mig_state[0, MIG_F_DST_RANK].item()) == 0
        assert all_ranks_equal(rs_sw, world_size)
        # Step 2: Commit Recycle-Swap (cold expert now rc==2 on {2, 0})
        ring.set_epoch_counts(8, counts_sw)
        migrator.launch_fused_step(
            rs_sw,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        # Step 3..4: Fast swap cooldown expires -> Pass 2+3 migrates hot e=world_size from rank 0 -> rank 2!
        for ep_i in (9, 10):
            ring.set_epoch_counts(ep_i, counts_sw)
            migrator.launch_fused_step(
                rs_sw,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
        torch.cuda.synchronize()
        rc_off_sw = int(rs_sw[4].item())
        assert int(rs_sw[rc_off_sw + world_size].item()) == 2, (
            f"Test 2F-1 failed: hot expert {world_size} did not replicate after Recycle-Swap "
            f"(rc={int(rs_sw[rc_off_sw + world_size].item())})"
        )
        assert all_ranks_equal(rs_sw, world_size)
        migrator.drain(layer_id=0)

        # ---- 2F-2: Decode adaptive 2-way split (em >= 3*sbm_q4 splits; < 3*sbm_q4 stays 1-rep) ----
        l2p_sp = log2phy.clone()
        rc_sp = rc.clone()
        # Pick two distinct experts on rank 0 and replicate both onto rank 1.
        e_med, s_med0 = r0_singles[0]
        e_big, s_big0 = r0_singles[1]
        l2p_sp[e_med, 1] = 1 * epr + (epr - 1)
        rc_sp[e_med] = 2
        l2p_sp[e_big, 1] = 1 * epr + (epr - 2)
        rc_sp[e_big] = 2
        rs_sp = make_route_state(
            l2p_sp,
            rc_sp,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=24),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(min_total_ema=1 << 29)  # LPLB solver only
        counts_sp = [0] * epr
        if rank == 0:
            counts_sp[s_med0] = (
                20  # < 3*24=72 -> strictly single-primary (0 duplicate HBM reads!)
            )
            counts_sp[s_big0] = (
                200  # >= 3*24=72 -> compute-bound mega-hot -> 2-way split!
            )
        ring.set_epoch_counts(11, counts_sp)
        migrator.launch_fused_step(
            rs_sp,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        lut_sp = route_state_lut(rs_sp).cpu()
        med_unique = set(lut_sp[e_med].tolist())
        big_unique = set(lut_sp[e_big].tolist())
        assert (
            len(med_unique) == 1
        ), f"Test 2F-2 failed: medium Decode expert should stay single-primary, got {med_unique}"
        assert (
            len(big_unique) == 2
        ), f"Test 2F-2 failed: mega-hot Decode expert (200 >= 3*24) should 2-way split, got {big_unique}"
        assert all_ranks_equal(rs_sp, world_size)

        # ---- 2F-3: make_route_state_from_phy2log matches make_route_state bit-for-bit ----
        l2p_c, rc_c = log2phy.cpu(), rc.cpu()
        p2l_list = [-1] * (world_size * epr)
        for e in range(e_log):
            for j in range(int(rc_c[e].item())):
                p2l_list[int(l2p_c[e, j].item())] = e
        phy2log_t = torch.tensor(p2l_list, dtype=torch.int32, device=device)
        rs_from_p2l = make_route_state_from_phy2log(
            phy2log_t, e_log, world_size=world_size, max_replicas=max_rep
        )
        rs_ref = make_route_state(log2phy, rc, world_size=world_size)
        # Verify same replica counts and per-expert physical sets
        rc_off_r = int(rs_ref[4].item())
        assert torch.equal(
            rs_from_p2l[rc_off_r : rc_off_r + e_log],
            rs_ref[rc_off_r : rc_off_r + e_log],
        )
        comm.barrier()
    finally:
        ring.close()

    if rank == 0:
        print(
            f"[PASS] Test 2: Fused 8-rank consensus, elect_interval, tie-break, cold-rank, "
            f"Decode HBM-cost & idle filter, stream policy & o0==o1 CD (hot={hot_2a}, vic={vic_2a})",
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
    """Test 3: Dedicated queue_id=2 stays isolated alongside active q=0,1 SDMA traffic."""
    import flydsl.expr as fx
    from mori.ops.mega_moe._vendor.tensor_shim import _run_compiled

    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    r0_singles = [
        (e, int(l2p_cpu[e, 0].item()) % epr)
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 0
    ]
    hot_e, hot_slot = r0_singles[0]
    _hot_e2, hot_slot2 = r0_singles[1]

    probe_mem = comm.alloc_mem(1024)
    probe_win = comm.register_window(probe_mem.ptr, probe_mem.size)
    probe_buf = from_gpu_ptr(probe_mem.ptr, (1024,), torch.uint8)
    probe_buf.fill_(rank + 1)
    comm.barrier()

    ring = _SyntheticPhysCntRing(
        comm, migrator.weight_dev_comm, epr, world_size, device
    )
    try:
        counts = [16] * epr
        if rank == 0:
            counts[hot_slot] = 1200
            counts[hot_slot2] = 1000
        ring.set_epoch_counts(1, counts)
        rs = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            commit_delay=1,
            min_skew_streak=1,
            min_total_ema=128,
            elect_interval=1,
            cooldown_steps=0,
        )
        probe_exe = _build_q01_probe_kernel(rank, world_size)
        st = torch.cuda.current_stream(device)

        # Launch q=2 migration submit, interleave q=0,1 probe traffic, then commit q=2!
        migrator.launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        _run_compiled(
            probe_exe,
            fx.Int64(migrator.weight_dev_comm.ptr),
            fx.Int64(probe_win.handle),
            fx.Int64(0),
            fx.Int64(512),
            fx.Stream(st.cuda_stream),
        )
        migrator.launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        comm.barrier()

        rc_off = int(rs[4].item())
        assert int(rs[rc_off + hot_e].item()) == 2
        prev_rank = (rank - 1) % world_size
        assert torch.all(probe_buf[512:1024] == (prev_rank + 1))
    finally:
        ring.close()
        probe_win.close()
        probe_mem.close()

    if rank == 0:
        print(
            f"[PASS] Test 3: Queue isolation (q={migrator.queue_id} fused direct-IPC alongside q=0,1)",
            flush=True,
        )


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
    """Test 4: Fused direct-IPC overlap timing (unhidden vs +2ms bubble) & CUDA Graph replay (3x)."""
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    r0_singles = [
        (e, int(l2p_cpu[e, 0].item()) % epr)
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 0
    ]
    hot_e, hot_slot = r0_singles[0]
    _hot_e2, hot_slot2 = r0_singles[1]

    ring = _SyntheticPhysCntRing(
        comm, migrator.weight_dev_comm, epr, world_size, device
    )
    try:
        counts = [16] * epr
        if rank == 0:
            counts[hot_slot] = 1200
            counts[hot_slot2] = 1000
        ring.set_epoch_counts(1, counts)
        rs_init = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
        )
        rs = rs_init.clone()
        migrator.set_policy(
            commit_delay=1,
            min_skew_streak=1,
            min_total_ema=128,
            elect_interval=1,
            cooldown_steps=0,
        )

        # Warmup 2 iterations
        for _ in range(2):
            rs.copy_(rs_init)
            _reset_migrator_state(migrator)
            for _s in range(2):
                migrator.launch_fused_step(
                    rs,
                    layer_id=0,
                    p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                    expected_ptr=ring.expected.data_ptr(),
                    phys_cnt_stride=ring.stride,
                    slot_direct=True,
                )
        torch.cuda.synchronize()
        comm.barrier()

        # Unhidden fused elect+submit+commit
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        raw_us = []
        for _ in range(iters):
            rs.copy_(rs_init)
            _reset_migrator_state(migrator)
            torch.cuda.synchronize()
            comm.barrier()
            ev0.record()
            migrator.launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
            migrator.launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
            ev1.record()
            torch.cuda.synchronize()
            raw_us.append(ev0.elapsed_time(ev1) * 1000.0)

        # Overlapped with 2 ms compute bubble between submit step and commit step
        sub_us, com_us = [], []
        ev2, ev3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        for _ in range(iters):
            rs.copy_(rs_init)
            _reset_migrator_state(migrator)
            torch.cuda.synchronize()
            comm.barrier()
            ev0.record()
            migrator.launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
            ev1.record()
            gpu_busy_wait_us(2000.0)
            ev2.record()
            migrator.launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
            ev3.record()
            torch.cuda.synchronize()
            sub_us.append(ev0.elapsed_time(ev1) * 1000.0)
            com_us.append(ev2.elapsed_time(ev3) * 1000.0)

        # Report median across iterations from rank 0
        raw_med = sorted(raw_us)[len(raw_us) // 2]
        sub_med = sorted(sub_us)[len(sub_us) // 2]
        com_med = sorted(com_us)[len(com_us) // 2]
        total_bytes = sum(migrator.expert_byte_sizes)
        bw_gbs = (total_bytes / 1e9) / (raw_med / 1e6)

        # CUDA Graph capture & 3x replay of fused step pair
        cap_st = torch.cuda.Stream(device=device)
        g = torch.cuda.CUDAGraph()
        rs.copy_(rs_init)
        _reset_migrator_state(migrator)
        torch.cuda.synchronize()
        comm.barrier()
        with torch.cuda.graph(g, stream=cap_st):
            migrator.launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
                stream=cap_st,
            )
            migrator.launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
                stream=cap_st,
            )
        rc_off = int(rs[4].item())
        for _ in range(3):
            rs.copy_(rs_init)
            _reset_migrator_state(migrator)
            torch.cuda.synchronize()
            comm.barrier()
            g.replay()
            torch.cuda.synchronize()
            comm.barrier()
            assert int(rs[rc_off + hot_e].item()) == 2
            assert all_ranks_equal(rs, world_size)
    finally:
        ring.close()

    if rank == 0:
        print(
            f"[PERF] Expert payload={total_bytes / (1024**2):.2f} MiB (staging window=0.00 MiB/GPU)\n"
            f"       Raw unhidden fused elect+submit+commit : {raw_med:.1f} us ({bw_gbs:.2f} GB/s)\n"
            f"       Exposed fused elect+submit             : {sub_med:.1f} us\n"
            f"       Exposed fused commit (+2ms)            : {com_med:.1f} us",
            flush=True,
        )
        print(
            "[PASS] Test 4: Fused async overlap timing & CUDA Graph capture/replay (3x)",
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

            # P1: MegaMoeOp must reject missing / unregistered / wrong-weights layer_id on host!
            rs_chk = make_route_state(log2phy, rc, world_size=world_size)
            x_chk = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
            wts_chk = torch.zeros((1, topk), dtype=torch.float32, device=device)
            ids_chk = torch.full((1, topk), -1, dtype=torch.int32, device=device)
            try:
                op(
                    x_chk,
                    wts_chk,
                    ids_chk,
                    expert_weights=w,
                    max_tokens=1,
                    route_state=rs_chk,
                    migrator=mig,
                )
                raise AssertionError(
                    "MegaMoeOp must require layer_id when migrator is passed"
                )
            except ValueError:
                pass
            try:
                op(
                    x_chk,
                    wts_chk,
                    ids_chk,
                    expert_weights=w,
                    max_tokens=1,
                    route_state=rs_chk,
                    migrator=mig,
                    layer_id=99,
                )
                raise AssertionError("MegaMoeOp must reject out-of-range layer_id")
            except ValueError:
                pass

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

                # ---- 6D: Race-free aux_stream 2-layer HIP Graph capture & 16x replay ----
                with AsyncExpertMigrator(
                    comm,
                    num_layers=2,
                    epr=epr,
                    world_size=world_size,
                    expert_byte_sizes=mig_c.expert_byte_sizes,
                    queue_id=2,
                    device=device,
                ) as mig_d:
                    mig_d.register_layer(0, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                    mig_d.register_layer(1, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                    mig_d.set_policy(
                        min_total_ema=1 << 29,
                        elect_interval=4,
                        min_skew_streak=1,
                        commit_delay=1,
                    )
                    aux_st = torch.cuda.Stream(device=device)
                    mig_d.set_aux_stream(aux_st)
                    rs_d0 = make_route_state(
                        log2phy,
                        rc,
                        world_size=world_size,
                        policy=LplbPolicy(
                            algo="decode", update_every=1, ema_shift=0, sbm=24
                        ),
                    )
                    rs_d1 = make_route_state(
                        log2phy,
                        rc,
                        world_size=world_size,
                        policy=LplbPolicy(
                            algo="decode", update_every=1, ema_shift=0, sbm=24
                        ),
                    )
                    # Warmup + capture 2 layers (L0 forks aux_stream, L1 joins aux_stream before MegaMoeOp
                    # and runs inline on main stream so endCapture needs zero extra user calls!).
                    cap_d = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(cap_d):
                        for _ in range(2):
                            op(
                                x_s,
                                wts_s,
                                ids_log_s,
                                expert_weights=w_c,
                                max_tokens=T_small,
                                route_state=rs_d0,
                                route_mode="decode",
                                migrator=mig_d,
                                layer_id=0,
                            )
                            op(
                                x_s,
                                wts_s,
                                ids_log_s,
                                expert_weights=w_c,
                                max_tokens=T_small,
                                route_state=rs_d1,
                                route_mode="decode",
                                migrator=mig_d,
                                layer_id=1,
                            )
                    cap_d.synchronize()
                    comm.barrier()
                    g_6d = torch.cuda.CUDAGraph()
                    with torch.cuda.stream(cap_d):
                        g_6d.capture_begin()
                        op(
                            x_s,
                            wts_s,
                            ids_log_s,
                            expert_weights=w_c,
                            max_tokens=T_small,
                            route_state=rs_d0,
                            route_mode="decode",
                            migrator=mig_d,
                            layer_id=0,
                        )
                        op(
                            x_s,
                            wts_s,
                            ids_log_s,
                            expert_weights=w_c,
                            max_tokens=T_small,
                            route_state=rs_d1,
                            route_mode="decode",
                            migrator=mig_d,
                            layer_id=1,
                        )
                        g_6d.capture_end()
                    cap_d.synchronize()
                    comm.barrier()
                    with torch.cuda.stream(cap_d):
                        for _ in range(16):
                            g_6d.replay()
                    cap_d.synchronize()
                    comm.barrier()
                    assert all_ranks_equal(
                        rs_d0, world_size
                    ), "6D aux_stream CG L0 diverged!"
                    assert all_ranks_equal(
                        rs_d1, world_size
                    ), "6D aux_stream CG L1 diverged!"
                    assert (
                        int(rs_d0[7].item()) >= 18
                    ), f"6D L0 step_count={int(rs_d0[7].item())}"
                    assert (
                        int(rs_d1[7].item()) >= 18
                    ), f"6D L1 step_count={int(rs_d1[7].item())}"
            finally:
                pass

            # ---- 6E: Pure single-stream 1-launch route(L)+fused(L-1) HIP Graph replay ----
            exp_sizes_6e = tuple(
                int(t.numel() * t.element_size() // epr)
                for t in (w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
            )
            with AsyncExpertMigrator(
                comm,
                num_layers=2,
                epr=epr,
                world_size=world_size,
                expert_byte_sizes=exp_sizes_6e,
                queue_id=2,
                device=device,
            ) as mig_e:
                mig_e.register_layer(0, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                mig_e.register_layer(1, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                mig_e.set_policy(
                    min_total_ema=1,
                    skew_num=11,
                    skew_den=10,
                    min_ratio_num=11,
                    min_ratio_den=10,
                    cooldown_steps=4,
                    elect_interval=4,
                    min_skew_streak=1,
                    commit_delay=1,
                )
                mig_e.set_defer_to_next_route(True)
                rs_e0 = make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(
                        algo="decode", update_every=1, ema_shift=0, sbm=24
                    ),
                )
                rs_e1 = make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(
                        algo="decode", update_every=1, ema_shift=0, sbm=24
                    ),
                )
                out_e0 = torch.empty(
                    (T_small, hidden), dtype=torch.bfloat16, device=device
                )
                out_e1 = torch.empty(
                    (T_small, hidden), dtype=torch.bfloat16, device=device
                )
                cap_e = torch.cuda.Stream(device=device)
                with torch.cuda.stream(cap_e):
                    for _ in range(2):
                        op(
                            x_s,
                            wts_s,
                            ids_log_s,
                            expert_weights=w_c,
                            out=out_e0,
                            max_tokens=T_small,
                            route_state=rs_e0,
                            route_mode="decode",
                            migrator=mig_e,
                            layer_id=0,
                        )
                        assert (
                            mig_e.has_pending_fused()
                        ), "6E expected L0 fused deferred"
                        op(
                            x_s,
                            wts_s,
                            ids_log_s,
                            expert_weights=w_c,
                            out=out_e1,
                            max_tokens=T_small,
                            route_state=rs_e1,
                            route_mode="decode",
                            migrator=mig_e,
                            layer_id=1,
                        )
                        assert (
                            not mig_e.has_pending_fused()
                        ), "6E expected L1 inline flush"
                cap_e.synchronize()
                comm.barrier()
                g_6e = torch.cuda.CUDAGraph()
                with torch.cuda.stream(cap_e):
                    g_6e.capture_begin()
                    op(
                        x_s,
                        wts_s,
                        ids_log_s,
                        expert_weights=w_c,
                        out=out_e0,
                        max_tokens=T_small,
                        route_state=rs_e0,
                        route_mode="decode",
                        migrator=mig_e,
                        layer_id=0,
                    )
                    op(
                        x_s,
                        wts_s,
                        ids_log_s,
                        expert_weights=w_c,
                        out=out_e1,
                        max_tokens=T_small,
                        route_state=rs_e1,
                        route_mode="decode",
                        migrator=mig_e,
                        layer_id=1,
                    )
                    g_6e.capture_end()
                assert (
                    not mig_e.has_pending_fused()
                ), "6E capture left dangling pending fused"
                cap_e.synchronize()
                comm.barrier()
                with torch.cuda.stream(cap_e):
                    for _ in range(16):
                        g_6e.replay()
                cap_e.synchronize()
                comm.barrier()
                # Reference check: standalone fast_eplb_route + op on final rs_e1 must match out_e1
                out_e1_ref = op(
                    x_s,
                    wts_s,
                    ids_log_s,
                    expert_weights=w_c,
                    max_tokens=T_small,
                    route_state=rs_e1,
                    route_mode="decode",
                )
                torch.cuda.synchronize()
                comm.barrier()
                rel_6e = (
                    (out_e1.float() - out_e1_ref.float()).norm()
                    / out_e1_ref.float().norm().clamp(min=1e-6)
                ).item()
                assert (
                    rel_6e == 0.0
                ), f"6E single-launch route+fused mismatch: rel_l2={rel_6e:.2e}"
                assert all_ranks_equal(rs_e0, world_size), "6E defer CG L0 diverged!"
                assert all_ranks_equal(rs_e1, world_size), "6E defer CG L1 diverged!"
                assert (
                    int(rs_e0[7].item()) >= 18
                ), f"6E L0 step_count={int(rs_e0[7].item())}"
                assert (
                    int(rs_e1[7].item()) >= 18
                ), f"6E L1 step_count={int(rs_e1[7].item())}"
                tel_6e = mig_e.snapshot_telemetry()

            # ---- 6F: Post-step outside-CG 3-stage step_layer() pipeline (zero migrator in CG) ----
            with AsyncExpertMigrator(
                comm,
                world_size=world_size,
                epr=epr,
                num_layers=2,
                expert_byte_sizes=exp_sizes_6e,
                queue_id=2,
                device=device,
            ) as mig_f:
                mig_f.register_layer(0, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                mig_f.register_layer(1, w_c.w1, w_c.w1_scale, w_c.w2, w_c.w2_scale)
                mig_f.set_policy(
                    min_total_ema=1,
                    skew_num=11,
                    skew_den=10,
                    min_ratio_num=11,
                    min_ratio_den=10,
                    cooldown_steps=4,
                    elect_interval=1,
                    min_skew_streak=1,
                    commit_delay=1,
                )
                rs_f0 = make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(
                        algo="decode", update_every=1, ema_shift=0, sbm=64
                    ),
                )
                rs_f1 = make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    policy=LplbPolicy(
                        algo="decode", update_every=1, ema_shift=0, sbm=64
                    ),
                )
                out_f0 = torch.empty(
                    (T_small, hidden), dtype=torch.bfloat16, device=device
                )
                out_f1 = torch.empty(
                    (T_small, hidden), dtype=torch.bfloat16, device=device
                )
                cap_f = torch.cuda.Stream(device=device)
                with torch.cuda.stream(cap_f):
                    mig_f.warmup_post_step(stream=cap_f)
                    for _ in range(2):
                        op(
                            x_s,
                            wts_s,
                            ids_log_s,
                            expert_weights=w_c,
                            out=out_f0,
                            max_tokens=T_small,
                            route_state=rs_f0,
                            route_mode="decode",
                        )
                        op(
                            x_s,
                            wts_s,
                            ids_log_s,
                            expert_weights=w_c,
                            out=out_f1,
                            max_tokens=T_small,
                            route_state=rs_f1,
                            route_mode="decode",
                        )
                cap_f.synchronize()
                comm.barrier()
                g_6f = torch.cuda.CUDAGraph()
                with torch.cuda.stream(cap_f):
                    g_6f.capture_begin()
                    op(
                        x_s,
                        wts_s,
                        ids_log_s,
                        expert_weights=w_c,
                        out=out_f0,
                        max_tokens=T_small,
                        route_state=rs_f0,
                        route_mode="decode",
                    )
                    op(
                        x_s,
                        wts_s,
                        ids_log_s,
                        expert_weights=w_c,
                        out=out_f1,
                        max_tokens=T_small,
                        route_state=rs_f1,
                        route_mode="decode",
                    )
                    g_6f.capture_end()
                cap_f.synchronize()
                comm.barrier()
                rss_f = (rs_f0, rs_f1)
                with torch.cuda.stream(cap_f):
                    for step_f in range(16):
                        g_6f.replay()
                        if step_f >= 2:
                            plid2 = (step_f - 2) % 2
                            mig_f.step_layer(
                                rss_f[plid2],
                                layer_id=plid2,
                                allow_elect=False,
                                stream=cap_f,
                            )
                        if step_f >= 1:
                            plid1 = (step_f - 1) % 2
                            mig_f.step_layer(
                                rss_f[plid1],
                                layer_id=plid1,
                                allow_elect=False,
                                stream=cap_f,
                            )
                        lid0 = step_f % 2
                        mig_f.step_layer(
                            rss_f[lid0],
                            layer_id=lid0,
                            allow_elect=True,
                            stream=cap_f,
                        )
                cap_f.synchronize()
                comm.barrier()
                out_f1_ref = op(
                    x_s,
                    wts_s,
                    ids_log_s,
                    expert_weights=w_c,
                    max_tokens=T_small,
                    route_state=rs_f1,
                    route_mode="decode",
                )
                torch.cuda.synchronize()
                comm.barrier()
                rel_6f = (
                    (out_f1.float() - out_f1_ref.float()).norm()
                    / out_f1_ref.float().norm().clamp(min=1e-6)
                ).item()
                assert (
                    rel_6f == 0.0
                ), f"6F post-step step_layer mismatch: rel_l2={rel_6f:.2e}"
                assert all_ranks_equal(rs_f0, world_size), "6F post-step L0 diverged!"
                assert all_ranks_equal(rs_f1, world_size), "6F post-step L1 diverged!"
                assert (
                    int(rs_f0[7].item()) == 18
                ), f"6F L0 step_count={int(rs_f0[7].item())} (step_layer must not bump st[7])"
                assert (
                    int(rs_f1[7].item()) == 19
                ), f"6F L1 step_count={int(rs_f1[7].item())} (18 CG + 1 ref)"
                tel_6f = mig_f.snapshot_telemetry()
                assert (
                    int(tel_6f["commit_active"]) > 0
                ), f"6F expected >=1 post-step commit, got {tel_6f}"

            if rank == 0:
                print(
                    f"[PASS] Test 6: MegaMoeOp E2E (6A delayed-rank CG rel_l2_hot={rel_hot:.2e}, "
                    f"commits={int(tel_6a['commit_active'])}; "
                    f"6B 2-pass big ema[e_a]={int(ema_after_big[e_a])}, ema[e_b]={int(ema_after_big[e_b])}, "
                    f"shared-state auto steps={step_after_small}; "
                    f"6C direct update_every=4 elect_interval=4 16x no-barrier delayed-dst={dst_rank_6c} "
                    f"rel_l2_hot={rel_hot_c:.2e}, elect->first_use(3 steps)={elect_to_first_use_us:.1f}us, "
                    f"commit_wait={tel_6c_after['commit_wait_avg_us']:.1f}us; "
                    f"6D aux_cg steps={int(rs_d0[7].item())}/{int(rs_d1[7].item())}; "
                    f"6E defer_1launch_cg rel_l2={rel_6e:.2e}, steps={int(rs_e0[7].item())}/{int(rs_e1[7].item())}, "
                    f"commits={int(tel_6e['commit_active'])}; "
                    f"6F post_step_cg rel_l2={rel_6f:.2e}, steps={int(rs_f0[7].item())}/{int(rs_f1[7].item())}, "
                    f"commits={int(tel_6f['commit_active'])})",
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
            num_layers=2,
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


def test_async_sdma_eplb_small() -> None:
    """Pytest entry point: launch the 8-rank fused direct-IPC EPLB suite (--small)."""
    import pathlib
    import subprocess
    import sys

    import pytest

    if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
        pytest.skip("Async SDMA EPLB test requires 8 ROCm GPUs")

    env = os.environ.copy()
    env["MORI_ENABLE_SDMA"] = "1"
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=8",
        str(pathlib.Path(__file__).resolve()),
        "--small",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert (
        res.returncode == 0
    ), f"torchrun failed (rc={res.returncode}):\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
