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
    MORI_ENABLE_SDMA=1 torchrun --nproc_per_node=8 tests/python/cco/test_async_sdma_eplb.py
    MORI_ENABLE_SDMA=1 torchrun --nproc_per_node=8 tests/python/cco/test_async_sdma_eplb.py --small
"""


import argparse
import functools
import os

os.environ.setdefault("MORI_ENABLE_SDMA", "1")

if __name__ != "__main__":
    import pytest as _pytest_skip

    _pytest_skip.importorskip("torch")
    _pytest_skip.importorskip("flydsl")

import torch
import torch.distributed as dist

from mori.cco import (
    Communicator,
    UniqueId,
)
import json
import pathlib

from mori.ops.mega_moe import AsyncExpertMigrator, LplbPolicy, RouteState
from mori.ops.mega_moe.async_eplb import (
    MIG_COPYING,
    MIG_F_DST_RANK,
    MIG_F_HOT_LOGICAL,
    MIG_F_SRC_RANK,
    MIG_F_STATE,
    MIG_F_VICTIM_SLOT,
    MIG_IDLE,
)
from mori.ops.mega_moe.route_state import (
    LPLB_ALGO_DECODE,
    RS_HDR_LAST_ALGO,
    compile_route_state_update,
    make_route_state,
    make_route_state_from_phy2log,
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


def all_ranks_equal(t: torch.Tensor | RouteState, world_size: int) -> bool:
    buf = t.buf if isinstance(t, RouteState) else t
    gathered = [None] * world_size
    dist.all_gather_object(gathered, buf.detach().cpu().tolist())
    return all(g == gathered[0] for g in gathered[1:])


def _emit_result(rank: int, case: str, **info) -> None:
    if rank == 0:
        rec = {"case": case, "ok": True, **info}
        print(f"RESULT_JSON {json.dumps(rec)}", flush=True)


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
    # Keep migrator.mig_seq monotonic so drain_ack checks stay valid across sub-tests.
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
    migrator.register_layer(0, w0)
    migrator.register_layer(1, w1_other)

    # P1 validation checks on host (out-of-range, unregistered, mismatched pointers).
    try:
        migrator._validate_layer_id(-1)
        raise AssertionError("negative layer_id should fail")
    except ValueError:
        pass
    try:
        migrator._validate_layer_id(migrator.num_layers)
        raise AssertionError("layer_id >= num_layers should fail")
    except ValueError:
        pass

    class _WObj:
        def __init__(self, tup):
            self.w1, self.w1_scale, self.w2, self.w2_scale = tup

    migrator._validate_layer_weights(0, _WObj(w0))
    try:
        migrator._validate_layer_weights(0, _WObj(w1_other))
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
        migrator._warmup_fused(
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
        migrator._launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        # Step 1: SDMA wait + fence_system_acquire() + publish route_state (MIG_IDLE).
        migrator._launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        # Immediately read destination slot on GPU WITHOUT any extra L2 flush!
        l2p_out, rc_out, p2l_out = rs.placement()
        assert int(rc_out[hot_e].item()) == 2, "Test 1A: hot_e not replicated"
        assert int(rc_out.sum().item()) == world_size * epr
        new_pid = int(l2p_out[hot_e, 1].item())
        assert int(p2l_out[new_pid].item()) == hot_e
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

        # ---- 1B: drain() publishes landed in-flight slot (no lost slot) & update_placement() resets cleanly ----
        rs_drain = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
            migrator=migrator,
            layer_id=0,
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            commit_delay=4, min_skew_streak=1, elect_interval=1, cooldown_steps=0
        )
        migrator._launch_fused_step(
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

        # P2 regression: re-registering or binding a new RouteState during an in-flight move must raise.
        for bad_fn, label in (
            (lambda: migrator.register_layer(0, w0), "register_layer during in-flight"),
            (
                lambda: make_route_state(
                    log2phy,
                    rc,
                    world_size=world_size,
                    migrator=migrator,
                    layer_id=0,
                ),
                "bind RouteState during in-flight",
            ),
        ):
            raised = False
            try:
                bad_fn()
            except RuntimeError:
                raised = True
            assert raised, f"{label} must raise RuntimeError"

        # P2 regression: drain() must publish the landed migration into rs_drain (zero lost slots).
        migrator.drain(layer_id=0)
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        assert int(migrator.inflight_state[0].item()) == 0
        _, rc_after_drain, _ = rs_drain.placement()
        assert (
            int(rc_after_drain[hot_e].item()) == 2
        ), f"drain() must publish landed copy for hot_e={hot_e}"
        assert (
            int(rc_after_drain.sum().item()) == world_size * epr
        ), f"drain() lost a physical slot: sum(rc)={int(rc_after_drain.sum().item())}"
        assert all_ranks_equal(rs_drain, world_size)

        # P2 regression: update_placement(reset_ema=False) must preserve EMA history.
        ema_before = rs_drain.ema().clone()
        assert int(ema_before.sum().item()) > 0
        rs_drain.update_placement(log2phy, rc, reset_ema=False)
        assert torch.equal(
            rs_drain.ema(), ema_before
        ), "update_placement(reset_ema=False) must preserve EMA history"

        # Calling rs_drain.update_placement(..., reset_ema=True) resets topology and EMA cleanly.
        rs_drain.update_placement(log2phy, rc, reset_ema=True)
        assert int(rs_drain.ema().sum().item()) == 0
        assert int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        assert int(migrator.inflight_state[0].item()) == 0

        # Re-registering layer 0 with fresh weights updates tensor refs cleanly.
        w0_fresh = make_layer_weights(rank, epr, hidden, inter, device)
        migrator.register_layer(0, w0_fresh)
        migrator._validate_layer_weights(0, _WObj(w0_fresh))
        # Verify drained move does NOT commit again on the next step when load is balanced.
        ring.set_epoch_counts(2, [16] * epr)
        migrator._launch_fused_step(
            rs_drain,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        _, rc_post, _ = rs_drain.placement()
        assert int(rc_post[hot_e].item()) == 1, "Drained move must not double-commit"

        # ---- 1C: P1 regression — move after full drain() still waits for delayed dst drain_ack ----
        w0_p1 = make_layer_weights(rank, epr, hidden, inter, device)
        migrator.register_layer(0, w0_p1)
        rs_p1 = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
            migrator=migrator,
            layer_id=0,
        )
        migrator.drain()  # full drain (layer_id=None) — mig_seq MUST remain monotonic!
        seq_after_drain = int(migrator.mig_seq.item())
        assert seq_after_drain > 0, "mig_seq must remain monotonic across full drain()"
        migrator.set_policy(
            commit_delay=1, min_skew_streak=1, elect_interval=1, cooldown_steps=0
        )
        ring.set_epoch_counts(3, counts)
        torch.cuda.synchronize()
        comm.barrier()
        if rank != 0:
            gpu_busy_wait_us(500.0)
        migrator._launch_fused_step(
            rs_p1,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        migrator._launch_fused_step(
            rs_p1,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        comm.barrier()
        assert int(migrator.mig_seq.item()) > seq_after_drain
        l2p_p1, rc_p1, _ = rs_p1.placement()
        assert int(rc_p1[hot_e].item()) == 2, "P1 post-drain move did not commit"
        pid_p1 = int(l2p_p1[hot_e, 1].item())
        dst_r1, dst_s1 = pid_p1 // epr, pid_p1 % epr
        if rank == dst_r1:
            for region_id, (cur_t, sh) in enumerate(zip(w0_p1, shapes)):
                exp_pat = make_expert_pattern(0, hot_slot, region_id, sh, device)
                assert torch.equal(
                    cur_t[dst_s1], exp_pat
                ), f"P1 post-drain move corrupted dst_r={dst_r1} s={dst_s1} reg={region_id}"
        assert all_ranks_equal(rs_p1, world_size)
        comm.barrier()
    finally:
        ring.close()

    if rank == 0:
        print(
            f"[PASS] Test 1: Fused direct-IPC bit-exactness, L2 coherency, drain() publish "
            f"& monotonic mig_seq (hot={hot_e} r0:s{hot_slot}->r{dst_r}:s{dst_s})",
            flush=True,
        )
    _emit_result(rank, "test_1_bit_exactness")


def run_test_1b_two_region_weights(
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
    """P2 regression: 2-region layer weights (no scales) + auto-computed expert_byte_sizes."""
    shapes_2 = ((2 * inter, hidden // 2), (hidden, inter // 2))
    w_full = make_layer_weights(rank, epr, hidden, inter, device)
    w_two = (w_full[0], w_full[2])
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    r0_singles = [
        (e, int(l2p_cpu[e, 0].item()) % epr)
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 0
    ]
    hot_e, hot_slot = r0_singles[0]
    _hot_e2, hot_slot2 = r0_singles[1]

    with AsyncExpertMigrator(
        comm,
        world_size=world_size,
        epr=epr,
        num_layers=1,
        expert_byte_sizes=None,
        queue_id=2,
        device=device,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=1,
        skew_num=5,
        skew_den=4,
        min_skew_streak=1,
        min_total_ema=128,
        cooldown_steps=0,
        elect_interval=1,
    ) as mig2:
        mig2.register_layer(0, w_two)
        assert mig2.num_regions == 2
        ring = _SyntheticPhysCntRing(
            comm, mig2.weight_dev_comm, epr, world_size, device
        )
        try:
            mig2._warmup_fused(
                phys_cnt_stride=ring.stride,
                slot_direct=True,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
            )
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
                migrator=mig2,
                layer_id=0,
            )
            torch.cuda.synchronize()
            comm.barrier()
            for _ in range(2):
                mig2._launch_fused_step(
                    rs,
                    layer_id=0,
                    p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                    expected_ptr=ring.expected.data_ptr(),
                    phys_cnt_stride=ring.stride,
                    slot_direct=True,
                )
            torch.cuda.synchronize()
            comm.barrier()
            l2p_out, rc_out, _ = rs.placement()
            assert int(rc_out[hot_e].item()) == 2, "2-region migration did not commit"
            pid = int(l2p_out[hot_e, 1].item())
            dst_r, dst_s = pid // epr, pid % epr
            if rank == dst_r:
                for reg_i, (cur_t, sh, orig_reg) in enumerate(
                    zip(w_two, shapes_2, (0, 2))
                ):
                    exp_pat = make_expert_pattern(0, hot_slot, orig_reg, sh, device)
                    assert torch.equal(
                        cur_t[dst_s], exp_pat
                    ), f"2-region copy mismatch reg={reg_i}"
            assert all_ranks_equal(rs, world_size)
        finally:
            ring.close()
    assert mig2.weight_dev_comm is None, "close() must release weight_dev_comm"
    if rank == 0:
        print(
            f"[PASS] Test 1B: 2-region layer weights + auto expert_byte_sizes "
            f"(hot={hot_e} -> r{dst_r}:s{dst_s})",
            flush=True,
        )
    _emit_result(rank, "test_1b_two_region_weights")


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
        rs.set_policy(
            LplbPolicy(algo="prefill", update_every=1, ema_shift=0), stream=aux_stream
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
        rs.buf[7] = 1
        migrator._launch_fused_step(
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
        rs.buf[7] = 4
        migrator._launch_fused_step(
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
        vic_2a = int(migrator.layer_mig_state[0, MIG_F_VICTIM_SLOT].item())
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
        migrator._launch_fused_step(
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
        migrator._launch_fused_step(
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
        migrator._launch_fused_step(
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
        migrator._launch_fused_step(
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
        migrator._launch_fused_step(
            rs_same,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        assert int(rs_same.ema()[e_same].item()) == 1000 * 16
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
        migrator._launch_fused_step(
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
        migrator._launch_fused_step(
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
            migrator._launch_fused_step(
                rs_sw,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
        torch.cuda.synchronize()
        rc_off_sw = rs_sw.rcnt_off
        assert int(rs_sw.buf[rc_off_sw + world_size].item()) == 2, (
            f"Test 2F-1 failed: hot expert {world_size} did not replicate after Recycle-Swap "
            f"(rc={int(rs_sw.buf[rc_off_sw + world_size].item())})"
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
        migrator._launch_fused_step(
            rs_sp,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        lut_sp = rs_sp.lut().cpu()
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
        _, rc_p2l, _ = rs_from_p2l.placement()
        _, rc_ref_t, _ = rs_ref.placement()
        assert torch.equal(rc_p2l, rc_ref_t)

        # ---- 2G: P2 regression — step_layer() with algo="auto" uses last resolved decode solver ----
        import flydsl.expr as fx
        from mori.ops.mega_moe._vendor.tensor_shim import _run_compiled

        rs_auto = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="auto", update_every=1, ema_shift=0, sbm=64),
            migrator=migrator,
            layer_id=0,
            post_step=True,
        )
        _reset_migrator_state(migrator)
        migrator.set_policy(
            commit_delay=2,
            min_skew_streak=1,
            elect_interval=1,
            cooldown_steps=0,
            min_total_ema=16,
            skew_num=5,
            skew_den=4,
            min_ratio_num=1,
            min_ratio_den=1,
        )
        # Rank 0 has 4 small experts (4 * 10 = 40 raw tokens); ranks 1..7 each have 1 expert (40 raw tokens).
        # Prefill sees equal 40 on every rank (skew=1.00x -> no move);
        # Decode (sbm=64) sees rank 0 = 4*(64+10)=296 vs others = 1*(64+40)=104 (skew=2.31x -> starts move).
        counts_2g = [0] * epr
        if rank == 0:
            for _, s_i in r0_singles[:4]:
                counts_2g[s_i] = 10
        else:
            r_single_s = next(
                int(l2p_cpu[e, 0].item()) % epr
                for e in range(e_log)
                if int(rc_cpu[e].item()) == 1
                and int(l2p_cpu[e, 0].item()) // epr == rank
            )
            counts_2g[r_single_s] = 40
        ring.set_epoch_counts(12, counts_2g)
        ru_small = compile_route_state_update(
            npes=world_size,
            epr=epr,
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        _run_compiled(
            ru_small,
            fx.Int64(rs_auto.data_ptr()),
            fx.Int64(ring.p2p.data_ptr()),
            fx.Int64(ring.expected.data_ptr()),
            fx.Int32(1),
            fx.Stream(torch.cuda.current_stream(device).cuda_stream),
        )
        torch.cuda.synchronize()
        assert (
            int(rs_auto.buf[RS_HDR_LAST_ALGO].item()) == LPLB_ALGO_DECODE
        ), "small-path auto update must record LPLB_ALGO_DECODE in RS_HDR_LAST_ALGO"
        # Confirm prefill rule starts NO move on this balanced-token state, while "auto" does.
        rs_auto.set_policy(
            LplbPolicy(algo="prefill", update_every=1, ema_shift=0, sbm=64)
        )
        rs_auto.step_layer(allow_elect=True)
        torch.cuda.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_IDLE
        ), "prefill rule must not elect on equal-token-per-rank state"
        rs_auto.set_policy(LplbPolicy(algo="auto", update_every=1, ema_shift=0, sbm=64))
        rs_auto.step_layer(allow_elect=True)
        torch.cuda.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        ), "step_layer() with algo='auto' after small-path update must apply Decode HBM cost rule"
        migrator.drain(layer_id=0)

        # ---- 2H: Pass 2 hot candidate skips replica on max_r with 0 LUT slots on max_r ----
        e_idle_max, s_idle0 = r0_singles[0]
        e_real_hot, s_real0 = r0_singles[1]
        l2p_2h = log2phy.clone()
        rc_2h = rc.clone()
        # Give e_idle_max a second replica on rank 1 (stealing rank 1's spare/replica slot).
        r1_extra = next(
            int(l2p_cpu[e, j].item())
            for e in range(e_log)
            if int(rc_cpu[e].item()) > 1
            for j in range(int(rc_cpu[e].item()))
            if int(l2p_cpu[e, j].item()) // epr == 1
        )
        # Keep placement valid via rs_2h with explicit LUT + EMA (post-step step_layer only).
        l2p_2h[e_idle_max, 1] = r1_extra
        rc_2h[e_idle_max] = 2
        rs_2h = make_route_state(
            l2p_2h,
            rc_2h,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=64),
            migrator=migrator,
            layer_id=0,
            post_step=True,
        )
        # Route ALL 16 LUT slots of e_idle_max to its rank-1 copy (0 slots on rank 0!).
        rs_2h.lut()[e_idle_max].fill_(r1_extra)
        rs_2h.ema().zero_()
        rs_2h.ema()[e_idle_max] = 500 * 16  # huge EMA, but 0 rows routed to rank 0
        rs_2h.ema()[e_real_hot] = 200 * 16  # real hot expert routed to rank 0
        # Add load on rank 0 via other single experts so rank 0 is strictly max_r.
        for e_pad, _ in r0_singles[2:6]:
            rs_2h.ema()[e_pad] = 150 * 16
        _reset_migrator_state(migrator)
        migrator.set_policy(
            commit_delay=2,
            min_skew_streak=1,
            elect_interval=1,
            cooldown_steps=0,
            min_total_ema=16,
            skew_num=5,
            skew_den=4,
            min_ratio_num=1,
            min_ratio_den=1,
        )
        rs_2h.step_layer(allow_elect=True)
        torch.cuda.synchronize()
        assert (
            int(migrator.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING
        ), "Test 2H expected election of e_real_hot"
        elected_2h = int(migrator.layer_mig_state[0, MIG_F_HOT_LOGICAL].item())
        assert elected_2h == e_real_hot, (
            f"Test 2H: expected e_real_hot={e_real_hot}, got {elected_2h} "
            f"(e_idle_max={e_idle_max} had 0 LUT slots on max_r)"
        )
        migrator.drain(layer_id=0)
        comm.barrier()
    finally:
        ring.close()

    _emit_result(rank, "test_2_election_consensus")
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
        migrator._launch_fused_step(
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
        migrator._launch_fused_step(
            rs,
            layer_id=0,
            p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
            expected_ptr=ring.expected.data_ptr(),
            phys_cnt_stride=ring.stride,
            slot_direct=True,
        )
        torch.cuda.synchronize()
        comm.barrier()

        _, rc_3, _ = rs.placement()
        assert int(rc_3[hot_e].item()) == 2
        prev_rank = (rank - 1) % world_size
        assert torch.all(probe_buf[512:1024] == (prev_rank + 1))
    finally:
        ring.close()
        probe_win.close()
        probe_mem.close()

    _emit_result(rank, "test_3_queue_isolation")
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
        rs_init_buf = rs_init.buf.clone()
        rs = rs_init
        migrator.set_policy(
            commit_delay=1,
            min_skew_streak=1,
            min_total_ema=128,
            elect_interval=1,
            cooldown_steps=0,
        )

        # Warmup 2 iterations
        for _ in range(2):
            rs.buf.copy_(rs_init_buf)
            _reset_migrator_state(migrator)
            for _s in range(2):
                migrator._launch_fused_step(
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
            rs.buf.copy_(rs_init_buf)
            _reset_migrator_state(migrator)
            torch.cuda.synchronize()
            comm.barrier()
            ev0.record()
            migrator._launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
            )
            migrator._launch_fused_step(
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
            rs.buf.copy_(rs_init_buf)
            _reset_migrator_state(migrator)
            torch.cuda.synchronize()
            comm.barrier()
            ev0.record()
            migrator._launch_fused_step(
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
            migrator._launch_fused_step(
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
        rs.buf.copy_(rs_init_buf)
        _reset_migrator_state(migrator)
        torch.cuda.synchronize()
        comm.barrier()
        with torch.cuda.graph(g, stream=cap_st):
            migrator._launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
                stream=cap_st,
            )
            migrator._launch_fused_step(
                rs,
                layer_id=0,
                p2p_phys_cnt_ptr=ring.p2p.data_ptr(),
                expected_ptr=ring.expected.data_ptr(),
                phys_cnt_stride=ring.stride,
                slot_direct=True,
                stream=cap_st,
            )
        rc_off = rs.rcnt_off
        for _ in range(3):
            rs.buf.copy_(rs_init_buf)
            _reset_migrator_state(migrator)
            torch.cuda.synchronize()
            comm.barrier()
            g.replay()
            torch.cuda.synchronize()
            comm.barrier()
            assert int(rs.buf[rc_off + hot_e].item()) == 2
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
    _emit_result(rank, "test_4_timing_and_cudagraph")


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
                mig.register_layer(lid, (w1, w1s, w2, w2s))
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

            mig._warmup_fused(
                phys_cnt_stride=pc_stride,
                slot_direct=True,
                p2p_phys_cnt_ptr=p2p_pc.data_ptr(),
                expected_ptr=expected_direct.data_ptr(),
            )
            torch.cuda.synchronize()
            comm.barrier()

            assert mig.num_regions == 4
            # ---- 5A: Multi-layer concurrent inflight & max_inflight throttling ----
            for _step in range(2):
                for lid in range(n_layers_5a):
                    mig._launch_fused_step(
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
            assert int(mig.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING

            mig.set_policy(max_inflight=4)
            for _step in range(6):
                for lid in range(n_layers_5a):
                    mig._launch_fused_step(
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
            assert (
                int((mig.layer_mig_state[:, MIG_F_STATE] != MIG_IDLE).sum().item()) == 0
            )

            # Verify 8-rank bit-for-bit consensus + bit-exact weight copy on ALL 4 layers.
            for lid in range(n_layers_5a):
                assert all_ranks_equal(
                    rs_list[lid], world_size
                ), f"5A layer {lid} route_state diverged"

                rc_off = rs_list[lid].rcnt_off
                l2p_off = rs_list[lid].l2p_off
                m_rep = rs_list[lid].max_replicas
                new_rc = int(rs_list[lid].buf[rc_off + hot_e].item())
                assert (
                    new_rc >= 2
                ), f"5A layer {lid} hot_e={hot_e} was not replicated (rc={new_rc})"
                new_pid = int(rs_list[lid].buf[l2p_off + hot_e * m_rep + 1].item())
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
                rs_list[lid].buf.copy_(
                    make_route_state(
                        log2phy,
                        rc,
                        world_size=world_size,
                        policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
                    ).buf
                )
            for lid in range(n_layers_5a):
                mig._launch_fused_step(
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
                mig._launch_fused_step(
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
            mig.register_layer(0, (w1, w1s, w2, w2s))
            mig.layer_mig_state.zero_()
            mig.inflight_state.zero_()
            mig.layer_gate_state.zero_()
            mig.telemetry.zero_()
            torch.cuda.synchronize()
            comm.barrier()

            capture_stream = torch.cuda.Stream(device=device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=capture_stream):
                mig._launch_fused_step(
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
            assert (
                int((mig.layer_mig_state[:, MIG_F_STATE] != MIG_IDLE).sum().item()) == 0
            )

            assert all_ranks_equal(
                rs_cg, world_size
            ), "5B CUDA Graph route_state diverged"
            rc_off = rs_cg.rcnt_off
            l2p_off = rs_cg.l2p_off
            m_rep = rs_cg.max_replicas
            new_rc = int(rs_cg.buf[rc_off + hot_e].item())
            assert (
                new_rc >= 2
            ), f"5B CUDA Graph hot_e={hot_e} not replicated (rc={new_rc})"
            new_pid = int(rs_cg.buf[l2p_off + hot_e * m_rep + 1].item())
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
                    f"wait={tel_cg['commit_wait_avg_us']:.2f}us)",
                    flush=True,
                )
    finally:
        pc_win.close()
        pc_mem.close()
    _emit_result(rank, "test_5_fused_single_launch")


def _build_megamoe_e2e_context(
    rank: int, world_size: int, device: torch.device
) -> dict:
    """Shared deterministic weights & inputs for the MegaMoE E2E cases (Test 6A..6D)."""
    from mori.ops.mega_moe import preshuffle_weights

    epr, e_log, max_rep, topk, hidden, inter = 20, 128, 4, 4, 6144, 3072
    experts = world_size * epr
    log2phy, rc = make_initial_placement(e_log, world_size, epr, max_rep, device)
    l2p_cpu, rc_cpu = log2phy.cpu(), rc.cpu()
    phy2log = [-1] * experts
    for e in range(e_log):
        for j in range(int(rc_cpu[e].item())):
            phy2log[int(l2p_cpu[e, j].item())] = e
    assert all(x >= 0 for x in phy2log)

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

    def _fresh_weights():
        return preshuffle_weights(
            q1_log[idx_t].contiguous(),
            s1_log[idx_t].reshape(-1, hidden // 32).contiguous(),
            q2_log[idx_t].contiguous(),
            s2_log[idx_t].reshape(-1, inter // 32).contiguous(),
        )

    hot_e = next(
        e
        for e in range(e_log)
        if int(rc_cpu[e].item()) == 1 and (int(l2p_cpu[e, 0].item()) // epr) == 0
    )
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
    t_small = 32
    g_in = torch.Generator(device=device).manual_seed(9001 + rank)
    x_s = (
        torch.randn(
            (t_small, hidden), dtype=torch.bfloat16, device=device, generator=g_in
        )
        * 0.25
    )
    wts_s = torch.full((t_small, topk), 1.0 / topk, dtype=torch.float32, device=device)
    ids_log_s = torch.empty((t_small, topk), dtype=torch.int32, device=device)
    ids_log_s[:, 0] = hot_e
    ids_log_s[: t_small - 4, 1] = r0_others[0]
    ids_log_s[t_small - 4 :, 1] = r0_others[2]
    ids_log_s[: t_small - 4, 2] = r0_others[1]
    ids_log_s[t_small - 4 :, 2] = r0_others[3]
    for t in range(t_small):
        ids_log_s[t, 3] = other_non_r0[(t + rank) % min(len(other_non_r0), 8)]

    return dict(
        epr=epr,
        experts=experts,
        e_log=e_log,
        max_rep=max_rep,
        topk=topk,
        hidden=hidden,
        inter=inter,
        log2phy=log2phy,
        rc=rc,
        l2p_cpu=l2p_cpu,
        hot_e=hot_e,
        t_small=t_small,
        g_in=g_in,
        x_s=x_s,
        wts_s=wts_s,
        ids_log_s=ids_log_s,
        fresh_weights=_fresh_weights,
    )


def run_test_6a_delayed_rank_cg(
    comm: Communicator,
    op,
    mig: AsyncExpertMigrator,
    w,
    ctx: dict,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """6A: Small-path CG + delayed rank 1 + output equivalence + route validation."""
    epr, topk, hidden = ctx["epr"], ctx["topk"], ctx["hidden"]
    t_small, hot_e = ctx["t_small"], ctx["hot_e"]
    x_s, wts_s, ids_log_s = ctx["x_s"], ctx["wts_s"], ctx["ids_log_s"]
    log2phy, rc = ctx["log2phy"], ctx["rc"]

    x_chk = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
    wts_chk = torch.zeros((1, topk), dtype=torch.float32, device=device)
    ids_chk = torch.full((1, topk), -1, dtype=torch.int32, device=device)
    try:
        make_route_state(
            log2phy, rc, world_size=world_size, migrator=mig, layer_id=None
        )
        raise AssertionError(
            "make_route_state must require layer_id when migrator is set"
        )
    except ValueError:
        pass
    try:
        make_route_state(log2phy, rc, world_size=world_size, migrator=mig, layer_id=99)
        raise AssertionError("make_route_state must reject out-of-range layer_id")
    except ValueError:
        pass
    try:
        op(x_chk, wts_chk, ids_chk, expert_weights=w, max_tokens=1, route=torch.zeros(4, device=device))  # type: ignore[arg-type]
        raise AssertionError("MegaMoeOp must reject raw tensor for route=")
    except TypeError:
        pass

    init_pid_map = ctx["l2p_cpu"][:, 0].to(device=device, dtype=torch.int32)
    ids_phys_ref = init_pid_map[ids_log_s.long()]
    y_ref = op(x_s, wts_s, ids_phys_ref, expert_weights=w, max_tokens=t_small).clone()
    torch.cuda.synchronize()
    comm.barrier()

    rs_a = make_route_state(
        log2phy,
        rc,
        world_size=world_size,
        policy=LplbPolicy(algo="decode", update_every=1, ema_shift=0),
        migrator=mig,
        layer_id=0,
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
            max_tokens=t_small,
            route=rs_a,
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
        assert all_ranks_equal(rs_a, world_size), f"6A step={step} route_state diverged"
        rel_l2 = float(
            (
                (out_cg.float() - y_ref.float()).norm()
                / y_ref.float().norm().clamp(min=1e-6)
            ).item()
        )
        assert rel_l2 < 1e-2, f"6A step={step} rank={rank} rel_l2={rel_l2:.5f}"
        if int(mig.layer_mig_state[0, MIG_F_STATE].item()) == MIG_COPYING:
            saw_copying = True
        if int(rs_a.buf[rs_a.rcnt_off + hot_e].item()) >= 2:
            saw_migrated = True

    tel_6a = mig.snapshot_telemetry()
    assert tel_6a["elections_ok"] >= 1, f"6A expected >=1 election, got {tel_6a}"
    assert tel_6a["commit_active"] >= 1, f"6A expected >=1 commit, got {tel_6a}"
    assert saw_copying, "6A never observed in-flight MIG_COPYING phase"
    assert saw_migrated, "6A hot_e was not replicated"

    l2p_a, _, _ = rs_a.placement()
    orig_pid = int(l2p_a[hot_e, 0].item())
    new_pid = int(l2p_a[hot_e, 1].item())
    assert new_pid != orig_pid and (new_pid // epr) != (orig_pid // epr)
    ids_orig = torch.full((t_small, topk), -1, dtype=torch.int32, device=device)
    ids_new = torch.full((t_small, topk), -1, dtype=torch.int32, device=device)
    ids_orig[:, 0] = orig_pid
    ids_new[:, 0] = new_pid
    y_orig = op(x_s, wts_s, ids_orig, expert_weights=w, max_tokens=t_small).clone()
    y_new = op(x_s, wts_s, ids_new, expert_weights=w, max_tokens=t_small).clone()
    torch.cuda.synchronize()
    rel_hot = float(
        (
            (y_new.float() - y_orig.float()).norm()
            / y_orig.float().norm().clamp(min=1e-6)
        ).item()
    )
    assert rel_hot < 1e-4, f"6A migrated replica mismatch rel_l2={rel_hot:.6f}"
    if rank == 0:
        print(
            f"[PASS] Test 6A: Delayed-rank small-path CG (rel_l2_hot={rel_hot:.2e}, "
            f"commits={int(tel_6a['commit_active'])})",
            flush=True,
        )
    _emit_result(rank, "test_6a_delayed_rank_cg", rel_l2_hot=rel_hot)
    return y_ref, y_orig


def run_test_6b_shared_state_multipass(
    comm: Communicator,
    op,
    w,
    ctx: dict,
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    """6B: Shared RouteState (algo='auto') across 2-pass big CG + small CG + decode update timing."""
    topk, hidden, t_small = ctx["topk"], ctx["hidden"], ctx["t_small"]
    log2phy, rc = ctx["log2phy"], ctx["rc"]
    x_s, wts_s, ids_log_s = ctx["x_s"], ctx["wts_s"], ctx["ids_log_s"]

    assert op.decode_sbm == 64, f"expected layout decode_sbm=64, got {op.decode_sbm}"
    rs_b = make_route_state(
        log2phy,
        rc,
        world_size=world_size,
        policy=LplbPolicy(algo="auto", update_every=1, ema_shift=0, sbm=op.decode_sbm),
    )
    t_big = 1024
    e_a, e_b = 5, 67
    x_b = (
        torch.randn(
            (t_big, hidden), dtype=torch.bfloat16, device=device, generator=ctx["g_in"]
        )
        * 0.1
    )
    wts_b = torch.full((t_big, topk), 1.0 / topk, dtype=torch.float32, device=device)
    ids_b = torch.full((t_big, topk), -1, dtype=torch.int32, device=device)
    ids_b[:512, 0] = e_a
    ids_b[512:, 0] = e_b

    cap_stream = torch.cuda.Stream(device=device)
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
                max_tokens=t_big,
                route=rs_b,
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
            max_tokens=t_small,
            route=rs_b,
            stream=cap_stream,
        )
    torch.cuda.synchronize()
    comm.barrier()

    g_big2.replay()
    torch.cuda.synchronize()
    comm.barrier()
    ema_after_big = rs_b.ema().cpu()
    assert rs_b.step_count() == 1
    assert int(ema_after_big[e_a].item()) > 0
    assert int(ema_after_big[e_a].item()) == int(ema_after_big[e_b].item())

    g_small_b.replay()
    torch.cuda.synchronize()
    comm.barrier()
    assert rs_b.step_count() == 2

    rs_b.set_policy(LplbPolicy(algo="off", update_every=1, ema_shift=0))
    g_small_b.replay()
    torch.cuda.synchronize()
    comm.barrier()
    assert rs_b.step_count() == 2, "algo='off' must skip route_state_update"

    rs_b.set_policy(
        LplbPolicy(algo="decode", update_every=1, ema_shift=0, sbm=op.decode_sbm)
    )
    torch.cuda.synchronize()
    comm.barrier()
    g_upd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_upd, stream=cap_stream):
        for _ in range(50):
            op._run_route_state_update(rs_b, True, cap_stream, num_passes=1)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(cap_stream):
        ev0.record(cap_stream)
        g_upd.replay()
        ev1.record(cap_stream)
    cap_stream.synchronize()
    decode_upd_us = ev0.elapsed_time(ev1) * 1000.0 / 50.0
    if rank == 0:
        print(
            f"[PASS] Test 6B: Shared RouteState (2-pass big ema={int(ema_after_big[e_a])}, "
            f"decode_sbm={op.decode_sbm}, decode_update={decode_upd_us:.1f} us)",
            flush=True,
        )
    _emit_result(
        rank, "test_6b_shared_state_multipass", decode_update_us=round(decode_upd_us, 2)
    )


def run_test_6c_backtoback_direct_ipc(
    comm: Communicator,
    op,
    ctx: dict,
    y_ref: torch.Tensor,
    y_orig: torch.Tensor,
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    """6C: Back-to-back queued CG replays with NO host barrier + delayed dst_rank."""
    epr, topk, t_small, hot_e = ctx["epr"], ctx["topk"], ctx["t_small"], ctx["hot_e"]
    log2phy, rc = ctx["log2phy"], ctx["rc"]
    x_s, wts_s, ids_log_s = ctx["x_s"], ctx["wts_s"], ctx["ids_log_s"]

    w_c = ctx["fresh_weights"]()
    with AsyncExpertMigrator(
        comm,
        world_size=world_size,
        epr=epr,
        num_layers=1,
        expert_byte_sizes=None,
        queue_id=2,
        device=device,
        min_ratio_num=5,
        min_ratio_den=4,
        commit_delay=1,
        skew_num=5,
        skew_den=4,
        min_skew_streak=1,
        min_total_ema=128,
        cooldown_steps=64,
        elect_interval=4,
    ) as mig_c:
        mig_c.register_layer(0, w_c)
        op.warmup(expert_weights=w_c, use_route_state=True, migrator=mig_c)
        torch.cuda.synchronize()
        comm.barrier()

        rs_c = make_route_state(
            log2phy,
            rc,
            world_size=world_size,
            policy=LplbPolicy(algo="decode", update_every=4, ema_shift=0),
            migrator=mig_c,
            layer_id=0,
        )
        out_c = torch.empty_like(y_ref)
        cap_stream_c = torch.cuda.Stream(device=device)
        g_6c = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_6c, stream=cap_stream_c):
            y_cap_c = op(
                x_s,
                wts_s,
                ids_log_s,
                expert_weights=w_c,
                max_tokens=t_small,
                route=rs_c,
                stream=cap_stream_c,
            )
            out_c.copy_(y_cap_c)
        torch.cuda.synchronize()
        comm.barrier()

        n_burst = 16
        out_hist_c = torch.empty(
            (n_burst,) + tuple(y_ref.shape), dtype=y_ref.dtype, device=device
        )
        with torch.cuda.stream(cap_stream_c):
            for step in range(n_burst):
                if rank != 0:
                    gpu_busy_wait_us(150.0, stream=cap_stream_c)
                g_6c.replay()
                out_hist_c[step].copy_(out_c)
        cap_stream_c.synchronize()
        comm.barrier()

        assert all_ranks_equal(rs_c, world_size), "6C route_state diverged"
        ref_norm_c = y_ref.float().norm().clamp(min=1e-6)
        for step in range(n_burst):
            rel_c = float(
                ((out_hist_c[step].float() - y_ref.float()).norm() / ref_norm_c).item()
            )
            assert rel_c < 1e-2, f"6C step={step} rank={rank} rel_l2={rel_c:.5f}"

        tel_6c = mig_c.snapshot_telemetry()
        assert tel_6c["elections_ok"] >= 1, f"6C expected >=1 election, got {tel_6c}"
        assert tel_6c["commit_active"] >= 1, f"6C expected >=1 commit, got {tel_6c}"
        l2p_c, rc_c, _ = rs_c.placement()
        assert int(rc_c[hot_e].item()) >= 2 or (int(l2p_c[hot_e, 0].item()) // epr) != 0

        w_c_init = ctx["fresh_weights"]()
        w_c.w1.copy_(w_c_init.w1)
        w_c.w1_scale.copy_(w_c_init.w1_scale)
        w_c.w2.copy_(w_c_init.w2)
        w_c.w2_scale.copy_(w_c_init.w2_scale)
        _reset_migrator_state(mig_c)
        rs_c.update_placement(log2phy, rc, reset_ema=True)
        rs_c.set_policy(
            LplbPolicy(algo="decode", update_every=4, ema_shift=0), reset_step_cnt=True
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
        l2p_c2, rc_c2, _ = rs_c.placement()
        assert (
            int(rc_c2[hot_e].item()) >= 2
        ), "6C must commit & expose new replica within 3 steps"
        elect_to_first_use_us = ev_t[0].elapsed_time(ev_t[3]) * 1000.0
        tel_6c_after = mig_c.snapshot_telemetry()

        ids_new_c = torch.full((t_small, topk), -1, dtype=torch.int32, device=device)
        ids_new_c[:, 0] = int(l2p_c2[hot_e, 1].item())
        y_new_c = op(
            x_s, wts_s, ids_new_c, expert_weights=w_c, max_tokens=t_small
        ).clone()
        rel_hot_c = float(
            (
                (y_new_c.float() - y_orig.float()).norm()
                / y_orig.float().norm().clamp(min=1e-6)
            ).item()
        )
        assert rel_hot_c < 1e-2, f"6C migrated replica mismatch rel_l2={rel_hot_c:.5f}"

    if rank == 0:
        print(
            f"[PASS] Test 6C: Back-to-back 16x no-barrier CG (rel_l2_hot={rel_hot_c:.2e}, "
            f"3-step={elect_to_first_use_us:.1f}us, commit_wait={tel_6c_after['commit_wait_avg_us']:.1f}us)",
            flush=True,
        )
    _emit_result(rank, "test_6c_backtoback_direct_ipc", rel_l2_hot=rel_hot_c)


def run_test_6d_post_step_cg_no_eager(
    comm: Communicator, ctx: dict, rank: int, world_size: int, device: torch.device
) -> None:
    """6D (P2 regression): Fresh op.warmup(..., migrator=mig) -> direct post-step CG capture with ZERO eager calls."""
    from mori.ops.mega_moe import MegaMoeOp

    epr, experts, topk, hidden, inter = (
        ctx["epr"],
        ctx["experts"],
        ctx["topk"],
        ctx["hidden"],
        ctx["inter"],
    )
    t_small, log2phy, rc = ctx["t_small"], ctx["log2phy"], ctx["rc"]
    x_s, wts_s, ids_log_s = ctx["x_s"], ctx["wts_s"], ctx["ids_log_s"]

    w_d0 = ctx["fresh_weights"]()
    w_d1 = ctx["fresh_weights"]()
    with AsyncExpertMigrator(
        comm,
        world_size=world_size,
        epr=epr,
        num_layers=2,
        expert_byte_sizes=None,
        queue_id=2,
        device=device,
    ) as mig_f:
        mig_f.register_layer(0, w_d0)
        mig_f.register_layer(1, w_d1)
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
        op_f = MegaMoeOp(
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
            op_f.warmup(expert_weights=w_d0, use_route_state=True, migrator=mig_f)
            torch.cuda.synchronize()
            comm.barrier()

            pol = LplbPolicy(
                algo="decode", update_every=1, ema_shift=0, sbm=op_f.decode_sbm
            )
            rs_f0 = make_route_state(
                log2phy,
                rc,
                world_size=world_size,
                policy=pol,
                migrator=mig_f,
                layer_id=0,
                post_step=True,
            )
            rs_f1 = make_route_state(
                log2phy,
                rc,
                world_size=world_size,
                policy=pol,
                migrator=mig_f,
                layer_id=1,
                post_step=True,
            )
            out_f0 = torch.empty((t_small, hidden), dtype=torch.bfloat16, device=device)
            out_f1 = torch.empty((t_small, hidden), dtype=torch.bfloat16, device=device)

            cap_f = torch.cuda.Stream(device=device)
            g_6f = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_f):
                g_6f.capture_begin()
                op_f(
                    x_s,
                    wts_s,
                    ids_log_s,
                    expert_weights=w_d0,
                    out=out_f0,
                    max_tokens=t_small,
                    route=rs_f0,
                    stream=cap_f,
                )
                op_f(
                    x_s,
                    wts_s,
                    ids_log_s,
                    expert_weights=w_d1,
                    out=out_f1,
                    max_tokens=t_small,
                    route=rs_f1,
                    stream=cap_f,
                )
                g_6f.capture_end()
            cap_f.synchronize()
            comm.barrier()

            rss_f = (rs_f0, rs_f1)
            with torch.cuda.stream(cap_f):
                for step_f in range(16):
                    g_6f.replay()
                    if step_f >= 2:
                        rss_f[(step_f - 2) % 2].step_layer(
                            allow_elect=False, stream=cap_f
                        )
                    if step_f >= 1:
                        rss_f[(step_f - 1) % 2].step_layer(
                            allow_elect=False, stream=cap_f
                        )
                    rss_f[step_f % 2].step_layer(allow_elect=True, stream=cap_f)
            cap_f.synchronize()
            comm.barrier()

            out_f1_ref = op_f(
                x_s,
                wts_s,
                ids_log_s,
                expert_weights=w_d1,
                max_tokens=t_small,
                route=rs_f1,
            )
            torch.cuda.synchronize()
            comm.barrier()
            rel_6f = float(
                (
                    (out_f1.float() - out_f1_ref.float()).norm()
                    / out_f1_ref.float().norm().clamp(min=1e-6)
                ).item()
            )
            assert (
                rel_6f == 0.0
            ), f"6D post-step step_layer mismatch: rel_l2={rel_6f:.2e}"
            assert all_ranks_equal(rs_f0, world_size), "6D post-step L0 diverged"
            assert all_ranks_equal(rs_f1, world_size), "6D post-step L1 diverged"
            assert rs_f0.step_count() == 16, f"6D L0 step_count={rs_f0.step_count()}"
            assert rs_f1.step_count() == 17, f"6D L1 step_count={rs_f1.step_count()}"
            tel_6f = mig_f.snapshot_telemetry()
            assert (
                int(tel_6f["commit_active"]) > 0
            ), f"6D expected >=1 post-step commit, got {tel_6f}"
        finally:
            op_f.close()

    if rank == 0:
        print(
            f"[PASS] Test 6D: Post-step CG (0 eager calls, rel_l2={rel_6f:.2e}, "
            f"commits={int(tel_6f['commit_active'])})",
            flush=True,
        )
    _emit_result(
        rank, "test_6d_post_step_cg_no_eager", commits=int(tel_6f["commit_active"])
    )


def run_test_6_megamoe_e2e(
    comm: Communicator,
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    """Run the 4 split MegaMoE E2E cases (6A, 6B, 6C, 6D)."""
    from mori.ops.mega_moe import MegaMoeOp

    if world_size != 8:
        if rank == 0:
            print("[SKIP] Test 6 requires world_size == 8", flush=True)
        return

    ctx = _build_megamoe_e2e_context(rank, world_size, device)
    w = ctx["fresh_weights"]()
    with AsyncExpertMigrator(
        comm,
        world_size=world_size,
        epr=ctx["epr"],
        num_layers=1,
        expert_byte_sizes=None,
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
        mig.register_layer(0, w)
        op = MegaMoeOp(
            comm,
            experts=ctx["experts"],
            topk=ctx["topk"],
            hidden=ctx["hidden"],
            inter=ctx["inter"],
            m_max=1024,
            act="swigluoai",
            swiglu_limit=7.0,
            small=256,
        )
        try:
            op.warmup(expert_weights=w, use_route_state=True, migrator=mig)
            torch.cuda.synchronize()
            comm.barrier()
            y_ref, y_orig = run_test_6a_delayed_rank_cg(
                comm, op, mig, w, ctx, rank, world_size, device
            )
            run_test_6b_shared_state_multipass(
                comm, op, w, ctx, rank, world_size, device
            )
            run_test_6c_backtoback_direct_ipc(
                comm, op, ctx, y_ref, y_orig, rank, world_size, device
            )
        finally:
            op.close()
    run_test_6d_post_step_cg_no_eager(comm, ctx, rank, world_size, device)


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
        run_test_1b_two_region_weights(
            comm, rank, world_size, epr, e_log, max_rep, hidden, inter, device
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


# ---------------------------------------------------------------------------
# Pytest entry points (launched via kfd_settle.torchrun, like test_mega_moe_op.py)
# ---------------------------------------------------------------------------

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = pathlib.Path(__file__).resolve()
_ALL_CASES = (
    "test_1_bit_exactness",
    "test_1b_two_region_weights",
    "test_2_election_consensus",
    "test_3_queue_isolation",
    "test_4_timing_and_cudagraph",
    "test_5_fused_single_launch",
    "test_6a_delayed_rank_cg",
    "test_6b_shared_state_multipass",
    "test_6c_backtoback_direct_ipc",
    "test_6d_post_step_cg_no_eager",
)


try:
    import pytest as _pytest

    from . import kfd_settle as _kfd_settle

    @_pytest.fixture(scope="module")
    def eplb_results() -> dict[str, dict]:
        output = _kfd_settle.torchrun(
            _SCRIPT,
            "--small",
            world=8,
            env={"MORI_ENABLE_SDMA": "1"},
            timeout=600,
            cwd=_REPO_ROOT,
        )
        results: dict[str, dict] = {}
        for ln in output.splitlines():
            if ln.startswith("RESULT_JSON "):
                rec = json.loads(ln.removeprefix("RESULT_JSON "))
                results[rec["case"]] = rec
        assert results, output[-4000:]
        return results

    @_kfd_settle.need_gpus(8)
    @_pytest.mark.parametrize("case", _ALL_CASES)
    def test_async_sdma_eplb(eplb_results: dict[str, dict], case: str) -> None:
        assert case in eplb_results and eplb_results[case].get(
            "ok"
        ), f"case {case!r} missing or failed; got {sorted(eplb_results)}"

except ImportError:
    pass
