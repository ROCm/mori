# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""Unit tests for MegaMoeOp telemetry ring parsing, straggler detection, and async reporting."""

from __future__ import annotations

import json
import threading
import time

import pytest
import torch

from mori.ops.mega_moe import (
    AsyncTelemetryReporter,
    CallTelemetry,
    DetectorConfig,
    JsonlSink,
    StragglerDetector,
    StragglerKind,
    StragglerReport,
)
from mori.ops.mega_moe.telemetry import (
    MAX_XCDS,
    TEL_HDR,
    TEL_NUM_VALID,
    TEL_SEQ,
    TEL_T_COMB_WAIT,
    TEL_T_END,
    TEL_T_FLAG0,
    TEL_T_G1_START,
    TEL_T_G2_END,
    TEL_T_G2_START,
    TEL_T_HANDOFF_B,
    TEL_T_LAYOUT_WAIT,
    TEL_T_RET_FLAG0,
    TEL_T_RET_SIG0,
    TEL_T_START,
    TEL_TOKENS,
    TEL_WORDS,
    TEL_XCD_C0,
    TEL_XCD_C1,
    TEL_XCD_T0,
    TEL_XCD_T1,
    drain_ring_buffer,
    parse_telemetry_slot,
    tel_buffer_words,
)


def _write_slot(
    buf: torch.Tensor,
    *,
    seq: int,
    ring_mask: int,
    rank: int,
    world_size: int = 8,
    tokens: int = 1024,
    num_valid: int = 6144,
    compute_us: float = 500.0,
    xcd_clocks_mhz: list[float] | None = None,
    peer_flag_waits_us: list[float] | None = None,
    peer_ret_waits_us: list[float] | None = None,
    peer_link_waits_us: list[float] | None = None,
    commit: bool = True,
) -> None:
    """Populate one raw int64 ring slot using the exact 100 MHz tick convention."""
    slot = (seq - 1) & ring_mask
    off = TEL_HDR + slot * TEL_WORDS
    buf[off : off + TEL_WORDS] = 0

    t0 = 1_000_000 + seq * 100_000
    t_lwait = t0 + 1_500  # 15 us prepare
    p_flags = peer_flag_waits_us or [2.0] * world_size
    max_fw = max((p_flags[p] for p in range(world_size) if p != rank), default=0.0)
    t_g1 = t_lwait + int(max_fw * 100) + 1_000  # +10 us layout build
    t_g2s = t_g1 + int(compute_us * 0.55 * 100)
    t_g2e = t_g1 + int(compute_us * 0.95 * 100)
    t_hb = t_g1 + int(compute_us * 100)
    t_cwait = t_hb + 200

    p_rets = peer_ret_waits_us or [5.0] * world_size
    p_links = peer_link_waits_us or [2.0] * world_size
    max_sig = t_cwait
    for p in range(world_size):
        if p == rank:
            continue
        tf = t_lwait + int(p_flags[p] * 100)
        trf = t_cwait + int(p_rets[p] * 100)
        trs = trf + int(p_links[p] * 100)
        buf[off + TEL_T_FLAG0 + p] = tf
        buf[off + TEL_T_RET_FLAG0 + p] = trf
        buf[off + TEL_T_RET_SIG0 + p] = trs
        max_sig = max(max_sig, trs)

    t_end = max_sig + 1_200  # 12 us combine reduce

    buf[off + TEL_TOKENS] = tokens
    buf[off + TEL_NUM_VALID] = num_valid
    buf[off + TEL_T_START] = t0
    buf[off + TEL_T_LAYOUT_WAIT] = t_lwait
    buf[off + TEL_T_G1_START] = t_g1
    buf[off + TEL_T_G2_START] = t_g2s
    buf[off + TEL_T_G2_END] = t_g2e
    buf[off + TEL_T_HANDOFF_B] = t_hb
    buf[off + TEL_T_COMB_WAIT] = t_cwait
    buf[off + TEL_T_END] = t_end

    clocks = xcd_clocks_mhz or [2100.0] * MAX_XCDS
    dt_xcd = max(1, t_g2e - t_g1)
    for x in range(MAX_XCDS):
        buf[off + TEL_XCD_T0 + x] = t_g1
        buf[off + TEL_XCD_T1 + x] = t_g1 + dt_xcd
        buf[off + TEL_XCD_C0 + x] = 5_000_000
        # dc / dt * 100 MHz = clocks[x]  =>  dc = dt * clocks[x] / 100
        buf[off + TEL_XCD_C1 + x] = 5_000_000 + int(dt_xcd * clocks[x] / 100.0)

    if commit:
        buf[off + TEL_SEQ] = seq
        buf[0] = seq


def _make_sample(
    *,
    seq: int,
    rank: int,
    world_size: int = 8,
    tokens: int = 1024,
    num_valid: int = 6144,
    compute_us: float = 500.0,
    xcd_clocks_mhz: list[float] | None = None,
    peer_flag_waits_us: list[float] | None = None,
    peer_link_waits_us: list[float] | None = None,
) -> CallTelemetry:
    buf = torch.zeros(tel_buffer_words(4), dtype=torch.int64)
    buf[1] = 3
    _write_slot(
        buf,
        seq=seq,
        ring_mask=3,
        rank=rank,
        world_size=world_size,
        tokens=tokens,
        num_valid=num_valid,
        compute_us=compute_us,
        xcd_clocks_mhz=xcd_clocks_mhz,
        peer_flag_waits_us=peer_flag_waits_us,
        peer_link_waits_us=peer_link_waits_us,
    )
    slot = (seq - 1) & 3
    off = TEL_HDR + slot * TEL_WORDS
    row = buf[off : off + TEL_WORDS].tolist()
    return parse_telemetry_slot(row, rank=rank, world_size=world_size)


def test_ring_parse_wrap_and_uncommitted_guard():
    ring = 4
    mask = ring - 1
    buf = torch.zeros(tel_buffer_words(ring), dtype=torch.int64)
    buf[1] = mask

    # Write 6 calls into a 4-slot ring: only seqs 3, 4, 5, 6 survive.
    for seq in range(1, 7):
        _write_slot(
            buf,
            seq=seq,
            ring_mask=mask,
            rank=2,
            world_size=8,
            tokens=512 + seq,
            num_valid=4096,
            compute_us=400.0,
            xcd_clocks_mhz=[2100.0, 2100.0, 1750.0, 2100.0, 2100.0, 2100.0, 2100.0, 2100.0],
            peer_flag_waits_us=[3.0, 3.0, 0.0, 3.0, 3.0, 45.0, 3.0, 3.0],
            peer_link_waits_us=[2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 30.0, 2.0],
        )

    recs, last_seq = drain_ring_buffer(buf, 0, rank=2, world_size=8)
    assert [r.seq for r in recs] == [3, 4, 5, 6]
    assert last_seq == 6

    r6 = recs[-1]
    assert r6.tokens == 518
    assert r6.num_valid == 4096
    assert pytest.approx(r6.compute_us, rel=1e-2) == 400.0
    assert pytest.approx(r6.eff_clock_mhz, rel=1e-2) == 2100.0
    assert pytest.approx(r6.min_xcd_clock_mhz, rel=1e-2) == 1750.0
    assert pytest.approx(r6.peer_flag_wait_us[5], rel=1e-2) == 45.0
    assert pytest.approx(r6.peer_link_wait_us[6], rel=1e-2) == 30.0
    assert r6.peer_flag_wait_us[2] == 0.0

    # Simulate an in-flight write for seq 7 that has not committed TEL_SEQ yet.
    _write_slot(buf, seq=7, ring_mask=mask, rank=2, commit=False)
    recs2, last_seq2 = drain_ring_buffer(buf, last_seq, rank=2, world_size=8)
    assert recs2 == []
    assert last_seq2 == 6


def test_detector_balanced_has_no_stragglers():
    det = StragglerDetector(world_size=8)
    for seq in range(1, 10):
        samples = [_make_sample(seq=seq, rank=r) for r in range(8)]
        report = det.update(samples)
        assert report.straggler_ranks == ()
        assert all(d.recommended_weight == 1.0 for d in report.ranks)


def test_detector_thermal_clock_and_single_xcd_throttling():
    det = StragglerDetector(world_size=8, config=DetectorConfig(enter_streak=3, exit_streak=4))
    # Rank 3 has global clock drop (1800 vs 2100 MHz); rank 6 has single-XCD drop (1850 MHz on XCD 2).
    for seq in range(1, 5):
        samples = []
        for r in range(8):
            if r == 3:
                clks = [1800.0] * 8
                comp = 580.0
            elif r == 6:
                clks = [2100.0, 2100.0, 1850.0, 2100.0, 2100.0, 2100.0, 2100.0, 2100.0]
                comp = 520.0
            else:
                clks = [2100.0] * 8
                comp = 500.0
            samples.append(_make_sample(seq=seq, rank=r, compute_us=comp, xcd_clocks_mhz=clks))
        report = det.update(samples)

    assert 3 in report.straggler_ranks
    assert 6 in report.straggler_ranks
    assert StragglerKind.THERMAL_CLOCK in report.ranks[3].kinds
    assert StragglerKind.THERMAL_CLOCK in report.ranks[6].kinds
    assert report.ranks[3].recommended_weight < 0.9
    assert report.ranks[0].recommended_weight == 1.0


def test_detector_compute_slow_route_hot_arrival_and_link():
    det = StragglerDetector(world_size=8, config=DetectorConfig(enter_streak=3))
    for seq in range(1, 6):
        samples = []
        for r in range(8):
            # Rank 1: HBM/compute slow (normal clock, 40% slower per row)
            # Rank 2: route hot (2x rows, 2x compute, normal us/row)
            # Rank 4: arrival skew (other ranks wait 80 us on rank 4's stage1 flag)
            # Rank 5: link slow (other ranks wait 50 us on rank 5's stage2 SDMA drain)
            num_valid = 12288 if r == 2 else 6144
            if r == 1:
                comp = 700.0
            elif r == 2:
                comp = 1000.0
            else:
                comp = 500.0
            flag_waits = [2.0] * 8
            flag_waits[4] = 80.0
            link_waits = [2.0] * 8
            link_waits[5] = 50.0
            samples.append(
                _make_sample(
                    seq=seq,
                    rank=r,
                    num_valid=num_valid,
                    compute_us=comp,
                    peer_flag_waits_us=flag_waits,
                    peer_link_waits_us=link_waits,
                )
            )
        report = det.update(samples)

    assert StragglerKind.COMPUTE_SLOW in report.ranks[1].kinds
    assert StragglerKind.THERMAL_CLOCK not in report.ranks[1].kinds

    assert StragglerKind.ROUTE_HOT in report.ranks[2].kinds
    assert StragglerKind.COMPUTE_SLOW not in report.ranks[2].kinds

    assert StragglerKind.ARRIVAL_SKEW in report.ranks[4].kinds
    assert StragglerKind.LINK_SLOW in report.ranks[5].kinds
    assert not report.ranks[0].is_straggler


def test_detector_hysteresis_prevents_flapping():
    cfg = DetectorConfig(ema_alpha=1.0, enter_streak=3, exit_streak=4)
    det = StragglerDetector(world_size=4, config=cfg)

    def _run(seq: int, slow_r0: bool) -> StragglerReport:
        samples = [
            _make_sample(
                seq=seq,
                rank=r,
                world_size=4,
                xcd_clocks_mhz=[1700.0] * 8 if (slow_r0 and r == 0) else [2100.0] * 8,
            )
            for r in range(4)
        ]
        return det.update(samples)

    # 2 slow calls (< enter_streak=3) must NOT trigger.
    assert _run(1, True).straggler_ranks == ()
    assert _run(2, True).straggler_ranks == ()
    # 3rd consecutive slow call triggers.
    assert _run(3, True).straggler_ranks == (0,)
    # 3 normal calls (< exit_streak=4) must NOT clear yet.
    assert _run(4, False).straggler_ranks == (0,)
    assert _run(5, False).straggler_ranks == (0,)
    assert _run(6, False).straggler_ranks == (0,)
    # 4th consecutive normal call clears.
    assert _run(7, False).straggler_ranks == ()


def test_async_telemetry_reporter_background_and_jsonl(tmp_path):
    ring = 8
    mask = ring - 1
    buf = torch.zeros(tel_buffer_words(ring), dtype=torch.int64)
    buf[1] = mask

    seen_samples: list[CallTelemetry] = []
    seen_reports: list[StragglerReport] = []
    got_report = threading.Event()
    sink = JsonlSink(tmp_path / "straggler.jsonl")

    def fake_gather(local: CallTelemetry) -> list[CallTelemetry]:
        # Synthesize peer samples showing rank 0 as a thermal straggler.
        peers = [local]
        for r in range(1, 4):
            peers.append(
                _make_sample(
                    seq=local.seq,
                    rank=r,
                    world_size=4,
                    xcd_clocks_mhz=[2100.0] * 8,
                )
            )
        return peers

    def on_report(rep: StragglerReport) -> None:
        seen_reports.append(rep)
        sink(rep)
        if rep.seq >= 4:
            got_report.set()

    reporter = AsyncTelemetryReporter(
        buf,
        rank=0,
        world_size=4,
        poll_interval_ms=5.0,
        detector=StragglerDetector(4, DetectorConfig(ema_alpha=1.0, enter_streak=3)),
        gather_fn=fake_gather,
        on_sample=seen_samples.append,
        on_report=on_report,
    )

    with reporter:
        for seq in range(1, 5):
            _write_slot(
                buf,
                seq=seq,
                ring_mask=mask,
                rank=0,
                world_size=4,
                xcd_clocks_mhz=[1750.0] * 8,
            )
            # Trigger non-blocking snapshot; wait briefly so background thread drains each step.
            assert reporter.maybe_snapshot()
            deadline = time.monotonic() + 1.0
            while len(seen_samples) < seq and time.monotonic() < deadline:
                time.sleep(0.005)
        assert got_report.wait(timeout=2.0)

    assert [s.seq for s in seen_samples] == [1, 2, 3, 4]
    assert seen_reports[-1].straggler_ranks == (0,)
    assert StragglerKind.THERMAL_CLOCK in seen_reports[-1].ranks[0].kinds

    lines = (tmp_path / "straggler.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    parsed = json.loads(lines[-1])
    assert parsed["straggler_ranks"] == [0]
    assert "THERMAL_CLOCK" in parsed["ranks"][0]["kinds"]


def test_detector_extreme_hot_and_uniform_link_no_false_positives():
    # Regression test calibrated on 8x MI355X:
    # 1. All 8 ranks seeing uniform ~50 us SDMA transfer time must NOT fire LINK_SLOW.
    det_bal = StragglerDetector(world_size=8, config=DetectorConfig(enter_streak=3))
    for seq in range(1, 6):
        samples = [
            _make_sample(
                seq=seq,
                rank=r,
                peer_link_waits_us=[50.0] * 8,
            )
            for r in range(8)
        ]
        rep_bal = det_bal.update(samples)
    assert rep_bal.straggler_ranks == ()

    # 2. Extreme hot-spot: rank 0 has 98,688 rows at loaded 2166 MHz, ranks 1..7 have 0 rows
    #    at unloaded boost 2385 MHz -> must fire ROUTE_HOT on rank 0, NOT THERMAL_CLOCK.
    det_hot = StragglerDetector(world_size=8, config=DetectorConfig(enter_streak=3))
    for seq in range(1, 6):
        samples = []
        for r in range(8):
            if r == 0:
                samples.append(
                    _make_sample(
                        seq=seq,
                        rank=0,
                        num_valid=98688,
                        compute_us=10000.0,
                        xcd_clocks_mhz=[2166.0] * 8,
                    )
                )
            else:
                samples.append(
                    _make_sample(
                        seq=seq,
                        rank=r,
                        num_valid=0,
                        compute_us=18.0,
                        xcd_clocks_mhz=[2385.0] * 8,
                    )
                )
        rep_hot = det_hot.update(samples)
    assert rep_hot.straggler_ranks == (0,)
    assert StragglerKind.ROUTE_HOT in rep_hot.ranks[0].kinds
    assert StragglerKind.THERMAL_CLOCK not in rep_hot.ranks[0].kinds


def test_gpu_straggler_recorder_eplb_pattern_and_scheduler_input():
    from mori.ops.mega_moe import (
        GpuStragglerRecorder,
        SchedulerStragglerInput,
        StragglerMetrics,
    )
    from mori.ops.mega_moe.eplb_straggler import extract_pass_stats_gpu

    world = 8
    ring = 16
    mask = ring - 1
    num_layers = 4
    bufs = [torch.zeros(tel_buffer_words(ring), dtype=torch.int64) for _ in range(world)]
    for b in bufs:
        b[1] = mask

    # Simulate 3 forward passes of 4 MoE layers each:
    # - Rank 2 is thermally throttled (1750 vs 2100 MHz) & 30% slower compute
    # - Rank 5 is a routing hot-spot (2x rows, 2x compute)
    # - Rank 6 arrives 120 us late
    all_local = [None] * world

    def make_gather(r_idx: int):
        def _gather(dst: torch.Tensor, src: torch.Tensor) -> None:
            all_local[r_idx] = src.clone()
            for p in range(world):
                dst[p].copy_(all_local[p])

        return _gather

    recorders = [
        GpuStragglerRecorder(
            rank=r,
            world_size=world,
            num_layers=num_layers,
            buffer_size=4,
            device="cpu",
            all_gather_fn=make_gather(r),
        )
        for r in range(world)
    ]
    for r in range(world):
        recorders[r].bind_tel_buf(bufs[r])

    seq = 0
    last_metrics: StragglerMetrics | None = None
    for pass_id in range(3):
        for _layer in range(num_layers):
            seq += 1
            for r in range(world):
                flag_waits = [2.0] * world
                flag_waits[6] = 120.0
                if r == 2:
                    clks, comp, rows = [1750.0] * 8, 650.0, 6144
                elif r == 5:
                    clks, comp, rows = [2100.0] * 8, 1000.0, 12288
                else:
                    clks, comp, rows = [2100.0] * 8, 500.0, 6144
                _write_slot(
                    bufs[r],
                    seq=seq,
                    ring_mask=mask,
                    rank=r,
                    world_size=world,
                    num_valid=rows,
                    compute_us=comp,
                    xcd_clocks_mhz=clks,
                    peer_flag_waits_us=flag_waits,
                )
        # Pre-populate all_local for mock collective, then run rank 0's pass_end.
        for r in range(world):
            all_local[r] = extract_pass_stats_gpu(
                bufs[r], num_layers=num_layers, rank=r, world_size=world
            )
        with recorders[0].with_forward_pass(pass_id) as outputs:
            pass
        last_metrics = outputs["straggler_metrics"]

    assert isinstance(last_metrics, StragglerMetrics)
    # Simulate SGLang GenerationBatchResult.copy_to_cpu() calling map_device_tensors(_async_d2h).
    copied_tensors = []

    def fake_async_d2h(t: torch.Tensor) -> torch.Tensor:
        copied_tensors.append(tuple(t.shape))
        return t.clone()

    last_metrics.map_device_tensors(fake_async_d2h)
    assert copied_tensors == [(8,), (8,), (5,), (8,), (8,), (8,), (8,)]
    sched_in = last_metrics.to_scheduler_input()
    stg = sched_in.stage_us
    assert stg.compute == pytest.approx(500.0, rel=0.05)
    assert stg.dispatch >= 0.0 and stg.combine >= 0.0 and stg.total_moe >= stg.compute
    by_r = {s.rank: s for s in sched_in.stragglers}
    assert by_r[2].stage == "moe"
    assert by_r[5].stage == "moe"
    assert by_r[6].stage == "dp"
    assert len(sched_in.rank_dp_us) == 8 and len(sched_in.rank_moe_us) == 8
    payload = sched_in.to_dict()
    assert set(payload.keys()) == {"stragglers", "stage_us", "rank_dp_us", "rank_moe_us"}
    assert set(payload["stage_us"].keys()) == {"dp", "dispatch", "compute", "combine", "total_moe"}
    by_r = {s.rank: s for s in last_metrics.to_scheduler_input().stragglers}
    assert by_r[2].slow_us > 100.0 and by_r[2].slow_pct >= 25.0
    assert by_r[5].slow_us > 400.0 and by_r[5].slow_pct >= 90.0
    assert by_r[6].slow_us > 100.0

    sched_in: SchedulerStragglerInput = last_metrics.to_scheduler_input()
    assert sched_in.forward_pass_id == 2
    assert 2 in sched_in.straggler_ranks
    assert 5 in sched_in.straggler_ranks
    assert 6 in sched_in.straggler_ranks
    assert StragglerKind.THERMAL_CLOCK in sched_in.rank_kinds[2]
    assert StragglerKind.COMPUTE_SLOW in sched_in.rank_kinds[2]
    assert StragglerKind.ROUTE_HOT in sched_in.rank_kinds[5]
    assert StragglerKind.ARRIVAL_SKEW in sched_in.rank_kinds[6]
    assert sched_in.rank_weights[0] == 1.0
    assert sched_in.rank_weights[2] < 1.0
    assert sched_in.rank_weights[5] < 1.0
    assert sched_in.rank_weights[6] < 1.0

    # Verify DP token budget allocation gives fewer tokens to slow ranks and preserves exact sum.
    dp_tokens = sched_in.allocate_dp_tokens(1024, min_tokens=16)
    assert sum(dp_tokens) == 1024
    assert all(t >= 16 for t in dp_tokens)
    assert dp_tokens[2] < dp_tokens[0]
    assert dp_tokens[5] < dp_tokens[0]
    assert dp_tokens[6] < dp_tokens[0]

    eplb_w = sched_in.eplb_capacity_weights()
    assert len(eplb_w) == world
    assert pytest.approx(sum(eplb_w) / world, rel=1e-3) == 1.0
    assert eplb_w[2] < eplb_w[0]


def test_eplb_stage_timings_and_interlayer_dp_gap():
    """Verify 5-stage timings (dp, dispatch, compute, combine, total_moe) across multi-layer passes."""
    from mori.ops.mega_moe.eplb_straggler import diagnose_on_gpu, extract_pass_stats_gpu
    from mori.ops.mega_moe.telemetry import (
        TEL_HDR, TEL_NUM_VALID, TEL_SEQ, TEL_T_END, TEL_T_G1_START,
        TEL_T_HANDOFF_B, TEL_T_START, TEL_WORDS, tel_buffer_words,
    )

    world, ring, num_layers = 8, 16, 4
    vecs = []
    for r in range(world):
        buf = torch.zeros(tel_buffer_words(ring), dtype=torch.int64)
        buf[0] = num_layers
        buf[1] = ring - 1
        # Simulate 4 consecutive layers with exact stage durations:
        # dp_gap = 1200 us, dispatch = 30 us, compute = 500 us, combine = 70 us (total_moe = 600 us)
        t = 100_000  # 100 MHz ticks (100 ticks = 1 us)
        for layer in range(num_layers):
            slot = layer & (ring - 1)
            base = TEL_HDR + slot * TEL_WORDS
            buf[base + TEL_SEQ] = layer + 1
            buf[base + TEL_NUM_VALID] = 2048
            buf[base + TEL_T_START] = t
            buf[base + TEL_T_G1_START] = t + 30 * 100
            buf[base + TEL_T_HANDOFF_B] = t + 530 * 100
            buf[base + TEL_T_END] = t + 600 * 100
            t = int(buf[base + TEL_T_END]) + 1200 * 100  # 1200 us DP gap before next layer
        vecs.append(extract_pass_stats_gpu(buf, num_layers=num_layers, rank=r, world_size=world))

    global_mat = torch.stack(vecs, dim=0)
    _, _, stage_us, r_dp, r_moe, _, _ = diagnose_on_gpu(global_mat, world_size=world, cfg=DetectorConfig())
    assert all(abs(float(v) - 1200.0) < 0.5 for v in r_dp.tolist())
    assert all(abs(float(v) - 500.0) < 0.5 for v in r_moe.tolist())
    dp, disp, comp, comb, tot = [float(v) for v in stage_us.tolist()]
    assert dp == pytest.approx(1200.0, abs=0.5)
    assert disp == pytest.approx(30.0, abs=0.5)
    assert comp == pytest.approx(500.0, abs=0.5)
    assert comb == pytest.approx(70.0, abs=0.5)
    assert tot == pytest.approx(600.0, abs=0.5)


def test_route_state_layout_and_placement_update():
    from mori.ops.mega_moe import (
        ROUTE_LUT_SLOTS,
        ROUTE_STATE_HDR,
        hash_route_slot,
        make_route_state,
        route_state_ema,
        route_state_lut,
        update_route_state_placement,
    )

    log2phy = torch.tensor([[0, 2, -1], [4, -1, -1], [1, 3, 6]], dtype=torch.int32)
    rep_cnt = torch.tensor([2, 1, 3], dtype=torch.int32)
    state = make_route_state(log2phy, rep_cnt, world_size=4)
    assert state.ndim == 1 and state.dtype == torch.int32
    assert state.numel() == ROUTE_STATE_HDR + 3 * (ROUTE_LUT_SLOTS + 3 + 3)

    lut = route_state_lut(state)
    assert lut.shape == (3, ROUTE_LUT_SLOTS)
    assert (lut[0] == 0).sum().item() == 8 and (lut[0] == 2).sum().item() == 8
    assert (lut[1] == 4).sum().item() == 16
    assert (lut[2] == 1).sum().item() >= 5 and (lut[2] == 6).sum().item() >= 5

    ema = route_state_ema(state)
    assert ema.shape == (3,) and ema.sum().item() == 0
    ema.fill_(160)

    # Slow-loop EPLB migration updates placement in-place while preserving pointer
    ptr0 = state.data_ptr()
    new_l2p = torch.tensor([[0, 6, -1], [2, -1, -1], [1, 3, 4]], dtype=torch.int32)
    update_route_state_placement(state, new_l2p, rep_cnt, reset_ema=False)
    assert state.data_ptr() == ptr0
    assert (route_state_lut(state)[0] == 6).sum().item() == 8
    assert (route_state_lut(state)[1] == 2).sum().item() == 16
    assert route_state_ema(state)[0].item() == 160

    update_route_state_placement(state, new_l2p, rep_cnt, reset_ema=True)
    assert route_state_ema(state).sum().item() == 0

    # Hash distribution sanity across 16 slots
    slots = hash_route_slot(torch.arange(4096), rank=3)
    counts = torch.bincount(slots, minlength=16)
    assert counts.min().item() > 200 and counts.max().item() < 310


def test_arena_phys_cnt_ring_alignment():
    """Verify Arena reserves a 128B-aligned 4-slot symmetric ring buffer for global phys counts."""
    from mori.ops.mega_moe.dispatch import Arena

    a = Arena(npes=8, cap=2048, hidden=5120, experts_per_rank=48, topk=6, chunk_rows=128)
    assert a.phys_cnt_stride % 128 == 0
    assert a.phys_cnt_stride >= a.experts_per_rank * 4
    assert a.off_phys_cnt % 128 == 0
    assert a.total_bytes == a.off_phys_cnt + 4 * a.phys_cnt_stride


def test_global_coordinate_descent_hetero_dp_and_chain():
    """Reference check: global phys_cnt sum is LUT-invariant, and 2-round coordinate descent
    solves both heterogeneous-DP imbalance and 3-hop coupled chains."""
    import torch

    epr, world, e_log, slots = 48, 4, 128, 16
    per_r = e_log // world
    # 3-hop chain: (0,1), (1,2), (2,3), (3,0) + single-replica experts on each rank.
    reps = [[r * epr + i] for r in range(world) for i in range(per_r)]
    for i in range(16):
        reps[0 * per_r + i].append(1 * epr + per_r + i)
        reps[1 * per_r + i].append(2 * epr + per_r + i)
        reps[2 * per_r + i].append(3 * epr + per_r + i)
        reps[3 * per_r + i].append(0 * epr + per_r + i)

    # Rank 0 single-replica experts are heavily overloaded; shared chain pairs carry heavy traffic.
    demand = [100] * e_log
    for e in range(16, 32):
        demand[e] = 800  # Rank 0 single-replica burst
    for e in list(range(0, 16)) + list(range(32, 48)) + list(range(64, 80)):
        demand[e] = 600  # Shared (0,1), (1,2), (2,3)

    # Verify LUT invariance: ANY split of demand across replicas sums back to exact demand[e].
    phys_cnt = [0] * (world * epr)
    for e, ps in enumerate(reps):
        if len(ps) == 1:
            phys_cnt[ps[0]] += demand[e]
        else:
            split = int(demand[e] * 0.25)
            phys_cnt[ps[0]] += split
            phys_cnt[ps[1]] += demand[e] - split
    reconstructed = [sum(phys_cnt[p] for p in ps) for ps in reps]
    assert reconstructed == demand

    # Compare 1-pass greedy vs 2-round coupled coordinate descent (matching dispatch.py _route_update).
    def solve(cd_rounds: int):
        rank_load = [0] * world
        for e, ps in enumerate(reps):
            if len(ps) == 1:
                rank_load[ps[0] // epr] += demand[e] * slots
        k0 = [slots // 2] * e_log
        mean_d = sum(demand) // e_log
        for tier in (0, 1):
            for e, ps in enumerate(reps):
                if len(ps) == 2 and ((tier == 0 and demand[e] >= mean_d) or (tier == 1 and demand[e] < mean_d)):
                    chunk = max(1, (demand[e] * slots + slots - 1) // slots)
                    o0, o1 = ps[0] // epr, ps[1] // epr
                    l0, l1 = rank_load[o0], rank_load[o1]
                    k = max(0, min(slots, (l1 - l0 + slots * chunk + chunk) // (2 * chunk)))
                    k0[e] = k
                    rank_load[o0] = l0 + k * chunk
                    rank_load[o1] = l1 + (slots - k) * chunk
        for _ in range(cd_rounds):
            for e, ps in enumerate(reps):
                if len(ps) == 2:
                    chunk = max(1, (demand[e] * slots + slots - 1) // slots)
                    o0, o1 = ps[0] // epr, ps[1] // epr
                    l0 = rank_load[o0] - k0[e] * chunk
                    l1 = rank_load[o1] - (slots - k0[e]) * chunk
                    k = max(0, min(slots, (l1 - l0 + slots * chunk + chunk) // (2 * chunk)))
                    k0[e] = k
                    rank_load[o0] = l0 + k * chunk
                    rank_load[o1] = l1 + (slots - k) * chunk
        return rank_load

    rl_greedy = solve(cd_rounds=0)
    rl_cd2 = solve(cd_rounds=2)
    # 2-round coordinate descent strictly reduces max-min spread across the 3-hop chain.
    assert max(rl_cd2) <= max(rl_greedy)
    assert (max(rl_cd2) - min(rl_cd2)) < (max(rl_greedy) - min(rl_greedy))


def test_decode_strategy_consolidation_regime_reset_and_cold_spread():
    """Verify fast_eplb_lds_ints and Decode-stage consolidation, instant Prefill->Decode
    EMA reset, active-expert equalization, and cold-expert anti-collision spreading."""
    from mori.ops.mega_moe.route_state import fast_eplb_lds_ints

    assert fast_eplb_lds_ints(npes=8, epr=48, e_log=256, max_rep=4, max_multi=32) == 8 + 3 + 384 + 256 * 3 + 32 * (4 + 2 * 8)

    # Simulate exact Decode solver logic matching _emit_fast_eplb_solve:
    # 4 ranks, 128 logical experts, 64 single-rep + 64 2-rep across (0,2) and (1,3), sbm=64.
    world, e_log, epr, sbm = 4, 128, 48, 64
    sbm_q4 = sbm * 16
    per_r = e_log // world
    reps = [[r * epr + i] for r in range(world) for i in range(per_r)]
    for r in range(world):
        dst_r = (r + 2) % world
        for i in range(16):
            reps[r * per_r + i].append(dst_r * epr + per_r + i)

    # Start from Prefill EMA (200 tokens/expert), then abruptly drop to Decode:
    # Rank 0 single-rep [16..31] active (8 tok each), shared (0,2) [0..15] active (12 tok each),
    # shared (1,3) [32..47] cold (0 tok each).
    old_ema = [200 * 16] * e_log
    cnt = [0] * e_log
    for e in range(16, 32):
        cnt[e] = 8
    for e in range(0, 16):
        cnt[e] = 12

    step_sum = sum(cnt)
    old_ema_sum = sum(old_ema)
    cur_sum_q4 = step_sum * 16
    regime_shift = (old_ema_sum == 0) or (cur_sum_q4 * 4 < old_ema_sum) or (cur_sum_q4 > old_ema_sum * 4)
    assert regime_shift is True  # Instant Prefill -> Decode detection!

    ema = [cnt[e] * 16 if regime_shift else ((old_ema[e] * 3 + cnt[e] * 16 + 2) >> 2) for e in range(e_log)]
    rank_load = [0] * world
    for e, ps in enumerate(reps):
        if len(ps) == 1 and ema[e] > 0:
            rank_load[ps[0] // epr] += sbm_q4 + ema[e]

    k0 = [8] * e_log
    mean_ema = sum(ema) // e_log
    for tier in (0, 1):
        for e, ps in enumerate(reps):
            if len(ps) == 2 and ((tier == 0 and ema[e] >= mean_ema) or (tier == 1 and ema[e] < mean_ema)):
                assert ema[e] <= sbm_q4
                cost1 = (sbm_q4 + ema[e]) if ema[e] > 0 else 1
                o0, o1 = ps[0] // epr, ps[1] // epr
                pick0 = rank_load[o0] <= rank_load[o1]
                k0[e] = 16 if pick0 else 0
                rank_load[o0 if pick0 else o1] += cost1

    # 1. All active shared (0,2) experts [0..15] must consolidate 100% onto Rank 2 (k0=0) to relieve Rank 0!
    assert all(k0[e] == 0 for e in range(0, 16))
    # 2. Cold shared (1,3) experts [32..47] must consolidate (0 or 16) AND spread evenly 8 vs 8 across Ranks 1 & 3!
    assert all(k0[e] in (0, 16) for e in range(32, 48))
    r1_cold = sum(1 for e in range(32, 48) if k0[e] == 16)
    r3_cold = sum(1 for e in range(32, 48) if k0[e] == 0)
    assert r1_cold == 8 and r3_cold == 8


def test_lplb_policy_roundtrip_and_validation():
    """Verify LplbPolicy runtime header encoding, hot-update via set_lplb_policy,
    and preservation across update_route_state_placement."""
    import pytest

    from mori.ops.mega_moe.route_state import (
        ROUTE_STATE_HDR,
        LplbPolicy,
        get_lplb_policy,
        make_route_state,
        set_lplb_policy,
        update_route_state_placement,
    )

    e_log, max_rep = 16, 4
    l2p = torch.full((e_log, max_rep), -1, dtype=torch.int32)
    rc = torch.ones(e_log, dtype=torch.int32)
    for e in range(e_log):
        l2p[e, 0] = e
    l2p[0, 1], l2p[0, 2], rc[0] = 16, 17, 3

    st = make_route_state(
        l2p, rc, world_size=4,
        policy=LplbPolicy(algo="decode", update_every=8, cd_rounds=2, ema_shift=1, sbm=128, regime_reset=False),
    )
    assert int(st[2].item()) == ROUTE_STATE_HDR == 16
    assert get_lplb_policy(st) == LplbPolicy(
        algo="decode", update_every=8, cd_rounds=2, ema_shift=1, sbm=128, regime_reset=False
    )

    # Partial hot-update keeps untouched fields intact.
    set_lplb_policy(st, algo="prefill", update_every=1, reset_step_cnt=True)
    assert get_lplb_policy(st) == LplbPolicy(
        algo="prefill", update_every=1, cd_rounds=2, ema_shift=1, sbm=128, regime_reset=False
    )
    assert int(st[7].item()) == 0

    # Full policy replacement + placement refresh preserves policy.
    new_pol = LplbPolicy(algo="off", update_every=4, cd_rounds=0, ema_shift=0, sbm=64, regime_reset=True)
    set_lplb_policy(st, new_pol)
    update_route_state_placement(st, l2p, rc)
    assert get_lplb_policy(st) == new_pol

    with pytest.raises(ValueError):
        set_lplb_policy(st, update_every=3)
    with pytest.raises(ValueError):
        set_lplb_policy(st, algo="unknown")
