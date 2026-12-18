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
"""Lightweight in-kernel telemetry, straggler detection, and async reporting for ``MegaMoeOp``.

Design goals:
- Zero hot-path host synchronization and CUDA-Graph compatibility: the kernel writes fixed-size
  ``int64`` records into a device ring buffer indexed by a device-side call counter.
- Zero cross-GEMM SGPR pressure: only phase boundaries (and 8 per-XCD representative workgroups)
  record ``s_memrealtime`` (100 MHz wall clock) and ``s_memtime`` (shader clock).
- Asynchronous reporting: a low-priority CUDA copy stream copies the ring buffer to pinned host
  memory without stalling compute; a background thread parses newly committed records, runs EMA +
  hysteresis straggler classification, and dispatches reports to callbacks/sinks.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Flag, auto
from pathlib import Path
from typing import Callable, Sequence

import torch

# ---------------------------------------------------------------------------
# Device ring-buffer layout (all int64 words, cache-line aligned)
# ---------------------------------------------------------------------------

#: Header words (16 * 8 B = 128 B): [0] completed call seq, [1] ring_mask (ring_size - 1).
TEL_HDR = 16
#: Words per call record (80 * 8 B = 640 B = 5 cache lines).
TEL_WORDS = 80
#: Default number of slots in the device ring buffer (power of two).
DEFAULT_TEL_RING = 64
#: Wall-clock frequency of gfx950 ``s_memrealtime`` in MHz (100 ticks = 1 us).
WALL_CLOCK_MHZ = 100.0
#: Maximum supported peers / XCDs per node in MegaMoeOp.
MAX_PEERS = 8
MAX_XCDS = 8

# Per-slot word offsets
TEL_SEQ = 0  # committed call sequence number (1-based; written last)
TEL_TOKENS = 1  # local input token count T
TEL_NUM_VALID = 2  # received expert-major rows (num_valid[0])
TEL_T_START = 3  # stage1 entry wall clock (bid == 1)
TEL_T_LAYOUT_WAIT = 4  # wall clock before layout_phase peer flag spin (bid == 1)
TEL_T_G1_START = 5  # wall clock after layout_phase, before GEMM1 loop (bid == 1)
TEL_T_G2_START = 6  # wall clock at GEMM2 entry (t_out, bid == 1)
TEL_T_G2_END = 7  # wall clock at GEMM2 exit (t_g2, bid == 1)
TEL_T_HANDOFF_B = 8  # wall clock after handoff B tree_barrier (t_b, bid == 1)
TEL_T_COMB_WAIT = 9  # wall clock before combine peer wait (vbid == 0)
TEL_T_END = 10  # wall clock at combine completion (last block)

TEL_T_FLAG0 = 16  # [16..23] wall clock when peer p's stage1 off_flags[p] arrived
TEL_T_RET_FLAG0 = 24  # [24..31] wall clock when peer p's stage2 return flag arrived
TEL_T_RET_SIG0 = 32  # [32..39] wall clock when peer p's stage2 SDMA signal arrived

TEL_XCD_T0 = 40  # [40..47] wall clock at GEMM1 start on XCD 0..7 (bid in 1..8)
TEL_XCD_C0 = 48  # [48..55] shader clock at GEMM1 start on XCD 0..7
TEL_XCD_T1 = 56  # [56..63] wall clock at GEMM2 end on XCD 0..7
TEL_XCD_C1 = 64  # [64..71] shader clock at GEMM2 end on XCD 0..7


def tel_buffer_words(ring_size: int) -> int:
    """Total ``int64`` words for a telemetry ring buffer of ``ring_size`` slots."""
    if ring_size < 1 or ring_size & (ring_size - 1):
        raise ValueError(f"telemetry_ring must be a power of two, got {ring_size}")
    return TEL_HDR + ring_size * TEL_WORDS


def _ticks_to_us(delta_ticks: int) -> float:
    return max(0.0, float(delta_ticks) / WALL_CLOCK_MHZ)


# ---------------------------------------------------------------------------
# Parsed single-call telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallTelemetry:
    """Parsed per-call timing, clock, and wait breakdown for one rank."""

    seq: int
    rank: int
    world_size: int
    tokens: int
    num_valid: int
    total_us: float
    prepare_us: float
    layout_wait_us: float
    layout_build_us: float
    compute_us: float
    gemm1_us: float
    gemm2_us: float
    combine_wait_us: float
    combine_reduce_us: float
    peer_flag_wait_us: tuple[float, ...]
    peer_ret_wait_us: tuple[float, ...]
    peer_link_wait_us: tuple[float, ...]
    xcd_clock_mhz: tuple[float, ...]
    eff_clock_mhz: float
    min_xcd_clock_mhz: float
    us_per_row: float

    def to_dict(self) -> dict:
        return asdict(self)


def parse_telemetry_slot(
    row: Sequence[int],
    *,
    rank: int,
    world_size: int,
) -> CallTelemetry:
    """Parse one raw ``TEL_WORDS`` int64 slice into a :class:`CallTelemetry`."""
    seq = int(row[TEL_SEQ])
    tokens = int(row[TEL_TOKENS])
    num_valid = int(row[TEL_NUM_VALID])

    t_start = int(row[TEL_T_START])
    t_lwait = int(row[TEL_T_LAYOUT_WAIT])
    t_g1 = int(row[TEL_T_G1_START])
    t_g2s = int(row[TEL_T_G2_START])
    t_g2e = int(row[TEL_T_G2_END])
    t_hb = int(row[TEL_T_HANDOFF_B])
    t_cwait = int(row[TEL_T_COMB_WAIT])
    t_end = int(row[TEL_T_END])

    peer_flag_wait = []
    peer_ret_wait = []
    peer_link_wait = []
    max_flag_t = t_lwait
    max_sig_t = t_cwait

    for p in range(world_size):
        if p == rank:
            peer_flag_wait.append(0.0)
            peer_ret_wait.append(0.0)
            peer_link_wait.append(0.0)
            continue
        tf = int(row[TEL_T_FLAG0 + p])
        trf = int(row[TEL_T_RET_FLAG0 + p])
        trs = int(row[TEL_T_RET_SIG0 + p])
        peer_flag_wait.append(_ticks_to_us(tf - t_lwait) if tf > 0 and t_lwait > 0 else 0.0)
        peer_ret_wait.append(_ticks_to_us(trf - t_cwait) if trf > 0 and t_cwait > 0 else 0.0)
        peer_link_wait.append(_ticks_to_us(trs - trf) if trs > 0 and trf > 0 else 0.0)
        if tf > max_flag_t:
            max_flag_t = tf
        if trs > max_sig_t:
            max_sig_t = trs

    xcd_clocks = []
    valid_clocks = []
    for x in range(MAX_XCDS):
        dt = int(row[TEL_XCD_T1 + x]) - int(row[TEL_XCD_T0 + x])
        dc = int(row[TEL_XCD_C1 + x]) - int(row[TEL_XCD_C0 + x])
        if dt > 0 and dc > 0:
            mhz = (float(dc) / float(dt)) * WALL_CLOCK_MHZ
            xcd_clocks.append(mhz)
            valid_clocks.append(mhz)
        else:
            xcd_clocks.append(0.0)

    eff_clock = statistics.median(valid_clocks) if valid_clocks else 0.0
    min_clock = min(valid_clocks) if valid_clocks else 0.0

    compute_us = _ticks_to_us(t_hb - t_g1) if t_hb >= t_g1 and t_g1 > 0 else 0.0
    us_per_row = (compute_us / float(num_valid)) if num_valid > 0 else 0.0

    return CallTelemetry(
        seq=seq,
        rank=rank,
        world_size=world_size,
        tokens=tokens,
        num_valid=num_valid,
        total_us=_ticks_to_us(t_end - t_start) if t_end > t_start > 0 else 0.0,
        prepare_us=_ticks_to_us(t_lwait - t_start) if t_lwait > t_start > 0 else 0.0,
        layout_wait_us=_ticks_to_us(max_flag_t - t_lwait),
        layout_build_us=_ticks_to_us(t_g1 - max_flag_t) if t_g1 > max_flag_t else 0.0,
        compute_us=compute_us,
        gemm1_us=_ticks_to_us(t_g2s - t_g1) if t_g2s > t_g1 > 0 else 0.0,
        gemm2_us=_ticks_to_us(t_g2e - t_g2s) if t_g2e > t_g2s > 0 else 0.0,
        combine_wait_us=_ticks_to_us(max_sig_t - t_cwait),
        combine_reduce_us=_ticks_to_us(t_end - max_sig_t) if t_end > max_sig_t else 0.0,
        peer_flag_wait_us=tuple(peer_flag_wait),
        peer_ret_wait_us=tuple(peer_ret_wait),
        peer_link_wait_us=tuple(peer_link_wait),
        xcd_clock_mhz=tuple(xcd_clocks),
        eff_clock_mhz=eff_clock,
        min_xcd_clock_mhz=min_clock,
        us_per_row=us_per_row,
    )


def drain_ring_buffer(
    host_buf: torch.Tensor,
    last_seq: int,
    *,
    rank: int,
    world_size: int,
) -> tuple[list[CallTelemetry], int]:
    """Extract all newly committed records (``seq > last_seq``) in ascending sequence order."""
    raw = host_buf.tolist()
    committed_seq = int(raw[0])
    ring_mask = int(raw[1])
    ring_size = ring_mask + 1
    if committed_seq <= last_seq or ring_size <= 0:
        return [], last_seq

    # If the ring wrapped faster than the host drained it, jump to the oldest surviving slot.
    start_seq = max(last_seq + 1, committed_seq - ring_size + 1)
    records: list[CallTelemetry] = []
    newest = last_seq
    for seq in range(start_seq, committed_seq + 1):
        slot = (seq - 1) & ring_mask
        off = TEL_HDR + slot * TEL_WORDS
        row = raw[off : off + TEL_WORDS]
        # Verify the slot belongs to this exact seq (guards against concurrent wrap).
        if int(row[TEL_SEQ]) != seq:
            continue
        records.append(parse_telemetry_slot(row, rank=rank, world_size=world_size))
        newest = seq
    return records, newest


# ---------------------------------------------------------------------------
# Straggler classification (EMA + hysteresis)
# ---------------------------------------------------------------------------


class StragglerKind(Flag):
    """Root-cause classification bitmask for a slow rank."""

    NONE = 0
    THERMAL_CLOCK = auto()  # shader clock drop (global or single-XCD throttling)
    COMPUTE_SLOW = auto()  # elevated us/row despite normal shader clock (HBM/ECC/etc.)
    ROUTE_HOT = auto()  # disproportionately many received expert rows
    ARRIVAL_SKEW = auto()  # peers consistently wait for this rank's stage1 route flag
    LINK_SLOW = auto()  # peers consistently wait for this rank's stage2 SDMA drain


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and smoothing parameters for :class:`StragglerDetector`."""

    ema_alpha: float = 0.25
    enter_streak: int = 3
    exit_streak: int = 8

    # Physical throttling (shader clock drop vs node median)
    clock_drop_enter: float = 0.08  # >= 8% below median MHz
    clock_drop_exit: float = 0.02

    # Normalized compute slowdown (us/row vs node median)
    rate_slow_enter: float = 0.12  # >= 12% slower per row
    rate_slow_exit: float = 0.05
    min_rows_for_rate: int = 256

    # Routing hot-spot (received rows and compute time vs node median)
    hot_row_enter: float = 0.25  # >= 25% more rows than median
    hot_row_exit: float = 0.10
    compute_slow_enter: float = 0.12

    # Arrival skew (peers waiting on this rank's off_flags vs node median)
    arrival_wait_enter_us: float = 20.0
    arrival_excess_enter_us: float = 15.0
    arrival_rel_enter: float = 0.20
    arrival_wait_exit_us: float = 8.0

    # SDMA/xGMI return link delay (t_ret_sig - t_ret_flag excess vs node median)
    link_wait_enter_us: float = 20.0
    link_excess_enter_us: float = 15.0
    link_rel_enter: float = 0.25
    link_wait_exit_us: float = 8.0

    # Lower bound on recommended capacity weight for downstream schedulers
    min_weight: float = 0.25


@dataclass(frozen=True)
class RankDiagnosis:
    """Per-rank smoothed metrics and active straggler classification."""

    rank: int
    kinds: StragglerKind
    is_straggler: bool
    severity: float
    recommended_weight: float
    eff_clock_mhz: float
    min_xcd_clock_mhz: float
    us_per_row: float
    compute_us: float
    num_valid: float
    arrival_wait_us: float
    link_wait_us: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kinds"] = [k.name for k in StragglerKind if k != StragglerKind.NONE and k in self.kinds]
        return d


@dataclass(frozen=True)
class StragglerReport:
    """Node-wide diagnosis produced by :class:`StragglerDetector`."""

    seq: int
    timestamp_s: float
    world_size: int
    straggler_ranks: tuple[int, ...]
    ranks: tuple[RankDiagnosis, ...]

    def to_dict(self) -> dict:
        return {
            "seq": self.seq,
            "timestamp_s": self.timestamp_s,
            "world_size": self.world_size,
            "straggler_ranks": list(self.straggler_ranks),
            "ranks": [r.to_dict() for r in self.ranks],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


@dataclass
class _RankEmaState:
    eff_clock_mhz: float = 0.0
    min_xcd_clock_mhz: float = 0.0
    us_per_row: float = 0.0
    compute_us: float = 0.0
    num_valid: float = 0.0
    arrival_wait_us: float = 0.0
    link_wait_us: float = 0.0
    initialized: bool = False
    active: StragglerKind = StragglerKind.NONE
    enter_counts: dict[StragglerKind, int] = field(default_factory=dict)
    exit_counts: dict[StragglerKind, int] = field(default_factory=dict)


class StragglerDetector:
    """Multi-rank EMA + hysteresis straggler classifier."""

    def __init__(self, world_size: int, config: DetectorConfig | None = None):
        if not 2 <= world_size <= MAX_PEERS:
            raise ValueError(f"world_size must be in [2, {MAX_PEERS}], got {world_size}")
        self.world_size = world_size
        self.cfg = config or DetectorConfig()
        self._state = [_RankEmaState() for _ in range(world_size)]
        self._updates = 0

    def reset(self) -> None:
        self._state = [_RankEmaState() for _ in range(self.world_size)]
        self._updates = 0

    def _ema(self, prev: float, val: float, initialized: bool) -> float:
        if not initialized or prev <= 0.0:
            return val
        a = self.cfg.ema_alpha
        return a * val + (1.0 - a) * prev

    def _apply_hysteresis(
        self,
        st: _RankEmaState,
        kind: StragglerKind,
        enter_cond: bool,
        exit_cond: bool,
    ) -> None:
        if kind in st.active:
            if exit_cond:
                st.exit_counts[kind] = st.exit_counts.get(kind, 0) + 1
                if st.exit_counts[kind] >= self.cfg.exit_streak:
                    st.active &= ~kind
                    st.exit_counts[kind] = 0
                    st.enter_counts[kind] = 0
            else:
                st.exit_counts[kind] = 0
        else:
            if enter_cond:
                st.enter_counts[kind] = st.enter_counts.get(kind, 0) + 1
                if st.enter_counts[kind] >= self.cfg.enter_streak:
                    st.active |= kind
                    st.enter_counts[kind] = 0
                    st.exit_counts[kind] = 0
            else:
                st.enter_counts[kind] = 0

    def update(self, samples: Sequence[CallTelemetry]) -> StragglerReport:
        """Ingest one :class:`CallTelemetry` per rank for the same call/window and diagnose."""
        by_rank = {s.rank: s for s in samples}
        if len(by_rank) != self.world_size:
            raise ValueError(
                f"expected samples for all {self.world_size} ranks, got ranks {sorted(by_rank)}"
            )

        self._updates += 1
        seq = max(s.seq for s in samples)

        # Cross-rank peer waits observed by OTHER ranks for each target rank r.
        arrival_obs = []
        link_obs = []
        for r in range(self.world_size):
            flag_waits = [
                by_rank[other].peer_flag_wait_us[r]
                for other in range(self.world_size)
                if other != r
            ]
            l_waits = [
                by_rank[other].peer_link_wait_us[r]
                for other in range(self.world_size)
                if other != r
            ]
            arrival_obs.append(statistics.median(flag_waits) if flag_waits else 0.0)
            link_obs.append(statistics.median(l_waits) if l_waits else 0.0)

        for r in range(self.world_size):
            s = by_rank[r]
            st = self._state[r]
            init = st.initialized
            # Only sample shader clock and per-row rate on loaded ranks (unloaded ranks run
            # at higher boost clock and would skew the loaded node median).
            loaded = s.num_valid >= self.cfg.min_rows_for_rate
            if loaded and s.eff_clock_mhz > 0.0:
                st.eff_clock_mhz = self._ema(st.eff_clock_mhz, s.eff_clock_mhz, init)
            if loaded and s.min_xcd_clock_mhz > 0.0:
                st.min_xcd_clock_mhz = self._ema(st.min_xcd_clock_mhz, s.min_xcd_clock_mhz, init)
            if loaded and s.us_per_row > 0.0:
                st.us_per_row = self._ema(st.us_per_row, s.us_per_row, init)
            st.compute_us = self._ema(st.compute_us, s.compute_us, init)
            st.num_valid = self._ema(st.num_valid, float(s.num_valid), init)
            st.arrival_wait_us = self._ema(st.arrival_wait_us, arrival_obs[r], init)
            st.link_wait_us = self._ema(st.link_wait_us, link_obs[r], init)
            st.initialized = True

        # Node medians across ranks
        valid_clks = [
            st.eff_clock_mhz
            for st in self._state
            if st.eff_clock_mhz > 0.0 and st.num_valid >= self.cfg.min_rows_for_rate
        ]
        med_clk = statistics.median(valid_clks) if len(valid_clks) >= 2 else 0.0
        valid_rates = [
            st.us_per_row
            for st in self._state
            if st.us_per_row > 0.0 and st.num_valid >= self.cfg.min_rows_for_rate
        ]
        med_rate = statistics.median(valid_rates) if len(valid_rates) >= 2 else 0.0
        med_compute = statistics.median([st.compute_us for st in self._state])
        med_rows = statistics.median([st.num_valid for st in self._state])
        mean_rows = sum(st.num_valid for st in self._state) / float(self.world_size)
        ref_rows = med_rows if med_rows > 0.0 else mean_rows
        med_arrival = statistics.median([st.arrival_wait_us for st in self._state])
        med_link = statistics.median([st.link_wait_us for st in self._state])

        diags: list[RankDiagnosis] = []
        stragglers: list[int] = []
        cfg = self.cfg

        for r, st in enumerate(self._state):
            # 1. Thermal / shader clock throttling (global or single-XCD)
            clk_drop = 0.0
            if med_clk > 0.0 and st.eff_clock_mhz > 0.0:
                worst_clk = min(st.eff_clock_mhz, st.min_xcd_clock_mhz or st.eff_clock_mhz)
                clk_drop = max(0.0, (med_clk - worst_clk) / med_clk)
            self._apply_hysteresis(
                st,
                StragglerKind.THERMAL_CLOCK,
                clk_drop >= cfg.clock_drop_enter,
                clk_drop <= cfg.clock_drop_exit,
            )

            # 2. Normalized compute slowdown (us/row) without attributing thermal twice if clock normal
            rate_slow = 0.0
            if med_rate > 0.0 and st.us_per_row > 0.0:
                rate_slow = max(0.0, (st.us_per_row - med_rate) / med_rate)
            self._apply_hysteresis(
                st,
                StragglerKind.COMPUTE_SLOW,
                rate_slow >= cfg.rate_slow_enter,
                rate_slow <= cfg.rate_slow_exit,
            )

            # 3. Routing hot-spot (more rows AND longer compute)
            row_excess = ((st.num_valid - ref_rows) / ref_rows) if ref_rows > 0.0 else 0.0
            comp_excess = (
                ((st.compute_us - med_compute) / med_compute) if med_compute > 0.0 else 0.0
            )
            self._apply_hysteresis(
                st,
                StragglerKind.ROUTE_HOT,
                row_excess >= cfg.hot_row_enter and comp_excess >= cfg.compute_slow_enter,
                row_excess <= cfg.hot_row_exit,
            )

            # 4. Arrival skew (other ranks wait significantly longer on this rank's stage1 flag)
            arr_excess = max(0.0, st.arrival_wait_us - med_arrival)
            arr_need = max(cfg.arrival_excess_enter_us, cfg.arrival_rel_enter * med_arrival)
            self._apply_hysteresis(
                st,
                StragglerKind.ARRIVAL_SKEW,
                st.arrival_wait_us >= cfg.arrival_wait_enter_us and arr_excess >= arr_need,
                arr_excess <= cfg.arrival_wait_exit_us,
            )

            # 5. Link slow (stage2 SDMA drain wait exceeds node median, not uniform transfer time)
            link_excess = max(0.0, st.link_wait_us - med_link)
            link_need = max(cfg.link_excess_enter_us, cfg.link_rel_enter * med_link)
            self._apply_hysteresis(
                st,
                StragglerKind.LINK_SLOW,
                st.link_wait_us >= cfg.link_wait_enter_us and link_excess >= link_need,
                link_excess <= cfg.link_wait_exit_us,
            )

            is_slow = st.active != StragglerKind.NONE
            if is_slow:
                stragglers.append(r)

            # Severity and recommended capacity weight for downstream DP / EPLB / Shared schedulers
            severity = 0.0
            if is_slow:
                arr_ratio = (
                    (arr_excess / med_compute) if med_compute > 0.0 else (arr_excess / 100.0)
                )
                severity = max(clk_drop, rate_slow, max(0.0, comp_excess), arr_ratio)

            weight = 1.0 / (1.0 + severity) if is_slow else 1.0
            weight = max(cfg.min_weight, min(1.0, weight))

            diags.append(
                RankDiagnosis(
                    rank=r,
                    kinds=st.active,
                    is_straggler=is_slow,
                    severity=round(severity, 4),
                    recommended_weight=round(weight, 4),
                    eff_clock_mhz=round(st.eff_clock_mhz, 2),
                    min_xcd_clock_mhz=round(st.min_xcd_clock_mhz, 2),
                    us_per_row=round(st.us_per_row, 6),
                    compute_us=round(st.compute_us, 3),
                    num_valid=round(st.num_valid, 1),
                    arrival_wait_us=round(st.arrival_wait_us, 3),
                    link_wait_us=round(st.link_wait_us, 3),
                )
            )

        return StragglerReport(
            seq=seq,
            timestamp_s=time.time(),
            world_size=self.world_size,
            straggler_ranks=tuple(stragglers),
            ranks=tuple(diags),
        )


# ---------------------------------------------------------------------------
# Asynchronous non-blocking reporter
# ---------------------------------------------------------------------------


class JsonlSink:
    """Thread-safe JSONL file sink for :class:`AsyncTelemetryReporter`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def __call__(self, item: CallTelemetry | StragglerReport) -> None:
        line = json.dumps(item.to_dict(), sort_keys=True) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)


class AsyncTelemetryReporter:
    """Non-blocking background telemetry drainer and straggler reporter.

    Hot-path contract:
    - :meth:`maybe_snapshot` never blocks or synchronizes the compute stream. It schedules an
      asynchronous D2H copy on a dedicated side CUDA stream only when no previous copy is in
      flight, and records a CUDA event.
    - A daemon background thread polls the CUDA event without blocking the GPU, drains newly
      committed ring records, runs optional cross-rank gathering and :class:`StragglerDetector`,
      and delivers results to user callbacks.
    """

    def __init__(
        self,
        tel_buf: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        snapshot_every: int = 1,
        poll_interval_ms: float = 20.0,
        detector: StragglerDetector | None = None,
        gather_fn: Callable[[CallTelemetry], Sequence[CallTelemetry] | None] | None = None,
        on_sample: Callable[[CallTelemetry], None] | None = None,
        on_report: Callable[[StragglerReport], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ):
        if snapshot_every < 1:
            raise ValueError(f"snapshot_every must be >= 1, got {snapshot_every}")
        self._tel_buf = tel_buf
        self.rank = rank
        self.world_size = world_size
        self.snapshot_every = snapshot_every
        self.poll_interval_s = max(0.001, float(poll_interval_ms) / 1000.0)
        self.detector = detector or StragglerDetector(world_size)
        self._gather_fn = gather_fn
        self._on_sample = on_sample
        self._on_report = on_report
        self._on_error = on_error

        self._is_cuda = tel_buf.is_cuda
        if self._is_cuda:
            self._host_buf = torch.empty(
                tel_buf.shape, dtype=tel_buf.dtype, pin_memory=True
            )
            self._copy_stream = torch.cuda.Stream(device=tel_buf.device, priority=0)
            self._copy_event = torch.cuda.Event(enable_timing=False)
        else:
            self._host_buf = torch.zeros(tel_buf.shape, dtype=tel_buf.dtype)
            self._copy_stream = None
            self._copy_event = None

        self._lock = threading.Lock()
        self._copy_pending = False
        self._calls_seen = 0
        self._last_seq = 0
        self._latest_sample: CallTelemetry | None = None
        self._latest_report: StragglerReport | None = None
        self._dropped_snapshots = 0

        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def latest_sample(self) -> CallTelemetry | None:
        return self._latest_sample

    @property
    def latest_report(self) -> StragglerReport | None:
        return self._latest_report

    @property
    def dropped_snapshots(self) -> int:
        return self._dropped_snapshots

    def start(self) -> AsyncTelemetryReporter:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"mega-moe-telemetry-r{self.rank}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def __enter__(self) -> AsyncTelemetryReporter:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def maybe_snapshot(self, compute_stream: torch.cuda.Stream | None = None) -> bool:
        """Schedule a non-blocking D2H snapshot if idle. Never synchronizes the compute stream."""
        self._calls_seen += 1
        if self._calls_seen % self.snapshot_every != 0:
            return False
        if not self._lock.acquire(blocking=False):
            self._dropped_snapshots += 1
            return False
        try:
            if self._copy_pending:
                self._dropped_snapshots += 1
                return False
            if self._is_cuda:
                if torch.cuda.is_current_stream_capturing():
                    return False
                cstream = (
                    torch.cuda.current_stream(self._tel_buf.device)
                    if compute_stream is None
                    else compute_stream
                )
                assert self._copy_stream is not None and self._copy_event is not None
                self._copy_stream.wait_stream(cstream)
                with torch.cuda.stream(self._copy_stream):
                    self._host_buf.copy_(self._tel_buf, non_blocking=True)
                    self._copy_event.record(self._copy_stream)
            else:
                self._host_buf.copy_(self._tel_buf)
            self._copy_pending = True
            self._wake_evt.set()
            return True
        finally:
            self._lock.release()

    def poll_once(self) -> list[CallTelemetry]:
        """Process one completed snapshot if ready (non-blocking). Returns parsed samples."""
        with self._lock:
            if not self._copy_pending:
                return []
            if self._is_cuda:
                assert self._copy_event is not None
                if not self._copy_event.query():
                    return []
            records, self._last_seq = drain_ring_buffer(
                self._host_buf,
                self._last_seq,
                rank=self.rank,
                world_size=self.world_size,
            )
            self._copy_pending = False

        for rec in records:
            self._latest_sample = rec
            if self._on_sample is not None:
                self._on_sample(rec)
            if self._gather_fn is not None:
                gathered = self._gather_fn(rec)
                if gathered is not None:
                    report = self.detector.update(gathered)
                    self._latest_report = report
                    if self._on_report is not None:
                        self._on_report(report)
        return records

    def flush(self, *, synchronize_copy: bool = True) -> list[CallTelemetry]:
        """Drain any pending snapshot synchronously (for tests or shutdown)."""
        if synchronize_copy and self._is_cuda and self._copy_event is not None:
            with self._lock:
                pending = self._copy_pending
            if pending:
                self._copy_event.synchronize()
        return self.poll_once()

    def _run_loop(self) -> None:
        while not self._stop_evt.is_set():
            self._wake_evt.wait(timeout=self.poll_interval_s)
            self._wake_evt.clear()
            try:
                self.poll_once()
            except Exception as exc:  # pragma: no cover - defensive background guard
                if self._on_error is not None:
                    self._on_error(exc)
