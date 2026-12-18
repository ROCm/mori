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
"""SGLang EPLB-style GPU buffer straggler recorder and Scheduler input adapter.

Follows SGLang's ``ExpertDistributionRecorder`` / ``ExpertDistributionMetrics`` architecture:

1. **In-pass (GPU only, CUDA-Graph safe)**: ``MegaMoeOp(..., telemetry=True)`` writes per-layer
   stamps straight into its device ring buffer ``_tel_buf`` with zero host sync.
2. **Pass end (GPU only, zero host sync)**: :class:`GpuStragglerRecorder` slices the pass's
   ``num_layers`` ring slots on GPU, summarizes them into a tiny per-rank float32 vector, runs a
   single GPU collective (``all_gather_into_tensor`` or ``all_reduce``), appends into a GPU
   circular window buffer, computes per-rank straggler masks and capacity weights on GPU, and
   attaches a :class:`StragglerMetrics` holder to the pass outputs.
3. **Overlap D2H (SGLang ``GenerationBatchResult.copy_to_cpu`` contract)**:
   :meth:`StragglerMetrics.map_device_tensors` lets SGLang's existing ``_async_d2h`` + ``copy_done``
   event copy the ~300-byte metrics to pinned CPU alongside ``next_token_ids``—no extra stream,
   no background thread, and no extra ``torch.cuda.synchronize()``.
4. **Scheduler input**: after ``copy_done.synchronize()``, the scheduler calls
   :meth:`StragglerMetrics.to_scheduler_input` to get :class:`SchedulerStragglerInput` with
   per-rank capacity weights, DP token-budget allocation, and straggler root-cause flags.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist

from .telemetry import (
    MAX_PEERS,
    MAX_XCDS,
    TEL_HDR,
    TEL_NUM_VALID,
    TEL_T_END,
    TEL_T_FLAG0,
    TEL_T_G1_START,
    TEL_T_HANDOFF_B,
    TEL_T_LAYOUT_WAIT,
    TEL_T_START,
    TEL_T_RET_FLAG0,
    TEL_T_RET_SIG0,
    TEL_WORDS,
    TEL_XCD_C0,
    TEL_XCD_C1,
    TEL_XCD_T0,
    TEL_XCD_T1,
    WALL_CLOCK_MHZ,
    DetectorConfig,
    StragglerKind,
)

# Per-rank local summary vector layout (float32, length 6 + 2 * MAX_PEERS = 22 words = 88 B)
_LOC_EFF_CLK = 0
_LOC_MIN_CLK = 1
_LOC_COMPUTE_US = 2
_LOC_NUM_VALID = 3
_LOC_US_PER_ROW = 4
_LOC_LOADED_FLAG = 5
_LOC_FLAG_WAIT0 = 6  # [6..13] this rank's wait on peer p's stage1 off_flags
_LOC_LINK_WAIT0 = 6 + MAX_PEERS  # [14..21] this rank's wait on peer p's stage2 SDMA drain
_LOC_DP_US = 6 + 2 * MAX_PEERS  # 22: inter-layer non-MoE (Attention + Shared Expert) time
_LOC_DISPATCH_US = _LOC_DP_US + 1  # 23: dispatch + arrival wait + layout (t_g1 - t_start)
_LOC_COMBINE_US = _LOC_DP_US + 2  # 24: return transfer + combine (t_end - t_hb)
_LOC_TOTAL_MOE_US = _LOC_DP_US + 3  # 25: full MegaMoeOp kernel time (t_end - t_start)
LOCAL_STAT_DIM = _LOC_DP_US + 4

# Stage timing vector layout [5] (float32, microseconds)
STAGE_DP = 0
STAGE_DISPATCH = 1
STAGE_COMPUTE = 2
STAGE_COMBINE = 3
STAGE_TOTAL_MOE = 4
STAGE_STAT_DIM = 5


def extract_pass_stats_gpu(
    tel_buf: torch.Tensor,
    *,
    num_layers: int,
    rank: int,
    world_size: int,
    min_rows_for_rate: int = 256,
) -> torch.Tensor:
    """Summarize the last ``num_layers`` calls in ``tel_buf`` entirely on GPU (zero host sync).

    Returns a 1-D ``float32`` tensor of length :data:`LOCAL_STAT_DIM` on ``tel_buf.device``.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    device = tel_buf.device

    # Device-side ring indexing: last `num_layers` committed slots [seq - num_layers .. seq - 1].
    seq_dev = tel_buf[0]  # int64 scalar tensor on GPU
    ring_mask = tel_buf[1]  # int64 scalar tensor on GPU
    offsets = torch.arange(num_layers, dtype=torch.int64, device=device)
    target_seqs = seq_dev - offsets  # [L], 1-based expected seq
    valid_layer = target_seqs > 0
    slots = (target_seqs - 1).clamp_min(0) & ring_mask
    base = TEL_HDR + slots * TEL_WORDS  # [L]
    word_idx = base.unsqueeze(1) + torch.arange(TEL_WORDS, dtype=torch.int64, device=device).unsqueeze(0)
    rows = tel_buf[word_idx]  # [L, TEL_WORDS] int64

    # Only include slots whose committed TEL_SEQ matches target_seqs (guards against empty/wrap).
    committed = valid_layer & (rows[:, 0] == target_seqs)
    n_valid_layers = committed.sum().clamp_min(1).to(torch.float32)
    mask_f = committed.to(torch.float32)

    # Stage timings & received rows (100 MHz wall clock -> microseconds)
    t_start = rows[:, TEL_T_START]
    t_g1 = rows[:, TEL_T_G1_START]
    t_hb = rows[:, TEL_T_HANDOFF_B]
    t_end = rows[:, TEL_T_END]
    disp_ok = committed & (t_g1 >= t_start) & (t_start > 0)
    comp_ok = committed & (t_hb >= t_g1) & (t_g1 > 0)
    comb_ok = committed & (t_end >= t_hb) & (t_hb > 0)
    tot_ok = committed & (t_end >= t_start) & (t_start > 0)

    disp_us_l = torch.where(disp_ok, (t_g1 - t_start).clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ, torch.zeros_like(mask_f))
    comp_us_l = torch.where(comp_ok, (t_hb - t_g1).clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ, torch.zeros_like(mask_f))
    comb_us_l = torch.where(comb_ok, (t_end - t_hb).clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ, torch.zeros_like(mask_f))
    tot_us_l = torch.where(tot_ok, (t_end - t_start).clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ, torch.zeros_like(mask_f))
    num_valid_l = rows[:, TEL_NUM_VALID].clamp_min(0).to(torch.float32) * mask_f

    dispatch_us = disp_us_l.sum() / disp_ok.sum().clamp_min(1).to(torch.float32)
    compute_us = comp_us_l.sum() / comp_ok.sum().clamp_min(1).to(torch.float32)
    combine_us = comb_us_l.sum() / comb_ok.sum().clamp_min(1).to(torch.float32)
    total_moe_us = tot_us_l.sum() / tot_ok.sum().clamp_min(1).to(torch.float32)
    num_valid = num_valid_l.sum() / n_valid_layers

    # Inter-layer DP time (Attention + Shared Expert + Router): t_start[L] - t_end[L-1].
    # rows[0] is latest layer (seq), rows[1] is previous layer (seq - 1).
    if num_layers >= 2:
        t_start_curr = t_start[:-1]
        t_end_prev = t_end[1:]
        gap_ticks = t_start_curr - t_end_prev
        gap_ok = committed[:-1] & committed[1:] & (t_end_prev > 0) & (gap_ticks > 0)
        gap_us = torch.where(
            gap_ok,
            gap_ticks.clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ,
            torch.zeros((num_layers - 1,), dtype=torch.float32, device=device),
        )
        dp_us = gap_us.sum() / gap_ok.sum().clamp_min(1).to(torch.float32)
    else:
        dp_us = torch.zeros((), dtype=torch.float32, device=device)

    # Loaded layers only for shader clock & us/row (avoids 0-row unloaded boost clock skew)
    loaded_l = committed & (rows[:, TEL_NUM_VALID] >= min_rows_for_rate)
    loaded_f = loaded_l.to(torch.float32)
    n_loaded = loaded_f.sum()
    loaded_any = (n_loaded > 0).to(torch.float32)
    n_loaded_safe = n_loaded.clamp_min(1.0)

    us_per_row_l = torch.where(
        loaded_l,
        comp_us_l / num_valid_l.clamp_min(1.0),
        torch.zeros_like(comp_us_l),
    )
    us_per_row = us_per_row_l.sum() / n_loaded_safe

    # Per-XCD effective shader clock: (dc / dt) * 100 MHz over [L, 8]
    dt_xcd = (rows[:, TEL_XCD_T1 : TEL_XCD_T1 + MAX_XCDS] - rows[:, TEL_XCD_T0 : TEL_XCD_T0 + MAX_XCDS])
    dc_xcd = (rows[:, TEL_XCD_C1 : TEL_XCD_C1 + MAX_XCDS] - rows[:, TEL_XCD_C0 : TEL_XCD_C0 + MAX_XCDS])
    xcd_ok = loaded_l.unsqueeze(1) & (dt_xcd > 0) & (dc_xcd > 0)
    xcd_clk = torch.where(
        xcd_ok,
        (dc_xcd.to(torch.float32) / dt_xcd.clamp_min(1).to(torch.float32)) * WALL_CLOCK_MHZ,
        torch.zeros((num_layers, MAX_XCDS), dtype=torch.float32, device=device),
    )
    # Mean across valid XCDs per loaded layer, and min across valid XCDs per loaded layer
    xcd_ok_f = xcd_ok.to(torch.float32)
    xcd_cnt = xcd_ok_f.sum(dim=1).clamp_min(1.0)
    layer_eff_clk = (xcd_clk.sum(dim=1) / xcd_cnt) * loaded_f
    eff_clock_mhz = layer_eff_clk.sum() / n_loaded_safe

    big = torch.full_like(xcd_clk, 1e9)
    layer_min_clk = torch.where(xcd_ok, xcd_clk, big).amin(dim=1)
    layer_min_clk = torch.where(loaded_l & (layer_min_clk < 1e8), layer_min_clk, torch.zeros_like(layer_min_clk))
    min_xcd_clock_mhz = layer_min_clk.sum() / n_loaded_safe

    # Per-peer arrival waits & SDMA link drain waits [L, MAX_PEERS]
    t_lwait = rows[:, TEL_T_LAYOUT_WAIT].unsqueeze(1)
    t_flag = rows[:, TEL_T_FLAG0 : TEL_T_FLAG0 + MAX_PEERS]
    flag_ok = committed.unsqueeze(1) & (t_flag > 0) & (t_lwait > 0)
    flag_wait = torch.where(
        flag_ok,
        (t_flag - t_lwait).clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ,
        torch.zeros((num_layers, MAX_PEERS), dtype=torch.float32, device=device),
    )
    flag_wait_mean = flag_wait.sum(dim=0) / n_valid_layers  # [MAX_PEERS]

    t_rf = rows[:, TEL_T_RET_FLAG0 : TEL_T_RET_FLAG0 + MAX_PEERS]
    t_rs = rows[:, TEL_T_RET_SIG0 : TEL_T_RET_SIG0 + MAX_PEERS]
    link_ok = committed.unsqueeze(1) & (t_rs > 0) & (t_rf > 0)
    link_wait = torch.where(
        link_ok,
        (t_rs - t_rf).clamp_min(0).to(torch.float32) / WALL_CLOCK_MHZ,
        torch.zeros((num_layers, MAX_PEERS), dtype=torch.float32, device=device),
    )
    link_wait_mean = link_wait.sum(dim=0) / n_valid_layers  # [MAX_PEERS]

    # Zero out self and out-of-world peer slots
    peer_ids = torch.arange(MAX_PEERS, device=device)
    peer_valid = (peer_ids < world_size) & (peer_ids != rank)
    flag_wait_mean = torch.where(peer_valid, flag_wait_mean, torch.zeros_like(flag_wait_mean))
    link_wait_mean = torch.where(peer_valid, link_wait_mean, torch.zeros_like(link_wait_mean))

    out = torch.zeros(LOCAL_STAT_DIM, dtype=torch.float32, device=device)
    out[_LOC_EFF_CLK] = eff_clock_mhz
    out[_LOC_MIN_CLK] = min_xcd_clock_mhz
    out[_LOC_COMPUTE_US] = compute_us
    out[_LOC_NUM_VALID] = num_valid
    out[_LOC_US_PER_ROW] = us_per_row
    out[_LOC_LOADED_FLAG] = loaded_any
    out[_LOC_FLAG_WAIT0 : _LOC_FLAG_WAIT0 + MAX_PEERS] = flag_wait_mean
    out[_LOC_LINK_WAIT0 : _LOC_LINK_WAIT0 + MAX_PEERS] = link_wait_mean
    out[_LOC_DP_US] = dp_us
    out[_LOC_DISPATCH_US] = dispatch_us
    out[_LOC_COMBINE_US] = combine_us
    out[_LOC_TOTAL_MOE_US] = total_moe_us
    return out


def _gpu_median_1d(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute median of valid entries of a 1-D GPU tensor without host sync (0 if < 2 valid)."""
    n_valid = valid_mask.sum()
    # Sort valid values first by placing invalid values at +inf.
    inf = torch.full_like(values, float("inf"))
    sorted_vals, _ = torch.sort(torch.where(valid_mask, values, inf))
    mid_lo = ((n_valid - 1) // 2).clamp_min(0)
    mid_hi = (n_valid // 2).clamp_min(0)
    med = 0.5 * (sorted_vals[mid_lo] + sorted_vals[mid_hi])
    return torch.where(n_valid >= 2, med, torch.zeros_like(med))


def diagnose_on_gpu(
    window_global: torch.Tensor,
    *,
    world_size: int,
    cfg: DetectorConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Classify stragglers and compute capacity weights purely on GPU (zero host sync).

    Args:
        window_global: ``[world_size, LOCAL_STAT_DIM]`` float32 smoothed metrics across all ranks.

    Returns:
        ``(rank_stats [W, 7], recommended_weights [W], straggler_mask [W] int32)`` on GPU.
    """
    device = window_global.device
    W = world_size

    eff_clk = window_global[:, _LOC_EFF_CLK]  # [W]
    min_clk = window_global[:, _LOC_MIN_CLK]  # [W]
    compute_us = window_global[:, _LOC_COMPUTE_US]  # [W]
    num_valid = window_global[:, _LOC_NUM_VALID]  # [W]
    us_per_row = window_global[:, _LOC_US_PER_ROW]  # [W]
    loaded_mask = (window_global[:, _LOC_LOADED_FLAG] > 0.5) & (num_valid >= cfg.min_rows_for_rate)

    # Cross-rank peer waits observed by OTHER ranks for each target rank r:
    # flag_mat[observer, target] -> median across observers != target.
    flag_mat = window_global[:, _LOC_FLAG_WAIT0 : _LOC_FLAG_WAIT0 + W]  # [W, W]
    link_mat = window_global[:, _LOC_LINK_WAIT0 : _LOC_LINK_WAIT0 + W]  # [W, W]
    eye = torch.eye(W, dtype=torch.bool, device=device)

    # Median over the (W - 1) non-self observers per target column
    inf_m = torch.full_like(flag_mat, float("inf"))
    sf, _ = torch.sort(torch.where(eye, inf_m, flag_mat), dim=0)
    sl, _ = torch.sort(torch.where(eye, inf_m, link_mat), dim=0)
    m_lo = (W - 2) // 2
    m_hi = (W - 1) // 2
    arrival_wait = 0.5 * (sf[m_lo] + sf[m_hi])  # [W]
    link_wait = 0.5 * (sl[m_lo] + sl[m_hi])  # [W]

    all_true = torch.ones(W, dtype=torch.bool, device=device)
    med_clk = _gpu_median_1d(eff_clk, loaded_mask & (eff_clk > 0.0))
    med_rate = _gpu_median_1d(us_per_row, loaded_mask & (us_per_row > 0.0))
    med_comp = _gpu_median_1d(compute_us, all_true)
    med_rows = _gpu_median_1d(num_valid, all_true)
    mean_rows = num_valid.mean()
    ref_rows = torch.where(med_rows > 0.0, med_rows, mean_rows)
    med_arr = _gpu_median_1d(arrival_wait, all_true)
    med_link = _gpu_median_1d(link_wait, all_true)

    # 1. Thermal clock throttling (loaded ranks only)
    worst_clk = torch.where(min_clk > 0.0, torch.minimum(eff_clk, min_clk), eff_clk)
    clk_drop = torch.where(
        loaded_mask & (med_clk > 0.0) & (eff_clk > 0.0),
        ((med_clk - worst_clk) / med_clk.clamp_min(1e-6)).clamp_min(0.0),
        torch.zeros_like(eff_clk),
    )
    is_thermal = clk_drop >= cfg.clock_drop_enter

    # 2. Normalized compute slowdown (us/row on loaded ranks)
    rate_slow = torch.where(
        loaded_mask & (med_rate > 0.0) & (us_per_row > 0.0),
        ((us_per_row - med_rate) / med_rate.clamp_min(1e-6)).clamp_min(0.0),
        torch.zeros_like(us_per_row),
    )
    is_comp_slow = rate_slow >= cfg.rate_slow_enter

    # 3. Routing hot-spot
    row_excess = torch.where(
        ref_rows > 0.0,
        ((num_valid - ref_rows) / ref_rows.clamp_min(1e-6)).clamp_min(0.0),
        torch.zeros_like(num_valid),
    )
    comp_excess = torch.where(
        med_comp > 0.0,
        ((compute_us - med_comp) / med_comp.clamp_min(1e-6)).clamp_min(0.0),
        torch.zeros_like(compute_us),
    )
    is_hot = (row_excess >= cfg.hot_row_enter) & (comp_excess >= cfg.compute_slow_enter)

    # 4. Arrival skew
    arr_excess = (arrival_wait - med_arr).clamp_min(0.0)
    arr_need = torch.maximum(
        torch.full_like(med_arr, cfg.arrival_excess_enter_us),
        cfg.arrival_rel_enter * med_arr,
    )
    is_arrival = (arrival_wait >= cfg.arrival_wait_enter_us) & (arr_excess >= arr_need)

    # 5. Link slow
    link_excess = (link_wait - med_link).clamp_min(0.0)
    link_need = torch.maximum(
        torch.full_like(med_link, cfg.link_excess_enter_us),
        cfg.link_rel_enter * med_link,
    )
    is_link = (link_wait >= cfg.link_wait_enter_us) & (link_excess >= link_need)

    mask = (
        is_thermal.to(torch.int32) * int(StragglerKind.THERMAL_CLOCK.value)
        + is_comp_slow.to(torch.int32) * int(StragglerKind.COMPUTE_SLOW.value)
        + is_hot.to(torch.int32) * int(StragglerKind.ROUTE_HOT.value)
        + is_arrival.to(torch.int32) * int(StragglerKind.ARRIVAL_SKEW.value)
        + is_link.to(torch.int32) * int(StragglerKind.LINK_SLOW.value)
    )

    is_slow = mask != 0
    comp_excess_us = (compute_us - med_comp).clamp_min(0.0)
    raw_slow_us = torch.maximum(torch.maximum(comp_excess_us, arr_excess), link_excess)
    slow_us = torch.where(is_slow, raw_slow_us, torch.zeros_like(raw_slow_us))
    arr_ratio = torch.where(med_comp > 0.0, arr_excess / med_comp.clamp_min(1e-6), arr_excess / 100.0)
    severity = torch.maximum(torch.maximum(clk_drop, rate_slow), torch.maximum(comp_excess, arr_ratio))
    slow_pct = torch.where(is_slow, severity * 100.0, torch.zeros_like(severity))
    weights = torch.where(
        is_slow,
        (1.0 / (1.0 + severity)).clamp(min=cfg.min_weight, max=1.0),
        torch.ones_like(severity),
    )

    dp_us = window_global[:, _LOC_DP_US]
    dispatch_us = window_global[:, _LOC_DISPATCH_US]
    combine_us = window_global[:, _LOC_COMBINE_US]
    total_moe_us = window_global[:, _LOC_TOTAL_MOE_US]
    dp_valid = dp_us > 0.0
    stage_us = torch.stack([
        _gpu_median_1d(dp_us, dp_valid),
        _gpu_median_1d(dispatch_us, all_true),
        med_comp,
        _gpu_median_1d(combine_us, all_true),
        _gpu_median_1d(total_moe_us, all_true),
    ])  # [STAGE_STAT_DIM]
    return slow_us, slow_pct, stage_us, dp_us, compute_us, weights, mask


class _GpuCircularBuffer:
    """Fixed-size GPU circular buffer mirroring SGLang EPLB's ``_Buffer``."""

    def __init__(self, item_shape: tuple[int, ...], buffer_size: int, dtype: torch.dtype, device: torch.device):
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        self._buf = torch.zeros((buffer_size, *item_shape), dtype=dtype, device=device)
        self._size = buffer_size
        self._idx = 0
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._buf.zero_()
        self._idx = 0
        self._count = 0

    def append(self, item: torch.Tensor) -> None:
        self._buf[self._idx].copy_(item)
        self._idx = (self._idx + 1) % self._size
        if self._count < self._size:
            self._count += 1

    def window_mean(self) -> torch.Tensor:
        if self._count == 0:
            return torch.zeros_like(self._buf[0])
        if self._count < self._size:
            return self._buf[: self._count].mean(dim=0)
        return self._buf.mean(dim=0)

    def snapshot(self) -> torch.Tensor:
        if self._count < self._size:
            return self._buf[: self._count].clone()
        return self._buf.clone()


def _stage_label(kind: StragglerKind) -> str:
    parts = []
    if StragglerKind.ARRIVAL_SKEW in kind:
        parts.append("dp")
    if kind & (StragglerKind.THERMAL_CLOCK | StragglerKind.COMPUTE_SLOW | StragglerKind.ROUTE_HOT):
        parts.append("moe")
    if StragglerKind.LINK_SLOW in kind:
        parts.append("link")
    return "+".join(parts) if parts else "unknown"


@dataclass(frozen=True)
class SlowRank:
    """One detected straggler rank, bottleneck stage, and slowdown over node median."""

    rank: int
    slow_us: float
    slow_pct: float
    stage: str = "moe"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "stage": self.stage,
            "slow_us": round(self.slow_us, 1),
            "slow_pct": round(self.slow_pct, 1),
        }


@dataclass(frozen=True)
class StageTiming:
    """Simple per-layer stage timings in microseconds (node median)."""

    dp: float
    dispatch: float
    compute: float
    combine: float
    total_moe: float

    def to_dict(self) -> dict[str, float]:
        return {
            "dp": round(self.dp, 1),
            "dispatch": round(self.dispatch, 1),
            "compute": round(self.compute, 1),
            "combine": round(self.combine, 1),
            "total_moe": round(self.total_moe, 1),
        }


@dataclass(frozen=True)
class SchedulerStragglerInput:
    """Minimal CPU input consumed by an upper-layer ``Scheduler`` on the next step."""

    forward_pass_id: int
    world_size: int
    stragglers: tuple[SlowRank, ...]
    stage_us: StageTiming
    rank_dp_us: tuple[float, ...]
    rank_moe_us: tuple[float, ...]
    rank_weights: tuple[float, ...]
    rank_kinds: tuple[StragglerKind, ...]

    @property
    def straggler_ranks(self) -> tuple[int, ...]:
        return tuple(s.rank for s in self.stragglers)

    def allocate_dp_tokens(self, total_tokens: int, *, min_tokens: int = 0) -> tuple[int, ...]:
        """Split ``total_tokens`` across DP ranks proportional to ``rank_weights``."""
        if total_tokens < 0:
            raise ValueError(f"total_tokens must be >= 0, got {total_tokens}")
        W = self.world_size
        floor_total = min_tokens * W
        if total_tokens <= floor_total:
            base, rem = divmod(total_tokens, W)
            return tuple(base + (1 if r < rem else 0) for r in range(W))

        rem_tokens = total_tokens - floor_total
        w_sum = sum(self.rank_weights) or float(W)
        raw = [rem_tokens * (w / w_sum) for w in self.rank_weights]
        alloc = [min_tokens + int(v) for v in raw]
        leftover = total_tokens - sum(alloc)
        order = sorted(range(W), key=lambda r: (raw[r] - int(raw[r]), self.rank_weights[r]), reverse=True)
        for r in order[:leftover]:
            alloc[r] += 1
        return tuple(alloc)

    def eplb_capacity_weights(self) -> list[float]:
        """Normalized per-rank capacity multipliers (mean == 1.0) for EPLB load targets."""
        mean_w = sum(self.rank_weights) / float(self.world_size)
        if mean_w <= 0.0:
            return [1.0] * self.world_size
        return [round(w / mean_w, 4) for w in self.rank_weights]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stragglers": [s.to_dict() for s in self.stragglers],
            "stage_us": self.stage_us.to_dict(),
            "rank_dp_us": [round(v, 1) for v in self.rank_dp_us],
            "rank_moe_us": [round(v, 1) for v in self.rank_moe_us],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class StragglerMetrics:
    """Compact GPU-tensor holder matching SGLang's ``ExpertDistributionMetrics`` contract.

    Attach to ``GenerationBatchResult`` so SGLang's ``copy_to_cpu()`` calls
    :meth:`map_device_tensors` using its existing pinned async D2H primitive and ``copy_done`` event.
    """

    forward_pass_id: int
    slow_us: torch.Tensor  # [world_size] float32 (0 for normal ranks)
    slow_pct: torch.Tensor  # [world_size] float32 (0 for normal ranks)
    stage_us: torch.Tensor  # [STAGE_STAT_DIM] float32 (dp, dispatch, compute, combine, total_moe)
    rank_dp_us: torch.Tensor  # [world_size] float32 per-rank inter-layer DP time
    rank_moe_us: torch.Tensor  # [world_size] float32 per-rank MoE compute time
    recommended_weights: torch.Tensor  # [world_size] float32
    straggler_mask: torch.Tensor  # [world_size] int32

    def map_device_tensors(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """Apply SGLang's ``_async_d2h`` (pinned non-blocking D2H + ``record_stream``) in place."""
        self.slow_us = fn(self.slow_us)
        self.slow_pct = fn(self.slow_pct)
        self.stage_us = fn(self.stage_us)
        self.rank_dp_us = fn(self.rank_dp_us)
        self.rank_moe_us = fn(self.rank_moe_us)
        self.recommended_weights = fn(self.recommended_weights)
        self.straggler_mask = fn(self.straggler_mask)

    def to_scheduler_input(self) -> SchedulerStragglerInput:
        """Convert host tensors (after ``copy_done.synchronize()``) to :class:`SchedulerStragglerInput`."""
        s_us = [float(v) for v in self.slow_us.detach().cpu().tolist()]
        s_pct = [float(v) for v in self.slow_pct.detach().cpu().tolist()]
        stg = [float(v) for v in self.stage_us.detach().cpu().tolist()]
        r_dp = [float(v) for v in self.rank_dp_us.detach().cpu().tolist()]
        r_moe = [float(v) for v in self.rank_moe_us.detach().cpu().tolist()]
        weights = [float(w) for w in self.recommended_weights.detach().cpu().tolist()]
        masks = [int(m) for m in self.straggler_mask.detach().cpu().tolist()]
        world = len(weights)
        kinds = tuple(StragglerKind(m) for m in masks)
        stragglers = tuple(
            SlowRank(rank=r, slow_us=s_us[r], slow_pct=s_pct[r], stage=_stage_label(kinds[r]))
            for r in range(world)
            if masks[r] != 0
        )
        return SchedulerStragglerInput(
            forward_pass_id=self.forward_pass_id,
            world_size=world,
            stragglers=stragglers,
            stage_us=StageTiming(
                dp=stg[STAGE_DP],
                dispatch=stg[STAGE_DISPATCH],
                compute=stg[STAGE_COMPUTE],
                combine=stg[STAGE_COMBINE],
                total_moe=stg[STAGE_TOTAL_MOE],
            ),
            rank_dp_us=tuple(r_dp),
            rank_moe_us=tuple(r_moe),
            rank_weights=tuple(weights),
            rank_kinds=kinds,
        )


class GpuStragglerRecorder:
    """SGLang EPLB-style GPU-buffer straggler recorder for ``MegaMoeOp``.

    Lifecycle per forward pass (matches ``ExpertDistributionRecorder``)::

        with recorder.with_forward_pass(forward_pass_id) as outputs:
            for layer_idx in range(num_layers):
                out = mega_moe_op(x, wts, ids, expert_weights=layer_w[layer_idx])
        # outputs["straggler_metrics"] is a StragglerMetrics with GPU tensors only (zero sync).
        # Pass it into GenerationBatchResult so copy_to_cpu() copies it asynchronously.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        num_layers: int = 1,
        buffer_size: int = 8,
        device: torch.device | str | None = None,
        process_group: Any = None,
        config: DetectorConfig | None = None,
        all_gather_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ):
        if not 2 <= world_size <= MAX_PEERS:
            raise ValueError(f"world_size must be in [2, {MAX_PEERS}], got {world_size}")
        self.rank = rank
        self.world_size = world_size
        self.num_layers = num_layers
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self.process_group = process_group
        self.cfg = config or DetectorConfig()
        self._all_gather_fn = all_gather_fn

        # Pre-allocated GPU buffers (zero allocation during forward passes)
        self._pass_global = torch.zeros(
            (world_size, LOCAL_STAT_DIM), dtype=torch.float32, device=self.device
        )
        self._history = _GpuCircularBuffer(
            item_shape=(world_size, LOCAL_STAT_DIM),
            buffer_size=buffer_size,
            dtype=torch.float32,
            device=self.device,
        )
        self._bound_tel_buf: torch.Tensor | None = None
        self._layers_in_pass = 0
        self._recording = True

    def bind_op(self, op: Any) -> None:
        """Bind a ``MegaMoeOp(..., telemetry=True)`` instance whose ``_tel_buf`` will be sampled."""
        tel_buf = getattr(op, "_tel_buf", None)
        if tel_buf is None:
            raise RuntimeError("op has no telemetry buffer: construct MegaMoeOp(..., telemetry=True)")
        self._bound_tel_buf = tel_buf

    def bind_tel_buf(self, tel_buf: torch.Tensor) -> None:
        self._bound_tel_buf = tel_buf

    def on_layer_end(self, tel_buf: torch.Tensor | None = None) -> None:
        """Optional per-layer hook when ``num_layers`` varies dynamically per pass."""
        if tel_buf is not None:
            self._bound_tel_buf = tel_buf
        self._layers_in_pass += 1

    def start_record(self) -> None:
        self.reset()
        self._recording = True

    def stop_record(self) -> None:
        self._recording = False

    def reset(self) -> None:
        self._history.reset()
        self._layers_in_pass = 0

    @contextmanager
    def with_forward_pass(self, forward_pass_id: int, *, num_layers: int | None = None):
        """Record one forward pass and emit ``outputs['straggler_metrics']`` on GPU."""
        outputs: dict[str, Any] = {}
        self._layers_in_pass = 0
        try:
            yield outputs
        finally:
            if self._recording and self._bound_tel_buf is not None:
                n_layers = (
                    num_layers
                    if num_layers is not None
                    else (self._layers_in_pass if self._layers_in_pass > 0 else self.num_layers)
                )
                outputs["straggler_metrics"] = self.on_forward_pass_end(
                    forward_pass_id, num_layers=n_layers
                )

    def _gather_global(self, local_vec: torch.Tensor) -> torch.Tensor:
        if self._all_gather_fn is not None:
            self._all_gather_fn(self._pass_global, local_vec)
            return self._pass_global
        if dist.is_initialized():
            backend = dist.get_backend(self.process_group)
            if "gloo" in str(backend) and local_vec.is_cuda:
                g_cpu = torch.empty(
                    (self.world_size, LOCAL_STAT_DIM), dtype=torch.float32
                )
                dist.all_gather_into_tensor(g_cpu, local_vec.cpu().unsqueeze(0), group=self.process_group)
                self._pass_global.copy_(g_cpu, non_blocking=True)
            else:
                dist.all_gather_into_tensor(self._pass_global, local_vec.unsqueeze(0), group=self.process_group)
            return self._pass_global
        raise RuntimeError(
            "torch.distributed is not initialized and no all_gather_fn was provided"
        )

    def on_forward_pass_end(
        self,
        forward_pass_id: int,
        *,
        tel_buf: torch.Tensor | None = None,
        num_layers: int | None = None,
    ) -> StragglerMetrics:
        """Pure-GPU end-of-pass reduction, collective gather, circular buffer update, and diagnosis."""
        buf = self._bound_tel_buf if tel_buf is None else tel_buf
        if buf is None:
            raise RuntimeError("no telemetry buffer bound; call bind_op(op) or pass tel_buf=")
        n_layers = num_layers if num_layers is not None else self.num_layers

        local_vec = extract_pass_stats_gpu(
            buf,
            num_layers=n_layers,
            rank=self.rank,
            world_size=self.world_size,
            min_rows_for_rate=self.cfg.min_rows_for_rate,
        )
        global_pass = self._gather_global(local_vec)
        self._history.append(global_pass)
        smoothed = self._history.window_mean()
        slow_us, slow_pct, stage_us, rank_dp_us, rank_moe_us, weights, mask = diagnose_on_gpu(
            smoothed, world_size=self.world_size, cfg=self.cfg
        )
        return StragglerMetrics(
            forward_pass_id=forward_pass_id,
            slow_us=slow_us,
            slow_pct=slow_pct,
            stage_us=stage_us,
            rank_dp_us=rank_dp_us,
            rank_moe_us=rank_moe_us,
            recommended_weights=weights,
            straggler_mask=mask,
        )

    def dump_record(self) -> dict[str, Any]:
        """Dump the accumulated GPU circular window (mirrors SGLang EPLBManager.rebalance dump)."""
        smoothed = self._history.window_mean()
        slow_us, slow_pct, stage_us, rank_dp_us, rank_moe_us, weights, mask = diagnose_on_gpu(
            smoothed, world_size=self.world_size, cfg=self.cfg
        )
        return {
            "window_count": self._history.count,
            "history": self._history.snapshot(),
            "metrics": StragglerMetrics(
                forward_pass_id=-1,
                slow_us=slow_us,
                slow_pct=slow_pct,
                stage_us=stage_us,
                rank_dp_us=rank_dp_us,
                rank_moe_us=rank_moe_us,
                recommended_weights=weights,
                straggler_mask=mask,
            ),
        }


__all__ = [
    "GpuStragglerRecorder",
    "LOCAL_STAT_DIM",
    "STAGE_STAT_DIM",
    "SchedulerStragglerInput",
    "SlowRank",
    "StageTiming",
    "StragglerMetrics",
    "diagnose_on_gpu",
    "extract_pass_stats_gpu",
]
