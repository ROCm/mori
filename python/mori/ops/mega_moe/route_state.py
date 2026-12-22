"""In-kernel multi-step hotspot balancing state for ``MegaMoeOp``.

A single flat contiguous ``int32`` GPU tensor per MoE layer holds everything
``MegaMoeOp`` needs to:

1. Map logical ``topk_ids`` to physical expert replicas inside ``prepare_phase``
   via a 16-slot deterministic lookup table (``lut[E_log, 16]``).
2. Accumulate multi-step logical expert hotness EMA (``ema[E_log]``) and
   water-fill ``lut`` for the next forward of the same layer inside Block 0
   after barrier ``B3`` (completely overlapped with quant/SDMA/GEMM1, zero
   extra kernel launches, zero CPU sync, 100% CUDA Graph safe).
"""

from __future__ import annotations

import torch

ROUTE_LUT_SLOTS = 16
ROUTE_STATE_HDR = 8  # [e_log, max_rep, lut_off, l2p_off, rcnt_off, ema_off, step_off, load_off]


def hash_route_slot(
    token_ids: torch.Tensor,
    rank: int,
    num_slots: int = ROUTE_LUT_SLOTS,
) -> torch.Tensor:
    """Reference slot hash matching ``resolve_id`` in ``dispatch.py`` bit-for-bit."""
    if num_slots <= 0 or (num_slots & (num_slots - 1)):
        raise ValueError(f"num_slots must be a power of two, got {num_slots}")
    tok = token_ids.to(torch.int64)
    h = ((tok + int(rank) * 5) * 1664525 + 1013904223) & 0xFFFFFFFF
    h_i32 = torch.where(h >= 0x80000000, h - 0x100000000, h)
    return ((h_i32 >> 16) & (num_slots - 1)).to(torch.int64)


def _fill_uniform_lut(log2phy: torch.Tensor, replica_count: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Initial equal-split ``int32[E_log, num_slots]`` LUT before any steps run."""
    device = log2phy.device
    s = torch.arange(num_slots, device=device, dtype=torch.int64).unsqueeze(0)
    rc = replica_count.to(torch.int64).clamp_min(1).unsqueeze(1)
    # Assign floor(s * rc / num_slots) so replicas split the 16 slots evenly.
    rep_idx = torch.div(s * rc, num_slots, rounding_mode="floor").clamp(max=log2phy.shape[1] - 1)
    return log2phy.gather(1, rep_idx).to(torch.int32)


def make_route_state(
    log2phy: torch.Tensor,
    replica_count: torch.Tensor,
    *,
    world_size: int,
    num_slots: int = ROUTE_LUT_SLOTS,
) -> torch.Tensor:
    """Allocate a static per-layer ``int32`` ``route_state`` buffer for ``MegaMoeOp``.

    Pass the returned tensor to ``op(x, wts, logical_ids, route_state=state)``.
    The kernel updates ``ema`` and ``lut`` in-place across steps of this layer.
    """
    if log2phy.ndim != 2:
        raise ValueError(f"log2phy must be 2D [E_log, max_rep], got {tuple(log2phy.shape)}")
    if replica_count.ndim != 1 or replica_count.shape[0] != log2phy.shape[0]:
        raise ValueError("replica_count must be 1D [E_log] matching log2phy")
    if num_slots != ROUTE_LUT_SLOTS:
        raise ValueError(f"num_slots must be {ROUTE_LUT_SLOTS}, got {num_slots}")

    device = log2phy.device
    e_log, max_rep = int(log2phy.shape[0]), int(log2phy.shape[1])
    lut_off = ROUTE_STATE_HDR
    l2p_off = lut_off + e_log * num_slots
    rcnt_off = l2p_off + e_log * max_rep
    ema_off = rcnt_off + e_log
    step_off = ema_off + e_log
    load_off = step_off + e_log
    total = load_off + int(world_size)

    buf = torch.zeros(total, dtype=torch.int32, device=device)
    hdr = torch.tensor(
        [e_log, max_rep, lut_off, l2p_off, rcnt_off, ema_off, step_off, load_off],
        dtype=torch.int32,
        device=device,
    )
    buf[:ROUTE_STATE_HDR].copy_(hdr)
    l2p_i32 = log2phy.to(device=device, dtype=torch.int32).contiguous()
    rc_i32 = replica_count.to(device=device, dtype=torch.int32).contiguous()
    buf[lut_off:l2p_off].copy_(_fill_uniform_lut(l2p_i32, rc_i32, num_slots).reshape(-1))
    buf[l2p_off:rcnt_off].copy_(l2p_i32.reshape(-1))
    buf[rcnt_off:ema_off].copy_(rc_i32)
    return buf


def route_state_lut(state: torch.Tensor) -> torch.Tensor:
    """Zero-copy ``[E_log, 16]`` view of the current routing LUT inside ``state``."""
    e_log = int(state[0].item())
    lut_off = int(state[2].item())
    return state[lut_off : lut_off + e_log * ROUTE_LUT_SLOTS].view(e_log, ROUTE_LUT_SLOTS)


def route_state_ema(state: torch.Tensor) -> torch.Tensor:
    """Zero-copy ``[E_log]`` view of the fixed-point (x16) multi-step EMA hotness."""
    e_log = int(state[0].item())
    ema_off = int(state[5].item())
    return state[ema_off : ema_off + e_log]


def update_route_state_placement(
    state: torch.Tensor,
    log2phy: torch.Tensor,
    replica_count: torch.Tensor,
    *,
    reset_ema: bool = False,
) -> torch.Tensor:
    """Update ``log2phy`` and ``replica_count`` in-place after slow-loop EPLB migration."""
    e_log = int(state[0].item())
    max_rep = int(state[1].item())
    if tuple(log2phy.shape) != (e_log, max_rep):
        raise ValueError(f"expected log2phy shape {(e_log, max_rep)}, got {tuple(log2phy.shape)}")
    lut_off = int(state[2].item())
    l2p_off = int(state[3].item())
    rcnt_off = int(state[4].item())
    ema_off = int(state[5].item())
    l2p_i32 = log2phy.to(device=state.device, dtype=torch.int32).contiguous()
    rc_i32 = replica_count.to(device=state.device, dtype=torch.int32).contiguous()
    state[l2p_off:rcnt_off].copy_(l2p_i32.reshape(-1))
    state[rcnt_off:ema_off].copy_(rc_i32)
    state[lut_off:l2p_off].copy_(_fill_uniform_lut(l2p_i32, rc_i32, ROUTE_LUT_SLOTS).reshape(-1))
    if reset_ema:
        state[ema_off : ema_off + e_log].zero_()
    return state
