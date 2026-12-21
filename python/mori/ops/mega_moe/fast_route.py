"""Full-GPU inter-layer fast replica routing for MegaMoeOp.

Adjusts redundant expert replica ratios between MoE layers inside a single forward
pass (and inside a CUDA Graph) with zero CPU synchronization and zero extra
inter-rank communication:

1. ``MegaMoeOp(..., route_lut=lut)`` fuses a deterministic weighted lookup
   ``lut[logical_expert, hash(token, rank) & (S - 1)]`` directly into
   ``dispatch.py``'s ``prepare_phase`` (no extra kernel launch, no extra HBM pass).
2. After Layer ``L``, ``FastReplicaRouter.update_next_layer_gpu`` reads Layer ``L``'s
   committed telemetry slot (``TEL_T_RET_FLAG0..7`` + ``TEL_T_COMB_WAIT``) directly
   on GPU, applies deadband + EMA damping to per-rank capacity weights, optionally
   folds in cross-layer co-activation load prediction, and rewrites Layer ``L+1``'s
   static ``route_lut`` tensor in-place on GPU.
"""

from __future__ import annotations

import torch

from .telemetry import (
    TEL_HDR,
    TEL_SEQ,
    TEL_T_COMB_WAIT,
    TEL_T_RET_FLAG0,
    TEL_T_START,
    TEL_WORDS,
    WALL_CLOCK_MHZ,
)

ROUTE_LUT_SLOTS = 16

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fast_route_update_kernel(
        tel_ptr,
        rank_w_ptr,
        log2phy_ptr,
        rep_cnt_ptr,
        out_lut_ptr,
        self_rank,
        e_log,
        epr,
        ema_alpha,
        deadband_us,
        scale_us,
        min_weight,
        collapse: tl.constexpr,
        WORLD_SIZE: tl.constexpr,
        W_PAD: tl.constexpr,
        MAX_REP: tl.constexpr,
        NUM_SLOTS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TEL_HDR_C: tl.constexpr,
        TEL_WORDS_C: tl.constexpr,
        TEL_SEQ_C: tl.constexpr,
        TEL_T_START_C: tl.constexpr,
        TEL_T_COMB_WAIT_C: tl.constexpr,
        TEL_T_RET_FLAG0_C: tl.constexpr,
        WALL_MHZ_C: tl.constexpr,
    ):
        # 1. Read latest committed telemetry slot and update rank_ema_weight[0..W-1]
        seq = tl.load(tel_ptr + 0)
        mask = tl.load(tel_ptr + 1)
        has_data = seq > 0
        slot = tl.maximum(seq - 1, 0) & mask
        base = TEL_HDR_C + slot * TEL_WORDS_C

        slot_seq = tl.load(tel_ptr + base + TEL_SEQ_C)
        t_start = tl.load(tel_ptr + base + TEL_T_START_C)
        t_cw = tl.load(tel_ptr + base + TEL_T_COMB_WAIT_C)
        valid_slot = has_data & (slot_seq > 0) & (t_start > 0) & (t_cw >= t_start)

        p_idx = tl.arange(0, W_PAD)
        p_mask = p_idx < WORLD_SIZE
        t_rf = tl.load(tel_ptr + base + TEL_T_RET_FLAG0_C + p_idx, mask=p_mask, other=0)
        t_done = tl.where(p_idx == self_rank, t_cw, t_rf)
        t_done = tl.where(t_done > 0, t_done, t_cw)
        # Pad unused lanes with max int64 so lower median sits at index (WORLD_SIZE - 1) // 2
        t_sort_in = tl.where(p_mask, t_done, 9223372036854775807)
        t_sorted = tl.sort(t_sort_in)
        med_idx = (WORLD_SIZE - 1) // 2
        med_done = tl.sum(tl.where(p_idx == med_idx, t_sorted, 0))

        lag_us = tl.maximum(t_done - med_done, 0).to(tl.float32) / WALL_MHZ_C
        excess_us = tl.maximum(lag_us - deadband_us, 0.0)
        target_w = 1.0 / (1.0 + excess_us / tl.maximum(scale_us, 1.0))
        target_w = tl.minimum(tl.maximum(target_w, min_weight), 1.0)

        old_w = tl.load(rank_w_ptr + p_idx, mask=p_mask, other=1.0)
        upd_w = (1.0 - ema_alpha) * old_w + ema_alpha * target_w
        new_w = tl.where(valid_slot, upd_w, old_w)
        tl.store(rank_w_ptr + p_idx, new_w, mask=p_mask)

        # 2. Rebuild next layer's [e_log, NUM_SLOTS] LUT in the exact same single kernel!
        # Read updated weights back from L1/registers per expert replica.
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < e_log
        rcnt = tl.load(rep_cnt_ptr + e_offs, mask=e_mask, other=1)
        s_offs = tl.arange(0, NUM_SLOTS)
        u = (s_offs.to(tl.float32) + 0.5) / NUM_SLOTS  # [NUM_SLOTS]

        # Compute total weight and primary replica per expert across MAX_REP (typically 2..4)
        total_w = tl.zeros([BLOCK_E], dtype=tl.float32)
        best_w = tl.full([BLOCK_E], -1.0, dtype=tl.float32)
        best_phy = tl.zeros([BLOCK_E], dtype=tl.int32)
        for r in tl.static_range(0, MAX_REP):
            pid = tl.load(log2phy_ptr + e_offs * MAX_REP + r, mask=e_mask, other=-1)
            v = (r < rcnt) & (pid >= 0)
            own = tl.minimum(tl.maximum(pid // epr, 0), WORLD_SIZE - 1)
            rw = tl.where(v, tl.maximum(tl.load(rank_w_ptr + own, mask=e_mask, other=1.0), 1e-4), 0.0)
            total_w += rw
            better = v & (rw > best_w)
            best_w = tl.where(better, rw, best_w)
            best_phy = tl.where(better, pid, best_phy)

        inv_total = 1.0 / tl.maximum(total_w, 1e-6)
        if collapse:
            out_vals = best_phy[:, None] + tl.zeros([1, NUM_SLOTS], dtype=tl.int32)
            tl.store(
                out_lut_ptr + e_offs[:, None] * NUM_SLOTS + s_offs[None, :],
                out_vals,
                mask=e_mask[:, None],
            )
        else:
            cdf = tl.zeros([BLOCK_E], dtype=tl.float32)
            picked_phy = tl.full([BLOCK_E, NUM_SLOTS], -1, dtype=tl.int32)
            assigned = tl.zeros([BLOCK_E, NUM_SLOTS], dtype=tl.int1)
            for r in tl.static_range(0, MAX_REP):
                pid = tl.load(log2phy_ptr + e_offs * MAX_REP + r, mask=e_mask, other=-1)
                v = (r < rcnt) & (pid >= 0)
                own = tl.minimum(tl.maximum(pid // epr, 0), WORLD_SIZE - 1)
                rw = tl.where(v, tl.maximum(tl.load(rank_w_ptr + own, mask=e_mask, other=1.0), 1e-4), 0.0)
                cdf += rw * inv_total
                take = (~assigned) & v[:, None] & ((u[None, :] <= cdf[:, None]) | (r == rcnt[:, None] - 1))
                picked_phy = tl.where(take, pid[:, None], picked_phy)
                assigned = assigned | take
            tl.store(
                out_lut_ptr + e_offs[:, None] * NUM_SLOTS + s_offs[None, :],
                picked_phy,
                mask=e_mask[:, None],
            )

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def hash_route_slot(
    token_ids: torch.Tensor,
    rank: int,
    num_slots: int = ROUTE_LUT_SLOTS,
) -> torch.Tensor:
    """Reference Python/PyTorch implementation of the kernel's deterministic slot hash.

    Matches ``resolve_id`` in ``dispatch.py`` bit-for-bit using signed 32-bit arithmetic.
    """
    if num_slots <= 0 or (num_slots & (num_slots - 1)):
        raise ValueError(f"num_slots must be a power of two, got {num_slots}")
    tok = token_ids.to(torch.int64)
    # Emulate exact signed 32-bit wraparound arithmetic used by fx.Int32 in dispatch.py.
    h = ((tok + int(rank) * 5) * 1664525 + 1013904223) & 0xFFFFFFFF
    h_i32 = torch.where(h >= 0x80000000, h - 0x100000000, h)
    return ((h_i32 >> 16) & (num_slots - 1)).to(torch.int64)


def build_route_lut(
    log2phy: torch.Tensor,
    replica_count: torch.Tensor,
    rank_weights: torch.Tensor,
    *,
    epr: int,
    num_slots: int = ROUTE_LUT_SLOTS,
    collapse_to_primary: bool = False,
    out: torch.Tensor | None = None,
    _u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build (or overwrite in-place) a weighted ``int32[E_log, num_slots]`` route LUT on GPU.

    Zero host synchronization; safe to capture inside a CUDA Graph.

    Args:
        log2phy: ``int32[E_log, max_rep]`` physical expert IDs per logical expert (``-1`` unused).
        replica_count: ``int32[E_log]`` valid replica count (``>= 1``) per logical expert.
        rank_weights: ``float32[world_size]`` positive per-rank capacity weights.
        epr: Physical experts per rank (``owner_rank = phys_id // epr``).
        num_slots: Power-of-two LUT width (default 16).
        collapse_to_primary: If True, route all slots of each expert to its highest-weight replica
            (eliminates low-concurrency M-tile fragmentation).
        out: Optional preallocated contiguous ``int32[E_log, num_slots]`` destination tensor.
    """
    if num_slots <= 0 or (num_slots & (num_slots - 1)):
        raise ValueError(f"num_slots must be a power of two, got {num_slots}")
    if log2phy.ndim != 2:
        raise ValueError(f"log2phy must be 2D [E_log, max_rep], got {tuple(log2phy.shape)}")

    device = log2phy.device
    e_log, max_rep = log2phy.shape
    world_size = int(rank_weights.shape[0])

    rep_idx_range = torch.arange(max_rep, device=device, dtype=torch.int32).unsqueeze(0)
    valid = (rep_idx_range < replica_count.unsqueeze(1)) & (log2phy >= 0)
    owner = torch.div(log2phy, int(epr), rounding_mode="floor").clamp(0, world_size - 1)
    rep_w = torch.where(valid, rank_weights[owner].clamp_min(1e-4), torch.zeros(1, device=device, dtype=torch.float32))

    if collapse_to_primary:
        best_idx = rep_w.argmax(dim=1, keepdim=True)
        lut = log2phy.gather(1, best_idx).expand(e_log, num_slots).to(torch.int32)
    else:
        total_w = rep_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        cdf = rep_w.cumsum(dim=1) / total_w  # [E_log, max_rep]
        # Uniform midpoints (0.5/S, 1.5/S, ..., (S-0.5)/S) give exact proportional allocation.
        u = _u if _u is not None else (torch.arange(num_slots, device=device, dtype=torch.float32) + 0.5) / float(num_slots)
        picked = (cdf.unsqueeze(2) < u.view(1, 1, num_slots)).sum(dim=1)  # [E_log, num_slots]
        max_valid = (replica_count.to(torch.int64) - 1).clamp_min(0).unsqueeze(1)
        picked = picked.clamp(min=0).minimum(max_valid)
        lut = log2phy.gather(1, picked).to(torch.int32)

    if out is not None:
        out.copy_(lut)
        return out
    return lut.contiguous()


def update_rank_weights_from_telemetry_gpu(
    tel_buf: torch.Tensor,
    rank_ema_weight: torch.Tensor,
    *,
    self_rank: int,
    world_size: int,
    ema_alpha: float = 0.25,
    deadband_us: float = 50.0,
    scale_us: float = 150.0,
    min_weight: float = 0.25,
    _offsets: torch.Tensor | None = None,
    _peers: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update ``rank_ema_weight[world_size]`` in-place from the latest committed telemetry slot.

    Reads ``TEL_T_RET_FLAG0..world_size-1`` (peer GEMM2 completion timestamps observed
    during Combine) and ``TEL_T_COMB_WAIT`` (self GEMM2 completion timestamp) purely on GPU.
    Zero host sync and zero H2D copies; 100% CUDA Graph capturable.
    """
    device = tel_buf.device
    seq = tel_buf[0:1]
    ring_mask = tel_buf[1:2]
    has_data = seq > 0
    slot = (seq - 1).clamp_min(0) & ring_mask
    base = TEL_HDR + slot * TEL_WORDS  # [1]

    peers = _peers if _peers is not None else torch.arange(world_size, device=device, dtype=torch.int64)
    if _offsets is not None:
        vals = tel_buf.gather(0, base + _offsets)
        slot_seq = vals[0:1]
        t_start = vals[1:2]
        t_comb_wait = vals[2:3]
        t_rf = vals[3 : 3 + world_size]
    else:
        slot_seq = tel_buf.gather(0, base + TEL_SEQ)
        t_start = tel_buf.gather(0, base + TEL_T_START)
        t_comb_wait = tel_buf.gather(0, base + TEL_T_COMB_WAIT)
        t_rf = tel_buf.gather(0, base + TEL_T_RET_FLAG0 + peers)
    valid_slot = has_data & (slot_seq > 0) & (t_start > 0) & (t_comb_wait >= t_start)
    is_self = peers == int(self_rank)
    # Self rank does not stamp its own return flag; its GEMM2 completion time is t_comb_wait.
    t_done = torch.where(is_self, t_comb_wait, t_rf)
    # If a peer had zero routes (t_done == 0), treat it as on-time (t_comb_wait).
    t_done = torch.where(t_done > 0, t_done, t_comb_wait)

    med_done = t_done.median()
    lag_us = (t_done - med_done).clamp_min(0).to(torch.float32) / float(WALL_CLOCK_MHZ)
    excess_us = (lag_us - float(deadband_us)).clamp_min(0.0)
    target_w = (1.0 / (1.0 + excess_us / max(float(scale_us), 1.0))).clamp(min=float(min_weight), max=1.0)

    updated = (1.0 - float(ema_alpha)) * rank_ema_weight + float(ema_alpha) * target_w
    new_w = torch.where(valid_slot, updated, rank_ema_weight)
    rank_ema_weight.copy_(new_w)
    return rank_ema_weight


def predict_next_layer_rank_weights_gpu(
    prev_topk_ids: torch.Tensor,
    coact_matrix: torch.Tensor,
    next_log2phy: torch.Tensor,
    next_replica_count: torch.Tensor,
    *,
    epr: int,
    world_size: int,
    coact_beta: float = 0.35,
    min_weight: float = 0.40,
) -> torch.Tensor:
    """Predict per-rank load pressure for Layer ``L+1`` from Layer ``L``'s logical IDs.

    Args:
        prev_topk_ids: ``int32[T, topk]`` logical expert IDs of Layer ``L``.
        coact_matrix: ``float32[E_log, E_log]`` row-normalized transition matrix ``P(e_{L+1} | e_L)``.
        next_log2phy: ``int32[E_log, max_rep]`` physical replica map for Layer ``L+1``.
        next_replica_count: ``int32[E_log]`` replica counts for Layer ``L+1``.
    Returns:
        ``float32[world_size]`` inverse-pressure multipliers in ``[min_weight, 1.0]``.
    """
    device = prev_topk_ids.device
    e_log = int(coact_matrix.shape[0])
    flat = prev_topk_ids.reshape(-1)
    valid_tok = (flat >= 0) & (flat < e_log)
    # Pure-GPU scatter_add histogram (unlike bincount, fixed-shape & CUDA-Graph safe).
    prev_hist = torch.zeros(e_log, device=device, dtype=torch.float32)
    prev_hist.scatter_add_(0, flat.clamp(0, e_log - 1).to(torch.int64), valid_tok.to(torch.float32))

    # Predicted logical expert activations at Layer L+1: [E_log]
    pred_exp = prev_hist @ coact_matrix

    # Split each logical expert's predicted load equally across its Layer L+1 replicas' owner ranks.
    max_rep = int(next_log2phy.shape[1])
    rep_range = torch.arange(max_rep, device=device, dtype=torch.int32).unsqueeze(0)
    valid_rep = (rep_range < next_replica_count.unsqueeze(1)) & (next_log2phy >= 0)
    owner = torch.div(next_log2phy, int(epr), rounding_mode="floor").clamp(0, world_size - 1)
    share = (pred_exp / next_replica_count.clamp_min(1).to(torch.float32)).unsqueeze(1)
    share = torch.where(valid_rep, share, torch.zeros_like(share))

    rank_load = torch.zeros(world_size, device=device, dtype=torch.float32)
    rank_load.scatter_add_(0, owner.reshape(-1).to(torch.int64), share.reshape(-1))

    mean_load = rank_load.mean().clamp_min(1e-6)
    rel_excess = (rank_load / mean_load).clamp_min(1.0)
    # Penalize ranks predicted to be hotter than average in Layer L+1.
    w = (rel_excess ** (-float(coact_beta))).clamp(min=float(min_weight), max=1.0)
    # If prev_topk_ids was all -1 (empty), leave weights neutral (1.0).
    has_tokens = prev_hist.sum() > 0
    return torch.where(has_tokens, w, torch.ones_like(w))


class FastReplicaRouter:
    """Full-GPU inter-layer fast loop controller for ``MegaMoeOp``.

    Maintains one static ``route_lut[E_log, S]`` per MoE layer so that an entire
    multi-layer decode/prefill forward pass—including the inter-layer LUT updates—
    can be captured inside a single CUDA Graph with zero CPU synchronization.
    """

    def __init__(
        self,
        layer_log2phy: list[torch.Tensor],
        layer_replica_count: list[torch.Tensor],
        *,
        self_rank: int,
        world_size: int,
        epr: int,
        num_slots: int = ROUTE_LUT_SLOTS,
        ema_alpha: float = 0.25,
        deadband_us: float = 50.0,
        scale_us: float = 150.0,
        min_weight: float = 0.25,
        coact_matrices: list[torch.Tensor | None] | None = None,
        coact_beta: float = 0.35,
    ):
        if len(layer_log2phy) != len(layer_replica_count) or not layer_log2phy:
            raise ValueError("layer_log2phy and layer_replica_count must be non-empty and equal length")
        self.num_layers = len(layer_log2phy)
        self.self_rank = int(self_rank)
        self.world_size = int(world_size)
        self.epr = int(epr)
        self.num_slots = int(num_slots)
        self.ema_alpha = float(ema_alpha)
        self.deadband_us = float(deadband_us)
        self.scale_us = float(scale_us)
        self.min_weight = float(min_weight)
        self.coact_beta = float(coact_beta)

        device = layer_log2phy[0].device
        self.device = device
        self.layer_log2phy = [t.to(device=device, dtype=torch.int32).contiguous() for t in layer_log2phy]
        self.layer_replica_count = [
            t.to(device=device, dtype=torch.int32).contiguous() for t in layer_replica_count
        ]
        self.coact_matrices: list[torch.Tensor | None] = (
            [None if m is None else m.to(device=device, dtype=torch.float32).contiguous() for m in coact_matrices]
            if coact_matrices is not None
            else [None] * self.num_layers
        )
        self.rank_ema_weight = torch.ones(self.world_size, device=device, dtype=torch.float32)
        self._peers = torch.arange(self.world_size, device=device, dtype=torch.int64)
        self._tel_offsets = torch.tensor(
            [TEL_SEQ, TEL_T_START, TEL_T_COMB_WAIT]
            + [TEL_T_RET_FLAG0 + p for p in range(self.world_size)],
            device=device,
            dtype=torch.int64,
        )
        self._u = (torch.arange(self.num_slots, device=device, dtype=torch.float32) + 0.5) / float(self.num_slots)

        # Static per-layer LUT buffers (safe for CUDA Graph pointer capture).
        self.layer_luts = [
            build_route_lut(
                self.layer_log2phy[i],
                self.layer_replica_count[i],
                self.rank_ema_weight,
                epr=self.epr,
                num_slots=self.num_slots,
            )
            for i in range(self.num_layers)
        ]

    def get_lut(self, layer_idx: int) -> torch.Tensor:
        """Return the static ``int32[E_log, num_slots]`` LUT tensor for ``layer_idx``."""
        return self.layer_luts[layer_idx]

    def set_layer_placement(
        self,
        layer_idx: int,
        log2phy: torch.Tensor,
        replica_count: torch.Tensor,
        *,
        collapse_to_primary: bool = False,
    ) -> torch.Tensor:
        """Update base replica placement in-place (called after slow-loop EPLB migration)."""
        self.layer_log2phy[layer_idx].copy_(log2phy.to(device=self.device, dtype=torch.int32))
        self.layer_replica_count[layer_idx].copy_(replica_count.to(device=self.device, dtype=torch.int32))
        return build_route_lut(
            self.layer_log2phy[layer_idx],
            self.layer_replica_count[layer_idx],
            self.rank_ema_weight,
            epr=self.epr,
            num_slots=self.num_slots,
            collapse_to_primary=collapse_to_primary,
            out=self.layer_luts[layer_idx],
        )

    def reset_weights(self) -> None:
        """Reset EMA rank weights to neutral ``1.0`` and rebuild all LUTs in-place."""
        self.rank_ema_weight.fill_(1.0)
        for i in range(self.num_layers):
            build_route_lut(
                self.layer_log2phy[i],
                self.layer_replica_count[i],
                self.rank_ema_weight,
                epr=self.epr,
                num_slots=self.num_slots,
                out=self.layer_luts[i],
            )

    def update_next_layer_gpu(
        self,
        tel_buf: torch.Tensor,
        layer_idx: int,
        next_layer_idx: int,
        *,
        prev_topk_ids: torch.Tensor | None = None,
        collapse_to_primary: bool = False,
    ) -> torch.Tensor:
        """Fast-loop step between Layer ``layer_idx`` and ``next_layer_idx`` (100% GPU).

        Reads Layer ``layer_idx``'s committed telemetry slot from ``tel_buf`` (``op._tel_buf``),
        updates ``self.rank_ema_weight`` in-place, optionally folds in cross-layer
        co-activation pressure, and rewrites ``layer_luts[next_layer_idx]`` in-place.
        """
        coact = self.coact_matrices[layer_idx]
        if (
            _HAS_TRITON
            and self.device.type == "cuda"
            and (coact is None or prev_topk_ids is None)
        ):
            l2p = self.layer_log2phy[next_layer_idx]
            e_log, max_rep = int(l2p.shape[0]), int(l2p.shape[1])
            block_e = 1 << (max(e_log, 1) - 1).bit_length()
            w_pad = max(2, 1 << (self.world_size - 1).bit_length())
            if block_e <= 1024 and max_rep <= 8:
                _fast_route_update_kernel[(1,)](
                    tel_buf,
                    self.rank_ema_weight,
                    l2p,
                    self.layer_replica_count[next_layer_idx],
                    self.layer_luts[next_layer_idx],
                    self.self_rank,
                    e_log,
                    self.epr,
                    self.ema_alpha,
                    self.deadband_us,
                    self.scale_us,
                    self.min_weight,
                    collapse=bool(collapse_to_primary),
                    WORLD_SIZE=self.world_size,
                    W_PAD=w_pad,
                    MAX_REP=max_rep,
                    NUM_SLOTS=self.num_slots,
                    BLOCK_E=block_e,
                    TEL_HDR_C=TEL_HDR,
                    TEL_WORDS_C=TEL_WORDS,
                    TEL_SEQ_C=TEL_SEQ,
                    TEL_T_START_C=TEL_T_START,
                    TEL_T_COMB_WAIT_C=TEL_T_COMB_WAIT,
                    TEL_T_RET_FLAG0_C=TEL_T_RET_FLAG0,
                    WALL_MHZ_C=float(WALL_CLOCK_MHZ),
                    num_warps=4,
                )
                return self.layer_luts[next_layer_idx]

        update_rank_weights_from_telemetry_gpu(
            tel_buf,
            self.rank_ema_weight,
            self_rank=self.self_rank,
            world_size=self.world_size,
            ema_alpha=self.ema_alpha,
            deadband_us=self.deadband_us,
            scale_us=self.scale_us,
            min_weight=self.min_weight,
            _offsets=self._tel_offsets,
            _peers=self._peers,
        )
        eff_w = self.rank_ema_weight
        if coact is not None and prev_topk_ids is not None:
            pred_w = predict_next_layer_rank_weights_gpu(
                prev_topk_ids,
                coact,
                self.layer_log2phy[next_layer_idx],
                self.layer_replica_count[next_layer_idx],
                epr=self.epr,
                world_size=self.world_size,
                coact_beta=self.coact_beta,
                min_weight=self.min_weight,
            )
            eff_w = (eff_w * pred_w).clamp(min=self.min_weight, max=1.0)

        return build_route_lut(
            self.layer_log2phy[next_layer_idx],
            self.layer_replica_count[next_layer_idx],
            eff_w,
            epr=self.epr,
            num_slots=self.num_slots,
            collapse_to_primary=collapse_to_primary,
            out=self.layer_luts[next_layer_idx],
            _u=self._u,
        )
