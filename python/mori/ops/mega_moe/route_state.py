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

import functools

import torch

ROUTE_LUT_SLOTS = 16
ROUTE_STATE_HDR = 8  # [e_log, max_rep, lut_off, l2p_off, rcnt_off, ema_off, step_off, step_cnt]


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
    total = step_off + e_log

    buf = torch.zeros(total, dtype=torch.int32, device=device)
    hdr = torch.tensor(
        [e_log, max_rep, lut_off, l2p_off, rcnt_off, ema_off, step_off, 0],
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


# ---------------------------------------------------------------------------
# FlyDSL fast-loop EPLB device functions (separate Prefill & Decode functions)
# ---------------------------------------------------------------------------

_FAST_EPLB_CACHE: dict[tuple, object] = {}
_TRACED_PREFILL_SOLVE = None
_TRACED_DECODE_SOLVE = None
_TRACED_PREFILL_UPD = None
_TRACED_DECODE_UPD = None
fx = None
comm_ops = None
ptr_buf_tensor = None
const_expr = None


def _ensure_flydsl_globals():
    global fx, comm_ops, ptr_buf_tensor, const_expr
    if fx is None:
        import flydsl.expr as _fx
        from flydsl.compiler.kernel_function import const_expr as _ce

        from ._vendor import comm_ops as _comm_ops
        from ._vendor.tensor_shim import ptr_buf_tensor as _pbt

        fx = _fx
        comm_ops = _comm_ops
        ptr_buf_tensor = _pbt
        const_expr = _ce


def fast_eplb_lds_ints(npes: int, epr: int, e_log: int, max_rep: int) -> int:
    """Number of ``int32`` LDS words required by :func:`fast_eplb_prefill_update_device`
    and :func:`fast_eplb_decode_update_device`.

    Layout from ``lds_base``:
      ``[0 .. npes)`` rank_load | ``[npes]`` step_sum | ``[npes + 1]`` ema_sum |
      ``[npes + 2]`` old_ema_sum | ``[npes + 3 .. +npes*epr)`` phys_cnt |
      ``ema[e_log]`` | ``rcnt[e_log]`` | ``log2phy[e_log * max_rep]`` | ``k0[e_log]``.
    """
    return int(npes) + 3 + int(npes) * int(epr) + int(e_log) * (3 + int(max_rep))


def fast_eplb_resolve_id(
    state_buf,
    lid,
    tok,
    *,
    rank,
    num_slots: int = ROUTE_LUT_SLOTS,
):
    """FlyDSL device function: map logical expert ``lid`` + token index ``tok`` -> physical expert ID.

    Callable inline inside any FlyDSL EP kernel's dispatch/prepare loop (zero extra kernel launch,
    bit-exact with :func:`hash_route_slot`). ``state_buf`` is ``ptr_buf_tensor(arg_state, fx.Int32)``.
    """
    _ensure_flydsl_globals()
    slot_mask = int(num_slots) - 1
    r_off = fx.Int32(rank * 5) if isinstance(rank, int) else rank * fx.Int32(5)
    h = (tok + r_off) * fx.Int32(1664525) + fx.Int32(1013904223)
    slot = (h >> fx.Int32(16)) & fx.Int32(slot_mask)
    lut_off = state_buf[fx.Int32(2)]
    safe_lid = (lid >= fx.Int32(0)).select(lid, fx.Int32(0))
    pid = state_buf[lut_off + safe_lid * fx.Int32(int(num_slots)) + slot]
    return (lid >= fx.Int32(0)).select(pid, lid)


# --- Prefill device solver (compute-bound: continuous water-fill + 2-round CD) ---


def _emit_prefill_solve(
    *,
    tid,
    lds_base,
    buf,
    rs_e_log,
    rs_max_rep,
    rs_lut_off,
    rs_l2p_off,
    rs_rcnt_off,
    rs_ema_off,
    o_phys,
    o_ema,
    o_rc,
    o_l2p,
    o_k0,
    npes: int,
    epr: int,
    num_slots: int,
    pb: int,
):
    """Prefill (compute-bound) FlyDSL solver: exact global logical demand -> EMA ->
    two-tier continuous water-fill + 2-round coupled coordinate descent in LDS."""
    TOTAL_PHY = int(npes * epr)
    RLUT_SLOTS = int(num_slots)

    # 1. Reconstruct exact, LUT-invariant global logical demand per expert.
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        cnt_e = fx.Int32(0)
        b_l2p = rs_l2p_off + e * rs_max_rep
        for r in range(fx.Int32(0), rc, fx.Int32(1)):
            pid = buf[b_l2p + r]
            if (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + pid) * fx.Int64(4))
                )
        if cnt_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))

    if step_sum > fx.Int32(0):
        # 2. Parallel EMA update, single-replica baseline load, and LDS preload.
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            acc_e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
            old_ema = buf[rs_ema_off + e]
            cur_s = acc_e * fx.Int32(16)
            new_ema = (old_ema == fx.Int32(0)).select(
                cur_s,
                (old_ema * fx.Int32(3) + cur_s + fx.Int32(2)) >> fx.Int32(2),
            )
            buf[rs_ema_off + e] = new_ema
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 1) * fx.Int64(4), new_ema)
            rc = buf[rs_rcnt_off + e]
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4), rc)
            if rc == fx.Int32(1):
                pid = buf[rs_l2p_off + e * rs_max_rep]
                if pid >= fx.Int32(0):
                    own = pid // fx.Int32(epr)
                    comm_ops.atomic_add_lds(lds_base + fx.Int64(own) * fx.Int64(4), new_ema)
        total_l2p = rs_e_log * rs_max_rep
        for idx in range(tid, total_l2p, fx.Int32(pb)):
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_l2p + idx) * fx.Int64(4), buf[rs_l2p_off + idx]
            )
        fx.barrier()

        # 3. Hot-first greedy water-fill + 2-round coupled coordinate descent in LDS.
        if tid == fx.Int32(0):
            ema_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes + 1) * fx.Int64(4)))
            mean_ema = ema_sum // rs_e_log
            for tier in range(fx.Int32(0), fx.Int32(2), fx.Int32(1)):
                for e in range(fx.Int32(0), rs_e_log, fx.Int32(1)):
                    rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                    em = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                    in_tier = ((tier == fx.Int32(0)) & (em >= mean_ema)) | (
                        (tier != fx.Int32(0)) & (em < mean_ema)
                    )
                    if (rc > fx.Int32(1)) & in_tier:
                        chunk = (em + fx.Int32(RLUT_SLOTS - 1)) // fx.Int32(RLUT_SLOTS)
                        chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
                        base_l2p = o_l2p + e * rs_max_rep
                        base_lut = rs_lut_off + e * fx.Int32(RLUT_SLOTS)
                        if rc == fx.Int32(2):
                            p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + fx.Int32(1)) * fx.Int64(4)))
                            o0 = p0 // fx.Int32(epr)
                            o1 = p1 // fx.Int32(epr)
                            l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4)))
                            l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4)))
                            num = l1 - l0 + fx.Int32(RLUT_SLOTS) * chunk + chunk
                            k0 = num // (fx.Int32(2) * chunk)
                            k0 = (k0 < fx.Int32(0)).select(fx.Int32(0), k0)
                            k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(fx.Int32(RLUT_SLOTS), k0)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4), k0)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + k0 * chunk)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk)
                        else:
                            for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                best_pid = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                                best_own = best_pid // fx.Int32(epr)
                                best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                                for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                    pid_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                    own_r = pid_r // fx.Int32(epr)
                                    ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                    better = (pid_r >= fx.Int32(0)) & (ld_r < best_ld)
                                    best_pid = better.select(pid_r, best_pid)
                                    best_own = better.select(own_r, best_own)
                                    best_ld = better.select(ld_r, best_ld)
                                buf[base_lut + s] = best_pid
                                comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + chunk)

            for _cd in range(fx.Int32(0), fx.Int32(2), fx.Int32(1)):
                for e in range(fx.Int32(0), rs_e_log, fx.Int32(1)):
                    rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                    if rc > fx.Int32(1):
                        em = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                        chunk = (em + fx.Int32(RLUT_SLOTS - 1)) // fx.Int32(RLUT_SLOTS)
                        chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
                        base_l2p = o_l2p + e * rs_max_rep
                        base_lut = rs_lut_off + e * fx.Int32(RLUT_SLOTS)
                        if rc == fx.Int32(2):
                            p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + fx.Int32(1)) * fx.Int64(4)))
                            o0 = p0 // fx.Int32(epr)
                            o1 = p1 // fx.Int32(epr)
                            old_k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4)))
                            l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4))) - old_k0 * chunk
                            l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4))) - (fx.Int32(RLUT_SLOTS) - old_k0) * chunk
                            num = l1 - l0 + fx.Int32(RLUT_SLOTS) * chunk + chunk
                            k0 = num // (fx.Int32(2) * chunk)
                            k0 = (k0 < fx.Int32(0)).select(fx.Int32(0), k0)
                            k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(fx.Int32(RLUT_SLOTS), k0)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4), k0)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + k0 * chunk)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk)
                        else:
                            for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                old_own = buf[base_lut + s] // fx.Int32(epr)
                                old_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4)))
                                comm_ops.store_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4), old_ld - chunk)
                            for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                best_pid = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                                best_own = best_pid // fx.Int32(epr)
                                best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                                for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                    pid_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                    own_r = pid_r // fx.Int32(epr)
                                    ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                    better = (pid_r >= fx.Int32(0)) & (ld_r < best_ld)
                                    best_pid = better.select(pid_r, best_pid)
                                    best_own = better.select(own_r, best_own)
                                    best_ld = better.select(ld_r, best_ld)
                                buf[base_lut + s] = best_pid
                                comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + chunk)
        fx.barrier()

        # 4. Parallel coalesced LUT flush for all 2-replica experts.
        total_lut = rs_e_log * fx.Int32(RLUT_SLOTS)
        for idx in range(tid, total_lut, fx.Int32(pb)):
            e = idx >> fx.Int32(4)
            s = idx & fx.Int32(RLUT_SLOTS - 1)
            rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
            if rc == fx.Int32(2):
                k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4)))
                b_l2p = o_l2p + e * rs_max_rep
                p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p) * fx.Int64(4)))
                p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p + fx.Int32(1)) * fx.Int64(4)))
                buf[rs_lut_off + idx] = (s < k0).select(p0, p1)

    return step_sum


# --- Decode device solver (weight-load bound: strict active-expert consolidation) ---


def _emit_decode_solve(
    *,
    tid,
    lds_base,
    buf,
    rs_e_log,
    rs_max_rep,
    rs_lut_off,
    rs_l2p_off,
    rs_rcnt_off,
    rs_ema_off,
    o_phys,
    o_ema,
    o_rc,
    o_l2p,
    o_k0,
    npes: int,
    epr: int,
    num_slots: int,
    sbm: int,
    pb: int,
):
    """Decode (weight-load-bound) FlyDSL solver:
    - Instant EMA reset on >4x batch regime shift (e.g. Prefill -> Decode).
    - Active physical expert cost = 1 weight load (``SBM_Q4``) + token tie-breaker (``+ em``).
    - Strict no-split consolidation (``k0 in {0, 16}`` / single lightest rank) so redundant
      replicas never duplicate MXFP4 weight HBM reads; 2 rounds of coordinate descent equalize
      active physical experts per rank.
    - Cold experts (``em == 0``) take virtual weight ``1`` so they stay unsplit and spread
      evenly across ranks instead of colliding on rank 0 when woken up."""
    TOTAL_PHY = int(npes * epr)
    RLUT_SLOTS = int(num_slots)
    SBM_Q4 = int(sbm) * 16

    # 1. Reconstruct exact, LUT-invariant global logical demand + old_ema_sum.
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        cnt_e = fx.Int32(0)
        b_l2p = rs_l2p_off + e * rs_max_rep
        for r in range(fx.Int32(0), rc, fx.Int32(1)):
            pid = buf[b_l2p + r]
            if (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + pid) * fx.Int64(4))
                )
        if cnt_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
        old_e = buf[rs_ema_off + e]
        if old_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4), old_e)
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))
    old_ema_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4)))

    if step_sum > fx.Int32(0):
        cur_sum_q4 = step_sum * fx.Int32(16)
        regime_shift = (old_ema_sum == fx.Int32(0)) | (
            cur_sum_q4 * fx.Int32(4) < old_ema_sum
        ) | (cur_sum_q4 > old_ema_sum * fx.Int32(4))

        # 2. Parallel EMA update, weight-load single-replica baseline, and LDS preload.
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            acc_e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
            old_ema = buf[rs_ema_off + e]
            cur_s = acc_e * fx.Int32(16)
            new_ema = regime_shift.select(
                cur_s,
                (old_ema * fx.Int32(3) + cur_s + fx.Int32(2)) >> fx.Int32(2),
            )
            buf[rs_ema_off + e] = new_ema
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 1) * fx.Int64(4), new_ema)
            rc = buf[rs_rcnt_off + e]
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4), rc)
            if (rc == fx.Int32(1)) & (new_ema > fx.Int32(0)):
                pid = buf[rs_l2p_off + e * rs_max_rep]
                if pid >= fx.Int32(0):
                    own = pid // fx.Int32(epr)
                    t_cost = fx.Int32(SBM_Q4) + new_ema
                    comm_ops.atomic_add_lds(lds_base + fx.Int64(own) * fx.Int64(4), t_cost)
        total_l2p = rs_e_log * rs_max_rep
        for idx in range(tid, total_l2p, fx.Int32(pb)):
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_l2p + idx) * fx.Int64(4), buf[rs_l2p_off + idx]
            )
        fx.barrier()

        # 3. Pure consolidation (active-first + 2-round coupled coordinate descent in LDS).
        if tid == fx.Int32(0):
            # Round 0: active experts first (tier 0: em > 0), then cold experts (tier 1: em == 0).
            for tier in range(fx.Int32(0), fx.Int32(2), fx.Int32(1)):
                for e in range(fx.Int32(0), rs_e_log, fx.Int32(1)):
                    rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                    em = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                    in_tier = ((tier == fx.Int32(0)) & (em > fx.Int32(0))) | (
                        (tier != fx.Int32(0)) & (em == fx.Int32(0))
                    )
                    if (rc > fx.Int32(1)) & in_tier:
                        base_l2p = o_l2p + e * rs_max_rep
                        base_lut = rs_lut_off + e * fx.Int32(RLUT_SLOTS)
                        cost1 = (em > fx.Int32(0)).select(fx.Int32(SBM_Q4) + em, fx.Int32(1))
                        if rc == fx.Int32(2):
                            p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + fx.Int32(1)) * fx.Int64(4)))
                            o0 = p0 // fx.Int32(epr)
                            o1 = p1 // fx.Int32(epr)
                            l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4)))
                            l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4)))
                            pick0 = l0 <= l1
                            k0 = pick0.select(fx.Int32(RLUT_SLOTS), fx.Int32(0))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4), k0)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + pick0.select(cost1, fx.Int32(0)))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + pick0.select(fx.Int32(0), cost1))
                        else:
                            best_pid = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            best_own = best_pid // fx.Int32(epr)
                            best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                            for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                pid_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                own_r = pid_r // fx.Int32(epr)
                                ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                better = (pid_r >= fx.Int32(0)) & (ld_r < best_ld)
                                best_pid = better.select(pid_r, best_pid)
                                best_own = better.select(own_r, best_own)
                                best_ld = better.select(ld_r, best_ld)
                            for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                buf[base_lut + s] = best_pid
                            comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + cost1)

            # Rounds 1-2: coupled coordinate descent over active-expert placement.
            for _cd in range(fx.Int32(0), fx.Int32(2), fx.Int32(1)):
                for e in range(fx.Int32(0), rs_e_log, fx.Int32(1)):
                    rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
                    if rc > fx.Int32(1):
                        em = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                        base_l2p = o_l2p + e * rs_max_rep
                        base_lut = rs_lut_off + e * fx.Int32(RLUT_SLOTS)
                        cost1 = (em > fx.Int32(0)).select(fx.Int32(SBM_Q4) + em, fx.Int32(1))
                        if rc == fx.Int32(2):
                            p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + fx.Int32(1)) * fx.Int64(4)))
                            o0 = p0 // fx.Int32(epr)
                            o1 = p1 // fx.Int32(epr)
                            old_k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4)))
                            was0 = old_k0 > fx.Int32(0)
                            l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4))) - was0.select(cost1, fx.Int32(0))
                            l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4))) - was0.select(fx.Int32(0), cost1)
                            pick0 = l0 <= l1
                            k0 = pick0.select(fx.Int32(RLUT_SLOTS), fx.Int32(0))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4), k0)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + pick0.select(cost1, fx.Int32(0)))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + pick0.select(fx.Int32(0), cost1))
                        else:
                            old_own = buf[base_lut] // fx.Int32(epr)
                            old_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4)))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4), old_ld - cost1)
                            best_pid = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            best_own = best_pid // fx.Int32(epr)
                            best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                            for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                pid_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                own_r = pid_r // fx.Int32(epr)
                                ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                better = (pid_r >= fx.Int32(0)) & (ld_r < best_ld)
                                best_pid = better.select(pid_r, best_pid)
                                best_own = better.select(own_r, best_own)
                                best_ld = better.select(ld_r, best_ld)
                            for s in range(fx.Int32(0), fx.Int32(RLUT_SLOTS), fx.Int32(1)):
                                buf[base_lut + s] = best_pid
                            comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + cost1)
        fx.barrier()

        # 4. Parallel coalesced LUT flush for all 2-replica experts.
        total_lut = rs_e_log * fx.Int32(RLUT_SLOTS)
        for idx in range(tid, total_lut, fx.Int32(pb)):
            e = idx >> fx.Int32(4)
            s = idx & fx.Int32(RLUT_SLOTS - 1)
            rc = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc + e) * fx.Int64(4)))
            if rc == fx.Int32(2):
                k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + e) * fx.Int64(4)))
                b_l2p = o_l2p + e * rs_max_rep
                p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p) * fx.Int64(4)))
                p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p + fx.Int32(1)) * fx.Int64(4)))
                buf[rs_lut_off + idx] = (s < k0).select(p0, p1)

    return step_sum


def _emit_device_entry(
    *,
    is_decode: bool,
    tid,
    lds_base,
    arg_state,
    npes: int,
    epr: int,
    arg_phys_cnt=None,
    arg_p2p_phys=None,
    arg_expected=None,
    phys_cnt_stride: int = 0,
    num_slots: int = ROUTE_LUT_SLOTS,
    sbm: int = 64,
    pb: int = 256,
    update_mask: int = 7,
):
    """Shared traced prologue (step gate + phys_cnt load into LDS) dispatching at compile time
    to either the Prefill solver or Decode solver."""
    TOTAL_PHY = int(npes * epr)
    PHYS_STRIDE = int(phys_cnt_stride)
    UMASK = int(update_mask)

    buf = ptr_buf_tensor(arg_state, fx.Int32)
    rs_e_log = buf[fx.Int32(0)]
    rs_max_rep = buf[fx.Int32(1)]
    rs_lut_off = buf[fx.Int32(2)]
    rs_l2p_off = buf[fx.Int32(3)]
    rs_rcnt_off = buf[fx.Int32(4)]
    rs_ema_off = buf[fx.Int32(5)]

    o_phys = fx.Int32(npes + 3)
    o_ema = o_phys + fx.Int32(TOTAL_PHY)
    o_rc = o_ema + rs_e_log
    o_l2p = o_rc + rs_e_log
    o_k0 = o_l2p + rs_e_log * rs_max_rep

    step_cnt = buf[fx.Int32(7)]
    do_update = (step_cnt & fx.Int32(UMASK)) == fx.Int32(0)
    if not do_update:
        if tid == fx.Int32(0):
            buf[fx.Int32(7)] = step_cnt + fx.Int32(1)
    if do_update:
        if tid < fx.Int32(npes + 3):
            comm_ops.store_i32_lds(lds_base + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))

        if const_expr(arg_p2p_phys is not None):
            exp_t = ptr_buf_tensor(arg_expected, fx.Int32)
            call_slot = (exp_t[fx.Int32(npes)] // fx.Int32(epr)) & fx.Int32(3)
            slot_byte_off = fx.Int64(call_slot * fx.Int32(PHYS_STRIDE))
            p2p = ptr_buf_tensor(arg_p2p_phys, fx.Int64)
            for p in range(tid, fx.Int32(TOTAL_PHY), fx.Int32(pb)):
                p = fx.Int32(p)
                peer = p // fx.Int32(epr)
                loc = p - peer * fx.Int32(epr)
                peer_ptr = p2p[peer]
                c_p = fx.Int32(
                    comm_ops.load_i32_global_system(
                        peer_ptr + slot_byte_off + fx.Int64(loc) * fx.Int64(4)
                    )
                )
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_phys + p) * fx.Int64(4), c_p)
        elif const_expr(arg_phys_cnt is not None):
            phys_t = ptr_buf_tensor(arg_phys_cnt, fx.Int32)
            for p in range(tid, fx.Int32(TOTAL_PHY), fx.Int32(pb)):
                p = fx.Int32(p)
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_phys + p) * fx.Int64(4), phys_t[p])
        fx.barrier()

        if const_expr(is_decode):
            step_sum = _TRACED_DECODE_SOLVE(
                tid=tid,
                lds_base=lds_base,
                buf=buf,
                rs_e_log=rs_e_log,
                rs_max_rep=rs_max_rep,
                rs_lut_off=rs_lut_off,
                rs_l2p_off=rs_l2p_off,
                rs_rcnt_off=rs_rcnt_off,
                rs_ema_off=rs_ema_off,
                o_phys=o_phys,
                o_ema=o_ema,
                o_rc=o_rc,
                o_l2p=o_l2p,
                o_k0=o_k0,
                npes=npes,
                epr=epr,
                num_slots=num_slots,
                sbm=sbm,
                pb=pb,
            )
        else:
            step_sum = _TRACED_PREFILL_SOLVE(
                tid=tid,
                lds_base=lds_base,
                buf=buf,
                rs_e_log=rs_e_log,
                rs_max_rep=rs_max_rep,
                rs_lut_off=rs_lut_off,
                rs_l2p_off=rs_l2p_off,
                rs_rcnt_off=rs_rcnt_off,
                rs_ema_off=rs_ema_off,
                o_phys=o_phys,
                o_ema=o_ema,
                o_rc=o_rc,
                o_l2p=o_l2p,
                o_k0=o_k0,
                npes=npes,
                epr=epr,
                num_slots=num_slots,
                pb=pb,
            )
        if tid == fx.Int32(0):
            if step_sum > fx.Int32(0):
                buf[fx.Int32(7)] = step_cnt + fx.Int32(1)


def _init_traced_devices():
    global _TRACED_PREFILL_SOLVE, _TRACED_DECODE_SOLVE, _TRACED_PREFILL_UPD, _TRACED_DECODE_UPD
    if _TRACED_PREFILL_SOLVE is None:
        _ensure_flydsl_globals()
        _TRACED_PREFILL_SOLVE = comm_ops.traced(_emit_prefill_solve)
        _TRACED_DECODE_SOLVE = comm_ops.traced(_emit_decode_solve)
        _TRACED_PREFILL_UPD = comm_ops.traced(_emit_device_entry)
        _TRACED_DECODE_UPD = _TRACED_PREFILL_UPD


def fast_eplb_prefill_update_device(
    *,
    tid,
    lds_base,
    arg_state,
    npes: int,
    epr: int,
    arg_phys_cnt=None,
    arg_p2p_phys=None,
    arg_expected=None,
    phys_cnt_stride: int = 0,
    num_slots: int = ROUTE_LUT_SLOTS,
    pb: int = 256,
    update_mask: int = 7,
):
    """FlyDSL device function for **Prefill (compute-bound)** EP kernels.

    Inlineable into a single workgroup (e.g. ``if bid == 0:``) of any FlyDSL ``@flyc.kernel``.
    Runs continuous global water-filling + 2-round coupled coordinate descent in LDS.
    """
    _init_traced_devices()
    _TRACED_PREFILL_UPD(
        is_decode=False,
        tid=tid,
        lds_base=lds_base,
        arg_state=arg_state,
        npes=npes,
        epr=epr,
        arg_phys_cnt=arg_phys_cnt,
        arg_p2p_phys=arg_p2p_phys,
        arg_expected=arg_expected,
        phys_cnt_stride=phys_cnt_stride,
        num_slots=num_slots,
        sbm=64,
        pb=pb,
        update_mask=update_mask,
    )


def fast_eplb_decode_update_device(
    *,
    tid,
    lds_base,
    arg_state,
    npes: int,
    epr: int,
    arg_phys_cnt=None,
    arg_p2p_phys=None,
    arg_expected=None,
    phys_cnt_stride: int = 0,
    num_slots: int = ROUTE_LUT_SLOTS,
    sbm: int = 64,
    pb: int = 256,
    update_mask: int = 7,
):
    """FlyDSL device function for **Decode (weight-load-bound)** EP kernels.

    Inlineable into a single workgroup (e.g. ``if bid == 0:``) of any FlyDSL ``@flyc.kernel``.
    Consolidates every multi-replica expert onto a single lightest rank (zero duplicate weight
    reads), equalizes active physical experts per rank via 2-round coordinate descent, resets
    EMA instantly on Prefill->Decode shifts, and spreads cold experts evenly across ranks.
    """
    _init_traced_devices()
    _TRACED_DECODE_UPD(
        is_decode=True,
        tid=tid,
        lds_base=lds_base,
        arg_state=arg_state,
        npes=npes,
        epr=epr,
        arg_phys_cnt=arg_phys_cnt,
        arg_p2p_phys=arg_p2p_phys,
        arg_expected=arg_expected,
        phys_cnt_stride=phys_cnt_stride,
        num_slots=num_slots,
        sbm=sbm,
        pb=pb,
        update_mask=update_mask,
    )


# ---------------------------------------------------------------------------
# Thin @flyc.kernel shells (built directly on the Prefill / Decode device fns)
# ---------------------------------------------------------------------------


@functools.cache
def compile_route_state_update(
    npes: int,
    epr: int,
    phys_cnt_stride: int,
    num_slots: int = ROUTE_LUT_SLOTS,
    mode: str = "prefill",
    sbm: int = 64,
    update_mask: int = 7,
):
    """Thin 1-CTA ``@flyc.kernel`` wrapper around Prefill/Decode device functions for ``MegaMoeOp``."""
    if mode not in ("prefill", "decode"):
        raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    PB = 256
    MAX_LDS_INTS = 8192

    @_fx.struct
    class RouteUpdateLds:
        mem: _fx.Array[_fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"mega_moe_route_update_{mode}_w{npes}_e{epr}_ps{int(phys_cnt_stride)}_s{int(num_slots)}_m{int(sbm)}_u{int(update_mask)}_v8",
        known_block_size=[PB, 1, 1],
    )
    def _route_update(arg_state: _fx.Int64, arg_p2p_phys: _fx.Int64, arg_expected: _fx.Int64):
        lds_ = _fx.SharedAllocator().allocate(RouteUpdateLds).peek()
        lds_ptr = _fx.Int64(_fx.ptrtoint(lds_.mem.ptr))
        if mode == "decode":
            fast_eplb_decode_update_device(
                tid=_fx.thread_idx.x,
                lds_base=lds_ptr,
                arg_state=arg_state,
                npes=npes,
                epr=epr,
                arg_p2p_phys=arg_p2p_phys,
                arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride,
                num_slots=num_slots,
                sbm=sbm,
                pb=PB,
                update_mask=update_mask,
            )
        else:
            fast_eplb_prefill_update_device(
                tid=_fx.thread_idx.x,
                lds_base=lds_ptr,
                arg_state=arg_state,
                npes=npes,
                epr=epr,
                arg_p2p_phys=arg_p2p_phys,
                arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride,
                num_slots=num_slots,
                pb=PB,
                update_mask=update_mask,
            )

    @flyc.jit
    def launch(
        arg_state: _fx.Int64,
        arg_p2p_phys: _fx.Int64,
        arg_expected: _fx.Int64,
        stream: _fx.Stream,
    ):
        _route_update(arg_state, arg_p2p_phys, arg_expected).launch(
            grid=(1, 1, 1), block=(PB, 1, 1), stream=stream
        )

    return launch


@functools.cache
def compile_fast_eplb_kernel(
    npes: int,
    epr: int,
    num_slots: int = ROUTE_LUT_SLOTS,
    mode: str = "prefill",
    sbm: int = 64,
    update_mask: int = 0,
):
    """Thin 1-CTA ``@flyc.kernel`` wrapper around Prefill or Decode device functions."""
    if mode not in ("prefill", "decode"):
        raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    PB = 256
    MAX_LDS_INTS = 8192

    @_fx.struct
    class FastEplbLds:
        mem: _fx.Array[_fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"fast_eplb_{mode}_w{npes}_e{epr}_s{int(num_slots)}_m{int(sbm)}_u{int(update_mask)}_v8",
        known_block_size=[PB, 1, 1],
    )
    def _fast_eplb(arg_state: _fx.Int64, arg_phys_cnt: _fx.Int64):
        lds_ = _fx.SharedAllocator().allocate(FastEplbLds).peek()
        lds_ptr = _fx.Int64(_fx.ptrtoint(lds_.mem.ptr))
        if mode == "decode":
            fast_eplb_decode_update_device(
                tid=_fx.thread_idx.x,
                lds_base=lds_ptr,
                arg_state=arg_state,
                npes=npes,
                epr=epr,
                arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots,
                sbm=sbm,
                pb=PB,
                update_mask=update_mask,
            )
        else:
            fast_eplb_prefill_update_device(
                tid=_fx.thread_idx.x,
                lds_base=lds_ptr,
                arg_state=arg_state,
                npes=npes,
                epr=epr,
                arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots,
                pb=PB,
                update_mask=update_mask,
            )

    @flyc.jit
    def launch(arg_state: _fx.Int64, arg_phys_cnt: _fx.Int64, stream: _fx.Stream):
        _fast_eplb(arg_state, arg_phys_cnt).launch(
            grid=(1, 1, 1), block=(PB, 1, 1), stream=stream
        )

    return launch


def fast_eplb_step(
    state: torch.Tensor,
    phys_cnt: torch.Tensor,
    *,
    npes: int,
    epr: int,
    mode: str = "prefill",
    sbm: int = 64,
    update_every: int = 1,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Launch :func:`compile_fast_eplb_kernel` (``mode='prefill'`` or ``'decode'``) on ``state``."""
    if update_every <= 0 or (update_every & (update_every - 1)):
        raise ValueError(f"update_every must be a power of two, got {update_every}")
    if phys_cnt.dtype != torch.int32 or not phys_cnt.is_contiguous() or phys_cnt.numel() != npes * epr:
        raise ValueError(f"phys_cnt must be contiguous int32[{npes * epr}]")
    import flydsl.expr as _fx

    from ._vendor.tensor_shim import _run_compiled

    umask = update_every - 1
    key = (mode, int(npes), int(epr), ROUTE_LUT_SLOTS, int(sbm), umask)
    exe = _FAST_EPLB_CACHE.get(key)
    if exe is None:
        exe = compile_fast_eplb_kernel(
            npes=npes, epr=epr, num_slots=ROUTE_LUT_SLOTS, mode=mode, sbm=sbm, update_mask=umask
        )
        _FAST_EPLB_CACHE[key] = exe
    st = torch.cuda.current_stream(state.device) if stream is None else stream
    _run_compiled(
        exe, _fx.Int64(state.data_ptr()), _fx.Int64(phys_cnt.data_ptr()), _fx.Stream(st.cuda_stream)
    )
    return state


@functools.cache
def compile_fast_eplb_route_kernel(num_slots: int = ROUTE_LUT_SLOTS):
    """Thin ``@flyc.kernel`` wrapper around :func:`fast_eplb_resolve_id` for standalone LUT routing."""
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    from ._vendor.tensor_shim import ptr_buf_tensor as _pbt

    PB = 256

    @flyc.kernel(name=f"fast_eplb_route_s{int(num_slots)}_v1", known_block_size=[PB, 1, 1])
    def _route_lut(
        arg_in_ids: _fx.Int64,
        arg_out_ids: _fx.Int64,
        arg_state: _fx.Int64,
        n_total: _fx.Int32,
        topk: _fx.Int32,
        rank: _fx.Int32,
    ):
        idx = _fx.block_idx.x * _fx.Int32(PB) + _fx.thread_idx.x
        if idx < n_total:
            in_t = _pbt(arg_in_ids, _fx.Int32)
            out_t = _pbt(arg_out_ids, _fx.Int32)
            st = _pbt(arg_state, _fx.Int32)
            tok = idx // topk
            out_t[idx] = fast_eplb_resolve_id(st, in_t[idx], tok, rank=rank, num_slots=num_slots)

    @flyc.jit
    def launch(
        arg_in_ids: _fx.Int64,
        arg_out_ids: _fx.Int64,
        arg_state: _fx.Int64,
        n_total: _fx.Int32,
        topk: _fx.Int32,
        rank: _fx.Int32,
        grid_x: _fx.Int32,
        stream: _fx.Stream,
    ):
        _route_lut(arg_in_ids, arg_out_ids, arg_state, n_total, topk, rank).launch(
            grid=(grid_x, 1, 1), block=(PB, 1, 1), stream=stream
        )

    return launch


def fast_eplb_route(
    logical_ids: torch.Tensor,
    state: torch.Tensor,
    *,
    rank: int = 0,
    out: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Map ``logical_ids[tokens, topk]`` (int32) -> physical expert IDs using ``state`` LUT."""
    if logical_ids.ndim != 2 or logical_ids.dtype != torch.int32 or not logical_ids.is_contiguous():
        raise ValueError("logical_ids must be contiguous 2D int32[tokens, topk]")
    import flydsl.expr as _fx

    from ._vendor.tensor_shim import _run_compiled

    tokens, topk = int(logical_ids.shape[0]), int(logical_ids.shape[1])
    n_total = tokens * topk
    res = torch.empty_like(logical_ids) if out is None else out
    if n_total == 0:
        return res
    exe = compile_fast_eplb_route_kernel(ROUTE_LUT_SLOTS)
    grid_x = (n_total + 255) // 256
    st = torch.cuda.current_stream(logical_ids.device) if stream is None else stream
    _run_compiled(
        exe,
        _fx.Int64(logical_ids.data_ptr()),
        _fx.Int64(res.data_ptr()),
        _fx.Int64(state.data_ptr()),
        _fx.Int32(n_total),
        _fx.Int32(topk),
        _fx.Int32(int(rank)),
        _fx.Int32(grid_x),
        _fx.Stream(st.cuda_stream),
    )
    return res
