"""In-kernel multi-step hotspot balancing (Mori Fast Custom LPLB) for ``MegaMoeOp``
and general EP MoE kernels.

A single flat contiguous ``int32`` GPU tensor per MoE layer (``route_state``) holds:
1. Static topology + pre-baked multi-replica index list (refreshed only on slow-loop EPLB).
2. Runtime-tunable policy header ``[8..15]`` (hot-swappable via :func:`set_lplb_policy`
   with zero kernel recompilation and full CUDA Graph compatibility):
   - ``algo``: ``0`` = Prefill water-fill, ``1`` = Decode strict no-split, ``2`` = Off.
   - ``update_mask``: update every ``update_mask + 1`` steps (power of two; default ``3`` -> every 4).
   - ``cd_rounds``: coupled coordinate descent iterations (default ``1``).
   - ``ema_shift``: EMA smoothing ``alpha = 1 / 2^ema_shift`` (``0`` = no history; default ``2`` -> 1/4).
   - ``sbm_q4``: Decode fixed weight-load cost in Q4 units (``sbm * 16``; default ``1024``).
   - ``flags``: bit 0 enables ``>4x`` regime-shift instant EMA reset (default ``1``).
3. Routing LUT ``lut[E_log, 16]`` and fixed-point (x16) logical demand EMA ``ema[E_log]``.

All replica counts (``rc == 2`` and ``rc = 3..10+``) execute with zero integer divisions
and zero global memory reads/writes inside the serial solve loop (100% LDS-resident,
coalesced 256-thread parallel LUT flush).
"""

from dataclasses import dataclass
import functools

import torch

ROUTE_LUT_SLOTS = 16
# Header layout (16 int32 words):
#   [0] e_log       [1] max_rep     [2] lut_off     [3] l2p_off
#   [4] rcnt_off    [5] ema_off     [6] n_multi     [7] step_cnt
#   [8] algo        [9] update_mask [10] cd_rounds  [11] ema_shift
#   [12] sbm_q4     [13] flags      [14] reserved0  [15] reserved1
ROUTE_STATE_HDR = 16

LPLB_ALGO_PREFILL = 0
LPLB_ALGO_DECODE = 1
LPLB_ALGO_OFF = 2

_ALGO_NAME_TO_ID = {
    "prefill": LPLB_ALGO_PREFILL,
    "decode": LPLB_ALGO_DECODE,
    "off": LPLB_ALGO_OFF,
}

@dataclass(frozen=True)
class LplbPolicy:
    """Runtime-tunable Mori Fast Custom LPLB policy stored inside ``route_state[8..13]``.

    Hot-swappable at any time via :func:`set_lplb_policy` with zero kernel recompilation
    and full CUDA Graph compatibility.
    """

    algo: str = "prefill"       # "prefill" | "decode" | "off"
    update_every: int = 4       # 1, 2, 4, 8, 16 (power of two)
    cd_rounds: int = 1          # 0, 1, 2, 3 (coupled coordinate descent passes)
    ema_shift: int = 2          # 0 (no EMA), 1 (1/2), 2 (1/4), 3 (1/8)
    sbm: int = 64               # Decode fixed weight-load cost weight
    regime_reset: bool = True   # Instant EMA reset on >4x batch-size regime jump


def _validate_policy_fields(
    *,
    algo: str | int,
    update_every: int,
    cd_rounds: int,
    ema_shift: int,
    sbm: int,
) -> int:
    algo_id = _parse_algo(algo)
    if update_every <= 0 or (update_every & (update_every - 1)):
        raise ValueError(f"update_every must be a power of two, got {update_every}")
    if cd_rounds < 0:
        raise ValueError(f"cd_rounds must be >= 0, got {cd_rounds}")
    if ema_shift < 0 or ema_shift > 8:
        raise ValueError(f"ema_shift must be in [0, 8], got {ema_shift}")
    if sbm < 0:
        raise ValueError(f"sbm must be >= 0, got {sbm}")
    return algo_id


def _parse_algo(algo: str | int) -> int:
    if isinstance(algo, int):
        if algo not in (LPLB_ALGO_PREFILL, LPLB_ALGO_DECODE, LPLB_ALGO_OFF):
            raise ValueError(f"invalid algo id {algo}")
        return algo
    key = str(algo).lower()
    if key not in _ALGO_NAME_TO_ID:
        raise ValueError(f"algo must be one of {tuple(_ALGO_NAME_TO_ID)}, got {algo!r}")
    return _ALGO_NAME_TO_ID[key]


def hash_route_slot(
    token_ids: torch.Tensor,
    rank: int,
    num_slots: int = ROUTE_LUT_SLOTS,
) -> torch.Tensor:
    """Reference slot hash matching ``fast_eplb_resolve_id`` bit-for-bit."""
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
    rep_idx = torch.div(s * rc, num_slots, rounding_mode="floor").clamp(max=log2phy.shape[1] - 1)
    return log2phy.gather(1, rep_idx).to(torch.int32)


def make_route_state(
    log2phy: torch.Tensor,
    replica_count: torch.Tensor,
    *,
    world_size: int,
    num_slots: int = ROUTE_LUT_SLOTS,
    policy: LplbPolicy | None = None,
    algo: str | int | None = None,
    update_every: int | None = None,
    cd_rounds: int | None = None,
    ema_shift: int | None = None,
    sbm: int | None = None,
    regime_reset: bool | None = None,
) -> torch.Tensor:
    """Allocate a static per-layer ``int32`` ``route_state`` buffer with embedded runtime policy.

    All policy parameters (``algo``, ``update_every``, ``cd_rounds``, ``ema_shift``, ``sbm``,
    ``regime_reset``) can be hot-swapped at any time via :func:`set_lplb_policy` without
    recompiling kernels or breaking CUDA Graphs.
    """
    _ = world_size
    if log2phy.ndim != 2:
        raise ValueError(f"log2phy must be 2D [E_log, max_rep], got {tuple(log2phy.shape)}")
    if replica_count.ndim != 1 or replica_count.shape[0] != log2phy.shape[0]:
        raise ValueError("replica_count must be 1D [E_log] matching log2phy")
    if num_slots != ROUTE_LUT_SLOTS:
        raise ValueError(f"num_slots must be {ROUTE_LUT_SLOTS}, got {num_slots}")
    base = LplbPolicy() if policy is None else policy
    algo = base.algo if algo is None else algo
    update_every = base.update_every if update_every is None else update_every
    cd_rounds = base.cd_rounds if cd_rounds is None else cd_rounds
    ema_shift = base.ema_shift if ema_shift is None else ema_shift
    sbm = base.sbm if sbm is None else sbm
    regime_reset = base.regime_reset if regime_reset is None else regime_reset
    _validate_policy_fields(
        algo=algo, update_every=update_every, cd_rounds=cd_rounds, ema_shift=ema_shift, sbm=sbm
    )

    device = log2phy.device
    e_log, max_rep = int(log2phy.shape[0]), int(log2phy.shape[1])
    lut_off = ROUTE_STATE_HDR
    l2p_off = lut_off + e_log * num_slots
    rcnt_off = l2p_off + e_log * max_rep
    ema_off = rcnt_off + e_log
    multi_off = ema_off + e_log
    total = multi_off + e_log

    buf = torch.zeros(total, dtype=torch.int32, device=device)
    l2p_i32 = log2phy.to(device=device, dtype=torch.int32).contiguous()
    rc_i32 = replica_count.to(device=device, dtype=torch.int32).contiguous()
    multi_idx = torch.nonzero(rc_i32 > 1, as_tuple=False).reshape(-1).to(torch.int32)
    n_multi = int(multi_idx.numel())
    hdr = torch.tensor(
        [
            e_log,
            max_rep,
            lut_off,
            l2p_off,
            rcnt_off,
            ema_off,
            n_multi,
            0,
            _parse_algo(algo),
            int(update_every) - 1,
            int(cd_rounds),
            int(ema_shift),
            int(sbm) * 16,
            1 if regime_reset else 0,
            0,
            0,
        ],
        dtype=torch.int32,
        device=device,
    )
    buf[:ROUTE_STATE_HDR].copy_(hdr)
    buf[lut_off:l2p_off].copy_(_fill_uniform_lut(l2p_i32, rc_i32, num_slots).reshape(-1))
    buf[l2p_off:rcnt_off].copy_(l2p_i32.reshape(-1))
    buf[rcnt_off:ema_off].copy_(rc_i32)
    if n_multi > 0:
        buf[multi_off : multi_off + n_multi].copy_(multi_idx)
    return buf


def set_lplb_policy(
    state: torch.Tensor,
    policy: LplbPolicy | None = None,
    *,
    algo: str | int | None = None,
    update_every: int | None = None,
    cd_rounds: int | None = None,
    ema_shift: int | None = None,
    sbm: int | None = None,
    regime_reset: bool | None = None,
    reset_step_cnt: bool = False,
) -> torch.Tensor:
    """Hot-update runtime LPLB policy fields inside ``state[8..13]`` on GPU.

    Zero kernel recompilation, safe to call between CUDA Graph replays.
    Pass a full :class:`LplbPolicy` and/or individual keyword overrides.
    """
    if state.numel() < ROUTE_STATE_HDR or state.dtype != torch.int32:
        raise ValueError("state must be a route_state int32 tensor from make_route_state()")
    if policy is not None:
        algo = policy.algo if algo is None else algo
        update_every = policy.update_every if update_every is None else update_every
        cd_rounds = policy.cd_rounds if cd_rounds is None else cd_rounds
        ema_shift = policy.ema_shift if ema_shift is None else ema_shift
        sbm = policy.sbm if sbm is None else sbm
        regime_reset = policy.regime_reset if regime_reset is None else regime_reset

    if (
        algo is not None
        and update_every is not None
        and cd_rounds is not None
        and ema_shift is not None
        and sbm is not None
        and regime_reset is not None
    ):
        algo_id = _validate_policy_fields(
            algo=algo, update_every=update_every, cd_rounds=cd_rounds, ema_shift=ema_shift, sbm=sbm
        )
        vals = torch.tensor(
            [algo_id, int(update_every) - 1, int(cd_rounds), int(ema_shift), int(sbm) * 16, 1 if regime_reset else 0],
            dtype=torch.int32,
        )
        state[8:14].copy_(vals)
    else:
        if algo is not None:
            state[8] = _parse_algo(algo)
        if update_every is not None:
            if update_every <= 0 or (update_every & (update_every - 1)):
                raise ValueError(f"update_every must be a power of two, got {update_every}")
            state[9] = int(update_every) - 1
        if cd_rounds is not None:
            if cd_rounds < 0:
                raise ValueError(f"cd_rounds must be >= 0, got {cd_rounds}")
            state[10] = int(cd_rounds)
        if ema_shift is not None:
            if ema_shift < 0 or ema_shift > 8:
                raise ValueError(f"ema_shift must be in [0, 8], got {ema_shift}")
            state[11] = int(ema_shift)
        if sbm is not None:
            if sbm < 0:
                raise ValueError(f"sbm must be >= 0, got {sbm}")
            state[12] = int(sbm) * 16
        if regime_reset is not None:
            state[13] = 1 if regime_reset else 0
    if reset_step_cnt:
        state[7] = 0
    return state


def get_lplb_policy(state: torch.Tensor) -> LplbPolicy:
    """Read back the active runtime :class:`LplbPolicy` from ``state[8..13]``."""
    vals = state[8:14].detach().cpu().tolist()
    inv = {v: k for k, v in _ALGO_NAME_TO_ID.items()}
    return LplbPolicy(
        algo=inv.get(vals[0], str(vals[0])),
        update_every=vals[1] + 1,
        cd_rounds=vals[2],
        ema_shift=vals[3],
        sbm=vals[4] // 16,
        regime_reset=bool(vals[5] & 1),
    )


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
    """Update ``log2phy``, ``replica_count``, and pre-baked ``multi_list`` in-place
    after slow-loop EPLB migration."""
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
    multi_off = ema_off + e_log
    multi_idx = torch.nonzero(rc_i32 > 1, as_tuple=False).reshape(-1).to(torch.int32)
    n_multi = int(multi_idx.numel())
    state[6] = n_multi
    if n_multi > 0:
        state[multi_off : multi_off + n_multi].copy_(multi_idx)
    if reset_ema:
        state[ema_off : ema_off + e_log].zero_()
    return state


# ---------------------------------------------------------------------------
# FlyDSL fast-loop EPLB device functions (runtime policy + rc>=3 zero-div/LDS)
# ---------------------------------------------------------------------------

_FAST_EPLB_CACHE: dict[tuple, object] = {}
_TRACED_PREFILL_SOLVE = None
_TRACED_DECODE_SOLVE = None
_TRACED_DEVICE_ENTRY = None
fx = None
comm_ops = None
ptr_buf_tensor = None
const_expr = None
rocdl = None
T = None


def _ensure_flydsl_globals():
    global fx, comm_ops, ptr_buf_tensor, const_expr, rocdl, T
    if fx is None:
        import flydsl.expr as _fx
        from flydsl.expr import const_expr as _ce
        from flydsl.expr import rocdl as _rocdl
        from flydsl.expr.typing import T as _T

        from ._vendor import comm_ops as _comm_ops
        from ._vendor.tensor_shim import ptr_buf_tensor as _pbt

        fx = _fx
        comm_ops = _comm_ops
        ptr_buf_tensor = _pbt
        const_expr = _ce
        rocdl = _rocdl
        T = _T


def fast_eplb_lds_ints(
    npes: int,
    epr: int,
    e_log: int,
    max_rep: int,
    max_multi: int | None = None,
) -> int:
    """Number of ``int32`` LDS words required by :func:`fast_eplb_update_device`.

    Compact layout from ``lds_base`` (uses ``n_multi`` instead of ``e_log`` for multi-rep tables):
      ``[0 .. npes)`` rank_load | ``[npes]`` step_sum | ``[npes + 1]`` ema_sum |
      ``[npes + 2]`` old_ema_sum | ``phys_cnt[npes * epr]`` |
      ``ema[e_log]`` | ``old_ema[e_log]`` | ``rc_own[e_log]`` |
      ``multi[M]`` | ``pack[M]`` | ``aux[M]`` | ``k0[M]`` |
      ``l2p_pack[M * max_rep]`` | ``mlut[M * 16]``.
    """
    m_cap = int(min(e_log, max(1, npes * epr - e_log))) if max_multi is None else int(max_multi)
    return (
        int(npes)
        + 3
        + int(npes) * int(epr)
        + int(e_log) * 3
        + m_cap * (4 + 2 * int(max_rep))
    )


def fast_eplb_resolve_id(
    state_buf,
    lid,
    tok,
    *,
    rank,
    num_slots: int = ROUTE_LUT_SLOTS,
):
    """FlyDSL device function: map logical expert ``lid`` + token index ``tok`` -> physical expert ID."""
    _ensure_flydsl_globals()
    slot_mask = int(num_slots) - 1
    r_off = fx.Int32(rank * 5) if isinstance(rank, int) else rank * fx.Int32(5)
    h = (tok + r_off) * fx.Int32(1664525) + fx.Int32(1013904223)
    slot = (h >> fx.Int32(16)) & fx.Int32(slot_mask)
    lut_off = state_buf[fx.Int32(2)]
    safe_lid = (lid >= fx.Int32(0)).select(lid, fx.Int32(0))
    pid = state_buf[lut_off + safe_lid * fx.Int32(int(num_slots)) + slot]
    return (lid >= fx.Int32(0)).select(pid, lid)


# --- Prefill solver (m-indexed, rc>=3 zero-div + LDS mlut, runtime cd_rounds & ema_shift) ---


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
    n_multi,
    cd_rounds,
    ema_shift,
    o_phys,
    o_ema,
    o_old,
    o_rc_own,
    o_multi,
    o_pack,
    o_aux,
    o_k0,
    o_l2p,
    o_mlut,
    npes: int,
    epr: int,
    num_slots: int,
    pb: int,
):
    """Prefill (compute-bound) fast custom LPLB solver (3 barriers total):
    - Single merged parallel pass: single-rep baseline + m-indexed direct pack for ALL rc >= 2.
    - For rc >= 3: packs ``(owner << 16) | pid`` into ``o_l2p`` in parallel -> ZERO divisions in tid==0!
    - For rc >= 3: keeps 16-slot LUT in LDS ``o_mlut`` during all CD rounds -> ZERO global RW in tid==0!
    - Runtime ``cd_rounds`` and ``ema_shift`` read directly from ``route_state`` header."""
    TOTAL_PHY = int(npes * epr)
    RLUT_SLOTS = int(num_slots)
    ema_w = (fx.Int32(1) << ema_shift) - fx.Int32(1)
    safe_sh = (ema_shift > fx.Int32(0)).select(ema_shift - fx.Int32(1), fx.Int32(0))
    ema_half = (ema_shift > fx.Int32(0)).select(fx.Int32(1) << safe_sh, fx.Int32(0))

    # 1a. Single-replica baseline + EMA for rc == 1 experts.
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        if rc == fx.Int32(1):
            p0 = buf[rs_l2p_off + e * rs_max_rep]
            cnt_e = fx.Int32(0)
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + p0) * fx.Int64(4))
                )
            if cnt_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
            old_ema = buf[rs_ema_off + e]
            cur_s = cnt_e * fx.Int32(16)
            new_ema = ((old_ema == fx.Int32(0)) | (ema_shift == fx.Int32(0))).select(
                cur_s,
                (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
            )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
            if p0 >= fx.Int32(0):
                own = p0 // fx.Int32(epr)
                comm_ops.atomic_add_lds(lds_base + fx.Int64(own) * fx.Int64(4), new_ema)

    # 1b. Direct m-indexed pack for ONLY the M multi-replica experts (zero-div pre-pack for ALL rc >= 2!).
    for m in range(tid, n_multi, fx.Int32(pb)):
        m = fx.Int32(m)
        e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4)))
        rc = buf[rs_rcnt_off + e]
        b_l2p = rs_l2p_off + e * rs_max_rep
        old_ema = buf[rs_ema_off + e]
        if rc == fx.Int32(2):
            p0 = buf[b_l2p]
            p1 = buf[b_l2p + fx.Int32(1)]
            cnt_e = fx.Int32(0)
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + p0) * fx.Int64(4))
                )
            if (p1 >= fx.Int32(0)) & (p1 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + p1) * fx.Int64(4))
                )
            if cnt_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
            cur_s = cnt_e * fx.Int32(16)
            new_ema = ((old_ema == fx.Int32(0)) | (ema_shift == fx.Int32(0))).select(
                cur_s,
                (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
            )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
            chunk = (new_ema + fx.Int32(RLUT_SLOTS - 1)) >> fx.Int32(4)
            chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
            pack = (p0 // fx.Int32(epr)) | ((p1 // fx.Int32(epr)) << fx.Int32(16))
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), chunk)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4), pack)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep) * fx.Int64(4), p0)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep + fx.Int32(1)) * fx.Int64(4), p1)
        else:
            # Parallel rank-deduplication: keep 1 physical replica per distinct owner rank
            # (eliminates duplicate-rank splits & shrinks rc=5..10 down to uniq_rc <= npes).
            cnt_e = fx.Int32(0)
            seen_mask = fx.Int32(0)
            uniq_rc = fx.Int32(0)
            uo0 = fx.Int32(0)
            uo1 = fx.Int32(0)
            uo2 = fx.Int32(0)
            uo3 = fx.Int32(0)
            up0 = fx.Int32(0)
            up1 = fx.Int32(0)
            for r in range(fx.Int32(0), rc, fx.Int32(1)):
                pid = buf[b_l2p + r]
                valid = (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY))
                if valid:
                    cnt_e = cnt_e + fx.Int32(
                        comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + pid) * fx.Int64(4))
                    )
                    own = pid // fx.Int32(epr)
                    bit = fx.Int32(1) << (own & fx.Int32(31))
                    is_new = (own >= fx.Int32(32)) | ((seen_mask & bit) == fx.Int32(0))
                    if is_new:
                        seen_mask = (own < fx.Int32(32)).select(seen_mask | bit, seen_mask)
                        entry = (own << fx.Int32(16)) | (pid & fx.Int32(0xFFFF))
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(o_l2p + m * rs_max_rep + uniq_rc) * fx.Int64(4),
                            entry,
                        )
                        uo0 = (uniq_rc == fx.Int32(0)).select(own, uo0)
                        uo1 = (uniq_rc == fx.Int32(1)).select(own, uo1)
                        uo2 = (uniq_rc == fx.Int32(2)).select(own, uo2)
                        uo3 = (uniq_rc == fx.Int32(3)).select(own, uo3)
                        up0 = (uniq_rc == fx.Int32(0)).select(pid, up0)
                        up1 = (uniq_rc == fx.Int32(1)).select(pid, up1)
                        uniq_rc = uniq_rc + fx.Int32(1)
            if cnt_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
            cur_s = cnt_e * fx.Int32(16)
            new_ema = ((old_ema == fx.Int32(0)) | (ema_shift == fx.Int32(0))).select(
                cur_s,
                (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
            )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
            chunk = (new_ema + fx.Int32(RLUT_SLOTS - 1)) >> fx.Int32(4)
            chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), chunk)
            # Tag encoding for tid==0:
            #   0 <= pack < 0x40000000 : 2-way (also covers uniq_rc==1 via uo1=uo0, up1=up0)
            #   pack >= 0x40000000     : register-packed 3/4-way (7b owners + bit28=is4 + bit30=1)
            #   pack < 0               : general uniq_rc >= 5 (-uniq_rc)
            if uniq_rc <= fx.Int32(2):
                eff_o1 = (uniq_rc == fx.Int32(2)).select(uo1, uo0)
                eff_p1 = (uniq_rc == fx.Int32(2)).select(up1, up0)
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep) * fx.Int64(4), up0)
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep + fx.Int32(1)) * fx.Int64(4), eff_p1)
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4), uo0 | (eff_o1 << fx.Int32(16)))
            elif (uniq_rc <= fx.Int32(4)) & (fx.Int32(npes) <= fx.Int32(128)):
                is4_bit = (uniq_rc == fx.Int32(4)).select(fx.Int32(1 << 28), fx.Int32(0))
                pack34 = (
                    fx.Int32(0x40000000)
                    | is4_bit
                    | uo0
                    | (uo1 << fx.Int32(7))
                    | (uo2 << fx.Int32(14))
                    | (uo3 << fx.Int32(21))
                )
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4), pack34)
            else:
                comm_ops.store_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4), fx.Int32(0) - uniq_rc)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))

    if step_sum > fx.Int32(0):
        # 2. Pure-LDS, zero-division serial solve over M multi-replica experts:
        #    Round 0 (greedy water-fill) + cd_rounds (coupled CD).
        if tid == fx.Int32(0):
            total_rounds = fx.Int32(1) + cd_rounds
            for rnd in range(fx.Int32(0), total_rounds, fx.Int32(1)):
                for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                    pack = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4)))
                    chunk = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4)))
                    if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                        o0 = pack & fx.Int32(0xFFFF)
                        o1 = pack >> fx.Int32(16)
                        l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4)))
                        l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4)))
                        if rnd > fx.Int32(0):
                            old_k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                            l0 = l0 - old_k0 * chunk
                            l1 = l1 - (fx.Int32(RLUT_SLOTS) - old_k0) * chunk
                        rhs = l1 - l0 + fx.Int32(RLUT_SLOTS + 1) * chunk
                        rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
                        c2 = chunk << fx.Int32(1)
                        rcp2 = fx.Float32(rocdl.rcp(T.f32, c2.to(fx.Float32).ir_value()))
                        k0 = (rhs_pos.to(fx.Float32) * rcp2).to(fx.Int32)
                        k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(fx.Int32(RLUT_SLOTS), k0)
                        k0 = ((k0 < fx.Int32(RLUT_SLOTS)) & (rhs_pos >= (k0 + fx.Int32(1)) * c2)).select(k0 + fx.Int32(1), k0)
                        k0 = ((k0 > fx.Int32(0)) & (rhs_pos < k0 * c2)).select(k0 - fx.Int32(1), k0)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), k0)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + k0 * chunk)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk)
                    elif pack >= fx.Int32(0x40000000):
                        # Register-only 3/4-way closed-form water-fill (ZERO inner LDS loops!).
                        o0 = pack & fx.Int32(0x7F)
                        o1 = (pack >> fx.Int32(7)) & fx.Int32(0x7F)
                        o2 = (pack >> fx.Int32(14)) & fx.Int32(0x7F)
                        is4 = (pack & fx.Int32(1 << 28)) != fx.Int32(0)
                        o3 = (pack >> fx.Int32(21)) & fx.Int32(0x7F)
                        l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4)))
                        l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4)))
                        l2 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o2) * fx.Int64(4)))
                        l3 = fx.Int32(0x7FFFFFFF)
                        if is4:
                            l3 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o3) * fx.Int64(4)))
                        if rnd > fx.Int32(0):
                            pk = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                            l0 = l0 - (pk & fx.Int32(0xFF)) * chunk
                            l1 = l1 - ((pk >> fx.Int32(8)) & fx.Int32(0xFF)) * chunk
                            l2 = l2 - ((pk >> fx.Int32(16)) & fx.Int32(0xFF)) * chunk
                            if is4:
                                l3 = l3 - ((pk >> fx.Int32(24)) & fx.Int32(0xFF)) * chunk
                        tot_w = fx.Int32(RLUT_SLOTS) * chunk
                        sum_ld = l0 + l1 + l2 + is4.select(l3, fx.Int32(0))
                        rc_inv = is4.select(fx.Float32(0.25), fx.Float32(1.0 / 3.0))
                        lvl = ((sum_ld + tot_w).to(fx.Float32) * rc_inv).to(fx.Int32)
                        a0 = l0 < lvl
                        a1 = l1 < lvl
                        a2 = l2 < lvl
                        a3 = is4 & (l3 < lvl)
                        act_n = (
                            a0.select(fx.Int32(1), fx.Int32(0))
                            + a1.select(fx.Int32(1), fx.Int32(0))
                            + a2.select(fx.Int32(1), fx.Int32(0))
                            + a3.select(fx.Int32(1), fx.Int32(0))
                        )
                        if act_n > fx.Int32(0):
                            act_s = (
                                a0.select(l0, fx.Int32(0))
                                + a1.select(l1, fx.Int32(0))
                                + a2.select(l2, fx.Int32(0))
                                + a3.select(l3, fx.Int32(0))
                            )
                            rcp_an = fx.Float32(rocdl.rcp(T.f32, act_n.to(fx.Float32).ir_value()))
                            lvl = ((act_s + tot_w).to(fx.Float32) * rcp_an).to(fx.Int32)
                        rcp_c = fx.Float32(rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value()))
                        d0 = ((lvl - l0) > fx.Int32(0)).select(lvl - l0, fx.Int32(0))
                        k0 = (d0.to(fx.Float32) * rcp_c).to(fx.Int32)
                        k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(fx.Int32(RLUT_SLOTS), k0)
                        d1 = ((lvl - l1) > fx.Int32(0)).select(lvl - l1, fx.Int32(0))
                        k1 = (d1.to(fx.Float32) * rcp_c).to(fx.Int32)
                        c1 = fx.Int32(RLUT_SLOTS) - k0
                        k1 = (k1 > c1).select(c1, k1)
                        d2 = ((lvl - l2) > fx.Int32(0)).select(lvl - l2, fx.Int32(0))
                        k2 = (d2.to(fx.Float32) * rcp_c).to(fx.Int32)
                        c2 = c1 - k1
                        k2 = (k2 > c2).select(c2, k2)
                        k3 = fx.Int32(0)
                        if is4:
                            d3 = ((lvl - l3) > fx.Int32(0)).select(lvl - l3, fx.Int32(0))
                            k3 = (d3.to(fx.Float32) * rcp_c).to(fx.Int32)
                            c3 = c2 - k2
                            k3 = (k3 > c3).select(c3, k3)
                        l0 = l0 + k0 * chunk
                        l1 = l1 + k1 * chunk
                        l2 = l2 + k2 * chunk
                        if is4:
                            l3 = l3 + k3 * chunk
                        rem = fx.Int32(RLUT_SLOTS) - (k0 + k1 + k2 + k3)
                        for _s in range(fx.Int32(0), rem, fx.Int32(1)):
                            b_id = fx.Int32(0)
                            b_ld = l0
                            w1 = l1 < b_ld
                            b_id = w1.select(fx.Int32(1), b_id)
                            b_ld = w1.select(l1, b_ld)
                            w2 = l2 < b_ld
                            b_id = w2.select(fx.Int32(2), b_id)
                            b_ld = w2.select(l2, b_ld)
                            w3 = is4 & (l3 < b_ld)
                            b_id = w3.select(fx.Int32(3), b_id)
                            k0 = (b_id == fx.Int32(0)).select(k0 + fx.Int32(1), k0)
                            l0 = (b_id == fx.Int32(0)).select(l0 + chunk, l0)
                            k1 = (b_id == fx.Int32(1)).select(k1 + fx.Int32(1), k1)
                            l1 = (b_id == fx.Int32(1)).select(l1 + chunk, l1)
                            k2 = (b_id == fx.Int32(2)).select(k2 + fx.Int32(1), k2)
                            l2 = (b_id == fx.Int32(2)).select(l2 + chunk, l2)
                            k3 = (b_id == fx.Int32(3)).select(k3 + fx.Int32(1), k3)
                            l3 = (b_id == fx.Int32(3)).select(l3 + chunk, l3)
                        pk_out = k0 | (k1 << fx.Int32(8)) | (k2 << fx.Int32(16)) | (k3 << fx.Int32(24))
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), pk_out)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o2) * fx.Int64(4), l2)
                        if is4:
                            comm_ops.store_i32_lds(lds_base + fx.Int64(o3) * fx.Int64(4), l3)
                    else:
                        # rc >= 5 O(uniq_rc) active-set closed-form water-fill:
                        # ZERO divisions, ZERO global RW, stores per-replica counts k[r] in o_mlut[m*max_rep+r]!
                        rc = fx.Int32(0) - pack
                        base_l2p = o_l2p + m * rs_max_rep
                        base_mk = o_mlut + m * rs_max_rep
                        if rnd > fx.Int32(0):
                            for r in range(fx.Int32(0), rc, fx.Int32(1)):
                                old_kr = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_mk + r) * fx.Int64(4)))
                                if old_kr > fx.Int32(0):
                                    ent_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                    own_r = ent_r >> fx.Int32(16)
                                    old_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                    comm_ops.store_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4), old_ld - old_kr * chunk)
                        tot_w = fx.Int32(RLUT_SLOTS) * chunk
                        # 2-pass active-set water-level T (exact even when heavily overloaded ranks clamp to k=0).
                        sum_ld = fx.Int32(0)
                        for r in range(fx.Int32(0), rc, fx.Int32(1)):
                            ent_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                            own_r = ent_r >> fx.Int32(16)
                            sum_ld = sum_ld + fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                        rcp_rc = fx.Float32(rocdl.rcp(T.f32, rc.to(fx.Float32).ir_value()))
                        lvl = ((sum_ld + tot_w).to(fx.Float32) * rcp_rc).to(fx.Int32)
                        for _it in range(fx.Int32(0), fx.Int32(1), fx.Int32(1)):
                            act_s = fx.Int32(0)
                            act_n = fx.Int32(0)
                            for r in range(fx.Int32(0), rc, fx.Int32(1)):
                                ent_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                own_r = ent_r >> fx.Int32(16)
                                ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                act = ld_r < lvl
                                act_s = act_s + act.select(ld_r, fx.Int32(0))
                                act_n = act_n + act.select(fx.Int32(1), fx.Int32(0))
                            if act_n > fx.Int32(0):
                                rcp_an = fx.Float32(rocdl.rcp(T.f32, act_n.to(fx.Float32).ir_value()))
                                lvl = ((act_s + tot_w).to(fx.Float32) * rcp_an).to(fx.Int32)
                        # Assign initial integer k[r] = floor(max(0, lvl - L[r]) / chunk) via single rcp(chunk).
                        rcp_c = fx.Float32(rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value()))
                        used = fx.Int32(0)
                        for r in range(fx.Int32(0), rc, fx.Int32(1)):
                            ent_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                            own_r = ent_r >> fx.Int32(16)
                            ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                            diff = lvl - ld_r
                            diff_p = (diff > fx.Int32(0)).select(diff, fx.Int32(0))
                            kr = (diff_p.to(fx.Float32) * rcp_c).to(fx.Int32)
                            rem_cap = fx.Int32(RLUT_SLOTS) - used
                            kr = (kr > rem_cap).select(rem_cap, kr)
                            comm_ops.store_i32_lds(lds_base + fx.Int64(base_mk + r) * fx.Int64(4), kr)
                            if kr > fx.Int32(0):
                                comm_ops.store_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4), ld_r + kr * chunk)
                                used = used + kr
                        # Distribute tiny residual (typically 0..2 slots) to min-load replicas.
                        rem_slots = fx.Int32(RLUT_SLOTS) - used
                        for _s in range(fx.Int32(0), rem_slots, fx.Int32(1)):
                            best_r = fx.Int32(0)
                            ent0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                            best_own = ent0 >> fx.Int32(16)
                            best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                            for r in range(fx.Int32(1), rc, fx.Int32(1)):
                                ent_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                                own_r = ent_r >> fx.Int32(16)
                                ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                better = ld_r < best_ld
                                best_r = better.select(r, best_r)
                                best_own = better.select(own_r, best_own)
                                best_ld = better.select(ld_r, best_ld)
                            kr_b = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_mk + best_r) * fx.Int64(4)))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(base_mk + best_r) * fx.Int64(4), kr_b + fx.Int32(1))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + chunk)
        fx.barrier()

        # 3. Coalesced 256-thread parallel flush: updated EMA + ALL M*16 multi-replica LUT entries!
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            buf[rs_ema_off + e] = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
        total_mlut = n_multi * fx.Int32(RLUT_SLOTS)
        for idx in range(tid, total_mlut, fx.Int32(pb)):
            m = idx >> fx.Int32(4)
            s = idx & fx.Int32(RLUT_SLOTS - 1)
            e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4)))
            pack = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4)))
            if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                b_l2p = o_l2p + m * rs_max_rep
                p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p) * fx.Int64(4)))
                p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p + fx.Int32(1)) * fx.Int64(4)))
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = (s < k0).select(p0, p1)
            elif pack >= fx.Int32(0x40000000):
                pk = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                k0 = pk & fx.Int32(0xFF)
                k01 = k0 + ((pk >> fx.Int32(8)) & fx.Int32(0xFF))
                k012 = k01 + ((pk >> fx.Int32(16)) & fx.Int32(0xFF))
                r_sel = (s < k0).select(
                    fx.Int32(0),
                    (s < k01).select(fx.Int32(1), (s < k012).select(fx.Int32(2), fx.Int32(3))),
                )
                ent = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep + r_sel) * fx.Int64(4))
                )
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = ent & fx.Int32(0xFFFF)
            else:
                rc = fx.Int32(0) - pack
                base_l2p = o_l2p + m * rs_max_rep
                base_mk = o_mlut + m * rs_max_rep
                acc = fx.Int32(0)
                picked_r = rc - fx.Int32(1)
                found = fx.Int32(0)
                for r in range(fx.Int32(0), rc, fx.Int32(1)):
                    kr = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_mk + r) * fx.Int64(4)))
                    acc = acc + kr
                    hit = (found == fx.Int32(0)) & (s < acc)
                    picked_r = hit.select(r, picked_r)
                    found = hit.select(fx.Int32(1), found)
                ent = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + picked_r) * fx.Int64(4)))
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = ent & fx.Int32(0xFFFF)

    return step_sum


# --- Decode solver (m-indexed, rc>=3 zero-div + LDS k0, runtime cd_rounds/ema_shift/sbm) ---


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
    n_multi,
    cd_rounds,
    ema_shift,
    sbm_q4,
    flags,
    o_phys,
    o_ema,
    o_old,
    o_rc_own,
    o_multi,
    o_pack,
    o_aux,
    o_k0,
    o_l2p,
    o_mlut,
    npes: int,
    epr: int,
    num_slots: int,
    pb: int,
):
    """Decode (weight-load-bound) fast custom LPLB solver (4 barriers total):
    - Single global read pass in Step 1 with zero-div pre-pack for ALL rc >= 2.
    - Pure-LDS Step 2 (zero global reads, zero divisions), runtime ``sbm_q4`` & ``>4x`` regime reset.
    - Pure-LDS Step 3 for ALL rc >= 2 (strict no-split: rc>=3 stores chosen ``(own<<16)|pid`` in ``o_k0[m]``!).
    - Coalesced 256-thread parallel flush of ALL M*16 LUT entries."""
    _ = o_mlut
    TOTAL_PHY = int(npes * epr)
    RLUT_SLOTS = int(num_slots)
    ema_w = (fx.Int32(1) << ema_shift) - fx.Int32(1)
    safe_sh = (ema_shift > fx.Int32(0)).select(ema_shift - fx.Int32(1), fx.Int32(0))
    ema_half = (ema_shift > fx.Int32(0)).select(fx.Int32(1) << safe_sh, fx.Int32(0))
    allow_reset = (flags & fx.Int32(1)) != fx.Int32(0)

    # 1a. Single-replica experts: cache owner directly in o_rc_own[e] (>=0 means rc==1, -1 means rc>1).
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        if rc == fx.Int32(1):
            old_e = buf[rs_ema_off + e]
            if old_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4), old_e)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4), old_e)
            p0 = buf[rs_l2p_off + e * rs_max_rep]
            cnt_e = fx.Int32(0)
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + p0) * fx.Int64(4))
                )
            if cnt_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_rc_own + e) * fx.Int64(4),
                (p0 >= fx.Int32(0)).select(p0 // fx.Int32(epr), fx.Int32(-2)),
            )
        else:
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_rc_own + e) * fx.Int64(4), fx.Int32(-1))

    # 1b. Multi-replica experts packed directly by m (zero-div pre-pack for ALL rc >= 2).
    for m in range(tid, n_multi, fx.Int32(pb)):
        m = fx.Int32(m)
        e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4)))
        rc = buf[rs_rcnt_off + e]
        old_e = buf[rs_ema_off + e]
        b_l2p = rs_l2p_off + e * rs_max_rep
        if old_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4), old_e)
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4), old_e)
        cnt_e = fx.Int32(0)
        if rc == fx.Int32(2):
            p0 = buf[b_l2p]
            p1 = buf[b_l2p + fx.Int32(1)]
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + p0) * fx.Int64(4))
                )
            if (p1 >= fx.Int32(0)) & (p1 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + p1) * fx.Int64(4))
                )
            pack = (p0 // fx.Int32(epr)) | ((p1 // fx.Int32(epr)) << fx.Int32(16))
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4), pack)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep) * fx.Int64(4), p0)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_l2p + m * rs_max_rep + fx.Int32(1)) * fx.Int64(4), p1)
        else:
            for r in range(fx.Int32(0), rc, fx.Int32(1)):
                pid = buf[b_l2p + r]
                valid = (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY))
                own = valid.select(pid // fx.Int32(epr), fx.Int32(-1))
                entry = valid.select((own << fx.Int32(16)) | (pid & fx.Int32(0xFFFF)), fx.Int32(-1))
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_l2p + m * rs_max_rep + r) * fx.Int64(4), entry
                )
                if valid:
                    cnt_e = cnt_e + fx.Int32(
                        comm_ops.load_i32_lds(lds_base + fx.Int64(o_phys + pid) * fx.Int64(4))
                    )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4), fx.Int32(0) - rc)
        if cnt_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))
    old_ema_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4)))

    if step_sum > fx.Int32(0):
        cur_sum_q4 = step_sum * fx.Int32(16)
        regime_shift = (
            (ema_shift == fx.Int32(0))
            | (old_ema_sum == fx.Int32(0))
            | (
                allow_reset
                & (
                    (cur_sum_q4 * fx.Int32(4) < old_ema_sum)
                    | (cur_sum_q4 > old_ema_sum * fx.Int32(4))
                )
            )
        )

        # 2a. Single-replica EMA + weight-load baseline (pure LDS).
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            own = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc_own + e) * fx.Int64(4)))
            if own != fx.Int32(-1):
                acc_e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
                old_ema = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4)))
                cur_s = acc_e * fx.Int32(16)
                new_ema = regime_shift.select(
                    cur_s,
                    (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
                )
                buf[rs_ema_off + e] = new_ema
                if (new_ema > fx.Int32(0)) & (own >= fx.Int32(0)):
                    comm_ops.atomic_add_lds(
                        lds_base + fx.Int64(own) * fx.Int64(4), sbm_q4 + new_ema
                    )

        # 2b. Multi-replica EMA + m-indexed cost1 stored in o_aux[m].
        for m in range(tid, n_multi, fx.Int32(pb)):
            m = fx.Int32(m)
            e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4)))
            acc_e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4)))
            old_ema = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4)))
            cur_s = acc_e * fx.Int32(16)
            new_ema = regime_shift.select(
                cur_s,
                (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
            )
            buf[rs_ema_off + e] = new_ema
            cost1 = (new_ema > fx.Int32(0)).select(sbm_q4 + new_ema, fx.Int32(1))
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), cost1)
        fx.barrier()

        # 3. Pure-LDS, zero-division strict no-split consolidation over ALL M multi-replica experts!
        if tid == fx.Int32(0):
            total_rounds = fx.Int32(1) + cd_rounds
            for rnd in range(fx.Int32(0), total_rounds, fx.Int32(1)):
                for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                    pack = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4)))
                    cost1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4)))
                    if pack >= fx.Int32(0):
                        o0 = pack & fx.Int32(0xFFFF)
                        o1 = pack >> fx.Int32(16)
                        l0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4)))
                        l1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4)))
                        if rnd > fx.Int32(0):
                            old_k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                            was0 = old_k0 > fx.Int32(0)
                            l0 = l0 - was0.select(cost1, fx.Int32(0))
                            l1 = l1 - was0.select(fx.Int32(0), cost1)
                        pick0 = l0 <= l1
                        k0 = pick0.select(fx.Int32(RLUT_SLOTS), fx.Int32(0))
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), k0)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o0) * fx.Int64(4), l0 + pick0.select(cost1, fx.Int32(0)))
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o1) * fx.Int64(4), l1 + pick0.select(fx.Int32(0), cost1))
                    else:
                        # rc >= 3 strict no-split: ZERO divisions, ZERO global RW!
                        # Chosen single replica (own<<16)|pid is cached directly in o_k0[m].
                        rc = fx.Int32(0) - pack
                        base_l2p = o_l2p + m * rs_max_rep
                        if rnd > fx.Int32(0):
                            old_ent = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                            old_own = old_ent >> fx.Int32(16)
                            old_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4)))
                            comm_ops.store_i32_lds(lds_base + fx.Int64(old_own) * fx.Int64(4), old_ld - cost1)
                        best_ent = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p) * fx.Int64(4)))
                        best_own = best_ent >> fx.Int32(16)
                        best_ld = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4)))
                        for r in range(fx.Int32(1), rc, fx.Int32(1)):
                            ent_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(base_l2p + r) * fx.Int64(4)))
                            if ent_r >= fx.Int32(0):
                                own_r = ent_r >> fx.Int32(16)
                                ld_r = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(own_r) * fx.Int64(4)))
                                better = ld_r < best_ld
                                best_ent = better.select(ent_r, best_ent)
                                best_own = better.select(own_r, best_own)
                                best_ld = better.select(ld_r, best_ld)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), best_ent)
                        comm_ops.store_i32_lds(lds_base + fx.Int64(best_own) * fx.Int64(4), best_ld + cost1)
        fx.barrier()

        # 4. Coalesced 256-thread parallel flush of ALL M*16 multi-replica LUT entries!
        total_mlut = n_multi * fx.Int32(RLUT_SLOTS)
        for idx in range(tid, total_mlut, fx.Int32(pb)):
            m = idx >> fx.Int32(4)
            s = idx & fx.Int32(RLUT_SLOTS - 1)
            e = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4)))
            pack = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4)))
            if pack >= fx.Int32(0):
                k0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                b_l2p = o_l2p + m * rs_max_rep
                p0 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p) * fx.Int64(4)))
                p1 = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(b_l2p + fx.Int32(1)) * fx.Int64(4)))
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = (s < k0).select(p0, p1)
            else:
                ent = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)))
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = ent & fx.Int32(0xFFFF)

    return step_sum


def _emit_device_entry(
    *,
    mode_override: int,  # -1 = runtime from state[8], 0 = forced prefill, 1 = forced decode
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
):
    """Unified traced prologue: reads runtime policy from ``state[8..13]``, gates by
    ``update_mask``, loads ``phys_cnt`` + ``multi_list`` into LDS, and dispatches to
    Prefill or Decode solver with zero recompilation."""
    TOTAL_PHY = int(npes * epr)
    PHYS_STRIDE = int(phys_cnt_stride)

    buf = ptr_buf_tensor(arg_state, fx.Int32)
    algo = fx.Int32(mode_override) if const_expr(mode_override >= 0) else buf[fx.Int32(8)]
    umask = buf[fx.Int32(9)]
    step_cnt = buf[fx.Int32(7)]

    is_active = algo != fx.Int32(LPLB_ALGO_OFF)
    do_update = is_active & ((step_cnt & umask) == fx.Int32(0))
    if not do_update:
        if is_active & (tid == fx.Int32(0)):
            buf[fx.Int32(7)] = step_cnt + fx.Int32(1)
    if do_update:
        rs_e_log = buf[fx.Int32(0)]
        rs_max_rep = buf[fx.Int32(1)]
        rs_lut_off = buf[fx.Int32(2)]
        rs_l2p_off = buf[fx.Int32(3)]
        rs_rcnt_off = buf[fx.Int32(4)]
        rs_ema_off = buf[fx.Int32(5)]
        n_multi = buf[fx.Int32(6)]
        cd_rounds = buf[fx.Int32(10)]
        ema_shift = buf[fx.Int32(11)]
        sbm_q4 = buf[fx.Int32(12)]
        flags = buf[fx.Int32(13)]
        rs_multi_off = rs_ema_off + rs_e_log

        # Compact LDS layout sized by n_multi (only ~10 KB even for max_rep=10!).
        o_phys = fx.Int32(npes + 3)
        o_ema = o_phys + fx.Int32(TOTAL_PHY)
        o_old = o_ema + rs_e_log
        o_rc_own = o_old + rs_e_log
        o_multi = o_rc_own + rs_e_log
        o_pack = o_multi + n_multi
        o_aux = o_pack + n_multi
        o_k0 = o_aux + n_multi
        o_l2p = o_k0 + n_multi
        o_mlut = o_l2p + n_multi * rs_max_rep

        if tid < fx.Int32(npes + 3):
            comm_ops.store_i32_lds(lds_base + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
        for m in range(tid, n_multi, fx.Int32(pb)):
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_multi + m) * fx.Int64(4),
                buf[rs_multi_off + m],
            )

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

        if const_expr(mode_override == LPLB_ALGO_DECODE):
            _TRACED_DECODE_SOLVE(
                tid=tid, lds_base=lds_base, buf=buf,
                rs_e_log=rs_e_log, rs_max_rep=rs_max_rep, rs_lut_off=rs_lut_off,
                rs_l2p_off=rs_l2p_off, rs_rcnt_off=rs_rcnt_off, rs_ema_off=rs_ema_off,
                n_multi=n_multi, cd_rounds=cd_rounds, ema_shift=ema_shift,
                sbm_q4=sbm_q4, flags=flags,
                o_phys=o_phys, o_ema=o_ema, o_old=o_old, o_rc_own=o_rc_own,
                o_multi=o_multi, o_pack=o_pack, o_aux=o_aux, o_k0=o_k0,
                o_l2p=o_l2p, o_mlut=o_mlut,
                npes=npes, epr=epr, num_slots=num_slots, pb=pb,
            )
        elif const_expr(mode_override == LPLB_ALGO_PREFILL):
            _TRACED_PREFILL_SOLVE(
                tid=tid, lds_base=lds_base, buf=buf,
                rs_e_log=rs_e_log, rs_max_rep=rs_max_rep, rs_lut_off=rs_lut_off,
                rs_l2p_off=rs_l2p_off, rs_rcnt_off=rs_rcnt_off, rs_ema_off=rs_ema_off,
                n_multi=n_multi, cd_rounds=cd_rounds, ema_shift=ema_shift,
                o_phys=o_phys, o_ema=o_ema, o_old=o_old, o_rc_own=o_rc_own,
                o_multi=o_multi, o_pack=o_pack, o_aux=o_aux, o_k0=o_k0,
                o_l2p=o_l2p, o_mlut=o_mlut,
                npes=npes, epr=epr, num_slots=num_slots, pb=pb,
            )
        else:
            if algo == fx.Int32(LPLB_ALGO_DECODE):
                _TRACED_DECODE_SOLVE(
                    tid=tid, lds_base=lds_base, buf=buf,
                    rs_e_log=rs_e_log, rs_max_rep=rs_max_rep, rs_lut_off=rs_lut_off,
                    rs_l2p_off=rs_l2p_off, rs_rcnt_off=rs_rcnt_off, rs_ema_off=rs_ema_off,
                    n_multi=n_multi, cd_rounds=cd_rounds, ema_shift=ema_shift,
                    sbm_q4=sbm_q4, flags=flags,
                    o_phys=o_phys, o_ema=o_ema, o_old=o_old, o_rc_own=o_rc_own,
                    o_multi=o_multi, o_pack=o_pack, o_aux=o_aux, o_k0=o_k0,
                    o_l2p=o_l2p, o_mlut=o_mlut,
                    npes=npes, epr=epr, num_slots=num_slots, pb=pb,
                )
            else:
                _TRACED_PREFILL_SOLVE(
                    tid=tid, lds_base=lds_base, buf=buf,
                    rs_e_log=rs_e_log, rs_max_rep=rs_max_rep, rs_lut_off=rs_lut_off,
                    rs_l2p_off=rs_l2p_off, rs_rcnt_off=rs_rcnt_off, rs_ema_off=rs_ema_off,
                    n_multi=n_multi, cd_rounds=cd_rounds, ema_shift=ema_shift,
                    o_phys=o_phys, o_ema=o_ema, o_old=o_old, o_rc_own=o_rc_own,
                    o_multi=o_multi, o_pack=o_pack, o_aux=o_aux, o_k0=o_k0,
                    o_l2p=o_l2p, o_mlut=o_mlut,
                    npes=npes, epr=epr, num_slots=num_slots, pb=pb,
                )

        if tid == fx.Int32(0):
            buf[fx.Int32(7)] = step_cnt + fx.Int32(1)


def _init_traced_devices():
    global _TRACED_PREFILL_SOLVE, _TRACED_DECODE_SOLVE, _TRACED_DEVICE_ENTRY
    _ensure_flydsl_globals()
    if _TRACED_DEVICE_ENTRY is None:
        _TRACED_PREFILL_SOLVE = comm_ops.traced(_emit_prefill_solve)
        _TRACED_DECODE_SOLVE = comm_ops.traced(_emit_decode_solve)
        _TRACED_DEVICE_ENTRY = comm_ops.traced(_emit_device_entry)


def fast_eplb_update_device(
    tid,
    lds_base,
    arg_state,
    *,
    npes: int,
    epr: int,
    arg_phys_cnt=None,
    arg_p2p_phys=None,
    arg_expected=None,
    phys_cnt_stride: int = 0,
    num_slots: int = ROUTE_LUT_SLOTS,
    pb: int = 256,
):
    """Unified inline FlyDSL device function reading all policy parameters at runtime
    from ``route_state[8..13]`` (Prefill / Decode / Off, update cadence, CD rounds, EMA)."""
    _init_traced_devices()
    _TRACED_DEVICE_ENTRY(
        mode_override=-1,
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
        pb=pb,
    )


def fast_eplb_prefill_update_device(
    tid,
    lds_base,
    arg_state,
    *,
    npes: int,
    epr: int,
    arg_phys_cnt=None,
    arg_p2p_phys=None,
    arg_expected=None,
    phys_cnt_stride: int = 0,
    num_slots: int = ROUTE_LUT_SLOTS,
    pb: int = 256,
    update_mask: int | None = None,
):
    """Inline FlyDSL device function specialized for Prefill water-filling."""
    _ = update_mask
    _init_traced_devices()
    _TRACED_DEVICE_ENTRY(
        mode_override=LPLB_ALGO_PREFILL,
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
        pb=pb,
    )


def fast_eplb_decode_update_device(
    tid,
    lds_base,
    arg_state,
    *,
    npes: int,
    epr: int,
    arg_phys_cnt=None,
    arg_p2p_phys=None,
    arg_expected=None,
    phys_cnt_stride: int = 0,
    num_slots: int = ROUTE_LUT_SLOTS,
    sbm: int | None = None,
    pb: int = 256,
    update_mask: int | None = None,
):
    """Inline FlyDSL device function specialized for Decode strict no-split consolidation."""
    _ = (sbm, update_mask)
    _init_traced_devices()
    _TRACED_DEVICE_ENTRY(
        mode_override=LPLB_ALGO_DECODE,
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
        pb=pb,
    )


# ---------------------------------------------------------------------------
# Thin standalone @flyc.kernel wrappers (single compiled kernel per topology!)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def compile_route_state_update(
    *,
    npes: int,
    epr: int,
    phys_cnt_stride: int,
    num_slots: int = ROUTE_LUT_SLOTS,
    mode: str = "runtime",
    sbm: int = 64,
    update_mask: int = 3,
):
    """Compile the single-CTA ``MegaMoeOp`` LPLB solver kernel.

    When ``mode="runtime"`` (default), one compiled kernel serves all runtime policies
    stored in ``route_state[8..13]`` (Prefill / Decode / Off, update cadence, CD rounds,
    EMA smoothing, weight-load cost) with zero recompilation.
    """
    _ = (sbm, update_mask)
    if mode not in ("runtime", "prefill", "decode"):
        raise ValueError(f"mode must be 'runtime', 'prefill', or 'decode', got {mode!r}")
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    PB = 256
    MAX_LDS_INTS = 12288  # 48 KB LDS ceiling (handles up to E_log=512, max_rep=16, M=128)

    @_fx.struct
    class RouteUpdateLds:
        mem: _fx.Array[_fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"mega_moe_lplb_{mode}_w{npes}_e{epr}_ps{int(phys_cnt_stride)}_s{int(num_slots)}_v15",
        known_block_size=[PB, 1, 1],
    )
    def _route_update(arg_state: _fx.Int64, arg_p2p_phys: _fx.Int64, arg_expected: _fx.Int64):
        lds_ = _fx.SharedAllocator().allocate(RouteUpdateLds).peek()
        lds_base = _fx.Int64(_fx.ptrtoint(lds_.mem.ptr))
        tid = _fx.thread_idx.x
        if mode == "runtime":
            fast_eplb_update_device(
                tid, lds_base, arg_state,
                npes=npes, epr=epr,
                arg_p2p_phys=arg_p2p_phys, arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride, num_slots=num_slots, pb=PB,
            )
        elif mode == "decode":
            fast_eplb_decode_update_device(
                tid, lds_base, arg_state,
                npes=npes, epr=epr,
                arg_p2p_phys=arg_p2p_phys, arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride, num_slots=num_slots, pb=PB,
            )
        else:
            fast_eplb_prefill_update_device(
                tid, lds_base, arg_state,
                npes=npes, epr=epr,
                arg_p2p_phys=arg_p2p_phys, arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride, num_slots=num_slots, pb=PB,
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


@functools.lru_cache(maxsize=None)
def compile_fast_eplb_kernel(
    *,
    npes: int,
    epr: int,
    num_slots: int = ROUTE_LUT_SLOTS,
    mode: str = "runtime",
    sbm: int = 64,
    update_mask: int = 0,
):
    """Compile a standalone single-CTA FlyDSL LPLB solver consuming a flat global
    ``phys_cnt[npes * epr]`` int32 tensor (policy read at runtime from ``state[8..13]``)."""
    _ = (sbm, update_mask)
    if mode not in ("runtime", "prefill", "decode"):
        raise ValueError(f"mode must be 'runtime', 'prefill', or 'decode', got {mode!r}")
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    PB = 256
    MAX_LDS_INTS = 12288

    @_fx.struct
    class FastEplbLds:
        mem: _fx.Array[_fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"fast_eplb_{mode}_w{npes}_e{epr}_s{int(num_slots)}_v15",
        known_block_size=[PB, 1, 1],
    )
    def _fast_eplb(arg_state: _fx.Int64, arg_phys_cnt: _fx.Int64):
        lds_ = _fx.SharedAllocator().allocate(FastEplbLds).peek()
        lds_base = _fx.Int64(_fx.ptrtoint(lds_.mem.ptr))
        tid = _fx.thread_idx.x
        if mode == "runtime":
            fast_eplb_update_device(
                tid, lds_base, arg_state,
                npes=npes, epr=epr, arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots, pb=PB,
            )
        elif mode == "decode":
            fast_eplb_decode_update_device(
                tid, lds_base, arg_state,
                npes=npes, epr=epr, arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots, pb=PB,
            )
        else:
            fast_eplb_prefill_update_device(
                tid, lds_base, arg_state,
                npes=npes, epr=epr, arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots, pb=PB,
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
    mode: str | None = None,
    sbm: int | None = None,
    update_every: int | None = None,
    cd_rounds: int | None = None,
    ema_shift: int | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Run one standalone Mori Fast Custom LPLB update step on GPU (CUDA Graph safe).

    Reads all policy parameters directly from ``state[8..13]``. If any optional policy
    keyword (``mode``, ``sbm``, ``update_every``, ``cd_rounds``, ``ema_shift``) is passed,
    updates ``state[8..13]`` in-place before launching the single cached kernel.
    """
    if phys_cnt.dtype != torch.int32 or not phys_cnt.is_contiguous() or phys_cnt.numel() != npes * epr:
        raise ValueError(f"phys_cnt must be contiguous int32[{npes * epr}]")
    import flydsl.expr as _fx

    from ._vendor.tensor_shim import _run_compiled

    if any(v is not None for v in (mode, sbm, update_every, cd_rounds, ema_shift)):
        set_lplb_policy(
            state,
            algo=mode,
            update_every=update_every,
            cd_rounds=cd_rounds,
            ema_shift=ema_shift,
            sbm=sbm,
        )
    key = ("step", int(npes), int(epr))
    exe = _FAST_EPLB_CACHE.get(key)
    if exe is None:
        exe = compile_fast_eplb_kernel(
            npes=npes, epr=epr, num_slots=ROUTE_LUT_SLOTS, mode="runtime"
        )
        _FAST_EPLB_CACHE[key] = exe
    st = torch.cuda.current_stream(state.device) if stream is None else stream
    _run_compiled(
        exe,
        _fx.Int64(state.data_ptr()),
        _fx.Int64(phys_cnt.data_ptr()),
        _fx.Stream(st.cuda_stream),
    )
    return state


@functools.lru_cache(maxsize=None)
def compile_fast_eplb_route_kernel(num_slots: int = ROUTE_LUT_SLOTS):
    """Thin ``@flyc.kernel`` wrapper around :func:`fast_eplb_resolve_id` for standalone LUT routing."""
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    from ._vendor.tensor_shim import ptr_buf_tensor as _pbt

    PB = 256

    @flyc.kernel(name=f"fast_eplb_route_s{int(num_slots)}_v2", known_block_size=[PB, 1, 1])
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
    rank: int,
    out: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Standalone GPU LUT lookup mapping ``logical_ids[T, K]`` -> ``physical_ids[T, K]``."""
    import flydsl.expr as _fx

    from ._vendor.tensor_shim import _run_compiled

    if logical_ids.ndim != 2 or logical_ids.dtype != torch.int32 or not logical_ids.is_contiguous():
        raise ValueError("logical_ids must be a contiguous 2D int32 tensor [T, K]")
    tokens, topk = int(logical_ids.shape[0]), int(logical_ids.shape[1])
    if out is None:
        out = torch.empty_like(logical_ids)
    n_total = tokens * topk
    if n_total == 0:
        return out
    key = ("route", ROUTE_LUT_SLOTS)
    exe = _FAST_EPLB_CACHE.get(key)
    if exe is None:
        exe = compile_fast_eplb_route_kernel(num_slots=ROUTE_LUT_SLOTS)
        _FAST_EPLB_CACHE[key] = exe
    st = torch.cuda.current_stream(logical_ids.device) if stream is None else stream
    grid_x = (n_total + 255) // 256
    _run_compiled(
        exe,
        _fx.Int64(logical_ids.data_ptr()),
        _fx.Int64(out.data_ptr()),
        _fx.Int64(state.data_ptr()),
        _fx.Int32(n_total),
        _fx.Int32(topk),
        _fx.Int32(int(rank)),
        _fx.Int32(grid_x),
        _fx.Stream(st.cuda_stream),
    )
    return out
