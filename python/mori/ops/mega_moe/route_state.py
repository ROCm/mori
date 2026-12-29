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

``v17`` hardware-roofline solver (``gfx950`` Wave0 VGPR-resident engine):
- Holds ``rank_load[0..npes-1]`` permanently in Wave 0 VGPRs (1 lane per rank -> ZERO LDS
  reads/writes and ZERO ``lgkmcnt`` stalls on ``rank_load`` inside the solver loop).
- Deduplicates replicas by owner rank in parallel Step 1b.
- Uses minimal ``v_readlane_b32`` (2 reads for ``uniq_rc==2``, 3-4 for ``uniq_rc==3/4``,
  single-pass 8-lane reduction for ``uniq_rc>=5``), zero inner loops for ``uniq_rc<=4``,
  and coalesced 256-thread parallel LUT flush.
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

    algo: str = "prefill"  # "prefill" | "decode" | "off"
    update_every: int = 4  # 1, 2, 4, 8, 16 (power of two)
    cd_rounds: int = 1  # 0, 1, 2, 3 (coupled coordinate descent passes)
    ema_shift: int = 2  # 0 (no EMA), 1 (1/2), 2 (1/4), 3 (1/8)
    sbm: int = 24  # Decode HBM weight-load cost ridge (MI355X FP4 calibrated)
    regime_reset: bool = (
        True  # Decode solver only: instant EMA reset on >4x batch-size jump
    )


def _parse_algo(algo: str | int) -> int:
    if isinstance(algo, int):
        if algo not in (LPLB_ALGO_PREFILL, LPLB_ALGO_DECODE, LPLB_ALGO_OFF):
            raise ValueError(f"invalid algo id {algo}")
        return algo
    key = str(algo).lower()
    if key not in _ALGO_NAME_TO_ID:
        raise ValueError(f"algo must be one of {tuple(_ALGO_NAME_TO_ID)}, got {algo!r}")
    return _ALGO_NAME_TO_ID[key]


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


def _fill_uniform_lut(
    log2phy: torch.Tensor, replica_count: torch.Tensor, num_slots: int
) -> torch.Tensor:
    """Initial equal-split ``int32[E_log, num_slots]`` LUT before any steps run."""
    device = log2phy.device
    s = torch.arange(num_slots, device=device, dtype=torch.int64).unsqueeze(0)
    rc = replica_count.to(torch.int64).clamp_min(1).unsqueeze(1)
    rep_idx = torch.div(s * rc, num_slots, rounding_mode="floor").clamp(
        max=log2phy.shape[1] - 1
    )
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
    """Allocate a static per-layer ``int32`` ``route_state`` buffer with embedded runtime policy."""
    _ = world_size
    if log2phy.ndim != 2:
        raise ValueError(
            f"log2phy must be 2D [E_log, max_rep], got {tuple(log2phy.shape)}"
        )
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
    algo_id = _validate_policy_fields(
        algo=algo,
        update_every=update_every,
        cd_rounds=cd_rounds,
        ema_shift=ema_shift,
        sbm=sbm,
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
            algo_id,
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
    buf[lut_off:l2p_off].copy_(
        _fill_uniform_lut(l2p_i32, rc_i32, num_slots).reshape(-1)
    )
    buf[l2p_off:rcnt_off].copy_(l2p_i32.reshape(-1))
    buf[rcnt_off:ema_off].copy_(rc_i32)
    if n_multi > 0:
        buf[multi_off : multi_off + n_multi].copy_(multi_idx)
    return buf


def make_route_state_from_phy2log(
    phy2log: torch.Tensor,
    num_logical_experts: int,
    *,
    world_size: int,
    max_replicas: int | None = None,
    num_slots: int = ROUTE_LUT_SLOTS,
    policy: LplbPolicy | None = None,
    algo: str | int | None = None,
    update_every: int | None = None,
    cd_rounds: int | None = None,
    ema_shift: int | None = None,
    sbm: int | None = None,
    regime_reset: bool | None = None,
) -> torch.Tensor:
    """Construct a ``route_state`` directly from a vLLM / SGLang 1D ``phy2log[E_phy]`` tensor.

    Converts ``phy2log`` (mapping each physical expert slot ``0..E_phy-1`` to its logical
    expert ID ``0..num_logical_experts-1``) into ``(log2phy, replica_count)`` and delegates
    to :func:`make_route_state`.
    """
    if phy2log.ndim != 1:
        raise ValueError(
            f"phy2log must be 1D [E_phy], got shape {tuple(phy2log.shape)}"
        )
    e_log = int(num_logical_experts)
    if e_log < 1:
        raise ValueError(f"num_logical_experts must be >= 1, got {e_log}")
    p2l_cpu = phy2log.detach().to(device="cpu", dtype=torch.int64).tolist()
    buckets: list[list[int]] = [[] for _ in range(e_log)]
    for pid, lid in enumerate(p2l_cpu):
        if lid < 0 or lid >= e_log:
            raise ValueError(f"phy2log[{pid}]={lid} out of range [0, {e_log})")
        buckets[lid].append(pid)
    counts = [len(b) for b in buckets]
    if any(c == 0 for c in counts):
        missing = [e for e, c in enumerate(counts) if c == 0][:8]
        raise ValueError(
            f"phy2log leaves logical expert(s) unmapped (0 replicas): {missing}"
        )
    max_cnt = max(counts)
    m_rep = max(4, max_cnt) if max_replicas is None else int(max_replicas)
    if m_rep < max_cnt:
        raise ValueError(
            f"max_replicas={m_rep} is smaller than max replica count {max_cnt} in phy2log"
        )
    l2p_cpu = [[-1] * m_rep for _ in range(e_log)]
    for e, b in enumerate(buckets):
        for j, pid in enumerate(b):
            l2p_cpu[e][j] = pid
    dev = phy2log.device
    log2phy = torch.tensor(l2p_cpu, dtype=torch.int32, device=dev)
    replica_count = torch.tensor(counts, dtype=torch.int32, device=dev)
    return make_route_state(
        log2phy,
        replica_count,
        world_size=world_size,
        num_slots=num_slots,
        policy=policy,
        algo=algo,
        update_every=update_every,
        cd_rounds=cd_rounds,
        ema_shift=ema_shift,
        sbm=sbm,
        regime_reset=regime_reset,
    )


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
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Hot-update runtime LPLB policy fields inside ``state[8..13]`` on GPU.

    Collective across all EP ranks: every rank must invoke this with identical
    values at the same forward call index and ordered on the forward ``stream``
    (e.g. between CUDA Graph replays on that stream) so ranks never diverge in
    routing or EPLB election. ``regime_reset`` applies to the Decode solver only.
    """
    if state.numel() < ROUTE_STATE_HDR or state.dtype != torch.int32:
        raise ValueError(
            "state must be a route_state int32 tensor from make_route_state()"
        )
    if policy is not None:
        algo = policy.algo if algo is None else algo
        update_every = policy.update_every if update_every is None else update_every
        cd_rounds = policy.cd_rounds if cd_rounds is None else cd_rounds
        ema_shift = policy.ema_shift if ema_shift is None else ema_shift
        sbm = policy.sbm if sbm is None else sbm
        regime_reset = policy.regime_reset if regime_reset is None else regime_reset

    def _apply() -> None:
        capturing = state.is_cuda and torch.cuda.is_current_stream_capturing()
        if (
            algo is not None
            and update_every is not None
            and cd_rounds is not None
            and ema_shift is not None
            and sbm is not None
            and regime_reset is not None
            and not capturing
        ):
            algo_id = _validate_policy_fields(
                algo=algo,
                update_every=update_every,
                cd_rounds=cd_rounds,
                ema_shift=ema_shift,
                sbm=sbm,
            )
            vals = torch.tensor(
                [
                    algo_id,
                    int(update_every) - 1,
                    int(cd_rounds),
                    int(ema_shift),
                    int(sbm) * 16,
                    1 if regime_reset else 0,
                ],
                dtype=torch.int32,
            )
            state[8:14].copy_(vals)
        else:
            if algo is not None:
                state[8:9].fill_(_parse_algo(algo))
            if update_every is not None:
                if update_every <= 0 or (update_every & (update_every - 1)):
                    raise ValueError(
                        f"update_every must be a power of two, got {update_every}"
                    )
                state[9:10].fill_(int(update_every) - 1)
            if cd_rounds is not None:
                if cd_rounds < 0:
                    raise ValueError(f"cd_rounds must be >= 0, got {cd_rounds}")
                state[10:11].fill_(int(cd_rounds))
            if ema_shift is not None:
                if ema_shift < 0 or ema_shift > 8:
                    raise ValueError(f"ema_shift must be in [0, 8], got {ema_shift}")
                state[11:12].fill_(int(ema_shift))
            if sbm is not None:
                if sbm < 0:
                    raise ValueError(f"sbm must be >= 0, got {sbm}")
                state[12:13].fill_(int(sbm) * 16)
            if regime_reset is not None:
                state[13:14].fill_(1 if regime_reset else 0)
        if reset_step_cnt:
            state[7:8].zero_()

    if state.is_cuda:
        st = torch.cuda.current_stream(state.device) if stream is None else stream
        with torch.cuda.stream(st):
            _apply()
    else:
        _apply()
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
    return state[lut_off : lut_off + e_log * ROUTE_LUT_SLOTS].view(
        e_log, ROUTE_LUT_SLOTS
    )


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
    migrator=None,
    layer_id: int | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Update ``log2phy``, ``replica_count``, and pre-baked ``multi_list`` in-place
    after slow-loop EPLB migration.

    Collective across all EP ranks on the forward ``stream``. If an
    ``AsyncExpertMigrator`` is active on this ``state``, pass ``migrator`` (and
    optional ``layer_id``) so any in-flight migration is drained before the
    placement table is overwritten.
    """
    if migrator is not None:
        migrator.drain(layer_id=layer_id, stream=stream)

    def _apply() -> None:
        e_log = int(state[0].item())
        max_rep = int(state[1].item())
        if tuple(log2phy.shape) != (e_log, max_rep):
            raise ValueError(
                f"expected log2phy shape {(e_log, max_rep)}, got {tuple(log2phy.shape)}"
            )
        lut_off = int(state[2].item())
        l2p_off = int(state[3].item())
        rcnt_off = int(state[4].item())
        ema_off = int(state[5].item())
        l2p_i32 = log2phy.to(device=state.device, dtype=torch.int32).contiguous()
        rc_i32 = replica_count.to(device=state.device, dtype=torch.int32).contiguous()
        state[l2p_off:rcnt_off].copy_(l2p_i32.reshape(-1))
        state[rcnt_off:ema_off].copy_(rc_i32)
        state[lut_off:l2p_off].copy_(
            _fill_uniform_lut(l2p_i32, rc_i32, ROUTE_LUT_SLOTS).reshape(-1)
        )
        multi_off = ema_off + e_log
        multi_idx = (
            torch.nonzero(rc_i32 > 1, as_tuple=False).reshape(-1).to(torch.int32)
        )
        n_multi = int(multi_idx.numel())
        state[6] = n_multi
        if n_multi > 0:
            state[multi_off : multi_off + n_multi].copy_(multi_idx)
        if reset_ema:
            state[ema_off : ema_off + e_log].zero_()

    if state.is_cuda:
        st = torch.cuda.current_stream(state.device) if stream is None else stream
        with torch.cuda.stream(st):
            _apply()
    else:
        _apply()
    return state


# ---------------------------------------------------------------------------
# FlyDSL v17 Wave0 VGPR-Resident Minimal-Readlane Hardware-Roofline Solver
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
    max_rep: int = 1,
    max_multi: int | None = None,
) -> int:
    """Number of ``int32`` LDS words required by :func:`fast_eplb_update_device`.

    Compact ``v17`` layout (independent of ``max_rep``!):
      ``[0..npes)`` rank_load | ``[npes..npes+3)`` sums | ``phys_cnt[npes*epr]`` |
      ``ema[e_log]`` | ``old_ema[e_log]`` | ``rc_own[e_log]`` |
      ``multi[M]`` | ``pack[M]`` | ``aux[M]`` | ``k0[M]`` |
      ``rep_pid[M * npes]`` | ``mk[M * npes]``.
    """
    _ = max_rep
    m_cap = (
        int(min(e_log, max(1, npes * epr - e_log)))
        if max_multi is None
        else int(max_multi)
    )
    return (
        int(npes)
        + 3
        + int(npes) * int(epr)
        + int(e_log) * 3
        + m_cap * (4 + 2 * int(npes))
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


def _wave_argmin_lane(val, npes: int):
    """Smallest-value lane index ``0..npes-1`` via ``v_readlane_b32`` (8 instructions for EP8)."""
    best_v = fx.Int32(rocdl.readlane(T.i32, val.ir_value(), fx.Int32(0).ir_value()))
    best_i = fx.Int32(0)
    for j in range(1, npes):
        vj = fx.Int32(rocdl.readlane(T.i32, val.ir_value(), fx.Int32(j).ir_value()))
        better = vj < best_v
        best_v = better.select(vj, best_v)
        best_i = better.select(fx.Int32(j), best_i)
    return best_i


def _wave_sum_i32(val, npes: int):
    """SALU sum across lanes ``0..npes-1`` via ``v_readlane_b32``."""
    acc = fx.Int32(rocdl.readlane(T.i32, val.ir_value(), fx.Int32(0).ir_value()))
    for j in range(1, npes):
        acc = acc + fx.Int32(
            rocdl.readlane(T.i32, val.ir_value(), fx.Int32(j).ir_value())
        )
    return acc


def _wave_rank_lt(cand, tid, npes: int):
    """1-shot ZERO-LOOP residual rank via ``v_readlane_b32``."""
    rk = fx.Int32(0)
    for j in range(0, npes):
        cj = fx.Int32(rocdl.readlane(T.i32, cand.ir_value(), fx.Int32(j).ir_value()))
        smaller = (cj < cand) | ((cj == cand) & (fx.Int32(j) < tid))
        rk = rk + smaller.select(fx.Int32(1), fx.Int32(0))
    return rk


# --- Prefill solver (v17: Wave0 VGPR rank_load + 2-readlane rc=2 + 4-readlane rc=3/4) ---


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
    o_rep_pid,
    o_mk,
    npes: int,
    epr: int,
    num_slots: int,
    pb: int,
):
    """Prefill hardware-roofline LPLB solver (3 barriers total):
    - Wave 0 keeps ``rank_load[0..npes-1]`` permanently in VGPR ``my_rl`` (ZERO LDS ``rank_load`` R/W!).
    - ``pack`` tag encoding (parallel rank-dedup in Step 1b):
        * ``0 <= pack < 0x40000000``: ``uniq_rc <= 2`` -> ``o0 | (o1 << 16)`` (ONLY **2** ``v_readlane``!)
        * ``pack >= 0x40000000``    : ``uniq_rc == 3/4`` -> 4x7b owners + ``is4`` (ONLY **3-4** ``v_readlane``!)
        * ``pack < 0``              : ``uniq_rc >= 5`` -> ``-(rank_mask)`` (wave-parallel 8-lane water-fill!)
    """
    _ = (o_old, o_rc_own)
    TOTAL_PHY = int(npes * epr)
    RLUT_SLOTS = int(num_slots)
    ema_w = (fx.Int32(1) << ema_shift) - fx.Int32(1)
    safe_sh = (ema_shift > fx.Int32(0)).select(ema_shift - fx.Int32(1), fx.Int32(0))
    ema_half = (ema_shift > fx.Int32(0)).select(fx.Int32(1) << safe_sh, fx.Int32(0))

    # 1a. Single-replica baseline + EMA.
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        if rc == fx.Int32(1):
            p0 = buf[rs_l2p_off + e * rs_max_rep]
            cnt_e = fx.Int32(0)
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + p0) * fx.Int64(4)
                    )
                )
            if cnt_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
            old_ema = buf[rs_ema_off + e]
            cur_s = cnt_e * fx.Int32(16)
            new_ema = ((old_ema == fx.Int32(0)) | (ema_shift == fx.Int32(0))).select(
                cur_s,
                (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
            )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema
            )
            if p0 >= fx.Int32(0):
                own = p0 // fx.Int32(epr)
                comm_ops.atomic_add_lds(lds_base + fx.Int64(own) * fx.Int64(4), new_ema)

    # 1b. Parallel rank-dedup + compact pack encoding for ALL M multi-replica experts.
    for m in range(tid, n_multi, fx.Int32(pb)):
        m = fx.Int32(m)
        e = fx.Int32(
            comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4))
        )
        rc = buf[rs_rcnt_off + e]
        b_l2p = rs_l2p_off + e * rs_max_rep
        old_ema = buf[rs_ema_off + e]
        base_rpid = o_rep_pid + m * fx.Int32(npes)
        cnt_e = fx.Int32(0)
        if rc == fx.Int32(2):
            p0 = buf[b_l2p]
            p1 = buf[b_l2p + fx.Int32(1)]
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + p0) * fx.Int64(4)
                    )
                )
            if (p1 >= fx.Int32(0)) & (p1 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + p1) * fx.Int64(4)
                    )
                )
            o0 = p0 // fx.Int32(epr)
            o1 = p1 // fx.Int32(epr)
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(base_rpid + o0) * fx.Int64(4), p0
            )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(base_rpid + o1) * fx.Int64(4), p1
            )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_pack + m) * fx.Int64(4), o0 | (o1 << fx.Int32(16))
            )
        else:
            mask = fx.Int32(0)
            uniq_rc = fx.Int32(0)
            uo0 = fx.Int32(0)
            uo1 = fx.Int32(0)
            uo2 = fx.Int32(0)
            uo3 = fx.Int32(0)
            for r in range(fx.Int32(0), rc, fx.Int32(1)):
                pid = buf[b_l2p + r]
                valid = (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY))
                if valid:
                    cnt_e = cnt_e + fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_phys + pid) * fx.Int64(4)
                        )
                    )
                    own = pid // fx.Int32(epr)
                    bit = fx.Int32(1) << own
                    if (mask & bit) == fx.Int32(0):
                        mask = mask | bit
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(base_rpid + own) * fx.Int64(4), pid
                        )
                        uo0 = (uniq_rc == fx.Int32(0)).select(own, uo0)
                        uo1 = (uniq_rc == fx.Int32(1)).select(own, uo1)
                        uo2 = (uniq_rc == fx.Int32(2)).select(own, uo2)
                        uo3 = (uniq_rc == fx.Int32(3)).select(own, uo3)
                        uniq_rc = uniq_rc + fx.Int32(1)
            if uniq_rc <= fx.Int32(2):
                eff_o1 = (uniq_rc == fx.Int32(2)).select(uo1, uo0)
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_pack + m) * fx.Int64(4),
                    uo0 | (eff_o1 << fx.Int32(16)),
                )
            elif uniq_rc <= fx.Int32(4):
                is4_bit = (uniq_rc == fx.Int32(4)).select(
                    fx.Int32(1 << 28), fx.Int32(0)
                )
                pack34 = (
                    fx.Int32(0x40000000)
                    | is4_bit
                    | uo0
                    | (uo1 << fx.Int32(7))
                    | (uo2 << fx.Int32(14))
                    | (uo3 << fx.Int32(21))
                )
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_pack + m) * fx.Int64(4), pack34
                )
            else:
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_pack + m) * fx.Int64(4), fx.Int32(0) - mask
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
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), chunk)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))

    if step_sum > fx.Int32(0):
        # 2. Wave 0 100%-VGPR-resident solver (v19):
        #    - Hoists n_multi <= 64 OUTSIDE loop -> ZERO s_waitcnt, ZERO in_reg branches!
        #    - Splits Round 0 (no undo) vs CD rounds (always undo) -> ZERO rnd>0 branch inside m!
        if tid < fx.Int32(64):
            in_ep = tid < fx.Int32(npes)
            my_rl = fx.Int32(0x7FFFFFFF)
            if in_ep:
                my_rl = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(tid) * fx.Int64(4))
                )
            my_bit = in_ep.select(fx.Int32(1) << tid, fx.Int32(0))
            if n_multi <= fx.Int32(64):
                v_pack = fx.Int32(0)
                v_aux = fx.Int32(1)
                v_k0 = fx.Int32(0)
                if tid < n_multi:
                    v_pack = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_pack + tid) * fx.Int64(4)
                        )
                    )
                    v_aux = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_aux + tid) * fx.Int64(4)
                        )
                    )
                # Round 0 (no undo, straight-line VGPR/SALU)
                for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                    pack = fx.Int32(
                        rocdl.readlane(T.i32, v_pack.ir_value(), fx.Int32(m).ir_value())
                    )
                    chunk = fx.Int32(
                        rocdl.readlane(T.i32, v_aux.ir_value(), fx.Int32(m).ir_value())
                    )
                    if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                        o0 = pack & fx.Int32(0xFFFF)
                        o1 = pack >> fx.Int32(16)
                        l0 = fx.Int32(
                            rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value())
                        )
                        l1 = fx.Int32(
                            rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value())
                        )
                        rhs = l1 - l0 + fx.Int32(RLUT_SLOTS + 1) * chunk
                        rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
                        c2 = chunk << fx.Int32(1)
                        rcp2 = fx.Float32(
                            rocdl.rcp(T.f32, c2.to(fx.Float32).ir_value())
                        )
                        k0 = (rhs_pos.to(fx.Float32) * rcp2).to(fx.Int32)
                        k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(
                            fx.Int32(RLUT_SLOTS), k0
                        )
                        k0 = (
                            (k0 < fx.Int32(RLUT_SLOTS))
                            & (rhs_pos >= (k0 + fx.Int32(1)) * c2)
                        ).select(k0 + fx.Int32(1), k0)
                        k0 = ((k0 > fx.Int32(0)) & (rhs_pos < k0 * c2)).select(
                            k0 - fx.Int32(1), k0
                        )
                        my_rl = (tid == o0).select(
                            l0
                            + (o0 == o1).select(
                                fx.Int32(RLUT_SLOTS) * chunk, k0 * chunk
                            ),
                            (tid == o1).select(
                                l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk, my_rl
                            ),
                        )
                        v_k0 = (tid == m).select(k0, v_k0)
                    elif pack >= fx.Int32(0x40000000):
                        o0 = pack & fx.Int32(0x7F)
                        o1 = (pack >> fx.Int32(7)) & fx.Int32(0x7F)
                        o2 = (pack >> fx.Int32(14)) & fx.Int32(0x7F)
                        is4 = (pack & fx.Int32(1 << 28)) != fx.Int32(0)
                        o3 = (pack >> fx.Int32(21)) & fx.Int32(0x7F)
                        l0 = fx.Int32(
                            rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value())
                        )
                        l1 = fx.Int32(
                            rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value())
                        )
                        l2 = fx.Int32(
                            rocdl.readlane(T.i32, my_rl.ir_value(), o2.ir_value())
                        )
                        l3 = is4.select(
                            fx.Int32(
                                rocdl.readlane(T.i32, my_rl.ir_value(), o3.ir_value())
                            ),
                            fx.Int32(0x7FFFFFFF),
                        )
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
                            lvl = (
                                (act_s + tot_w).to(fx.Float32)
                                * fx.Float32(
                                    rocdl.rcp(T.f32, act_n.to(fx.Float32).ir_value())
                                )
                            ).to(fx.Int32)
                        rcp_c = fx.Float32(
                            rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value())
                        )
                        k0 = (
                            ((lvl - l0) > fx.Int32(0))
                            .select(lvl - l0, fx.Int32(0))
                            .to(fx.Float32)
                            * rcp_c
                        ).to(fx.Int32)
                        k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(
                            fx.Int32(RLUT_SLOTS), k0
                        )
                        c1 = fx.Int32(RLUT_SLOTS) - k0
                        k1 = (
                            ((lvl - l1) > fx.Int32(0))
                            .select(lvl - l1, fx.Int32(0))
                            .to(fx.Float32)
                            * rcp_c
                        ).to(fx.Int32)
                        k1 = (k1 > c1).select(c1, k1)
                        c2 = c1 - k1
                        k2 = (
                            ((lvl - l2) > fx.Int32(0))
                            .select(lvl - l2, fx.Int32(0))
                            .to(fx.Float32)
                            * rcp_c
                        ).to(fx.Int32)
                        k2 = (k2 > c2).select(c2, k2)
                        k3 = fx.Int32(0)
                        if is4:
                            c3 = c2 - k2
                            k3 = (
                                ((lvl - l3) > fx.Int32(0))
                                .select(lvl - l3, fx.Int32(0))
                                .to(fx.Float32)
                                * rcp_c
                            ).to(fx.Int32)
                            k3 = (k3 > c3).select(c3, k3)
                        l0 = l0 + k0 * chunk
                        l1 = l1 + k1 * chunk
                        l2 = l2 + k2 * chunk
                        l3 = is4.select(l3 + k3 * chunk, l3)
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
                        my_rl = (tid == o0).select(
                            l0,
                            (tid == o1).select(
                                l1,
                                (tid == o2).select(
                                    l2, (is4 & (tid == o3)).select(l3, my_rl)
                                ),
                            ),
                        )
                        v_k0 = (tid == m).select(
                            k0
                            | (k1 << fx.Int32(8))
                            | (k2 << fx.Int32(16))
                            | (k3 << fx.Int32(24)),
                            v_k0,
                        )
                    else:
                        mask = fx.Int32(0) - pack
                        has = (mask & my_bit) != fx.Int32(0)
                        base_mk = o_mk + m * fx.Int32(npes)
                        tot_w = fx.Int32(RLUT_SLOTS) * chunk
                        s_ld = _wave_sum_i32(has.select(my_rl, fx.Int32(0)), npes)
                        rc_n = _wave_sum_i32(has.select(fx.Int32(1), fx.Int32(0)), npes)
                        rc_safe = (rc_n > fx.Int32(0)).select(rc_n, fx.Int32(1))
                        lvl = (
                            (s_ld + tot_w).to(fx.Float32)
                            * fx.Float32(
                                rocdl.rcp(T.f32, rc_safe.to(fx.Float32).ir_value())
                            )
                        ).to(fx.Int32)
                        act1 = has & (my_rl < lvl)
                        as1 = _wave_sum_i32(act1.select(my_rl, fx.Int32(0)), npes)
                        an1 = _wave_sum_i32(act1.select(fx.Int32(1), fx.Int32(0)), npes)
                        if an1 > fx.Int32(0):
                            lvl = (
                                (as1 + tot_w).to(fx.Float32)
                                * fx.Float32(
                                    rocdl.rcp(T.f32, an1.to(fx.Float32).ir_value())
                                )
                            ).to(fx.Int32)
                        rcp_c = fx.Float32(
                            rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value())
                        )
                        diff = has.select(lvl - my_rl, fx.Int32(0))
                        my_k = has.select(
                            (
                                ((diff > fx.Int32(0)).select(diff, fx.Int32(0))).to(
                                    fx.Float32
                                )
                                * rcp_c
                            ).to(fx.Int32),
                            fx.Int32(0),
                        )
                        my_k = (my_k > fx.Int32(RLUT_SLOTS)).select(
                            fx.Int32(RLUT_SLOTS), my_k
                        )
                        my_rl = has.select(my_rl + my_k * chunk, my_rl)
                        rem = fx.Int32(RLUT_SLOTS) - _wave_sum_i32(my_k, npes)
                        if rem > fx.Int32(0):
                            rk = _wave_rank_lt(
                                has.select(my_rl, fx.Int32(0x7FFFFFFF)), tid, npes
                            )
                            add1 = has & (rk < rem)
                            my_k = add1.select(my_k + fx.Int32(1), my_k)
                            my_rl = add1.select(my_rl + chunk, my_rl)
                            rem2 = fx.Int32(RLUT_SLOTS) - _wave_sum_i32(my_k, npes)
                            if rem2 > fx.Int32(0):
                                for _s in range(fx.Int32(0), rem2, fx.Int32(1)):
                                    win_r = _wave_argmin_lane(
                                        has.select(my_rl, fx.Int32(0x7FFFFFFF)), npes
                                    )
                                    hit = tid == win_r
                                    my_k = hit.select(my_k + fx.Int32(1), my_k)
                                    my_rl = hit.select(my_rl + chunk, my_rl)
                        if rem < fx.Int32(0):
                            exc = fx.Int32(0) - rem
                            rk_hi = _wave_rank_lt(
                                (my_k > fx.Int32(0)).select(
                                    fx.Int32(0) - my_rl, fx.Int32(0x7FFFFFFF)
                                ),
                                tid,
                                npes,
                            )
                            sub1 = (my_k > fx.Int32(0)) & (rk_hi < exc)
                            my_k = sub1.select(my_k - fx.Int32(1), my_k)
                            my_rl = sub1.select(my_rl - chunk, my_rl)
                        if in_ep:
                            comm_ops.store_i32_lds(
                                lds_base + fx.Int64(base_mk + tid) * fx.Int64(4), my_k
                            )
                # CD Rounds 1..cd_rounds (always undo, ZERO rnd>0 branch inside m loop!)
                for _rnd in range(fx.Int32(0), cd_rounds, fx.Int32(1)):
                    for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                        pack = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_pack.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        chunk = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_aux.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                            o0 = pack & fx.Int32(0xFFFF)
                            o1 = pack >> fx.Int32(16)
                            old_k0 = fx.Int32(
                                rocdl.readlane(
                                    T.i32, v_k0.ir_value(), fx.Int32(m).ir_value()
                                )
                            )
                            l0 = (
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32, my_rl.ir_value(), o0.ir_value()
                                    )
                                )
                                - old_k0 * chunk
                            )
                            l1 = (
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32, my_rl.ir_value(), o1.ir_value()
                                    )
                                )
                                - (fx.Int32(RLUT_SLOTS) - old_k0) * chunk
                            )
                            rhs = l1 - l0 + fx.Int32(RLUT_SLOTS + 1) * chunk
                            rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
                            c2 = chunk << fx.Int32(1)
                            rcp2 = fx.Float32(
                                rocdl.rcp(T.f32, c2.to(fx.Float32).ir_value())
                            )
                            k0 = (rhs_pos.to(fx.Float32) * rcp2).to(fx.Int32)
                            k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(
                                fx.Int32(RLUT_SLOTS), k0
                            )
                            k0 = (
                                (k0 < fx.Int32(RLUT_SLOTS))
                                & (rhs_pos >= (k0 + fx.Int32(1)) * c2)
                            ).select(k0 + fx.Int32(1), k0)
                            k0 = ((k0 > fx.Int32(0)) & (rhs_pos < k0 * c2)).select(
                                k0 - fx.Int32(1), k0
                            )
                            my_rl = (tid == o0).select(
                                l0
                                + (o0 == o1).select(
                                    fx.Int32(RLUT_SLOTS) * chunk, k0 * chunk
                                ),
                                (tid == o1).select(
                                    l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk, my_rl
                                ),
                            )
                            v_k0 = (tid == m).select(k0, v_k0)
                        elif pack >= fx.Int32(0x40000000):
                            o0 = pack & fx.Int32(0x7F)
                            o1 = (pack >> fx.Int32(7)) & fx.Int32(0x7F)
                            o2 = (pack >> fx.Int32(14)) & fx.Int32(0x7F)
                            is4 = (pack & fx.Int32(1 << 28)) != fx.Int32(0)
                            o3 = (pack >> fx.Int32(21)) & fx.Int32(0x7F)
                            pk = fx.Int32(
                                rocdl.readlane(
                                    T.i32, v_k0.ir_value(), fx.Int32(m).ir_value()
                                )
                            )
                            l0 = (
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32, my_rl.ir_value(), o0.ir_value()
                                    )
                                )
                                - (pk & fx.Int32(0xFF)) * chunk
                            )
                            l1 = (
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32, my_rl.ir_value(), o1.ir_value()
                                    )
                                )
                                - ((pk >> fx.Int32(8)) & fx.Int32(0xFF)) * chunk
                            )
                            l2 = (
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32, my_rl.ir_value(), o2.ir_value()
                                    )
                                )
                                - ((pk >> fx.Int32(16)) & fx.Int32(0xFF)) * chunk
                            )
                            l3 = is4.select(
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32, my_rl.ir_value(), o3.ir_value()
                                    )
                                )
                                - ((pk >> fx.Int32(24)) & fx.Int32(0xFF)) * chunk,
                                fx.Int32(0x7FFFFFFF),
                            )
                            tot_w = fx.Int32(RLUT_SLOTS) * chunk
                            sum_ld = l0 + l1 + l2 + is4.select(l3, fx.Int32(0))
                            rc_inv = is4.select(fx.Float32(0.25), fx.Float32(1.0 / 3.0))
                            lvl = ((sum_ld + tot_w).to(fx.Float32) * rc_inv).to(
                                fx.Int32
                            )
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
                                lvl = (
                                    (act_s + tot_w).to(fx.Float32)
                                    * fx.Float32(
                                        rocdl.rcp(
                                            T.f32, act_n.to(fx.Float32).ir_value()
                                        )
                                    )
                                ).to(fx.Int32)
                            rcp_c = fx.Float32(
                                rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value())
                            )
                            k0 = (
                                ((lvl - l0) > fx.Int32(0))
                                .select(lvl - l0, fx.Int32(0))
                                .to(fx.Float32)
                                * rcp_c
                            ).to(fx.Int32)
                            k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(
                                fx.Int32(RLUT_SLOTS), k0
                            )
                            c1 = fx.Int32(RLUT_SLOTS) - k0
                            k1 = (
                                ((lvl - l1) > fx.Int32(0))
                                .select(lvl - l1, fx.Int32(0))
                                .to(fx.Float32)
                                * rcp_c
                            ).to(fx.Int32)
                            k1 = (k1 > c1).select(c1, k1)
                            c2 = c1 - k1
                            k2 = (
                                ((lvl - l2) > fx.Int32(0))
                                .select(lvl - l2, fx.Int32(0))
                                .to(fx.Float32)
                                * rcp_c
                            ).to(fx.Int32)
                            k2 = (k2 > c2).select(c2, k2)
                            k3 = fx.Int32(0)
                            if is4:
                                c3 = c2 - k2
                                k3 = (
                                    ((lvl - l3) > fx.Int32(0))
                                    .select(lvl - l3, fx.Int32(0))
                                    .to(fx.Float32)
                                    * rcp_c
                                ).to(fx.Int32)
                                k3 = (k3 > c3).select(c3, k3)
                            l0 = l0 + k0 * chunk
                            l1 = l1 + k1 * chunk
                            l2 = l2 + k2 * chunk
                            l3 = is4.select(l3 + k3 * chunk, l3)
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
                            my_rl = (tid == o0).select(
                                l0,
                                (tid == o1).select(
                                    l1,
                                    (tid == o2).select(
                                        l2, (is4 & (tid == o3)).select(l3, my_rl)
                                    ),
                                ),
                            )
                            v_k0 = (tid == m).select(
                                k0
                                | (k1 << fx.Int32(8))
                                | (k2 << fx.Int32(16))
                                | (k3 << fx.Int32(24)),
                                v_k0,
                            )
                        else:
                            mask = fx.Int32(0) - pack
                            has = (mask & my_bit) != fx.Int32(0)
                            base_mk = o_mk + m * fx.Int32(npes)
                            if in_ep:
                                old_k = fx.Int32(
                                    comm_ops.load_i32_lds(
                                        lds_base + fx.Int64(base_mk + tid) * fx.Int64(4)
                                    )
                                )
                                my_rl = has.select(my_rl - old_k * chunk, my_rl)
                            tot_w = fx.Int32(RLUT_SLOTS) * chunk
                            s_ld = _wave_sum_i32(has.select(my_rl, fx.Int32(0)), npes)
                            rc_n = _wave_sum_i32(
                                has.select(fx.Int32(1), fx.Int32(0)), npes
                            )
                            rc_safe = (rc_n > fx.Int32(0)).select(rc_n, fx.Int32(1))
                            lvl = (
                                (s_ld + tot_w).to(fx.Float32)
                                * fx.Float32(
                                    rocdl.rcp(T.f32, rc_safe.to(fx.Float32).ir_value())
                                )
                            ).to(fx.Int32)
                            act1 = has & (my_rl < lvl)
                            as1 = _wave_sum_i32(act1.select(my_rl, fx.Int32(0)), npes)
                            an1 = _wave_sum_i32(
                                act1.select(fx.Int32(1), fx.Int32(0)), npes
                            )
                            if an1 > fx.Int32(0):
                                lvl = (
                                    (as1 + tot_w).to(fx.Float32)
                                    * fx.Float32(
                                        rocdl.rcp(T.f32, an1.to(fx.Float32).ir_value())
                                    )
                                ).to(fx.Int32)
                            rcp_c = fx.Float32(
                                rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value())
                            )
                            diff = has.select(lvl - my_rl, fx.Int32(0))
                            my_k = has.select(
                                (
                                    ((diff > fx.Int32(0)).select(diff, fx.Int32(0))).to(
                                        fx.Float32
                                    )
                                    * rcp_c
                                ).to(fx.Int32),
                                fx.Int32(0),
                            )
                            my_k = (my_k > fx.Int32(RLUT_SLOTS)).select(
                                fx.Int32(RLUT_SLOTS), my_k
                            )
                            my_rl = has.select(my_rl + my_k * chunk, my_rl)
                            rem = fx.Int32(RLUT_SLOTS) - _wave_sum_i32(my_k, npes)
                            if rem > fx.Int32(0):
                                rk = _wave_rank_lt(
                                    has.select(my_rl, fx.Int32(0x7FFFFFFF)), tid, npes
                                )
                                add1 = has & (rk < rem)
                                my_k = add1.select(my_k + fx.Int32(1), my_k)
                                my_rl = add1.select(my_rl + chunk, my_rl)
                                rem2 = fx.Int32(RLUT_SLOTS) - _wave_sum_i32(my_k, npes)
                                if rem2 > fx.Int32(0):
                                    for _s in range(fx.Int32(0), rem2, fx.Int32(1)):
                                        win_r = _wave_argmin_lane(
                                            has.select(my_rl, fx.Int32(0x7FFFFFFF)),
                                            npes,
                                        )
                                        hit = tid == win_r
                                        my_k = hit.select(my_k + fx.Int32(1), my_k)
                                        my_rl = hit.select(my_rl + chunk, my_rl)
                            if rem < fx.Int32(0):
                                exc = fx.Int32(0) - rem
                                rk_hi = _wave_rank_lt(
                                    (my_k > fx.Int32(0)).select(
                                        fx.Int32(0) - my_rl, fx.Int32(0x7FFFFFFF)
                                    ),
                                    tid,
                                    npes,
                                )
                                sub1 = (my_k > fx.Int32(0)) & (rk_hi < exc)
                                my_k = sub1.select(my_k - fx.Int32(1), my_k)
                                my_rl = sub1.select(my_rl - chunk, my_rl)
                            if in_ep:
                                comm_ops.store_i32_lds(
                                    lds_base + fx.Int64(base_mk + tid) * fx.Int64(4),
                                    my_k,
                                )
                if tid < n_multi:
                    comm_ops.store_i32_lds(
                        lds_base + fx.Int64(o_k0 + tid) * fx.Int64(4), v_k0
                    )
            else:
                # Fallback for n_multi > 64 (LDS-backed o_pack/o_aux/o_k0)
                total_rounds = fx.Int32(1) + cd_rounds
                for rnd in range(fx.Int32(0), total_rounds, fx.Int32(1)):
                    for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                        pack = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_pack + m) * fx.Int64(4)
                            )
                        )
                        chunk = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_aux + m) * fx.Int64(4)
                            )
                        )
                        if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                            o0 = pack & fx.Int32(0xFFFF)
                            o1 = pack >> fx.Int32(16)
                            l0 = fx.Int32(
                                rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value())
                            )
                            l1 = fx.Int32(
                                rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value())
                            )
                            if rnd > fx.Int32(0):
                                old_k0 = fx.Int32(
                                    comm_ops.load_i32_lds(
                                        lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)
                                    )
                                )
                                l0 = l0 - old_k0 * chunk
                                l1 = l1 - (fx.Int32(RLUT_SLOTS) - old_k0) * chunk
                            rhs = l1 - l0 + fx.Int32(RLUT_SLOTS + 1) * chunk
                            rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
                            c2 = chunk << fx.Int32(1)
                            k0 = (
                                rhs_pos.to(fx.Float32)
                                * fx.Float32(
                                    rocdl.rcp(T.f32, c2.to(fx.Float32).ir_value())
                                )
                            ).to(fx.Int32)
                            k0 = (k0 > fx.Int32(RLUT_SLOTS)).select(
                                fx.Int32(RLUT_SLOTS), k0
                            )
                            k0 = (
                                (k0 < fx.Int32(RLUT_SLOTS))
                                & (rhs_pos >= (k0 + fx.Int32(1)) * c2)
                            ).select(k0 + fx.Int32(1), k0)
                            k0 = ((k0 > fx.Int32(0)) & (rhs_pos < k0 * c2)).select(
                                k0 - fx.Int32(1), k0
                            )
                            my_rl = (tid == o0).select(
                                l0
                                + (o0 == o1).select(
                                    fx.Int32(RLUT_SLOTS) * chunk, k0 * chunk
                                ),
                                (tid == o1).select(
                                    l1 + (fx.Int32(RLUT_SLOTS) - k0) * chunk, my_rl
                                ),
                            )
                            if tid == fx.Int32(0):
                                comm_ops.store_i32_lds(
                                    lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), k0
                                )
                        else:
                            # General wave-parallel fallback for rc >= 3 when n_multi > 64
                            is34 = pack >= fx.Int32(0x40000000)
                            mask = is34.select(
                                (fx.Int32(1) << (pack & fx.Int32(0x7F)))
                                | (
                                    fx.Int32(1)
                                    << ((pack >> fx.Int32(7)) & fx.Int32(0x7F))
                                )
                                | (
                                    fx.Int32(1)
                                    << ((pack >> fx.Int32(14)) & fx.Int32(0x7F))
                                )
                                | (
                                    ((pack & fx.Int32(1 << 28)) != fx.Int32(0)).select(
                                        fx.Int32(1)
                                        << ((pack >> fx.Int32(21)) & fx.Int32(0x7F)),
                                        fx.Int32(0),
                                    )
                                ),
                                fx.Int32(0) - pack,
                            )
                            has = (mask & my_bit) != fx.Int32(0)
                            base_mk = o_mk + m * fx.Int32(npes)
                            if (rnd > fx.Int32(0)) & in_ep:
                                old_k = fx.Int32(
                                    comm_ops.load_i32_lds(
                                        lds_base + fx.Int64(base_mk + tid) * fx.Int64(4)
                                    )
                                )
                                my_rl = has.select(my_rl - old_k * chunk, my_rl)
                            tot_w = fx.Int32(RLUT_SLOTS) * chunk
                            s_ld = _wave_sum_i32(has.select(my_rl, fx.Int32(0)), npes)
                            rc_n = _wave_sum_i32(
                                has.select(fx.Int32(1), fx.Int32(0)), npes
                            )
                            rc_safe = (rc_n > fx.Int32(0)).select(rc_n, fx.Int32(1))
                            lvl = (
                                (s_ld + tot_w).to(fx.Float32)
                                * fx.Float32(
                                    rocdl.rcp(T.f32, rc_safe.to(fx.Float32).ir_value())
                                )
                            ).to(fx.Int32)
                            rcp_c = fx.Float32(
                                rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value())
                            )
                            diff = has.select(lvl - my_rl, fx.Int32(0))
                            my_k = has.select(
                                (
                                    ((diff > fx.Int32(0)).select(diff, fx.Int32(0))).to(
                                        fx.Float32
                                    )
                                    * rcp_c
                                ).to(fx.Int32),
                                fx.Int32(0),
                            )
                            my_k = (my_k > fx.Int32(RLUT_SLOTS)).select(
                                fx.Int32(RLUT_SLOTS), my_k
                            )
                            my_rl = has.select(my_rl + my_k * chunk, my_rl)
                            rem = fx.Int32(RLUT_SLOTS) - _wave_sum_i32(my_k, npes)
                            if rem > fx.Int32(0):
                                rk = _wave_rank_lt(
                                    has.select(my_rl, fx.Int32(0x7FFFFFFF)), tid, npes
                                )
                                add1 = has & (rk < rem)
                                my_k = add1.select(my_k + fx.Int32(1), my_k)
                                my_rl = add1.select(my_rl + chunk, my_rl)
                            if in_ep:
                                comm_ops.store_i32_lds(
                                    lds_base + fx.Int64(base_mk + tid) * fx.Int64(4),
                                    my_k,
                                )
                            if is34 & (tid == fx.Int32(0)):
                                comm_ops.store_i32_lds(
                                    lds_base + fx.Int64(o_pack + m) * fx.Int64(4),
                                    fx.Int32(0) - mask,
                                )
        fx.barrier()

        # 3. Coalesced 256-thread parallel flush: updated EMA + ALL M*16 LUT entries!
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            buf[rs_ema_off + e] = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4))
            )
        total_mlut = n_multi * fx.Int32(RLUT_SLOTS)
        for idx in range(tid, total_mlut, fx.Int32(pb)):
            m = idx >> fx.Int32(4)
            s = idx & fx.Int32(RLUT_SLOTS - 1)
            e = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4))
            )
            pack = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4))
            )
            base_rpid = o_rep_pid + m * fx.Int32(npes)
            if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                k0 = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4))
                )
                o0 = pack & fx.Int32(0xFFFF)
                o1 = pack >> fx.Int32(16)
                own = (s < k0).select(o0, o1)
                pid = fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(base_rpid + own) * fx.Int64(4)
                    )
                )
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = pid
            elif pack >= fx.Int32(0x40000000):
                pk = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4))
                )
                k0 = pk & fx.Int32(0xFF)
                k01 = k0 + ((pk >> fx.Int32(8)) & fx.Int32(0xFF))
                k012 = k01 + ((pk >> fx.Int32(16)) & fx.Int32(0xFF))
                o0 = pack & fx.Int32(0x7F)
                o1 = (pack >> fx.Int32(7)) & fx.Int32(0x7F)
                o2 = (pack >> fx.Int32(14)) & fx.Int32(0x7F)
                o3 = (pack >> fx.Int32(21)) & fx.Int32(0x7F)
                own = (s < k0).select(
                    o0, (s < k01).select(o1, (s < k012).select(o2, o3))
                )
                pid = fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(base_rpid + own) * fx.Int64(4)
                    )
                )
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = pid
            else:
                base_mk = o_mk + m * fx.Int32(npes)
                acc = fx.Int32(0)
                picked_r = fx.Int32(0)
                found = fx.Int32(0)
                for r in range(0, npes):
                    kr = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(base_mk + fx.Int32(r)) * fx.Int64(4)
                        )
                    )
                    acc = acc + kr
                    hit = (found == fx.Int32(0)) & (s < acc)
                    picked_r = hit.select(fx.Int32(r), picked_r)
                    found = hit.select(fx.Int32(1), found)
                pid = fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(base_rpid + picked_r) * fx.Int64(4)
                    )
                )
                buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = pid

    return step_sum


# --- Decode solver (v21: Smooth Poisson HBM + Wave0 LPT + Adaptive 2-Way Mega-Hot Split) ---


def _decode_cost_q4(em, sbm_q4):
    """Smooth Poisson HBM activation + compute cost in Q4 units (em=16 => 1.0 tok/step).

    hbm_q4(em) = (sbm_q4 * em) // (em + 12)   for em > 0, else 0
    cost(em)   = hbm_q4(em) + em

    Approximates exact Poisson P(active) = 1 - exp(-em/16) within ~2% around 1 tok/step,
    eliminates the discontinuous em=1 flat-floor cliff that diluted low-batch Decode skew,
    and uses 64-bit intermediate multiplication so large em never overflows int32.
    """
    pos = em > fx.Int32(0)
    em_safe = pos.select(em, fx.Int32(0))
    hbm = fx.Int32(
        (fx.Int64(sbm_q4) * fx.Int64(em_safe)) // fx.Int64(em_safe + fx.Int32(12))
    )
    return pos.select(hbm + em_safe, fx.Int32(0))


def _decode_place_one(pack, cost1, em, my_rl, my_bit, tid, sbm_q4, npes: int):
    """Branchless placement of one multi-replica Decode expert on its best 1 rank
    (HBM-bound) or 2 ranks (compute-bound mega-hot: em >= 3 * sbm_q4 when 2-way split
    strictly beats 1-replica).

    Returns ``(dec, new_my_rl)`` where:
    - ``dec >= 0``: single-primary rank ``win_r`` (all 16 LUT slots -> ``win_r``).
    - ``dec < 0``: 2-way split encoded as ``-1 - (r0 | (r1 << 6) | (k0 << 12))``, where
      slots ``0..k0-1`` route to ``r0`` and slots ``k0..15`` route to ``r1``.
    """
    is_pair = pack >= fx.Int32(0)
    # Fast rc<=2 path (safe lane indices in 0..npes-1)
    o0_raw = pack & fx.Int32(0xFFFF)
    o1_raw = pack >> fx.Int32(16)
    o0 = is_pair.select(o0_raw, fx.Int32(0))
    o1 = is_pair.select(o1_raw, fx.Int32(0))
    la = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value()))
    lb = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value()))
    a_le = la <= lb
    pr0 = a_le.select(o0, o1)
    pr1 = a_le.select(o1, o0)
    pl0 = a_le.select(la, lb)
    pl1 = a_le.select(lb, la)
    p_two = o0 != o1

    # General rc>=3 mask path
    mask = is_pair.select(fx.Int32(1), fx.Int32(0) - pack)
    has = (mask & my_bit) != fx.Int32(0)
    mr0 = _wave_argmin_lane(has.select(my_rl, fx.Int32(0x7FFFFFFF)), npes)
    ml0 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), mr0.ir_value()))
    has2 = has & (tid != mr0)
    mr1 = _wave_argmin_lane(has2.select(my_rl, fx.Int32(0x7FFFFFFF)), npes)
    ml1 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), mr1.ir_value()))
    m_two = (ml1 < fx.Int32(0x7FFFFFFF)) & (mr1 != mr0)

    r0 = is_pair.select(pr0, mr0)
    r1 = is_pair.select(pr1, mr1)
    l0 = is_pair.select(pl0, ml0)
    l1 = is_pair.select(pl1, ml1)
    has_two = is_pair.select(p_two, m_two)

    # Adaptive 2-way split candidate (purely branchless)
    mk1 = l0 + cost1
    chunk = em >> fx.Int32(4)
    chunk_safe = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
    rhs = l1 - l0 + fx.Int32(17) * chunk_safe
    rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
    c2 = chunk_safe << fx.Int32(1)
    k0 = rhs_pos // c2
    k0 = (k0 < fx.Int32(1)).select(fx.Int32(1), k0)
    k0 = (k0 > fx.Int32(15)).select(fx.Int32(15), k0)
    em0 = fx.Int32((fx.Int64(em) * fx.Int64(k0)) >> fx.Int64(4))
    em1 = em - em0
    c0 = _decode_cost_q4(em0, sbm_q4)
    c1 = _decode_cost_q4(em1, sbm_q4)
    t0 = l0 + c0
    t1 = l1 + c1
    mk2 = (t0 >= t1).select(t0, t1)
    do_split = (
        (sbm_q4 > fx.Int32(0)) & (em >= (sbm_q4 << fx.Int32(1))) & has_two & (mk2 < mk1)
    )
    enc = (
        (r0 & fx.Int32(0x3F))
        | ((r1 & fx.Int32(0x3F)) << fx.Int32(6))
        | ((k0 & fx.Int32(0xF)) << fx.Int32(12))
    )
    dec = do_split.select(fx.Int32(-1) - enc, r0)
    add0 = do_split.select(c0, cost1)
    add1 = do_split.select(c1, fx.Int32(0))

    new_rl = (tid == r0).select(
        my_rl + add0,
        (has_two & (tid == r1)).select(my_rl + add1, my_rl),
    )
    return dec, new_rl


def _decode_undo_one(old_dec, cost1, em, my_rl, tid, sbm_q4):
    """Branchless reverse of ``_decode_place_one`` during coordinate descent."""
    is_single = old_dec >= fx.Int32(0)
    enc = is_single.select(fx.Int32(0), fx.Int32(-1) - old_dec)
    r0 = enc & fx.Int32(0x3F)
    r1 = (enc >> fx.Int32(6)) & fx.Int32(0x3F)
    k0 = (enc >> fx.Int32(12)) & fx.Int32(0xF)
    em0 = fx.Int32((fx.Int64(em) * fx.Int64(k0)) >> fx.Int64(4))
    em1 = em - em0
    c0 = _decode_cost_q4(em0, sbm_q4)
    c1 = _decode_cost_q4(em1, sbm_q4)
    rl_single = (tid == old_dec).select(my_rl - cost1, my_rl)
    rl_split = (tid == r0).select(
        my_rl - c0,
        (tid == r1).select(my_rl - c1, my_rl),
    )
    return is_single.select(rl_single, rl_split)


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
    o_rep_pid,
    o_mk,
    npes: int,
    epr: int,
    num_slots: int,
    pb: int,
):
    """Decode hardware-roofline LPLB solver (v21):
    - Smooth Poisson HBM weight-load probability ``sbm_q4 * em / (em + 12) + em``
      eliminates the discontinuous em=1 flat floor.
    - Wave 0 exact descending LPT ordering (``n_multi <= 64``) + coupled CD.
    - Strict single-primary for HBM-bound experts (``em < 2 * sbm_q4``); adaptive
      2-way split for compute-bound mega-hot experts (``em >= 2 * sbm_q4``) when
      splitting strictly reduces makespan.
    - Coalesced 256-thread O(1) LUT flush."""
    TOTAL_PHY = int(npes * epr)
    RLUT_SLOTS = int(num_slots)
    ema_w = (fx.Int32(1) << ema_shift) - fx.Int32(1)
    safe_sh = (ema_shift > fx.Int32(0)).select(ema_shift - fx.Int32(1), fx.Int32(0))
    ema_half = (ema_shift > fx.Int32(0)).select(fx.Int32(1) << safe_sh, fx.Int32(0))
    allow_reset = (flags & fx.Int32(1)) != fx.Int32(0)

    # 1a. Single-replica experts.
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        if rc == fx.Int32(1):
            old_e = buf[rs_ema_off + e]
            if old_e > fx.Int32(0):
                comm_ops.atomic_add_lds(
                    lds_base + fx.Int64(npes + 2) * fx.Int64(4), old_e
                )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4), old_e)
            p0 = buf[rs_l2p_off + e * rs_max_rep]
            cnt_e = fx.Int32(0)
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + p0) * fx.Int64(4)
                    )
                )
            if cnt_e > fx.Int32(0):
                comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_rc_own + e) * fx.Int64(4),
                (p0 >= fx.Int32(0)).select(p0 // fx.Int32(epr), fx.Int32(-2)),
            )
        else:
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_rc_own + e) * fx.Int64(4), fx.Int32(-1)
            )

    # 1b. Multi-replica experts: pack o0|(o1<<16) for rc==2 (>=0), -mask (<0) for rc>=3.
    for m in range(tid, n_multi, fx.Int32(pb)):
        m = fx.Int32(m)
        e = fx.Int32(
            comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4))
        )
        rc = buf[rs_rcnt_off + e]
        old_e = buf[rs_ema_off + e]
        b_l2p = rs_l2p_off + e * rs_max_rep
        base_rpid = o_rep_pid + m * fx.Int32(npes)
        if old_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4), old_e)
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4), old_e)
        cnt_e = fx.Int32(0)
        if rc == fx.Int32(2):
            p0 = buf[b_l2p]
            p1 = buf[b_l2p + fx.Int32(1)]
            if (p0 >= fx.Int32(0)) & (p0 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + p0) * fx.Int64(4)
                    )
                )
            if (p1 >= fx.Int32(0)) & (p1 < fx.Int32(TOTAL_PHY)):
                cnt_e = cnt_e + fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + p1) * fx.Int64(4)
                    )
                )
            o0 = p0 // fx.Int32(epr)
            o1 = p1 // fx.Int32(epr)
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(base_rpid + o0) * fx.Int64(4), p0
            )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(base_rpid + o1) * fx.Int64(4), p1
            )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_pack + m) * fx.Int64(4), o0 | (o1 << fx.Int32(16))
            )
        else:
            mask = fx.Int32(0)
            for r in range(fx.Int32(0), rc, fx.Int32(1)):
                pid = buf[b_l2p + r]
                valid = (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY))
                if valid:
                    cnt_e = cnt_e + fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_phys + pid) * fx.Int64(4)
                        )
                    )
                    own = pid // fx.Int32(epr)
                    bit = fx.Int32(1) << own
                    if (mask & bit) == fx.Int32(0):
                        mask = mask | bit
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(base_rpid + own) * fx.Int64(4), pid
                        )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_pack + m) * fx.Int64(4), fx.Int32(0) - mask
            )
        if cnt_e > fx.Int32(0):
            comm_ops.atomic_add_lds(lds_base + fx.Int64(npes) * fx.Int64(4), cnt_e)
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), cnt_e)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))
    old_ema_sum = fx.Int32(
        comm_ops.load_i32_lds(lds_base + fx.Int64(npes + 2) * fx.Int64(4))
    )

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

        # 2a. Single-replica EMA + smooth Poisson weight-load baseline.
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            own = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_rc_own + e) * fx.Int64(4))
            )
            if own != fx.Int32(-1):
                acc_e = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4))
                )
                old_ema = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4))
                )
                cur_s = acc_e * fx.Int32(16)
                new_ema = regime_shift.select(
                    cur_s,
                    (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
                )
                buf[rs_ema_off + e] = new_ema
                if (new_ema > fx.Int32(0)) & (own >= fx.Int32(0)):
                    c_single = _decode_cost_q4(new_ema, sbm_q4)
                    comm_ops.atomic_add_lds(
                        lds_base + fx.Int64(own) * fx.Int64(4), c_single
                    )

        # 2b. Multi-replica EMA + smooth Poisson cost1 (and store raw em in o_mk[0..n_multi)).
        for m in range(tid, n_multi, fx.Int32(pb)):
            m = fx.Int32(m)
            e = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4))
            )
            acc_e = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4))
            )
            old_ema = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_old + e) * fx.Int64(4))
            )
            cur_s = acc_e * fx.Int32(16)
            new_ema = regime_shift.select(
                cur_s,
                (old_ema * ema_w + cur_s + ema_half) >> ema_shift,
            )
            buf[rs_ema_off + e] = new_ema
            cost1 = (new_ema > fx.Int32(0)).select(
                _decode_cost_q4(new_ema, sbm_q4), fx.Int32(1)
            )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), cost1)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_mk + m) * fx.Int64(4), new_ema)
        fx.barrier()

        # 3. Wave 0 100%-VGPR-resident LPT + Adaptive 2-Way Split Decode solver (v21):
        if tid < fx.Int32(64):
            in_ep = tid < fx.Int32(npes)
            my_rl = fx.Int32(0x7FFFFFFF)
            if in_ep:
                my_rl = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(tid) * fx.Int64(4))
                )
            my_bit = in_ep.select(fx.Int32(1) << tid, fx.Int32(0))
            if n_multi <= fx.Int32(64):
                v_pack = fx.Int32(0)
                v_aux = fx.Int32(1)
                v_em = fx.Int32(0)
                v_orig = tid
                v_win = fx.Int32(0)
                if tid < n_multi:
                    v_pack = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_pack + tid) * fx.Int64(4)
                        )
                    )
                    v_aux = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_aux + tid) * fx.Int64(4)
                        )
                    )
                    v_em = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(o_mk + tid) * fx.Int64(4)
                        )
                    )
                # Wave0 descending LPT permutation (exact Graham 4/3 bound on Round 0).
                if n_multi > fx.Int32(1):
                    r_desc = fx.Int32(0)
                    for j in range(fx.Int32(0), n_multi, fx.Int32(1)):
                        cj = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_aux.ir_value(), fx.Int32(j).ir_value()
                            )
                        )
                        hotter = (cj > v_aux) | ((cj == v_aux) & (j < tid))
                        r_desc = r_desc + hotter.select(fx.Int32(1), fx.Int32(0))
                    if tid < n_multi:
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(o_pack + r_desc) * fx.Int64(4), v_pack
                        )
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(o_aux + r_desc) * fx.Int64(4), v_aux
                        )
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(o_mk + r_desc) * fx.Int64(4), v_em
                        )
                        comm_ops.store_i32_lds(
                            lds_base + fx.Int64(o_k0 + r_desc) * fx.Int64(4), tid
                        )
                    if tid < n_multi:
                        v_pack = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_pack + tid) * fx.Int64(4)
                            )
                        )
                        v_aux = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_aux + tid) * fx.Int64(4)
                            )
                        )
                        v_em = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_mk + tid) * fx.Int64(4)
                            )
                        )
                        v_orig = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_k0 + tid) * fx.Int64(4)
                            )
                        )
                # Round 0 (LPT order, no undo!)
                for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                    pack = fx.Int32(
                        rocdl.readlane(T.i32, v_pack.ir_value(), fx.Int32(m).ir_value())
                    )
                    cost1 = fx.Int32(
                        rocdl.readlane(T.i32, v_aux.ir_value(), fx.Int32(m).ir_value())
                    )
                    em_m = fx.Int32(
                        rocdl.readlane(T.i32, v_em.ir_value(), fx.Int32(m).ir_value())
                    )
                    dec, my_rl = _decode_place_one(
                        pack, cost1, em_m, my_rl, my_bit, tid, sbm_q4, npes
                    )
                    v_win = (tid == m).select(dec, v_win)
                # CD Rounds 1..cd_rounds (always undo!)
                for _rnd in range(fx.Int32(0), cd_rounds, fx.Int32(1)):
                    for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                        pack = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_pack.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        cost1 = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_aux.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        em_m = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_em.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        old_dec = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_win.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        my_rl = _decode_undo_one(
                            old_dec, cost1, em_m, my_rl, tid, sbm_q4
                        )
                        dec, my_rl = _decode_place_one(
                            pack, cost1, em_m, my_rl, my_bit, tid, sbm_q4, npes
                        )
                        v_win = (tid == m).select(dec, v_win)
                if tid < n_multi:
                    comm_ops.store_i32_lds(
                        lds_base + fx.Int64(o_k0 + v_orig) * fx.Int64(4), v_win
                    )
            else:
                total_rounds = fx.Int32(1) + cd_rounds
                for rnd in range(fx.Int32(0), total_rounds, fx.Int32(1)):
                    for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                        pack = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_pack + m) * fx.Int64(4)
                            )
                        )
                        cost1 = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_aux + m) * fx.Int64(4)
                            )
                        )
                        em_m = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_mk + m) * fx.Int64(4)
                            )
                        )
                        if rnd > fx.Int32(0):
                            old_dec = fx.Int32(
                                comm_ops.load_i32_lds(
                                    lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)
                                )
                            )
                            my_rl = _decode_undo_one(
                                old_dec, cost1, em_m, my_rl, tid, sbm_q4
                            )
                        dec, my_rl = _decode_place_one(
                            pack, cost1, em_m, my_rl, my_bit, tid, sbm_q4, npes
                        )
                        if tid == fx.Int32(0):
                            comm_ops.store_i32_lds(
                                lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), dec
                            )
        fx.barrier()

        # 4. Coalesced 256-thread O(1) parallel flush of ALL M*16 LUT entries!
        total_mlut = n_multi * fx.Int32(RLUT_SLOTS)
        for idx in range(tid, total_mlut, fx.Int32(pb)):
            m = idx >> fx.Int32(4)
            s = idx & fx.Int32(RLUT_SLOTS - 1)
            e = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4))
            )
            dec = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4))
            )
            use_r = dec
            if dec < fx.Int32(0):
                enc = fx.Int32(-1) - dec
                r0 = enc & fx.Int32(0x3F)
                r1 = (enc >> fx.Int32(6)) & fx.Int32(0x3F)
                k0 = (enc >> fx.Int32(12)) & fx.Int32(0xF)
                use_r = (s < k0).select(r0, r1)
            pid = fx.Int32(
                comm_ops.load_i32_lds(
                    lds_base
                    + fx.Int64(o_rep_pid + m * fx.Int32(npes) + use_r) * fx.Int64(4)
                )
            )
            buf[rs_lut_off + e * fx.Int32(RLUT_SLOTS) + s] = pid

    return step_sum


def _emit_device_entry(
    *,
    mode_override: int,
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
    slot_direct: bool = False,
    arg_algo_override=None,
    arg_sbm_q4_override=None,
    arg_num_passes=None,
):
    """Unified traced prologue reading runtime policy from ``state[8..13]``."""
    TOTAL_PHY = int(npes * epr)
    PHYS_STRIDE = int(phys_cnt_stride)

    buf = ptr_buf_tensor(arg_state, fx.Int32)
    if const_expr(mode_override >= 0):
        algo = fx.Int32(mode_override)
    elif const_expr(arg_algo_override is not None):
        algo = (arg_algo_override >= fx.Int32(0)).select(
            arg_algo_override, buf[fx.Int32(8)]
        )
    else:
        algo = buf[fx.Int32(8)]
    umask = buf[fx.Int32(9)]
    step_cnt = buf[fx.Int32(7)]

    is_active = algo != fx.Int32(LPLB_ALGO_OFF)
    do_update = is_active & ((step_cnt & umask) == fx.Int32(0))
    # Synchronize all 4 waves after reading buf[7] (step_cnt) so Wave 0 cannot
    # increment buf[7] and exit before Waves 1..3 load step_cnt and diverge into do_update.
    fx.barrier()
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
        sbm_hdr = buf[fx.Int32(12)]
        if const_expr(arg_sbm_q4_override is not None):
            sbm_q4 = (arg_sbm_q4_override > fx.Int32(0)).select(
                arg_sbm_q4_override, sbm_hdr
            )
        else:
            sbm_q4 = sbm_hdr
        flags = buf[fx.Int32(13)]
        rs_multi_off = rs_ema_off + rs_e_log

        o_phys = fx.Int32(npes + 3)
        o_ema = o_phys + fx.Int32(TOTAL_PHY)
        o_old = o_ema + rs_e_log
        o_rc_own = o_old + rs_e_log
        o_multi = o_rc_own + rs_e_log
        o_pack = o_multi + n_multi
        o_aux = o_pack + n_multi
        o_k0 = o_aux + n_multi
        o_rep_pid = o_k0 + n_multi
        o_mk = o_rep_pid + n_multi * fx.Int32(npes)

        if tid < fx.Int32(npes + 3):
            comm_ops.store_i32_lds(lds_base + fx.Int64(tid) * fx.Int64(4), fx.Int32(0))
        for m in range(tid, n_multi, fx.Int32(pb)):
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_multi + m) * fx.Int64(4),
                buf[rs_multi_off + m],
            )

        if const_expr(arg_p2p_phys is not None):
            exp_t = ptr_buf_tensor(arg_expected, fx.Int32)
            if const_expr(slot_direct):
                call_epoch = exp_t[fx.Int32(0)]
            else:
                call_epoch = exp_t[fx.Int32(npes)] // fx.Int32(epr)
            p2p = ptr_buf_tensor(arg_p2p_phys, fx.Int64)
            n_pass = (
                arg_num_passes
                if const_expr(arg_num_passes is not None)
                else fx.Int32(1)
            )
            for p in range(tid, fx.Int32(TOTAL_PHY), fx.Int32(pb)):
                p = fx.Int32(p)
                peer = p // fx.Int32(epr)
                loc = p - peer * fx.Int32(epr)
                peer_ptr = p2p[peer]
                c_sum = fx.Int32(0)
                for pass_off in range(fx.Int32(0), n_pass, fx.Int32(1)):
                    ep = call_epoch - fx.Int32(pass_off)
                    slot = ep & fx.Int32(15)
                    addr = (
                        peer_ptr
                        + fx.Int64(slot * fx.Int32(PHYS_STRIDE))
                        + fx.Int64(loc) * fx.Int64(8)
                    )
                    seen = fx.Int64(comm_ops.load_i64_acquire(addr))
                    while fx.Int32(seen >> fx.Int64(32)) != ep:
                        rocdl.s_sleep(1)
                        seen = fx.Int64(comm_ops.load_i64_acquire(addr))
                    c_sum = c_sum + fx.Int32(seen & fx.Int64(0xFFFFFFFF))
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_phys + p) * fx.Int64(4), c_sum
                )
        elif const_expr(arg_phys_cnt is not None):
            phys_t = ptr_buf_tensor(arg_phys_cnt, fx.Int32)
            for p in range(tid, fx.Int32(TOTAL_PHY), fx.Int32(pb)):
                p = fx.Int32(p)
                comm_ops.store_i32_lds(
                    lds_base + fx.Int64(o_phys + p) * fx.Int64(4), phys_t[p]
                )
        fx.barrier()

        if const_expr(mode_override == LPLB_ALGO_DECODE):
            _TRACED_DECODE_SOLVE(
                tid=tid,
                lds_base=lds_base,
                buf=buf,
                rs_e_log=rs_e_log,
                rs_max_rep=rs_max_rep,
                rs_lut_off=rs_lut_off,
                rs_l2p_off=rs_l2p_off,
                rs_rcnt_off=rs_rcnt_off,
                rs_ema_off=rs_ema_off,
                n_multi=n_multi,
                cd_rounds=cd_rounds,
                ema_shift=ema_shift,
                sbm_q4=sbm_q4,
                flags=flags,
                o_phys=o_phys,
                o_ema=o_ema,
                o_old=o_old,
                o_rc_own=o_rc_own,
                o_multi=o_multi,
                o_pack=o_pack,
                o_aux=o_aux,
                o_k0=o_k0,
                o_rep_pid=o_rep_pid,
                o_mk=o_mk,
                npes=npes,
                epr=epr,
                num_slots=num_slots,
                pb=pb,
            )
        elif const_expr(mode_override == LPLB_ALGO_PREFILL):
            _TRACED_PREFILL_SOLVE(
                tid=tid,
                lds_base=lds_base,
                buf=buf,
                rs_e_log=rs_e_log,
                rs_max_rep=rs_max_rep,
                rs_lut_off=rs_lut_off,
                rs_l2p_off=rs_l2p_off,
                rs_rcnt_off=rs_rcnt_off,
                rs_ema_off=rs_ema_off,
                n_multi=n_multi,
                cd_rounds=cd_rounds,
                ema_shift=ema_shift,
                o_phys=o_phys,
                o_ema=o_ema,
                o_old=o_old,
                o_rc_own=o_rc_own,
                o_multi=o_multi,
                o_pack=o_pack,
                o_aux=o_aux,
                o_k0=o_k0,
                o_rep_pid=o_rep_pid,
                o_mk=o_mk,
                npes=npes,
                epr=epr,
                num_slots=num_slots,
                pb=pb,
            )
        else:
            if algo == fx.Int32(LPLB_ALGO_DECODE):
                _TRACED_DECODE_SOLVE(
                    tid=tid,
                    lds_base=lds_base,
                    buf=buf,
                    rs_e_log=rs_e_log,
                    rs_max_rep=rs_max_rep,
                    rs_lut_off=rs_lut_off,
                    rs_l2p_off=rs_l2p_off,
                    rs_rcnt_off=rs_rcnt_off,
                    rs_ema_off=rs_ema_off,
                    n_multi=n_multi,
                    cd_rounds=cd_rounds,
                    ema_shift=ema_shift,
                    sbm_q4=sbm_q4,
                    flags=flags,
                    o_phys=o_phys,
                    o_ema=o_ema,
                    o_old=o_old,
                    o_rc_own=o_rc_own,
                    o_multi=o_multi,
                    o_pack=o_pack,
                    o_aux=o_aux,
                    o_k0=o_k0,
                    o_rep_pid=o_rep_pid,
                    o_mk=o_mk,
                    npes=npes,
                    epr=epr,
                    num_slots=num_slots,
                    pb=pb,
                )
            else:
                _TRACED_PREFILL_SOLVE(
                    tid=tid,
                    lds_base=lds_base,
                    buf=buf,
                    rs_e_log=rs_e_log,
                    rs_max_rep=rs_max_rep,
                    rs_lut_off=rs_lut_off,
                    rs_l2p_off=rs_l2p_off,
                    rs_rcnt_off=rs_rcnt_off,
                    rs_ema_off=rs_ema_off,
                    n_multi=n_multi,
                    cd_rounds=cd_rounds,
                    ema_shift=ema_shift,
                    o_phys=o_phys,
                    o_ema=o_ema,
                    o_old=o_old,
                    o_rc_own=o_rc_own,
                    o_multi=o_multi,
                    o_pack=o_pack,
                    o_aux=o_aux,
                    o_k0=o_k0,
                    o_rep_pid=o_rep_pid,
                    o_mk=o_mk,
                    npes=npes,
                    epr=epr,
                    num_slots=num_slots,
                    pb=pb,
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
    slot_direct: bool = False,
    arg_algo_override=None,
    arg_sbm_q4_override=None,
    arg_num_passes=None,
):
    """Unified inline FlyDSL device function reading policy parameters at runtime
    from ``route_state[8..13]`` with optional per-call runtime overrides (for captured graphs).
    """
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
        slot_direct=slot_direct,
        arg_algo_override=arg_algo_override,
        arg_sbm_q4_override=arg_sbm_q4_override,
        arg_num_passes=arg_num_passes,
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
    slot_direct: bool = False,
):
    """Compile the single-CTA ``MegaMoeOp`` LPLB solver kernel."""
    _ = (sbm, update_mask)
    if mode not in ("runtime", "prefill", "decode"):
        raise ValueError(
            f"mode must be 'runtime', 'prefill', or 'decode', got {mode!r}"
        )
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    PB = 256
    MAX_LDS_INTS = 8192

    @_fx.struct
    class RouteUpdateLds:
        mem: _fx.Array[_fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"mega_moe_lplb_{mode}_w{npes}_e{epr}_ps{int(phys_cnt_stride)}_s{int(num_slots)}_d{int(slot_direct)}_v21",
        known_block_size=[PB, 1, 1],
    )
    def _route_update(
        arg_state: _fx.Int64,
        arg_p2p_phys: _fx.Int64,
        arg_expected: _fx.Int64,
        arg_algo_override: _fx.Int32,
        arg_sbm_q4_override: _fx.Int32,
        arg_num_passes: _fx.Int32,
    ):
        lds_ = _fx.SharedAllocator().allocate(RouteUpdateLds).peek()
        lds_base = _fx.Int64(_fx.ptrtoint(lds_.mem.ptr))
        tid = _fx.thread_idx.x
        if mode == "runtime":
            fast_eplb_update_device(
                tid,
                lds_base,
                arg_state,
                npes=npes,
                epr=epr,
                arg_p2p_phys=arg_p2p_phys,
                arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride,
                num_slots=num_slots,
                pb=PB,
                slot_direct=slot_direct,
                arg_algo_override=arg_algo_override,
                arg_sbm_q4_override=arg_sbm_q4_override,
                arg_num_passes=arg_num_passes,
            )
        elif mode == "decode":
            fast_eplb_decode_update_device(
                tid,
                lds_base,
                arg_state,
                npes=npes,
                epr=epr,
                arg_p2p_phys=arg_p2p_phys,
                arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride,
                num_slots=num_slots,
                pb=PB,
            )
        else:
            fast_eplb_prefill_update_device(
                tid,
                lds_base,
                arg_state,
                npes=npes,
                epr=epr,
                arg_p2p_phys=arg_p2p_phys,
                arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride,
                num_slots=num_slots,
                pb=PB,
            )

    @flyc.jit
    def launch(
        arg_state: _fx.Int64,
        arg_p2p_phys: _fx.Int64,
        arg_expected: _fx.Int64,
        arg_algo_override: _fx.Int32,
        arg_sbm_q4_override: _fx.Int32,
        arg_num_passes: _fx.Int32,
        stream: _fx.Stream,
    ):
        _route_update(
            arg_state,
            arg_p2p_phys,
            arg_expected,
            arg_algo_override,
            arg_sbm_q4_override,
            arg_num_passes,
        ).launch(grid=(1, 1, 1), block=(PB, 1, 1), stream=stream)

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
    ``phys_cnt[npes * epr]`` int32 tensor (policy read at runtime from ``state[8..13]``).
    """
    _ = (sbm, update_mask)
    if mode not in ("runtime", "prefill", "decode"):
        raise ValueError(
            f"mode must be 'runtime', 'prefill', or 'decode', got {mode!r}"
        )
    import flydsl.compiler as flyc
    import flydsl.expr as _fx

    PB = 256
    MAX_LDS_INTS = 8192

    @_fx.struct
    class FastEplbLds:
        mem: _fx.Array[_fx.Int32, MAX_LDS_INTS, 16]

    @flyc.kernel(
        name=f"fast_eplb_{mode}_w{npes}_e{epr}_s{int(num_slots)}_v21",
        known_block_size=[PB, 1, 1],
    )
    def _fast_eplb(arg_state: _fx.Int64, arg_phys_cnt: _fx.Int64):
        lds_ = _fx.SharedAllocator().allocate(FastEplbLds).peek()
        lds_base = _fx.Int64(_fx.ptrtoint(lds_.mem.ptr))
        tid = _fx.thread_idx.x
        if mode == "runtime":
            fast_eplb_update_device(
                tid,
                lds_base,
                arg_state,
                npes=npes,
                epr=epr,
                arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots,
                pb=PB,
            )
        elif mode == "decode":
            fast_eplb_decode_update_device(
                tid,
                lds_base,
                arg_state,
                npes=npes,
                epr=epr,
                arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots,
                pb=PB,
            )
        else:
            fast_eplb_prefill_update_device(
                tid,
                lds_base,
                arg_state,
                npes=npes,
                epr=epr,
                arg_phys_cnt=arg_phys_cnt,
                num_slots=num_slots,
                pb=PB,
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
    """Run one standalone Mori Fast Custom LPLB update step on GPU (CUDA Graph safe)."""
    if (
        phys_cnt.dtype != torch.int32
        or not phys_cnt.is_contiguous()
        or phys_cnt.numel() != npes * epr
    ):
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

    @flyc.kernel(
        name=f"fast_eplb_route_s{int(num_slots)}_v2", known_block_size=[PB, 1, 1]
    )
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
            out_t[idx] = fast_eplb_resolve_id(
                st, in_t[idx], tok, rank=rank, num_slots=num_slots
            )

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

    if (
        logical_ids.ndim != 2
        or logical_ids.dtype != torch.int32
        or not logical_ids.is_contiguous()
    ):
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
