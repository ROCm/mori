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
"""In-kernel multi-step hotspot balancing (LPLB) for ``MegaMoeOp``.

Device-resident ``int32`` layout inside :class:`RouteState`:

  header[0..15]:
    [0]  e_log        number of logical experts
    [1]  max_rep      columns in log2phy
    [2]  lut_off      int32 offset of lut[e_log * 16]
    [3]  l2p_off      int32 offset of log2phy[e_log * max_rep]
    [4]  rcnt_off     int32 offset of replica_count[e_log]
    [5]  ema_off      int32 offset of ema_q4[e_log] (Q4 fixed-point)
    [6]  n_multi      count of experts with replica_count > 1
    [7]  step_cnt     monotonic forward-call counter
    [8]  algo         0=prefill, 1=decode, 2=off, 3=auto
    [9]  update_mask  update_every - 1 (power-of-two mask)
    [10] cd_rounds    coordinate-descent rounds after round 0
    [11] ema_shift    EMA decay shift (0=none, 1=1/2, 2=1/4, 3=1/8)
    [12] sbm_q4       decode HBM weight-load cost ridge in Q4 (sbm * 16, or -1 for layout default)
    [13] flags        bit 0: decode regime_reset on >4x batch jump
    [14] last_algo    last resolved solver (0=prefill, 1=decode) for post-step "auto"
    [15] last_sbm_q4  last resolved sbm_q4 for post-step "auto"

  body:
    lut[e_log * 16]
    log2phy[e_log * max_rep]
    replica_count[e_log]
    ema_q4[e_log]
    multi_list[e_log]
"""

import dataclasses
import functools
from typing import TYPE_CHECKING

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import rocdl
from flydsl.expr import range_constexpr
from flydsl.expr import const_expr
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.tensor_shim import _run_compiled, ptr_buf_tensor

if TYPE_CHECKING:
    from .async_eplb import AsyncEplb

ROUTE_STATE_HDR = 16
ROUTE_LUT_SLOTS = 16
RS_HDR_LAST_ALGO = 14
RS_HDR_LAST_SBM_Q4 = 15

LPLB_ALGO_PREFILL = 0
LPLB_ALGO_DECODE = 1
LPLB_ALGO_OFF = 2
LPLB_ALGO_AUTO = 3
LPLB_ALGO_EMA_ONLY = (
    4  # internal: update EMA from phys_cnt without modifying LUT (LPLB=OFF, EPLB=ON)
)

_ALGO_TO_ID = {
    "prefill": LPLB_ALGO_PREFILL,
    "decode": LPLB_ALGO_DECODE,
    "off": LPLB_ALGO_OFF,
    "auto": LPLB_ALGO_AUTO,
}
_ID_TO_ALGO = {v: k for k, v in _ALGO_TO_ID.items()}


@dataclasses.dataclass(frozen=True)
class LplbPolicy:
    """Runtime LPLB policy stored in ``RouteState`` header words ``[8..13]``.

    Changes via :meth:`RouteState.set_policy` take effect without kernel
    recompilation and are safe between CUDA Graph replays.
    """

    algo: str = "auto"  # "auto" | "prefill" | "decode" | "off"
    update_every: int = 4  # power of two >= 1
    cd_rounds: int = 1  # coordinate-descent passes >= 0
    ema_shift: int = 2  # 0 (no EMA), 1 (1/2), 2 (1/4), 3 (1/8) .. 8
    sbm: int | None = (
        None  # decode HBM weight-load cost ridge (None = layout decode_sbm)
    )
    regime_reset: bool = True  # decode solver only: reset EMA on >4x batch jump

    def __post_init__(self) -> None:
        key = self.algo.lower() if isinstance(self.algo, str) else ""
        if key not in _ALGO_TO_ID:
            raise ValueError(
                f"algo must be one of {tuple(_ALGO_TO_ID)}, got {self.algo!r}"
            )
        if self.algo != key:
            object.__setattr__(self, "algo", key)
        if self.update_every <= 0 or (self.update_every & (self.update_every - 1)):
            raise ValueError(
                f"update_every must be a power of two, got {self.update_every}"
            )
        if self.cd_rounds < 0:
            raise ValueError(f"cd_rounds must be >= 0, got {self.cd_rounds}")
        if self.ema_shift < 0 or self.ema_shift > 8:
            raise ValueError(f"ema_shift must be in [0, 8], got {self.ema_shift}")
        if self.sbm is not None and self.sbm < 0:
            raise ValueError(f"sbm must be >= 0 or None, got {self.sbm}")

    @property
    def algo_id(self) -> int:
        return _ALGO_TO_ID[self.algo]

    def header_words(self) -> list[int]:
        return [
            self.algo_id,
            int(self.update_every) - 1,
            int(self.cd_rounds),
            int(self.ema_shift),
            -1 if self.sbm is None else int(self.sbm) * 16,
            1 if self.regime_reset else 0,
        ]


def _fill_uniform_lut(
    log2phy: torch.Tensor, replica_count: torch.Tensor
) -> torch.Tensor:
    """Initial equal-split ``int32[E_log, 16]`` LUT before any steps run."""
    device = log2phy.device
    s = torch.arange(ROUTE_LUT_SLOTS, device=device, dtype=torch.int64).unsqueeze(0)
    rc = replica_count.to(torch.int64).clamp_min(1).unsqueeze(1)
    rep_idx = torch.div(s * rc, ROUTE_LUT_SLOTS, rounding_mode="floor").clamp(
        max=log2phy.shape[1] - 1
    )
    return log2phy.gather(1, rep_idx).to(torch.int32)


class RouteState:
    """Per-layer device routing state for LPLB and optional Async SDMA EPLB.

    Holds the GPU ``int32`` buffer alongside its Python metadata so host helpers
    avoid synchronous ``.item()`` GPU stalls and :class:`MegaMoeOp` can validate
    expert counts and world size before launch.
    """

    def __init__(
        self,
        buf: torch.Tensor,
        *,
        num_logical_experts: int,
        num_physical_experts: int,
        world_size: int,
        max_replicas: int,
        lut_off: int,
        l2p_off: int,
        rcnt_off: int,
        ema_off: int,
        eplb: "AsyncEplb | None" = None,
        migrator: "AsyncEplb | None" = None,
        layer_id: int | None = None,
        post_step: bool = False,
    ) -> None:
        if eplb is not None and migrator is not None and eplb is not migrator:
            raise ValueError("pass eplb= or migrator=, not both")
        ctrl = eplb if eplb is not None else migrator
        if (ctrl is None) != (layer_id is None):
            raise ValueError("eplb and layer_id must be provided together")
        if post_step and ctrl is None:
            raise ValueError("post_step=True requires eplb")
        self.buf = buf
        self.num_logical_experts = int(num_logical_experts)
        self.num_physical_experts = int(num_physical_experts)
        self.world_size = int(world_size)
        self.max_replicas = int(max_replicas)
        self.lut_off = int(lut_off)
        self.l2p_off = int(l2p_off)
        self.rcnt_off = int(rcnt_off)
        self.ema_off = int(ema_off)
        self.multi_off = self.ema_off + self.num_logical_experts
        self.eplb = ctrl
        self.layer_id = None if layer_id is None else int(layer_id)
        self.post_step = bool(post_step)
        if ctrl is not None and self.layer_id is not None:
            ctrl._bind_route_state(self.layer_id, self)

    @property
    def migrator(self) -> "AsyncEplb | None":
        return self.eplb

    @property
    def device(self) -> torch.device:
        return self.buf.device

    @property
    def epr(self) -> int:
        return self.num_physical_experts // self.world_size

    def data_ptr(self) -> int:
        return int(self.buf.data_ptr())

    def lut(self) -> torch.Tensor:
        """View of the ``int32[E_log, 16]`` routing LUT."""
        n = self.num_logical_experts * ROUTE_LUT_SLOTS
        return self.buf[self.lut_off : self.lut_off + n].view(
            self.num_logical_experts, ROUTE_LUT_SLOTS
        )

    def ema(self) -> torch.Tensor:
        """View of the ``int32[E_log]`` Q4 EMA token loads."""
        return self.buf[self.ema_off : self.ema_off + self.num_logical_experts]

    def step_count(self) -> int:
        """Read the monotonic forward-call counter from GPU (synchronizes)."""
        return int(self.buf[7].item())

    def get_policy(self) -> LplbPolicy:
        """Return the current :class:`LplbPolicy` read from GPU header words."""
        hdr = self.buf[8:14].detach().cpu().tolist()
        return LplbPolicy(
            algo=_ID_TO_ALGO.get(int(hdr[0]), "prefill"),
            update_every=int(hdr[1]) + 1,
            cd_rounds=int(hdr[2]),
            ema_shift=int(hdr[3]),
            sbm=None if int(hdr[4]) < 0 else int(hdr[4]) // 16,
            regime_reset=bool(int(hdr[5]) & 1),
        )

    def set_policy(
        self,
        policy: LplbPolicy,
        *,
        reset_step_cnt: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> "RouteState":
        """Hot-update runtime LPLB policy fields inside ``buf[8..13]``.

        Collective across all EP ranks: every rank must call this with identical
        ``policy`` at the same forward call index on the forward ``stream``.
        """
        if not isinstance(policy, LplbPolicy):
            raise TypeError(
                f"policy must be an LplbPolicy, got {type(policy).__name__}"
            )
        words = policy.header_words()

        def _apply() -> None:
            if self.buf.is_cuda and torch.cuda.is_current_stream_capturing():
                for i, w in enumerate(words):
                    self.buf[8 + i : 9 + i].fill_(w)
            else:
                self.buf[8:14].copy_(
                    torch.tensor(words, dtype=torch.int32, device=self.buf.device)
                )
            if reset_step_cnt:
                self.buf[7:8].zero_()

        if self.buf.is_cuda:
            st = (
                torch.cuda.current_stream(self.buf.device) if stream is None else stream
            )
            with torch.cuda.stream(st):
                _apply()
        else:
            _apply()
        return self

    def placement(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read back the current ``(log2phy, replica_count, phy2log)`` placement.

        Useful after Async EPLB migrations for weight reloads or checkpointing.
        Synchronizes with the GPU to construct ``phy2log[E_phy]`` (entries not
        assigned to any logical expert are ``-1``).
        """
        n_l2p = self.num_logical_experts * self.max_replicas
        l2p = (
            self.buf[self.l2p_off : self.l2p_off + n_l2p]
            .view(self.num_logical_experts, self.max_replicas)
            .clone()
        )
        rc = self.buf[self.rcnt_off : self.rcnt_off + self.num_logical_experts].clone()
        l2p_cpu = l2p.cpu().tolist()
        rc_cpu = rc.cpu().tolist()
        p2l_cpu = [-1] * self.num_physical_experts
        for e, cnt in enumerate(rc_cpu):
            for j in range(int(cnt)):
                pid = int(l2p_cpu[e][j])
                if 0 <= pid < self.num_physical_experts:
                    p2l_cpu[pid] = e
        phy2log = torch.tensor(p2l_cpu, dtype=torch.int32, device=self.buf.device)
        return l2p, rc, phy2log

    def update_placement(
        self,
        log2phy: torch.Tensor,
        replica_count: torch.Tensor,
        *,
        reset_ema: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Update placement in-place (preserving buffer address for captured CUDA Graphs).

        If a migrator is bound, drains any in-flight migration on this layer first.
        """
        if tuple(log2phy.shape) != (self.num_logical_experts, self.max_replicas):
            raise ValueError(
                f"log2phy shape {tuple(log2phy.shape)} != "
                f"({self.num_logical_experts}, {self.max_replicas})"
            )
        if tuple(replica_count.shape) != (self.num_logical_experts,):
            raise ValueError(
                f"replica_count shape {tuple(replica_count.shape)} != "
                f"({self.num_logical_experts},)"
            )
        if self.migrator is not None:
            self.migrator.drain(layer_id=self.layer_id, stream=stream)

        def _apply() -> None:
            dev = self.buf.device
            l2p_i32 = log2phy.to(device=dev, dtype=torch.int32).contiguous()
            rc_i32 = replica_count.to(device=dev, dtype=torch.int32).contiguous()
            multi_ids = torch.nonzero(rc_i32 > 1, as_tuple=False).reshape(-1)
            n_multi = int(multi_ids.numel())
            self.buf[6:7].fill_(n_multi)
            self.buf[self.lut_off : self.l2p_off].copy_(
                _fill_uniform_lut(l2p_i32, rc_i32).reshape(-1)
            )
            self.buf[self.l2p_off : self.rcnt_off].copy_(l2p_i32.reshape(-1))
            self.buf[self.rcnt_off : self.ema_off].copy_(rc_i32)
            if reset_ema:
                self.buf[self.ema_off : self.multi_off].zero_()
            self.buf[self.multi_off : self.multi_off + self.num_logical_experts].zero_()
            if n_multi > 0:
                self.buf[self.multi_off : self.multi_off + n_multi].copy_(
                    multi_ids.to(torch.int32)
                )

        if self.buf.is_cuda:
            st = (
                torch.cuda.current_stream(self.buf.device) if stream is None else stream
            )
            with torch.cuda.stream(st):
                _apply()
        else:
            _apply()

    def step_layer(
        self,
        *,
        allow_elect: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Advance one post-step Async SDMA EPLB tick on the bound migrator."""
        if self.migrator is None or self.layer_id is None:
            raise ValueError("RouteState has no bound migrator")
        self.migrator.step_layer(self, allow_elect=allow_elect, stream=stream)


def make_route_state(
    log2phy: torch.Tensor,
    replica_count: torch.Tensor,
    *,
    world_size: int,
    num_physical_experts: int | None = None,
    policy: LplbPolicy = LplbPolicy(),
    eplb: "AsyncEplb | None" = None,
    migrator: "AsyncEplb | None" = None,
    layer_id: int | None = None,
    post_step: bool = False,
) -> "RouteState":
    """Allocate a static per-layer :class:`RouteState` with embedded runtime policy."""
    if eplb is not None and migrator is not None and eplb is not migrator:
        raise ValueError("pass eplb= or migrator=, not both")
    ctrl = eplb if eplb is not None else migrator
    if log2phy.ndim != 2:
        raise ValueError(
            f"log2phy must be 2D [E_log, max_rep], got {tuple(log2phy.shape)}"
        )
    if replica_count.ndim != 1 or replica_count.shape[0] != log2phy.shape[0]:
        raise ValueError("replica_count must be 1D [E_log] matching log2phy")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not isinstance(policy, LplbPolicy):
        raise TypeError(f"policy must be an LplbPolicy, got {type(policy).__name__}")

    device = log2phy.device
    e_log, max_rep = int(log2phy.shape[0]), int(log2phy.shape[1])
    l2p_i32 = log2phy.to(device=device, dtype=torch.int32).contiguous()
    rc_i32 = replica_count.to(device=device, dtype=torch.int32).contiguous()

    if num_physical_experts is None:
        if ctrl is not None:
            n_phy = int(ctrl.world_size * ctrl.epr)
        else:
            max_pid = int(l2p_i32.max().item()) if l2p_i32.numel() > 0 else -1
            raw_phy = max(int(rc_i32.sum().item()), max_pid + 1)
            n_phy = ((raw_phy + world_size - 1) // world_size) * world_size
    else:
        n_phy = int(num_physical_experts)
    if n_phy <= 0 or (n_phy % world_size) != 0:
        raise ValueError(
            f"num_physical_experts={n_phy} must be positive and divisible by world_size={world_size}"
        )

    multi_ids = torch.nonzero(rc_i32 > 1, as_tuple=False).reshape(-1)
    n_multi = int(multi_ids.numel())

    lut_off = ROUTE_STATE_HDR
    l2p_off = lut_off + e_log * ROUTE_LUT_SLOTS
    rcnt_off = l2p_off + e_log * max_rep
    ema_off = rcnt_off + e_log
    multi_off = ema_off + e_log
    total_ints = multi_off + e_log

    buf = torch.zeros(total_ints, dtype=torch.int32, device=device)
    init_last_algo = LPLB_ALGO_DECODE if policy.algo == "decode" else LPLB_ALGO_PREFILL
    init_last_sbm_q4 = 64 * 16 if policy.sbm is None else int(policy.sbm) * 16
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
            *policy.header_words(),
            init_last_algo,
            init_last_sbm_q4,
        ],
        dtype=torch.int32,
        device=device,
    )
    buf[:ROUTE_STATE_HDR].copy_(hdr)
    buf[lut_off:l2p_off].copy_(_fill_uniform_lut(l2p_i32, rc_i32).reshape(-1))
    buf[l2p_off:rcnt_off].copy_(l2p_i32.reshape(-1))
    buf[rcnt_off:ema_off].copy_(rc_i32)
    if n_multi > 0:
        buf[multi_off : multi_off + n_multi].copy_(multi_ids.to(torch.int32))
    return RouteState(
        buf,
        num_logical_experts=e_log,
        num_physical_experts=n_phy,
        world_size=world_size,
        max_replicas=max_rep,
        lut_off=lut_off,
        l2p_off=l2p_off,
        rcnt_off=rcnt_off,
        ema_off=ema_off,
        eplb=ctrl,
        layer_id=layer_id,
        post_step=post_step,
    )


def make_route_state_from_phy2log(
    phy2log: torch.Tensor,
    num_logical_experts: int,
    *,
    world_size: int,
    max_replicas: int | None = None,
    policy: LplbPolicy = LplbPolicy(),
    eplb: "AsyncEplb | None" = None,
    migrator: "AsyncEplb | None" = None,
    layer_id: int | None = None,
    post_step: bool = False,
) -> "RouteState":
    """Construct a :class:`RouteState` directly from a 1D ``phy2log[E_phy]`` tensor."""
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
        num_physical_experts=int(phy2log.shape[0]),
        policy=policy,
        eplb=eplb,
        migrator=migrator,
        layer_id=layer_id,
        post_step=post_step,
    )


# ---------------------------------------------------------------------------
# FlyDSL device functions: routing, shared decode cost, prefill & decode solvers
# ---------------------------------------------------------------------------


def fast_eplb_lds_ints(
    npes: int,
    epr: int,
    e_log: int | None = None,
    max_multi: int | None = None,
) -> int:
    """Number of ``int32`` LDS words required by :func:`fast_eplb_update_device`.

    Layout:
      ``rank_load[npes]`` | ``sums[3]`` | ``phys_cnt[npes*epr]`` |
      ``ema[e_log]`` | ``old_ema[e_log]`` | ``rc_own[e_log]`` |
      ``multi[M]`` | ``pack[M]`` | ``aux[M]`` | ``k0[M]`` |
      ``rep_pid[M * npes]`` | ``mk[M * npes]``.
    """
    total_phy = int(npes) * int(epr)
    el = total_phy if e_log is None else int(e_log)
    # Without knowing e_log at compile time, bound M conservatively by min(el, total_phy // 2)
    m_cap = min(el, max(1, total_phy // 2)) if max_multi is None else int(max_multi)
    return int(npes) + 3 + total_phy + el * 3 + m_cap * (4 + 2 * int(npes))


def fast_eplb_resolve_id(state_buf, lid, tok, *, rank):
    """Map logical expert ``lid`` + token index ``tok`` to a physical expert ID."""
    r_off = fx.Int32(rank * 5) if isinstance(rank, int) else rank * fx.Int32(5)
    h = (tok + r_off) * fx.Int32(1664525) + fx.Int32(1013904223)
    slot = (h >> fx.Int32(16)) & fx.Int32(ROUTE_LUT_SLOTS - 1)
    lut_off = state_buf[fx.Int32(2)]
    valid = lid >= fx.Int32(0)
    safe_lid = valid.select(lid, fx.Int32(0))
    phys = state_buf[lut_off + safe_lid * fx.Int32(ROUTE_LUT_SLOTS) + slot]
    return valid.select(phys, lid)


@comm_ops.traced
def decode_cost_q4(em, sbm_q4, *, is_i64: bool = False):
    """Smooth Poisson HBM activation + compute cost in Q4 units (em=16 => 1 tok/step).

    Computes ``sbm_q4 * em / (em + 12) + em`` for ``em > 0`` using float reciprocal
    (avoiding 64-bit integer division), else ``0``.
    """
    if const_expr(is_i64):
        pos = em > fx.Int64(0)
        em_safe = pos.select(em, fx.Int64(0))
        em_f = em_safe.to(fx.Float32)
        rcp = fx.Float32(rocdl.rcp(T.f32, (em_f + fx.Float32(12.0)).ir_value()))
        hbm = (sbm_q4.to(fx.Float32) * em_f * rcp).to(fx.Int64)
        return pos.select(hbm + em_safe, fx.Int64(0))
    pos = em > fx.Int32(0)
    em_safe = pos.select(em, fx.Int32(0))
    em_f = em_safe.to(fx.Float32)
    rcp = fx.Float32(rocdl.rcp(T.f32, (em_f + fx.Float32(12.0)).ir_value()))
    hbm = (sbm_q4.to(fx.Float32) * em_f * rcp).to(fx.Int32)
    return pos.select(hbm + em_safe, fx.Int32(0))


def _wave_argmin_lane(val, npes: int):
    """Smallest lane ``0..npes-1`` achieving ``min(val)`` inside Wave 0."""
    best_v = val
    best_r = fx.Int32(fx.thread_idx.x)
    step = 1
    while step < npes:
        ov = fx.Int32(
            rocdl.ds_bpermute(
                T.i32,
                (
                    (fx.Int32(fx.thread_idx.x) ^ fx.Int32(step)) << fx.Int32(2)
                ).ir_value(),
                best_v.ir_value(),
            )
        )
        or_ = fx.Int32(
            rocdl.ds_bpermute(
                T.i32,
                (
                    (fx.Int32(fx.thread_idx.x) ^ fx.Int32(step)) << fx.Int32(2)
                ).ir_value(),
                best_r.ir_value(),
            )
        )
        take = (ov < best_v) | ((ov == best_v) & (or_ < best_r))
        best_v = take.select(ov, best_v)
        best_r = take.select(or_, best_r)
        step <<= 1
    return fx.Int32(rocdl.readlane(T.i32, best_r.ir_value(), fx.Int32(0).ir_value()))


def _wave_sum_i32(val, npes: int):
    """Sum ``val`` across lanes ``0..npes-1`` inside Wave 0."""
    acc = val
    step = 1
    while step < npes:
        ov = fx.Int32(
            rocdl.ds_bpermute(
                T.i32,
                (
                    (fx.Int32(fx.thread_idx.x) ^ fx.Int32(step)) << fx.Int32(2)
                ).ir_value(),
                acc.ir_value(),
            )
        )
        acc = acc + ov
        step <<= 1
    return fx.Int32(rocdl.readlane(T.i32, acc.ir_value(), fx.Int32(0).ir_value()))


def _wave_rank_lt(cand, tid, npes: int):
    """Rank of lane ``tid`` among lanes ``0..npes-1`` ordered by ``(cand, lane)``."""
    rk = fx.Int32(0)
    for j in range_constexpr(npes):
        vj = fx.Int32(rocdl.readlane(T.i32, cand.ir_value(), fx.Int32(j).ir_value()))
        lt = (vj < cand) | ((vj == cand) & (fx.Int32(j) < tid))
        rk = rk + lt.select(fx.Int32(1), fx.Int32(0))
    return rk


# --- Prefill solver helpers ------------------------------------------------


@comm_ops.traced
def _prefill_undo_one(
    pack, old_k, chunk, my_rl, tid, in_ep, lds_base, o_mk, m, npes: int
):
    """Reverse one prefill expert placement from ``my_rl`` during coordinate descent."""
    res = my_rl
    if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
        o0 = pack & fx.Int32(0xFFFF)
        o1 = pack >> fx.Int32(16)
        res = (tid == o0).select(
            my_rl - (o0 == o1).select(fx.Int32(ROUTE_LUT_SLOTS) * chunk, old_k * chunk),
            (tid == o1).select(
                my_rl - (fx.Int32(ROUTE_LUT_SLOTS) - old_k) * chunk, my_rl
            ),
        )
    elif pack >= fx.Int32(0x40000000):
        o0 = pack & fx.Int32(0x7F)
        o1 = (pack >> fx.Int32(7)) & fx.Int32(0x7F)
        o2 = (pack >> fx.Int32(14)) & fx.Int32(0x7F)
        is4 = (pack & fx.Int32(1 << 28)) != fx.Int32(0)
        o3 = (pack >> fx.Int32(21)) & fx.Int32(0x7F)
        k0 = old_k & fx.Int32(0xFF)
        k1 = (old_k >> fx.Int32(8)) & fx.Int32(0xFF)
        k2 = (old_k >> fx.Int32(16)) & fx.Int32(0xFF)
        k3 = (old_k >> fx.Int32(24)) & fx.Int32(0xFF)
        res = (tid == o0).select(
            my_rl - k0 * chunk,
            (tid == o1).select(
                my_rl - k1 * chunk,
                (tid == o2).select(
                    my_rl - k2 * chunk,
                    (is4 & (tid == o3)).select(my_rl - k3 * chunk, my_rl),
                ),
            ),
        )
    else:
        base_mk = o_mk + m * fx.Int32(npes)
        if in_ep:
            old_my_k = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(base_mk + tid) * fx.Int64(4))
            )
            res = my_rl - old_my_k * chunk
    return res


@comm_ops.traced
def _prefill_place_one(
    pack, chunk, my_rl, my_bit, tid, in_ep, lds_base, o_mk, m, npes: int
):
    """Place one multi-replica prefill expert across its owning ranks via water-filling.

    Returns ``(k_packed, new_my_rl)``. For ``uniq_rc >= 5`` (``pack < 0``), writes the
    per-rank slot counts ``my_k`` to ``lds[o_mk + m * npes + tid]``.
    """
    k_out = fx.Int32(0)
    if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
        o0 = pack & fx.Int32(0xFFFF)
        o1 = pack >> fx.Int32(16)
        l0 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value()))
        l1 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value()))
        rhs = l1 - l0 + fx.Int32(ROUTE_LUT_SLOTS + 1) * chunk
        rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
        c2 = chunk << fx.Int32(1)
        rcp2 = fx.Float32(rocdl.rcp(T.f32, c2.to(fx.Float32).ir_value()))
        k0 = (rhs_pos.to(fx.Float32) * rcp2).to(fx.Int32)
        k0 = (k0 > fx.Int32(ROUTE_LUT_SLOTS)).select(fx.Int32(ROUTE_LUT_SLOTS), k0)
        k0 = (
            (k0 < fx.Int32(ROUTE_LUT_SLOTS)) & (rhs_pos >= (k0 + fx.Int32(1)) * c2)
        ).select(k0 + fx.Int32(1), k0)
        k0 = ((k0 > fx.Int32(0)) & (rhs_pos < k0 * c2)).select(k0 - fx.Int32(1), k0)
        my_rl = (tid == o0).select(
            l0 + (o0 == o1).select(fx.Int32(ROUTE_LUT_SLOTS) * chunk, k0 * chunk),
            (tid == o1).select(l1 + (fx.Int32(ROUTE_LUT_SLOTS) - k0) * chunk, my_rl),
        )
        k_out = k0
    elif pack >= fx.Int32(0x40000000):
        o0 = pack & fx.Int32(0x7F)
        o1 = (pack >> fx.Int32(7)) & fx.Int32(0x7F)
        o2 = (pack >> fx.Int32(14)) & fx.Int32(0x7F)
        is4 = (pack & fx.Int32(1 << 28)) != fx.Int32(0)
        o3 = (pack >> fx.Int32(21)) & fx.Int32(0x7F)
        l0 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value()))
        l1 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value()))
        l2 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o2.ir_value()))
        l3 = is4.select(
            fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o3.ir_value())),
            fx.Int32(0x7FFFFFFF),
        )
        tot_w = fx.Int32(ROUTE_LUT_SLOTS) * chunk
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
                * fx.Float32(rocdl.rcp(T.f32, act_n.to(fx.Float32).ir_value()))
            ).to(fx.Int32)
        rcp_c = fx.Float32(rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value()))
        k0 = (
            ((lvl - l0) > fx.Int32(0)).select(lvl - l0, fx.Int32(0)).to(fx.Float32)
            * rcp_c
        ).to(fx.Int32)
        k0 = (k0 > fx.Int32(ROUTE_LUT_SLOTS)).select(fx.Int32(ROUTE_LUT_SLOTS), k0)
        c1 = fx.Int32(ROUTE_LUT_SLOTS) - k0
        k1 = (
            ((lvl - l1) > fx.Int32(0)).select(lvl - l1, fx.Int32(0)).to(fx.Float32)
            * rcp_c
        ).to(fx.Int32)
        k1 = (k1 > c1).select(c1, k1)
        c2 = c1 - k1
        k2 = (
            ((lvl - l2) > fx.Int32(0)).select(lvl - l2, fx.Int32(0)).to(fx.Float32)
            * rcp_c
        ).to(fx.Int32)
        k2 = (k2 > c2).select(c2, k2)
        k3 = fx.Int32(0)
        if is4:
            c3 = c2 - k2
            k3 = (
                ((lvl - l3) > fx.Int32(0)).select(lvl - l3, fx.Int32(0)).to(fx.Float32)
                * rcp_c
            ).to(fx.Int32)
            k3 = (k3 > c3).select(c3, k3)
        l0 = l0 + k0 * chunk
        l1 = l1 + k1 * chunk
        l2 = l2 + k2 * chunk
        l3 = is4.select(l3 + k3 * chunk, fx.Int32(0x7FFFFFFF))
        rem = fx.Int32(ROUTE_LUT_SLOTS) - (k0 + k1 + k2 + k3)
        for _ in range(fx.Int32(0), rem, fx.Int32(1)):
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
                (tid == o2).select(l2, (is4 & (tid == o3)).select(l3, my_rl)),
            ),
        )
        k_out = k0 | (k1 << fx.Int32(8)) | (k2 << fx.Int32(16)) | (k3 << fx.Int32(24))
    else:
        mask = fx.Int32(0) - pack
        has = (mask & my_bit) != fx.Int32(0)
        tot_w = fx.Int32(ROUTE_LUT_SLOTS) * chunk
        cnt_has = _wave_sum_i32(has.select(fx.Int32(1), fx.Int32(0)), npes)
        sum_has = _wave_sum_i32(has.select(my_rl, fx.Int32(0)), npes)
        lvl = (
            (sum_has + tot_w).to(fx.Float32)
            * fx.Float32(
                rocdl.rcp(
                    T.f32,
                    ((cnt_has > fx.Int32(0)).select(cnt_has, fx.Int32(1)))
                    .to(fx.Float32)
                    .ir_value(),
                )
            )
        ).to(fx.Int32)
        for _ in range_constexpr(2):
            act = has & (my_rl < lvl)
            act_n = _wave_sum_i32(act.select(fx.Int32(1), fx.Int32(0)), npes)
            act_s = _wave_sum_i32(act.select(my_rl, fx.Int32(0)), npes)
            if act_n > fx.Int32(0):
                lvl = (
                    (act_s + tot_w).to(fx.Float32)
                    * fx.Float32(rocdl.rcp(T.f32, act_n.to(fx.Float32).ir_value()))
                ).to(fx.Int32)
        rcp_c = fx.Float32(rocdl.rcp(T.f32, chunk.to(fx.Float32).ir_value()))
        diff = lvl - my_rl
        my_k = (
            (has & (diff > fx.Int32(0))).select(diff, fx.Int32(0)).to(fx.Float32)
            * rcp_c
        ).to(fx.Int32)
        my_k = (my_k > fx.Int32(ROUTE_LUT_SLOTS)).select(
            fx.Int32(ROUTE_LUT_SLOTS), my_k
        )
        # Clamp if rounding overshoots 16 slots
        sum_k = _wave_sum_i32(my_k, npes)
        if sum_k > fx.Int32(ROUTE_LUT_SLOTS):
            excess = sum_k - fx.Int32(ROUTE_LUT_SLOTS)
            can_dec = my_k > fx.Int32(0)
            rk_hi = _wave_rank_lt(
                can_dec.select(fx.Int32(0) - my_rl, fx.Int32(0x7FFFFFFF)), tid, npes
            )
            sub1 = can_dec & (rk_hi < excess)
            my_k = sub1.select(my_k - fx.Int32(1), my_k)
        my_rl = my_rl + my_k * chunk
        rem = fx.Int32(ROUTE_LUT_SLOTS) - _wave_sum_i32(my_k, npes)
        if rem > fx.Int32(0):
            rk = _wave_rank_lt(has.select(my_rl, fx.Int32(0x7FFFFFFF)), tid, npes)
            add1 = has & (rk < rem)
            my_k = add1.select(my_k + fx.Int32(1), my_k)
            my_rl = add1.select(my_rl + chunk, my_rl)
        base_mk = o_mk + m * fx.Int32(npes)
        if in_ep:
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(base_mk + tid) * fx.Int64(4), my_k
            )
    return k_out, my_rl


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
    pb: int,
):
    """Prefill coupled coordinate-descent LPLB solver.

    ``pack`` encoding per multi-replica expert:
      * ``0 <= pack < 0x40000000``: ``uniq_rc <= 2`` -> ``o0 | (o1 << 16)``
      * ``pack >= 0x40000000``:     ``uniq_rc in (3, 4)`` -> 4x7b owners + ``is4``
      * ``pack < 0``:               ``uniq_rc >= 5`` -> ``-rank_mask``
    """
    _ = (o_old, o_rc_own)
    TOTAL_PHY = int(npes * epr)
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
                cur_s, (old_ema * ema_w + cur_s + ema_half) >> ema_shift
            )
            comm_ops.store_i32_lds(
                lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema
            )
            if p0 >= fx.Int32(0):
                own = p0 // fx.Int32(epr)
                comm_ops.atomic_add_lds(lds_base + fx.Int64(own) * fx.Int64(4), new_ema)

    # 1b. Multi-replica rank dedup + pack encoding.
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
                if (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY)):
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
            cur_s, (old_ema * ema_w + cur_s + ema_half) >> ema_shift
        )
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4), new_ema)
        chunk = (new_ema + fx.Int32(ROUTE_LUT_SLOTS - 1)) >> fx.Int32(4)
        chunk = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
        comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), chunk)
    fx.barrier()

    step_sum = fx.Int32(comm_ops.load_i32_lds(lds_base + fx.Int64(npes) * fx.Int64(4)))
    if step_sum > fx.Int32(0):
        # 2. Wave 0 solver (VGPR-cached when n_multi <= 64, LDS-backed otherwise).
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
                for m in range(fx.Int32(0), n_multi, fx.Int32(1)):
                    pack = fx.Int32(
                        rocdl.readlane(T.i32, v_pack.ir_value(), fx.Int32(m).ir_value())
                    )
                    chunk = fx.Int32(
                        rocdl.readlane(T.i32, v_aux.ir_value(), fx.Int32(m).ir_value())
                    )
                    k_new, my_rl = _prefill_place_one(
                        pack, chunk, my_rl, my_bit, tid, in_ep, lds_base, o_mk, m, npes
                    )
                    v_k0 = (tid == m).select(k_new, v_k0)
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
                        old_k = fx.Int32(
                            rocdl.readlane(
                                T.i32, v_k0.ir_value(), fx.Int32(m).ir_value()
                            )
                        )
                        my_rl = _prefill_undo_one(
                            pack,
                            old_k,
                            chunk,
                            my_rl,
                            tid,
                            in_ep,
                            lds_base,
                            o_mk,
                            m,
                            npes,
                        )
                        k_new, my_rl = _prefill_place_one(
                            pack,
                            chunk,
                            my_rl,
                            my_bit,
                            tid,
                            in_ep,
                            lds_base,
                            o_mk,
                            m,
                            npes,
                        )
                        v_k0 = (tid == m).select(k_new, v_k0)
                if tid < n_multi:
                    comm_ops.store_i32_lds(
                        lds_base + fx.Int64(o_k0 + tid) * fx.Int64(4), v_k0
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
                        chunk = fx.Int32(
                            comm_ops.load_i32_lds(
                                lds_base + fx.Int64(o_aux + m) * fx.Int64(4)
                            )
                        )
                        if rnd > fx.Int32(0):
                            old_k = fx.Int32(
                                comm_ops.load_i32_lds(
                                    lds_base + fx.Int64(o_k0 + m) * fx.Int64(4)
                                )
                            )
                            my_rl = _prefill_undo_one(
                                pack,
                                old_k,
                                chunk,
                                my_rl,
                                tid,
                                in_ep,
                                lds_base,
                                o_mk,
                                m,
                                npes,
                            )
                        k_new, my_rl = _prefill_place_one(
                            pack,
                            chunk,
                            my_rl,
                            my_bit,
                            tid,
                            in_ep,
                            lds_base,
                            o_mk,
                            m,
                            npes,
                        )
                        if tid == fx.Int32(0):
                            comm_ops.store_i32_lds(
                                lds_base + fx.Int64(o_k0 + m) * fx.Int64(4), k_new
                            )
        fx.barrier()

        # 3. Parallel flush of EMA and M * 16 LUT entries.
        for e in range(tid, rs_e_log, fx.Int32(pb)):
            e = fx.Int32(e)
            buf[rs_ema_off + e] = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_ema + e) * fx.Int64(4))
            )
        total_mlut = n_multi * fx.Int32(ROUTE_LUT_SLOTS)
        for idx in range(tid, total_mlut, fx.Int32(pb)):
            m = idx >> fx.Int32(4)
            s = idx & fx.Int32(ROUTE_LUT_SLOTS - 1)
            e = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_multi + m) * fx.Int64(4))
            )
            pack = fx.Int32(
                comm_ops.load_i32_lds(lds_base + fx.Int64(o_pack + m) * fx.Int64(4))
            )
            base_rpid = o_rep_pid + m * fx.Int32(npes)
            own = fx.Int32(0)
            if (pack >= fx.Int32(0)) & (pack < fx.Int32(0x40000000)):
                k0 = fx.Int32(
                    comm_ops.load_i32_lds(lds_base + fx.Int64(o_k0 + m) * fx.Int64(4))
                )
                o0 = pack & fx.Int32(0xFFFF)
                o1 = pack >> fx.Int32(16)
                own = (s < k0).select(o0, o1)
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
            else:
                base_mk = o_mk + m * fx.Int32(npes)
                acc = fx.Int32(0)
                own = fx.Int32(0)
                found = fx.Int32(0)
                for r in range(0, npes):
                    kr = fx.Int32(
                        comm_ops.load_i32_lds(
                            lds_base + fx.Int64(base_mk + fx.Int32(r)) * fx.Int64(4)
                        )
                    )
                    acc = acc + kr
                    hit = (found == fx.Int32(0)) & (s < acc)
                    own = hit.select(fx.Int32(r), own)
                    found = hit.select(fx.Int32(1), found)
            pid = fx.Int32(
                comm_ops.load_i32_lds(
                    lds_base + fx.Int64(base_rpid + own) * fx.Int64(4)
                )
            )
            buf[rs_lut_off + e * fx.Int32(ROUTE_LUT_SLOTS) + s] = pid

    return step_sum


# --- Decode solver helpers -------------------------------------------------


@comm_ops.traced
def _decode_place_one(pack, cost1, em, my_rl, my_bit, tid, sbm_q4, npes: int):
    """Place one multi-replica decode expert on its best 1 rank (HBM-bound) or 2 ranks
    (when ``em >= 2 * sbm_q4`` and a 2-way split strictly reduces makespan).

    ``pack``, ``em``, and ``sbm_q4`` are wave-uniform, so the ``rc == 2`` fast path
    and the 2-way split evaluation branch uniformly without wasting instructions on
    HBM-bound experts.
    """
    r0 = fx.Int32(0)
    r1 = fx.Int32(0)
    l0 = fx.Int32(0)
    l1 = fx.Int32(0)
    has_two = fx.Int32(0) == fx.Int32(1)
    if pack >= fx.Int32(0):
        o0 = pack & fx.Int32(0xFFFF)
        o1 = pack >> fx.Int32(16)
        la = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o0.ir_value()))
        lb = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), o1.ir_value()))
        a_le = la <= lb
        r0 = a_le.select(o0, o1)
        r1 = a_le.select(o1, o0)
        l0 = a_le.select(la, lb)
        l1 = a_le.select(lb, la)
        has_two = o0 != o1
    else:
        mask = fx.Int32(0) - pack
        has = (mask & my_bit) != fx.Int32(0)
        r0 = _wave_argmin_lane(has.select(my_rl, fx.Int32(0x7FFFFFFF)), npes)
        l0 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), r0.ir_value()))
        has2 = has & (tid != r0)
        r1 = _wave_argmin_lane(has2.select(my_rl, fx.Int32(0x7FFFFFFF)), npes)
        l1 = fx.Int32(rocdl.readlane(T.i32, my_rl.ir_value(), r1.ir_value()))
        has_two = (l1 < fx.Int32(0x7FFFFFFF)) & (r1 != r0)

    dec = r0
    add0 = cost1
    add1 = fx.Int32(0)
    if (sbm_q4 > fx.Int32(0)) & (em >= (sbm_q4 << fx.Int32(1))) & has_two:
        mk1 = l0 + cost1
        chunk = em >> fx.Int32(4)
        chunk_safe = (chunk > fx.Int32(0)).select(chunk, fx.Int32(1))
        rhs = l1 - l0 + fx.Int32(17) * chunk_safe
        rhs_pos = (rhs > fx.Int32(0)).select(rhs, fx.Int32(0))
        c2 = chunk_safe << fx.Int32(1)
        rcp2 = fx.Float32(rocdl.rcp(T.f32, c2.to(fx.Float32).ir_value()))
        k0 = (rhs_pos.to(fx.Float32) * rcp2).to(fx.Int32)
        k0 = (k0 < fx.Int32(1)).select(fx.Int32(1), k0)
        k0 = (k0 > fx.Int32(15)).select(fx.Int32(15), k0)
        em0 = fx.Int32((fx.Int64(em) * fx.Int64(k0)) >> fx.Int64(4))
        em1 = em - em0
        c0 = decode_cost_q4(em0, sbm_q4)
        c1 = decode_cost_q4(em1, sbm_q4)
        t0 = l0 + c0
        t1 = l1 + c1
        mk2 = (t0 >= t1).select(t0, t1)
        if mk2 < mk1:
            enc = (
                (r0 & fx.Int32(0x3F))
                | ((r1 & fx.Int32(0x3F)) << fx.Int32(6))
                | ((k0 & fx.Int32(0xF)) << fx.Int32(12))
            )
            dec = fx.Int32(-1) - enc
            add0 = c0
            add1 = c1

    new_rl = (tid == r0).select(
        my_rl + add0,
        (has_two & (tid == r1)).select(my_rl + add1, my_rl),
    )
    return dec, new_rl


@comm_ops.traced
def _decode_undo_one(old_dec, cost1, em, my_rl, tid, sbm_q4):
    """Reverse ``_decode_place_one`` during coordinate descent."""
    res = my_rl
    if old_dec >= fx.Int32(0):
        res = (tid == old_dec).select(my_rl - cost1, my_rl)
    else:
        enc = fx.Int32(-1) - old_dec
        r0 = enc & fx.Int32(0x3F)
        r1 = (enc >> fx.Int32(6)) & fx.Int32(0x3F)
        k0 = (enc >> fx.Int32(12)) & fx.Int32(0xF)
        em0 = fx.Int32((fx.Int64(em) * fx.Int64(k0)) >> fx.Int64(4))
        em1 = em - em0
        c0 = decode_cost_q4(em0, sbm_q4)
        c1 = decode_cost_q4(em1, sbm_q4)
        res = (tid == r0).select(
            my_rl - c0,
            (tid == r1).select(my_rl - c1, my_rl),
        )
    return res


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
    pb: int,
):
    """Decode LPLB solver: smooth Poisson HBM cost, LPT ordering, and adaptive 2-way split."""
    TOTAL_PHY = int(npes * epr)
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
                if (pid >= fx.Int32(0)) & (pid < fx.Int32(TOTAL_PHY)):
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

        # 2a. Single-replica EMA + baseline rank cost.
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
                    cur_s, (old_ema * ema_w + cur_s + ema_half) >> ema_shift
                )
                buf[rs_ema_off + e] = new_ema
                if (new_ema > fx.Int32(0)) & (own >= fx.Int32(0)):
                    comm_ops.atomic_add_lds(
                        lds_base + fx.Int64(own) * fx.Int64(4),
                        decode_cost_q4(new_ema, sbm_q4),
                    )

        # 2b. Multi-replica EMA + cost1.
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
                cur_s, (old_ema * ema_w + cur_s + ema_half) >> ema_shift
            )
            buf[rs_ema_off + e] = new_ema
            cost1 = (new_ema > fx.Int32(0)).select(
                decode_cost_q4(new_ema, sbm_q4), fx.Int32(1)
            )
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_aux + m) * fx.Int64(4), cost1)
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_mk + m) * fx.Int64(4), new_ema)
        fx.barrier()

        # 3. Wave 0 LPT + coordinate-descent solver.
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
                # Descending LPT order for Round 0.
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

        # 4. Parallel flush of M * 16 LUT entries.
        total_mlut = n_multi * fx.Int32(ROUTE_LUT_SLOTS)
        for idx in range(tid, total_mlut, fx.Int32(pb)):
            m = idx >> fx.Int32(4)
            s = idx & fx.Int32(ROUTE_LUT_SLOTS - 1)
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
            buf[rs_lut_off + e * fx.Int32(ROUTE_LUT_SLOTS) + s] = pid

    return step_sum


def _emit_ema_only_update(
    *,
    tid,
    lds_base,
    buf,
    rs_e_log,
    rs_max_rep,
    rs_l2p_off,
    rs_rcnt_off,
    rs_ema_off,
    ema_shift,
    o_phys,
    pb: int,
):
    """Update per-logical-expert EMA from ``o_phys`` without touching LUT (EPLB-only mode)."""
    ema_w = (fx.Int32(1) << ema_shift) - fx.Int32(1)
    safe_sh = (ema_shift > fx.Int32(0)).select(ema_shift - fx.Int32(1), fx.Int32(0))
    ema_half = (ema_shift > fx.Int32(0)).select(fx.Int32(1) << safe_sh, fx.Int32(0))
    for e in range(tid, rs_e_log, fx.Int32(pb)):
        e = fx.Int32(e)
        rc = buf[rs_rcnt_off + e]
        tot = fx.Int32(0)
        for j in range(fx.Int32(0), rc, fx.Int32(1)):
            j = fx.Int32(j)
            pid = buf[rs_l2p_off + e * rs_max_rep + j]
            if pid >= fx.Int32(0):
                tot = tot + fx.Int32(
                    comm_ops.load_i32_lds(
                        lds_base + fx.Int64(o_phys + pid) * fx.Int64(4)
                    )
                )
        cur_s = tot << fx.Int32(4)
        old_ema = buf[rs_ema_off + e]
        new_ema = ((old_ema == fx.Int32(0)) | (ema_shift == fx.Int32(0))).select(
            cur_s, (old_ema * ema_w + cur_s + ema_half) >> ema_shift
        )
        buf[rs_ema_off + e] = new_ema


def _emit_device_entry(
    *,
    tid,
    lds_base,
    arg_state,
    npes: int,
    epr: int,
    arg_p2p_phys,
    arg_expected,
    phys_cnt_stride: int,
    pb: int = 256,
    slot_direct: bool = False,
    default_sbm: int = 64,
    arg_ema_only=None,
    arg_num_passes=None,
):
    """Traced device prologue reading policy from ``state[8..13]`` and dispatching solver."""
    TOTAL_PHY = int(npes * epr)
    PHYS_STRIDE = int(phys_cnt_stride)
    DEFAULT_SBM_Q4 = int(default_sbm) * 16

    buf = ptr_buf_tensor(arg_state, fx.Int32)
    algo_raw = buf[fx.Int32(8)]
    path_algo = fx.Int32(LPLB_ALGO_DECODE if slot_direct else LPLB_ALGO_PREFILL)
    # Resolve "auto" stored in state[8] using the path that called us (slot_direct => decode)
    algo = (algo_raw == fx.Int32(LPLB_ALGO_AUTO)).select(path_algo, algo_raw)
    if const_expr(arg_ema_only is not None):
        algo = (arg_ema_only != fx.Int32(0)).select(fx.Int32(LPLB_ALGO_EMA_ONLY), algo)
    last_algo = (algo == fx.Int32(LPLB_ALGO_EMA_ONLY)).select(path_algo, algo)
    sbm_raw = buf[fx.Int32(12)]
    sbm_q4 = (sbm_raw >= fx.Int32(0)).select(sbm_raw, fx.Int32(DEFAULT_SBM_Q4))
    umask = buf[fx.Int32(9)]
    step_cnt = buf[fx.Int32(7)]

    is_active = algo != fx.Int32(LPLB_ALGO_OFF)
    do_update = is_active & ((step_cnt & umask) == fx.Int32(0))
    # Synchronize all 4 waves after reading buf[7] before tid==0 writes step_cnt + 1.
    fx.barrier()
    if not do_update:
        if is_active & (tid == fx.Int32(0)):
            buf[fx.Int32(RS_HDR_LAST_ALGO)] = last_algo
            buf[fx.Int32(RS_HDR_LAST_SBM_Q4)] = sbm_q4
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

        exp_t = ptr_buf_tensor(arg_expected, fx.Int32)
        if const_expr(slot_direct):
            call_epoch = exp_t[fx.Int32(0)]
        else:
            call_epoch = exp_t[fx.Int32(npes)] // fx.Int32(epr)
        p2p = ptr_buf_tensor(arg_p2p_phys, fx.Int64)
        n_pass = (
            arg_num_passes if const_expr(arg_num_passes is not None) else fx.Int32(1)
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
            comm_ops.store_i32_lds(lds_base + fx.Int64(o_phys + p) * fx.Int64(4), c_sum)
        fx.barrier()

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
                pb=pb,
            )
        elif algo == fx.Int32(LPLB_ALGO_EMA_ONLY):
            _TRACED_EMA_ONLY(
                tid=tid,
                lds_base=lds_base,
                buf=buf,
                rs_e_log=rs_e_log,
                rs_max_rep=rs_max_rep,
                rs_l2p_off=rs_l2p_off,
                rs_rcnt_off=rs_rcnt_off,
                rs_ema_off=rs_ema_off,
                ema_shift=ema_shift,
                o_phys=o_phys,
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
                pb=pb,
            )

        if tid == fx.Int32(0):
            buf[fx.Int32(RS_HDR_LAST_ALGO)] = last_algo
            buf[fx.Int32(RS_HDR_LAST_SBM_Q4)] = sbm_q4
            buf[fx.Int32(7)] = step_cnt + fx.Int32(1)


_TRACED_PREFILL_SOLVE = comm_ops.traced(_emit_prefill_solve)
_TRACED_DECODE_SOLVE = comm_ops.traced(_emit_decode_solve)
_TRACED_EMA_ONLY = comm_ops.traced(_emit_ema_only_update)
_TRACED_DEVICE_ENTRY = comm_ops.traced(_emit_device_entry)


def fast_eplb_update_device(
    tid,
    lds_base,
    arg_state,
    *,
    npes: int,
    epr: int,
    arg_p2p_phys,
    arg_expected,
    phys_cnt_stride: int,
    pb: int = 256,
    slot_direct: bool = False,
    default_sbm: int = 64,
    arg_ema_only=None,
    arg_num_passes=None,
):
    """Inline FlyDSL device entry reading policy from ``route_state[8..13]``."""
    _TRACED_DEVICE_ENTRY(
        tid=tid,
        lds_base=lds_base,
        arg_state=arg_state,
        npes=npes,
        epr=epr,
        arg_p2p_phys=arg_p2p_phys,
        arg_expected=arg_expected,
        phys_cnt_stride=phys_cnt_stride,
        pb=pb,
        slot_direct=slot_direct,
        default_sbm=default_sbm,
        arg_ema_only=arg_ema_only,
        arg_num_passes=arg_num_passes,
    )


@functools.lru_cache(maxsize=None)
def compile_route_state_update(
    *,
    npes: int,
    epr: int,
    phys_cnt_stride: int,
    slot_direct: bool = False,
    default_sbm: int = 64,
):
    """Compile the single-CTA ``MegaMoeOp`` LPLB solver kernel."""
    pb = 256
    lds_ints = min(16000, max(256, fast_eplb_lds_ints(npes, epr)))

    @fx.struct
    class RouteUpdateLds:
        mem: fx.Array[fx.Int32, lds_ints, 16]

    @flyc.kernel(
        name=f"mega_moe_lplb_w{npes}_e{epr}_ps{int(phys_cnt_stride)}_d{int(slot_direct)}_s{int(default_sbm)}",
        known_block_size=[pb, 1, 1],
    )
    def _route_update(
        arg_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_num_passes: fx.Int32,
    ):
        lds_ = fx.SharedAllocator().allocate(RouteUpdateLds).peek()
        lds_base = fx.Int64(fx.ptrtoint(lds_.mem.ptr))
        fast_eplb_update_device(
            fx.thread_idx.x,
            lds_base,
            arg_state,
            npes=npes,
            epr=epr,
            arg_p2p_phys=arg_p2p_phys,
            arg_expected=arg_expected,
            phys_cnt_stride=phys_cnt_stride,
            pb=pb,
            slot_direct=slot_direct,
            default_sbm=default_sbm,
            arg_num_passes=arg_num_passes,
        )

    @flyc.jit
    def launch(
        arg_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_num_passes: fx.Int32,
        stream: fx.Stream,
    ):
        _route_update(
            arg_state,
            arg_p2p_phys,
            arg_expected,
            arg_num_passes,
        ).launch(grid=(1, 1, 1), block=(pb, 1, 1), stream=stream)

    return launch


@functools.lru_cache(maxsize=None)
def compile_fast_eplb_route_kernel():
    """Compile the standalone LUT routing kernel."""
    pb = 256

    @flyc.kernel(name="mega_moe_lplb_route", known_block_size=[pb, 1, 1])
    def _route_lut(
        arg_in_ids: fx.Int64,
        arg_out_ids: fx.Int64,
        arg_state: fx.Int64,
        n_total: fx.Int32,
        topk: fx.Int32,
        rank: fx.Int32,
    ):
        idx = fx.block_idx.x * fx.Int32(pb) + fx.thread_idx.x
        if idx < n_total:
            in_t = ptr_buf_tensor(arg_in_ids, fx.Int32)
            out_t = ptr_buf_tensor(arg_out_ids, fx.Int32)
            st = ptr_buf_tensor(arg_state, fx.Int32)
            tok = idx // topk
            out_t[idx] = fast_eplb_resolve_id(st, in_t[idx], tok, rank=rank)

    @flyc.jit
    def launch(
        arg_in_ids: fx.Int64,
        arg_out_ids: fx.Int64,
        arg_state: fx.Int64,
        n_total: fx.Int32,
        topk: fx.Int32,
        rank: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _route_lut(arg_in_ids, arg_out_ids, arg_state, n_total, topk, rank).launch(
            grid=(grid_x, 1, 1), block=(pb, 1, 1), stream=stream
        )

    return launch


def fast_eplb_route(
    logical_ids: torch.Tensor,
    state: RouteState,
    *,
    rank: int,
    out: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Map ``logical_ids[T, K]`` to physical expert IDs using ``state``'s LUT."""
    if (
        logical_ids.ndim != 2
        or logical_ids.dtype != torch.int32
        or not logical_ids.is_contiguous()
    ):
        raise ValueError("logical_ids must be a contiguous 2D int32 tensor [T, K]")
    if not isinstance(state, RouteState):
        raise TypeError(f"state must be a RouteState, got {type(state).__name__}")
    tokens, topk = int(logical_ids.shape[0]), int(logical_ids.shape[1])
    if out is None:
        out = torch.empty_like(logical_ids)
    n_total = tokens * topk
    if n_total == 0:
        return out
    exe = compile_fast_eplb_route_kernel()
    st = torch.cuda.current_stream(logical_ids.device) if stream is None else stream
    grid_x = (n_total + 255) // 256
    _run_compiled(
        exe,
        fx.Int64(logical_ids.data_ptr()),
        fx.Int64(out.data_ptr()),
        fx.Int64(state.data_ptr()),
        fx.Int32(n_total),
        fx.Int32(topk),
        fx.Int32(int(rank)),
        fx.Int32(grid_x),
        fx.Stream(st.cuda_stream),
    )
    return out
