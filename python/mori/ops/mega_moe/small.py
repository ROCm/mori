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
"""The small-call path of ``MegaMoeOp``: aiter's small-input kernel (quant, dispatch, GEMM1, GEMM2 and
combine in one launch, ``_vendor/small``) on its own cco window.

Every call is one launch with no host work: each rank picks its own token bucket, the
launch protocol (epoch / parity words, double-buffered counters) is the same in every bucket. The window holds
what peers write: token rows and scales, the routes' srcmap and weights, the expert counters, the source flags, the
combine input, the per-token GEMM2 counts and the combine flags. GEMM1's output reuses the op's
``tables.out``. The layout functions here import nothing heavy (the CPU test loads this file alone).
"""

from __future__ import annotations

import inspect
import warnings

#: (world, experts per rank, hidden, inter, topk) of MiniMax M3 at EP8
LAYOUT = (8, 16, 6144, 3072, 4)
#: the layouts the small path supports (config.TABLES): MiniMax M3, DeepSeek V4 Pro and DeepSeek V4.1 Flash at EP8
#: and EP4, Kimi K3 at EP8 (routed experts only)
LAYOUTS = (
    LAYOUT,
    (4, 32, 6144, 3072, 4),
    (8, 48, 7168, 3072, 6),
    (8, 48, 5120, 2304, 6),
    (4, 96, 5120, 2304, 6),
    (4, 96, 7168, 3072, 6),
    (8, 112, 3584, 3072, 16),
)
#: each layout's activation, the one auto turns the path on for (mirrors config.LAYOUT_ACT)
LAYOUT_ACT = dict(zip(LAYOUTS, ("swigluoai",) * 2 + ("silu",) * 4 + ("situv2",)))
#: the layouts whose window has the arrive dispatch's count headers and arrival words (config's ``arrive``)
ARRIVE_LAYOUTS = LAYOUTS[:4]
#: token capacities per rank (aiter's DEFAULT_SMALL_M_MTPRS)
CAPS = (256, 512)
_ALIGN = 256
# pg_touch bits that read the shared expert's weights (the kernel takes them in shared mode only)
_PG_SHARED_BITS = 19
#: aiter's DispatchSlot (mega_moe_small_m.py:97-144); checked against the kernel module's
_SLOT = dict(
    P2P_TOKEN=0,
    P2P_SCALE=1,
    P2P_WEIGHT=2,
    P2P_SRCMAP=3,
    P2P_RUNNING=4,
    P2P_COUNT_DONE=5,
    RUNNING=9,
    COUNT_DONE=10,
    LAUNCH_EPOCH=12,
    WORK_HEAD=13,
    GROUP_DONE=14,
    G2_AQ=16,
    G2_ASCALE=17,
    G2_BQ=18,
    G2_BSCALE=19,
    G2_STIDS=21,
    G2_SWEIGHTS=22,
    G2_P2P_COMB_INP=24,
    G2_CNT=25,
    G2_READY=26,
    FC_CNT=28,
    FC_XDB=29,
    FC_P2P_XDB=30,
    FC_INP=31,
    FC_OUT=32,
    FC_TRECV=33,
    PLAN_NV=34,
    FC_XDB_OFF=35,
    TOKEN_ROWS=36,
    TOKEN_SCALES=37,
    TOK_DONE_OFF=38,
    SH_SYNC=39,
    SH_ACT=40,
    SH_ACT_SCALE=41,
    SEND_CNT=42,
)
_TABLE_SIZE = 43
#: LAUNCH_EPOCH word that holds the last launch's epoch (aiter's entry_slot)
_ENTRY_SLOT = 10
#: peer tables, one [world] i64 row each: (slot, window region)
_P2P = (
    ("P2P_TOKEN", "rows"),
    ("P2P_SCALE", "scales"),
    ("P2P_WEIGHT", "wts"),
    ("P2P_SRCMAP", "srcmap"),
    ("P2P_RUNNING", "running"),
    ("P2P_COUNT_DONE", "count_done"),
    ("G2_P2P_COMB_INP", "comb_inp"),
    ("FC_P2P_XDB", "xdb"),
)


# --- layout and selection (pure) ---------------------------------------------------------------


def small_window_layout(world: int, epr: int, topk: int, hidden: int, cap: int) -> dict:
    """Byte offsets of the small window's regions (256 B aligned, the same on every rank), plus ``total``,
    ``slots`` (fixed slots per expert, ``world * cap``), ``nvm`` and ``meta_rows`` (srcmap / wts words).
    """
    slots = -(-(world * cap) // 64) * 64
    nvm = epr * slots + 256
    meta = nvm + epr * slots  # two parity halves epr * slots apart (aiter SM:2454)
    sizes = (
        ("rows", world * cap * hidden),  # fp8 token rows, row src * cap + token
        ("scales", world * cap * (hidden // 32)),  # their e8m0 scales
        ("srcmap", 4 * meta),
        ("wts", 4 * meta),
        ("running", 4 * 2 * epr * world),  # expert counters, room for local_counts
        ("count_done", 4 * 2 * world),  # source flags
        (
            "comb_inp",
            max(world * cap, cap * topk) * 2 * hidden,
        ),  # aiter's combine_input_numel
        ("tok_done", 4 * 2 * cap),  # per-token GEMM2 counts, two halves
        ("xdb", 8 * world),  # combine flags
    )
    if (world, epr, hidden, topk) in {(a, b, c, e) for a, b, c, _, e in ARRIVE_LAYOUTS}:
        sizes += (
            ("headers", 4 * 2 * world * epr),  # every source's count an expert
            ("arrived", 4 * 2 * epr * slots),  # an arrival word a slot
        )
    lay, off = {}, 0
    for name, n in sizes:
        lay[name] = off
        off += -(-n // _ALIGN) * _ALIGN
    lay.update(total=off, slots=slots, nvm=nvm, meta_rows=meta)
    return lay


#: the regions peers write, in prod_ptr's order (the last two on ARRIVE_LAYOUTS)
_PEER_REGIONS = (
    "rows",
    "scales",
    "wts",
    "srcmap",
    "running",
    "count_done",
    "headers",
    "arrived",
)


def peer_offsets(world: int, epr: int, topk: int, hidden: int, cap: int) -> tuple:
    """The kernel's ``prod_ptr`` value: byte offsets of the regions peers write (the kernel adds a peer's base)."""
    lay = small_window_layout(world, epr, topk, hidden, cap)
    return tuple(lay[r] for r in _PEER_REGIONS if r in lay)


def compile_kwargs(kw: dict) -> dict:
    """A bucket's kwargs as the kernel takes them: ``prod_ptr`` True -> :func:`peer_offsets`."""
    kw = dict(kw)
    if kw.get("prod_ptr") and not isinstance(kw["prod_ptr"], tuple):
        kw["prod_ptr"] = peer_offsets(
            kw["fuse_npes"],
            kw["experts_per_rank"],
            kw["fuse_topk"],
            kw["model_dim"],
            kw["fuse_mtpr"],
        )
    return kw


def peer_ptrs(dc, at: int, world: int) -> list:
    """Address ``at`` of this rank's window memory at every rank, by rank (``dc``: a device communicator of the
    window's communicator; its per-rank stride)."""
    return [at + (p - dc.lsa_rank) * dc.per_rank_size for p in range(world)]


def exchange_words(comm, dc, at: int, words) -> list:
    """Every rank's i32 ``words`` (a tuple a rank, by rank) through the words at window address ``at``, restored
    after; collective, needs no SDMA queue."""
    import torch
    from mori.tensor_utils import from_gpu_ptr

    n = len(words)
    mine = from_gpu_ptr(at, (n,), torch.int32)
    keep = mine.clone()
    mine.copy_(torch.tensor(list(words), dtype=torch.int32, device=mine.device))
    torch.cuda.synchronize()
    comm.barrier()
    got = [
        tuple(from_gpu_ptr(a, (n,), torch.int32).tolist())
        for a in peer_ptrs(dc, at, comm.nranks)
    ]
    comm.barrier()
    mine.copy_(keep)
    torch.cuda.synchronize()
    comm.barrier()
    return got


def small_window_bytes(
    cap: int, world: int = 8, epr: int = 16, topk: int = 4, hidden: int = 6144
) -> int:
    """Bytes of the small window at capacity ``cap`` (0: none)."""
    return small_window_layout(world, epr, topk, hidden, cap)["total"] if cap else 0


def small_supported(*, world, epr, hidden, inter, topk, arch, num_cu, uncached) -> bool:
    """Whether the small path can run: gfx950 with 256 CUs (the kernel splits work over 8 XCDs), a shape of
    :data:`LAYOUTS`, and uncached cco windows (peer stores bypass the writer's L2)."""
    return (
        arch == "gfx950"
        and num_cu == 256
        and (world, epr, hidden, inter, topk) in LAYOUTS
        and bool(uncached)
    )


def _auto_cap(m_max: int) -> int:
    """``small=None``'s capacity on a supported layout: the smallest of :data:`CAPS` that holds ``m_max``, else 0."""
    return next((c for c in CAPS if m_max <= c), 0)


def small_cap_rule(
    small,
    *,
    m_max,
    world,
    epr,
    hidden,
    inter,
    topk,
    act,
    swiglu_limit,
    arch,
    num_cu,
    uncached,
) -> int:
    """The constructor's capacity: ``None`` (auto) = 256 / 512 for ``m_max`` <= 256 / 512 on a supported
    instance with its layout's activation (:data:`LAYOUT_ACT`) and, but for ``"situv2"``, a ``swiglu_limit``, else 0;
    ``0`` = off; ``256`` / ``512`` = explicit (ValueError when unsupported, or with an activation other than the
    layout's and the kernel's own ``"silu"``).
    """
    ok = small_supported(
        world=world,
        epr=epr,
        hidden=hidden,
        inter=inter,
        topk=topk,
        arch=arch,
        num_cu=num_cu,
        uncached=uncached,
    )
    if small is None:
        act_ok = act == LAYOUT_ACT.get((world, epr, hidden, inter, topk))
        if not (ok and act_ok and (swiglu_limit > 0 or act == "situv2")):
            return 0
        return _auto_cap(m_max)
    small = int(small)
    if small == 0:
        return 0
    if small not in CAPS:
        raise ValueError(f"small must be None, 0, 256 or 512, got {small}")
    if not ok:
        raise ValueError(
            f"small={small} needs gfx950 with 256 CUs, (world, experts per rank, hidden, inter, topk) in "
            f"{LAYOUTS} and uncached cco windows; got {arch}, {num_cu} CUs, "
            f"{(world, epr, hidden, inter, topk)}, uncached={bool(uncached)}: pass small=0"
        )
    want = LAYOUT_ACT[(world, epr, hidden, inter, topk)]
    if act not in (want, "silu"):
        raise ValueError(
            f"small={small}: the small path runs {(world, epr, hidden, inter, topk)} with act={want!r}, "
            f"got act={act!r}: pass small=0"
        )
    return small


def small_window_cap(small, *, m_max, world, epr, hidden, topk) -> int:
    """``window_bytes_for``'s capacity: a superset of :func:`small_cap_rule` (it knows no inter, act or
    hardware, so auto counts every :data:`LAYOUTS` shape with ``m_max`` <= 512)."""
    if small is None:
        if (world, epr, hidden, topk) not in {
            (w, e, h, k) for w, e, h, _, k in LAYOUTS
        }:
            return 0
        return _auto_cap(m_max)
    small = int(small)
    return small if small in CAPS else 0


def small_selected(cap: int, m_max: int, max_tokens) -> bool:
    """A call takes the small path iff the instance has one and the EP-wide hint (``m_max`` without one)
    fits it: every input is the same on every rank."""
    return cap > 0 and (m_max if max_tokens is None else max_tokens) <= cap


def _params(f) -> set:
    try:
        return set(inspect.signature(f).parameters)
    except (TypeError, ValueError):
        return set()


# --- the runtime -----------------------------------------------------------------------------


class SmallPath:
    """One small-input runtime of an op: the window, the rank-local protocol words, the dispatch tables and
    the per-bucket launchers (aiter's SmallMRuntime on a cco window).

    ``cap``: token capacity per rank (256 / 512). ``coh``: cache-scope level of the kernel (0 = aiter as is).
    ``kmod``: the kernel module (``_vendor.small.kernel`` by default, or aiter's ``mega_moe_small_m``).
    ``knobs``: compile-kwarg overrides, ``{0: every bucket, bucket: that bucket}``.

    Shared-expert mode (``op.shared_inter``): every launch also computes the rank's shared expert (MXFP8 weights in
    ``w.shared``) and adds it to the routed sum (``_vendor/small/shared_expert.py``); its GEMM1 K split follows the
    dense GEMM's for the call's rows (one kernel per bucket and split). A rank whose rows' dense kernels the tiles do
    not reproduce, or whose token count is in config SH_DENSE_TOKENS, can launch the
    routed-only variant of its bucket (``dense_rows``, ``routed_only``) and add the dense shared expert. MXFP4 shared
    weights (``fp4``): split 1 at every token count (K ascending), their own kernels (``sh_fp4``).
    """

    def __init__(
        self,
        op,
        cap: int,
        coh: int = 0,
        kmod=None,
        knobs: dict | None = None,
    ):
        import torch

        from mori.tensor_utils import from_gpu_ptr

        from ._vendor.small import config as cfg

        own = kmod is None
        if own:
            from ._vendor.small import kernel as kmod
        self.shared = bool(getattr(op, "shared_inter", 0))
        if self.shared and not own:
            raise ValueError("shared-expert mode: the vendored small kernel only")
        self._warned = False
        self.mem = self.win = None
        self._tabs: dict[tuple, torch.Tensor] = {}
        W, E, K, H, NI = op.world_size, op.epr, op.topk, op.hidden, op.inter
        layout = (W, E, H, NI, K)
        if layout not in cfg.LAYOUTS:
            raise ValueError(
                f"the small path needs (world, epr, hidden, inter, topk) in {cfg.LAYOUTS}"
            )
        if cap not in cfg.caps(layout):
            raise ValueError(f"cap must be one of {cfg.caps(layout)}, got {cap}")
        if op.num_cu != 256:
            raise ValueError(f"the small kernel needs 256 CUs, got {op.num_cu}")
        slot = getattr(kmod, "DispatchSlot", None)
        if slot is not None and (
            any(
                k not in slot.__members__ or int(slot[k]) != v for k, v in _SLOT.items()
            )
            or getattr(kmod, "DISPATCH_TABLE_SIZE", _TABLE_SIZE) != _TABLE_SIZE
        ):
            raise RuntimeError(
                "the kernel module's DispatchSlot differs from small.py's"
            )
        # mori's table words (prod_ptr peer bases, g1_sk scratch, test stamps): none shared, none of aiter's slots
        self._peer_slots = tuple(getattr(kmod, "PEER_BASE_SLOTS", ()))
        mine = [*self._peer_slots] + [
            getattr(kmod, n) for n in ("G1_SK_SLOT", "STAMP_SLOT") if hasattr(kmod, n)
        ]
        used = {int(s) for s in slot} if slot is not None else set(_SLOT.values())
        if len(set(mine)) != len(mine) or used & set(mine):
            raise RuntimeError(f"the kernel module's extra table words overlap: {mine}")
        self.op, self.cap, self.coh, self.kmod = op, int(cap), int(coh), kmod
        self.rank, self.device = op.rank, op.device
        self._run = getattr(kmod, "_run_compiled", None)
        if self._run is None:
            from ._vendor.tensor_shim import _run_compiled as run

            self._run = run

        # compile kwargs per bucket; alpha / coh / W2-as-args only where the kernel takes them
        params = _params(kmod.compile_mega_moe_stage1)
        extra = {}
        if "swiglu_alpha" in params:
            extra["swiglu_alpha"] = float(op.swiglu_alpha)
        elif op.act != "silu" and abs(float(op.swiglu_alpha) - 1.702) > 1e-6:
            raise ValueError("this small kernel has swiglu_alpha 1.702 baked in")
        if "coh" in params:
            extra["coh"] = self.coh
        elif self.coh:
            raise ValueError(f"coh={self.coh}: this small kernel has no coh levels")
        if getattr(op, "situ_betas", None):
            extra["situ_betas"] = op.situ_betas
        self._w2_args = "w2_args" in params
        if self._w2_args:
            extra["w2_args"] = True  # W2, W2-scale and output pointers after i32_rank
        knobs = knobs or {}
        # the front rows under the knobs, for a kernel module that takes them
        front = cfg.front_rows(layout, self.shared)
        if any(k not in params for r in front.values() for k in r):
            front = {}
        self._cfg_layout = layout  # (world, epr, hidden, inter, topk); self.layout is the window layout
        self._sh_dense = cfg.SH_DENSE_TOKENS.get(layout, ())
        self.buckets = cfg.buckets(self.cap, layout, shared=self.shared)
        self._nearest = cfg.nearest_token_bucket
        self._kw = {}
        sh_drop = set()
        if self.shared:
            sh_keys = cfg.SH_AITER_KEYS.get(tuple(layout), {})
            sh_drop = {(b, k) for b, keys in sh_keys.items() for k in keys}
        self._ro_kw = {}
        for b in self.buckets:
            kw = cfg.kernel_kwargs(
                self.cap,
                b,
                swiglu_limit=op.swiglu_limit or 0.0,
                act=op.act,
                num_cu=op.num_cu,
                layout=layout,
            )
            row = cfg.TABLES[layout][1][self.cap][
                cfg._extra(self.cap, layout).get(b, b)
            ]

            def _drop(keys):
                for k in {k for bb, k in keys if bb in (0, b) and k in kw}:
                    if k in row:
                        kw[k] = row[k]
                    else:
                        kw.pop(k)

            if not self.coh:
                # the lean fences need written-through window stores (coh >= 1)
                kw.update(cfg.coh0_kwargs(kw))
            # mori's knobs: the vendored kernel takes every one; another module (aiter's) its own only
            missing = [
                k for k in cfg.EXTRA_KWARGS if k in kw and params and k not in params
            ]
            if missing and own:
                raise RuntimeError(
                    f"the vendored small kernel lacks config's kwargs {missing}"
                )
            for k in missing:
                kw.pop(k)
            ov = {
                **front.get(0, {}),
                **front.get(b, {}),
                **knobs.get(0, {}),
                **knobs.get(b, {}),
            }
            if self.shared:
                # the routed row's rank-local keys, for the bucket's routed-only variant
                ro = {
                    **kw,
                    **cfg.SH_ROUTED_ROWS.get(layout, {}).get(self.cap, {}).get(b, {}),
                }
                self._ro_kw[b] = {k: ov.get(k, ro.get(k)) for k in cfg.SH_ROUTED_KEYS}
                _drop(sh_drop)
                kw.update(
                    cfg.shared_kwargs(
                        b,
                        num_dispatch_cu=kw["num_dispatch_cu"],
                        layout=layout,
                        cap=self.cap,
                    )
                )
                sh_kw = cfg.SH_KWARGS.get(tuple(layout), {}).get(b, {})
                kw.update({k: v for k, v in sh_kw.items() if own or k in params})
            kw.update(ov)
            # a knob set for the routed instance does not reach a shared one's refused keys
            _drop({(bb, k) for bb, k in sh_drop if k in cfg.SH_REFUSED_KEYS})
            kw.update(extra)
            if getattr(op, "comb_rows", "fp8") == "bf16":
                # comb_rows="bf16": no rank returns fp8 rows
                kw["bf16_rows_always"] = True
            cfg.check_kwargs(self.cap, b, kw, layout, shared=self.shared)
            self._kw[b] = kw
        proto = {cfg.protocol(kw) for kw in self._kw.values()}
        if len(proto) != 1:
            raise ValueError(
                f"knobs: the buckets disagree on the launch protocol: {proto}"
            )
        self.local_counts = bool(next(iter(proto))[3])
        self._launchers: dict = {}
        # the second output's units (op.shared_hidden): {bucket: ((tokens up to, SideSpec, side_take), ..)}
        self._side = {}
        if getattr(op, "shared_hidden", 0) and own:
            from .shared_bf16 import RingTile, SideSpec

            rows = cfg.SIDE_ROWS.get(tuple(layout), {})
            for b in self.buckets:
                self._side[b] = []
                for top, *tiles, take in (
                    knobs.get(b, {}).get("side", rows.get(b)) or ()
                ):
                    tiles = (RingTile(*t) if t else None for t in tiles)
                    spec = SideSpec(int(op.shared_hidden), int(op._sh2.inter), *tiles)
                    # units by index: the workgroups that send no token
                    grid, prod = (
                        self._kw[b][k] for k in ("grid_mult", "num_dispatch_cu")
                    )
                    free = grid * self._kw[b]["num_cu"] - 1 - min(top, prod)
                    units = [spec.units(a, top) for a in (True, False) if spec.tile(a)]
                    assert take or max(units) <= free
                    op._sh2.fit(top, spec.g1, spec.g2)
                    self._side[b].append((top, spec, take))
                self._kw[b].pop("side", None)

        lay = self.layout = small_window_layout(W, E, K, H, self.cap)
        nvm = lay["nvm"]
        # GEMM1's output is dense by m-tile: at most W * T_max * K + E * 64 rows, in the op's tables.out
        rows = W * min(self.cap, op.max_tok) * K + E * 64
        if op.tables.nvm < rows:
            raise RuntimeError(
                f"tables.out holds {op.tables.nvm} rows, the small path needs {rows}"
            )
        blocks = -(-nvm // 64)
        assert -(-(W * self.cap * K) // 32) + E <= blocks
        dev = self.device
        i32 = dict(dtype=torch.int32, device=dev)
        comm, dc = op.comm, op.dev_comm
        try:
            self.mem = comm.alloc_mem(lay["total"])
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            base = self.mem.ptr
            from_gpu_ptr(base, (self.mem.size,), torch.uint8).zero_()

            def u8(name, n):
                return from_gpu_ptr(base + lay[name], (n,), torch.uint8)

            # kernel args: token rows / scales of every source (TOKEN_ROWS = TOKEN_SCALES = 0)
            self.rows = (
                u8("rows", W * self.cap * H)
                .view(torch.float8_e4m3fn)
                .view(W * self.cap, H)
            )
            self.scales = (
                u8("scales", W * self.cap * H // 32)
                .view(torch.int32)
                .view(W * self.cap, H // 128)
            )
            # views for host-side checks
            meta = lay["meta_rows"]
            self.srcmap = u8("srcmap", 4 * meta).view(torch.int32)
            self.wts = u8("wts", 4 * meta).view(torch.float32)
            self.running = u8("running", 4 * 2 * E * W).view(torch.int32)
            # rank-local protocol words (aiter SM:2390-2435)
            self.launch_epoch = torch.zeros(11, **i32)
            # (8 x 16 words a XCD; then the g1_hand position masks, 8 x 16 words)
            self.work_head = torch.zeros(2 * 8 * 16, **i32)
            self.group_done = torch.zeros(1, **i32)
            self.g2_cnt = torch.zeros(blocks, **i32)
            self.g2_ready = torch.zeros(blocks, **i32)
            self.plan_nv = torch.zeros(1, dtype=torch.int64, device=dev)
            self.send_cnt = torch.zeros(W * E + 1, **i32)
            # plan_fast's per-XCD plan records (table word SH_SYNC); shared mode: the shared sync words, then them
            self.plan_rec = torch.zeros(
                max(
                    getattr(
                        kmod, "SH_SYNC_BYTES" if self.shared else "PLAN_REC_BYTES", 0
                    )
                    // 4,
                    1,
                ),
                **i32,
            )
            self.sh_bufs = ()
            if self.shared:
                # x's MXFP8 rows and scales (the kernel quantizes them), the activation and its scales (m-tile
                # padded); rank-local, outside the window
                pad = -(-self.cap // 128) * 128
                NS = op.shared_inter
                self.sh_bufs = tuple(
                    torch.zeros(n, dtype=torch.uint8, device=dev)
                    for n in (
                        self.cap * H,
                        self.cap * H // 32,
                        pad * NS,
                        pad * NS // 32,
                    )
                )
            self.parity = torch.zeros(1, **i32)
            self.expected = torch.zeros(2, **i32)
            self.fc_cnt = torch.zeros(1, **i32)
            self.trecv = torch.zeros(1, **i32)
            # T = 0 launches this 1-row stand-in with invalid ids (the kernel reads row 0 first)
            self._idle = (
                torch.zeros((1, H), dtype=torch.bfloat16, device=dev),
                torch.zeros((1, K), dtype=torch.float32, device=dev),
                torch.full((1, K), op.experts, **i32),
            )
            # peer offsets by the window's per-rank stride (as op.p2p_comb)
            peer = peer_ptrs(dc, 0, W)
            self.p2p = torch.tensor(
                [[base + lay[r] + d for d in peer] for _, r in _P2P],
                dtype=torch.int64,
                device=dev,
            )
            t = [0] * max([_TABLE_SIZE] + [s + 1 for s in self._peer_slots])
            if self.shared:
                t[_SLOT["SH_ACT"]] = self.sh_bufs[2].data_ptr()
                t[_SLOT["SH_ACT_SCALE"]] = self.sh_bufs[3].data_ptr()
            for i, (s, _) in enumerate(_P2P):
                t[_SLOT[s]] = self.p2p[i].data_ptr()
            # prod_ptr: the peers' window bases
            for p, s in enumerate(self._peer_slots[:W]):
                t[s] = base + peer[p]
            for s, v in (
                ("RUNNING", base + lay["running"]),
                ("COUNT_DONE", base + lay["count_done"]),
                ("LAUNCH_EPOCH", self.launch_epoch),
                ("WORK_HEAD", self.work_head),
                ("GROUP_DONE", self.group_done),
                ("G2_CNT", self.g2_cnt),
                ("G2_READY", self.g2_ready),
                ("PLAN_NV", self.plan_nv),
                ("SEND_CNT", self.send_cnt),
                ("SH_SYNC", self.plan_rec),
                ("G2_AQ", op.tables.out),
                ("G2_ASCALE", op.tables.out_scale),
                ("G2_STIDS", base + lay["srcmap"]),
                ("G2_SWEIGHTS", base + lay["wts"]),
                ("FC_CNT", self.fc_cnt),
                ("FC_XDB", base + lay["xdb"]),
                ("FC_INP", base + lay["comb_inp"]),
                ("FC_TRECV", self.trecv),
                ("FC_XDB_OFF", self.rank * 8),
                ("TOKEN_ROWS", 0),
                ("TOKEN_SCALES", 0),
                ("TOK_DONE_OFF", lay["tok_done"] - lay["comb_inp"]),
            ):
                t[_SLOT[s]] = v if isinstance(v, int) else v.data_ptr()
            # mori g1_sk: the K-split scratch of the largest split factor, at its unused table word
            sk = max(int(kw.get("g1_sk", 0) or 0) for kw in self._kw.values())
            self.g1_sk_buf = None
            if sk > 1:
                self.g1_sk_buf = torch.zeros(
                    kmod.g1_sk_scratch_bytes(sk), dtype=torch.uint8, device=dev
                )
                t[kmod.G1_SK_SLOT] = self.g1_sk_buf.data_ptr()
            self._template = t
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self.close()
            raise

    # --- per call ------------------------------------------------------------------------------

    def bucket(self, tokens: int) -> int:
        """This rank's token bucket for a call of ``tokens`` (an idle rank takes bucket 1's kernel)."""
        return self._nearest(max(int(tokens), 1), self.buckets)

    def kwargs(self, bucket: int) -> dict:
        return dict(self._kw[bucket])

    def side_row(self, tokens: int) -> tuple | None:
        """(tokens up to, SideSpec, side_take) of a launch for ``tokens`` rows that computes the second output's GEMMs, or its
        GEMM2, too; None: they are launches of their own."""
        rows = self._side.get(self.bucket(tokens), ())
        return next((r for r in rows if tokens <= r[0]), None)

    def _launcher(
        self, bucket: int, ksplit: int = 0, fp4: bool = False, side: tuple | None = None
    ):
        key = (bucket, ksplit, fp4, side)
        f = self._launchers.get(key)
        if f is None:
            from ._vendor.small import config as cfg

            kw = dict(self._kw[bucket])
            if self.shared and not ksplit:
                # the routed-only variant of a shared bucket: the runtime's protocol, the routed row's rank-local
                # keys, none of the shared units' keys; plan records past the shared sync words
                for k in cfg.SH_ONLY_KWARGS:
                    kw.pop(k, None)
                for k, v in self._ro_kw[bucket].items():
                    if v is None:
                        kw.pop(k, None)
                    else:
                        kw[k] = v
                pg = int(kw.pop("pg_touch", 0)) & ~_PG_SHARED_BITS
                if pg:
                    kw["pg_touch"] = pg
                if int(kw.get("plan_fast", 0)) & 1:
                    kw["sh_rec"] = True
                cfg.check_kwargs(self.cap, bucket, kw, self._cfg_layout, shared=True)
            if ksplit:
                kw["v41_shared"] = ksplit
                kw.update(
                    cfg.shared_kwargs(
                        bucket,
                        ksplit,
                        num_dispatch_cu=kw["num_dispatch_cu"],
                        layout=self._cfg_layout,
                        cap=self.cap,
                    )
                )
                if fp4:
                    kw["sh_fp4"] = True
                elif ksplit == 1:
                    tall = cfg.SH_TALL_ROWS.get(tuple(self._cfg_layout), {})
                    kw.update(tall.get(bucket, {}))
            if side:
                kw["side"], kw["side_take"] = side[1:]
            f = self._launchers[key] = self.kmod.compile_mega_moe_stage1(
                **compile_kwargs(kw)
            )
        return f

    def _dense_ksplit(self, tokens: int) -> int | None:
        """The K split that gives ``tokens`` rows the dense shared expert's bits (``shared_split``: 0 none, None no
        AITER)."""
        from ._vendor.small import config as cfg
        from ._vendor.small.shared_expert import shared_split

        key = cfg.SH_FORMAT.get(tuple(self._cfg_layout), ("1x32", 32))[0]
        return shared_split(
            max(int(tokens), 1), self.op.hidden, self.op.shared_inter, key
        )

    def ksplit(self, tokens: int, fp4: bool = False) -> int:
        """Shared-expert mode: the call's GEMM1 K split (that of the dense gate_up GEMM for its rows, by the layout's
        SH_FORMAT key; 1 where none is known; MXFP4 ``fp4``: 1); 0 without the shared expert.
        """
        if not self.shared:
            return 0
        return 1 if fp4 else self._dense_ksplit(tokens) or 1

    def dense_rows(self, tokens: int, fp4: bool = False) -> bool:
        """Shared-expert mode, MXFP8 shared weights (an MXFP4 one, ``fp4``, always fuses): whether a rank with
        ``tokens`` rows runs the routed-only variant and the dense shared expert (given one): its rows take dense
        kernels the tiles do not reproduce (bit for bit), or ``tokens`` is in the layout's
        SH_DENSE_TOKENS."""
        if not (self.shared and tokens) or fp4:
            return False
        t = int(tokens)
        return self._dense_ksplit(t) == 0 or any(
            lo <= t <= hi for lo, hi in self._sh_dense
        )

    def warm_tokens(
        self, hint: int, routed_only: bool = False, fp4: bool = False
    ) -> list:
        """One token count per kernel variant a call of at most ``hint`` tokens can launch (bucket, K split, second output);
        ``routed_only``: per routed-only variant the ``dense_rows`` calls launch.
        """
        first = {}
        for t in range(1, hint + 1):
            b = self.bucket(t)
            if not routed_only:
                first.setdefault((b, self.ksplit(t, fp4), self.side_row(t)), t)
            elif self.dense_rows(t, fp4):
                first.setdefault(b, t)
        return sorted(first.values())

    def table(self, out_ptr: int, w):
        """The dispatch table: one for every call when W2 and the output are launch arguments, else one per output
        buffer and W2, built on first, eager use."""
        import torch

        key = () if self._w2_args else (out_ptr, w.w2.data_ptr(), w.w2_scale.data_ptr())
        tab = self._tabs.get(key)
        if tab is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MegaMoeOp small path: with this kernel a new out= needs one eager call before graph capture"
                )
            t = list(self._template)
            if not self._w2_args:
                t[_SLOT["FC_OUT"]] = out_ptr
                t[_SLOT["G2_BQ"]], t[_SLOT["G2_BSCALE"]] = key[1], key[2]
            tab = self._tabs[key] = torch.tensor(
                t, dtype=torch.int64, device=self.device
            )
        return tab

    def __call__(
        self,
        x,
        topk_weights,
        topk_ids,
        tokens: int,
        w,
        out_ptr: int,
        stream=None,
        routed_only: bool = False,
        side=None,
    ) -> None:
        """One launch: this rank's ``tokens`` rows of ``x`` / ``topk_ids`` / ``topk_weights`` (checked by the
        op), weights ``w`` (MegaMoeWeights), the combined bf16 rows to ``out_ptr`` ([tokens, hidden]).
        ``routed_only``: shared-expert mode, this rank's routed sum only (its bucket's routed-only variant). ``side``: the
        second output's (x, W1, activation rows, W2, output) tensors, computed by this launch (:meth:`side_row`).
        """
        import flydsl.expr as fx
        import torch

        if tokens == 0:
            x, topk_weights, topk_ids = self._idle
        fp4 = self.shared and getattr(w.shared, "fmt", "mxfp8") == "mxfp4"
        ks = 0 if routed_only else self.ksplit(tokens, fp4)
        if ks and not fp4 and not self._warned and self._dense_ksplit(tokens) == 0:
            self._warned = True
            warnings.warn(
                f"shared expert: AITER's dense kernels for {int(tokens)} rows are not ones the fused tiles reproduce; "
                "this call fuses at K split 1, not bit for bit the dense path (pass shared_dense= to run it)",
                stacklevel=3,
            )
        launch = self._launcher(
            self.bucket(tokens),
            ks,
            bool(ks) and fp4,
            None if side is None else self.side_row(tokens),
        )
        tab = self.table(out_ptr, w)
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        args = [
            self.op.tables.out,
            self.rows,
            w.w1,
            self.scales,
            w.w1_scale,
            self.op.tables.out_scale,
            fx.Int64(tab.data_ptr()),
            fx.Int32(tokens),
            fx.Int64(x.data_ptr()),
            fx.Int64(topk_ids.data_ptr()),
            fx.Int64(topk_weights.data_ptr()),
            fx.Int64(self.parity.data_ptr()),
            fx.Int64(self.expected.data_ptr()),
            fx.Int32(self.rank),
        ]
        if ks:
            sw = w.shared
            args += [
                fx.Int64(t.data_ptr())
                for t in (*self.sh_bufs[:2], sw.w1, sw.w1_scale, sw.w2, sw.w2_scale)
            ]
        if side is not None:
            args += [fx.Int64(t.data_ptr()) for t in side]
        if self._w2_args:
            args += [
                fx.Int64(w.w2.data_ptr()),
                fx.Int64(w.w2_scale.data_ptr()),
                fx.Int64(out_ptr),
            ]
        self._run(launch, *args, fx.Stream(st.cuda_stream))

    def meta_half(self) -> int:
        """srcmap / wts / counter half of the last launch (its epoch's parity). Syncs."""
        return int(self.launch_epoch[_ENTRY_SLOT].item()) & 1

    def close(self) -> None:
        """Release the window. Idempotent; synchronise first if a call may still be in flight."""
        self._tabs.clear()
        self._launchers.clear()
        for h in (self.win, self.mem):
            if h is not None:
                h.close()
        self.win = self.mem = None


__all__ = [
    "LAYOUT",
    "LAYOUTS",
    "LAYOUT_ACT",
    "SmallPath",
    "exchange_words",
    "peer_ptrs",
    "small_cap_rule",
    "small_selected",
    "small_window_bytes",
    "small_window_cap",
    "small_window_layout",
]
