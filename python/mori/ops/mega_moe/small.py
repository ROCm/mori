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
combine in one launch, ``_vendor/small``) on one extra cco window.

Every call is one launch with no host work: each rank picks its own token bucket, the launch protocol
(epoch / parity words, double-buffered counters) is the same in every bucket. The window holds what peers
write: token rows and scales, the routes' srcmap and weights, the expert counters, the source flags, the
combine input, the per-token GEMM2 counts and the combine flags. GEMM1's output reuses the op's
``tables.out``. The layout functions here import nothing heavy (the CPU test loads this file alone).
"""

from __future__ import annotations

import inspect
import os

#: (world, experts per rank, hidden, inter, topk) the small path supports (MiniMax M3 / M3.1 Flash at EP8)
LAYOUT = (8, 16, 6144, 3072, 4)
#: token capacities per rank (aiter's DEFAULT_SMALL_M_MTPRS)
CAPS = (256, 512)
_ALIGN = 256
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
    lay, off = {}, 0
    for name, n in sizes:
        lay[name] = off
        off += -(-n // _ALIGN) * _ALIGN
    lay.update(total=off, slots=slots, nvm=nvm, meta_rows=meta)
    return lay


#: the regions peers write, in prod_ptr's order
_PEER_REGIONS = ("rows", "scales", "wts", "srcmap", "running", "count_done")


def peer_offsets(world: int, epr: int, topk: int, hidden: int, cap: int) -> tuple:
    """The kernel's ``prod_ptr`` value: byte offsets of the regions peers write (the kernel adds a peer's base)."""
    lay = small_window_layout(world, epr, topk, hidden, cap)
    return tuple(lay[r] for r in _PEER_REGIONS)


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


def small_window_bytes(
    cap: int, world: int = 8, epr: int = 16, topk: int = 4, hidden: int = 6144
) -> int:
    """Bytes of the small window at capacity ``cap`` (0: none)."""
    return small_window_layout(world, epr, topk, hidden, cap)["total"] if cap else 0


def small_from_env(small):
    """``MM_SMALL=auto|0|256|512`` overrides ``small`` (set it alike on every rank)."""
    v = os.environ.get("MM_SMALL", "").strip()
    if not v:
        return small
    return None if v == "auto" else int(v)


def small_supported(*, world, epr, hidden, inter, topk, arch, num_cu, uncached) -> bool:
    """Whether the small path can run: gfx950 with 256 CUs (the kernel splits work over 8 XCDs), the M3 EP8
    shape, and uncached cco windows (peer stores bypass the writer's L2)."""
    return (
        arch == "gfx950"
        and num_cu == 256
        and (world, epr, hidden, inter, topk) == LAYOUT
        and bool(uncached)
    )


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
    swigluoai instance, else 0; ``0`` = off; ``256`` / ``512`` = explicit (ValueError when unsupported).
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
        if not (ok and act == "swigluoai" and swiglu_limit > 0):
            return 0
        return 256 if m_max <= 256 else 512 if m_max <= 512 else 0
    small = int(small)
    if small == 0:
        return 0
    if small not in CAPS:
        raise ValueError(f"small must be None, 0, 256 or 512, got {small}")
    if not ok:
        raise ValueError(
            f"small={small} needs gfx950 with 256 CUs, (world, experts per rank, hidden, inter, topk) == "
            f"{LAYOUT} and uncached cco windows; got {arch}, {num_cu} CUs, "
            f"{(world, epr, hidden, inter, topk)}, uncached={bool(uncached)}: pass small=0"
        )
    return small


def small_window_cap(small, *, m_max, world, epr, hidden, topk) -> int:
    """``window_bytes_for``'s capacity: a superset of :func:`small_cap_rule` (it knows no inter, act or
    hardware, so auto counts every M3-shaped instance with ``m_max`` <= 512)."""
    if small is None:
        if (world, epr, hidden, topk) != (LAYOUT[0], LAYOUT[1], LAYOUT[2], LAYOUT[4]):
            return 0
        return 256 if m_max <= 256 else 512 if m_max <= 512 else 0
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
    ``kmod``: the kernel module (``_vendor.small.kernel`` by default; aiter's ``mega_moe_small_m`` in the
    probe). ``knobs``: compile-kwarg overrides, ``{0: every bucket, bucket: that bucket}``.
    """

    def __init__(
        self, op, cap: int, coh: int = 0, kmod=None, knobs: dict | None = None
    ):
        import torch

        from mori.tensor_utils import from_gpu_ptr

        from ._vendor.small import config as cfg

        own = kmod is None
        if own:
            from ._vendor.small import kernel as kmod
        self.mem = self.win = self.ag_dev_comm = None
        self._tabs: dict[tuple, torch.Tensor] = {}
        W, E, K, H, NI = op.world_size, op.epr, op.topk, op.hidden, op.inter
        if (W, E, H, NI, K) != tuple(cfg.LAYOUT):
            raise ValueError(
                f"the small path needs (world, epr, hidden, inter, topk) == {cfg.LAYOUT}"
            )
        if cap not in cfg.KERNEL_KWARGS:
            raise ValueError(
                f"cap must be one of {tuple(cfg.KERNEL_KWARGS)}, got {cap}"
            )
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
        # mori's table words (prod_ptr peer bases, g1_sk scratch, test stamps, ag slots): none shared
        self._peer_slots = tuple(getattr(kmod, "PEER_BASE_SLOTS", ()))
        self._ag_dc_slot = getattr(kmod, "AG_DEV_COMM_SLOT", None)
        self._ag_ep_slot = getattr(kmod, "AG_EPOCH_SLOT", None)
        self._rt_slots = tuple(
            getattr(kmod, n)
            for n in (
                "RT_W_SLOT",
                "RT_BIAS_SLOT",
                "RT_PART_SLOT",
                "RT_SYNC_SLOT",
                "RT_WIN_SLOT",
            )
            if hasattr(kmod, n)
        )
        mine = [*self._peer_slots, *self._rt_slots] + [
            getattr(kmod, n)
            for n in ("G1_SK_SLOT", "STAMP_SLOT", "AG_DEV_COMM_SLOT", "AG_EPOCH_SLOT")
            if hasattr(kmod, n)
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
        self._w2_args = "w2_args" in params
        if self._w2_args:
            extra["w2_args"] = True  # W2, W2-scale and output pointers after i32_rank
        knobs = knobs or {}
        self.buckets = cfg.buckets(self.cap)
        self._nearest = cfg.nearest_token_bucket
        self._kw = {}
        for b in self.buckets:
            kw = cfg.kernel_kwargs(
                self.cap,
                b,
                swiglu_limit=op.swiglu_limit or 0.0,
                act=op.act,
                num_cu=op.num_cu,
            )
            if not self.coh:
                # the lean fences need written-through window stores (coh >= 1)
                kw.update(cfg.coh0_kwargs(kw))
            # mori's knobs: the vendored kernel takes every one; another module (aiter's, in the probe) its own only
            missing = [
                k for k in cfg.EXTRA_KWARGS if k in kw and params and k not in params
            ]
            if missing and own:
                raise RuntimeError(
                    f"the vendored small kernel lacks config's kwargs {missing}"
                )
            for k in missing:
                kw.pop(k)
            kw.update(knobs.get(0, {}))
            kw.update(knobs.get(b, {}))
            kw.update(extra)
            cfg.check_kwargs(self.cap, b, kw)
            self._kw[b] = kw
        proto = {cfg.protocol(kw) for kw in self._kw.values()}
        if len(proto) != 1:
            raise ValueError(
                f"knobs: the buckets disagree on the launch protocol: {proto}"
            )
        self.local_counts = bool(next(iter(proto))[3])
        self._launchers: dict = {}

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
            if self._ag_dc_slot is not None:
                from mori.cco import CCODevCommRequirements, GDA_CONNECTION_NONE

                ag_reqs = CCODevCommRequirements()
                ag_reqs.gda_connection_type = GDA_CONNECTION_NONE
                ag_reqs.gda_signal_count = 0
                ag_reqs.gda_counter_count = 0
                ag_reqs.sdma_queue_count = 1
                self.ag_dev_comm = comm.create_dev_comm(ag_reqs)
            self.ag_epoch = torch.zeros(1, **i32)
            self.ag_ready = torch.zeros(1, **i32)
            self.rt_part = torch.zeros(
                -(-self.cap // 16) * 16 * 12 * (W * E), dtype=torch.float32, device=dev
            )
            self.rt_sync = torch.zeros(4, **i32)
            self._rt_w = self._rt_bias = None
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
            # Contiguous interleaved [row (H) | scale (H//32)] views over the same rows+scales region
            assert (
                lay["scales"] == lay["rows"] + W * self.cap * H
            ), "rows and scales must be adjacent"
            packed_total = W * self.cap * (H + H // 32)
            self.packed_rows = from_gpu_ptr(
                base + lay["rows"], (packed_total,), torch.uint8
            ).view(torch.float8_e4m3fn)
            self.packed_scales = from_gpu_ptr(
                base + lay["rows"] + H, (packed_total - H,), torch.uint8
            ).view(torch.int32)
            # views for audits
            meta = lay["meta_rows"]
            self.srcmap = u8("srcmap", 4 * meta).view(torch.int32)
            self.wts = u8("wts", 4 * meta).view(torch.float32)
            self.running = u8("running", 4 * 2 * E * W).view(torch.int32)
            self.count_done = u8("count_done", 4 * 2 * W).view(torch.int32)
            self.tok_done = u8("tok_done", 4 * 2 * self.cap).view(torch.int32)
            self.xdb = u8("xdb", 8 * W).view(torch.int64)
            # rank-local protocol words (aiter SM:2390-2435)
            self.launch_epoch = torch.zeros(11, **i32)
            self.work_head = torch.zeros(8 * 16, **i32)
            self.group_done = torch.zeros(1, **i32)
            self.g2_cnt = torch.zeros(blocks, **i32)
            self.g2_ready = torch.zeros(blocks, **i32)
            self.plan_nv = torch.zeros(1, dtype=torch.int64, device=dev)
            self.send_cnt = torch.zeros(W * E + 1, **i32)
            # plan_fast's per-XCD plan records (table word SH_SYNC, unused without the shared expert)
            self.plan_rec = torch.zeros(
                max(getattr(kmod, "PLAN_REC_BYTES", 0) // 4, 1), **i32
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
            # peer addresses by the window's per-rank stride (as op.p2p_comb)
            peer = [(p - dc.lsa_rank) * dc.per_rank_size for p in range(W)]
            self.p2p = torch.tensor(
                [[base + lay[r] + d for d in peer] for _, r in _P2P],
                dtype=torch.int64,
                device=dev,
            )
            t = [0] * max(
                [_TABLE_SIZE]
                + [s + 1 for s in self._peer_slots]
                + [s + 1 for s in self._rt_slots]
                + (
                    [self._ag_dc_slot + 1, self._ag_ep_slot + 1]
                    if self._ag_dc_slot is not None
                    else []
                )
            )
            if self._ag_dc_slot is not None:
                t[self._ag_dc_slot] = self.ag_dev_comm.ptr
                t[self._ag_ep_slot] = self.ag_epoch.data_ptr()
            if len(self._rt_slots) == 5:
                t[self._rt_slots[2]] = self.rt_part.data_ptr()
                t[self._rt_slots[3]] = self.rt_sync.data_ptr()
                t[self._rt_slots[4]] = self.win.handle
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
            # mori g1_sk (role C): the K-split scratch of the largest split factor, at its unused table word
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

    def bind_router(self, router_w, router_bias) -> None:
        """Bind M3 router gate weight bf16 [128, 6144] and bias fp32 [128] for single-launch fused calls."""
        self._rt_w, self._rt_bias = router_w.contiguous(), router_bias.contiguous()
        self._template[self._rt_slots[0]] = self._rt_w.data_ptr()
        self._template[self._rt_slots[1]] = self._rt_bias.data_ptr()
        self._tabs.clear()

    def _launcher(self, bucket: int, pre_rows: bool = False, fuse_router: int = 0):
        key = (bucket, bool(pre_rows), int(fuse_router))
        f = self._launchers.get(key)
        if f is None:
            kw = compile_kwargs(self._kw[bucket])
            if pre_rows:
                kw["pre_rows"] = True
            if fuse_router:
                kw["fuse_router"] = int(fuse_router)
            f = self._launchers[key] = self.kmod.compile_mega_moe_stage1(**kw)
        return f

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
        pre_rows: bool = False,
        fuse_router: int = 0,
    ) -> None:
        """One launch: this rank's ``tokens`` rows of ``x`` / ``topk_ids`` / ``topk_weights`` (checked by the
        op), weights ``w`` (MegaMoeWeights), the combined bf16 rows to ``out_ptr`` ([tokens, hidden]).
        """
        import flydsl.expr as fx
        import torch

        if tokens == 0:
            x, topk_weights, topk_ids = self._idle
        launch = self._launcher(
            self.bucket(tokens), pre_rows=pre_rows, fuse_router=fuse_router
        )
        tab = self.table(out_ptr, w)
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        rows_arg = self.packed_rows if fuse_router == 2 else self.rows
        scales_arg = self.packed_scales if fuse_router == 2 else self.scales
        args = [
            self.op.tables.out,
            rows_arg,
            w.w1,
            scales_arg,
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
        for h in (self.ag_dev_comm, self.win, self.mem):
            if h is not None:
                h.close()
        self.ag_dev_comm = self.win = self.mem = None


__all__ = [
    "CAPS",
    "LAYOUT",
    "SmallPath",
    "compile_kwargs",
    "peer_offsets",
    "small_cap_rule",
    "small_from_env",
    "small_selected",
    "small_supported",
    "small_window_bytes",
    "small_window_cap",
    "small_window_layout",
]
