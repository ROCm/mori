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
import warnings

#: (world, experts per rank, hidden, inter, topk) of MiniMax M3 / M3.1 Flash at EP8
LAYOUT = (8, 16, 6144, 3072, 4)
#: the layouts the small path supports (config.TABLES): M3 / M3.1 Flash at EP8 and EP4, DeepSeek V4 Pro and V4.1
#: Flash at EP8 and EP4 (routed experts only)
LAYOUTS = (
    LAYOUT,
    (4, 32, 6144, 3072, 4),
    (8, 48, 7168, 3072, 6),
    (8, 48, 5120, 2304, 6),
    (4, 96, 5120, 2304, 6),
    (4, 96, 7168, 3072, 6),
)
#: each layout's activation, the one auto turns the path on for (mirrors config.LAYOUT_ACT)
LAYOUT_ACT = dict(zip(LAYOUTS, ("swigluoai",) * 2 + ("silu",) * 4))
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


#: decode words a rank (kernel DC_WORDS), the probe rows' offset and the decode memory's bytes
_DC_WORDS, _DC_PROBE, _DC_BYTES = 48, 512, 4096


def _sriov_vf() -> bool:
    """Whether an amdgpu PCI function here is an SR-IOV VF (its copy engines are the host's to schedule)."""
    import glob

    return bool(glob.glob("/sys/bus/pci/drivers/amdgpu/*/physfn"))


def decode_comm() -> bool:
    """Env ``MORI_MM_DECODE_COMM=engine`` (alike on every rank): the small path's SDMA dispatch tail in the buckets
    config DC_TAIL selects."""
    return os.environ.get("MORI_MM_DECODE_COMM", "").strip() == "engine"


def split_dispatch() -> bool:
    """Env ``MM_SPLIT=1`` (alike on every rank): split decode calls, the dispatch kernel (rows to the peers on the copy
    engines), the caller's ``shared_dense``, then the compute kernel; on the decode communicator (its queues come
    from the op's first device communicator: ``MM_SPLIT=1`` or ``MORI_MM_DECODE_COMM=engine`` there). Calls below
    the layout's threshold (config SPLIT_MIN, env ``MM_SPLIT_MIN``) and layouts without one run as before.
    """
    return os.environ.get("MM_SPLIT", "").strip() == "1"


def split_pack(layout: tuple | None = None):
    """The smallest EP-wide hint whose split calls send a peer only the rows of its tokens, None for none: config
    SPLIT_PACK (env ``MM_SPLIT_PACK=1`` / ``0``: every split call / none); alike on every rank.
    """
    env = os.environ.get("MM_SPLIT_PACK", "").strip()
    if env in ("0", "1"):
        return 0 if env == "1" else None
    from ._vendor.small import config as cfg

    return None if layout is None else cfg.split_pack(layout)


def split_gate() -> bool:
    """Split calls post their copies at the dispatch kernel's entry, parked until it sets the call's epoch (env
    ``MM_SPLIT_GATE=0``: posted after the rows)."""
    return os.environ.get("MM_SPLIT_GATE", "").strip() != "0"


def split_add() -> bool:
    """Split calls' compute kernels add the caller's shared-expert rows to the routed sum (env ``MM_SPLIT_ADD=0``: the
    op adds them after the kernel)."""
    return os.environ.get("MM_SPLIT_ADD", "").strip() != "0"


_DC_KERNELS: dict = {}


def _dc_kernel(name: str, world: int, qid: int):
    """The decode helper kernel ``name`` of :mod:`.dc_kernels` (``probe`` / ``rering``)."""
    key = (name, world, qid)
    if key not in _DC_KERNELS:
        from . import dc_kernels

        _DC_KERNELS[key] = getattr(dc_kernels, f"build_{name}")(world, qid)
    return _DC_KERNELS[key]


def _tail_s(kw: dict) -> int:
    return int(kw.get("sdma_tail", 0) or 0)


#: the close words in the decode memory (an i32 a rank) and a rank's report there: its posts released / not
_DC_FIN, _FIN_OK, _FIN_BAD = 2048, 0x46494E01, 0x46494E02
#: this process's SDMA tails whose decode memory is still allocated, by id (released per device, at exit too)
_TAILS: dict = {}
_AT_EXIT: list = []
#: communicators a failed release kept (never destroyed: a parked post may still write through their memory)
_KEPT: list = []


def _idle(timeout: float) -> bool:
    """Whether the current stream's work ends within ``timeout`` seconds (polled, never blocks longer)."""
    import time

    import torch

    st, t0 = torch.cuda.current_stream(), time.monotonic()
    while not st.query():
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.001)
    return True


class _TailRelease:
    """A small path's tail posts parked on their gate by an aborted call: the gate opened with the parked tag lets the
    copy engine finish them (chunks S.. of the rows, the flag from TVAL, the done word). Holds what it needs, so it
    outlives a dropped SmallPath; :func:`_release_device` releases every tail of a device together.
    """

    def __init__(self, sp):
        k = sp.kmod
        self.device, self.rank, self.W = sp.device, sp.rank, len(sp._dc_peer)
        self.words, self.expected, self.comm_h = sp.dc_words, sp.expected, sp.dc_comm
        self.qid, self.base, self.run = sp.dc["qid"], sp.dc["base"], sp._run
        self.k = {
            n: getattr(k, f"DC_W_{n}")
            for n in ("GATE", "TVAL", "ERR", "POSTED", "DONE", "SINK")
        }

    def state(self) -> tuple:
        """(error bits, peers whose last post has no done word); reads the decode words."""
        import torch

        u, k, W = self.words.view(torch.int32).tolist(), self.k, self.W
        posted = u[k["POSTED"] * 2 : k["POSTED"] * 2 + W]
        done = u[k["DONE"] * 2 : k["DONE"] * 2 + W]
        pend = [p for p in range(W) if p != self.rank and posted[p] != done[p]]
        return u[k["ERR"] * 2] & 0xFFFFFFFF, pend

    def tval(self) -> None:
        # a held post's flag put reads TVAL when it runs: each parity's latest final value
        import torch

        t = self.k["TVAL"] * 2
        self.words.view(torch.int32)[t : t + 2].copy_(self.expected)

    def open(self, pend: list, stream) -> None:
        """Opens the gate with the parked tag (one call's posts share it) and re-rings the ``pend`` peers' queues."""
        import flydsl.expr as fx
        import torch

        k, u32 = self.k, self.words.view(torch.int32)
        u32[k["GATE"] * 2] = int(u32[k["POSTED"] * 2 + pend[0]])
        self.run(
            _dc_kernel("rering", self.W, self.qid),
            fx.Int64(self.comm_h.ptr),
            fx.Int64(self.base + k["SINK"] * 8),
            fx.Int64(self.base + k["GATE"] * 8),
            fx.Int32(sum(1 << p for p in pend)),
            fx.Stream(stream.cuda_stream),
        )


def _release_device(device, timeout: float = 2.0) -> list:
    """Releases the parked tail posts of every small path of this process on ``device`` together: they share one
    engine queue a peer (src, dst, TAIL_Q), so a post parked at its head holds the later posts of every op there.
    The TVAL of every tail holding a post is set first (each post then writes its parity's latest final flag, never
    a stale one), then every parked gate opens, then the done words are polled with re-rings for at most
    ``timeout`` seconds. Local; nothing may be in flight on the device. The ops stay in their error state. Returns
    the tails still pending."""
    import time

    import torch

    rels = [r for r in list(_TAILS.values()) if r.device == device]
    if not rels:
        return []
    with torch.cuda.device(device):
        st = torch.cuda.current_stream()
        pend = [(r, r.state()[1]) for r in rels]
        pend, t0 = [(r, p) for r, p in pend if p], time.monotonic()
        for r, _ in pend:
            r.tval()
        while pend and time.monotonic() - t0 <= timeout:
            for r, p in pend:
                r.open(p, st)
            st.synchronize()
            time.sleep(0.005)
            pend = [(r, r.state()[1]) for r, _ in pend]
            pend = [(r, p) for r, p in pend if p]
    return [r for r, _ in pend]


def _keep(comm) -> None:
    """Keeps every resource still open on ``comm`` and the communicator (``destroy()`` then frees nothing)."""
    import ctypes

    for r in list(comm._resources):
        r._closed = True
    comm._resources.clear()
    if getattr(comm, "_raw", None) is not None:
        # one reference never dropped: the handle's dealloc (which destroys it) never runs, not even at exit
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(comm._raw))
        _KEPT.append(comm._raw)
        comm._raw = None


def _tail_guard(comm, rel):
    """A communicator resource closed before the decode memory and the window (``Communicator.destroy`` closes the
    newest first): releases the parked posts of a small path nobody closed (with the device's others); if they stay,
    keeps the communicator and its memory."""
    from mori.cco.communicator import CCOResource

    class _TailGuard(CCOResource):
        def __init__(self, comm, rel):
            super().__init__(comm)
            self.rel = rel

        def _deallocate(self):
            rel, self.rel = self.rel, None
            if rel is None or id(rel) not in _TAILS:
                return
            if _idle(2.0) and (
                not rel.state()[1] or rel not in _release_device(rel.device)
            ):
                _TAILS.pop(id(rel), None)
                return
            _keep(self._comm)
            warnings.warn(
                _LEAK_MSG.format("communicator destroy: the communicator is kept"),
                stacklevel=2,
            )

    g = _TailGuard(comm, rel)
    comm._resources.append(g)
    return g


_LEAK_MSG = (
    "MegaMoeOp: parked SDMA dispatch tail posts of an aborted call could not be released ({}); keep the "
    "communicator and the process alive (a copy-engine queue parked at exit can reset the GPU)"
)


def _register(rel) -> None:
    import atexit

    _TAILS[id(rel)] = rel
    if not _AT_EXIT:
        _AT_EXIT.append(atexit.register(_release_at_exit))


def release_parked(device=None, timeout: float = 2.0) -> int:
    """Releases the SDMA tail posts aborted calls left parked, of every small path of this process on ``device``
    (None: every device), each device's together (:func:`_release_device`). Local and bounded; nothing may be in
    flight there. The ops stay in their error state (NaN rows until ``reset_decode_comm``). Returns how many tails
    still hold one (their queue blocks ``quiet`` and every tail on the device)."""
    devs = {r.device for r in list(_TAILS.values())}
    return sum(
        len(_release_device(d, timeout)) for d in devs if device is None or d == device
    )


def _release_at_exit() -> None:
    # normal interpreter exit (not a signal or os._exit): no queue parked on its gate may outlive the process
    if not _TAILS:
        return
    try:
        n = release_parked(timeout=1.0) if _idle(1.0) else -1
    except Exception:
        n = -1
    if n:
        warnings.warn(_LEAK_MSG.format("process exit"), stacklevel=1)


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


def small_front() -> int:
    """``MM_FRONT`` (alike on every rank, default 1): bit 0 takes config FRONT_ROWS."""
    return int(os.environ.get("MM_FRONT", "1").strip() or 0)


def small_supported(*, world, epr, hidden, inter, topk, arch, num_cu, uncached) -> bool:
    """Whether the small path can run: gfx950 with 256 CUs (the kernel splits work over 8 XCDs), a shape of
    :data:`LAYOUTS`, and uncached cco windows (peer stores bypass the writer's L2)."""
    return (
        arch == "gfx950"
        and num_cu == 256
        and (world, epr, hidden, inter, topk) in LAYOUTS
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
    instance with its layout's activation (:data:`LAYOUT_ACT`) and a ``swiglu_limit``, else 0; ``0`` = off;
    ``256`` / ``512`` = explicit (ValueError when unsupported, or with an activation other than the layout's and
    the kernel's own ``"silu"``).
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
        if not (ok and act_ok and swiglu_limit > 0):
            return 0
        return 256 if m_max <= 256 else 512 if m_max <= 512 else 0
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

    Shared-expert mode (``op.shared_inter``): every launch also computes the rank's shared expert (MXFP8 weights in
    ``w.shared``) and adds it to the routed sum (``_vendor/small/shared_expert.py``); its GEMM1 K split follows the
    dense GEMM's for the call's rows (one kernel per bucket and split). A rank whose rows' dense kernels the tiles do
    not reproduce, or whose token count runs faster as routed + dense (config SH_DENSE_TOKENS), can launch the
    routed-only variant of its bucket (``dense_rows``, ``routed_only``) and add the dense shared expert.

    ``rm`` (MM_RET_MERGE R, BF16 rows): the merge arena (kernel ``merge_layout``); a call with ``merge`` launches
    the ``ret_merge`` variant of its bucket, or of the next bucket with the wide row stores (``merge_bucket``).
    """

    def __init__(
        self,
        op,
        cap: int,
        coh: int = 0,
        kmod=None,
        knobs: dict | None = None,
        rm: int = 0,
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
        self.mem = self.win = self.sp_mem = self.sp_win = None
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
        self._dc_slots = tuple(getattr(kmod, "DC_SLOTS", ()))
        mine = [*self._peer_slots, *self._dc_slots] + [
            getattr(kmod, n)
            for n in (
                "G1_SK_SLOT",
                "STAMP_SLOT",
                "MERGE_SLOT",
                "SPLIT_SLOT",
                "SPLIT_MAP_SLOT",
            )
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
        self._dc_err = "dc_err" in params
        if self._w2_args:
            extra["w2_args"] = True  # W2, W2-scale and output pointers after i32_rank
        knobs = knobs or {}
        # MM_FRONT's rows under the knobs, for a kernel module that takes them
        front = cfg.front_rows(layout, small_front(), self.shared)
        if any(k not in params for r in front.values() for k in r):
            front = {}
        self.layout = layout
        self._cfg_layout = layout  # self.layout becomes the window layout below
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
            ov = {
                **front.get(0, {}),
                **front.get(b, {}),
                **knobs.get(0, {}),
                **knobs.get(b, {}),
            }
            if self.shared:
                # the routed row's rank-local keys, for the bucket's routed-only variant
                self._ro_kw[b] = {k: ov.get(k, kw.get(k)) for k in cfg.SH_ROUTED_KEYS}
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
            _drop(sh_drop)
            if self.shared:
                kw = cfg.fit_shared(kw)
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
        # the SDMA dispatch tail's buckets (config DC_TAIL); off unless every rank passes the setup
        self.dc = self.dc_mem = self.dc_win = self.dc_comm = None
        tail = cfg.dc_tail_rows(self.cap, layout, self.shared)
        for b, kw in self._kw.items():
            if b in tail and "sdma_tail" not in kw:
                kw["sdma_tail"] = tail[b]
        # MM_SPLIT=1: a routed op adds shared_dense itself, split or not
        self.split_req = split_dispatch()
        self.split = self.split_req and "split_in" in params
        if self.split:
            # calls whose EP-wide hint has at least split_min tokens split (config SPLIT_MIN, env MM_SPLIT_MIN)
            env = os.environ.get("MM_SPLIT_MIN", "")
            self.split_min = int(env) if env else cfg.split_min(layout, self.shared)
            self.split = self.split_min is not None
        self.split_pack_min = split_pack(layout)
        self._sp_pack = self.split_pack_min is not None
        dc_want = self.split or (
            decode_comm()
            and "sdma_tail" in params
            and any(_tail_s(kw) for kw in self._kw.values())
        )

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
            # peer addresses by the window's per-rank stride (as op.p2p_comb)
            peer = [(p - dc.lsa_rank) * dc.per_rank_size for p in range(W)]
            self.p2p = torch.tensor(
                [[base + lay[r] + d for d in peer] for _, r in _P2P],
                dtype=torch.int64,
                device=dev,
            )
            sp_slot = (kmod.SPLIT_SLOT, kmod.SPLIT_MAP_SLOT) if self.split else ()
            t = [0] * max(
                [_TABLE_SIZE]
                + [s + 1 for s in (*self._peer_slots, *self._dc_slots, *sp_slot)]
                + ([kmod.MERGE_SLOT + 1] if rm else [])
            )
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
            # MM_RET_MERGE: the merge arena (rank-local, zeroed once; its counters return to 0 every call)
            self.rm = int(rm)
            self.merge_buf = None
            if self.rm:
                if not all(kw.get("bf16_rows_always") for kw in self._kw.values()):
                    raise ValueError("MM_RET_MERGE on the small path needs BF16 rows")
                nb = H // 256
                ml = kmod.merge_layout(W, self.cap, self.rm, H, nb)
                self.merge_buf = torch.zeros(ml["bytes"], dtype=torch.uint8, device=dev)
                t[kmod.MERGE_SLOT] = self.merge_buf.data_ptr()
            if dc_want:
                self._dc_setup(t, W)
            if self.split:
                self._split_setup(t, W)
            # the tail only with MORI_MM_DECODE_COMM=engine (split calls set up the communicator too)
            self._tail_on = self.dc is not None and decode_comm()
            for b, kw in self._kw.items():
                if not self._tail_on or not _tail_s(kw):
                    kw.pop("sdma_tail", None)
                    kw.pop("tail_ctl", None)
                    if self._tail_on and self._dc_err:
                        # a destination of the tail: NaN rows on the error bit too
                        kw["dc_err"] = True
                else:
                    # the tail's S is its own front_split
                    kw.pop("front_split", None)
                    cfg.check_dc(self.cap, b, kw)
            dd = max(int(kw.get("direct_done", 0) or 0) for kw in self._kw.values())
            dd_max = getattr(kmod, "DC_DIRECT_MAX", 16)
            if self._tail_on and dd > dd_max:
                raise ValueError(
                    f"sdma_tail: direct_done {dd} > {dd_max} in a bucket of the runtime"
                )
            self._template = t
            torch.cuda.synchronize()
            comm.barrier()
        except Exception:
            self.close()
            raise

    # --- decode communication ------------------------------------------------------------------

    def _dc_setup(self, t: list, W: int) -> None:
        """The decode device communicator (kmod.DC_QUEUES SDMA queues a peer), the decode words (uncached, with a cco
        window) and their table words, once the host gate and a TAIL_Q probe pass on every rank; otherwise logs once
        and leaves ``self.dc`` None (the default kernels)."""
        import time

        import flydsl.expr as fx
        import torch
        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
        from mori.tensor_utils import from_gpu_ptr

        op, kmod, comm = self.op, self.kmod, self.op.comm
        nq, qid = kmod.DC_QUEUES, kmod.TAIL_Q
        if kmod.DC_WORDS != _DC_WORDS:
            raise RuntimeError("the kernel module's DC_WORDS differs from small.py's")
        have = op.prep.dev_comm.sdma_num_queue if op.prep is not None else 0
        why = None
        if _sriov_vf() and os.environ.get("MORI_MM_DC_VF", "") != "1":
            why = "an SR-IOV VF (MORI_MM_DC_VF=1 allows it)"
        elif os.environ.get("MORI_ENABLE_SDMA", "") != "1":
            why = "MORI_ENABLE_SDMA=1 is not set"
        elif os.environ.get("MORI_SDMA_ALIGN_DEVICE_DOORBELL", "") != "1":
            # without it queues q and q ^ 1 may share an engine
            why = "MORI_SDMA_ALIGN_DEVICE_DOORBELL=1 is not set"
        elif have < nq:
            why = (
                f"the communicator has {have} SDMA queues a peer, the tail needs {nq} (set "
                "MORI_MM_DECODE_COMM=engine before the op's first device communicator)"
            )
        # every rank takes the same decision before the collective create
        votes = self._dc_vote(t, W, why is None)
        if why is None and any(v != 1 for v in votes):
            why = f"a rank votes off: {votes}"
        if why is not None:
            print(f"MegaMoeOp small path: decode communication off ({why})", flush=True)
            return
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = nq
        self.dc_comm = comm.create_dev_comm(reqs)
        ok = self.dc_comm.sdma_num_queue >= nq
        # uncached: the engine polls the gate and reads the flag values from memory
        self.dc_mem = comm.alloc_mem(_DC_BYTES, cached=False)
        self.dc_win = comm.register_window(self.dc_mem.ptr, self.dc_mem.size)
        base = self.dc_mem.ptr
        mem = from_gpu_ptr(base, (_DC_BYTES,), torch.uint8)
        mem.zero_()
        dc = op.dev_comm
        stride = dc.per_rank_size
        self._dc_peer = [base + (p - dc.lsa_rank) * stride for p in range(W)]
        # the probe: 64 bytes to every peer on the tail queue, landing at probe row ``rank``
        probe = from_gpu_ptr(base + _DC_PROBE, (W + 1, 64), torch.uint8)
        probe[W].fill_(self.rank + 1)
        torch.cuda.synchronize()
        comm.barrier()
        if ok:
            self._run(
                _dc_kernel("probe", W, qid),
                fx.Int64(self.dc_comm.ptr),
                fx.Int64(base + _DC_PROBE + 64 * W),
                fx.Int64(base + _DC_PROBE),
                fx.Int64(stride),
                fx.Int32(self.rank),
                fx.Stream(torch.cuda.current_stream().cuda_stream),
            )
            torch.cuda.synchronize()
        t0 = time.monotonic()
        while True:
            got = all(
                bool((probe[p] == p + 1).all()) for p in range(W) if p != self.rank
            )
            if got or time.monotonic() - t0 > 2.0:
                break
            time.sleep(0.01)
        ok = ok and got and bool(getattr(self.dc_mem, "uncached", True))
        votes = self._dc_vote(t, W, ok)
        mem.zero_()
        torch.cuda.synchronize()
        comm.barrier()
        if any(v != 1 for v in votes):
            print(
                f"MegaMoeOp small path: decode communication off (tail queue probe votes {votes})",
                flush=True,
            )
            return
        self.dc = dict(base=base, queues=nq, qid=qid)
        self.dc_words = from_gpu_ptr(base, (_DC_WORDS,), torch.int64)
        for s, v in zip(self._dc_slots, (self.dc_comm.ptr, base, self.dc_win.handle)):
            t[s] = v
        # parked posts are released before the decode memory goes: close, Communicator.destroy, process exit
        self._dc_rel = _TailRelease(self)
        _register(self._dc_rel)
        self._dc_guard = _tail_guard(comm, self._dc_rel)

    def _split_setup(self, t: list, W: int) -> None:
        """Split calls: the stage region (uncached, a cco window) at table word SPLIT_SLOT and the dispatch kernel;
        off (logged) without the decode communicator."""
        import torch
        from mori.tensor_utils import from_gpu_ptr

        from . import dc_kernels

        op, kmod = self.op, self.kmod
        if self.dc is None or any(
            int(kw["fuse_mtpr"]) != self.cap for kw in self._kw.values()
        ):
            self.split = False
            print(
                "MegaMoeOp small path: split calls off (no decode communicator or capacity rows)"
            )
            return
        # MM_SPLIT_STAMPS=1 (test): both kernels' clocks in the split words (split_stamps)
        self._sp_stamps = os.environ.get("MM_SPLIT_STAMPS", "") == "1"
        n = kmod.split_layout(W, self.cap, op.topk)["total"]
        self.sp_mem = op.comm.alloc_mem(n, cached=False)
        self.sp_win = op.comm.register_window(self.sp_mem.ptr, self.sp_mem.size)
        from_gpu_ptr(self.sp_mem.ptr, (n,), torch.uint8).zero_()
        t[kmod.SPLIT_SLOT] = self.sp_mem.ptr
        # split_pack: the packed rows and scales a peer (rank-local), GEMM1's row map (srcmap's layout)
        H = op.hidden
        self._sp_pk = torch.empty(
            W * self.cap * (H + H // 32) if self._sp_pack else 0,
            dtype=torch.uint8,
            device=self.device,
        )
        self._sp_map = torch.zeros(
            self.srcmap.numel(), dtype=torch.int32, device=self.device
        )
        t[kmod.SPLIT_MAP_SLOT] = self._sp_map.data_ptr()
        ctas = int(os.environ.get("MM_SPLIT_CTAS", "") or 64)
        # by the call's MM_RET_MERGE R (the merging variant stages the merge fields and the skip words) and packing
        self._sp_launch = {
            (r, p): dc_kernels.build_split_dispatch(
                W,
                op.hidden,
                op.topk,
                self.cap,
                ctas,
                self._sp_stamps,
                merge=r,
                epr=op.experts // W,
                pack=p,
                gate=split_gate(),
            )
            for r in {0, self.rm}
            for p in ({False, True} if self._sp_pack else {False})
        }
        self._sp_mask = 0
        if self.rm:
            H = op.hidden
            ml = kmod.merge_layout(W, self.cap, self.rm, H, H // 256)
            self._sp_mask = self.merge_buf.data_ptr() + ml["mask"]
        print("MegaMoeOp small path: split calls on", flush=True)

    def split_pack_for(self, hint: int) -> bool:
        """Whether a split call with this EP-wide hint packs its rows (SPLIT_PACK)."""
        return self._sp_pack and hint >= self.split_pack_min

    def split_launch(
        self,
        x,
        topk_weights,
        topk_ids,
        tokens: int,
        stream,
        merge: int = 0,
        pack: bool = False,
    ) -> None:
        """A split call's dispatch kernel (see :func:`split_dispatch`); the next ``__call__`` computes it (with the
        same ``merge``)."""
        import flydsl.expr as fx

        if tokens == 0:
            x, topk_weights, topk_ids = self._idle
        H = self.op.hidden
        self._run(
            self._sp_launch[(merge, pack)],
            fx.Int64(self.dc_comm.ptr),
            fx.Int64(x.data_ptr()),
            fx.Int64(topk_ids.data_ptr()),
            fx.Int64(topk_weights.data_ptr()),
            fx.Int64(self.rows.data_ptr() + self.rank * self.cap * H),
            fx.Int64(self.scales.data_ptr() + self.rank * self.cap * (H // 32)),
            fx.Int64(self.sp_mem.ptr),
            fx.Int64(self.op.dev_comm.per_rank_size),
            fx.Int32(tokens),
            fx.Int32(self.rank),
            fx.Int64(self._sp_mask if merge else 0),
            fx.Int64(self._sp_pk.data_ptr() if pack else 0),
            fx.Int64(self.sp_win.handle),
            fx.Stream(stream.cuda_stream),
        )

    def split_stamps(self) -> dict:
        """MM_SPLIT_STAMPS: the last split call's clocks (100 MHz, low 32 bits) by name; ``slow``: the source waits
        past 2 s so far (with or without stamps). Syncs."""
        import torch
        from mori.tensor_utils import from_gpu_ptr

        lay = self.kmod.split_layout(self.op.world_size, self.cap, self.op.topk)
        torch.cuda.synchronize()
        w = from_gpu_ptr(self.sp_mem.ptr + lay["words"], (64,), torch.int32).tolist()
        o = self.kmod.SPLIT_W_ST // 4
        return {k: w[o + i] for k, i in self.kmod.SPLIT_ST.items()} | {
            "landed_all": w[o + 4 : o + 12],
            "flag_all": w[o + 12 : o + 20],
            "ing_all": w[o + 21 : o + 29],
            "slow": w[self.kmod.SPLIT_W_SLOW // 4],
        }

    def _dc_vote(self, t: list, W: int, ok: bool) -> list:
        """Every rank's vote (1 on, 2 off) through the first word of each peer's combine input (rewritten by
        every call); collective."""
        import torch
        from mori.tensor_utils import from_gpu_ptr

        comm = self.op.comm
        off = t[_SLOT["FC_INP"]] - t[self._peer_slots[self.rank]]
        word = from_gpu_ptr(t[_SLOT["FC_INP"]], (1,), torch.int32)
        keep = word.clone()
        word.fill_(1 if ok else 2)
        torch.cuda.synchronize()
        comm.barrier()
        votes = [
            int(from_gpu_ptr(t[self._peer_slots[p]] + off, (1,), torch.int32).item())
            for p in range(W)
        ]
        comm.barrier()
        word.copy_(keep)
        torch.cuda.synchronize()
        comm.barrier()
        return votes

    def reset_tail(self, timeout: float = 2.0) -> bool:
        """Re-base hook of the SDMA dispatch tail (collective; nothing in flight on the device): the tail posts
        aborted calls left parked on this device, of this op and of every other op there (one queue a peer holds
        them all), are released with each parity's latest final flag and their done words waited for (re-ringing
        their queues); then, once every rank's finished, this rank's source flags at every peer are set to each
        parity's last final value and the error bits, kick state and counters are cleared, so the next call posts
        again. Returns False on every rank (every rank's error word left set: no posts, NaN rows) when a post on
        some rank's device does not finish within ``timeout`` seconds; only the ranks whose device holds it warn.
        No-op (True) without the tail.
        """
        if self.dc is None:
            return True
        import torch
        from mori.tensor_utils import from_gpu_ptr

        kmod, comm, W = self.kmod, self.op.comm, len(self._dc_peer)
        torch.cuda.synchronize()
        comm.barrier()
        left = _release_device(self.device, timeout)
        if left:
            whose = "this op's" if self._dc_rel in left else "another op's"
            warnings.warn(
                f"MegaMoeOp.reset_decode_comm: a parked SDMA dispatch tail post on {self.device} ({whose}) did not "
                f"finish within {timeout} s; it holds this op's tail queue, so calls stay NaN (retry the reset)",
                stacklevel=3,
            )
        # every rank re-bases or none (a peer's stale flags would reach this rank's plan)
        ok = all(v == 1 for v in self._dc_vote(self._template, W, not left))
        w = self.dc_words
        if ok:
            # this rank's source flag at every peer: each parity's last final value
            cd = self.p2p[[s for s, _ in _P2P].index("P2P_COUNT_DONE")].tolist()
            for p in range(W):
                for par in (0, 1):
                    from_gpu_ptr(
                        cd[p] + 4 * (par * W + self.rank), (1,), torch.int32
                    ).copy_(self.expected[par : par + 1])
            for i in (kmod.DC_W_LOCK, kmod.DC_W_KICKT, kmod.DC_W_ERR, kmod.DC_W_KICK):
                w[i] = 0
            w[kmod.DC_W_POSTS] = 0
            w[kmod.DC_W_TPOST :].zero_()
        else:
            w[kmod.DC_W_ERR] |= 8
        torch.cuda.synchronize()
        comm.barrier()
        return ok

    def tail_report(self) -> dict:
        """The decode words: error bits (4: a GEMM1 tail gate gave up here or at a peer, 8: a poster drain), queue
        re-rings, posts, the posted / done tags a peer and (tail_ctl bit 2) per peer post / drain clocks and the
        gate counters (checks, waited, stall ticks, last land, this call's checks, poster entry).
        """
        if self.dc is None:
            return {}
        k, W = self.kmod, len(self._dc_peer)
        w = self.dc_words.tolist()
        u = self.dc_words.view(__import__("torch").int32).tolist()
        return dict(
            err=w[k.DC_W_ERR] & 0xFFFFFFFF,
            kicks=w[k.DC_W_KICK],
            posts=w[k.DC_W_POSTS],
            posted=u[k.DC_W_POSTED * 2 : k.DC_W_POSTED * 2 + W],
            done=u[k.DC_W_DONE * 2 : k.DC_W_DONE * 2 + W],
            tpost=w[k.DC_W_TPOST : k.DC_W_TPOST + W],
            tdrn=w[k.DC_W_TDRN : k.DC_W_TDRN + W],
            tcnt=w[k.DC_W_TCNT : k.DC_W_TCNT + 6],
        )

    # --- per call ------------------------------------------------------------------------------

    def bucket(self, tokens: int) -> int:
        """This rank's token bucket for a call of ``tokens`` (an idle rank takes bucket 1's kernel)."""
        return self._nearest(max(int(tokens), 1), self.buckets)

    def kwargs(self, bucket: int) -> dict:
        return dict(self._kw[bucket])

    def merge_bucket(self, bucket: int, routed_only: bool = False) -> int:
        """The bucket a merging call of this rank's ``bucket`` launches: it, or the next one whose kernel stores
        the rows wide and gates the reducers on the flags (no ``tok_done``, no ``g2_epi_lean``).
        """
        for b in self.buckets:
            if b < bucket:
                continue
            kw = self._kw[b]
            if self.shared and routed_only:
                kw = {
                    **kw,
                    **{k: v for k, v in self._ro_kw[b].items() if v is not None},
                }
            if not kw.get("tok_done") and not kw.get("g2_epi_lean"):
                return b
        raise ValueError(f"MM_RET_MERGE: no bucket from {bucket} stores the rows wide")

    def _launcher(
        self,
        bucket: int,
        ksplit: int = 0,
        rm: int = 0,
        split: bool = False,
        pack: bool = False,
        add: bool = False,
    ):
        key = (
            (bucket, ksplit, rm, 1 + 2 * pack + 4 * add)
            if split
            else (bucket, ksplit, rm)
        )
        f = self._launchers.get(key)
        if f is None:
            from ._vendor.small import config as cfg

            kw = dict(self._kw[bucket])
            if split:
                # the compute kernel of a split call: the producers take the staged sources
                for k in (*cfg.DC_KWARGS, "front_split"):
                    kw.pop(k, None)
                kw["split_in"] = (
                    (2 if self._sp_stamps else 1)
                    | (4 if pack else 0)
                    | (8 if add else 0)
                )
            if self.shared and not ksplit:
                # the routed-only variant of a shared bucket: the runtime's protocol, the routed row's rank-local
                # keys, none of the shared units' keys; plan records past the shared sync words
                for k in (*cfg.SH_ONLY_KWARGS, *cfg.DC_KWARGS):
                    kw.pop(k, None)
                if self._tail_on and self._dc_err:
                    kw["dc_err"] = True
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
                kw = cfg.fit_shared(kw)
            if rm:
                kw["ret_merge"] = rm
            f = self._launchers[key] = self.kmod.compile_mega_moe_stage1(
                **compile_kwargs(kw)
            )
        return f

    def _split(self, tokens: int):
        from ._vendor.small import config as cfg
        from ._vendor.small.shared_expert import shared_split

        key = cfg.SH_FORMAT.get(tuple(self._cfg_layout), ("1x32", 32))[0]
        return shared_split(
            max(int(tokens), 1), self.op.hidden, self.op.shared_inter, key
        )

    def ksplit(self, tokens: int) -> int:
        """Shared-expert mode: the call's GEMM1 K split (that of the dense gate_up GEMM for its rows, by the layout's
        SH_FORMAT key; 1 where none is known); 0 without the shared expert.
        """
        if not self.shared:
            return 0
        return self._split(tokens) or 1

    def dense_rows(self, tokens: int) -> bool:
        """Shared-expert mode: whether a rank with ``tokens`` rows runs the routed-only variant and the dense shared
        expert (given one): its rows take dense kernels the tiles do not reproduce (bit for bit), or ``tokens`` is
        in the layout's SH_DENSE_TOKENS (routed + dense faster)."""
        if not (self.shared and tokens):
            return False
        t = int(tokens)
        return self._split(t) == 0 or any(lo <= t <= hi for lo, hi in self._sh_dense)

    def warm_tokens(self, hint: int, routed_only: bool = False, merge: int = 0) -> list:
        """One token count per kernel variant a call of at most ``hint`` tokens can launch (bucket, K split);
        ``routed_only``: per routed-only variant the ``dense_rows`` calls launch; ``merge``: their merging variants.
        """
        first = {}
        for t in range(1, hint + 1):
            b = self.bucket(t)
            if not routed_only:
                if merge:
                    b = self.merge_bucket(b)
                first.setdefault((b, self.ksplit(t)), t)
            elif self.dense_rows(t):
                first.setdefault(self.merge_bucket(b, True) if merge else b, t)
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
        merge: int = 0,
        split: bool = False,
        pack: bool = False,
        add=None,
    ) -> None:
        """One launch: this rank's ``tokens`` rows of ``x`` / ``topk_ids`` / ``topk_weights`` (checked by the
        op), weights ``w`` (MegaMoeWeights), the combined bf16 rows to ``out_ptr`` ([tokens, hidden]).
        ``routed_only``: shared-expert mode, this rank's routed sum only (its bucket's routed-only variant).
        ``merge``: the call's MM_RET_MERGE R (alike on every rank; 0: none).
        ``split``: the compute kernel of a split call (after :meth:`split_launch`, with the same ``pack``); ``add``:
        its shared-expert rows (bf16 [tokens, hidden], contiguous), which the kernel adds to the routed sum.
        """
        import flydsl.expr as fx
        import torch

        if tokens == 0:
            x, topk_weights, topk_ids = self._idle
        ks = 0 if routed_only else self.ksplit(tokens)
        if ks and not self._warned and self._split(tokens) == 0:
            self._warned = True
            warnings.warn(
                f"shared expert: AITER's dense kernels for {int(tokens)} rows are not ones the fused tiles reproduce; "
                "this call fuses at K split 1, not bit for bit the dense path (pass shared_dense= to run it)",
                stacklevel=3,
            )
        b = self.bucket(tokens)
        if merge:
            b = self.merge_bucket(b, routed_only)
        launch = self._launcher(b, ks, merge, split, pack, add is not None)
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
            fx.Int64((x if add is None else add).data_ptr()),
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

    def _dc_close(self, timeout: float = 2.0) -> dict:
        """Whether the decode memory and the window may go: no post of any rank can still write (``free``). A clean
        rank (no error bit, every post done) frees at once: a parked post anywhere would have set its error bit. A
        rank with either releases the parked posts of its device (every op's there), reports whether its own are
        done to every rank's close word and waits for every report. Each step bounded by ``timeout`` seconds.
        """
        import time

        import torch
        from mori.tensor_utils import from_gpu_ptr

        rel, W, t0 = self._dc_rel, len(self._dc_peer), time.monotonic()
        if not _idle(timeout):
            return dict(free=False, why="a call still runs")
        err, pend = rel.state()
        if not err and not pend:
            return dict(free=True, clean=True)
        ok = rel not in _release_device(self.device, timeout)
        for p in range(W):
            from_gpu_ptr(
                self._dc_peer[p] + _DC_FIN + 4 * self.rank, (1,), torch.int32
            ).fill_(_FIN_OK if ok else _FIN_BAD)
        torch.cuda.current_stream().synchronize()
        fin = from_gpu_ptr(self.dc["base"] + _DC_FIN, (W,), torch.int32)
        t1 = time.monotonic()
        got = fin.tolist()
        while not all(got) and time.monotonic() - t1 <= timeout:
            time.sleep(0.002)
            got = fin.tolist()
        return dict(
            free=all(v == _FIN_OK for v in got),
            clean=False,
            err=err,
            parked=pend,
            released=ok,
            reports=[{_FIN_OK: 1, _FIN_BAD: 2}.get(v, 0) for v in got],
            secs=round(time.monotonic() - t0, 3),
        )

    def close(self) -> None:
        """Release the window. Idempotent; synchronise first if a call may still be in flight. With the SDMA tail
        nothing may be in flight on the device (any op, any stream): when this tail has an error bit or a post not
        done, the posts aborted calls left parked on the device (this op's and every other op's there) are released
        first (``_dc_close``: bounded, through the decode memory); if a rank's own cannot be, the decode memory and
        the window are kept (leaked) with a warning.
        """
        self._tabs.clear()
        self._launchers.clear()
        live = getattr(self, "dc_mem", None) is not None and self.dc_mem.is_valid
        if getattr(self, "dc", None) is not None and hasattr(self, "_dc_rel") and live:
            self.dc_closed = self._dc_close()
            if not self.dc_closed["free"]:
                # kept: the guard and the exit hook try again before the communicator or the process goes
                self.dc = self.win = self.mem = self.dc_win = self.dc_mem = None
                self.sp_win = self.sp_mem = None
                warnings.warn(_LEAK_MSG.format("close kept the windows"), stacklevel=2)
                return
            _TAILS.pop(id(self._dc_rel), None)
            self._dc_guard.rel = None
            self._dc_guard.close()
        for h in (
            self.win,
            self.mem,
            self.sp_win,
            self.sp_mem,
            self.dc_win,
            self.dc_mem,
        ):
            if h is not None:
                h.close()
        self.win = self.mem = self.sp_win = self.sp_mem = self.dc_win = self.dc_mem = (
            None
        )
        self.dc = None


__all__ = [
    "CAPS",
    "LAYOUT",
    "LAYOUTS",
    "LAYOUT_ACT",
    "SmallPath",
    "compile_kwargs",
    "decode_comm",
    "peer_offsets",
    "small_cap_rule",
    "small_from_env",
    "small_selected",
    "small_supported",
    "small_window_bytes",
    "small_window_cap",
    "small_window_layout",
    "split_dispatch",
    "split_add",
    "split_pack",
]
