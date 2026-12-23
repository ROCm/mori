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
"""Regime D of the internode op: two nodes of 8 ranks, small calls (up to 1024 rows a rank; flash 1536, k3 512).

A call is three launches on the caller's stream:

1. the exchange leg (``legs.build_dual_lv``): this rank's rows as the fp8 1x32 wire, its ids masked to the peer
   node's experts and its weights, posted to its rail peer (same local rank on the other node); its own rows, ids
   and node mask into the rail window;
2. the node kernel (``_vendor/small_node``) over 2 n rows: the own rows, then the peer's rows read from the wire as
   they land; its combine posts the relayed rows' bf16 node sums back to the rail peer;
3. the return leg (``legs.build_retw_lv``): waits for the peer's sums of this rank's rows and adds them to the own
   node sums, ``y = node(own) + peer(own)``.

Windows: the rail window (16-rank communicator, GDA rail connections, ``qps`` QPs a leg) and one node window per
runtime capacity (8-rank communicator, P2P through the LSA flat VA). No host work a call once its row count is set
up (``setup``: collective, eager).
"""

from __future__ import annotations

from .._vendor.small_node import config as cfg
from . import link as _link
from . import shared as _shared

#: QPs a leg (part 0: ids / weights, part 1: rows; one context each)
QPS = 2
#: rail contexts: two parts of QPS
CONTEXTS = 2 * QPS
#: rows a rank the legs are built for (their workgroups follow it), then m_max
LEG_ROWS = (32, 128)
#: chunks of the relayed rows' wire from runtime 1024 on (the XS exchange)
XS = 4
_ALIGN_NODE = 256


def _align(v: int, a: int) -> int:
    return -(-int(v) // a) * a


def rail_layout(network: str, m_max: int) -> dict:
    """Byte offsets of the rail window's regions and ``total`` (``link.rail_layout`` with the live words)."""
    net = cfg.NETS[network]
    return _link.rail_layout(net["hidden"], net["topk"], m_max, live=True)


def node_layout(network: str, cap: int) -> dict:
    """Byte offsets of a runtime's node window (256 B aligned), ``total``, ``nvm`` (GEMM1 output rows: every m-tile the
    node's rows can fill), ``meta_rows`` (route slots) and ``blocks`` (GEMM2 count words).
    """
    net = cfg.NETS[network]
    W, H, K = cfg.WORLD, net["hidden"], net["topk"]
    epr = net["experts"] // (2 * W)
    slots = -(-(W * cap) // 64) * 64
    nvm = min(epr * slots, W * cap * min(K, epr) + 64 * epr) + 256
    meta = 2 * epr * slots + 256  # two parity halves epr * slots apart
    lay, o = {}, 0
    for name, nb in (
        ("rows", W * cap * H),  # fp8 token rows, row src * cap + token
        ("scales", W * cap * (H // 32)),
        ("srcmap", 4 * meta),
        ("wts", 4 * meta),
        ("running", 4 * 4 * epr * W),  # two halves of two route classes
        ("count_done", 4 * 4 * W),
        ("comb_inp", max(W * cap, cap * K) * 2 * H),
        ("tok_done", 4 * 2 * cap),
        ("xdb", 8 * W),
        ("rs_xdb", 8 * 32),  # return group tags
    ):
        lay[name] = o
        o = _align(o + nb, _ALIGN_NODE)
    blocks = max(-(-nvm // 64), -(-(W * cap * K) // 32) + epr)
    lay.update(total=o, nvm=nvm, meta_rows=meta, slots=slots, blocks=blocks)
    return lay


def rail_window_bytes(network: str, m_max: int) -> int:
    return rail_layout(network, m_max)["total"]


def rail_vmm_bytes(network: str, m_max: int) -> int:
    """``per_rank_vmm`` for the 16-rank rail communicator: its window plus the GDA resources."""
    return _link.vmm_bytes(rail_window_bytes(network, m_max))


def node_window_bytes(network: str, m_max: int) -> int:
    """Bytes of the node windows (one a runtime) on the 8-rank node communicator; add its dev comm's resources."""
    return sum(node_layout(network, c)["total"] for c in cfg.caps_for(network, m_max))


def node_vmm_bytes(network: str, m_max: int) -> int:
    """``per_rank_vmm`` for the 8-rank node communicator: the node windows plus its dev comm's resources."""
    return sum(
        _align(node_layout(network, c)["total"], 64 << 20)
        for c in cfg.caps_for(network, m_max)
    ) + (256 << 20)


def _peer_ptrs(dc, at: int, world: int) -> list:
    return [at + (p - dc.lsa_rank) * dc.per_rank_size for p in range(world)]


class _Runtime:
    """One node-kernel runtime (capacity ``cap`` kernel rows a rank): its window, protocol words and table."""

    _P2P = (
        ("P2P_TOKEN", "rows"),
        ("P2P_SCALE", "scales"),
        ("P2P_WEIGHT", "wts"),
        ("P2P_SRCMAP", "srcmap"),
        ("P2P_RUNNING", "running"),
        ("P2P_COUNT_DONE", "count_done"),
        ("G2_P2P_COMB_INP", "comb_inp"),
        ("FC_P2P_XDB", "xdb"),
        ("RS_P2P_XDB", "rs_xdb"),
    )

    def __init__(self, d: "SmallNode", cap: int):
        import torch
        from mori.tensor_utils import from_gpu_ptr

        self.d, self.cap = d, int(cap)
        self.mem = self.win = None
        net, W, dev = d.net, cfg.WORLD, d.device
        H, epr = net["hidden"], d.epr
        lay = self.lay = node_layout(d.network, cap)
        i32 = dict(dtype=torch.int32, device=dev)
        try:
            self.mem = d.node_comm.alloc_mem(lay["total"], cached=False)
            if not self.mem.uncached:
                raise RuntimeError(
                    "the node kernel needs an uncached window (ROCm >= 7.14)"
                )
            self.win = d.node_comm.register_window(self.mem.ptr, self.mem.size)
            base = self.mem.ptr
            from_gpu_ptr(base, (self.mem.size,), torch.uint8).zero_()
            self.rows = (
                from_gpu_ptr(base + lay["rows"], (W * cap * H,), torch.uint8)
                .view(torch.float8_e4m3fn)
                .view(W * cap, H)
            )
            self.scales = from_gpu_ptr(
                base + lay["scales"], (W * cap * H // 128,), torch.int32
            ).view(W * cap, H // 128)
            # rank-local protocol words
            self.launch_epoch = torch.zeros(11, **i32)
            self.work_head = torch.zeros(8 * 16, **i32)
            self.group_done = torch.zeros(1, **i32)
            self.g2_cnt = torch.zeros(lay["blocks"], **i32)
            self.g2_ready = torch.zeros(lay["blocks"], **i32)
            self.plan_nv = torch.zeros(1, dtype=torch.int64, device=dev)
            # two route classes of every node expert, the own-token count
            self.send_cnt = torch.zeros(2 * (W * epr + 1) + 1, **i32)
            self.rs_cnt = torch.zeros(32, **i32)
            self.fs_cnt = torch.zeros(8 * 32, **i32)
            # relay / return descriptors by row count, and the layers' tables with each
            self.descs: dict = {}
            self.fc_cnt = torch.zeros(1, **i32)
            self.trecv = torch.zeros(1, **i32)
            self.parity = torch.zeros(1, **i32)
            self.expected = torch.zeros(2, **i32)
            peer = _peer_ptrs(d.node_dc, 0, W)
            self.p2p = torch.tensor(
                [[base + lay[r] + o for o in peer] for _, r in self._P2P],
                dtype=torch.int64,
                device=dev,
            )
            S = d.kmod.DispatchSlot
            t = [0] * d.kmod.DISPATCH_TABLE_SIZE
            for i, (s, _) in enumerate(self._P2P):
                t[S[s]] = self.p2p[i].data_ptr()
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
                ("G2_AQ", d.s1_out),
                ("G2_ASCALE", d.s1_osd),
                ("G2_STIDS", base + lay["srcmap"]),
                ("G2_SWEIGHTS", base + lay["wts"]),
                ("FC_CNT", self.fc_cnt),
                ("FC_XDB", base + lay["xdb"]),
                ("FC_INP", base + lay["comb_inp"]),
                ("FC_OUT", d.comb_out),
                ("FC_TRECV", self.trecv),
                ("FC_XDB_OFF", d.local * 8),
                ("TOKEN_ROWS", 0),
                ("TOKEN_SCALES", 0),
                ("TOK_DONE_OFF", lay["tok_done"] - lay["comb_inp"]),
                ("RS_CNT", self.rs_cnt),
                ("FS_CNT", self.fs_cnt),
                ("RS_XDB", base + lay["rs_xdb"]),
            ):
                t[S[s]] = v if isinstance(v, int) else v.data_ptr()
            self._template = t
            self._tabs: dict = {}
        except Exception:
            self.close()
            raise

    def desc(self, n: int):
        """The relay / return descriptor of ``n`` rows a rank: its own words, so a graph of one row count stays valid
        while others are set up and run."""
        import torch

        if n not in self.descs:
            self.descs[n] = torch.zeros(32, dtype=torch.int64, device=self.d.device)
            for key in {k for k, _ in self._tabs}:
                self._add(key, n)
        return self.descs[n]

    def _add(self, key, n: int) -> None:
        import torch

        t = list(self._template)
        S = self.d.kmod.DispatchSlot
        t[S.G2_BQ], t[S.G2_BSCALE] = key
        t[S.RELAY_DESC] = self.descs[n].data_ptr()
        self._tabs[key, n] = torch.tensor(t, dtype=torch.int64, device=self.d.device)

    def add_layer(self, w) -> None:
        """The dispatch tables of W2 ``w`` for every row count set up (eager)."""
        key = (w.w2.data_ptr(), w.w2_scale.data_ptr())
        for n in self.descs:
            if (key, n) not in self._tabs:
                self._add(key, n)

    def table(self, w, n: int):
        """The dispatch table of W2 ``w`` at ``n`` rows a rank (built on first, eager use)."""
        import torch

        key = (w.w2.data_ptr(), w.w2_scale.data_ptr()), n
        if key not in self._tabs:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "regime D: new weights need one eager call (or warmup) before graph capture"
                )
            self.add_layer(w)
        return self._tabs[key]

    def close(self) -> None:
        self._tabs, self.descs = {}, {}
        for h in (self.win, self.mem):
            if h is not None:
                h.close()
        self.win = self.mem = None


class SmallNode:
    """Regime D (one instance a layer shape): the rail legs and the node kernel of 2 n rows a rank.

    ``node_comm``: the node's 8-rank cco Communicator (its LSA team, uncached windows); ``rail_comm``: the 16-rank
    cco Communicator of both nodes, rank ``node * 8 + local`` (``local`` = the node communicator's rank), sized
    with :func:`rail_vmm_bytes`. ``network``: ``flash`` / ``v4_pro`` / ``m3`` / ``k3``; ``m_max``: the most rows
    a rank passes (``op.d_max``). ``weights``: this rank's E / 16 experts
    (``MegaMoeWeights``, aiter's preshuffled A8W4 layout), read in place. ``shared``: calls may add the shared expert
    of this rank's rows (``internode.shared``). Collective: every rank of both nodes constructs, sets up and calls it
    in the same order.
    """

    def __init__(
        self,
        node_comm,
        rail_comm,
        *,
        network: str,
        m_max: int,
        weights,
        device=None,
        shared: bool = False,
    ):
        import torch
        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements

        from . import post
        from .._vendor.small_node import kernel as kmod

        if network not in cfg.NETS:
            raise ValueError(
                f"network must be one of {tuple(cfg.NETS)}, got {network!r}"
            )
        self.network, self.net, self.kmod = network, cfg.NETS[network], kmod
        self.m_max = int(m_max)
        self.caps = cfg.caps_for(network, self.m_max)
        W = cfg.WORLD
        if node_comm.nranks != W or rail_comm.nranks != 2 * W:
            raise ValueError(
                "regime D needs an 8-rank node communicator and a 16-rank rail one"
            )
        self.node, self.local = divmod(rail_comm.rank, W)
        if node_comm.rank != self.local:
            raise ValueError(
                f"rail rank {rail_comm.rank} must be node * 8 + the node rank ({node_comm.rank})"
            )
        self.peer = 1 - self.node  # the rail team index of the other node
        self.device = (
            device
            if isinstance(device, torch.device)
            else torch.device(
                "cuda", torch.cuda.current_device() if device is None else device
            )
        )
        props = torch.cuda.get_device_properties(self.device)
        if (
            not props.gcnArchName.startswith("gfx950")
            or props.multi_processor_count != 256
        ):
            raise RuntimeError("regime D needs gfx950 with 256 CUs")
        H, K, NI = self.net["hidden"], self.net["topk"], self.net["inter"]
        self.H, self.K, self.I = H, K, NI
        self.enode = self.net["experts"] // 2  # experts a node
        self.epr = self.enode // W
        self.lo = self.node * self.enode
        self.node_comm, self.rail_comm = node_comm, rail_comm
        self.link = self.node_dc = None
        self.rts: dict = {}
        self.cur = None
        #: the row counts set up: (runtime, kernel settings, node kernel)
        self.sets: dict = {}
        self.w = None
        dev, M = self.device, self.m_max
        try:
            # node: a dev comm for the peers' window addresses (LSA flat VA)
            r = CCODevCommRequirements()
            r.gda_connection_type = GDA_CONNECTION_NONE
            r.gda_signal_count = 0
            r.gda_counter_count = 0
            r.sdma_queue_count = 0
            self.node_dc = node_comm.create_dev_comm(r)
            if self.node_dc.lsa_size != W:
                raise RuntimeError(
                    f"the node communicator must be one LSA team, lsa_size={self.node_dc.lsa_size}"
                )
            # rail window, GDA connections to the rail peer only
            L = self.link = _link.RailLink(
                rail_comm,
                hidden=H,
                topk=K,
                experts=self.net["experts"],
                m_max=M,
                qps=QPS,
                relay=True,
                fast=3,
                live=True,
                land=True,
                device=self.device,
            )
            self.dc, self.win, self.wl, self.off = L.dc, L.win, L.wl, L.off
            self.xin, self.xq, self.xs, self.rb = L.xin, L.xq, L.xs, L.rb
            self.idsw, self.wtsw, self.idsn, self.idsx = L.idsw, L.wtsw, L.idsn, L.idsx
            self.genx, self.genr, self.req, self.ring = L.genx, L.genr, L.req, L.ring
            self.fdesc, self.fd = L.fdesc, L.fd
            self.y = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            self.live_tab = torch.arange(
                M + 1, dtype=torch.int64, device=dev
            )  # word t holds t
            self.rhome = torch.arange(
                self.net["experts"], dtype=torch.int32, device=dev
            )
            # late landings waited out: returned units, reads of the exchanged rows
            self.late = torch.zeros(2, dtype=torch.int64, device=dev)
            self.qcnt = torch.zeros(2, 1024, dtype=torch.int32, device=dev)
            nw = 3 * XS + H // 512 + 1  # WQEs a post can add past the drain lag
            credit = int(self.fdesc[:QPS, 7].min())
            if credit <= post.DRAIN_LAG + nw:
                raise RuntimeError(
                    f"regime D: SQ credit {credit} <= {post.DRAIN_LAG + nw} (the fast post needs a deeper SQ)"
                )
            self._fronts: dict = {}
            #: the legs' builds, by the most rows a rank they serve (None: one build of m_max rows)
            self.leg_rows = LEG_ROWS
            self.sh = _shared.SharedNode(network, dev) if shared else None
            # GEMM1 output (the largest runtime's rows) and the combine's output, shared by the runtimes
            nvm = max(node_layout(network, c)["nvm"] for c in self.caps)
            self.s1_out = torch.zeros((nvm, NI), dtype=torch.uint8, device=dev).view(
                torch.float8_e4m3fn
            )
            self.s1_osd = torch.zeros(nvm * NI // 32, dtype=torch.uint8, device=dev)
            self.comb_out = torch.zeros(
                (max(self.caps), H), dtype=torch.bfloat16, device=dev
            )
            for c in self.caps:
                self.rts[c] = _Runtime(self, c)
            self.bind(weights)
            torch.cuda.synchronize()
            node_comm.barrier()
            rail_comm.barrier()
        except Exception:
            self.close()
            raise

    # --- weights ---------------------------------------------------------------------------------------------

    def bind(self, w) -> None:
        """This rank's experts (``MegaMoeWeights``), read in place; new W2 pointers take one eager call."""
        import torch

        e, h, i = self.epr, self.H, self.I
        want = (
            e * 2 * i * h // 2,
            e * 2 * i * h // 32,
            e * h * i // 2,
            e * h * i // 32,
        )
        for name, t, nb in zip(
            ("w1", "w1_scale", "w2", "w2_scale"), tuple(w)[:4], want
        ):
            if (
                t.numel() * t.element_size() != nb
                or not t.is_contiguous()
                or t.device != self.device
            ):
                raise ValueError(
                    f"{name} must be {nb} contiguous bytes on {self.device}"
                )
        self.w = w
        self._w1 = w.w1.view(torch.uint8).view(e, 2 * i, h // 2)
        self._w1s = w.w1_scale.view(torch.uint8).view(e * 2 * i, h // 32)

    def add_layer(self, w) -> None:
        """``w``'s dispatch tables for the row counts set up: a graph may then capture its calls."""
        for rt in self.rts.values():
            rt.add_layer(w)

    # --- set-up of a row count (collective, eager) -----------------------------------------------------------

    def _stream(self):
        import flydsl.expr as fx
        import torch

        return fx.Stream(torch.cuda.current_stream().cuda_stream)

    def setup(self, n: int, x, wts, ids) -> None:
        """Rows ``n`` a rank (collective, eager): one exchange of these rows (the legs' requests and generations
        start from it), the relay / return descriptor of the runtime of 2 n rows."""
        import torch

        from . import post

        if not 1 <= n <= self.m_max:
            raise ValueError(f"rows a rank must be in [1, {self.m_max}], got {n}")
        o, H, K, M = self.off, self.H, self.K, self.m_max
        t = int(x.shape[0])
        if t < n:  # rows [t, n) as padding: x 0, ids -1, weights 0
            x = torch.cat([x, x.new_zeros((n - t, H))])
            wts = torch.cat([wts, wts.new_zeros((n - t, K))])
            ids = torch.cat([ids, ids.new_full((n - t, K), -1)])
        L = self.link
        L.pre(n, x, wts, ids, copy_x=True)
        L.post_x(n, 0, n, 0, "full")
        L.wait("x", 0)  # its CQE: no RC retry of part 0's word behind the calls'
        L.land_x(n, 0, n, 0, wait=False)
        torch.cuda.synchronize()
        cap = cfg.runtime_cap(n)
        rt = self.rts[cap]
        f, g = self.wl + o["fx"], self.genx.data_ptr()
        desc = rt.desc(n)
        desc[:12].copy_(
            torch.tensor(
                [
                    n,
                    f,
                    g,
                    f + post.PART,
                    g + post.PART,
                    # relayed token t (>= n) lands at row M + t - n of the planes, past every call's own rows
                    self.xq[M - n :].data_ptr(),
                    self.xs[M - n :].data_ptr(),
                    QPS,
                    2 if cap >= 1024 else 1,
                    (o["wtl"] - o["wts"]) // 4 - n * K,
                    self.late.data_ptr() + 8,
                    (M - n) * K,
                ],
                dtype=torch.int64,
            )
        )
        self.qcnt[1].zero_()
        desc[16:31].copy_(
            torch.tensor(
                [
                    n,
                    QPS,
                    self.rb.data_ptr(),
                    0,
                    self.qcnt[1].data_ptr(),
                    self.genr.data_ptr(),
                    self.req.data_ptr() + 2 * post.PART,
                    self.fd,
                    self.dc.ptr,
                    o["rb"],
                    o["rb"] + M * H * 2,
                    0,
                    0,
                    o["fr"],
                    0,
                ],
                dtype=torch.int64,
            )
        )
        desc[31].fill_(self.wl + o["lv"])
        torch.cuda.synchronize()
        self.rail_comm.barrier()  # the peer's next exchange lands behind this one's reads
        kw = cfg.kernel_kwargs(self.network, n)
        self.sets[n] = rt, kw, self.kmod.compile_mega_moe_stage1(**kw)

    def warmup(self, n: int) -> None:
        """Set up and compile ``n`` rows a rank (collective, eager): one call with a balanced routing."""
        import torch

        H, K, E, dev = self.H, self.K, self.net["experts"], self.device
        x = torch.zeros((n, H), dtype=torch.bfloat16, device=dev)
        base = (self.rail_comm.rank * n + torch.arange(n, device=dev)) % (E // K)
        ids = base[:, None] + torch.arange(K, device=dev)[None, :] * (E // K)
        wts = torch.full((n, K), 1.0 / K, dtype=torch.float32, device=dev)
        self(x, wts, ids.to(torch.int32).contiguous())
        torch.cuda.synchronize()

    # --- the call --------------------------------------------------------------------------------------------

    def _legs(self, n: int, t: int, sw):
        """The two legs of a call and their shared expert arguments (``sw``: its weights, or None)."""
        from . import legs

        rows = min(self.m_max, *(r for r in self.leg_rows or () if n <= r), 1 << 30)
        cmax, xk = -(-rows // QPS), XS if cfg.runtime_cap(n) >= 1024 else 1
        sh = getattr(sw, "units", self.sh)  # k3's rows bring their own
        sp = None if sw is None else sh.spec(n, sw.fmt == "mxfp4")
        ks = self.sets[n][1].get("front_split", ())
        xf = legs.build_dual_lv(QPS, self.H, self.K, cmax, xk=xk, sh=sp, ks=ks)
        rf = legs.build_retw_lv(QPS, self.H, cmax, sh=sp)
        if sp is None:
            return xf, rf, _shared.NONE, _shared.NONE
        return xf, rf, *(sh.leg_args(i, sp, t, sw) for i in "xr")

    def _node_launch(self, n: int, sw, sx) -> tuple:
        """The node kernel of the set-up rows and its extra arguments: GEMM1 of the shared expert where it runs there."""
        import flydsl.expr as fx

        sh = getattr(sw, "units", self.sh)
        sp = None if sw is None else sh.spec(n, sw.fmt == "mxfp4")
        _, kw, launch = self.sets[n]
        if sp is None or sp.place != "k":
            return launch, ()
        key = (n, sp)
        if key not in self._fronts:
            if cfg.runtime_cap(n) < 1024:  # leave CUs without a producer
                kw = dict(
                    kw, num_dispatch_cu=min(kw["num_dispatch_cu"], sh.front_producers)
                )
            self._fronts[key] = self.kmod.compile_mega_moe_stage1(
                **kw, front=sp.roles("k")
            )
        t, _, b, w, s, *_ = sx
        return self._fronts[key], (fx.Int32(t), fx.Int64(b), fx.Int64(w), fx.Int64(s))

    def __call__(
        self, x, topk_weights, topk_ids, n: int | None = None, shared=None, out=None
    ):
        """``x`` bf16 [t, H], ``topk_weights`` fp32 [t, K], ``topk_ids`` int32 [t, K] (global expert ids, -1 none);
        ``n``: the set-up rows (t <= n, the same on every rank; default t). ``shared`` = (``MegaMoeSharedWeights``,
        rows): the shared expert of the first ``rows`` rows is added to the bf16 sums (k3, (``shared_bf16.Rows``, rows):
        goes to rows of its own). Returns bf16 [t, H]: ``out``, or a view of this instance's buffer (overwritten by the
        next call). Graph-capturable once ``n`` is set up.
        """
        import flydsl.expr as fx
        import torch

        from .._vendor.small.tensor_shim import _run_compiled
        from . import legs, post

        t = int(x.shape[0])
        n = t if n is None else int(n)
        if not 0 < t <= n:
            raise ValueError(f"rows {t} must be in [1, n={n}]")
        if n not in self.sets:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"rows {n} not set up: call eagerly before capturing"
                )
            self.setup(n, x, topk_weights, topk_ids)
        self.cur = n
        o, H, K, S, M = self.off, self.H, self.K, self.H // 32, self.m_max
        st = self._stream()
        # n live rows on every rank, those from t on without a route (a live count of 1 or 2 of 512 hangs the node kernel)
        live = self.live_tab[n].data_ptr()
        sw, sn = shared or (None, 0)
        xf, rf, sx, sr = self._legs(n, sn, sw)
        legs.go(
            xf,
            self.dc.ptr,
            self.win.handle,
            o["fx"],
            o["fs"],
            self.wl + o["fs"],
            self.genx.data_ptr(),
            self.req.data_ptr(),
            self.ring.data_ptr(),
            self.qcnt[0].data_ptr(),
            self.peer,
            n,
            x.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            self.xq.data_ptr(),
            self.xs.data_ptr(),
            self.idsw.data_ptr(),
            self.wtsw.data_ptr(),
            self.idsn.data_ptr(),
            self.idsx.data_ptr(),
            self.xin.data_ptr(),
            o["idsx"],
            o["idsn"] + M * K * 4,
            o["wts"],
            o["wtl"],
            o["xq"],
            o["xq"] + M * H,
            o["xs"],
            o["xs"] + M * S,
            self.lo,
            self.peer * self.enode,
            self.enode,
            0,
            self.fd,
            live,
            o["lv"],
            self.rhome.data_ptr(),
            t,
            *sx,
            st,
        )
        rt = self.sets[n][0]
        node, sk = self._node_launch(n, sw, sx)
        _run_compiled(
            node,
            self.s1_out,
            rt.rows,
            self._w1,
            rt.scales,
            self._w1s,
            self.s1_osd,
            fx.Int64(rt.table(self.w, n).data_ptr()),
            fx.Int32(2 * n),
            fx.Int64(self.xin.data_ptr()),
            fx.Int64(self.idsn.data_ptr()),
            fx.Int64(self.wtsw.data_ptr()),
            fx.Int64(rt.parity.data_ptr()),
            fx.Int64(rt.expected.data_ptr()),
            fx.Int32(self.local),
            *sk,
            st,
        )
        y = self.y[:t] if out is None else out
        legs.go(
            rf,
            self.dc.ptr,
            self.wl + o["fr"],
            self.req.data_ptr() + 2 * post.PART,
            self.genr.data_ptr(),
            n,
            self.req.data_ptr(),
            self.rb[M].data_ptr(),
            self.late.data_ptr(),
            self.comb_out.data_ptr(),
            y.data_ptr(),
            0,
            self.fd,
            live,
            t,
            *sr,
            st,
        )
        return y

    def close(self) -> None:
        """Release the windows. Idempotent; synchronise first if a call may still be in flight."""
        for rt in self.rts.values():
            rt.close()
        self.rts = {}
        for h in (self.link, self.node_dc):
            if h is not None:
                h.close()
        self.link = self.node_dc = None
        self.cur, self.sets = None, {}


__all__ = [
    "SmallNode",
    "node_layout",
    "node_vmm_bytes",
    "node_window_bytes",
    "rail_layout",
    "rail_vmm_bytes",
    "rail_window_bytes",
]
