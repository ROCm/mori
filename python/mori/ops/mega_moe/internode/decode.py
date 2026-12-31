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
"""Regime D of the internode op: small calls, up to ``config.NETS``' rows a rank.

A call of ``n`` rows is three launches on the caller's stream:

1. the exchange leg (:func:`build_exchange`): this rank's rows as the fp8 1x32 wire, its ids on the peer's node and its
weights, posted to the rail peer; 2. the node kernel (``_vendor/small_node``) over 2 n rows: the own rows, then the
peer's, read from the wire as they land; its combine posts the relayed rows' bf16 sums back; 3. the return leg
(:func:`build_return`): waits for the peer's sums of this rank's rows and adds them to the own node's.

A QP carries ``ceil(n / QPS)`` rows. No host work a call once its row count is prepared (:meth:`Decode.prepare`).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import T, const_expr, range_constexpr, rocdl
from mori.tensor_utils import from_gpu_ptr

from .. import route_state as _rs
from .._vendor import comm_ops
from .._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from .._vendor.small_node import config as cfg
from .._vendor.small_node import kernel as node_kernel
from .._vendor.small_node.config import CHUNKS, CUT, QPS, WORLD
from .._vendor.tensor_shim import _run_compiled, launcher, start
from . import shared as _shared
from .rail import (
    BLOCK, DRAIN_LAG, PART, SYS_CM, UNIT, WAVE, WT, Rail, at, bf16_add, ccqe_tag, drain, f32_of, gda_of,
    landed_bf16, load4, node_id, post, post_desc, put_bytes, quant, rail_layout, rail_vmm_bytes, rows_of, store4,
)  # fmt: skip

UQ, UA = 8, 4  # units a thread quantizes, adds or copies at most
CNT = 128  # bytes between the QPs' counters
#: a leg build for the calls up to so many rows, then one for the instance's
LEG_ROWS = (32, 128)


# fmt: off
def _ceil(a, b):
    return -(-a // b)


# --- the legs -----------------------------------------------------------------------------------------------------


def _shape(rows, nu, unit):
    """(workgroups a QP, units a thread) for ``rows`` rows of ``nu`` units, at most ``unit`` a thread."""
    w = max(1, _ceil(rows * nu, BLOCK * unit))
    return w, _ceil(_ceil(_ceil(rows * nu, w), 4) * 4, BLOCK)


def _span(n, nu, w, i):
    """Units [u0, u1) of workgroup ``i`` of ``w`` over ``n`` rows, whole 32-groups."""
    units = n * fx.Int32(nu)
    sp = ((units + fx.Int32(w - 1)) // fx.Int32(w) + fx.Int32(3)) // fx.Int32(4) * fx.Int32(4)
    u0 = i * sp
    return u0, (u0 + sp < units).select(u0 + sp, units)


def _mine(u0, u1, unroll, tid):
    """This thread's units of [u0, u1), and each clamped into it."""
    us = [u0 + fx.Int32(k * BLOCK) + tid for k in range(unroll)]
    return [(u, (u < u1).select(u, u0)) for u in us]


@flyc.jit
def _entries(src, dst, e0, e1, unroll, tid, limit, fill, value):
    """int32 entries [e0, e1) of ``src`` through ``value`` to ``dst``, written through; ``fill`` from entry ``limit``
    on."""
    rs, rd = create_buffer_resource_from_addr(src), create_buffer_resource_from_addr(dst)
    for k in range_constexpr(unroll):
        e = e0 + fx.Int32(k * BLOCK) + tid
        if e < e1:
            v = fx.Int32(fill)
            if e < limit:
                v = fx.Int32(buffer_load(rs, e, vec_width=1, dtype=T.i32))
            buffer_store(value(v), rd, e, cache_modifier=WT)


@flyc.jit
def _post_part(dev_comm, fdesc, ctx, lane, posts, gp, rp, cnt, others, fault):
    """A wave posts its QP's part once the ``others`` workgroups have written their rows: ``posts`` = (regions, rows,
    first row, word) with one generation. ``fault`` (tests): every word some 80 us ahead of its rows too."""
    gda = gda_of(dev_comm)
    if const_expr(others > 0):
        if lane == fx.Int32(0):
            comm_ops.spin_until_ge_i32_agent(cnt, fx.Int32(others))
            comm_ops.store_i32_global_system_monotonic(cnt, fx.Int32(0))
    g = comm_ops.load_i64_global_agent(gp) + fx.Int64(1)
    req = fx.Int64(0)
    for regs, n, r0, word in posts:
        if const_expr(fault):
            post(gda, fdesc, ctx, lane, regs, n, r0, word, g, nd=fx.Int32(0))
            for _ in range(fx.Int32(0), fx.Int32(32), fx.Int32(1)):
                rocdl.s_sleep(100)
        req = post(gda, fdesc, ctx, lane, regs, n, r0, word, g)
    if lane == fx.Int32(0):
        comm_ops.store_i64_global(rp, fx.Int64(req))
        comm_ops.store_i64_global(gp, g)


def _cut_unit(u, b0, m, nu):
    """Row-major unit ``u`` of a QP's ``m`` rows from unit ``b0`` on -> its place in the wire of two column parts."""
    r, first, rest = (u - b0) // fx.Int32(nu), fx.Int32(CUT // UNIT), fx.Int32(nu - CUT // UNIT)
    c = u - b0 - r * fx.Int32(nu)
    return b0 + (c < first).select(r * first + c, m * first + r * rest + c - first)


def _wire_posts(planes, H, n, m, r0, q, words, chunks, cut):
    """:func:`_post_part`'s posts of the fp8 wire of QP ``q``'s rows [r0, r0 + m), ``planes`` = (source, landing) of the
    rows and of their scales: a word a column part (``cut``; the first one with the scales), or a row chunk."""
    S = H // 32
    (sq, dq), (ss, ds) = planes
    if cut:
        o = at(fx.Int64(0), r0, H)
        o2, w2 = at(o, m, CUT), at(words, fx.Int32(QPS) + q, 8)
        first = [(sq + o, dq + o, fx.Int64(CUT)), (at(ss, r0, S), at(ds, r0, S), fx.Int64(S))]
        return [(first, m, fx.Int32(0), at(words, q, 8)), ([(sq + o2, dq + o2, fx.Int64(H - CUT))], m, fx.Int32(0), w2)]
    c = (n + fx.Int32(QPS * chunks - 1)) // fx.Int32(QPS * chunks)
    regs, posts = [(sq, dq, fx.Int64(H)), (ss, ds, fx.Int64(S))], []
    for i in range(chunks):
        left = m - fx.Int32(i) * c
        left = (left > fx.Int32(0)).select(left, fx.Int32(0))
        posts.append((regs, (left < c).select(left, c), r0 + fx.Int32(i) * c, at(words, q * fx.Int32(chunks) + fx.Int32(i), 8)))
    return posts


@functools.cache
def build_exchange(H: int, K: int, rows: int, chunks: int = 1, cut: bool = False, sh=None, fault: bool = False):
    """The exchange leg of calls of up to ``rows`` rows: ``n`` rows a rank, of which the caller's ``t``; the others have
    ids -1, weights 0 and any wire. Part 1 (contexts [0, QPS)): the fp8 wire, in ``chunks`` row chunks a QP or in two
    column parts (``cut``), a word each. Part 0 (contexts [QPS, 2 QPS)): the ids on the peer's node [lo, lo + ne), and the
    weights. ``sh``: the shared expert's x quant and GEMM1 in the workgroups behind ``.groups``."""
    nu, cmax = H // UNIT, _ceil(rows, QPS)
    P, uq = _shape(cmax, nu, UQ)
    ui, groups = _ceil(cmax * K, BLOCK), QPS * (P + 1)
    roles = sh.roles("x") if sh else None

    def exchange(dev_comm: fx.Int64, wl: fx.Int64, words: fx.Int64, gens: fx.Int64, reqs: fx.Int64, cnt: fx.Int64,
                 fdesc: fx.Int64, n: fx.Int32, t: fx.Int32, x: fx.Int64, ids: fx.Int64, wts: fx.Int64, xq: fx.Int64, xs: fx.Int64,
                 ids_w: fx.Int64, wts_w: fx.Int64, d_xq: fx.Int64, d_xs: fx.Int64, d_ids: fx.Int64, d_wts: fx.Int64,
                 lo: fx.Int32, ne: fx.Int32, sh_n: fx.Int32, sh_b: fx.Int64, sh_w: fx.Int64, sh_s: fx.Int64):
        bid, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
        lane, z = tid % fx.Int32(WAVE), fx.Int32(0)
        if const_expr(roles is not None):
            lds = fx.SharedAllocator().allocate(roles.storage).peek()
            if bid >= fx.Int32(groups):
                roles.exchange(lds, bid - fx.Int32(groups), tid, sh_n, x, sh_b, sh_w, sh_s)
        if bid < fx.Int32(QPS * P):  # the wire
            q, p = bid // fx.Int32(P), bid % fx.Int32(P)
            r0, m = rows_of(n, QPS, q)
            if m > z:
                b0 = r0 * fx.Int32(nu)
                u0, u1 = (b0 + u for u in _span(m, nu, P, p))
                u1 = (u1 < t * fx.Int32(nu)).select(u1, t * fx.Int32(nu))
                if u0 < u1:
                    rq, rs = create_buffer_resource_from_addr(xq), create_buffer_resource_from_addr(xs)
                    us = _mine(u0, u1, uq, tid)
                    raws = [load4(x, uc) for _, uc in us]
                    for k in range_constexpr(uq):
                        u = us[k][0]
                        fp8, e8m0 = quant(raws[k])  # (every lane: a group's four shuffle)
                        if u < u1:
                            put_bytes(rq, (_cut_unit(u, b0, m, nu) if cut else u) * fx.Int32(8), fp8)
                            put_bytes(rs, u // fx.Int32(4), e8m0.to(fx.Int8))
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                cq = at(cnt, q, CNT)
                if p == z:
                    if tid < fx.Int32(WAVE):
                        part1 = fx.Int64(PART)
                        posts = _wire_posts(((xq - wl, d_xq), (xs - wl, d_xs)), H, n, m, r0, q, words + part1, chunks, cut)
                        _post_part(dev_comm, fdesc, q, lane, posts, at(gens, q, 8) + part1, at(reqs, q, 8) + part1, cq, P - 1,
                                   fault)
                else:
                    if tid == z:
                        comm_ops.atomic_add_agent(cq, fx.Int32(1))
        elif bid < fx.Int32(groups):  # ids and weights
            q = bid - fx.Int32(QPS * P)
            r0, m = rows_of(n, QPS, q)
            if m > z:
                e0, limit = r0 * fx.Int32(K), t * fx.Int32(K)
                e1 = e0 + m * fx.Int32(K)
                _entries(ids, ids_w, e0, e1, ui, tid, limit, -1, lambda v: node_id(v, lo, ne))
                _entries(wts, wts_w, e0, e1, ui, tid, limit, 0, lambda v: v)
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if tid < fx.Int32(WAVE):
                    regs = [(ids_w - wl, d_ids, fx.Int64(4 * K)), (wts_w - wl, d_wts, fx.Int64(4 * K))]
                    _post_part(dev_comm, fdesc, q + fx.Int32(QPS), lane, [(regs, m, r0, at(words, q, 8))], at(gens, q, 8),
                               at(reqs, q, 8), cnt, 0, fault)

    parts = f"_c{chunks}" + ("_ct" if cut else "") + ("_flt" if fault else "") + (sh.tag() if sh else "")
    launch = launcher(exchange, f"mmi_exchange_h{H}_k{K}_r{rows}{parts}{ccqe_tag()}", attrs=roles.attrs if sh else None)
    launch.groups = groups
    return launch


@functools.cache
def build_return(H: int, rows: int, sh=None):
    """The return leg of calls of up to ``rows`` rows: ``out`` = bf16(own node's sums ``base`` + the peer's landed ones),
    which came chunk-major (512 columns at a time) in a QP's rows, for the caller's ``t`` rows; one workgroup a QP drains
    the CQs of both legs. ``sh``: the shared expert's GEMM2 in the first ``sh_g`` workgroups, its rows added to the bf16
    sum."""
    nu, col = H // UNIT, 512 // UNIT
    A, ua = _shape(_ceil(rows, QPS), nu, UA)
    roles = sh.roles("r") if sh else None

    def back(dev_comm: fx.Int64, words: fx.Int64, gens: fx.Int64, reqs: fx.Int64, reqx: fx.Int64, fdesc: fx.Int64, n: fx.Int32,
             t: fx.Int32, landed: fx.Int64, base: fx.Int64, out: fx.Int64, late: fx.Int64, sh_n: fx.Int32, sh_b: fx.Int64,
             sh_w: fx.Int64, sh_s: fx.Int64, sh_w2: fx.Int64, sh_s2: fx.Int64):
        bid, tid, z = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x), fx.Int32(0)
        plane = None
        if const_expr(roles is not None):
            lds = fx.SharedAllocator().allocate(roles.storage).peek()
            n2, plane = roles.tail_groups(sh_n), roles.out(sh_b)
            if bid < n2:
                roles.tail(lds, bid, tid, sh_n, sh_b, sh_w, sh_s, sh_w2, sh_s2)
            bid = (bid < n2).select(fx.Int32(1 << 20), bid - n2)  # (past every kind below)
        if bid < fx.Int32(QPS * A):
            q, a = bid // fx.Int32(A), bid % fx.Int32(A)
            r0, m = rows_of(n, QPS, q)
            if m > z:
                b0 = r0 * fx.Int32(nu)
                u0, u1 = (b0 + u for u in _span(m, nu, A, a))
                if tid == z:
                    g = comm_ops.load_i64_global_agent(at(gens, q, 8))  # of the node kernel's own return
                    comm_ops.spin_until_ge_i64_system(at(words, q, 8), g)
                fx.barrier()
                if const_expr(roles is not None):
                    if u0 < u1:
                        roles.wait_rows(u0 // fx.Int32(nu), (u1 - fx.Int32(1)) // fx.Int32(nu) + fx.Int32(1), tid, sh_n, sh_b)
                us, reads = _mine(u0, u1, ua, tid), []
                for _, u in us:
                    rr = (u - b0) // fx.Int32(nu)
                    c = u - b0 - rr * fx.Int32(nu)
                    g = c // fx.Int32(col)
                    w = b0 + (g * m + rr) * fx.Int32(col) + c - g * fx.Int32(col)
                    reads.append((w, load4(landed, w, SYS_CM), load4(base, u), None if plane is None else load4(plane, u)))
                for k in range_constexpr(ua):
                    u, (w, new, own, s) = us[k][0], reads[k]
                    if u < u1:
                        y = bf16_add(f32_of(own), f32_of(list(landed_bf16(landed, w, *new, late))))
                        if const_expr(s is not None):
                            y = bf16_add(f32_of(y), f32_of(s))
                        if u < t * fx.Int32(nu):
                            store4(out, u, y)
        elif bid < fx.Int32(QPS * (A + 1)):
            q = bid - fx.Int32(QPS * A)
            if (q < n) & (tid < fx.Int32(WAVE)):
                gda = gda_of(dev_comm)
                drain(gda, fdesc, q, comm_ops.load_i64_global_agent(at(reqs, q, 8)))
                drain(gda, fdesc, fx.Int32(QPS) + q, comm_ops.load_i64_global_agent(at(reqx, q, 8)))

    launch = launcher(back, f"mmi_return_h{H}_r{rows}{ccqe_tag()}{sh.tag() if sh else ''}", attrs=roles.attrs if sh else None)
    launch.groups = QPS * (A + 1)
    return launch


# --- sizes --------------------------------------------------------------------------------------------------------


def _align(v: int, a: int) -> int:
    return -(-int(v) // a) * a


def node_layout(network: str, cap: int) -> dict:
    """Byte offsets of a runtime's node window and ``total``; ``nvm``: rows of its GEMM1 output (every m-tile the node's
    rows can fill), ``blocks``: GEMM2 count words."""
    net = cfg.NETS[network]
    W, H, K = WORLD, net["hidden"], net["topk"]
    epr = net["experts"] // (2 * W)
    slots = _align(W * cap, 64)
    nvm = min(epr * slots, W * cap * min(K, epr) + 64 * epr) + 256
    meta = 2 * epr * slots + 256  # halves by launch parity
    lay, o = {}, 0
    for name, nb in (
        ("rows", W * cap * H),  # fp8 token rows, row source * cap + token
        ("scales", W * cap * H // 32), ("srcmap", 4 * meta), ("wts", 4 * meta),
        ("running", 4 * 4 * epr * W),  # halves of two route classes
        ("count_done", 4 * 4 * W), ("comb_inp", max(W * cap, cap * K) * 2 * H),
        ("rs_xdb", 8 * 32),  # the groups' tags
        ("phys_cnt", 16 * (((epr * 8 + 127) // 128) * 128)),  # 16-slot epoch-tagged received rows per local expert
    ):
        lay[name] = o
        o = _align(o + nb, 256)
    return dict(lay, total=o, nvm=nvm, blocks=max(_ceil(nvm, 64), _ceil(W * cap * K, 32) + epr))


def window_bytes(network: str, m_max: int) -> tuple:
    """(node, rail) window bytes of an instance of ``m_max`` rows a rank."""
    net = cfg.NETS[network]
    node = sum(node_layout(network, c)["total"] for c in cfg.caps_for(network, m_max))
    return node, rail_layout(net["hidden"], net["topk"], m_max)["total"]


def vmm_bytes(network: str, m_max: int) -> tuple:
    """``per_rank_vmm`` of its 8-rank node and its 16-rank rail communicator: the windows and their device
    communicators'."""
    node = sum(_align(node_layout(network, c)["total"], 64 << 20) for c in cfg.caps_for(network, m_max))
    return node + (256 << 20), rail_vmm_bytes(window_bytes(network, m_max)[1])


# --- the instance -------------------------------------------------------------------------------------------------


class _Runtime:
    """One capacity of the node kernel (``cap`` own and relayed rows a rank): its window, protocol words and tables."""

    def __init__(self, d: "Decode", cap: int):
        self.d, self.cap = d, cap
        self.mem = self.win = None
        dev, lay, W, epr, H = d.device, node_layout(d.network, cap), WORLD, d.epr, d.net["hidden"]
        S = node_kernel.DispatchSlot
        try:
            self.mem = d.node_comm.alloc_mem(lay["total"], cached=False)
            if not self.mem.uncached:
                raise RuntimeError("the node kernel needs an uncached window (ROCm >= 7.14)")
            self.win = d.node_comm.register_window(self.mem.ptr, self.mem.size)
            base = self.mem.ptr
            from_gpu_ptr(base, (self.mem.size,), torch.uint8).zero_()
            # source flags below any launch's, also a cut one's (its epoch - 1)
            from_gpu_ptr(base + lay["count_done"], (4 * W,), torch.int32).fill_(-1)
            self.rows = from_gpu_ptr(base + lay["rows"], (W * cap * H,), torch.uint8).view(torch.float8_e4m3fn).view(W * cap, H)
            self.scales = from_gpu_ptr(base + lay["scales"], (W * cap * H // 128,), torch.int32).view(W * cap, H // 128)
            # the rank's own words, zero at the first launch
            words = {
                S.LAUNCH_EPOCH: 1, S.WORK_HEAD: 8 * 16, S.GROUP_DONE: 1, S.G2_CNT: lay["blocks"], S.G2_READY: lay["blocks"],
                S.SEND_CNT: 2 * (W * epr + 1) + 1, S.RS_CNT: 32, S.FS_CNT: 1, S.FC_CNT: 1,
            }
            own = torch.zeros((len(words), max(words.values())), dtype=torch.int64, device=dev)  # (a line or more apart)
            peers = [base + (p - d.node_dc.lsa_rank) * d.node_dc.per_rank_size for p in range(W)]
            p2p = {S.P2P_TOKEN: "rows", S.P2P_SCALE: "scales", S.P2P_WEIGHT: "wts", S.P2P_SRCMAP: "srcmap",
                   S.P2P_RUNNING: "running", S.P2P_COUNT_DONE: "count_done", S.P2P_COMB_INP: "comb_inp", S.P2P_XDB: "rs_xdb"}
            tables = torch.tensor([[p + lay[r] for p in peers] for r in p2p.values()], dtype=torch.int64, device=dev)
            self._keep = own, tables
            t = self._template = [0] * len(S)
            for i, s in enumerate(words):
                t[s] = own[i].data_ptr()
            for i, s in enumerate(p2p):
                t[s] = tables[i].data_ptr()
            for s, r in ((S.RUNNING, "running"), (S.COUNT_DONE, "count_done"), (S.STIDS, "srcmap"), (S.SWEIGHTS, "wts"),
                         (S.COMB_INP, "comb_inp"), (S.XDB, "rs_xdb"), (S.PHYS_CNT, "phys_cnt")):
                t[s] = base + lay[r]
            t[S.G1_Q], t[S.G1_QS], t[S.OUT] = (v.data_ptr() for v in (d.s1_out, d.s1_osd, d.comb_out))
            t[S.ROUTE_STATE] = 0
            self.phys_cnt_stride = ((epr * 8 + 127) // 128) * 128
            self.p2p_phys_cnt = torch.tensor([p + lay["phys_cnt"] for p in peers], dtype=torch.int64, device=dev)
            self.epoch_word = own[0]
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for h in (self.win, self.mem):
            if h is not None:
                h.close()
        self.win = self.mem = None


class Decode:
    """Regime D of one network, up to ``m_max`` rows a rank: the two rail legs and the node kernel.

    ``node_comm``: the node's 8-rank cco Communicator, one LSA team with uncached windows; ``rail_comm``: the 16-rank one,
    rank ``node * 8 + local``. ``shared``: calls may add the shared expert of this rank's rows. Collective."""

    def __init__(self, node_comm, rail_comm, *, network: str, m_max: int, shared: bool, device):
        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements

        props = torch.cuda.get_device_properties(device)
        if not props.gcnArchName.startswith("gfx950") or props.multi_processor_count != 256:
            raise RuntimeError("regime D needs gfx950 with 256 CUs")
        net = self.net = cfg.NETS[network]
        self.network, self.m_max, self.device, self.node_comm = network, int(m_max), device, node_comm
        self.epr = net["experts"] // (2 * WORLD)
        self.rail = self.node_dc = None
        self.runtimes: dict = {}
        #: by row count: (runtime, relay descriptor, kernel settings, node kernel)
        self.sets: dict = {}
        #: dispatch tables by (W2, its scales, row count, route_state ptr)
        self.tables: dict = {}
        self._fronts: dict = {}
        self._route_update: dict = {}
        caps, H = cfg.caps_for(network, self.m_max), net["hidden"]
        try:
            r = CCODevCommRequirements()
            r.gda_connection_type = GDA_CONNECTION_NONE
            r.gda_signal_count = r.gda_counter_count = r.sdma_queue_count = 0
            self.node_dc = node_comm.create_dev_comm(r)  # for the peers' window addresses
            if self.node_dc.lsa_size != WORLD:
                raise RuntimeError(f"the node communicator must be one LSA team, lsa_size={self.node_dc.lsa_size}")
            self.rail = Rail(rail_comm, hidden=H, topk=net["topk"], experts=net["experts"], m_max=self.m_max, contexts=2 * QPS,
                             device=device)
            self.fdesc = post_desc(self.rail.dc.ptr, self.rail.win.handle, self.rail.peer, 2 * QPS, device)
            if int(self.fdesc[:, -1].min()) <= DRAIN_LAG + 3 * CHUNKS + H // 512 + 1:  # what a call posts on a QP
                raise RuntimeError("regime D needs deeper send queues")
            self.y = torch.empty((self.m_max, H), dtype=torch.bfloat16, device=device)
            self.cnt = torch.zeros((2, QPS * CNT // 4), dtype=torch.int32, device=device)  # of the exchange, of the return
            self.shared = _shared.SharedMxD(network, device) if shared else None
            # what the runtimes share: GEMM1's output and the combine's
            nvm = max(node_layout(network, c)["nvm"] for c in caps)
            self.s1_out = torch.zeros((nvm, net["inter"]), dtype=torch.uint8, device=device)
            self.s1_osd = torch.zeros((nvm, net["inter"] // 32), dtype=torch.uint8, device=device)
            self.comb_out = torch.zeros((max(caps), H), dtype=torch.bfloat16, device=device)
            for c in caps:
                self.runtimes[c] = _Runtime(self, c)
            torch.cuda.synchronize()
            node_comm.barrier()
            rail_comm.barrier()
        except Exception:
            self.close()
            raise

    def prepare(self, n: int) -> None:
        """The relay descriptor and the kernels of calls of ``n`` rows a rank (eager)."""
        R, o, M = self.rail, self.rail.off, self.m_max
        K, H, D = self.net["topk"], self.net["hidden"], node_kernel.Relay
        words = {
            # a relayed token t >= n is row M + t - n of the landed planes
            D.FIRST: n, D.WORDS: R.wl + o["fx"], D.GENS: R.genx.data_ptr(), D.XQ: R.xq[M - n :].data_ptr(),
            D.XS: R.xs[M - n :].data_ptr(), D.IDS: R.ids[M - n :].data_ptr(), D.WTS: R.wtl.data_ptr() - n * K * 4,
            D.LATE: R.late.data_ptr() + 8,
            D.SUMS: R.rb.data_ptr(), D.CNT: self.cnt[1].data_ptr(), D.RET_GENS: R.genr.data_ptr(),
            D.RET_REQS: R.reqr.data_ptr(), D.FDESC: self.fdesc.data_ptr(), D.O_SUMS: o["rb"], D.D_SUMS: o["rb"] + M * H * 2, D.RET_WORDS: o["fr"],
        }
        desc = torch.tensor([words[i] for i in D], dtype=torch.int64, device=self.device)
        kw = cfg.kernel_kwargs(self.network, n)
        self.sets[n] = self.runtimes[cfg.runtime_cap(n)], desc, kw, node_kernel.build(**kw)
        for key in {(k[0], k[1], k[3]) for k in self.tables}:
            self._table(key[:2], n, key[2])

    def _table(self, key: tuple, n: int, rs_ptr: int = 0) -> None:
        rt, desc = self.sets[n][:2]
        S = node_kernel.DispatchSlot
        t = list(rt._template)
        t[S.W2], t[S.W2_SCALE], t[S.RELAY], t[S.ROUTE_STATE] = *key, desc.data_ptr(), int(rs_ptr)
        self.tables[(*key, n, int(rs_ptr))] = torch.tensor(t, dtype=torch.int64, device=self.device)

    def add_layer(self, w, route: _rs.RouteState | None = None) -> None:
        """The dispatch tables of layer ``w`` for every row count prepared: a graph may then capture its calls."""
        key = w.w2.data_ptr(), w.w2_scale.data_ptr()
        rs_ptrs = (0,) if route is None else (0, route.data_ptr())
        for n in self.sets:
            for rs_ptr in rs_ptrs:
                if (*key, n, rs_ptr) not in self.tables:
                    self._table(key, n, rs_ptr)

    def warmup_route_state(self, *, use_route_state: bool = False, eplb=None) -> None:
        """Pre-compile per-node 8-rank route_state update and fused EPLB kernels before CUDA Graph capture."""
        if not (use_route_state or eplb is not None):
            return
        st_cur = torch.cuda.current_stream(self.device)
        n_phys = WORLD * self.epr
        scratch_rs = _rs.make_route_state(
            torch.arange(n_phys, dtype=torch.int32, device=self.device).unsqueeze(1),
            torch.ones(n_phys, dtype=torch.int32, device=self.device),
            world_size=WORLD,
            policy=_rs.LplbPolicy(algo="off"),
        )
        for rt in self.runtimes.values():
            stride = rt.phys_cnt_stride
            ru = self._route_update.get(stride)
            if ru is None:
                ru = _rs.compile_route_state_update(
                    npes=WORLD, epr=self.epr, phys_cnt_stride=stride, slot_direct=True
                )
                self._route_update[stride] = ru
            _run_compiled(
                ru,
                fx.Int64(scratch_rs.data_ptr()),
                fx.Int64(rt.p2p_phys_cnt.data_ptr()),
                fx.Int64(rt.epoch_word.data_ptr()),
                fx.Int32(1),
                fx.Stream(st_cur.cuda_stream),
            )
            if eplb is not None:
                eplb._warmup_fused(
                    phys_cnt_stride=stride,
                    slot_direct=True,
                    p2p_phys_cnt_ptr=rt.p2p_phys_cnt.data_ptr(),
                    expected_ptr=rt.epoch_word.data_ptr(),
                    stream=st_cur,
                )
        if eplb is not None:
            eplb.warmup_post_step(stream=st_cur)

    def _run_route_state_update(self, rt: _Runtime, route: _rs.RouteState) -> None:
        st = torch.cuda.current_stream(self.device)
        if route.eplb is not None and not route.post_step:
            route.eplb._launch_fused_step(
                route,
                p2p_phys_cnt_ptr=rt.p2p_phys_cnt.data_ptr(),
                expected_ptr=rt.epoch_word.data_ptr(),
                phys_cnt_stride=rt.phys_cnt_stride,
                slot_direct=True,
                num_passes=1,
                stream=st,
            )
            return
        ru = self._route_update.get(rt.phys_cnt_stride)
        if ru is None:
            ru = _rs.compile_route_state_update(
                npes=WORLD, epr=self.epr, phys_cnt_stride=rt.phys_cnt_stride, slot_direct=True
            )
            self._route_update[rt.phys_cnt_stride] = ru
        _run_compiled(
            ru,
            fx.Int64(route.data_ptr()),
            fx.Int64(rt.p2p_phys_cnt.data_ptr()),
            fx.Int64(rt.epoch_word.data_ptr()),
            fx.Int32(1),
            fx.Stream(st.cuda_stream),
        )

    def _kernel(self, n: int, spec):
        """The node kernel of ``n`` rows, with GEMM1 units of the shared expert where it runs there."""
        _, _, kw, launch = self.sets[n]
        if spec is None or spec.place != "k":
            return launch
        if (n, spec) not in self._fronts:
            self._fronts[n, spec] = node_kernel.build(**kw, front=spec.roles("k"))
        return self._fronts[n, spec]

    def __call__(self, x, wts, ids, w, n: int, shared=None, shared_rows: int = 0, out=None,
                 route: _rs.RouteState | None = None):
        """One call of ``n`` rows a rank, this rank's ``x`` bf16 [t, H], ``wts`` fp32 and ``ids`` int32 [t, K] (0 < t <=
        n), layer ``w``. ``shared``: the shared expert's weights (or Kimi K3's ``shared.Rows``), run for the first
        ``shared_rows`` rows. Returns bf16 [t, H]: ``out`` or a view of this instance's buffer."""
        rs_ptr = 0 if route is None else route.data_ptr()
        key = w.w2.data_ptr(), w.w2_scale.data_ptr(), n, rs_ptr
        if key not in self.tables:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{n} rows or this layer are new: warmup() or one eager call before a graph capture")
            if n not in self.sets:
                self.prepare(n)
            self.add_layer(w, route=route)
        R, o, M, t, net = self.rail, self.rail.off, self.m_max, int(x.shape[0]), self.net
        H, K = net["hidden"], net["topk"]
        spec, args = None, {}
        if shared is not None:
            units = getattr(shared, "units", self.shared)  # (Kimi K3's rows bring their own)
            spec = units.spec(n, shared.fmt == "mxfp4")
            args = {leg: units.leg_args(leg, spec, shared_rows, shared) for leg in "xr"}
        sx, sr = (args.get(leg, (0,) * 7) for leg in "xr")  # (extra workgroups, rows, buffer, W1, W2 and their scales)
        rows = next((r for r in LEG_ROWS if n <= r), self.m_max)
        rt, _, kw, _ = self.sets[n]
        leg = build_exchange(H, K, rows, CHUNKS if kw["cap"] >= 1024 else 1, kw["cut"], spec)
        fdesc = self.fdesc.data_ptr()
        start(leg, R.dc.ptr, R.wl, o["fx"], R.genx.data_ptr(), R.reqx.data_ptr(), self.cnt[0].data_ptr(), fdesc, n, t,
              *(v.data_ptr() for v in (x, ids, wts, R.xq, R.xs, R.ids, R.wts)), o["xq"] + M * H, o["xs"] + M * H // 32,
              o["ids"] + M * K * 4, o["wtl"], R.lo_peer, R.enode, *sx[1:5], leg.groups + sx[0])
        if route is not None and route.eplb is not None and route.eplb.has_pending_fused():
            route.eplb.flush_pending_fused()
        node = self._kernel(n, spec)
        front = sx[1:5] if spec is not None and spec.place == "k" else ()
        start(node, *(v.data_ptr() for v in (rt.rows, rt.scales, w.w1, w.w1_scale, self.s1_out, self.s1_osd, self.tables[key])),
              2 * n, t, *(v.data_ptr() for v in (x, ids, wts)), R.local, R.lo, *front, node.groups)
        y = self.y[:t] if out is None else out
        leg = build_return(H, rows, spec)
        start(leg, R.dc.ptr, R.wl + o["fr"], R.genr.data_ptr(), R.reqr.data_ptr(), R.reqx.data_ptr(), fdesc, n, t,
              *(v.data_ptr() for v in (R.rb[M:], self.comb_out, y, R.late)), *sr[1:], leg.groups + sr[0])
        if route is not None:
            self._run_route_state_update(rt, route)
        return y

    def close(self) -> None:
        """Idempotent; :class:`~.rail.Rail`'s rules."""
        for h in (*self.runtimes.values(), self.rail, self.node_dc):
            if h is not None:
                h.close()
        self.runtimes, self.sets, self.tables, self._fronts = {}, {}, {}, {}
        self.rail = self.node_dc = None
