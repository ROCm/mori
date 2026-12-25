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
"""The rail side of the internode op: a window on the 16-rank communicator, GDA connections to the rail peer only, and
what its kernels share.

Rank ``node * 8 + local`` talks over RDMA only to rank ``(1 - node) * 8 + local`` (``GDA_CONNECTION_RAIL``: QPs to that
peer, empty endpoint slots for every other rank). A leg (x: the exchange, r: the return) goes in parts; a QP's part is
some writes and then a generation word, so the word lands last (RC order). The reader can still see it before the bytes
written ahead of it (PCIe relaxed ordering). So the landed planes hold a sentinel between calls, all ones (no finite value
has it): a reader reads a word again while it is the sentinel, at most ``LAND_SPIN`` times, and puts the sentinel back.
"""

import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import T, const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import ReductionOp
from mori.tensor_utils import from_gpu_ptr

from .._vendor import comm_ops
from .._vendor.buffer_ops import buffer_store, create_buffer_resource_from_addr
from .._vendor.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    launcher,
    ptr_buf_tensor,
    start,
)

WAVE, BLOCK = 64, 256  # threads
UNIT = (
    8  # bf16 values a thread's unit (16 B, as fp8 8 B); a 32-group = 4 adjacent lanes
)
SYS_CM = 17  # sc0 sc1: loads and stores past the caches
WT = 19  # sc0 sc1 nt: stores written through, the NIC reads them
PART = 256  # bytes between a leg's parts in the flag words, generations and requests
PARTS = 5  # parts a leg at most: 4, and the probe's
LAND_SPIN = 1 << 16  # polls before a landed word is taken as it is, and counted as lost
DRAIN_LAG = 64  # a leg drains the CQ to this many WQEs behind its post
ALIGN = 4096


# fmt: off
def ccqe_tag() -> str:
    """``_ccqe`` where mori makes the ionic CQs collapsed: a kernel that inlines a CQ poll is cached by name."""
    from mori.jit.core import is_ccqe_enabled

    return "_ccqe" if is_ccqe_enabled() else ""


def gda_of(dev_comm):
    return cco.DevComm(dev_comm).gda(0, doorbell=cco.GdaDoorbell.CALLER_ORDERED)


# --- device helpers -----------------------------------------------------------------------------------------------


def flag(cond):
    return cond.select(fx.Int32(1), fx.Int32(0))


def at(base, i, stride):
    """Address ``base`` + ``i`` strides."""
    return base + fx.Int64(i) * fx.Int64(stride)


def rows_of(rows, nq, q):
    """QP ``q``'s first row and row count of ``rows`` over ``nq`` QPs (ceil(rows / nq) a QP)."""
    nq = fx.Int32(nq)
    c = (rows + nq - fx.Int32(1)) // nq
    left = rows - q * c
    left = (left > fx.Int32(0)).select(left, fx.Int32(0))
    return q * c, (left < c).select(left, c)


def load4(base, u, cm=0):
    """The four int32 of 16-byte unit ``u``."""
    v = fx.Vector(buf_copy_load(ptr_buf_tensor(base, fx.Int32, unit_elems=4), u, fx.Int32, unit_elems=4, cache_modifier=cm))
    return [fx.Int32(v[i]) for i in range_constexpr(4)]


def store4(base, u, words, cm=0):
    v = fx.Vector.from_elements(words, fx.Int32)
    buf_copy_store(ptr_buf_tensor(base, fx.Int32, unit_elems=4), u, v, fx.Int32, unit_elems=4, cache_modifier=cm)


def f32_of(words):
    """Eight bf16 (four int32) as f32."""
    return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16).to(fx.Float32)


def bf16_add(a, b):
    """bf16(f32 + f32) of eight values each, as four int32."""
    v = fx.Vector.from_elements([fx.Float32(a[i]) + fx.Float32(b[i]) for i in range_constexpr(8)], fx.Float32)
    v = v.to(fx.BFloat16).bitcast(fx.Int32)
    return [fx.Int32(v[i]) for i in range_constexpr(4)]


def put_bytes(rsrc, byte, v):
    """``v`` (a list: int32 words) written through at byte ``byte``: the NIC reads or writes there."""
    if isinstance(v, list):
        v = fx.Vector.from_elements(v, fx.Int32)
    buffer_store(v, rsrc, byte, cache_modifier=WT, offset_is_bytes=True)


def quant(raw):
    """Eight bf16 (four int32) -> two fp8 words and their group's E8M0 (1x32, RoundUp); a group's 4 lanes must be
    active."""
    vals = f32_of(raw)
    amax = fx.Float32(1e-10).maximumf(fmath.absf(vals).reduce(ReductionOp.MAX))
    amax = amax.maximumf(amax.shuffle_xor(1, 64))
    amax = amax.maximumf(amax.shuffle_xor(2, 64))
    w = (amax * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(fx.Int32)  # 1 / 448
    bexp = (w >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = ((w & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(bexp + fx.Int32(1), bexp)
    e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
    qs = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    sc = [vals[k] * qs for k in range_constexpr(8)]
    words = []
    for i in (0, 4):
        p = rocdl.cvt_pk_fp8_f32(T.i32, sc[i], sc[i + 1], fx.Int32(0), 0)
        words.append(rocdl.cvt_pk_fp8_f32(T.i32, sc[i + 2], sc[i + 3], p, 1))
    return words, e8m0


def dequant(w0, w1, e):
    """Two fp8 words and their E8M0 -> eight bf16, as four int32."""
    scale, vals = (e << fx.Int32(23)).bitcast(fx.Float32), []
    for w in (w0, w1):
        lo, hi = (cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=w, word_sel=s) for s in (False, True))
        vals += [fx.Float32(v[i]) * scale for v in (lo, hi) for i in range(2)]
    v = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
    return [fx.Int32(v[i]) for i in range_constexpr(4)]


ID_BITS = 10  # of an id on a node (or -1) in the decode exchange, its tag above them


def id_tag(gen):
    """What an id of the decode exchange carries above its ``ID_BITS``: bits of its generation, never those of -1 or 0."""
    return fx.Int32(1 << 20) | (fx.Int32(gen) & fx.Int32((1 << 20) - 1))


def node_id(g, lo, ne):
    """Global expert ``g`` -> its id on the node of experts [lo, lo + ne), -1 if it is not there."""
    ln, neg = g - lo, fx.Int32(-1)
    return (ln < ne).select((ln >= fx.Int32(0)).select(ln, neg), neg)


# --- landing ------------------------------------------------------------------------------------------------------


@flyc.jit
def count_late(cnt, lost):
    """A read that waited, at the 64-bit counter ``cnt``: in its low half, or in its high half if the data never came."""
    comm_ops.atomic_add_agent(cnt + fx.Int64(flag(lost)) * fx.Int64(4), fx.Int32(1))


@flyc.jit
def bf16_unset(w0, w1, w2, w3):
    """Whether one of eight landed bf16 is still the sentinel."""
    bad = fx.Int32(0)
    for w in (w0, w1, w2, w3):
        bad = bad | flag(((w & fx.Int32(0xFFFF)) == fx.Int32(0xFFFF)) | ((w | fx.Int32(0xFFFF)) == fx.Int32(-1)))
    return bad != fx.Int32(0)


@flyc.jit
def landed_bf16(base, u, w0, w1, w2, w3, late):
    """Unit ``u`` of the landed bf16 plane ``base`` from its first read, waited for; the sentinel goes back."""
    if bf16_unset(w0, w1, w2, w3):
        polls, wait = fx.Int32(0), fx.Int32(1)
        while wait != fx.Int32(0):
            rocdl.s_sleep(1)
            w0, w1, w2, w3 = load4(base, u, SYS_CM)
            polls = polls + fx.Int32(1)
            wait = flag(bf16_unset(w0, w1, w2, w3) & (polls < fx.Int32(LAND_SPIN)))
        count_late(late, bf16_unset(w0, w1, w2, w3))
    put_bytes(create_buffer_resource_from_addr(base), u * fx.Int32(16), [fx.Int32(-1)] * 4)
    return w0, w1, w2, w3


# --- the ionic post -----------------------------------------------------------------------------------------------

VENDOR = 0x1DD8  # ionic: AMD Pollara
OP_WRITE = 0x21  # IONIC_V2_OP_RDMA_WRITE
F_INL, F_SIG, F_COLOR = 4, 8, 16  # IONIC_V1_FLAG_*
FD_W = 8  # int64 words of a context's descriptor


def _be32(x):
    b = [(x >> fx.Int32(8 * i)) & fx.Int32(0xFF) for i in range(4)]
    return (b[0] << fx.Int32(24)) | (b[1] << fx.Int32(16)) | (b[2] << fx.Int32(8)) | b[3]


def _hilo(v):
    return fx.Int32(v >> fx.Int64(32)), fx.Int32(v)


def vm_wait():
    """s_waitcnt vmcnt(0) that no memory access moves across."""
    llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt vmcnt(0)", constraints="~{memory}", has_side_effects=True)


@flyc.jit
def post(gda, fdesc, ctx, lane, regs, n, r0, word, g, nd=None):
    """One RDMA post of a wave, the only owner of QP context ``ctx``: lane i < ``nd`` writes rows [r0, r0 + n) of region i
    of ``regs`` (window offsets of row 0 here and at the peer, bytes a row), the next lane ``g`` at window offset ``word``
    (None: no word), then one doorbell. Every region but without rows none (``nd``: that many). Returns the request (qpIdx
    << 32 | end). It writes the ionic WQEs itself: bodies, headers, one system release. A full SQ drains the CQ, with
    ``gda`` None it traps."""
    z, m32 = fx.Int32(0), fx.Int64(0xFFFFFFFF)
    nd = (n > z).select(fx.Int32(len(regs)), z) if nd is None else nd

    def pick(i):
        v = regs[-1][i]
        for j in reversed(range(len(regs) - 1)):
            v = (lane == fx.Int32(j)).select(regs[j][i], v)
        return v

    db = at(fdesc, ctx, FD_W * 8)
    wq, sq, dbr, dbv, w4, keys, bias, cap = (
        comm_ops.load_i64_global_agent(db + fx.Int64(8 * i)) for i in range_constexpr(FD_W))
    p = fx.Int32(comm_ops.load_i64_global_agent(wq))
    done = fx.Int32(comm_ops.load_i64_global_agent(wq + fx.Int64(8)))
    num, qi, cap = fx.Int32(w4), w4 >> fx.Int64(32), fx.Int32(cap)
    end = p + nd + fx.Int32(0 if word is None else 1)
    if const_expr(gda is None):
        if end - done >= cap:
            comm_ops._device_trap()
    else:
        if end - done >= cap:  # one slot stays free
            gda.wait((qi << fx.Int64(32)) | (fx.Int64(end - cap + fx.Int32(1)) & m32), coop=cco.CoopScope.WARP)
    tail = lane == (fx.Int32(-1) if word is None else nd)
    last = nd - fx.Int32(1) if word is None else nd
    row = fx.Int64(r0) * pick(2)
    ln = tail.select(fx.Int32(8), fx.Int32(fx.Int64(n) * pick(2)))
    rh, rl = _hilo(bias + tail.select(fx.Int64(0) if word is None else word, pick(1) + row))
    lh, ll = _hilo(bias + pick(0) + row)
    gh, gl = _hilo(g)
    idx = p + lane
    so, rsq = (idx & (num - fx.Int32(1))) * fx.Int32(64), create_buffer_resource_from_addr(sq)

    def wqe(o, words):
        v = fx.Vector.from_elements(words, fx.Int32)
        buffer_store(v, rsq, so + fx.Int32(o), cache_modifier=SYS_CM, offset_is_bytes=True)

    if lane <= last:
        wqe(16, [_be32(rh), _be32(rl), fx.Int32(keys >> fx.Int64(32)), _be32(ln)])
        wqe(32, [tail.select(a, b) for a, b in ((gl, _be32(lh)), (gh, _be32(ll)), (z, _be32(ln)), (z, fx.Int32(keys)))])
    vm_wait()  # every body before any header, whose color hands it over
    if lane <= last:
        flags = tail.select(fx.Int32(F_INL | F_SIG), fx.Int32(F_SIG)) | ((idx & num) == z).select(fx.Int32(F_COLOR), z)
        nsge = (tail | (ln == z)).select(z, fx.Int32(1))
        wqe(0, [idx, z, fx.Int32(OP_WRITE) | (nsge << fx.Int32(8)) | (flags << fx.Int32(24)), z])
    vm_wait()
    comm_ops.fence_system_release()  # payload and WQEs, before the doorbell
    e64 = fx.Int64(end) & m32
    if lane == z:
        comm_ops.store_i64_global_system_monotonic(dbr, dbv | fx.Int64(end & (num - fx.Int32(1))))
        vm_wait()
        comm_ops.store_i64_global_system_monotonic(wq, (e64 << fx.Int64(32)) | e64)
    vm_wait()
    return (qi << fx.Int64(32)) | e64


@flyc.jit
def drain(gda, fdesc, ctx, req):
    """Context ``ctx``'s CQ to ``DRAIN_LAG`` WQEs behind request ``req`` (completed long ago)."""
    wq = comm_ops.load_i64_global_agent(at(fdesc, ctx, FD_W * 8))
    done, end = fx.Int32(comm_ops.load_i64_global_agent(wq + fx.Int64(8))), fx.Int32(req)
    if end - done > fx.Int32(DRAIN_LAG):
        to = fx.Int64(end - fx.Int32(DRAIN_LAG)) & fx.Int64(0xFFFFFFFF)
        gda.wait(((req >> fx.Int64(32)) << fx.Int64(32)) | to, coop=cco.CoopScope.WARP)


def post_desc(dc_ptr, win, peer, contexts, device):
    """:func:`post`'s descriptors of GDA contexts [0, ``contexts``) to rail peer ``peer`` (ionic QPs), read on the host:
    [wq, sqAddr, dbrAddr, sq_dbval, sqWqeNum | qpIdx << 32, be(lkey) | be(rkey) << 32, iovaBias, SQ credit]. The credit is
    half the smaller of the SQ and the CQ ring (CCQE: the SQ)."""

    def rd(ptr, nb):
        return bytes(from_gpu_ptr(ptr, (nb,), torch.uint8).cpu().numpy().tobytes())

    def be(v):
        return struct.unpack("<I", struct.pack(">I", v))[0]

    # raw cco structs (cco.hpp, core_device_types.hpp): dev comm 256 B, window 32 B, endpoint 224 B
    dc = rd(dc_ptr, 256)
    rank, world, lsa, lsar, _, conn = struct.unpack_from("<6i", dc, 0)
    eps, nqp = struct.unpack_from("<Qi", dc, 88)
    if conn != 3 or lsa <= 0 or world % lsa or rank % lsa != lsar or nqp < contexts:
        raise RuntimeError(f"not a rail device communicator of {contexts} contexts: {(rank, world, lsa, lsar, conn, nqp)}")
    wp = peer * lsa + lsar
    rkeys, lkey, bias = struct.unpack_from("<QII", rd(win, 32), 16)
    keys = be(lkey) | (be(struct.unpack("<I", rd(rkeys + 4 * wp, 4))[0]) << 32)
    rows = []
    for c in range(contexts):
        qi = wp * nqp + c
        ep = eps + 224 * qi
        e = rd(ep, 224)
        vendor = struct.unpack_from("<I", e, 0)[0]
        if vendor != VENDOR:
            raise RuntimeError(f"regime D writes the work requests of ionic NICs (AMD Pollara) only, got NIC vendor {vendor:#x}")
        wq, touch = struct.unpack_from("<II", e, 8)
        sq, dbr, num, dbv = (struct.unpack_from(f, e, 8 + o)[0] for f, o in (("<Q", 24), ("<Q", 56), ("<I", 76), ("<Q", 96)))
        cqn = struct.unpack_from("<I", e, 128 + 44)[0]  # 1: CCQE
        if num < 16 or num & (num - 1) or not sq or not dbr or wq != touch:
            raise RuntimeError(f"context {c}: not a new ionic send queue: depth {num}, posted {wq}, rung {touch}")
        rows.append([ep + 8, sq, dbr, dbv, num | (qi << 32), keys, bias, (min(num, cqn) if cqn >= 64 else num) // 2])
    return torch.tensor([[v - (1 << 64) if v >> 63 else v for v in r] for r in rows], dtype=torch.int64, device=device)


# --- probe and drain -----------------------------------------------------------------------------------------------


@functools.cache
def build_probe(contexts: int):
    """Workgroup q on context q: ``nb`` bytes from window offset ``src`` + q nb on to the peer's ``dst`` + q nb, a word
    behind them, and the wait for both sides'."""
    warp, thread, team = cco.CoopScope.WARP, cco.CoopScope.THREAD, cco.Team.GDA

    def probe(dev_comm: fx.Int64, win: fx.Int64, wl: fx.Int64, words: fx.Int64, gens: fx.Int64, peer: fx.Int32, src: fx.Int64,
              dst: fx.Int64, nb: fx.Int64):
        q, gda = fx.Int32(fx.block_idx.x), gda_of(dev_comm)
        g, off = comm_ops.load_i64_global_agent(at(gens, q, 8)) + fx.Int64(1), fx.Int64(q) * nb
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            gda.put(peer, win, dst + off, win, src + off, nb, coop=thread, team=team, ctx=q)
            gda.put_value(peer, win, at(words, q, 8), g, coop=thread, team=team, ctx=q)
            comm_ops.store_i64_global(at(gens, q, 8), g)
        gda.wait(gda.flush_async(peer, coop=warp, team=team, ctx=q), coop=warp)
        comm_ops.spin_until_ge_i64_system(at(wl + words, q, 8), g)

    return launcher(probe, f"mmi_probe_c{contexts}{ccqe_tag()}", WAVE)


@functools.cache
def build_quiet(contexts: int):
    """Workgroup c returns once every request posted on context c has completed."""

    def quiet(dev_comm: fx.Int64, peer: fx.Int32):
        gda_of(dev_comm).flush_peer(peer, coop=cco.CoopScope.WARP, team=cco.Team.GDA, ctx=fx.Int32(fx.block_idx.x))

    return launcher(quiet, f"mmi_quiet_c{contexts}{ccqe_tag()}", WAVE)


# --- the window ---------------------------------------------------------------------------------------------------


def _align(v: int, a: int = ALIGN) -> int:
    return -(-int(v) // a) * a


def rail_layout(hidden: int, topk: int, m_max: int, inputs: bool = False, own_rows: int = 0) -> dict:
    """Byte offsets of the rail window's planes and ``total``. Rows [0, M) of a plane are this rank's, [M, 2 M) the peer's
    as they land. ``inputs``: also the planes a node layer reads, own rows first, then the peer's. ``own_rows``: that many
    bf16 rows that end where ``rb`` starts."""
    H, K, M = int(hidden), int(topk), int(m_max)
    planes = [
        ("xq", 2 * M * H), ("xs", 2 * M * H // 32), ("ids", 2 * M * K * 4), ("wts", M * K * 4), ("wtl", M * K * 4),
        ("fx", PARTS * PART), ("fr", PARTS * PART),  # the peer's words of the exchange, of the return
        ("x_in", 2 * M * H * 2 * inputs), ("ids_in", 2 * M * K * 4 * inputs), ("wts_in", 2 * M * K * 4 * inputs),
        ("own", int(own_rows) * H * 2), ("rb", 2 * M * H * 2),  # the return: sent, landed
    ]
    lay, o = {}, 0
    for name, nb in planes:
        lay[name] = o = _align(o + nb) - nb if name == "own" else o
        o = _align(o + nb)
    return dict(lay, total=o)


def rail_vmm_bytes(window_bytes: int) -> int:
    """``per_rank_vmm`` of the 16-rank communicator for one rail window: the window and the GDA resources."""
    return _align(window_bytes, 64 << 20) + (256 << 20)


class Rail:
    """One rail window of ``m_max`` rows a rank and its GDA connections, ``contexts`` QPs to the rail peer."""

    def __init__(self, rail_comm, *, hidden: int, topk: int, experts: int, m_max: int, contexts: int, device,
                 inputs: bool = False, own_rows: int = 0):
        from mori.cco import GDA_CONNECTION_RAIL, CCODevCommRequirements

        self.node, self.local = divmod(rail_comm.rank, 8)
        self.peer = 1 - self.node  # the other node's index in the rail team
        self.H, self.K, self.M = H, K, M = int(hidden), int(topk), int(m_max)
        self.enode = int(experts) // 2
        self.lo, self.lo_peer = self.node * self.enode, self.peer * self.enode
        self.contexts, self.comm, self.device = contexts, rail_comm, device
        self.mem = self.win = self.dc = None
        try:
            o = self.off = rail_layout(H, K, M, inputs, own_rows)
            self.mem = rail_comm.alloc_mem(o["total"])
            self.win = rail_comm.register_window(self.mem.ptr, o["total"])
            r = CCODevCommRequirements()
            r.gda_connection_type = GDA_CONNECTION_RAIL
            r.gda_context_count = contexts
            r.gda_signal_count = r.gda_counter_count = 0
            self.dc = rail_comm.create_dev_comm(r)
            conn = self.dc._dev_comm.gda_conn_type
            if (self.dc.lsa_size, self.dc.lsa_rank, conn) != (8, self.local, GDA_CONNECTION_RAIL):
                raise RuntimeError("the rail communicator must be two 8-rank LSA teams with GDA rail connections")
            self.wl = self.win.local_ptr
            from_gpu_ptr(self.wl, (o["total"],), torch.uint8).zero_()

            def view(name, rows, cols, dtype):
                return from_gpu_ptr(self.wl + o[name], (rows * cols,), dtype).view(rows, cols)

            self.xq, self.xs = view("xq", 2 * M, H, torch.uint8), view("xs", 2 * M, H // 32, torch.uint8)
            self.ids, self.rb = view("ids", 2 * M, K, torch.int32), view("rb", 2 * M, H, torch.bfloat16)
            self.wts, self.wtl = (view(k, M, K, torch.int32) for k in ("wts", "wtl"))
            if inputs:
                self.x_in, self.ids_in = view("x_in", 2 * M, H, torch.bfloat16), view("ids_in", 2 * M, K, torch.int32)
                self.wts_in = view("wts_in", 2 * M, K, torch.float32)
            self.reset()
            #: reads that waited for the returned, the exchanged data (count_late)
            self.late = torch.zeros(2, dtype=torch.int64, device=device)
            words = PARTS * PART // 8
            self.genx, self.genr, self.reqx, self.reqr = torch.zeros((4, words), dtype=torch.int64, device=device)
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        """The landed planes as a reader expects them before their rows land: all ones, ids -2."""
        for t in (self.xq[self.M :], self.xs[self.M :], self.wtl, self.rb[self.M :]):
            t.view(torch.uint8).fill_(255)
        self.ids[self.M :].fill_(-2)

    def probe(self) -> bool:
        """A pattern of the rank each way on every context; whether the peer's landed. Collective."""
        n, o = self.contexts, (PARTS - 1) * PART
        nb, want = min(64, self.M * self.H // n), self.peer * 8 + self.local + 1
        self.xq.view(-1)[: n * nb].fill_(self.node * 8 + self.local + 1)
        torch.cuda.synchronize()
        self.comm.barrier()
        src = self.off["xq"]
        start(build_probe(n), self.dc.ptr, self.win.handle, self.wl, self.off["fx"] + o, self.genx.data_ptr() + o, self.peer, src,
              src + self.M * self.H, nb, n)
        torch.cuda.synchronize()
        self.comm.barrier()
        ok = bool((self.xq[self.M :].view(-1)[: n * nb] == want).all())
        self.reset()
        torch.cuda.synchronize()
        self.comm.barrier()
        return ok

    def quiet(self) -> None:
        """Wait for every request this rank posted: the calls leave the last ones to later posts."""
        start(build_quiet(self.contexts), self.dc.ptr, self.peer, self.contexts)
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        """Idempotent. First :meth:`quiet` on both ranks of the rail and a barrier."""
        for h in (self.dc, self.win, self.mem):
            if h is not None:
                h.close()
        self.dc = self.win = self.mem = None
