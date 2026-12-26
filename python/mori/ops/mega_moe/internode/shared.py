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
"""The shared expert of the internode op, on this rank's own rows, where the GPU waits for the rail.

Regime D fuses it into the call's launches. The exchange leg quantizes the rows. GEMM1 (with the activation and its
quantization) runs in the node kernel before the plan, or in the return leg, by row count (``TILES``); GEMM2 runs in the
return leg, which then adds ``y = bf16(f32(bf16(own + peer)) + f32(shared))``. Every GEMM sums K ascending in one pass, so
the rows are those of the big path's launch (``shared_mx``).

One unit a workgroup, by index. A unit streams its weights at what one CU reads from memory, so units are narrow and many.
The waits inside a launch are on counters at the head of the buffer: a GEMM1 unit that holds half of its quant groups (V4
Pro) for the other half's row maxima; a GEMM2 unit behind GEMM1 in the return leg for its m-tile; the add for its rows'
GEMM2 units.

Kimi K3's (BF16, a second output, :class:`SharedBf16`) has launches of its own in the regimes O and P; in D GEMM1's units
are in the exchange leg, its last ones in the node kernel, and GEMM2's in the return leg.
"""

from types import SimpleNamespace
from typing import NamedTuple

import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, rocdl

from ...gemm_ar._gemm_a16w16_8wave import BLOCK_K
from .._vendor import comm_ops
from .._vendor.comm_ops import traced
from .._vendor.small_node import config as cfg
from .._vendor.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    launcher,
    ptr_buf_tensor,
    start,
)
from ..device import uniform_i32
from .. import shared_bf16 as _bf16
from ..shared_bf16 import (
    QuadTile, RingTile, _bf16_buf, _quad, _quad_store, _ring_unit, _unit, ring_bytes, tile_of, units_of,
)  # fmt: skip
from ..shared_mx import XCDS, SharedMx
from ..shared_small import make_shared_gemm1, make_shared_gemm2, make_shared_xquant
from ..tuning import MINIMAX_M3_EP8, V4_PRO_EP8, V41_FLASH_EP8

#: rows the buffers hold: regime D's
ROWS = 1536
#: the quant group of x and the activation, the weight scale grid (``MegaMoeSharedWeights.scale_block``)
FORMAT = {"flash": (32, 32), "v4_pro": (128, 128), "m3": (32, 1)}
#: networks whose shared expert may be MXFP4
FP4 = ("m3",)
CUS = 256  # compute units a GPU
FREE = CUS - 1 - cfg.PRODUCERS  # those of the node kernel without a producer
THREADS = 256
XR = 4  # rows an x quant workgroup, a wave a row
WT = 17  # sc0 sc1: stores another XCD's workgroups read in the same launch
LINE = 128  # bytes between counters
CNT2 = 16  # counters the units of an m-tile spread over
MT = 16  # m-tiles at most
#: counters by kind, as many an m-tile, and where a kind starts: GEMM1 units, GEMM2 units, pairs of GEMM1 units
G1, G2, PAIR = 0, 1, 2
NC = CNT2, CNT2, 24
AT = [MT * sum(NC[:k]) for k in range(4)]


# fmt: off
def _attrs(threads: int) -> dict:
    """The attributes of a kernel that holds GEMM tiles: two workgroups a CU; no AGPRs, with them a wave's registers split
    128 / 128 and the K loops copy or spill."""
    return {"value_attrs": {
        "rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": f"{threads},{threads}",
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }}


def _storage(nbytes: int, align: int):
    @fx.struct
    class Storage:
        pool: fx.Array[fx.Int8, nbytes, align]

    return Storage


class Tile(NamedTuple):
    """Rows of an m-tile; columns of a GEMM1 / GEMM2 unit, its weight steps in flight and activation stages."""

    bm: int
    g1: int
    pf1: int
    nb1: int
    g2: int
    pf2: int
    nb2: int


#: (rows up to, Tile, where GEMM1 runs), ..: "k" the node kernel, "r" the return leg
TILES = (
    (32, Tile(32, 64, 4, 6, 64, 6, 8), "k"), (256, Tile(64, 64, 4, 6, 64, 6, 8), "k"), (640, Tile(64, 64, 6, 8, 64, 6, 8), "r"),
    (ROWS, Tile(128, 64, 1, 3, 128, 2, 4), "r"),
)


class Spec(NamedTuple):
    """The shared expert's part in the kernels of a regime D call."""

    network: str
    fp4: bool
    tile: Tile
    place: str

    @property
    def net(self):
        return cfg.NETS[self.network]

    @property
    def units(self) -> tuple:
        """GEMM1 and GEMM2 units an m-tile."""
        return self.net["inter"] // self.tile.g1, self.net["hidden"] // self.tile.g2

    @property
    def pairs(self) -> bool:
        """Whether a GEMM1 unit holds half of its quant groups."""
        return self.tile.g1 < FORMAT[self.network][0]

    def roles(self, leg: str):
        return Roles(self, leg)

    def tiles(self, t: int) -> int:
        return -(-t // self.tile.bm)

    def tag(self) -> str:
        return f"_sh{self.place}{'f4' if self.fp4 else ''}_{'x'.join(map(str, self.tile))}"

    def offsets(self) -> dict:
        """Byte offsets of the buffers and ``total``: counters, x, its scales, the activation, its scales, the row maxima
        of parts of groups, the rows."""
        h, i, d = self.net["hidden"], self.net["inter"], 2 if self.fp4 else 1
        o, end = {}, LINE * AT[3]
        for name, nb in (("x", h // d), ("xs", h // 32), ("q", i // d), ("qs", i // 32), ("mx", i // 16), ("out", 2 * h)):
            o[name] = end
            end += -(-ROWS * nb // 4096) * 4096
        return dict(o, total=end)


def _lds_bytes(spec: Spec, gemm: int) -> int:
    """LDS of a GEMM's tile: the activation ring and its scales, GEMM1's staging tile (at most 4 bytes a value)."""
    t, net = spec.tile, spec.net
    k, nb = (net["hidden"], t.nb1) if gemm == 1 else (net["inter"], t.nb2)
    ring = nb * t.bm * (64 if spec.fp4 else 128)
    scales = -(-t.bm * k // 32 // 4096) * 4096
    return max(ring + scales, t.bm * t.g1 * 4 if gemm == 1 else 0)


class Roles:
    """The shared expert's workgroups of one leg (``leg`` "x" / "r") or its GEMM1 units in the node kernel ("k"), traced
    in its body."""

    def __init__(self, spec: Spec, leg: str):
        net, t = spec.net, spec.tile
        h, i, g = net["hidden"], net["inter"], FORMAT[spec.network][0]
        self.s, self.o, self.h = spec, spec.offsets(), h
        self.n1, self.n2 = spec.units
        kw = dict(model_dim=h, inter_dim=i, bm=t.bm, w_cm=0, fp4=spec.fp4, held_sw=True)
        if leg == "x":
            self.quant = make_shared_xquant(model_dim=h, out_cm=WT, group=g, fp4=spec.fp4)
        gemms = [1] * (leg == spec.place) + [2] * (leg == "r")
        if 1 in gemms:
            self.g1 = make_shared_gemm1(**kw, ksplit=1, swiglu_limit=net["swiglu_limit"], swiglu_alpha=1.702, g1_cols=t.g1,
                pf=t.pf1, nbuf=t.nb1, act=net["act"], group=g)
        if 2 in gemms:
            self.g2 = make_shared_gemm2(**kw, g2_cols=t.g2, pf=t.pf2, nbuf=t.nb2)
        self.attrs = _attrs(THREADS) if gemms else {}  # (none for an exchange leg that only quantizes)
        self.lds_bytes = max([16] + [_lds_bytes(spec, g) for g in gemms])
        self.storage = _storage(self.lds_bytes, 16)

    def _plane(self, base, name, r=None, row=0):
        p = base + fx.Int64(self.o[name])
        return p if r is None else p + fx.Int64(r) * fx.Int64(row)

    def _cnt(self, base, kind, m, j):
        """Counter ``j`` of m-tile ``m``."""
        w = (fx.Int32(m) * fx.Int32(NC[kind]) + fx.Int32(j)) * fx.Int32(LINE)
        return fx.Int64(base) + fx.Int64(AT[kind] * LINE) + fx.Int64(w)

    def _tiles(self, rows):
        return (rows + fx.Int32(self.s.tile.bm - 1)) // fx.Int32(self.s.tile.bm)

    def _lds(self, lds):
        p = lds.pool.ptr
        return dict(lds_base=fx.Int32(fx.ptrtoint(p)), lds_i8=fx.recast_iter(fx.Int8, p))

    def _pair(self, base, m, n, tid):
        """GEMM1's ``pair``: unit ``n``'s row maxima out, those of the other half of its quant groups (unit ``n ^ 1``) in,
        the larger ones."""
        bm = self.s.tile.bm

        def at(u, r):
            return (m * fx.Int32(self.n1) + u) * fx.Int32(bm) + r

        @traced
        def go(amax, rows):
            t = ptr_buf_tensor(self._plane(base, "mx"), fx.Float32, num_records_bytes=self.o["out"] - self.o["mx"])
            lead = (tid & fx.Int32(self.s.tile.g1 // 8 - 1)) == fx.Int32(0)
            for a, r in zip(amax, rows):  # (the other lanes store past the end)
                buf_copy_store(t, lead.select(at(n, r), fx.Int32(0x3FFFFFF0)), a, fx.Float32, cache_modifier=WT)
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                c = self._cnt(base, PAIR, m, n // fx.Int32(2))
                comm_ops.atomic_add_agent(c, fx.Int32(1))
                comm_ops.spin_until_ge_i32_system(c, fx.Int32(2))
            fx.barrier()
            comm_ops.invalidate_l1()
            return [fx.maxnumf(a, buf_copy_load(t, at(n ^ fx.Int32(1), r), fx.Float32)) for a, r in zip(amax, rows)]

        return go

    def _gemm1(self, lds, m, n, tid, rows, base, w, sw):
        """GEMM1 unit ``n`` of m-tile ``m``."""
        self.g1(**self._lds(lds), lds_f32=fx.recast_iter(fx.Float32, lds.pool.ptr), x=self._plane(base, "x"),
            xs=self._plane(base, "xs"), w=_u64(w), sw=_u64(sw), q=self._plane(base, "q"), qs=self._plane(base, "qs"), m_tile=m,
            n_tile=n, rows=rows, pair=self._pair(base, m, n, tid) if self.s.pairs else None)

    def exchange(self, lds, u, tid, rows, x, base, w, sw):
        """Workgroup ``u`` >= 0 of the exchange leg's: x quant; the first one zeroes the counters of the launches behind
        it."""
        s, base = self.s, _u64(base)

        @traced
        def go():
            if u == fx.Int32(0):
                for k in range(-(-AT[3] // THREADS)):
                    j = tid + fx.Int32(k * THREADS)
                    if j < fx.Int32(AT[3]):
                        comm_ops.store_i32_global_system_monotonic(self._cnt(base, 0, 0, j), fx.Int32(0))
            r = u * fx.Int32(XR) + fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, tid // fx.Int32(64)))
            if r < rows:
                self.quant(x=fx.Int64(x) + fx.Int64(r) * fx.Int64(self.h * 2), lane=tid % fx.Int32(64),
                    xq=self._plane(base, "x", r, self.h // 2 if s.fp4 else self.h), xs=self._plane(base, "xs", r, self.h // 32))

        go()

    def front(self, lds, cta, tid, grid, rows, base, w, sw):
        """The node kernel's workgroup ``cta``: its GEMM1 units, by index over the workgroups of the CUs without a
        producer (workgroups b and b + 256 share a CU), second workgroups first."""
        two = grid > CUS
        base = _u64(base)

        @traced
        def go():
            c = cta % fx.Int32(CUS)
            if c >= fx.Int32(CUS - FREE):
                u = fx.Int32(CUS - 1) - c
                if const_expr(two):
                    u = (cta >= fx.Int32(CUS)).select(u, u + fx.Int32(FREE))
                n1 = fx.Int32(self.n1)
                n = self._tiles(rows) * n1
                while u < n:
                    m = u // n1
                    self._gemm1(lds, m, u - m * n1, tid, rows, base, w, sw)
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                    u = u + fx.Int32(FREE * (1 + two))

        go()

    def _add(self, base, kind, m, n, tid):
        """Unit ``n`` of m-tile ``m`` done: its stores retired, then one add."""
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()

        @traced
        def go():
            if tid == fx.Int32(0):
                comm_ops.atomic_add_agent(self._cnt(base, kind, m, n % fx.Int32(CNT2)), fx.Int32(1))

        go()

    def _spin(self, base, kind, m, units, j):
        """Counter ``j`` of m-tile ``m`` full (``units`` units an m-tile)."""
        need = (fx.Int32(units + CNT2 - 1) - j) // fx.Int32(CNT2)
        comm_ops.spin_until_ge_i32_system(self._cnt(base, kind, m, j), need)

    def tail_groups(self, rows):
        """Workgroups of the return leg's GEMMs for ``rows`` rows (its first ones)."""
        return self._tiles(rows) * fx.Int32(self.n2 + (self.n1 if self.s.place == "r" else 0))

    def tail(self, lds, v, tid, rows, base, w1, sw1, w2, sw2):
        """Workgroup ``v`` >= 0 of the return leg's: GEMM1 units (``place`` "r"; they wait for nothing), then GEMM2
        units."""
        s, base = self.s, _u64(base)

        @traced
        def go():
            u = v
            if const_expr(s.place == "r"):
                u = v - self._tiles(rows) * fx.Int32(self.n1)
                if u < fx.Int32(0):
                    m1 = v // fx.Int32(self.n1)
                    c1 = v - m1 * fx.Int32(self.n1)
                    self._gemm1(lds, m1, c1, tid, rows, base, w1, sw1)
                    self._add(base, G1, m1, c1, tid)
            if u >= fx.Int32(0):
                m = u // fx.Int32(self.n2)
                n = u - m * fx.Int32(self.n2)
                if const_expr(s.place == "r"):
                    if tid < fx.Int32(CNT2):
                        self._spin(base, G1, m, self.n1, tid)
                    fx.barrier()
                    comm_ops.invalidate_l1()  # a line of scales holds bytes of several units
                self.g2(**self._lds(lds), q=self._plane(base, "q"), qs=self._plane(base, "qs"), w=_u64(w2), sw=_u64(sw2),
                    out=self._plane(base, "out"), m_tile=m, n_tile=n, rows=rows)
                self._add(base, G2, m, n, tid)

        go()

    def out(self, base):
        """The rows the return leg adds."""
        return self._plane(fx.Int64(base), "out")

    def wait_rows(self, r0, r1, tid, rows, base):
        """Until the GEMM2 units of rows [r0, r1) below ``rows`` are done (r1 - r0 <= an m-tile)."""
        bm = fx.Int32(self.s.tile.bm)

        @traced
        def go():
            if tid < fx.Int32(2 * CNT2):
                m = r0 // bm + tid // fx.Int32(CNT2)
                last = ((r1 < rows).select(r1, rows) - fx.Int32(1)) // bm
                if (m <= last) & (r0 < rows):
                    self._spin(base, G2, m, self.n2, tid % fx.Int32(CNT2))
            fx.barrier()

        go()


def _u64(v):
    return fx.Int64(comm_ops.wave_uniform_i64(fx.Int64(v)))


def check(network: str, sw, device) -> None:
    """``ValueError`` unless ``sw`` (``MegaMoeSharedWeights``) fits the network on ``device``."""
    net, block = cfg.NETS[network], FORMAT[network][1]
    fmts = ("mxfp8", "mxfp4") if network in FP4 else ("mxfp8",)
    if sw.fmt not in fmts or sw.scale_block != block:
        raise ValueError(f"{network}: shared weights must be {' or '.join(fmts)} with scale_block {block}, got {sw.fmt} with "
                         f"{sw.scale_block}")
    h, i, d = net["hidden"], net["inter"], 2 if sw.fmt == "mxfp4" else 1
    want = ((2 * i, h // d), (2 * i, h // 32), (h, i // d), (h, i // 32))
    for name, t, shape in zip(("w1", "w1_scale", "w2", "w2_scale"), sw[:4], want):
        if tuple(t.shape) != shape or t.element_size() != 1 or not t.is_contiguous() or t.device != device:
            raise ValueError(f"shared.{name} must be a contiguous one-byte {shape} on {device}, got {t.dtype} {tuple(t.shape)} "
                             f"on {t.device}")


class SharedMxD:
    """The buffers of a rank's shared expert in regime D (a call's rows live inside the call)."""

    def __init__(self, network: str, device):
        self.network = network
        n = max(self.spec(1, f).offsets()["total"] for f in (False, True)[: 1 + (network in FP4)])
        self.buf = torch.zeros(n, dtype=torch.uint8, device=device)

    def spec(self, n: int, fp4: bool) -> Spec:
        """The build of a call of ``n`` rows a rank."""
        return Spec(self.network, fp4, *next(e[1:] for e in TILES if n <= e[0]))

    def leg_args(self, leg: str, spec: Spec, t: int, w) -> tuple:
        """(extra workgroups, rows, buffer, W1, its scales, W2, its scales) of a leg for ``t`` rows and shared weights
        ``w``."""
        n1, n2 = spec.units
        groups = -(-t // XR) if leg == "x" else spec.tiles(t) * (n2 + n1 * (spec.place == "r"))
        return groups, t, self.buf.data_ptr(), *(v.data_ptr() for v in w[:4])


class SharedMxP:
    """The MX shared expert of the large calls: the one-node op's phase (``shared_mx``) as a launch of its own, up to
    ``rows`` rows a launch."""

    def __init__(self, network: str, rows: int, device):
        layout = {"flash": V41_FLASH_EP8, "v4_pro": V4_PRO_EP8, "m3": MINIMAX_M3_EP8}[network]
        net, self.rows = cfg.NETS[network], rows
        self.mx = SharedMx(layout, act=net["act"], swiglu_limit=net["swiglu_limit"], swiglu_alpha=1.702, max_tok=rows,
                           num_cu=CUS, device=device)
        self._built = {}

    def _build(self, fp4: bool):
        phase = self.mx.phase(fp4)

        def body(x: fx.Int64, out: fx.Int64, rows: fx.Int32, w1: fx.Int64, s1: fx.Int64, w2: fx.Int64, s2: fx.Int64):
            lds = fx.SharedAllocator().allocate(phase.storage).peek()
            if fx.thread_idx.x == fx.Int32(0):
                call = SimpleNamespace(x=x, tokens=rows, out=out, w=(w1, s1, w2, s2))
                phase.entry(fx.block_idx.x, call)
                phase.stash(fx.block_idx.x, call)
                rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            phase.run(lds, fx.block_idx.x)

        attrs = {"value_attrs": {"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "512,512"}}
        return launcher(body, "mmi_shared_mx", 512, attrs, slp=False)

    def run(self, x, out, sw) -> None:
        """The shared expert of bf16 rows ``x`` -> ``out`` with weights ``sw``; no rank waits for another."""
        fp4 = sw.fmt == "mxfp4"
        if fp4 not in self._built:
            self._built[fp4] = self._build(fp4)
        for a in range(0, int(x.shape[0]), self.rows):
            b = min(a + self.rows, int(x.shape[0]))
            start(self._built[fp4], x[a:b].data_ptr(), out[a:b].data_ptr(), b - a, *(t.data_ptr() for t in sw[:4]), CUS)
            self.mx.state.zero_()  # every launch starts from zero counters


# --- BF16, a second output ----------------------------------------------------------------------------------------

#: (rows up to, tile) of GEMM1 and GEMM2
G1_TILES = (
    (8, RingTile(8, 16, 128, 2, 1, 1, 4)), (16, RingTile(16, 16, 128, 2, 1, 1, 4)), (32, RingTile(32, 64, 128, 3, 2, 2, 1)),
    (64, RingTile(64, 64, 64, 4, 2, 2, 1)), (128, RingTile(64, 96, 128, 3, 4, 1, 1)), (256, RingTile(128, 96, 64, 5, 4, 1, 1)),
    (1536, RingTile(128, 192, 64, 4, 2, 2, 1)), (1 << 30, QuadTile(256, 256)),
)
G2_TILES = (
    (8, RingTile(8, 16, 128, 2, 1, 1, 4)), (16, RingTile(16, 32, 128, 2, 1, 1, 4)), (32, RingTile(32, 32, 128, 4, 2, 2, 1)),
    (64, RingTile(64, 32, 128, 3, 2, 2, 1)), (128, RingTile(64, 64, 128, 5, 2, 2, 1)), (256, RingTile(128, 64, 128, 3, 2, 2, 1)),
    (512, RingTile(128, 128, 64, 5, 2, 2, 1)), (1024, QuadTile(128, 128)), (1 << 30, QuadTile(256, 256)),
)
#: regime D up to these rows: half of GEMM1's units in the node kernel
FRONT_ROWS = 16


def _ring_body(K, N, act, tile: RingTile):
    unit, storage = _ring_unit(K=K, N=N, act=act, tile=tile), _storage(ring_bytes(tile) * tile.kw, 1024)
    units = N // (tile.bn // 2 if act else tile.bn)

    def body(a: fx.Int64, b: fx.Int64, c: fx.Int64, rows: fx.Int32, u0: fx.Int32):
        pool = fx.SharedAllocator().allocate(storage).peek().pool.ptr
        unit(fx.Int32(fx.ptrtoint(pool)), pool, a, b, c, rows, *_unit(uniform_i32(fx.block_idx.x) + u0, units, 1))

    return body, tile.mw * tile.nw * tile.kw * 64


def _quad_body(K, N, act, tile: QuadTile):
    BM, BN = tile
    cols = BN // 2 if act else BN
    assert {BM, BN} <= {128, 256} and K % (2 * BLOCK_K) == 0 and N % cols == 0
    A, B = BM // 2 * BLOCK_K, BN // 2 * BLOCK_K

    @fx.struct
    class Lds:
        A_cur_0: fx.Array[fx.BFloat16, A, 16]
        A_cur_1: fx.Array[fx.BFloat16, A, 16]
        A_next_0: fx.Array[fx.BFloat16, A, 16]
        A_next_1: fx.Array[fx.BFloat16, A, 16]
        B_cur_0: fx.Array[fx.BFloat16, B, 16]
        B_cur_1: fx.Array[fx.BFloat16, B, 16]
        B_next_0: fx.Array[fx.BFloat16, B, 16]
        B_next_1: fx.Array[fx.BFloat16, B, 16]

    def body(a: fx.Int64, b: fx.Int64, c: fx.Int64, rows: fx.Int32, u0: fx.Int32):
        lds = fx.SharedAllocator().allocate(Lds).peek()
        m, n, _ = _unit(uniform_i32(fx.block_idx.x) + u0, N // cols, 1)
        row0, col0 = m * fx.Int32(BM), n * fx.Int32(cols)
        b1 = col0 + fx.Int32(N if act else BN // 2)  # GEMM1: B's halves are gate rows and up rows
        accs = _quad(lds, _bf16_buf(a, rows * fx.Int32(K * 2)), _bf16_buf(b), row0 * fx.Int32(K),
            (row0 + fx.Int32(BM // 2)) * fx.Int32(K), col0 * fx.Int32(K), b1 * fx.Int32(K), K, BM, BN)
        _quad_store(accs, c, rows, row0, col0, N, BM, BN, act)

    return body, 512


def build_gemm(*, K: int, N: int, act: bool, tile):
    """The launcher (a, b, c, rows, u0, units) of ``c [rows, N] = a [rows, K] b [N, K]^T``; ``act``: ``b [2 N, K]`` =
    [gate | up] and ``c`` the activation of the two products. Addresses; BF16, row-major. Workgroups ``[u0, u0 + units)``
    of ``units_of(rows, ..)``, any split of them in any order."""
    body, threads = (_ring_body if isinstance(tile, RingTile) else _quad_body)(K, N, act, tile)
    return launcher(body, f"mori_shared_bf16_{'g1' if act else 'g2'}", threads, _attrs(threads), slp=False)


class Bf16Spec(NamedTuple):
    """GEMM1's units in the exchange leg, its last ``front`` in the node kernel, GEMM2's in the return leg: ring tiles of
    4 waves."""

    hidden: int
    inter: int
    g1: RingTile
    g2: RingTile
    front: int

    def tag(self) -> str:
        return "_bf_" + "_".join("x".join(map(str, t)) for t in (self.g1, self.g2)) + f"_f{self.front}"

    @property
    def place(self) -> str:
        return "k" if self.front else "x"

    def roles(self, leg: str):
        return Bf16Roles(self, leg)

    def units(self, act: bool, rows: int) -> int:
        return units_of(rows, *((self.inter, True, self.g1) if act else (self.hidden, False, self.g2)))


class Bf16Roles:
    """:class:`Roles` of :class:`Bf16Spec`. Its arguments: rows, the activation rows, the weights, then the leg's own end
    of the GEMM (GEMM1: the hidden rows, GEMM2: the output rows)."""

    attrs = _attrs(THREADS)

    def __init__(self, spec: Bf16Spec, leg: str):
        self.s, self.act = spec, leg != "r"
        self.tile, h, i = spec.g1 if self.act else spec.g2, spec.hidden, spec.inter
        assert self.tile.mw * self.tile.nw * self.tile.kw == 4
        self.unit = _ring_unit(K=h if self.act else i, N=i if self.act else h, act=self.act, tile=self.tile)
        self.lds_bytes = ring_bytes(self.tile) * self.tile.kw
        self.storage = _storage(self.lds_bytes, 1024)

    def _units(self, rows):
        bm = fx.Int32(self.tile.bm)
        return (rows + bm - fx.Int32(1)) // bm * fx.Int32(self.s.units(self.act, 1))

    def _run(self, lds, u, a, b, c, rows):
        pool = lds.pool.ptr
        self.unit(fx.Int32(fx.ptrtoint(pool)), pool, a, b, c, rows, *_unit(uniform_i32(u), self.s.units(self.act, 1), 1))

    def exchange(self, lds, u, tid, rows, x, base, w, end):
        self._run(lds, u, end, w, base, rows)

    def front(self, lds, cta, tid, grid, rows, base, w, end):
        """The node kernel's workgroup ``cta``: one of GEMM1's last units, on the CUs without a producer, second
        workgroups first: they claim routed work later."""
        assert self.s.front <= FREE * (grid // CUS)

        @traced
        def go():
            c = cta % fx.Int32(CUS)
            i = fx.Int32(CUS - 1) - c
            if const_expr(grid > CUS):
                i = i + (cta < fx.Int32(CUS)).select(fx.Int32(FREE), fx.Int32(0))
            u = self._units(rows) - fx.Int32(self.s.front) + i
            if (c > fx.Int32(cfg.PRODUCERS)) & (i < fx.Int32(self.s.front)) & (u >= fx.Int32(0)):
                self._run(lds, u, end, w, base, rows)
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()

        go()

    def tail_groups(self, rows):
        return self._units(rows)

    def tail(self, lds, v, tid, rows, base, w, end, *_):
        self._run(lds, v, base, w, end, rows)

    def out(self, base):  # nothing to add to the routed rows
        return None

    def wait_rows(self, r0, r1, tid, rows, base):
        pass


class Rows:
    """One call's BF16 shared expert, ``x`` of a call of ``n`` rows a rank: its workgroups in order (GEMM1's, then
    GEMM2's), launched up to the points the op asks for."""

    fmt = "bf16"

    def __init__(self, sh, x, out, w, n: int):
        self.units, self.x, self.out, self.w = sh, x, out, w
        self.t, self.n, self.done = int(x.shape[0]), n, 0

    def run(self, upto: int) -> None:
        """The work up to ``upto`` in sixteenths of a GEMM: 16 = GEMM1, 32 = all. A GEMM's part is whole rounds of the
        GPU."""
        for g in (0, 1):
            a, b = (min(16, max(0, v - 16 * g)) for v in (self.done, upto))
            if self.t and b > a:
                self.units.launch(self, g == 0, a, b)
        self.done = max(self.done, upto)


class SharedBf16:
    """The BF16 shared expert of one op: its buffers, its launches (:class:`Rows`) and regime D's units."""

    def __init__(self, *, hidden: int, inter: int, m_max: int, device):
        self.hidden, self.inter, self.m_max = hidden, inter, m_max
        self.q = torch.empty((m_max, inter), dtype=torch.bfloat16, device=device)  # the activation rows
        self.y = None  # the default output rows, made on first use
        self._built = {}

    checked = _bf16.SharedBf16.checked  # (of ``hidden``, ``inter`` and ``q``'s device)

    def rows(self, x, out, w, n: int) -> Rows:
        """Rows ``x`` into ``out`` (None: this instance's buffer), weights ``w``; ``n``: the row count that picks the
        tiles (every rank launches its own)."""
        if out is None:
            if self.y is None:
                self.y = torch.empty((self.m_max, self.hidden), dtype=torch.bfloat16, device=self.q.device)
            out = self.y[: x.shape[0]]
        return Rows(self, x, out, w, n)

    def launch(self, r: Rows, act: bool, a: int, b: int) -> None:
        """Sixteenths ``[a, b)`` of GEMM1 (``act``) or GEMM2 of ``r`` (the tiles of ``r.n`` rows)."""
        K, N = (self.hidden, self.inter) if act else (self.inter, self.hidden)
        tile = tile_of(G1_TILES if act else G2_TILES, r.n)
        nu = units_of(r.t, N, act, tile)
        a, b = (min(nu, round(nu * v / (16 * CUS)) * CUS) if v < 16 else nu for v in (a, b))
        if a == b:
            return
        if (act, tile) not in self._built:
            self._built[act, tile] = build_gemm(K=K, N=N, act=act, tile=tile)
        planes = (r.x, r.w.w1, self.q) if act else (self.q, r.w.w2, r.out)
        start(self._built[act, tile], *(t.data_ptr() for t in planes), r.t, a, b - a)

    def spec(self, n: int, fp4: bool = False) -> Bf16Spec:
        """Regime D: the units of a call of ``n`` rows a rank."""
        sp = Bf16Spec(self.hidden, self.inter, tile_of(G1_TILES, n), tile_of(G2_TILES, n), 0)
        free = FREE * cfg.kernel_kwargs("k3", n)["per_cu"]  # one a workgroup at most
        return sp._replace(front=min(free, sp.units(True, n) // 2) // XCDS * XCDS if n <= FRONT_ROWS else 0)

    def leg_args(self, leg: str, spec: Bf16Spec, t: int, r: Rows) -> tuple:
        """(extra workgroups, rows, activation rows, weights, hidden or output rows) of a leg."""
        x = leg == "x"
        w, end = (r.w.w1, r.x) if x else (r.w.w2, r.out)
        return max(0, spec.units(x, r.t) - spec.front * x), r.t, self.q.data_ptr(), w.data_ptr(), end.data_ptr(), 0, 0
