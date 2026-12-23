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
"""The shared expert of a regime D call, fused into its launches.

The exchange leg quantizes this rank's rows; GEMM1 (with the activation and its quant) runs where the GPU waits, by
network and row count (``TILES``): in the exchange leg behind the posters, in the node kernel before the wait for the
peer's rows, or in the return leg. The return leg runs GEMM2 while it waits for the peer's sums, then adds both:
``y = bf16(f32(bf16(own + peer)) + f32(shared))``, the bits of ``routed_op(x).add_(shared)``. Every GEMM sums K
ascending in one pass, so the rows are those of the big path's launch (``shared_big``).

One unit a workgroup, by index. A unit streams its weights at what one CU reads from memory, so units are narrow and
many. Waits inside a launch (counters at the head of ``SharedNode.buf``): a GEMM1 unit in the exchange leg for its
m-tile's x rows, one that holds a part of a quant group (V4 Pro) for the group's row maxima; a GEMM2 unit behind GEMM1
in the return leg for its m-tile; the add for its rows' GEMM2 units.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, rocdl

from .._vendor.comm_ops import traced
from .._vendor.small import comm_ops
from .._vendor.small.shared_expert import (
    make_shared_gemm1,
    make_shared_gemm2,
    make_shared_xquant,
)
from .._vendor.small.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
from .._vendor.small_node import config as cfg

#: in the leg kernels' names: bump when this module or a helper it calls changes
VER = 16
#: rows the buffers hold (regime D's, and ``SharedNode.launch``'s)
ROWS = 1024
#: the quant group of x and the activation, the weight scale grid (``MegaMoeSharedWeights.scale_block``)
FORMAT = {"flash": (32, 32), "v4_pro": (128, 128), "m3": (32, 1)}
#: networks whose shared expert may be MXFP4
FP4 = ("m3",)
NW = 4  # waves a workgroup
XR = NW  # rows an x quant workgroup, a wave a row
WT = 17  # sc0 sc1: stores another XCD's workgroups read in the same launch
LINE = 128  # bytes between counters
CNT2 = 16  # counters the GEMM2 units of an m-tile spread over
MT = 16  # m-tiles at most
#: counters an m-tile by kind: x rows quantized (0), GEMM2 units (1), GEMM1 quant groups before / in the return leg
#: (2, 4), GEMM1 units in the return leg (3). A leg's launch zeroes the kinds the other one of the same call counts in.
NC = {0: MT, 1: MT * CNT2, 2: MT * 96, 3: MT * CNT2, 4: MT * 96}
AT = {k: sum(NC[i] for i in range(k)) for k in NC}
STATE = LINE * sum(NC.values())


class Tile(NamedTuple):
    """Rows of an m-tile; columns of a GEMM1 / GEMM2 unit, its weight steps in flight and activation stages."""

    bm: int
    g1: int
    pf1: int
    nb1: int
    g2: int
    pf2: int
    nb2: int


_T32, _T64 = Tile(32, 32, 5, 7, 64, 6, 8), Tile(64, 32, 5, 7, 64, 6, 8)
_N64, _L64 = Tile(64, 64, 4, 6, 64, 6, 8), Tile(64, 64, 6, 8, 64, 6, 8)
_L128 = Tile(128, 64, 1, 3, 128, 2, 4)
#: (network, MXFP4) -> ((rows up to, Tile, where GEMM1 runs), ..): "x" the exchange leg, behind its posters; "k" the node
#: kernel, while the peer's rows are in flight; "r" the return leg, while the peer's sums are
TILES = {
    ("flash", False): (
        (32, _T32, "k"),
        (128, _T64, "k"),
        (256, _N64, "k"),
        (640, _L64, "r"),
        (ROWS, _L128, "x"),
    ),
    ("m3", False): (
        (32, _T32, "k"),
        (64, _T64, "k"),
        (256, _N64, "k"),
        (ROWS, _L64, "r"),
    ),
    ("m3", True): (
        (32, _T32, "k"),
        (128, _T64, "k"),
        (256, _N64, "k"),
        (ROWS, _L64, "r"),
    ),
    ("v4_pro", False): (
        (32, Tile(32, 32, 10, 12, 64, 8, 10), "k"),
        (64, _T64, "k"),
        (256, _N64, "k"),
        (640, _L64, "r"),
        (ROWS, _L128, "x"),
    ),
}


class Spec(NamedTuple):
    """What a leg kernel is built for (hashable)."""

    network: str
    fp4: bool
    rows: int
    tile: Tile
    #: where GEMM1 runs (``TILES``)
    place: str = "x"

    @property
    def net(self):
        return cfg.NETS[self.network]

    @property
    def n1(self):
        return self.net["inter"] // self.tile.g1

    @property
    def n2(self):
        return self.net["hidden"] // self.tile.g2

    @property
    def pairs(self) -> bool:
        """Whether a GEMM1 unit holds part of a quant group."""
        return self.tile.g1 < FORMAT[self.network][0]

    def roles(self, leg: str):
        return Roles(self, leg)

    def tiles(self, t: int) -> int:
        return -(-t // self.tile.bm)

    def xq_ctas(self, t: int) -> int:
        return -(-t // XR)

    def tag(self) -> str:
        t = self.tile
        rings = f"{t.bm}x{t.g1}p{t.pf1}n{t.nb1}_{t.g2}p{t.pf2}n{t.nb2}"
        return f"_sh{VER}{self.place}{'f4' if self.fp4 else ''}g{FORMAT[self.network][0]}_{rings}_r{self.rows}"

    def offsets(self) -> dict:
        """Byte offsets of the buffers and ``total``: counters, x, its scales, the activation, its scales, the row
        maxima of half groups, the rows."""
        h, i, d = self.net["hidden"], self.net["inter"], 2 if self.fp4 else 1
        o, at = {}, STATE
        for name, nb in (
            ("x", h // d),
            ("xs", h // 32),
            ("q", i // d),
            ("qs", i // 32),
            ("mx", i // 16 * 4),
            ("out", 2 * h),
        ):
            o[name] = at
            at += -(-self.rows * nb // 4096) * 4096
        o["total"] = at
        return o


def spec_of(network: str, fp4: bool, n: int, tiles=None) -> Spec:
    """The build of a call of ``n`` rows a rank."""
    tab = (tiles or TILES)[network, bool(fp4)]
    return Spec(network, bool(fp4), ROWS, *next(e[1:] for e in tab if n <= e[0]))


def _lds_bytes(spec: Spec, gemm: int) -> int:
    """LDS of a GEMM's tile: the activation ring and its scales, GEMM1's staging tile (at most 4 bytes a value)."""
    t, net = spec.tile, spec.net
    k, nb = (net["hidden"], t.nb1) if gemm == 1 else (net["inter"], t.nb2)
    ring = nb * t.bm * (64 if spec.fp4 else 128)
    scales = -(-t.bm * k // 32 // (NW * 1024)) * NW * 1024
    return max(ring + scales, t.bm * t.g1 * 4 if gemm == 1 else 0)


def _storage(nbytes):
    @fx.struct
    class ShStorage:
        pool: fx.Array[fx.Int8, nbytes, 16]

    return ShStorage


def _u64(v):
    return fx.Int64(comm_ops.wave_uniform_i64(fx.Int64(v)))


class Roles:
    """The shared expert's workgroups of one leg kernel (``leg`` "x" / "r") or its GEMM1 units in the node kernel
    ("k"), traced in its body."""

    #: attributes of a leg kernel that holds the tiles: two workgroups a CU, no AGPRs (the ring loops' registers)
    ATTRS = {
        "rocdl.waves_per_eu": 2,
        "rocdl.flat_work_group_size": f"{NW * 64},{NW * 64}",
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }

    def __init__(self, spec: Spec, leg: str):
        net, t = spec.net, spec.tile
        h, i, g = net["hidden"], net["inter"], FORMAT[spec.network][0]
        self.s, self.o, self.h = spec, spec.offsets(), h
        self.xrow = h // 2 if spec.fp4 else h
        kw = dict(model_dim=h, inter_dim=i, bm=t.bm, held_sw=True)
        if leg == "x":
            self.quant = make_shared_xquant(
                model_dim=h, out_cm=WT, group=g, fp4=spec.fp4
            )
        self.leg = leg
        gemms = [1] * (leg == spec.place) + [2] * (leg == "r")
        if 1 in gemms:
            self.g1 = make_shared_gemm1(
                **kw, ksplit=1, swiglu_limit=net["swiglu_limit"], swiglu_alpha=1.702, g1_cols=t.g1, out_cm=WT, pf=t.pf1,
                nbuf=t.nb1, act=net["act"], qgroup=g, fp4=spec.fp4,
            )  # fmt: skip
        if 2 in gemms:
            self.g2 = make_shared_gemm2(
                **kw, g2_cols=t.g2, pf=t.pf2, nbuf=t.nb2, fp4=spec.fp4
            )
        #: the kernel's ``value_attrs`` (none for an exchange leg that only quantizes)
        self.attrs = {"value_attrs": self.ATTRS} if gemms else {}
        self.lds_bytes = max([16] + [_lds_bytes(spec, g) for g in gemms])
        self.storage = _storage(self.lds_bytes)

    def _cnt(self, base, kind, m, j=0):
        """Counter ``j`` of m-tile ``m`` (``NC``)."""
        w = (fx.Int32(m) * fx.Int32(NC[kind] // MT) + fx.Int32(j)) * fx.Int32(LINE)
        return fx.Int64(base) + fx.Int64(AT[kind] * LINE) + fx.Int64(w)

    def _tiles(self, rows):
        bm = self.s.tile.bm
        return (rows + fx.Int32(bm - 1)) // fx.Int32(bm)

    def _lds(self, lds):
        p = lds.pool.ptr
        return dict(
            lds_base=fx.Int32(fx.ptrtoint(p)), lds_i8=fx.recast_iter(fx.Int8, p)
        )

    def _zero(self, base, kind, tid):
        """The counters of a kind back to 0 (no workgroup of this launch uses them)."""
        for k in range(-(-NC[kind] // (NW * 64))):

            @traced
            def go(j):
                if j < fx.Int32(NC[kind]):
                    comm_ops.store_i32_global_system_monotonic(
                        self._cnt(base, kind, 0, j), fx.Int32(0)
                    )

            go(tid + fx.Int32(k * NW * 64))

    def _pair(self, base, m, n, tid):
        """GEMM1's ``pair``: unit ``n``'s row maxima out, those of the ``g`` units of its quant group (same m-tile) in,
        their maxima."""
        bm, mx = self.s.tile.bm, base + fx.Int64(self.o["mx"])
        g = FORMAT[self.s.network][0] // self.s.tile.g1

        def at(u, r):
            return (m * fx.Int32(self.s.n1) + u) * fx.Int32(bm) + r

        @traced
        def go(amax, rows):
            # bounded: a lane without a maximum stores past the end
            t = ptr_buf_tensor(
                mx, fx.Float32, num_records_bytes=self.o["out"] - self.o["mx"]
            )
            lead = (tid & fx.Int32(self.s.tile.g1 // 8 - 1)) == fx.Int32(0)
            for a, r in zip(amax, rows):
                on = lead & (r < fx.Int32(bm))
                buf_copy_store(
                    t,
                    on.select(at(n, r), fx.Int32(0x3FFFFFF0)),
                    a,
                    fx.Float32,
                    cache_modifier=WT,
                )
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                c = self._cnt(base, 4 if self.leg == "r" else 2, m, n // fx.Int32(g))
                comm_ops.atomic_add_agent(c, fx.Int32(1))
                comm_ops.spin_until_ge_i32_system(c, fx.Int32(g))
            fx.barrier()
            comm_ops.invalidate_l1()
            res = []
            for a, r in zip(amax, rows):
                rr = (r < fx.Int32(bm)).select(r, fx.Int32(0))
                for k in range(1, g):
                    a = fx.maxnumf(
                        a, buf_copy_load(t, at(n ^ fx.Int32(k), rr), fx.Float32)
                    )
                res.append(a)
            return res

        return go

    def exchange(self, lds, u, tid, rows, x, base, w, sw):
        """Workgroup ``u`` >= 0 of the exchange leg's: x quant, then GEMM1 units (``rows`` own rows)."""
        s, o, bm = self.s, self.o, self.s.tile.bm
        base = _u64(base)

        @traced
        def go():
            nx = (rows + fx.Int32(XR - 1)) // fx.Int32(XR)
            if u < nx:
                if u == fx.Int32(0):  # what the return leg counts in
                    self._zero(base, 1, tid)
                    if const_expr(s.place == "r"):
                        self._zero(base, 3, tid)
                    if const_expr(s.place == "r" and s.pairs):
                        self._zero(base, 4, tid)
                r0 = u * fx.Int32(XR)
                r = r0 + fx.Int32(
                    rocdl.readfirstlane(fx.Int32.ir_type, tid // fx.Int32(64))
                )
                if r < rows:
                    self.quant(
                        x=fx.Int64(x) + fx.Int64(r) * fx.Int64(self.h * 2),
                        xq=base + fx.Int64(o["x"]) + fx.Int64(r) * fx.Int64(self.xrow),
                        xs=base
                        + fx.Int64(o["xs"])
                        + fx.Int64(r) * fx.Int64(self.h // 32),
                        lane=tid % fx.Int32(64),
                    )
                if const_expr(s.place == "x"):
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                    if tid == fx.Int32(0):
                        n = rows - r0
                        n = (n < fx.Int32(XR)).select(n, fx.Int32(XR))
                        comm_ops.atomic_add_agent(
                            self._cnt(base, 0, r0 // fx.Int32(bm)), n
                        )
            else:
                if const_expr(s.place == "x"):
                    v = u - nx
                    m = v // fx.Int32(s.n1)
                    if m < self._tiles(rows):
                        self._gemm1(
                            lds, m, v - m * fx.Int32(s.n1), tid, rows, base, w, sw, self._x_ready(base, m, rows, tid)
                        )  # fmt: skip

        go()

    def _x_ready(self, base, m, rows, tid):
        """The wait for m-tile ``m``'s quantized rows (a quant workgroup writes whole cache lines, first read after it:
        no acquire)."""
        bm = fx.Int32(self.s.tile.bm)

        @traced
        def go():
            if tid == fx.Int32(0):
                need = rows - m * bm
                need = (need < bm).select(need, bm)
                comm_ops.spin_until_ge_i32_system(self._cnt(base, 0, m), need)
            fx.barrier()

        return go

    def _gemm1(self, lds, m, n, tid, rows, base, w, sw, ready=None):
        """GEMM1 unit ``n`` of m-tile ``m``."""
        s, o = self.s, self.o
        pair = self._pair(base, m, n, tid) if s.pairs else None
        self.g1(
            **self._lds(lds), lds_f32=fx.recast_iter(fx.Float32, lds.pool.ptr),
            x=base + fx.Int64(o["x"]), xs=base + fx.Int64(o["xs"]), w=_u64(w), sw=_u64(sw),
            q=base + fx.Int64(o["q"]), qs=base + fx.Int64(o["qs"]), m_tile=m, n_tile=n,
            rows=rows, pair=pair, ready=ready,
        )  # fmt: skip

    def front(self, lds, cta, tid, grid, producers, rows, base, w, sw):
        """The node kernel's workgroup ``cta``: its GEMM1 units, by index over the workgroups of the CUs that hold no
        producer (workgroups b and b + 256 share a CU; 0 plans, 1 .. ``producers`` send), second workgroups first;
        ``producers`` None: over all workgroups.
        """
        ncu, two = 256, grid > 256
        nf = ncu - 1 - producers if producers is not None else ncu
        assert nf > 0 and grid in (ncu, 2 * ncu)
        base = _u64(base)

        @traced
        def go():
            c = cta % fx.Int32(ncu)
            if c >= fx.Int32(ncu - nf):
                f = fx.Int32(ncu - 1) - c
                if const_expr(two):
                    f = (cta >= fx.Int32(ncu)).select(f, f + fx.Int32(nf))
                n1 = fx.Int32(self.s.n1)
                n = self._tiles(rows) * n1
                u = f
                while u < n:
                    m = u // n1
                    self._gemm1(lds, m, u - m * n1, tid, rows, base, w, sw)
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                    u = u + fx.Int32(nf * (1 + two))

        go()

    def _add(self, base, kind, m, n, tid):
        """Unit ``n`` of m-tile ``m`` done: its stores retired, then one add."""
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()

        @traced
        def go():
            if tid == fx.Int32(0):
                comm_ops.atomic_add_agent(
                    self._cnt(base, kind, m, n % fx.Int32(CNT2)), fx.Int32(1)
                )

        go()

    def _spin(self, base, kind, m, units, j):
        """Counter ``j`` of m-tile ``m`` full (``units`` units an m-tile)."""
        need = (fx.Int32(units + CNT2 - 1) - j) // fx.Int32(CNT2)
        comm_ops.spin_until_ge_i32_system(self._cnt(base, kind, m, j), need)

    def tail_ctas(self, rows):
        """Workgroups of the return leg's GEMMs for ``rows`` rows (its first ones)."""
        s = self.s
        return self._tiles(rows) * fx.Int32(s.n2 + (s.n1 if s.place == "r" else 0))

    def tail(self, lds, v, tid, rows, base, out, w1, sw1, w, sw):
        """Workgroup ``v`` >= 0 of the return leg's: GEMM1 units (``place`` "r"; they wait for nothing), then GEMM2
        units, bf16 rows to ``out``."""
        s, o = self.s, self.o
        base = _u64(base)

        @traced
        def go():
            if v == fx.Int32(0):  # what the launches before counted in
                if const_expr(s.place == "x"):
                    self._zero(base, 0, tid)
                if const_expr(s.place != "r" and s.pairs):
                    self._zero(base, 2, tid)
            u = v
            if const_expr(s.place == "r"):
                u = v - self._tiles(rows) * fx.Int32(s.n1)
                if u < fx.Int32(0):
                    m1 = v // fx.Int32(s.n1)
                    n1 = v - m1 * fx.Int32(s.n1)
                    self._gemm1(lds, m1, n1, tid, rows, base, w1, sw1)
                    self._add(base, 3, m1, n1, tid)
            if u >= fx.Int32(0):
                m = u // fx.Int32(s.n2)
                n = u - m * fx.Int32(s.n2)
                if const_expr(s.place == "r"):
                    if tid < fx.Int32(CNT2):
                        self._spin(base, 3, m, s.n1, tid)
                    fx.barrier()
                    # a line of scales holds bytes of several units
                    comm_ops.invalidate_l1()
                self.g2(
                    **self._lds(lds), q=base + fx.Int64(o["q"]), qs=base + fx.Int64(o["qs"]), w=_u64(w), sw=_u64(sw),
                    out=_u64(out), m_tile=m, n_tile=n, rows=rows, out_cm=WT,
                )  # fmt: skip
                self._add(base, 1, m, n, tid)

        go()

    def out(self, base):
        return fx.Int64(base) + fx.Int64(self.o["out"])

    def wait_rows(self, r0, r1, tid, rows, base):
        """Until the GEMM2 units of rows [r0, r1) below ``rows`` are done (r1 - r0 <= an m-tile)."""
        s, bm = self.s, fx.Int32(self.s.tile.bm)

        @traced
        def go():
            if tid < fx.Int32(2 * CNT2):
                j = tid % fx.Int32(CNT2)
                m = r0 // bm + tid // fx.Int32(CNT2)
                last = ((r1 < rows).select(r1, rows) - fx.Int32(1)) // bm
                if (m <= last) & (r0 < rows):
                    self._spin(base, 1, m, s.n2, j)
            fx.barrier()

        go()


def check(network: str, sw, device) -> None:
    """``ValueError`` unless ``sw`` (``MegaMoeSharedWeights``) fits the network on ``device``."""
    net, block = cfg.NETS[network], FORMAT[network][1]
    fmts = ("mxfp8", "mxfp4") if network in FP4 else ("mxfp8",)
    if sw.fmt not in fmts or sw.scale_block != block:
        raise ValueError(
            f"{network}: shared weights must be {' or '.join(fmts)} with scale_block {block}, got {sw.fmt} with "
            f"{sw.scale_block}"
        )
    h, i, d = net["hidden"], net["inter"], 2 if sw.fmt == "mxfp4" else 1
    want = ((2 * i, h // d), (2 * i, h // 32), (h, i // d), (h, i // 32))
    for name, t, shape in zip(("w1", "w1_scale", "w2", "w2_scale"), sw[:4], want):
        if (
            tuple(t.shape) != shape
            or t.element_size() != 1
            or not t.is_contiguous()
            or t.device != device
        ):
            raise ValueError(f"shared.{name} must be a contiguous one-byte {shape} on {device}, got "
                             f"{t.dtype} {tuple(t.shape)} on {t.device}")  # fmt: skip


@functools.cache
def build_launch(spec: Spec, leg: str):
    """A leg's shared workgroups as a launch of their own: ``launch(p, rows, workgroups, buffer, w1, its scales, w2, its
    scales, stream)``, ``p`` the bf16 x (leg "x": x quant, GEMM1) or output rows ("r": GEMM2).
    """
    roles = Roles(spec, leg)

    @flyc.kernel(name=f"mmi_shared_{leg}{spec.tag()}", known_block_size=[NW * 64, 1, 1])
    def k(
        p: fx.Int64,
        n: fx.Int32,
        b: fx.Int64,
        w: fx.Int64,
        s: fx.Int64,
        w2: fx.Int64,
        s2: fx.Int64,
    ):
        bid, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
        lds = fx.SharedAllocator().allocate(roles.storage).peek()
        if const_expr(leg == "x"):
            roles.exchange(lds, bid, tid, n, p, b, w, s)
        else:
            roles.tail(lds, bid, tid, n, b, p, w, s, w2, s2)

    @flyc.jit
    def launch(
        p: fx.Int64, n: fx.Int32, g: fx.Int32, b: fx.Int64, w: fx.Int64, s: fx.Int64, w2: fx.Int64, s2: fx.Int64,
        stream: fx.Stream,
    ):  # fmt: skip
        k(p, n, b, w, s, w2, s2, **roles.attrs).launch(
            grid=(fx.Int64(g), 1, 1), block=[NW * 64, 1, 1], stream=stream
        )

    return launch


class SharedNode:
    """The buffers of a rank's shared expert (one format's at a time: a call's rows live inside the call)."""

    def __init__(self, network: str, device):
        import torch

        self.network = network
        #: tuning: another table than TILES
        self.tiles = None
        #: producers at most of a node kernel that holds GEMM1
        self.front_producers = 128
        n = max(
            self.spec(1, f).offsets()["total"]
            for f in (False, True)[: 1 + (network in FP4)]
        )
        self.buf = torch.zeros(n, dtype=torch.uint8, device=device)

    def spec(self, n: int, fp4: bool) -> Spec:
        """The build of a regime D call of ``n`` rows a rank."""
        return spec_of(self.network, fp4, n, self.tiles)

    def rows(self, n: int, fp4: bool):
        """The last call's bf16 rows [0, n) (a view; tests)."""
        import torch

        sp = self.spec(1, fp4)
        at, nb = sp.offsets()["out"], n * 2 * sp.net["hidden"]
        return self.buf[at : at + nb].view(torch.bfloat16).view(n, -1)

    def leg_args(self, leg: str, spec: Spec, t: int, w) -> tuple:
        """(rows, extra workgroups, buffer, w1, its scales, w2, its scales) of a leg for ``t`` rows and shared weights
        ``w``."""
        g1 = spec.tiles(t) * spec.n1 if leg == spec.place else 0
        g = g1 + (spec.xq_ctas(t) if leg == "x" else spec.tiles(t) * spec.n2)
        return t, g, self.buf.data_ptr(), *(v.data_ptr() for v in w[:4])

    def launch(self, x, out, sw) -> None:
        """The shared expert of up to ``ROWS`` bf16 rows ``x`` -> ``out`` on the current stream, no rail leg."""
        import torch

        from . import legs

        t = int(x.shape[0])
        if not 0 < t <= ROWS:
            raise ValueError(f"rows {t} must be in [1, {ROWS}]")
        sp, st = self.spec(t, sw.fmt == "mxfp4")._replace(place="x"), fx.Stream(
            torch.cuda.current_stream().cuda_stream
        )
        for leg, p in (("x", x), ("r", out)):
            legs.go(
                build_launch(sp, leg), p.data_ptr(), *self.leg_args(leg, sp, t, sw), st
            )


#: a leg's arguments without a shared expert
NONE = (0,) * 7
