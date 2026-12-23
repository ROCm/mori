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
"""k3's BF16 shared expert (:mod:`..shared_bf16`) in the 2-node op: launches of its own in O and P, and in regime D
GEMM1's units in the exchange leg (its last ones in the node kernel) and GEMM2's in the return leg.
"""

from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, rocdl

from .. import shared_bf16 as _base
from .._vendor import comm_ops
from .._vendor.small_node import config as node_cfg
from ..shared_bf16 import (
    CUS,
    VER,
    XCDS,
    QuadTile,
    RingTile,
    Rows,
    _attrs,
    _ring_unit,
    _u32,
    _unit,
    check,
    ring_bytes,
    tile_of,
    units_of,
)

#: sixteenths of GEMM1's units in the node kernel, by rows
FRONT = ((16, 8), (64, 3), (1 << 30, 0))


class LegSpec(NamedTuple):
    """GEMM1's units in the exchange leg, its last ``front`` in the node kernel, GEMM2's in the return leg (``legs``'
    ``sh``, the node kernel's ``front``): ring tiles of 4 waves."""

    hidden: int
    inter: int
    g1: RingTile
    g2: RingTile
    front: int

    def tag(self) -> str:
        t = "_".join("x".join(map(str, t)) for t in (self.g1, self.g2))
        return f"_bf{VER}_{t}_f{self.front}"

    @property
    def place(self) -> str:
        """``shared.Spec.place``: whether the node kernel holds units."""
        return "k" if self.front else "x"

    def roles(self, leg: str):
        return _LegRoles(self, leg)

    def units(self, act: bool, rows: int) -> int:
        return units_of(
            rows,
            *((self.inter, True, self.g1) if act else (self.hidden, False, self.g2)),
        )


class _LegRoles:
    """The units of a leg (``"x"`` / ``"r"``) or the node kernel (``"k"``), traced in its body. Its arguments: rows, the
    activation rows, the weights, then the leg's own end of the GEMM (GEMM1: the hidden rows, GEMM2: the output rows).
    """

    #: the leg kernels' launch attributes
    attrs = {"value_attrs": _attrs(256)}

    def __init__(self, spec: LegSpec, leg: str):
        self.s, self.act = spec, leg != "r"
        self.tile, h, i = spec.g1 if self.act else spec.g2, spec.hidden, spec.inter
        self.unit = _ring_unit(
            K=h if self.act else i, N=i if self.act else h, act=self.act, tile=self.tile
        )
        self.lds_bytes = nbytes = ring_bytes(self.tile) * self.tile.kw
        assert self.tile.mw * self.tile.nw * self.tile.kw == 4

        @fx.struct
        class Lds:
            pool: fx.Array[fx.Int8, nbytes, 1024]

        self.storage = Lds

    def _count(self, rows):
        bm = fx.Int32(self.tile.bm)
        return (rows + bm - fx.Int32(1)) // bm * fx.Int32(self.s.units(self.act, 1))

    def _run(self, lds, u, a, b, c, rows):
        m, n = _unit(_u32(u), self.s.units(self.act, 1))
        self.unit(
            fx.Int32(fx.ptrtoint(lds.pool.ptr)), lds.pool.ptr, a, b, c, rows, m, n
        )

    def exchange(self, lds, u, tid, rows, x, base, w, end):
        self._run(lds, u, end, w, base, rows)

    def front(self, lds, cta, tid, grid, producers, rows, base, w, end):
        """The node kernel's workgroup ``cta``: one of GEMM1's last units, on the CUs without a producer (workgroups b and
        b + 256 share a CU), second workgroups first: they claim routed work later."""
        free = CUS - 1 - producers
        assert self.s.front <= free * (grid // CUS)

        @comm_ops.traced
        def go():
            c = cta % fx.Int32(CUS)
            i = fx.Int32(CUS - 1) - c
            if const_expr(grid > CUS):
                i = i + (cta < fx.Int32(CUS)).select(fx.Int32(free), fx.Int32(0))
            u0 = self._count(rows) - fx.Int32(self.s.front)
            u = u0 + i
            if (
                (c > fx.Int32(producers))
                & (i < fx.Int32(self.s.front))
                & (u >= fx.Int32(0))
            ):
                self._run(lds, u, end, w, base, rows)
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()

        go()

    def tail_ctas(self, rows):
        return self._count(rows)

    def tail(self, lds, v, tid, rows, base, out, w, end, *_):
        self._run(lds, v, base, w, end, rows)

    def out(self, base):  # nothing to add to the routed rows
        return None

    def wait_rows(self, r0, r1, tid, rows, base):
        pass


class SharedBf16(_base.SharedBf16):
    """The launches and buffers of :class:`..shared_bf16.SharedBf16`, and regime D's units (``units``)."""

    def __init__(self, *, hidden: int, inter: int, m_max: int, device):
        super().__init__(hidden=hidden, inter=inter, m_max=m_max, device=device)
        #: the share of GEMM1's units in the node kernel, at most one a workgroup of its producer-free CUs, and the
        #: producers it has at most
        self.front, self.front_producers = FRONT, 128

    def spec(self, n: int, fp4: bool = False) -> LegSpec:
        """Regime D: the units of a call of ``n`` rows a rank."""
        kw = node_cfg.kernel_kwargs("k3", n)
        free = CUS - 1 - min(kw["num_dispatch_cu"], self.front_producers)
        tiles = tile_of(self.g1_tiles, n), tile_of(self.g2_tiles, n)
        sp = LegSpec(self.hidden, self.inter, *tiles, 0)
        want = sp.units(True, n) * tile_of(self.front, n) / 16
        return sp._replace(front=int(min(free * kw["grid_mult"], want)) // XCDS * XCDS)

    def leg_args(self, leg: str, spec: LegSpec, t: int, r: Rows) -> tuple:
        """(rows, extra workgroups, activation rows, weights, hidden or output rows) of a leg."""
        x = leg == "x"
        units = max(0, spec.units(x, r.t) - (spec.front if x else 0))
        w, end = (r.w.w1, r.x) if x else (r.w.w2, r.out)
        return r.t, units, self.q.data_ptr(), w.data_ptr(), end.data_ptr(), 0, 0


__all__ = [
    "FRONT",
    "LegSpec",
    "QuadTile",
    "RingTile",
    "Rows",
    "SharedBf16",
    "check",
]
