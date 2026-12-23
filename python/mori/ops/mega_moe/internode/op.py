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
"""``MegaMoeInternodeOp``: the MegaMoE layer over two nodes of 8 MI355X (EP16), gfx950.

Rank ``r`` (node ``r // 8``, local rank ``r % 8``) owns experts ``[r E / 16, (r + 1) E / 16)``; node ``i`` owns
``[i E / 2, (i + 1) E / 2)``. A call sends this rank's rows as 1x32 MX fp8 to its rail peer (the same local rank on
the other node) with RDMA writes on rail connections only (GDA); each node runs its half of the experts on its own
rows and the peer's; the peer's bf16 sums of this rank's rows come back and are added:
``y = bf16(f32(node(own)) + f32(peer(own)))``.

Regimes, by the rows a rank of the call ``n`` (``max_tokens``, else ``m_max``):

- D (n <= 1024; flash: 1536, k3: 512): :class:`.small.SmallNode`, three launches (the exchange, a node kernel
  that reads the relayed rows as they land and posts their return, the return's wait and add).
- O (k3: n <= 1536; the others: none): the exchange, :class:`~mori.ops.mega_moe.MegaMoeOp` over the 2 n own and
  relayed rows, the return, the add.
- P (n <= 16384): the node layer on row segments: the relayed rows in one to three parts, each returned as
  it finishes, then the own rows under the return (:func:`pipe_plan`). Where the rail is the limit, calls send fewer
  bytes for the same bits: the return packed to 12.25 bits a value, and only the rows that need the peer (:mod:`.pack`).

The shared expert (``shared_inter``) runs on this rank's own rows, in the time the node waits for the rail, into a
buffer of its own; the last add gives ``bf16(f32(y) + f32(shared))``, the bits of ``routed.add_(shared)``.

The node layer runs on two :class:`~mori.ops.mega_moe.MegaMoeOp` instances on the node communicator: node calls up
to ``NODE_SPLIT`` rows on one of at most that ``m_max``, larger ones on one of the largest call's.
"""

from __future__ import annotations

import torch

from .._vendor.small_node import config as _cfg
from ..weights import MegaMoeWeights
from . import link as _link
from . import shared as _shared
from . import shared_bf16 as _bf16
from . import small as _small

#: networks served, by shape (the node kernels hold their activation)
NETWORKS = {
    k: dict(
        hidden=v["hidden"],
        inter=v["inter"],
        experts=v["experts"],
        topk=v["topk"],
        act=v["act"],
        swiglu_limit=v["swiglu_limit"],
    )
    for k, v in _cfg.NETS.items()
}
#: situv2's (beta, linear beta) (k3)
SITU = _cfg.NETS["k3"]["situ_betas"]
SWIGLU_ALPHA = 1.702
#: rows a rank of regime D at most with the shared expert (default 1024)
SH_D_MAX = {"k3": 384}
#: rows a rank of regime O at most (the other networks: none, D then P)
O_MAX = {"k3": 1536}
#: the same with the shared expert, which the rail's windows hide (a node pass is 4096 rows)
O_MAX_SH = {"k3": 2048}
#: rows a rank of regime P at most, the op's m_max
P_MAX = 16384
#: P's plan by (network, with the shared expert): (up to these rows a rank, where the relayed rows' parts end, in
#: sixteenths[, sixteenths of the shared expert's rows in the first launch: the own calls carry the rest[,
#: sixteenths of the own rows before the relayed ones]])
PIPE_PARTS = {
    ("flash", False): (
        (1791, ()),
        (2815, (3,)),
        (6143, (6,)),
        (12287, (7,), 16, 4),
        (1 << 30, (4, 10), 16, 8),
    ),
    ("v4_pro", False): (
        (1919, ()),
        (2559, (3,)),
        (5119, (6,)),
        (12287, (7,), 16, 4),
        (1 << 30, (4, 10), 16, 8),
    ),
    ("m3", False): (
        (1343, ()),
        (2303, (3,)),
        (3071, (6,)),
        (12287, (7,), 16, 4),
        (1 << 30, (4, 8)),
    ),
    ("k3", False): ((2815, ()), (1 << 30, (), 16, 8)),
    ("flash", True): (
        (2303, ()),
        (3007, (4,), 8),
        (6143, (7,)),
        (7679, (6,)),
        (14335, (7,), 0, 6),
        (1 << 30, (4, 9), 0, 8),
    ),
    ("v4_pro", True): (
        (2303, ()),
        (4607, (8,)),
        (11263, (6,)),
        (13823, (7,), 0, 6),
        (1 << 30, (6,), 0, 8),
    ),
    ("m3", True): (
        (1791, ()),
        (2303, (3,)),
        (3583, (6,), 8),
        (5119, (6,), 12),
        (7167, (8,)),
        (10239, (7,), 0, 4),
        (12287, (6,)),
        (1 << 30, (4, 8)),
    ),
    ("k3", True): ((3071, ()), (1 << 30, (8,))),
}
#: P, by (network, with the shared expert): the (first, last) rows a rank where the return goes packed, and where rows
#: that need no peer expert do not travel (then packed too; :mod:`.pack`); none: never
PACK_ROWS = {
    ("flash", False): ((2304, 2815), (6144, 1 << 30)),
    ("flash", True): ((1409, 2303), (6144, 1 << 30)),
    ("v4_pro", False): ((1409, 2431), (5120, 1 << 30)),
    ("v4_pro", True): ((1409, 2303), (11264, 1 << 30)),
}
SKIP_ROWS = {
    ("m3", False): ((1025, 2303), (3072, 1 << 30)),
    ("m3", True): ((1025, 2303), (3072, 1 << 30)),
}
#: P: rows a node call at most (default 8192), one pass of the node layer
CALL_ROWS = {"k3": 4096}
WORLD, NODE = 16, 8
#: networks whose shared expert is a second output on rows of its own: (shared_hidden, shared_inter), BF16 weights
SHARED2 = {"k3": (7168, 6144)}
#: SHARED2 in O and P: its work before the first wait, (rows up to, ``shared_bf16.Rows.run``'s point: 16 = GEMM1, 32 =
#: all); the rest runs under the return
SHARED2_X = {
    "O": ((767, 16), (1 << 30, 8)),
    "P": ((1 << 30, 5),),
}
#: node calls up to these rows run on a node instance of at most this m_max, larger ones on one of the largest call's
NODE_SPLIT = 4096


def network_of(*, experts: int, topk: int, hidden: int, inter: int) -> str:
    """The network of a shape; ``ValueError`` for another."""
    want = (int(hidden), int(inter), int(experts), int(topk))
    for k, v in NETWORKS.items():
        if (v["hidden"], v["inter"], v["experts"], v["topk"]) == want:
            return k
    raise ValueError(
        f"MegaMoeInternodeOp serves {', '.join(NETWORKS)} only; no network has (hidden, inter, experts, topk) "
        f"{want}"
    )


def d_max(network: str, shared: bool = False) -> int:
    """Rows a rank of regime D at most (the node kernel's largest runtime holds 2 n rows)."""
    net = _cfg.NETS[network]
    d = net.get("max_rows", net["max_cap"] // 2)
    return min(d, SH_D_MAX.get(network, 1024)) if shared else d


def shared2_x(regime: str, n: int) -> int:
    """SHARED2_X's point of a call of ``n`` rows a rank."""
    return next(x for top, x in SHARED2_X[regime] if n <= top)


def regime_of(network: str, n: int, shared: bool = False) -> str:
    """D, O or P for a call of ``n`` rows a rank (``shared``: with a shared expert)."""
    if n <= d_max(network, shared):
        return "D"
    return "O" if n <= (O_MAX_SH if shared else O_MAX).get(network, 0) else "P"


def _cut(n: int, sixteenths: int) -> int:
    """``n`` * ``sixteenths`` / 16 in 64-row steps, at least 64 rows on each side."""
    return max(64, min(n - 64, int(round(n * sixteenths / 1024)) * 64))


def pipe_plan(network: str, n: int, shared: bool = False) -> tuple:
    """A P call's steps in order, (kind, rows): ``"r"`` a part of the relayed rows, returned as it finishes, ``"o"`` own
    rows, ``"os"`` own rows whose node call also computes so many rows of the shared expert, ``"s"`` the shared expert
    of own rows in a launch of its own (SHARED2: ``"w"``, its work up to a point, ``shared_bf16.Rows.run``). The
    relayed rows come first, so their return overlaps the own rows' call; a small first part has its return ready when
    the exchange ends."""
    for top, cuts, *more in PIPE_PARTS[network, bool(shared)]:
        if n <= top:
            break
    first, before = (*more, *(16, 0)[len(more) :])
    cap = CALL_ROWS.get(network, 8192)

    def calls(kind, rows):  # of at most ``cap`` rows, about equal
        step = min(cap, -(-rows // (-(-rows // cap)) // 64) * 64) if rows else 1
        return [(kind, min(step, rows - a)) for a in range(0, rows, step)]

    ends = [_cut(n, c) for c in cuts] + [n]
    rel = [c for a, b in zip([0] + ends, ends) for c in calls("r", b - a)]
    o1 = _cut(n, before) if before else 0
    own = calls("o", n - o1)
    if shared and network in SHARED2:
        return (("w", shared2_x("P", n)), *calls("o", o1), *rel, *own, ("w", 32))
    s = min(n, -(-n * first // 2048) * 128)  # whole 128-row tiles
    own0 = calls("o", o1)
    if shared and s < n:  # over the own calls by their rows, in whole tiles
        mine, left, q = own0 + own, n - s, []
        for i, (_, r) in enumerate(mine):
            q.append(
                left
                if i == len(mine) - 1
                else min(left, -(-(n - s) * r // n // 128) * 128)
            )
            left -= q[-1]
        mine = [("os", r, v) if v else ("o", r) for (_, r), v in zip(mine, q)]
        own0, own = mine[: len(own0)], mine[len(own0) :]
    return ((("s", s),) if shared and s else ()) + (*own0, *rel, *own)


def node_calls(network: str, n: int, shared: bool = False) -> list:
    """Rows of each node-layer call of a call of ``n`` rows a rank (none in D)."""
    reg = regime_of(network, n, shared)
    if reg == "D":
        return []
    return (
        [2 * n]
        if reg == "O"
        else [r for k, r, *_ in pipe_plan(network, n, shared) if k not in "sw"]
    )


def _pow2(v: int) -> int:
    return 1 << (int(v) - 1).bit_length()


def _sizes(network: str, m_max: int, shared: bool | None = None) -> tuple:
    """(D rows, the node instances' m_max (small, big; 0: none), own rows of the rail window) of an op of
    ``m_max`` (``shared`` None: enough with and without the shared expert): the small instance serves the node calls
    up to ``NODE_SPLIT`` rows, the big one the larger."""
    d, kinds = min(m_max, d_max(network)), (
        (False, True) if shared is None else (shared,)
    )
    top = max(
        max(node_calls(network, n, sh), default=0)
        for n in range(1, m_max + 1)
        for sh in kinds
    )
    if not top:
        return d, (0, 0), 0
    o = max(O_MAX.get(network, 0), O_MAX_SH.get(network, 0) if True in kinds else 0)
    own = min(m_max, o) if o > min(d_max(network, sh) for sh in kinds) else 0
    return d, (_pow2(min(top, NODE_SPLIT)), _pow2(top) if top > NODE_SPLIT else 0), own


def _check_shape(
    network: str,
    m_max: int,
    act,
    swiglu_limit,
    swiglu_alpha,
    situ_beta,
    situ_linear_beta,
):
    net = NETWORKS[network]
    if act != net["act"]:
        raise ValueError(f"{network}: act must be {net['act']!r}, got {act!r}")
    if float(swiglu_limit or 0.0) != net["swiglu_limit"]:
        lim = net["swiglu_limit"] or None
        raise ValueError(f"{network}: swiglu_limit must be {lim}, got {swiglu_limit}")
    if act == "swigluoai" and abs(float(swiglu_alpha) - SWIGLU_ALPHA) > 1e-9:
        raise ValueError(
            f"{network}: swiglu_alpha must be {SWIGLU_ALPHA}, got {swiglu_alpha}"
        )
    if act == "situv2" and (situ_beta, situ_linear_beta) != SITU:
        raise ValueError(
            f"{network}: situ_beta, situ_linear_beta must be {SITU}, got {(situ_beta, situ_linear_beta)}"
        )
    if int(m_max) < 1:
        raise ValueError(f"m_max must be at least 1, got {m_max}")
    if int(m_max) > P_MAX:
        raise NotImplementedError(
            f"{network}: at most {P_MAX} rows a rank, got m_max={m_max}"
        )


class MegaMoeInternodeOp:
    """An EP16 MoE layer over two nodes of 8 MI355X: rail exchange (GDA, rail connections only), each node's half of
    the experts, rail return. A8W4 (MX fp4 weights, 1x32 MX fp8 activations), bf16 out.

    Networks by shape (hidden, inter, experts, topk): flash (5120, 2304, 384, 6, silu, limit 10), v4_pro (7168,
    3072, 384, 6, silu, limit 10), m3 (6144, 3072, 128, 4, swigluoai, limit 7), k3 (3584, 3072, 896, 16, situv2
    4 / 25). Other shapes raise ``ValueError``.

    Shared expert (``shared_inter=``, not k3): the op adds the shared expert of this rank's rows, in its checkpoint's
    format (``MegaMoeWeights.shared``: MX fp8, m3 also MX fp4). The result has the bits of the routed-only op's output
    ``.add_`` the shared rows (bf16), every GEMM of it summing K ascending in one pass.

    k3's shared expert (``shared_inter=6144, shared_hidden=7168``, BF16 weights) reads the full hidden states and is
    added after the routed sum's norm and up-projection, so it is a second output: ``op(x, w, ids, shared_x=h)`` returns
    ``(routed, shared)``. It runs on this rank's own rows where the node waits for the rail (:mod:`.shared_bf16`); the
    routed rows are bit for bit those of the op without it.

    Collective: all 16 ranks construct it with the same shape and call it the same number of times, in the same
    order, with the same ``max_tokens`` and the same layer. Each rank passes its own T rows (``T <= max_tokens``,
    0 included). Without ``out=`` the result aliases the op's buffer and the next call overwrites it.

    Experts: ids are global physical expert slots; rank ``r`` owns ``[r E / 16, (r + 1) E / 16)`` and its weights
    hold exactly those, in order.

    Row counts: the first call of ``n`` rows (``max_tokens``) in regime D runs a set-up (eager, collective: one
    exchange and the node kernel's build), and a layer's first call at a set-up count builds its tables: call
    :meth:`warmup` with the counts and layers of the serving loop before capturing graphs. Any counts and layers warmed
    up can then be captured and replayed in any order (the same on every rank). O and P keep no per-count state.

    Communicators: ``node_comm``, the node's 8-rank cco Communicator (one LSA team, uncached windows; rank = local
    rank); ``rail_comm``, the 16-rank one, rank ``node * 8 + local``. Size both with :meth:`vmm_bytes_for`, or build
    them with :meth:`init_communicators`. The op asks the rail communicator for GDA rail connections only: QPs to
    the rail peer and to no other rank.
    """

    # fmt: off
    def __init__(self, node_comm, rail_comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 expert_weights: MegaMoeWeights | None = None, act: str = "silu",
                 swiglu_limit: float | None = None, swiglu_alpha: float = SWIGLU_ALPHA,
                 situ_beta: float | None = None, situ_linear_beta: float | None = None,
                 shared_inter: int | None = None, shared_hidden: int | None = None):
        # fmt: on
        """``m_max``: the most rows a rank passes in one call (1 .. 16384). ``expert_weights``: this rank's
        ``E / 16`` experts (:func:`~mori.ops.mega_moe.preshuffle_weights`), read in place; ``None``: every call
        passes them. ``act`` / ``swiglu_limit`` / ``swiglu_alpha`` / ``situ_beta`` / ``situ_linear_beta``: the
        network's (checked). ``shared_inter`` (``inter``): the call also computes the layer's shared expert
        (``expert_weights.shared``: :func:`~mori.ops.mega_moe.preshuffle_shared_weights`, weight 1.0) and returns
        ``routed.add_(shared)`` in bf16. k3: ``shared_inter=6144, shared_hidden=7168``, a second output instead: calls
        take ``shared_x=`` and return ``(routed, shared)`` (BF16 weights, :mod:`.shared_bf16`)."""
        self._closed = True
        self._small = self._link = None
        self._nodes = []
        net = self.network = network_of(experts=experts, topk=topk, hidden=hidden, inter=inter)
        self.shared_inter = int(shared_inter or 0)
        self.shared2 = None
        if net in SHARED2 and (shared_inter or shared_hidden):
            if (shared_hidden, shared_inter) != SHARED2[net]:
                raise ValueError(f"{net}: the shared expert is a second output with (shared_hidden, shared_inter) = "
                                 f"{SHARED2[net]}, got {(shared_hidden, shared_inter)}")
            self.shared2, self.shared_inter = SHARED2[net], 0
        elif shared_hidden:
            raise ValueError(f"{net}: shared_hidden is for {', '.join(SHARED2)}")
        if self.shared_inter and self.shared_inter != int(inter):
            raise ValueError(f"{net}: shared_inter must be {inter}, got {shared_inter}")
        self._plans = {}  # tuning: {rows: steps} instead of pipe_plan's
        self._wires = None  # tuning: (packed, skip, fused exchange) instead of _wire's rule
        _check_shape(net, m_max, act, swiglu_limit, swiglu_alpha, situ_beta, situ_linear_beta)
        if node_comm.nranks != NODE or rail_comm.nranks != WORLD:
            raise ValueError(f"needs an 8-rank node communicator and a 16-rank rail one, got "
                             f"{node_comm.nranks} / {rail_comm.nranks}")
        if rail_comm.rank % NODE != node_comm.rank:
            raise ValueError(f"rail rank {rail_comm.rank} must be node * 8 + the node rank ({node_comm.rank})")
        self.experts, self.topk, self.hidden, self.inter = int(experts), int(topk), int(hidden), int(inter)
        self.m_max, self.epr = int(m_max), self.experts // WORLD
        self.act, self.swiglu_limit = act, NETWORKS[net]["swiglu_limit"] or None
        self.rank, self.node = rail_comm.rank, rail_comm.rank // NODE
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.d_rows, self.node_m_max, own = _sizes(net, self.m_max, bool(self.shared_inter or self.shared2))
        self._calls = {"D": 0, "O": 0, "P": 0}
        self._w = None if expert_weights is None else self._bind(expert_weights)
        H, K, M, dev = self.hidden, self.topk, self.m_max, self.device
        try:
            if self.node_m_max[0]:
                from ..op import MegaMoeOp

                sit = dict(situ_beta=SITU[0], situ_linear_beta=SITU[1]) if act == "situv2" else {}
                for nm in filter(None, self.node_m_max):  # small, then big
                    self._nodes.append(MegaMoeOp(
                        node_comm, experts=self.experts // 2, topk=K, hidden=H, inter=self.inter, m_max=nm,
                        expert_weights=self._w, swiglu_limit=self.swiglu_limit, act=act,
                        swiglu_alpha=swiglu_alpha, comb_rows="bf16", shared_inter=self.shared_inter or None,
                        _sh_plane=True, **sit,
                    ))
                self._link = _link.RailLink(
                    rail_comm, hidden=H, topk=K, experts=self.experts, m_max=M, qps=8, land=True,
                    land_check=True, own_rows=own, device=dev,
                )
                self._y = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                # the shared expert's rows, added with the return
                self._shp = torch.empty((M, H), dtype=torch.bfloat16, device=dev) if self.shared_inter else None
                self._pad = (torch.zeros((M, H), dtype=torch.bfloat16, device=dev),
                             torch.zeros((M, K), dtype=torch.float32, device=dev),
                             torch.full((M, K), -1, dtype=torch.int32, device=dev))
            if self.shared2:
                self._sh2 = _bf16.SharedBf16(hidden=self.shared2[0], inter=self.shared2[1], m_max=M, device=dev)
            self._small = _small.SmallNode(node_comm, rail_comm, network=net, m_max=self.d_rows,
                                           weights=self._w if self._w is not None else self._placeholder(),
                                           shared=bool(self.shared_inter))
            # a rank with no rows runs one padding row in D
            self._dpad = (torch.zeros((1, H), dtype=torch.bfloat16, device=dev),
                          torch.zeros((1, K), dtype=torch.float32, device=dev),
                          torch.full((1, K), -1, dtype=torch.int32, device=dev))
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    # --- sizing -------------------------------------------------------------------------------------------------

    @staticmethod
    def window_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, inter: int,
                         m_max: int) -> tuple:
        """(node, rail) window bytes the constructor allocates on each communicator."""
        net, d, nm, own = MegaMoeInternodeOp._plan_sizes(world_size, experts, topk, hidden, inter, m_max)
        node = _small.node_window_bytes(net, d)
        rail = _small.rail_window_bytes(net, d)
        if nm[0]:
            from ..op import MegaMoeOp

            for v in filter(None, nm):
                node += MegaMoeOp.window_bytes_for(NODE, experts=experts // 2, topk=topk, hidden=hidden,
                                                   m_max=v, comb_rows="bf16")
            rail += _link.rail_layout(hidden, topk, m_max, own_rows=own)["total"]
        return node, rail

    @staticmethod
    def vmm_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, inter: int,
                      m_max: int) -> tuple:
        """(node, rail) ``per_rank_vmm`` for ``Communicator.init``: the windows, the device communicators'
        resources and the VMM rounding. Add the needs of every other operator alive on the same communicators."""
        net, d, nm, own = MegaMoeInternodeOp._plan_sizes(world_size, experts, topk, hidden, inter, m_max)
        node = _small.node_vmm_bytes(net, d)
        rail = _small.rail_vmm_bytes(net, d)
        if nm[0]:
            from ..op import MegaMoeOp

            for v in filter(None, nm):
                node += MegaMoeOp.vmm_bytes_for(NODE, experts=experts // 2, topk=topk, hidden=hidden,
                                                m_max=v, comb_rows="bf16")
            rail += _link.vmm_bytes(_link.rail_layout(hidden, topk, m_max, own_rows=own)["total"])
        return node, rail

    @staticmethod
    def _plan_sizes(world_size, experts, topk, hidden, inter, m_max):
        if world_size != WORLD:
            raise ValueError(f"MegaMoeInternodeOp runs on {WORLD} ranks, got {world_size}")
        net = network_of(experts=experts, topk=topk, hidden=hidden, inter=inter)
        if not 1 <= m_max <= P_MAX:
            raise ValueError(f"{net}: m_max must be in [1, {P_MAX}], got {m_max}")
        return (net, *_sizes(net, int(m_max)))

    @staticmethod
    def init_communicators(*, experts: int, topk: int, hidden: int, inter: int, m_max: int, group=None) -> tuple:
        """(node_comm, rail_comm) for this process under ``torch.distributed`` (16 ranks, 8 a node, global rank =
        node * 8 + local rank), sized by :meth:`vmm_bytes_for`. Collective over ``group`` (default: the world);
        the unique ids travel by ``all_gather_object``. The caller destroys both after closing the op."""
        import torch.distributed as dist

        from mori.cco import Communicator, UniqueId

        rank, world = dist.get_rank(group), dist.get_world_size(group)
        if world != WORLD:
            raise ValueError(f"MegaMoeInternodeOp runs on {WORLD} ranks, got {world}")
        node, local = divmod(rank, NODE)
        nv, rv = MegaMoeInternodeOp.vmm_bytes_for(WORLD, experts=experts, topk=topk, hidden=hidden, inter=inter,
                                                  m_max=m_max)
        mine = [bytes(Communicator.get_unique_id()) if local == 0 else None,
                bytes(Communicator.get_unique_id()) if rank == 0 else None]
        got = [None] * world
        dist.all_gather_object(got, mine, group=group)
        node_comm = Communicator.init(NODE, local, UniqueId.from_bytes(got[node * NODE][0]), per_rank_vmm=nv)
        rail_comm = Communicator.init(WORLD, rank, UniqueId.from_bytes(got[0][1]), per_rank_vmm=rv)
        return node_comm, rail_comm

    # --- weights ------------------------------------------------------------------------------------------------

    def _bind(self, w) -> MegaMoeWeights:
        """``w`` checked (type, bytes, device, contiguous): this rank's E / 16 experts, read in place."""
        if not isinstance(w, MegaMoeWeights):
            raise TypeError(f"expert_weights must be a MegaMoeWeights, got {type(w).__name__}")
        e, h, i = self.epr, self.hidden, self.inter
        want = (e * 2 * i * h // 2, e * 2 * i * h // 32, e * h * i // 2, e * h * i // 32)
        for name, t, nb in zip(("w1", "w1_scale", "w2", "w2_scale"), tuple(w)[:4], want):
            if t.numel() * t.element_size() != nb:
                raise ValueError(f"{name} must hold {nb} bytes, got {t.numel() * t.element_size()}")
            if t.device != self.device or not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous on {self.device}")
        if self.shared2:
            _bf16.check(w.shared, *self.shared2, self.device)
        if self.shared_inter:
            if w.shared is None:
                raise ValueError("shared_inter: expert_weights needs shared= (preshuffle_shared_weights)")
            _shared.check(self.network, w.shared, self.device)
        return w

    def _placeholder(self) -> MegaMoeWeights:
        """Unread weights of the right size (every call passes its own)."""
        e, h, i = self.epr, self.hidden, self.inter
        u8 = dict(dtype=torch.uint8, device=self.device)
        return MegaMoeWeights(torch.empty((e, 2 * i, h // 2), **u8), torch.empty(e * 2 * i * h // 32, **u8),
                              torch.empty((e, h, i // 2), **u8), torch.empty(e * h * i // 32, **u8))

    @staticmethod
    def _wkey(w) -> tuple:
        return tuple(int(t.data_ptr()) for t in tuple(w)[:4])

    # --- the call -----------------------------------------------------------------------------------------------

    def regime_of(self, n: int) -> str:
        """D, O or P for a call of ``n`` rows a rank."""
        if n in self._plans:
            return "P"
        return regime_of(self.network, n, bool(self.shared_inter or self.shared2))

    def _check_inputs(self, x, ids, wts) -> int:
        t = int(x.shape[0])
        if not 0 <= t <= self.m_max:
            raise ValueError(f"tokens={t} must be in [0, {self.m_max}]")
        for name, v in (("x", x), ("topk_ids", ids), ("topk_weights", wts)):
            if v.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {v.device}")
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (t, self.hidden) or not x.is_contiguous():
            raise ValueError(f"x must be a contiguous bf16 [{t}, {self.hidden}], got {x.dtype} {tuple(x.shape)}")
        if ids.dtype != torch.int32 or tuple(ids.shape) != (t, self.topk) or not ids.is_contiguous():
            raise ValueError(f"topk_ids must be a contiguous int32 [{t}, {self.topk}]")
        if wts.dtype != torch.float32 or tuple(wts.shape) != (t, self.topk) or not wts.is_contiguous():
            raise ValueError(f"topk_weights must be a contiguous float32 [{t}, {self.topk}]")
        return t

    # fmt: off
    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, *,
                 expert_weights: MegaMoeWeights | None = None, out: torch.Tensor | None = None,
                 max_tokens: int | None = None, shared_x: torch.Tensor | None = None,
                 shared_out: torch.Tensor | None = None):
        # fmt: on
        """One layer call on the current stream. ``x`` bf16 ``[T, hidden]``, ``topk_weights`` fp32 ``[T, topk]``,
        ``topk_ids`` int32 ``[T, topk]`` (global physical slots, ``-1`` = none), contiguous, on the op's device.
        Returns bf16 ``[T, hidden]``, the top-k weighted sum: ``out`` if given, else a view of the op's buffer.

        ``max_tokens``: the rows a rank this call runs, the same on every rank (``T <= max_tokens <= m_max``;
        ``None``: ``m_max``); it picks the regime, and rows ``[T, max_tokens)`` run as padding.
        ``expert_weights``: this call's layer instead of the bound one (read in place; new weights take one eager
        call before a graph captures them).

        ``shared_x`` (an op built with ``shared_hidden``): the shared expert's input, bf16 ``[T, shared_hidden]``; the
        call returns ``(routed, shared)``, ``shared`` bf16 ``[T, shared_hidden]`` in ``shared_out`` if given, else a view
        of the op's buffer. The routed rows are those of the op without it."""
        if self._closed:
            raise RuntimeError("this MegaMoeInternodeOp has been closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(f"the current device is cuda:{torch.cuda.current_device()}, the op is on {self.device}")
        t = self._check_inputs(x, topk_ids, topk_weights)
        n = self.m_max if max_tokens is None else int(max_tokens)
        if not t <= n <= self.m_max:
            raise ValueError(f"max_tokens={n} must be in [T={t}, m_max={self.m_max}]")
        w = self._w if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        if out is not None and (out.dtype != torch.bfloat16 or tuple(out.shape) != (t, self.hidden)
                                or not out.is_contiguous() or out.device != self.device):
            raise ValueError(f"out must be a contiguous bf16 [{t}, {self.hidden}] on {self.device}")
        s2 = self._shared2_args(shared_x, shared_out, t, n, w)
        y = self._routed(x, topk_weights, topk_ids, t, n, w, out, s2)
        return y if s2 is None else (y, s2.out)

    def _shared2_args(self, sx, so, t, n, w):
        """The call's shared expert (``shared_hidden``) as a :class:`.shared_bf16.Rows`, or None."""
        if self.shared2 is None:
            if sx is not None or so is not None:
                raise ValueError("shared_x / shared_out: the op was built without shared_hidden=")
            return None
        if sx is None:
            raise ValueError("an op built with shared_hidden= needs shared_x=")
        for name, v in (("shared_x", sx), ("shared_out", so)):
            if v is not None and (v.dtype != torch.bfloat16 or tuple(v.shape) != (t, self.shared2[0])
                                  or not v.is_contiguous() or v.device != self.device):
                raise ValueError(f"{name} must be a contiguous bf16 [{t}, {self.shared2[0]}] on {self.device}")
        return self._sh2.rows(sx, so, w.shared, n)

    def _routed(self, x, topk_weights, topk_ids, t, n, w, out, s2):
        if n == 0:
            return out if out is not None else x.new_empty((0, self.hidden))
        reg = self.regime_of(n)
        self._calls[reg] += 1
        if reg == "D":
            return self._call_d(x, topk_weights, topk_ids, t, n, w, out, s2)
        y = out if out is not None and t == n else self._y[:n]
        if t < n:
            x, topk_weights, topk_ids = self._padded(x, topk_weights, topk_ids, t, n)
        call = self._call_one if reg == "O" else self._call_pipe
        call(x, topk_weights, topk_ids, n, w, y, t if self.shared_inter else 0, s2)
        if out is not None and t < n:
            return out.copy_(y[:t])
        return y[:t]

    def _padded(self, x, wts, ids, t, n):
        """Rows [0, n) in the op's buffers, rows [t, n) padding (ids -1, weights 0)."""
        xp, wp, ip = (b[:n] for b in self._pad)
        xp[:t].copy_(x)
        wp[:t].copy_(wts)
        wp[t:].zero_()
        ip[:t].copy_(ids)
        ip[t:].fill_(-1)
        return xp, wp, ip

    def _call_d(self, x, wts, ids, t, n, w, out, s2=None):
        sn = self._small
        if self._wkey(w) != self._wkey(sn.w):
            sn.bind(w)
        if t == 0:
            x, wts, ids = self._dpad
        # t = 0: the shared builds too, with no rows
        shared = s2 or (w.shared if self.shared_inter else None)
        y = sn(x, wts, ids, n=n, shared=(shared, t) if shared else None, out=out if t else None)
        return y if t else (out if out is not None else y[:0])

    def _shared(self, x, a: int, b: int, w) -> None:
        """The shared expert of own rows [a, b) in a launch of its own, into its plane."""
        if b > a:
            node = next((nd for nd in self._nodes if b - a <= nd.max_tok), self._nodes[-1])
            node.run_shared(x[a:b], self._shp[a:b], w)

    def _node_call(self, x, wts, ids, out, w, shared=None):
        rows = int(x.shape[0])
        node = next(nd for nd in self._nodes if rows <= nd.m_max)
        kw = {} if w is self._w else {"expert_weights": w}
        node(x, wts, ids, out=out, max_tokens=rows, _shared=shared, **kw)

    def _call_one(self, x, wts, ids, n, w, y, sh: int = 0, s2=None):
        """O: exchange, the node layer over [own | relayed] rows, return, add; ``sh``: the shared expert's rows,
        computed while the exchange is in flight and added last."""
        L = self._link
        L.pre(n, x, wts, ids, copy_x=True)
        L.post_x(n, 0, n, 0, "post" if self.shared_inter or s2 else "full")
        if s2:
            s2.run(shared2_x("O", n))
        if self.shared_inter:
            self._shared(x, 0, sh, w)
        if self.shared_inter or s2:
            L.wait("x", 0)
        L.land_x(n, 0, n, 0, wait=False)
        o2 = L.out2(n)  # its relayed half is the sent plane rb[:n]
        self._node_call(L.xin[: 2 * n], L.wtsw[: 2 * n], L.idsn[: 2 * n], o2, w)
        L.post_r(0, n, o2[n:], 0, "post" if s2 else "full")
        if s2:
            s2.run(32)
            L.wait("r", 0)
        L.add_r(0, n, y, o2[:n], self._shp[:n] if self.shared_inter else None)

    def _call_pipe(self, x, wts, ids, n, w, y, sh: int = 0, s2=None):
        """P: :func:`pipe_plan`'s steps: the exchange's parts posted at the start, each relayed part returned as it
        finishes, own rows under the return, the shared expert's rows (``sh``) added last."""
        L = self._link
        steps = self._plans.get(n) or pipe_plan(self.network, n, bool(self.shared_inter or s2))
        packed, skip, fused = self._wire(n)
        parts, a = [], 0
        for k, r, *_ in steps:
            if k == "r":
                parts.append((a, r))
                a += r
        if skip:
            L.scan([r for _, r in parts], ids)
        if not fused:
            L.pre(n, x, wts, ids)
        for j, (a, r) in enumerate(parts):
            if fused:
                L.send_x(a, r, j, x, wts, ids, skip)
            else:
                L.post_x(n, a, a + r, j)
        o = s = j = 0
        for k, r, *q in steps:
            if k == "w":
                if s2:
                    s2.run(r)
            elif k == "s":
                self._shared(x, min(s, sh), min(s + r, sh), w)
                s += r
            elif k == "o":
                # the caller's weights: the peer's next call may already write the window's rows
                self._node_call(x[o : o + r], wts[o : o + r], L.idsn[o : o + r], y[o : o + r], w)
                o += r
            elif k == "os":  # the own rows' call carries q rows of the shared expert
                b, e = min(s, sh), min(s + q[0], sh)
                self._node_call(x[o : o + r], wts[o : o + r], L.idsn[o : o + r], y[o : o + r], w,
                                (x[b:e], self._shp[b:e]))
                o, s = o + r, s + q[0]
            else:
                a = parts[j][0]
                if fused:
                    L.wait_x(j)
                else:
                    L.wait("x", j)
                if skip:
                    L.land_xs(n, a, r, j)
                else:
                    L.land_x(n, a, a + r, j, wait=False)
                p, q = n + a, n + a + r
                self._node_call(L.xin[p:q], L.wtsw[p:q], L.idsn[p:q], L.rb[a : a + r], w)
                if packed:
                    L.send_r(a, r, j, skip)
                else:
                    L.post_r(a, r, L.rb[a : a + r], j)
                j += 1
        shp = self._shp[:n] if self.shared_inter else None
        if packed:  # as they land
            for j, (a, r) in enumerate(parts):
                L.add_x(a, r, j, y, y, shp, skip)
        else:
            L.wait("r", len(parts) - 1)
            L.add_r(0, n, y, y, shp)

    def _wire(self, n: int) -> tuple:
        """(the return packed, rows that need no peer expert skipped, the exchange's wire and post one launch a part)
        of a P call."""
        key = self.network, bool(self.shared_inter)
        sk, pk = (any(a <= n <= b for a, b in t.get(key, ())) for t in (SKIP_ROWS, PACK_ROWS))
        pk = pk or sk
        return self._wires or (pk, sk, pk)

    # --- warmup, stats, self-test, lifetime ---------------------------------------------------------------------

    def warmup(self, tokens=None, *, expert_weights=None) -> None:
        """Set up and compile the row counts ``tokens`` (the ``max_tokens`` a serving loop passes; default
        ``m_max``): one eager call each with a balanced routing. ``expert_weights``: a layer's weights, or a list of
        every layer's, whose calls at these counts can then be captured. Collective."""
        layers = expert_weights if isinstance(expert_weights, list) else [expert_weights]
        w = self._w if layers[0] is None else self._bind(layers[0])
        E, K, dev = self.experts, self.topk, self.device
        for n in tokens or (self.m_max,):
            n = int(n)
            x = torch.zeros((n, self.hidden), dtype=torch.bfloat16, device=dev)
            base = (self.rank * n + torch.arange(n, device=dev)) % (E // K)
            ids = (base[:, None] + torch.arange(K, device=dev)[None, :] * (E // K)).to(torch.int32).contiguous()
            wts = torch.full((n, K), 1.0 / K, dtype=torch.float32, device=dev)
            sx = x.new_zeros((n, self.shared2[0])) if self.shared2 else None
            self(x, wts, ids, expert_weights=w, max_tokens=n, shared_x=sx)
        for other in layers[1:]:
            self._small.add_layer(self._bind(other))
        torch.cuda.synchronize(dev)

    def stats(self, reset: bool = True) -> dict:
        """Calls per regime since the last reset, the D rows set up, the node instances' ``m_max``, and the landings
        waited out so far (seen after their word; returned units, exchanged data) of D and of O / P."""
        L = self._link
        out = dict(calls=dict(self._calls), d_rows=getattr(self._small, "cur", None),
                   node_m_max=self.node_m_max, late_d=self._small.late.tolist(),
                   late_op=[int(L.land_ctr), int(L.late_x)] if L is not None else [0, 0])
        if reset:
            self._calls = dict.fromkeys(self._calls, 0)
        return out

    def _probe(self, L, wait: bool) -> bool:
        """Up to 16 rows of the wire with a rank pattern, one exchange; whether the rail peer's pattern landed."""
        k, peer = min(16, L.M), (1 - self.node) * NODE + self.rank % NODE
        L.xq[:k].view(torch.uint8).fill_(self.rank + 1)
        L.xs[:k].fill_(self.rank + 1)
        torch.cuda.synchronize()
        L.comm.barrier()
        L.post_x(k, 0, k, 0, "full")
        if wait:
            L.wait("x", 0)
        torch.cuda.synchronize()
        L.comm.barrier()
        landed = L.xq[L.M : L.M + k].view(torch.uint8), L.xs[L.M : L.M + k]
        ok = all(bool((t == peer + 1).all()) for t in landed)
        L.arm()
        return ok

    def self_test(self) -> None:
        """Check that each rail moves bytes to the rail peer and the node layer's copy engines move bytes between
        the node's GPUs; raise on a rank where they do not. Collective."""
        if self._closed:
            raise RuntimeError("this MegaMoeInternodeOp has been closed")
        bad = []
        if self._link is not None and not self._probe(self._link, False):
            bad.append("O / P rail")
        sn = self._small
        if not self._probe(sn.link, True):
            bad.append("D rail")
        for nd in self._nodes:
            nd.self_test()
        if bad:
            raise RuntimeError(f"self-test: the rail peer's rows did not arrive ({', '.join(bad)}) on rank {self.rank}")

    def close(self) -> None:
        """Release the windows and device communicators (the communicators stay the caller's). Idempotent."""
        if self._closed:
            return
        self._closed = True
        torch.cuda.synchronize(self.device)
        for h in (self._small, self._link, *self._nodes):
            if h is not None:
                h.close()
        self._small = self._link = None
        self._nodes = []

    def __enter__(self) -> MegaMoeInternodeOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = [
    "MegaMoeInternodeOp",
    "NETWORKS",
    "network_of",
    "node_calls",
    "pipe_plan",
    "regime_of",
]
