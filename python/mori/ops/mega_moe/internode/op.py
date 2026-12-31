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

Rank ``r`` (node ``r // 8``, local rank ``r % 8``) owns experts ``[r E / 16, (r + 1) E / 16)``. A call sends this rank's
rows as 1x32 MX fp8 to its rail peer (the same local rank on the other node) with RDMA writes on rail connections only
(GDA); each node runs its half of the experts on its own rows and the peer's; the peer's bf16 sums of this rank's rows
come back and are added: ``y = bf16(f32(node(own)) + f32(peer(own)))``.

Regimes, by the rows a rank of the call ``n`` (``max_tokens``, else ``m_max``):

- D (n <= 1024; flash 1536, k3 512): :class:`.decode.Decode`, three launches: the exchange, a node kernel that reads the
  relayed rows as they land and posts their return, the return's wait and add.
- P (n <= 16384): :class:`.prefill.Prefill`'s legs around :class:`~mori.ops.mega_moe.MegaMoeOp` calls on row segments: the
  relayed rows in one or two parts, each returned as it finishes, and the own rows under the return (:func:`pipe_plan`).
- O (k3 between the two): one ``MegaMoeOp`` call over the own and the relayed rows.

The shared expert (``shared_inter``) runs on this rank's own rows, in the time the node waits for the rail, into a buffer
of its own; the last add gives ``bf16(f32(y) + f32(shared))``, the bits of ``routed.add_(shared)`` (:mod:`.shared`).
"""

from __future__ import annotations

import torch

from .. import route_state as _rs
from .._vendor.small_node import config as _cfg
from ..weights import MegaMoeWeights
from . import decode as _decode
from . import shared as _shared
from .prefill import Prefill
from .rail import rail_layout, rail_vmm_bytes

WORLD, NODE = 16, 8
#: networks served, by shape
NETWORKS = _cfg.NETS
#: situv2's (beta, linear beta)
SITU = NETWORKS["k3"]["situ_betas"]
SWIGLU_ALPHA = 1.702
#: networks whose shared expert is a second output on rows of its own: (shared_hidden, shared_inter), BF16 weights
SHARED2 = {"k3": (7168, 6144)}
#: rows a rank at most: of regime O without and with the shared expert (the rail's windows hide it; a node pass is 4096
#: rows), of P
O_MAX, P_MAX = {"k3": (1536, 2048)}, 16384
#: P: from so many rows a rank the relayed ones go in two parts, the first ``SPLIT`` / 16 of them (not Kimi K3's: the
#: GEMMs are its limit, not the rail)
SPLIT_FROM, SPLIT = {"flash": 2304, "v4_pro": 2304, "m3": 1792}, 7
#: P without a shared expert, from so many rows: these sixteenths of the own rows go before the relayed ones (default 4)
OWN_FIRST_FROM, OWN_FIRST = 4096, {"k3": 8}
#: P: rows a node call at most, one pass of the node layer (default 8192)
CALL_ROWS = {"k3": 4096}
#: SHARED2 in O and P: its work before the first wait, in sixteenths of a GEMM (``shared.Rows.run``); the rest runs under
#: the return
SHARED2_X = 8
#: node calls up to these rows run on a node instance of at most this m_max, larger ones on one of the largest call's
NODE_SPLIT = 4096


# fmt: off
def network_of(*, experts: int, topk: int, hidden: int, inter: int) -> str:
    """The network of a shape; ``ValueError`` for another."""
    want = (int(hidden), int(inter), int(experts), int(topk))
    for k, v in NETWORKS.items():
        if (v["hidden"], v["inter"], v["experts"], v["topk"]) == want:
            return k
    raise ValueError(f"MegaMoeInternodeOp serves {', '.join(NETWORKS)} only; none has (hidden, inter, experts, topk) {want}")


def regime_of(network: str, n: int, shared: bool = False) -> str:
    """D, O or P for a call of ``n`` rows a rank (``shared``: with a shared expert)."""
    if n <= NETWORKS[network]["rows"]:
        return "D"
    return "O" if n <= O_MAX.get(network, (0, 0))[bool(shared)] else "P"


def pipe_plan(network: str, n: int, shared: bool = False) -> tuple:
    """A P call's steps in order, (kind, rows): ``"s"`` the shared expert of the own rows (SHARED2: ``"w"``, its work up
    to a point, ``shared.Rows.run``), ``"r"`` a part of the relayed rows, returned as it finishes, ``"o"`` own rows. While
    the first relayed rows travel the GPU runs the shared expert, or some own rows; the rest of the own rows run under the
    relayed ones' return."""
    cap = CALL_ROWS.get(network, 8192)

    def calls(kind, rows):  # of at most ``cap`` rows, about equal
        step = min(cap, -(-rows // max(1, -(-rows // cap)) // 64) * 64)
        return [(kind, min(step, rows - a)) for a in range(0, rows, step or 1)]

    def part(sixteenths):
        return round(n * sixteenths / 1024) * 64

    r1 = part(SPLIT) if n >= SPLIT_FROM.get(network, n + 1) else 0
    o1 = part(OWN_FIRST.get(network, 4)) if n >= OWN_FIRST_FROM and not shared else 0
    rows = (*calls("o", o1), *calls("r", r1), *calls("r", n - r1), *calls("o", n - o1))
    if shared and network in SHARED2:
        return (("w", SHARED2_X), *rows, ("w", 32))
    return (("s", n), *rows) if shared else rows


def node_calls(network: str, n: int, shared: bool = False) -> list:
    """Rows of each node-layer call of a call of ``n`` rows a rank (none in D)."""
    reg = regime_of(network, n, shared)
    if reg != "P":
        return [2 * n] if reg == "O" else []
    return [r for k, r in pipe_plan(network, n, shared) if k in "ro"]


def _pow2(v: int) -> int:
    return 1 << (int(v) - 1).bit_length()


def _sizes(network: str, m_max: int, shared: bool | None = None) -> tuple:
    """(D rows, the node instances' m_max (small, big; 0: none), own rows of the rail window) of an op of ``m_max``
    (``shared`` None: enough with and without the shared expert): the small instance serves the node calls up to
    ``NODE_SPLIT`` rows, the big one the larger."""
    kinds = (False, True) if shared is None else (shared,)
    top = max(max(node_calls(network, n, sh), default=0) for n in range(1, m_max + 1) for sh in kinds)
    d = NETWORKS[network]["rows"]
    own = max(min(m_max, O_MAX.get(network, (0, 0))[sh]) for sh in kinds)
    nodes = _pow2(min(top, NODE_SPLIT)) if top else 0, _pow2(top) if top > NODE_SPLIT else 0
    return min(m_max, d), nodes, own if own > d else 0


def _check_shape(network: str, m_max: int, act, swiglu_limit, swiglu_alpha, situ_beta, situ_linear_beta):
    net = NETWORKS[network]
    if act != net["act"]:
        raise ValueError(f"{network}: act must be {net['act']!r}, got {act!r}")
    if float(swiglu_limit or 0.0) != net["swiglu_limit"]:
        raise ValueError(f"{network}: swiglu_limit must be {net['swiglu_limit'] or None}, got {swiglu_limit}")
    if act == "swigluoai" and abs(float(swiglu_alpha) - SWIGLU_ALPHA) > 1e-9:
        raise ValueError(f"{network}: swiglu_alpha must be {SWIGLU_ALPHA}, got {swiglu_alpha}")
    if act == "situv2" and (situ_beta, situ_linear_beta) != SITU:
        raise ValueError(f"{network}: situ_beta, situ_linear_beta must be {SITU}, got {(situ_beta, situ_linear_beta)}")
    if not 1 <= int(m_max) <= P_MAX:
        raise ValueError(f"{network}: m_max must be in [1, {P_MAX}], got {m_max}")


class MegaMoeInternodeOp:
    """An EP16 MoE layer over two nodes of 8 MI355X, A8W4 (MX fp4 weights, 1x32 MX fp8 activations), bf16 out. Networks,
    by shape (hidden, inter, experts, topk): flash (5120, 2304, 384, 6), v4_pro (7168, 3072, 384, 6), m3 (6144, 3072, 128,
    4), k3 (3584, 3072, 896, 16). Other shapes raise ``ValueError``.

    Shared expert (``shared_inter=inter``, not k3): the op returns ``routed.add_(shared)`` with the shared expert of this
    rank's rows in its checkpoint's format (``MegaMoeWeights.shared``: MX fp8, m3 also MX fp4). k3's (``shared_inter=6144,
    shared_hidden=7168``, BF16 weights) reads the full hidden states and is added after the routed sum's norm and
    up-projection, so it is a second output: ``op(x, w, ids, shared_x=h)`` returns ``(routed, shared)``. The routed rows
    are bit for bit those of the op without it.

    Collective: all 16 ranks construct it with the same shape and call it in the same order, with the same ``max_tokens``
    and the same layer. Each rank passes its own T rows (``T <= max_tokens``, 0 included). Without ``out=`` the result
    aliases the op's buffer and the next call overwrites it.

    One call at a time: calls and graph replays of an instance share its windows, generation words and buffers, with
    ``out=`` too, so each must have finished on the GPU before the next starts. One stream does that; between streams the
    caller orders them (``stream.wait_stream(previous)`` before the call or replay), on every rank alike.

    Experts: ids are global physical expert slots; rank ``r`` owns ``[r E / 16, (r + 1) E / 16)`` and its weights hold
    exactly those, in order.

    Row counts and layers: in regime D the first call of a row count (``max_tokens``) builds its kernels, and a layer's
    first call its tables; both are eager. Before capturing graphs call :meth:`warmup` with the counts and the layers of
    the serving loop: any of them can then be captured, and replayed in any order (the same on every rank).

    Communicators: ``node_comm``, the node's 8-rank cco Communicator (one LSA team, uncached windows; rank = local rank);
    ``rail_comm``, the 16-rank one, rank ``node * 8 + local``. Size both with :meth:`vmm_bytes_for`, or build them with
    :meth:`init_communicators`. The op asks for GDA rail connections only: QPs to the rail peer and to no other rank. The
    NICs must be ionic (AMD Pollara): regime D writes their work requests itself.
    """

    def __init__(self, node_comm, rail_comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 expert_weights: MegaMoeWeights | None = None, act: str = "silu",
                 swiglu_limit: float | None = None, swiglu_alpha: float = SWIGLU_ALPHA,
                 situ_beta: float | None = None, situ_linear_beta: float | None = None,
                 shared_inter: int | None = None, shared_hidden: int | None = None):
        """``m_max``: the most rows a rank passes in one call (1 .. 16384). ``expert_weights``: this rank's ``E / 16``
        experts (:func:`~mori.ops.mega_moe.preshuffle_weights`), read in place; ``None``: every call passes them. ``act``
        and its parameters: the network's (checked). ``shared_inter``, ``shared_hidden``: with the layer's shared expert,
        weights ``expert_weights.shared`` (:func:`~mori.ops.mega_moe.preshuffle_shared_weights`)."""
        self._closed = True
        self._decode = self._prefill = None
        self._nodes = []
        self._rail_comm = rail_comm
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
        self._plans = {}  # tests: {rows: steps} instead of pipe_plan's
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
        H, K, M, dev = self.hidden, self.topk, self.m_max, self.device
        if self.shared2:
            self._sh2 = _shared.SharedBf16(hidden=self.shared2[0], inter=self.shared2[1], m_max=M, device=dev)
        self._w = None if expert_weights is None else self._bind(expert_weights)
        try:
            if self.node_m_max[0]:
                from ..op import MegaMoeOp

                sit = dict(situ_beta=SITU[0], situ_linear_beta=SITU[1]) if act == "situv2" else {}
                for nm in filter(None, self.node_m_max):  # small, then big
                    self._nodes.append(MegaMoeOp(
                        node_comm, experts=self.experts // 2, topk=K, hidden=H, inter=self.inter, m_max=nm,
                        expert_weights=self._w, swiglu_limit=self.swiglu_limit, act=act,
                        swiglu_alpha=swiglu_alpha, comb_rows="bf16", **sit,
                    ))
                self._prefill = Prefill(rail_comm, hidden=H, topk=K, experts=self.experts, m_max=M, own_rows=own, device=dev)
                self._y = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                self._shp = None
                if self.shared_inter:  # the shared expert's rows, added with the return
                    self._shp = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                    self._mx = _shared.SharedMxP(net, min(M, 8192), dev)
                self._pad = (torch.zeros((M, H), dtype=torch.bfloat16, device=dev),
                             torch.zeros((M, K), dtype=torch.float32, device=dev),
                             torch.full((M, K), -1, dtype=torch.int32, device=dev))
            self._decode = _decode.Decode(node_comm, rail_comm, network=net, m_max=self.d_rows, shared=bool(self.shared_inter),
                                          device=dev)
            # a rank with no rows runs one padding row in D
            self._dpad = (torch.zeros((1, H), dtype=torch.bfloat16, device=dev),
                          torch.zeros((1, K), dtype=torch.float32, device=dev),
                          torch.full((1, K), -1, dtype=torch.int32, device=dev))
        except Exception:
            self._release()
            raise
        self._closed = False

    # --- sizing -------------------------------------------------------------------------------------------------

    @staticmethod
    def window_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, inter: int,
                         m_max: int) -> tuple:
        """(node, rail) window bytes the constructor allocates on each communicator."""
        net, d, nm, own = MegaMoeInternodeOp._plan_sizes(world_size, experts, topk, hidden, inter, m_max)
        node, rail = _decode.window_bytes(net, d)
        if nm[0]:
            from ..op import MegaMoeOp

            for v in filter(None, nm):
                node += MegaMoeOp.window_bytes_for(NODE, experts=experts // 2, topk=topk, hidden=hidden, inter=inter,
                                                   m_max=v)
            rail += rail_layout(hidden, topk, m_max, True, own)["total"]
        return node, rail

    @staticmethod
    def vmm_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, inter: int,
                      m_max: int) -> tuple:
        """(node, rail) ``per_rank_vmm`` for ``Communicator.init``: the windows, the device communicators'
        resources and the VMM rounding. Add the needs of every other operator alive on the same communicators."""
        net, d, nm, own = MegaMoeInternodeOp._plan_sizes(world_size, experts, topk, hidden, inter, m_max)
        node, rail = _decode.vmm_bytes(net, d)
        if nm[0]:
            from ..op import MegaMoeOp

            for v in filter(None, nm):
                node += MegaMoeOp.vmm_bytes_for(NODE, experts=experts // 2, topk=topk, hidden=hidden, inter=inter,
                                                m_max=v)
            rail += rail_vmm_bytes(rail_layout(hidden, topk, m_max, True, own)["total"])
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
            self._sh2.checked(w.shared)
        if self.shared_inter:
            if w.shared is None:
                raise ValueError("shared_inter: expert_weights needs shared= (preshuffle_shared_weights)")
            _shared.check(self.network, w.shared, self.device)
        return w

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

    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, *,
                 expert_weights: MegaMoeWeights | None = None, out: torch.Tensor | None = None,
                 max_tokens: int | None = None, shared_x: torch.Tensor | None = None,
                 shared_out: torch.Tensor | None = None, route: _rs.RouteState | None = None):
        """One layer call on the current stream. ``x`` bf16 ``[T, hidden]``, ``topk_weights`` fp32 ``[T, topk]``,
        ``topk_ids`` int32 ``[T, topk]`` (global physical slots, ``-1`` = none), contiguous, on the op's device.
        Returns bf16 ``[T, hidden]``, the top-k weighted sum: ``out`` if given, else a view of the op's buffer.

        ``max_tokens``: the rows a rank this call runs, the same on every rank (``T <= max_tokens <= m_max``); it picks
        the regime, and rows ``[T, max_tokens)`` run as padding. Pass the step's bucket on every call: ``None`` is
        ``m_max``, a full prefill call whatever T is.
        ``expert_weights``: this call's layer instead of the bound one (read in place; new weights take one eager
        call before a graph captures them).

        ``shared_x`` (an op built with ``shared_hidden``): the shared expert's input, bf16 ``[T, shared_hidden]``; the
        call returns ``(routed, shared)``, ``shared`` bf16 ``[T, shared_hidden]`` in ``shared_out`` if given, else a view
        of the op's buffer. The routed rows are those of the op without it."""
        self._check_open()
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(f"the current device is cuda:{torch.cuda.current_device()}, the op is on {self.device}")
        t = self._check_inputs(x, topk_ids, topk_weights)
        n = self.m_max if max_tokens is None else int(max_tokens)
        if not t <= n <= self.m_max:
            raise ValueError(f"max_tokens={n} must be in [T={t}, m_max={self.m_max}]")
        w = self._w if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        if route is not None:
            if not isinstance(route, _rs.RouteState):
                raise TypeError(f"route must be a RouteState, got {type(route).__name__}")
            if route.world_size != NODE or route.num_physical_experts != NODE * self.epr:
                raise ValueError(
                    f"internode per-node route shape ({route.world_size} ranks, {route.num_physical_experts} experts) "
                    f"must match one node ({NODE} ranks, {NODE * self.epr} experts)"
                )
            if route.eplb is not None:
                if route.layer_id is None:
                    raise ValueError("route.layer_id is required when route.eplb is set")
                if getattr(route.eplb, "world_size", NODE) != NODE:
                    raise ValueError(f"internode per-node eplb requires world_size={NODE}, got {route.eplb.world_size}")
                route.eplb._validate_layer_weights(route.layer_id, w)
        if out is not None and (out.dtype != torch.bfloat16 or tuple(out.shape) != (t, self.hidden)
                                or not out.is_contiguous() or out.device != self.device):
            raise ValueError(f"out must be a contiguous bf16 [{t}, {self.hidden}] on {self.device}")
        s2 = self._shared2_args(shared_x, shared_out, t, n, w)
        y = self._routed(x, topk_weights, topk_ids, t, n, w, out, s2, route)
        return y if s2 is None else (y, s2.out)

    def _shared2_args(self, sx, so, t, n, w):
        """The call's shared expert (``shared_hidden``) as a :class:`.shared.Rows`, or None."""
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

    def _routed(self, x, topk_weights, topk_ids, t, n, w, out, s2, route=None):
        if n == 0:
            return out if out is not None else x.new_empty((0, self.hidden))
        reg = self.regime_of(n)
        if reg == "D":
            return self._call_d(x, topk_weights, topk_ids, t, n, w, out, s2, route)
        y = out if out is not None and t == n else self._y[:n]
        if t < n:
            x, topk_weights, topk_ids = self._padded(x, topk_weights, topk_ids, t, n)
        call = self._call_o if reg == "O" else self._call_p
        call(x, topk_weights, topk_ids, t, n, w, y, s2, route)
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

    def _call_d(self, x, wts, ids, t, n, w, out, s2, route=None):
        if t == 0:
            x, wts, ids = self._dpad
        # t = 0: the shared expert's builds too, with no rows
        y = self._decode(
            x, wts, ids, w, n, s2 or (w.shared if self.shared_inter else None), t, out if t else None, route=route
        )
        return y if t else (out if out is not None else y[:0])

    def _node_call(self, x, wts, ids, out, w, *, route=None, update_route: bool = True):
        rows = int(x.shape[0])
        node = next(nd for nd in self._nodes if rows <= nd.m_max)
        kw = {} if w is self._w else {"expert_weights": w}
        if route is not None:
            kw["route"] = route
            if not update_route:
                kw["_update_route"] = False
        node(x, wts, ids, out=out, max_tokens=rows, **kw)
        return node

    def _call_o(self, x, wts, ids, t, n, w, y, s2, route=None):
        """O (Kimi K3): exchange, the node layer over [own | relayed] rows, return, add."""
        R = self._prefill
        R.scan([n], ids)
        R.send(0, 0, n, x, wts, ids, copy=True)
        if s2:
            s2.run(SHARED2_X)
        R.land(0, 0, n, n)
        o2 = R.out2(n)  # its relayed half is what the return sends
        self._node_call(R.x_in[: 2 * n], R.wts_in[: 2 * n], R.ids_in[: 2 * n], o2, w, route=route)
        R.give(0, 0, n)
        if s2:
            s2.run(32)
        R.add(0, 0, n, y, o2)

    def _call_p(self, x, wts, ids, t, n, w, y, s2, route=None):
        """P: :func:`pipe_plan`'s steps: the exchange's parts posted at the start, each relayed part returned as it
        finishes, own rows under the return, the shared expert's rows added last."""
        R = self._prefill
        steps = self._plans.get(n) or pipe_plan(self.network, n, bool(self.shared_inter or s2))
        parts, a = [], 0
        for k, r in steps:
            if k == "r":
                parts.append((a, r))
                a += r
        R.scan([r for _, r in parts], ids)
        for j, (a, r) in enumerate(parts):
            R.send(j, a, r, x, wts, ids)
        o = j = 0
        last_node, node_passes = None, {}
        for k, r in steps:
            if k == "w":
                if s2:
                    s2.run(r)
            elif k == "s":
                self._mx.run(x[:t], self._shp[:t], w.shared)
            elif k == "o":
                own = slice(o, o + r)
                nd = self._node_call(x[own], wts[own], R.ids_in[own], y[own], w, route=route, update_route=False)
                last_node = nd
                node_passes[nd] = node_passes.get(nd, 0) + max(1, -(-r // nd.max_tok))
                o += r
            else:
                a, d = parts[j][0], slice(n + parts[j][0], n + parts[j][0] + r)
                R.land(j, a, r, n)
                nd = self._node_call(R.x_in[d], R.wts_in[d], R.ids_in[d], R.rb[a : a + r], w, route=route, update_route=False)
                last_node = nd
                node_passes[nd] = node_passes.get(nd, 0) + max(1, -(-r // nd.max_tok))
                R.give(j, a, r)
                j += 1
        for j, (a, r) in enumerate(parts):
            R.add(j, a, r, y, y, self._shp)
        if route is not None and last_node is not None:
            st = torch.cuda.current_stream(self.device)
            last_node._run_route_state_update(route, False, st, num_passes=node_passes[last_node])

    # --- warmup, stats, self-test, lifetime ---------------------------------------------------------------------

    def warmup(self, tokens=None, *, expert_weights=None, route_states=None,
               use_route_state: bool = False, eplb=None, migrator=None) -> None:
        """Set up and compile the row counts ``tokens`` (the ``max_tokens`` a serving loop passes; default
        ``m_max``): one eager call with a balanced routing for each count and each weight format of the shared expert
        among the layers. ``expert_weights``: a layer's weights, or a list of every layer's, whose calls at these counts
        can then be captured, whatever rows each rank passes. Collective."""
        if eplb is not None and migrator is not None and eplb is not migrator:
            raise ValueError("pass eplb= or migrator=, not both")
        ctrl = eplb if eplb is not None else migrator
        layers = expert_weights if isinstance(expert_weights, list) else [expert_weights]
        layers = [self._w if w is None else self._bind(w) for w in layers]
        if None in layers:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        first = {w.shared.fmt if self.shared_inter else None: w for w in reversed(layers)}  # a layer of each format
        E, K, dev = self.experts, self.topk, self.device
        for n in tokens or (self.m_max,):
            n = int(n)
            x = torch.zeros((n, self.hidden), dtype=torch.bfloat16, device=dev)
            base = (self.rank * n + torch.arange(n, device=dev)) % (E // K)
            ids = (base[:, None] + torch.arange(K, device=dev)[None, :] * (E // K)).to(torch.int32).contiguous()
            wts = torch.full((n, K), 1.0 / K, dtype=torch.float32, device=dev)
            sx = x.new_zeros((n, self.shared2[0])) if self.shared2 else None
            for w in first.values():
                self(x, wts, ids, expert_weights=w, max_tokens=n, shared_x=sx)
        rs_list = (
            [None] * len(layers)
            if route_states is None
            else (route_states if isinstance(route_states, list) else [route_states] * len(layers))
        )
        for w, rs in zip(layers, rs_list):
            self._decode.add_layer(w, route=rs)
        if use_route_state or route_states is not None or ctrl is not None:
            self._decode.warmup_route_state(use_route_state=True, eplb=ctrl)
            for nd in self._nodes:
                nd.warmup(expert_weights=layers[0], use_route_state=True, eplb=ctrl)
        torch.cuda.synchronize(dev)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this MegaMoeInternodeOp has been closed")

    def stats(self) -> dict:
        """What the landing checks counted since construction, graph replays included, as [returned data, exchanged data]
        of D and of O / P: ``late_*`` came after their word and were waited for, ``lost_*`` never came (:meth:`check`).
        Waits for the device."""
        self._check_open()
        torch.cuda.synchronize(self.device)  # (replays on other streams count too)
        out = {}
        for name, rail in (("d", self._decode.rail), ("op", self._prefill)):
            v = rail.late.tolist() if rail is not None else [0, 0]
            out[f"late_{name}"], out[f"lost_{name}"] = [c & 0xFFFFFFFF for c in v], [c >> 32 for c in v]
        return out

    def check(self) -> None:
        """Raise if a call so far read data that never landed behind its word: the reader gives up after some 0.1 s and
        goes on with the sentinel (NaN rows and weights, no expert for an id), so that call's output is wrong; build the
        op anew. Rows sent with inf or nan read as the sentinel too, wait as long and count. A word that never comes (a
        broken QP) is not counted: its reader waits for ever, and so does this. Waits for the device; a serving loop calls
        it now and then."""
        st = self.stats()
        lost = st["lost_d"], st["lost_op"]
        if any(map(any, lost)):
            raise RuntimeError(f"rank {self.rank}: rail data that never landed, or rows sent with inf or nan "
                               f"([returned, exchanged] reads): D {lost[0]}, O / P {lost[1]}")

    def self_test(self) -> None:
        """Check that each rail moves bytes to the rail peer and the node layer's copy engines move bytes between
        the node's GPUs; raise on a rank where they do not. Collective."""
        self._check_open()
        rails = ("D", self._decode.rail), ("O / P", self._prefill)
        bad = [name for name, rail in rails if rail is not None and not rail.probe()]
        for nd in self._nodes:
            nd.self_test()
        if bad:
            raise RuntimeError(f"self-test: the rail peer's bytes did not arrive ({', '.join(bad)}) on rank {self.rank}")

    def close(self) -> None:
        """Release the windows and device communicators (the communicators stay the caller's, with the VMM they had
        before the op). Collective: it waits for this rank's rail requests, then for every rank, so no window goes while
        a peer still writes it. Idempotent."""
        if not self._closed:
            torch.cuda.synchronize(self.device)
            for rail in (self._decode.rail, self._prefill):
                if rail is not None:
                    rail.quiet()
            self._rail_comm.barrier()
            self._release()

    def _release(self) -> None:
        """:meth:`close` without the wait for the other ranks."""
        self._closed = True
        nodes, self._nodes = self._nodes, []
        node_comms = [dc for nd in nodes for dc in (nd.state.dev_comm, nd.dev_comm)]  # their op leaves them open
        for h in (self._decode, self._prefill, *nodes, *node_comms):
            if h is not None:
                h.close()
        self._decode = self._prefill = None

    def __enter__(self) -> MegaMoeInternodeOp:
        return self

    def __exit__(self, exc_type, *exc) -> None:
        """:meth:`close`; after an exception the other ranks may not come, so only this rank's resources go."""
        if exc_type is None:
            self.close()
        elif not self._closed:
            torch.cuda.synchronize(self.device)
            self._release()


__all__ = [
    "MegaMoeInternodeOp",
    "NETWORKS",
    "network_of",
    "node_calls",
    "pipe_plan",
    "regime_of",
]
