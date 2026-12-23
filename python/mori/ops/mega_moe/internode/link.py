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
"""The rail side of the internode op: a window on the 16-rank communicator, GDA connections to the rail peer only,
and the legs between the two nodes.

Rank ``node * 8 + local`` talks over RDMA only to rank ``(1 - node) * 8 + local``: the dev comm is created with
``GDA_CONNECTION_RAIL``, which gives QPs to that one peer and empty endpoint slots for every other rank.

Rows [0, M) of a plane are this rank's, rows [M, 2 M) (or [n, 2 n) for a call of n rows) the peer's. A leg has two
parts (part j: flag words, generations and requests at ``j * PART``); leg x is the exchange, leg r the return.

Legs by regime (the node layers call them):
- D: :meth:`RailLink.post_x` (set-up), :meth:`RailLink.wait`, :meth:`RailLink.land_x`; the fused legs
  (``legs.build_dual_lv`` / ``build_retw_lv``) post with ``fast`` 3.
- O (one call of 2 n rows, relayed): :meth:`RailLink.pre`, :meth:`RailLink.post_relay`, the node layer's relay and
  return words (:meth:`RailLink.relay_words`, :meth:`RailLink.ret_words`), :meth:`RailLink.wait` of leg r with
  :meth:`RailLink.xreq`, :meth:`RailLink.add_r`.
- P (pipelined parts): :meth:`RailLink.pre`, :meth:`RailLink.post_x` a part, :meth:`RailLink.wait` +
  :meth:`RailLink.land_x` a part, :meth:`RailLink.post_r` a part, :meth:`RailLink.wait` of leg r's last part (every
  part posts a word on every QP, so it implies the earlier ones), :meth:`RailLink.add_r` with the landing check.
"""

from __future__ import annotations

#: parts a leg at most
PARTS = 4
#: requests: 32 int64 slots per (leg, part): x0 x1 r0 r1 x2 x3 r2 r3
REQ_WORDS = 64 * PARTS
#: flag words and generations of a leg: 32 per part
GEN_WORDS = 32 * PARTS
ALIGN = 4096


def _align(v: int, a: int = ALIGN) -> int:
    return -(-int(v) // a) * a


def rail_layout(
    hidden: int, topk: int, m_max: int, live: bool = False, own_rows: int = 0
) -> dict:
    """Byte offsets of the rail window's regions (4 KiB aligned) and ``total``. ``own_rows``: a region of that many
    bf16 rows ending where ``rb`` starts (a 2 n-row node output whose last n rows are ``rb``'s first).
    """
    H, K, M = int(hidden), int(topk), int(m_max)
    S = H // 32
    regions = [
        ("x", 2 * M * H * 2),  # bf16 rows the node layer reads: own, then the peer's
        ("ids", 2 * M * K * 4),
        ("wts", 2 * M * K * 4),
        ("xq", 2 * M * H),  # fp8 wire
        ("xs", 2 * M * S),  # its e8m0 scales
        ("fx", GEN_WORDS * 8),  # flag words of the exchange
        ("fr", GEN_WORDS * 8),  # flag words of the return
        ("fs", 128 * 8),  # staged words sent (leg x [0, 64), leg r [64, 128))
        ("idsn", 2 * M * K * 4),  # ids masked to this node's experts
        ("idsx", M * K * 4),  # own ids masked to the peer node's
        ("wtl", M * K * 4),  # the peer's weights as they land
    ]
    if own_rows:
        regions.append(("own", int(own_rows) * H * 2))
    regions.append(("rb", 2 * M * H * 2))  # bf16 return: sent [0, M), landed [M, 2 M)
    if live:
        regions.append(("lv", 64 * 8))  # the peer's live row words
    lay, o = {}, 0
    for name, nb in regions:
        if name == "own":  # flush against rb
            o = _align(o + nb) - nb
        lay[name] = o
        o = _align(o + nb)
    lay["total"] = o
    return lay


def vmm_bytes(window_bytes: int) -> int:
    """``per_rank_vmm`` of the 16-rank communicator for one rail window: the window plus the GDA resources."""
    return _align(window_bytes, 64 << 20) + (256 << 20)


class RailLink:
    """One regime's rail window and legs.

    ``rail_comm``: the 16-rank cco Communicator, rank ``node * 8 + local``. ``experts``: global experts (node
    ``i`` owns ``[i E / 2, (i + 1) E / 2)``). ``qps``: QPs a leg part; ``relay``: part 0 on QPs of its own (D, O),
    contexts ``2 qps``, else ``qps``. ``fast`` 3: the single-owner ionic post (D; builds ``fdesc``). ``live``: the
    ``lv`` words (D). ``land``: the landed return rows start as the 0xFFFF sentinel (D, P); ``land_check``: add_r
    counts the late units (P). ``own_rows``: the ``own`` region (:meth:`out2`).
    """

    def __init__(
        self,
        rail_comm,
        *,
        hidden: int,
        topk: int,
        experts: int,
        m_max: int,
        qps: int,
        relay: bool = False,
        fast: int = 0,
        live: bool = False,
        land: bool = False,
        land_check: bool = False,
        own_rows: int = 0,
        device=None,
    ):
        import torch
        from mori.cco import GDA_CONNECTION_RAIL, CCODevCommRequirements
        from mori.tensor_utils import from_gpu_ptr

        from . import post as _post

        W = 8
        if rail_comm.nranks != 2 * W:
            raise ValueError("the rail communicator must have 16 ranks (2 nodes x 8)")
        if not 1 <= qps <= 32 or fast not in (0, 3):
            raise ValueError(
                f"qps must be in [1, 32] and fast 0 or 3, got {qps}, {fast}"
            )
        self.node, self.local = divmod(rail_comm.rank, W)
        self.peer = 1 - self.node  # the rail team index of the other node
        self.H, self.K, self.M = int(hidden), int(topk), int(m_max)
        self.enode = int(experts) // 2
        self.lo = self.node * self.enode
        self.qps, self.relay, self.fast = int(qps), bool(relay), int(fast)
        self.contexts = self.qps * (2 if relay else 1)
        self.device = (
            device
            if isinstance(device, torch.device)
            else torch.device(
                "cuda", torch.cuda.current_device() if device is None else device
            )
        )
        self.comm = rail_comm
        self.mem = self.win = self.dc = None
        self.rails: dict = {}
        self._dual = None
        H, K, M, S, dev = self.H, self.K, self.M, self.H // 32, self.device
        try:
            self.own_rows = int(own_rows)
            o = self.off = rail_layout(H, K, M, live, self.own_rows)
            self.mem = rail_comm.alloc_mem(o["total"])
            self.win = rail_comm.register_window(self.mem.ptr, o["total"])
            r = CCODevCommRequirements()
            r.gda_connection_type = GDA_CONNECTION_RAIL
            r.gda_context_count = self.contexts
            r.gda_signal_count = 0
            r.gda_counter_count = 0
            self.dc = rail_comm.create_dev_comm(r)
            # rail-only: QPs to the one peer with the same LSA rank on the other node, none elsewhere
            if (
                self.dc.lsa_size != W
                or self.dc.lsa_rank != self.local
                or self.dc._dev_comm.gda_conn_type != GDA_CONNECTION_RAIL
            ):
                raise RuntimeError(
                    "the rail communicator must be two 8-rank LSA teams with GDA rail connections"
                )
            wl = self.wl = self.win.local_ptr
            from_gpu_ptr(wl, (o["total"],), torch.uint8).zero_()

            def view(name, rows, cols, dt):
                return from_gpu_ptr(wl + o[name], (rows * cols,), dt).view(rows, cols)

            self.xin = view("x", 2 * M, H, torch.bfloat16)
            self.idsw = view("ids", 2 * M, K, torch.int32)
            self.wtsw = view("wts", 2 * M, K, torch.float32)
            self.xq = view("xq", 2 * M, H, torch.uint8).view(torch.float8_e4m3fn)
            self.xs = view("xs", 2 * M, S, torch.uint8)
            self.idsn = view("idsn", 2 * M, K, torch.int32)
            self.idsx = view("idsx", M, K, torch.int32)
            self.wtl = view("wtl", M, K, torch.int32)
            self.rb = view("rb", 2 * M, H, torch.bfloat16)
            self.idsn.fill_(-1)
            self._sentinel()
            #: exchanged rows, ids and weights read before they landed, waited out
            self.late_x = torch.zeros(1, dtype=torch.int64, device=dev)
            if land:  # landed rows start as the sentinel (the adds keep it so)
                self.rb[M:].view(torch.int16).fill_(-1)
            self.land_ctr = (
                torch.zeros(1, dtype=torch.int64, device=dev) if land_check else None
            )
            if land_check:  # P: pack.py's counters, the row skip's places and counts
                self.esc = torch.zeros(PARTS * 128, dtype=torch.int64, device=dev)
                self.pos = torch.zeros(M, dtype=torch.int32, device=dev)
                self.live = torch.zeros(PARTS * 8, dtype=torch.int64, device=dev)
            self.genx = torch.zeros(GEN_WORDS, dtype=torch.int64, device=dev)
            self.genr = torch.zeros(GEN_WORDS, dtype=torch.int64, device=dev)
            self.req = torch.zeros(REQ_WORDS, dtype=torch.int64, device=dev)
            self.ring = (
                torch.zeros(32, dtype=torch.int64, device=dev) if relay else None
            )
            self.fdesc, self.fd = None, 0
            if fast:
                self.fdesc, _ = _post.fast_desc(
                    self.dc.ptr, self.win.handle, self.peer, self.contexts, dev, 0
                )
                self.fd = self.fdesc.data_ptr()
        except Exception:
            self.close()
            raise

    def _sentinel(self) -> None:
        """The exchange's landed half (rows [M, 2 M) of ``xq`` / ``xs`` / ``ids``, ``wtl``) as the landing check expects
        it before a row lands: all ones, ids -2. Every reader puts it back behind its read.
        """
        import torch

        M = self.M
        for t in (self.xq[M:], self.xs[M:], self.wtl):
            t.view(torch.uint8).fill_(255)
        self.idsw[M:].fill_(-2)

    def arm(self) -> None:
        """:meth:`_sentinel` after an exchange nobody read (collective, eager)."""
        import torch

        self._sentinel()
        torch.cuda.synchronize()
        self.comm.barrier()

    # --- launchers -------------------------------------------------------------------------------------------

    def _stream(self):
        import flydsl.expr as fx
        import torch

        return fx.Stream(torch.cuda.current_stream().cuda_stream)

    def launcher(self, leg: str, mode: str, parts: int = 1):
        """The rail launcher of (leg, mode, parts), built on first use (post modes of one part with ``fast``)."""
        from . import rail as rl

        key = (leg, mode, parts)
        L = self.rails.get(key)
        if L is None:
            L = self.rails[key] = rl.build_rail(
                self.qps, leg, mode, parts, fast=self.fast if parts == 1 else 0
            )
        return L

    @staticmethod
    def _slot(leg: str, part: int) -> int:
        return part + part // 2 * 2 + (0 if leg == "x" else 2)

    def rail(self, leg, mode, rows, regs, part=0, two=None, xreq=0) -> None:
        """One rail launch of leg part ``part`` (``two`` = (row1, rows1): parts 0 and 1 in one launch); ``regs``:
        up to 4 (local offset, peer offset, bytes a row) of the window."""
        from . import post as _post
        from . import rail as rl
        from .wire import go

        gen, flag = (self.genx, "fx") if leg == "x" else (self.genr, "fr")
        regs = list(regs) + [(0, 0, 0)] * (rl.NREG - len(regs))
        slot = self._slot(leg, part)
        row1, rows1 = two if two is not None else (0, 0)
        L = self.launcher(leg, mode, 1 if two is None else 2)
        go(
            L,
            self.dc.ptr,
            self.win.handle,
            self.wl,
            self.off[flag] + part * _post.PART,
            gen.data_ptr() + part * _post.PART,
            self.req.data_ptr() + slot * _post.PART,
            self.peer,
            rows,
            row1,
            rows1,
            *[v for r in regs for v in r],
            xreq,
            *([self.fd] if getattr(L, "fast", 0) else []),
            self._stream(),
        )

    def wait(self, leg: str, part: int = 0, two=None, xreq: int = 0) -> None:
        """Wait for leg part ``part``'s request and the peer's word (``two``: both parts; ``xreq``: also leg x's
        requests at that address)."""
        self.rail(leg, "wait", 0, [], part, two, xreq)

    def xreq(self) -> int:
        """The exchange's requests, waited for by the return's launch (relay)."""
        return self.req.data_ptr() if self.relay else 0

    # --- legs ------------------------------------------------------------------------------------------------

    def pre(self, n, x, wts, ids, copy_x: bool = False) -> None:
        """Own rows, one launch: the fp8 wire, ids / weights into the window, the node mask (``copy_x``: the bf16
        rows too; relay: the peer node's mask in ``idsx``)."""
        from . import wire

        wire.pre(
            x,
            ids,
            wts,
            self.xq[:n],
            self.xs[:n],
            self.idsw[:n],
            self.idsn[:n],
            self.wtsw[:n],
            self.lo,
            self.enode,
            xo=self.xin[:n] if copy_x else None,
            idsx=self.idsx[:n] if self.relay else None,
            lx=self.peer * self.enode,
        )

    def post_x(self, n, r0, r1, part, mode="post") -> None:
        """Exchange part ``part``: own rows [r0, r1) (fp8 wire, ids, weights) to landed rows [r0, r1) of the peer
        (``mode`` full: also wait for the peer's)."""
        o, H, K, S, M = self.off, self.H, self.K, self.H // 32, self.M
        regs = [
            (o["xq"] + r0 * H, o["xq"] + (M + r0) * H, H),
            (o["xs"] + r0 * S, o["xs"] + (M + r0) * S, S),
            (o["ids"] + r0 * K * 4, o["ids"] + (M + r0) * K * 4, K * 4),
            (o["wts"] + r0 * K * 4, o["wtl"] + r0 * K * 4, K * 4),
        ]
        self.rail("x", mode, r1 - r0, regs, part)

    def post_relay(self, n) -> None:
        """Relay (O): part 0 = ids masked for the peer's node and weights, part 1 = the fp8 wire, one launch, to rows
        [n, 2 n) of the peer; part 1 rings behind part 0 and puts its word after the rows.
        """
        from . import rail as rl
        from .wire import go

        if not self.relay:
            raise RuntimeError("post_relay needs relay=True")
        if self._dual is None:
            self._dual = rl.build_rail_dual(self.qps, "x")
        o, H, K, S = self.off, self.H, self.K, self.H // 32
        regs = [
            (o["idsx"], o["idsn"] + n * K * 4, K * 4),
            (o["wts"], o["wts"] + n * K * 4, K * 4),
            (o["xq"], o["xq"] + n * H, H),
            (o["xs"], o["xs"] + n * S, S),
        ]
        go(
            self._dual,
            self.dc.ptr,
            self.win.handle,
            o["fx"],
            self.genx.data_ptr(),
            self.req.data_ptr(),
            self.ring.data_ptr(),
            o["fs"],
            self.wl + o["fs"],
            self.peer,
            n,
            0,
            n,
            *[v for r in regs for v in r],
            self._stream(),
        )

    def land_x(self, n, r0, r1, part, wait: bool = True) -> None:
        """Relayed rows [r0, r1) of exchange part ``part`` (waited for unless ``wait`` is off): bf16 rows, node mask and
        weights, at rows [n + r0, n + r1)."""
        from . import wire

        if wait:
            self.wait("x", part)
        a, b, M = n + r0, n + r1, self.M
        wire.mid(
            self.xq[M + r0 : M + r1],
            self.xs[M + r0 : M + r1],
            self.xin[a:b],
            self.idsw[M + r0 : M + r1],
            self.idsn[a:b],
            self.lo,
            self.enode,
            self.wtl[r0:r1],
            self.wtsw[a:b],
            self.late_x,
        )

    def post_r(self, r0, n, rel, part, mode="post", xreq=0) -> None:
        """Return part ``part``: ``rel`` (bf16 node sums of relayed rows [r0, r0 + n)) to the peer's landed half
        (copied to ``rb[r0:r0 + n]`` unless it is there)."""
        o, H, M = self.off, self.H, self.M
        if rel.data_ptr() != self.rb[r0].data_ptr():
            self.rb[r0 : r0 + n].copy_(rel)
        regs = [(o["rb"] + r0 * H * 2, o["rb"] + (M + r0) * H * 2, H * 2)]
        self.rail("r", mode, n, regs, part, xreq=xreq)

    def add_r(self, r0, r1, y, base, shared=None) -> None:
        """``y[r0:r1] = base + the peer's sums of rows [r0, r1)`` (landed; ``land_check``: wait out the sentinel), then
        ``+ shared`` (bf16 rows [r0, r1))."""
        from . import wire

        M = self.M
        lw = self.land_ctr.data_ptr() if self.land_ctr is not None else 0
        wire.add_bf(
            self.rb[M + r0 : M + r1], y[r0:r1], base=base, land=lw, shared=shared
        )

    # --- P's parts in one launch each (:mod:`.pack`) ------------------------------------------------------------

    def _alt(self, leg: str, part: int) -> tuple:
        """Leg part ``part``'s words (window offset), generations and requests of :mod:`.pack`'s launches."""
        from . import pack as pk
        from . import post as _post

        s = part * _post.PART + pk.WORDS
        flag, gen = ("fx", self.genx) if leg == "x" else ("fr", self.genr)
        req = self._slot(leg, part) * _post.PART + pk.WORDS
        return self.off[flag] + s, gen.data_ptr() + s, self.req.data_ptr() + req

    def _rows(self, r0: int, part: int, skip: bool) -> tuple:
        """The row skip's places of own rows [r0, ..) and the live counts of their part ``part`` (0, 0: off)."""
        return (
            (self.pos[r0:].data_ptr(), self.live[part * 8 :].data_ptr())
            if skip
            else (0, 0)
        )

    def scan(self, parts, ids) -> None:
        """Row skip: the places of the rows of the leg parts (row counts ``parts``) that need the peer's node."""
        from . import pack as pk

        ps, lv = self._rows(0, 0, True)
        pk.scan(ids, parts, ps, lv, self.peer * self.enode, self.enode)

    def send_x(self, r0, m, part, x, wts, ids, skip: bool) -> None:
        """:meth:`pre` and :meth:`post_x` of own rows [r0, r0 + m), exchange part ``part``, in one launch."""
        from . import pack as pk
        from . import wire

        s, nw = slice(r0, r0 + m), pk.groups(m, self.H, pk.UP)
        ts = x, ids, wts, self.xq, self.xs, self.idsw, self.wtsw, self.idsn
        wire.go(
            pk.build_pre(self.H, self.K, skip),
            self.dc.ptr,
            self.win.handle,
            self.wl,
            *self._alt("x", part),
            self.peer,
            self.M,
            self.off["wtl"] - self.off["wts"],
            m,
            nw,
            *[t[s].data_ptr() for t in ts],
            *self._rows(r0, part, skip),
            self.esc[part * 128 :].data_ptr(),
            self.lo,
            self.enode,
            pk.NQ * nw,
            self._stream(),
        )

    def wait_x(self, part: int) -> None:
        """Wait for :meth:`send_x`'s part ``part`` of the peer."""
        from .wire import go

        go(
            self.launcher("x", "wait"),
            self.dc.ptr,
            self.win.handle,
            self.wl,
            *self._alt("x", part),
            self.peer,
            *[0] * 16,
            self._stream(),
        )

    def land_xs(self, n, r0, m, part) -> None:
        """:meth:`land_x` of relayed rows [r0, r0 + m) sent by :meth:`send_x` with the row skip."""
        from . import pack as pk
        from . import wire

        a, b, M, nw = r0, r0 + m, self.M, pk.groups(m, self.H, 1)
        ts = self.xq[M + a : M + b], self.xs[M + a : M + b], self.xin[n + a : n + b]
        ts += self.idsw[M + a : M + b], self.idsn[n + a : n + b]
        ts += self.wtl[a:b], self.wtsw[n + a : n + b], self.late_x
        wire.go(
            pk.build_mid(self.H, self.K),
            *(t.data_ptr() for t in ts),
            self.wl + self._alt("x", part)[0],
            m,
            nw,
            self.lo,
            self.enode,
            pk.NQ * nw,
            self._stream(),
        )

    def send_r(self, r0, m, part, skip: bool) -> None:
        """Return part ``part`` packed: the bf16 sums ``rb[r0:r0 + m]`` through the own half of ``x`` (no P call uses
        it) to the peer's landed rows; ``skip``: the live rows of the exchange part's words.
        """
        from . import pack as pk
        from . import wire

        nw = pk.groups(m, self.H, pk.UP)
        wire.go(
            pk.build_pack(self.H, skip),
            self.dc.ptr,
            self.win.handle,
            self.wl,
            *self._alt("r", part),
            self.peer,
            m,
            nw,
            self.rb[r0:].data_ptr(),
            self.xin[r0:].data_ptr(),
            self.off["rb"] + (self.M + r0) * self.H * 2,
            self.wl + self._alt("x", part)[0] if skip else 0,
            self.esc[part * 128 :].data_ptr(),
            pk.NQ * nw,
            self._stream(),
        )

    def add_x(self, r0, m, part, y, base, shared=None, skip: bool = False) -> None:
        """:meth:`add_r` of own rows [r0, r0 + m) as return part ``part`` (:meth:`send_r`) lands."""
        from . import pack as pk
        from . import wire

        nw = pk.groups(m, self.H, pk.UP)
        word, *gen_req = self._alt("r", part)
        wire.go(
            pk.build_add(self.H, shared is not None, skip),
            self.dc.ptr,
            self.wl + word,
            *gen_req,
            m,
            nw,
            self.rb[self.M + r0 :].data_ptr(),
            base[r0:].data_ptr(),
            y[r0:].data_ptr(),
            0 if shared is None else shared[r0:].data_ptr(),
            *self._rows(r0, part, skip),
            self.land_ctr.data_ptr(),
            pk.NQ * nw,
            self._stream(),
        )

    def out2(self, n):
        """bf16 [2 n, H] ending at ``rb[n]``: a node output of own rows then relayed rows whose relayed half is the
        sent plane (``n <= own_rows``)."""
        import torch
        from mori.tensor_utils import from_gpu_ptr

        if not 0 < n <= self.own_rows:
            raise ValueError(f"out2: n must be in [1, {self.own_rows}], got {n}")
        a = self.wl + self.off["rb"] - n * self.H * 2
        return from_gpu_ptr(a, (2 * n * self.H,), torch.bfloat16).view(2 * n, self.H)

    # --- descriptors of a node layer that posts / waits itself (O) -------------------------------------------

    def relay_words(self, n) -> list:
        """The relayed rows' words (8 int64): first relayed row, part 1's flag words and generations, the wire
        planes, the QPs, part 0's flag words and generations (the layer waits for the relayed ids itself).
        """
        from . import post as _post

        f = self.wl + self.off["fx"]
        g = self.genx.data_ptr()
        return [
            n,
            f + _post.PART,
            g + _post.PART,
            self.xq.data_ptr(),
            self.xs.data_ptr(),
            self.qps,
            f,
            g,
        ]

    def ret_words(self, n) -> list:
        """The return's words (bf16 plane): first relayed row, the sent plane here, the dev comm / window / flag
        words / generations / requests of leg r part 0, the peer, the plane's offsets here and at the peer, the
        QPs, leg r's staged words (window offset, local address)."""
        from . import post as _post

        o, H, M = self.off, self.H, self.M
        return [
            n,
            self.rb.data_ptr(),
            0,
            self.dc.ptr,
            self.win.handle,
            o["fr"],
            self.genr.data_ptr(),
            self.req.data_ptr() + 2 * _post.PART,
            self.peer,
            o["rb"],
            o["rb"] + M * H * 2,
            0,
            0,
            self.qps,
            o["fs"] + 512,
            self.wl + o["fs"] + 512,
        ]

    def close(self) -> None:
        """Release the window. Idempotent; synchronise first if a launch may still be in flight."""
        for h in (self.dc, self.win, self.mem):
            if h is not None:
                h.close()
        self.dc = self.win = self.mem = None


__all__ = ["RailLink", "rail_layout", "vmm_bytes"]
