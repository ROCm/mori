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
"""The small-call path of ``MegaMoeOp``: one launch of the small-input kernel (``_vendor/small``: quant, dispatch,
GEMM1, GEMM2 and combine) on a cco window of its own.

A call needs no host work: each rank picks its own token bucket (``small_config``), and the launch protocol (epoch and
parity words, double-buffered counters) is the same in every bucket. The window holds what peers write: token rows and
scales, the routes' srcmap and weights, the expert counters, the source flags, the combine input, the per-token GEMM2
counts and the combine flags. GEMM1's output is the op's ``tables.out``.

torch, FlyDSL and the kernel are imported where they are used: the sizing functions work without them.
"""

from __future__ import annotations

from . import small_config as cfg
from .tuning import ACT, NAMES, SHARED_MX, Layout, base_layout, small_top

_ALIGN = 256
# the window's regions that the producers of other ranks write
_PEER_REGIONS = (
    "rows",
    "scales",
    "wts",
    "srcmap",
    "running",
    "count_done",
    "headers",
    "arrived",
    "phys_cnt",
)


# --- sizing and selection ----------------------------------------------------------------------


def small_window_layout(layout: Layout, cap: int) -> dict:
    """Byte offsets of the small window's regions (256 B aligned, the same on every rank), plus ``total`` and ``nvm``
    (GEMM1 rows)."""
    world, epr, hidden, _, topk = layout
    slots = world * cap  # an expert
    nvm = epr * slots + 256
    meta = nvm + epr * slots  # two launch-parity halves, epr * slots apart
    sizes = [
        ("rows", world * cap * hidden),  # fp8 token rows, row src * cap + token
        ("scales", world * cap * (hidden // 32)),  # their e8m0 scales
        ("srcmap", 4 * meta),
        ("wts", 4 * meta),
        ("running", 4 * 2 * epr * world),  # expert counters
        ("count_done", 4 * 2 * world),  # source flags
        ("comb_inp", cap * topk * 2 * hidden),  # row token * topk + slot
        ("tok_done", 4 * 2 * cap),  # per-token GEMM2 counts, two halves
        ("xdb", 8 * world),  # combine flags
        (
            "phys_cnt",
            16 * (((epr * 8 + 127) // 128) * 128),
        ),  # 16-slot ring of epoch-tagged int64 received rows per local expert
    ]
    if epr <= cfg.ARRIVE_MAX_EPR:
        sizes += [
            ("headers", 4 * 2 * world * epr),  # every source's count an expert
            ("arrived", 4 * 2 * epr * slots),  # an arrival word a slot
        ]
    lay, off = {}, 0
    for name, n in sizes:
        lay[name] = off
        off += -(-n // _ALIGN) * _ALIGN
    return dict(lay, total=off, nvm=nvm)


def small_window_bytes(layout: Layout, cap: int) -> int:
    """Bytes of the small window at capacity ``cap`` (0: none)."""
    return small_window_layout(layout, cap)["total"] if cap else 0


def _auto_cap(layout: Layout, m_max: int, b16: bool, shared: bool) -> int:
    """The smallest capacity that holds the calls the small path takes."""
    top = small_top(layout, b16, shared, m_max)
    return next(c for c in cfg.CAPACITIES if top <= c)


def small_cap_rule(
    small: int | None,
    layout: Layout,
    *,
    m_max: int,
    b16: bool,
    shared: bool,
    act: str,
    swiglu_limit: float,
    arch: str,
    num_cu: int,
    uncached: bool,
) -> int:
    """The constructor's capacity (0: no small path). ``None``: what the layout's calls need (:func:`tuning.small_top`;
    ``b16``: bf16 return rows, ``shared``: with a shared expert) where the path is supported (gfx950 with 256 CUs, a
    layout of ``tuning.ACT``, uncached cco windows) with the layout's activation and, but for ``"situv2"``, a
    ``swiglu_limit``. A capacity: that, ``ValueError`` when unsupported or with an activation other than the layout's
    and ``"silu"``.
    """
    layout = base_layout(layout)
    ok = arch == "gfx950" and num_cu == 256 and layout in ACT and bool(uncached)
    if small is None:
        act_ok = act == ACT.get(layout) and (swiglu_limit > 0 or act == "situv2")
        return _auto_cap(layout, m_max, b16, shared) if ok and act_ok else 0
    small = int(small)
    if small == 0:
        return 0
    if small not in cfg.CAPACITIES:
        raise ValueError(f"small must be None, 0, 256, 512 or 1024, got {small}")
    if not ok:
        raise ValueError(
            f"small={small} needs gfx950 with 256 CUs, uncached cco windows and one of {', '.join(NAMES.values())}; "
            f"got {arch}, {num_cu} CUs, uncached={bool(uncached)}, {layout}: pass small=0"
        )
    if small > cfg.most_tokens(layout, shared):
        raise ValueError(
            f"small={small}: with {NAMES[layout]}'s shared expert the small path holds at most "
            f"{cfg.most_tokens(layout, shared)} tokens"
        )
    if act not in (ACT[layout], "silu"):
        raise ValueError(
            f"small={small}: the small path runs {NAMES[layout]} with act={ACT[layout]!r}, got act={act!r}: pass small=0"
        )
    return small


def small_window_cap(
    small: int | None, layout: Layout, m_max: int, b16: bool, shared: bool
) -> int:
    """The capacity to size the VMM for, at least :func:`small_cap_rule`'s (activation and hardware are not known
    here, nor perhaps ``layout.inter``)."""
    if small is not None:
        return int(small) if int(small) in cfg.CAPACITIES else 0
    known = (a for a in ACT if base_layout(layout._replace(inter=a.inter)) == a)
    return max((_auto_cap(a, m_max, b16, shared) for a in known), default=0)


def peer_ptrs(dc, at: int, world: int) -> list:
    """Address ``at`` of this rank's window memory at every rank, by rank (``dc``: a device communicator of the
    window's communicator)."""
    return [at + (p - dc.lsa_rank) * dc.per_rank_size for p in range(world)]


# --- the runtime -----------------------------------------------------------------------------


class SmallPath:
    """The small path of an op: the window, the rank-local protocol words, the dispatch table and a launcher per
    bucket.

    ``cap``: tokens a rank (one of ``small_config.CAPACITIES``).

    Shared expert (``op.shared_inter``): the launch also computes the rank's shared expert (MXFP8 or MXFP4 weights
    in ``w.shared``) and adds it to the routed sum. With MXFP8 weights its GEMM1 K split follows the dense GEMM's
    for the call's rows, so the bits are the dense path's. A rank whose rows' dense kernels the tiles do not
    reproduce, or whose token count is in ``small_config.DENSE_TOKENS``, can run the routed kernel (``dense_rows``,
    ``routed_only``) and add the dense shared expert itself.
    """

    def __init__(self, op, cap: int):
        self.op, self.cap, self.rank, self.device = op, int(cap), op.rank, op.device
        self.shape, self.base = op.shape, base_layout(op.shape)
        self.shared = bool(op.shared_inter)
        self.mem = self.win = None
        self._launchers: dict = {}
        self._buckets = cfg.buckets(self.cap)
        self.layout = small_window_layout(self.shape, self.cap)
        # what the op adds to a bucket's settings
        self._op_kw = dict(
            act=op.act,
            swiglu_limit=float(op.swiglu_limit or 0.0),
            swiglu_alpha=float(op.swiglu_alpha),
            situ_betas=op.situ_betas or (),
            bf16_rows=op.comb_rows == "bf16" or self.base not in cfg.FP8_ROWS,
            peer_off=tuple(
                (r, self.layout[r]) for r in _PEER_REGIONS if r in self.layout
            ),
        )
        # the second output's units (op.shared_hidden) by bucket
        self._side = {}
        if op.shared_hidden:
            self._side = {b: self._side_specs(b) for b in self._buckets}
        try:
            self._allocate()
        except Exception:
            self.close()
            raise

    def _side_specs(self, bucket: int) -> list:
        from .shared_bf16 import RingTile, SideSpec

        op, out = self.op, []
        kw = cfg.kernel_kwargs(self.shape, self.cap, bucket)
        for top, g1, g2, take in cfg.K3_SHARED[bucket]:
            tiles = (RingTile(*t) if t else None for t in (g1, g2))
            spec = SideSpec(int(op.shared_hidden), int(op._second.inter), *tiles)
            # units by index run on the workgroups that send no token
            free = kw["grid_mult"] * op.num_cu - 1 - min(top, kw["producers"])
            units = [spec.units(a, top) for a in (True, False) if spec.tile(a)]
            assert take or max(units) <= free
            op._second.fit(top, spec.g1, spec.g2)
            out.append((top, spec, take))
        return out

    def _allocate(self) -> None:
        import torch

        from mori.tensor_utils import from_gpu_ptr

        from ._vendor.small import table as K

        op, cap, dev = self.op, self.cap, self.device
        world, epr, hidden, inter, topk = self.shape
        lay = self.layout
        tiles = -(-lay["nvm"] // 64)
        self.mem = op.comm.alloc_mem(lay["total"])
        self.win = op.comm.register_window(self.mem.ptr, self.mem.size)
        base = self.mem.ptr
        from_gpu_ptr(base, (self.mem.size,), torch.uint8).zero_()

        # every source's token rows and scales
        n = world * cap
        self.rows = (
            from_gpu_ptr(base + lay["rows"], (n * hidden,), torch.uint8)
            .view(torch.float8_e4m3fn)
            .view(n, hidden)
        )
        self.scales = (
            from_gpu_ptr(base + lay["scales"], (n * hidden // 32,), torch.uint8)
            .view(torch.int32)
            .view(n, hidden // 128)
        )

        # rank-local protocol words
        def i32(n):
            return torch.zeros(n, dtype=torch.int32, device=dev)

        self.parity, self.expected = i32(1), i32(2)
        local = dict(
            LAUNCH_EPOCH=i32(K.EPOCH_WORD + 1),
            WORK_HEAD=i32(2 * 8 * 16),  # 16 words an XCD: claims, then position masks
            GROUP_DONE=i32(1),
            G2_CNT=i32(tiles),
            G2_READY=i32(tiles),
            SH_SYNC=i32((K.SH_SYNC_BYTES if self.shared else K.PLAN_REC_BYTES) // 4),
            FC_CNT=i32(1),
        )
        if self.shared:
            # x's quantized rows and scales, the activation and its scales (padded to whole m-tiles)
            pad = -(-cap // 128) * 128
            self.sh_x, self.sh_xs, act, act_scale = (
                torch.zeros(n, dtype=torch.uint8, device=dev)
                for n in (
                    cap * hidden,
                    cap * hidden // 32,
                    pad * inter,
                    pad * inter // 32,
                )
            )
            local.update(SH_ACT=act, SH_ACT_SCALE=act_scale)
        split = max(
            cfg.kernel_kwargs(self.shape, cap, b, ksplit=sh)["split_k"]
            for sh in range(1 + self.shared)
            for b in self._buckets
        )
        if split:
            local["G1_SK"] = torch.zeros(
                K.g1_sk_scratch_bytes(split), dtype=torch.uint8, device=dev
            )
        # T = 0 launches this row with invalid ids (the kernel reads row 0 first)
        self._idle = (
            torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, topk), dtype=torch.float32, device=dev),
            torch.full((1, topk), op.experts, dtype=torch.int32, device=dev),
        )
        # every rank's combine input and flags
        peers = peer_ptrs(op.dev_comm, base, world)
        for slot, region in (("G2_P2P_COMB_INP", "comb_inp"), ("FC_P2P_XDB", "xdb")):
            local[slot] = torch.tensor(
                [p + lay[region] for p in peers], dtype=torch.int64, device=dev
            )
        self.phys_cnt_stride = ((epr * 8 + 127) // 128) * 128
        self.p2p_phys_cnt = torch.tensor(
            [p + lay["phys_cnt"] for p in peers], dtype=torch.int64, device=dev
        )
        self.epoch_word = local["LAUNCH_EPOCH"][K.EPOCH_WORD :]
        self._local = local  # the table holds their addresses
        words = dict(
            RUNNING=base + lay["running"],
            COUNT_DONE=base + lay["count_done"],
            G2_AQ=op.tables.out.data_ptr(),
            G2_ASCALE=op.tables.out_scale.data_ptr(),
            G2_STIDS=base + lay["srcmap"],
            G2_SWEIGHTS=base + lay["wts"],
            FC_XDB=base + lay["xdb"],
            FC_INP=base + lay["comb_inp"],
            FC_XDB_OFF=self.rank * 8,
            TOK_DONE_OFF=lay["tok_done"] - lay["comb_inp"],
            CALL_RECORD=op.record[0] if op.record else 0,
            **{slot: t.data_ptr() for slot, t in local.items()},
        )
        table = [0] * K.TABLE_WORDS
        for slot, v in words.items():
            table[K.DispatchSlot[slot]] = v
        for p, v in zip(K.PEER_BASE_SLOTS, peers):
            table[p] = v
        self.table = torch.tensor(table, dtype=torch.int64, device=dev)
        torch.cuda.synchronize()
        op.comm.barrier()

    # --- per call ------------------------------------------------------------------------------

    def bucket(self, tokens: int) -> int:
        """The token bucket of a call of ``tokens`` on this rank (0 tokens: 1's)."""
        return cfg.nearest_bucket(max(int(tokens), 1), self._buckets)

    def kwargs(self, bucket: int, ksplit: int = 0, fp4: bool = False) -> dict:
        """The settings of a bucket's kernel; ``ksplit`` 0: the routed one."""
        kw = cfg.kernel_kwargs(self.shape, self.cap, bucket, ksplit=ksplit, fp4=fp4)
        return dict(kw, **self._op_kw)

    def side_row(self, tokens: int) -> tuple | None:
        """The second output's part in a launch for ``tokens`` rows: (tokens up to, SideSpec, its ``side_take``); a
        SideSpec without a GEMM1 needs that in a launch of its own before. None: the op has no second output.
        """
        if not self._side:
            return None
        return next(r for r in self._side[self.bucket(tokens)] if tokens <= r[0])

    def _launcher(self, bucket: int, ksplit: int = 0, fp4: bool = False, side=None):
        key = (bucket, ksplit, fp4, side)
        if key not in self._launchers:
            from ._vendor.small.kernel import compile_small_kernel

            kw = self.kwargs(bucket, ksplit, fp4)
            if self.shared and not ksplit:
                kw["sh_rec"] = True
            if side:
                kw.update(side=side[1], side_take=side[2])
            if self.op.record is not None:
                kw["record"] = self.op.record[1:]
            self._launchers[key] = compile_small_kernel(**kw)
        return self._launchers[key]

    def _dense_ksplit(self, tokens: int) -> int | None:
        """The K split that gives ``tokens`` rows the dense shared expert's bits (0: none does; None: no AITER)."""
        from .shared_small import shared_split

        _, _, hidden, inter, _ = self.shape
        return shared_split(max(int(tokens), 1), hidden, inter, SHARED_MX[self.base][0])

    def ksplit(self, tokens: int, fp4: bool = False) -> int:
        """The shared expert's GEMM1 K split for ``tokens`` rows (0: no shared expert)."""
        if not self.shared:
            return 0
        return 1 if fp4 else self._dense_ksplit(tokens) or 1

    def same_bits(self, tokens: int, fp4: bool = False) -> bool:
        """Whether the fused shared expert gives ``tokens`` rows the dense path's bits (without AITER: unknown, true)."""
        return fp4 or self._dense_ksplit(tokens) != 0

    def dense_rows(self, tokens: int, fp4: bool = False) -> bool:
        """Whether a rank with ``tokens`` rows runs the routed kernel and adds the dense shared expert where given: for
        its bits, or it is faster (``DENSE_TOKENS``; MXFP4 weights: never)."""
        if not (self.shared and tokens) or fp4:
            return False
        return tokens <= cfg.DENSE_TOKENS[self.base] or not self.same_bits(tokens)

    def warm_tokens(
        self, hint: int, routed_only: bool = False, fp4: bool = False
    ) -> list:
        """One token count per kernel that a call of at most ``hint`` tokens can launch; ``routed_only``: that a
        ``dense_rows`` call can."""
        first = {}
        for t in range(1, hint + 1):
            if not routed_only:
                key = self.bucket(t), self.ksplit(t, fp4), self.side_row(t)
                first.setdefault(key, t)
            elif self.dense_rows(t, fp4):
                first.setdefault(self.bucket(t), t)
        return sorted(first.values())

    def __call__(
        self,
        x,
        topk_weights,
        topk_ids,
        tokens: int,
        w,
        out_ptr: int,
        stream,
        *,
        routed_only: bool = False,
        side=None,
        layer_id: int = 0,
    ) -> None:
        """One launch: this rank's ``tokens`` rows of ``x`` / ``topk_ids`` / ``topk_weights`` (checked by the op),
        weights ``w`` (MegaMoeWeights), the bf16 rows to ``out_ptr`` ([tokens, hidden]). ``routed_only``: without
        the shared expert of a shared-expert op. ``side``: the second output's (x, W1, activation rows, W2, output,
        partial sums) tensors, computed by this launch (:meth:`side_row`)."""
        import flydsl.expr as fx

        from ._vendor.tensor_shim import _run_compiled

        if tokens == 0:
            x, topk_weights, topk_ids = self._idle
        fp4 = self.shared and w.shared.fmt == "mxfp4"
        ks = 0 if routed_only else self.ksplit(tokens, fp4)
        launch = self._launcher(
            self.bucket(tokens),
            ks,
            bool(ks) and fp4,
            None if side is None else self.side_row(tokens),
        )
        tables = self.op.tables
        ptrs = (x, topk_ids, topk_weights, self.parity, self.expected)
        more = ()
        if ks:
            more = (self.sh_x, self.sh_xs, *w.shared[:4])
        elif side is not None:
            more = side
        i64 = [fx.Int64(t.data_ptr()) for t in (*more, w.w2, w.w2_scale)]
        _run_compiled(
            launch,
            tables.out,
            self.rows,
            w.w1,
            self.scales,
            w.w1_scale,
            tables.out_scale,
            fx.Int64(self.table.data_ptr()),
            fx.Int32(tokens),
            *(fx.Int64(t.data_ptr()) for t in ptrs),
            fx.Int32(self.rank | (layer_id << 8 if self.op.record else 0)),
            *i64,
            fx.Int64(out_ptr),
            fx.Stream(stream.cuda_stream),
        )

    def close(self) -> None:
        """Release the window. Idempotent; synchronise first if a call may still be in flight."""
        self._launchers.clear()
        for h in (self.win, self.mem):
            if h is not None:
                h.close()
        self.win = self.mem = None


__all__ = [
    "SmallPath",
    "peer_ptrs",
    "small_cap_rule",
    "small_window_bytes",
    "small_window_cap",
    "small_window_layout",
]
