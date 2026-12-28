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
"""The layer shapes with a tuning of their own, and which build of the big-path kernel a call runs: one :class:`Tuning` record
a layout and return-row format, and :class:`Builds`, the choice by the call's token counts. Whether a call merges its
return rows depends on ``max_tokens`` only, so it is the same on every rank; the rest of a build is the rank's own.

Token counts are a rank's; spans are inclusive.
"""

from __future__ import annotations

from typing import NamedTuple

# --- the shapes -------------------------------------------------------------------------------------


class Layout(NamedTuple):
    """One layer shape on one node."""

    world: int  # ranks
    epr: int  # experts a rank
    hidden: int
    inter: int
    topk: int


MINIMAX_M3_EP8 = Layout(8, 16, 6144, 3072, 4)
MINIMAX_M3_EP4 = Layout(4, 32, 6144, 3072, 4)
MINIMAX_M3_EP4_E34 = Layout(4, 34, 6144, 3072, 4)
MINIMAX_M3_EP4_E36 = Layout(4, 36, 6144, 3072, 4)
MINIMAX_M3_EP4_E40 = Layout(4, 40, 6144, 3072, 4)
MINIMAX_M3_EP8_E18 = Layout(8, 18, 6144, 3072, 4)
MINIMAX_M3_EP8_E20 = Layout(8, 20, 6144, 3072, 4)
V4_PRO_EP8 = Layout(8, 48, 7168, 3072, 6)
V4_PRO_EP4 = Layout(4, 96, 7168, 3072, 6)
V41_FLASH_EP8 = Layout(8, 48, 5120, 2304, 6)
V41_FLASH_EP8_E52 = Layout(8, 52, 5120, 2304, 6)
V41_FLASH_EP4 = Layout(4, 96, 5120, 2304, 6)
KIMI_K3_EP8 = Layout(8, 112, 3584, 3072, 16)
# the node layers of the 2-node op (``internode``): 8 ranks on half of the model's experts
MINIMAX_M3_NODE = Layout(8, 8, 6144, 3072, 4)
V4_PRO_NODE = Layout(8, 24, 7168, 3072, 6)
V41_FLASH_NODE = Layout(8, 24, 5120, 2304, 6)
KIMI_K3_NODE = Layout(8, 56, 3584, 3072, 16)

NAMES = {
    MINIMAX_M3_EP8: "MiniMax M3 EP8",
    MINIMAX_M3_EP4: "MiniMax M3 EP4",
    MINIMAX_M3_EP4_E34: "MiniMax M3 EP4 (8 redundant)",
    MINIMAX_M3_EP4_E36: "MiniMax M3 EP4 (16 redundant)",
    MINIMAX_M3_EP4_E40: "MiniMax M3 EP4 (32 redundant)",
    MINIMAX_M3_EP8_E18: "MiniMax M3 EP8 (16 redundant)",
    MINIMAX_M3_EP8_E20: "MiniMax M3 EP8 (32 redundant)",
    V4_PRO_EP8: "DeepSeek V4 Pro EP8",
    V4_PRO_EP4: "DeepSeek V4 Pro EP4",
    V41_FLASH_EP8: "DeepSeek V4.1 Flash EP8",
    V41_FLASH_EP8_E52: "DeepSeek V4.1 Flash EP8 (32 redundant)",
    V41_FLASH_EP4: "DeepSeek V4.1 Flash EP4",
    KIMI_K3_EP8: "Kimi K3 EP8",
}

#: GEMM1's activation of each layout's model
ACT = {
    MINIMAX_M3_EP8: "swigluoai",
    MINIMAX_M3_EP4: "swigluoai",
    MINIMAX_M3_EP4_E34: "swigluoai",
    MINIMAX_M3_EP4_E36: "swigluoai",
    MINIMAX_M3_EP4_E40: "swigluoai",
    MINIMAX_M3_EP8_E18: "swigluoai",
    MINIMAX_M3_EP8_E20: "swigluoai",
    V4_PRO_EP8: "silu",
    V4_PRO_EP4: "silu",
    V41_FLASH_EP8: "silu",
    V41_FLASH_EP8_E52: "silu",
    V41_FLASH_EP4: "silu",
    KIMI_K3_EP8: "situv2",
}

#: the fused MXFP8 shared expert's formats: (rows and columns a weight scale covers, group of the x and activation quants)
SHARED_MX = {
    MINIMAX_M3_EP8: ("1x32", 32),
    MINIMAX_M3_EP4: ("1x32", 32),
    MINIMAX_M3_EP4_E34: ("1x32", 32),
    MINIMAX_M3_EP4_E36: ("1x32", 32),
    MINIMAX_M3_EP4_E40: ("1x32", 32),
    MINIMAX_M3_EP8_E18: ("1x32", 32),
    MINIMAX_M3_EP8_E20: ("1x32", 32),
    V4_PRO_EP8: ("128x128", 128),
    V4_PRO_EP4: ("128x128", 128),
    V41_FLASH_EP8: ("32x32", 32),
    V41_FLASH_EP8_E52: ("32x32", 32),
    V41_FLASH_EP4: ("32x32", 32),
}
#: a BF16 shared expert on the full hidden states, a second output: (shared_hidden, shared_inter)
SHARED_BF16 = {KIMI_K3_EP8: (7168, 6144)}

# --- the big path's settings ------------------------------------------------------------------------


#: no upper limit (more than any call's tokens)
ANY = 1 << 30
#: rows of one dispatch put past the head chunks; calls of at most this many tokens take the ``short_runs`` build
CHUNK_ROWS = 256
#: calls of at least these many tokens spread a hot expert's tiles over the source ranks (128 x 512 GEMM2 items): with up
#: to 64 experts a rank, with more
SPREAD_FROM = (1024, 2048)
#: GEMM2 items of 128 x 512 by default from this ``inter`` (12 k-steps)
WIDE_FROM_INTER = 3072
#: an instance of up to this ``m_max`` runs every call on the small path, where it has one
SMALL_ONLY = 512
#: merged return rows: deferred rows a token's final row takes at most
MERGE_ROWS = 2


class Early(NamedTuple):
    """In calls of ``lo`` to ``hi`` tokens the last ``workgroups`` (of 256) leave GEMM1 for GEMM2 once ``sixteenths`` of
    its tiles are claimed, so the first return rows leave while GEMM1 runs."""

    lo: int
    hi: int
    workgroups: int
    sixteenths: int


class Merge(NamedTuple):
    """Merged return rows from ``lo`` tokens: a token's rows to one other rank leave as fewer rows (its final row adds the
    rows below it). With fp8 rows the merge costs GEMM2 time that even calls do not win back, so each rank decides on the
    device: it merges if its busiest link carries ``share`` / 64 of the rows it passes (even calls: 25 with topk 6 and 27
    with topk 4 on 4 ranks, 16 on 8), or if it passes as many rows as in an even call of ``all_from`` tokens (0: never).
    """

    lo: int
    share: int = 0
    all_from: int = 0
    #: a rank that merges nothing claims GEMM2's tickets at the tile's prologue, as without merging
    prologue_claims: bool = False


class Tuning(NamedTuple):
    """The big path's choices for one layout and return-row format. The defaults serve every other shape."""

    #: the most tokens of a call the small path takes on an instance of more than SMALL_ONLY: routed experts alone, and
    #: with a shared expert
    small_to: int = SMALL_ONLY
    small_to_shared: int = SMALL_ONLY
    #: 128-row GEMM1 tiles from these many tokens, 64-row ones below
    tile128_from: int = 1025
    #: calls of up to 256 tokens build the receive layout in one workgroup
    one_wg_layout: bool = True
    #: token spans with 128 x 512 GEMM2 items (None: every call from WIDE_FROM_INTER on, else none)
    wide: tuple | None = None
    #: GEMM2 claims its tickets late, in the tile's tail, in calls of these tokens (128 x 512 items)
    late_claims: tuple = (1, 0)
    #: spans in which every GEMM2 item claims its next ticket in its epilogue, not under its first loads
    epilogue_claims: tuple = ()
    early: tuple[Early, ...] = ()
    #: the return over both SDMA engines of a peer link from these many tokens (else over one)
    both_engines_from: int = ANY
    merge: Merge | None = None
    #: spans in which a workgroup publishes its 128-row GEMM1 tiles at once, not one tile late
    publish: tuple = ()
    #: the same for 64-row tiles: calls of 257 to these many tokens
    publish64_to: int = 0
    #: (lo, hi, short, mid): rows an expert's last 128-row tile runs, where many experts get 65 to 96 rows past a
    #: multiple of 128 (elsewhere 32, 64, or all 128)
    tails: tuple = ()
    #: spans in which an expert's last tile of at most 16 rows runs in the tile before it: many experts get a few rows
    #: more than a multiple of 128
    folds: tuple = ()
    #: an expert's only GEMM1 m-tile runs on one XCD (its rows are read once there) in calls of up to these many tokens
    one_xcd_to: int = 0
    #: the combine sums a token once its rows have landed, not after all of them (needs topk >= 4; None: with fp8 rows)
    early_combine: bool | None = None
    #: the combine that loads a workgroup's rows first, in calls of up to these many tokens
    loads_first_to: int = 0


_FP8 = {
    MINIMAX_M3_EP8: Tuning(
        small_to=496,
        small_to_shared=640,
        tile128_from=705,
        late_claims=(8, 1151),
        merge=Merge(1152, share=22, prologue_claims=True),
        publish=((465, 1408),),
        publish64_to=480,
    ),
    MINIMAX_M3_EP4: Tuning(
        small_to=368,
        small_to_shared=464,
        tile128_from=417,
        late_claims=(257, 1024),
        early=(Early(1057, 3583, 128, 10), Early(3584, ANY, 128, 8)),
        merge=Merge(1025, share=30),
        publish=((257, ANY),),
        publish64_to=416,
        tails=((577, 800, 64, 96), (1560, 1830, 64, 96)),
        folds=((945, 1056),),
        one_xcd_to=896,
    ),
    V4_PRO_EP8: Tuning(
        small_to=448,
        tile128_from=433,
        late_claims=(257, 1280),
        publish64_to=384,
        tails=((513, 800, 64, 96),),
        folds=((929, 1280), (1905, 2303), (2945, 3200)),
        one_xcd_to=896,
    ),
    V4_PRO_EP4: Tuning(
        small_to=384,
        tile128_from=832,
        one_wg_layout=False,
        early=(
            Early(1408, 1823, 128, 10),
            Early(1824, 2495, 128, 8),
            Early(2496, 3583, 160, 12),
            Early(3584, ANY, 128, 8),
        ),
        merge=Merge(1025, share=36),
        publish=((1408, ANY),),
        tails=((1040, 1620, 32, 96), (3072, 3584, 32, 96)),
        folds=((1824, 2624), (3713, 4672), (5889, 6656)),
        one_xcd_to=2048,
        loads_first_to=4096,
    ),
    V41_FLASH_EP8: Tuning(
        small_to_shared=768,
        tile128_from=512,
        one_wg_layout=False,
        wide=((0, ANY),),
        late_claims=(0, 2048),
        merge=Merge(2049, share=18),
        publish=((257, 1184),),
        tails=((570, 740, 64, 96),),
        folds=((897, 1248), (1889, 2304), (2945, 3328), (3969, 4352)),
        one_xcd_to=896,
        loads_first_to=8192,
    ),
    V41_FLASH_EP4: Tuning(
        small_to=384,
        tile128_from=832,
        one_wg_layout=False,
        wide=((0, 1024), (2048, ANY)),
        early=(
            Early(1024, 2624, 128, 8),
            Early(2625, 3327, 128, 10),
            Early(3328, 3839, 128, 8),
        ),
        both_engines_from=8192,
        merge=Merge(1025, share=28, all_from=11500),
        publish=((1025, ANY),),
        tails=((1040, 1664, 64, 96), (3136, 3520, 64, 96)),
        folds=((2081, 2624), (3905, 4672)),
        one_xcd_to=2304,
        loads_first_to=8192,
    ),
    KIMI_K3_EP8: Tuning(
        small_to=464,
        small_to_shared=400,
        tile128_from=379,
        one_wg_layout=False,
        late_claims=(0, 512),
        merge=Merge(513, share=18),
        tails=((480, 767, 32, 96),),
        folds=((896, 1024),),
        one_xcd_to=1024,
    ),
}

_BF16 = {
    MINIMAX_M3_EP8: Tuning(
        small_to=640,
        small_to_shared=768,
        tile128_from=257,
        late_claims=(8, 639),
        early=(Early(2560, 3583, 96, 8), Early(3584, ANY, 128, 8)),
        merge=Merge(640),
        publish=((465, 1408), (3584, ANY)),
        tails=((257, 352, 64, 96),),
        folds=((961, 1072),),
        early_combine=True,
    ),
    MINIMAX_M3_EP4: Tuning(
        small_to=496,
        small_to_shared=560,
        tile128_from=417,
        late_claims=(257, 512),
        early=(Early(1184, 5119, 128, 8),),
        both_engines_from=4096,
        merge=Merge(513),
        publish=((257, 512), (928, ANY)),
        publish64_to=416,
        tails=((513, 720, 64, 96),),
        folds=((945, 1183),),
        one_xcd_to=896,
        early_combine=True,
    ),
    V4_PRO_EP8: Tuning(
        small_to_shared=560,
        tile128_from=433,
        late_claims=(257, 512),
        early=(Early(4096, ANY, 128, 8),),
        merge=Merge(704),
        publish=((4096, ANY),),
        publish64_to=384,
        folds=((929, 1280), (1889, 2303), (2945, 3264)),
        one_xcd_to=896,
        early_combine=True,
    ),
    V4_PRO_EP4: Tuning(
        small_to=432,
        small_to_shared=544,
        tile128_from=832,
        one_wg_layout=False,
        early=(Early(1600, 3712, 128, 8), Early(3713, ANY, 160, 10)),
        merge=Merge(513),
        publish=((832, ANY),),
        folds=((1729, 2559),),
        one_xcd_to=2048,
        early_combine=True,
    ),
    V41_FLASH_EP8: Tuning(
        small_to=624,
        small_to_shared=752,
        tile128_from=512,
        one_wg_layout=False,
        wide=((0, 8192),),
        late_claims=(0, 512),
        early=(Early(3584, 6143, 128, 8),),
        merge=Merge(513),
        publish=((513, 1248), (3584, ANY)),
        folds=((897, 1248), (1953, 2239), (3009, 3263)),
        one_xcd_to=896,
        early_combine=True,
    ),
    V41_FLASH_EP4: Tuning(
        small_to=496,
        small_to_shared=560,
        tile128_from=832,
        one_wg_layout=False,
        wide=((0, ANY),),
        early=(Early(1280, 1663, 128, 10), Early(1664, 3583, 128, 8)),
        both_engines_from=4096,
        merge=Merge(513),
        publish=((832, ANY),),
        folds=((1793, 1951), (2145, 2495), (4033, 4480)),
        one_xcd_to=2304,
        early_combine=True,
    ),
    KIMI_K3_EP8: Tuning(
        small_to_shared=400,
        tile128_from=379,
        one_wg_layout=False,
        late_claims=(0, 256),
        early=(Early(512, 1023, 144, 13), Early(1024, 4096, 144, 11)),
        merge=Merge(513),
        tails=((480, 767, 32, 96),),
        folds=((896, 1024),),
        one_xcd_to=1024,
    ),
    MINIMAX_M3_NODE: Tuning(
        epilogue_claims=((1024, 3072),),
        early=(Early(4096, ANY, 128, 8),),
        publish=((1025, 2303),),
    ),
    V4_PRO_NODE: Tuning(
        epilogue_claims=((513, 3072),),
        early=(Early(2048, 4096, 96, 8), Early(4097, ANY, 128, 8)),
        publish=((1025, 1791),),
    ),
    V41_FLASH_NODE: Tuning(
        one_wg_layout=False,
        wide=((0, 8192),),
        epilogue_claims=((384, 3072),),
        early=(Early(3072, ANY, 128, 8),),
        publish=((1024, 1791),),
    ),
    KIMI_K3_NODE: Tuning(
        epilogue_claims=((1024, 3072),),
        early=(Early(2048, 4096, 96, 8), Early(4097, ANY, 128, 8)),
    ),
}


_FP8[V41_FLASH_EP8_E52] = _FP8[V41_FLASH_EP8]
_BF16[V41_FLASH_EP8_E52] = _BF16[V41_FLASH_EP8]
for _lay in (MINIMAX_M3_EP4_E34, MINIMAX_M3_EP4_E36, MINIMAX_M3_EP4_E40):
    _FP8[_lay] = _FP8[MINIMAX_M3_EP4]
    _BF16[_lay] = _BF16[MINIMAX_M3_EP4]
for _lay in (MINIMAX_M3_EP8_E18, MINIMAX_M3_EP8_E20):
    _FP8[_lay] = _FP8[MINIMAX_M3_EP8]
    _BF16[_lay] = _BF16[MINIMAX_M3_EP8]


def tuning(layout: Layout, b16: bool) -> Tuning:
    """The layout's record for bf16 (``b16``) or fp8 return rows."""
    return (_BF16 if b16 else _FP8).get(layout, Tuning())


def small_top(layout: Layout, b16: bool, shared: bool, m_max: int) -> int:
    """The most tokens of a call that the small path takes, where the instance has one."""
    if m_max <= SMALL_ONLY:
        return m_max
    t = tuning(layout, b16)
    return min(m_max, t.small_to_shared if shared else t.small_to)


class Build(NamedTuple):
    """What tells the big-path kernels of an instance apart."""

    tile_m: int  # rows of an m-tile: an expert's rows are padded to whole ones
    short_runs: bool  # runs of early chunks only: no counting sort in the prepare, GEMM1 tiles published at once
    one_wg_layout: bool
    act_combine: bool  # the combine of the blocks that own a token (fewer than blocks)
    loads_first: bool  # the loads-first combine, where it is not every call's
    stream_weights: bool  # W1 / W2 loads non-temporal: each is read once
    narrow: bool  # GEMM1 tiles of 256 columns, not 512
    tail_rows: tuple  # (short, mid) rows of an expert's last tile
    fold: bool
    publish: bool
    one_xcd: bool
    spread: bool
    early: tuple  # (workgroups, sixteenths of GEMM1 they run first)
    wide: bool  # 128 x 512 GEMM2 items, not 256 x 256
    pad_skip: bool  # GEMM2 skips the MFMAs of waves behind an expert's last m-tile
    late_claims: bool
    epilogue_claims: bool
    both_engines: bool
    merge: int  # deferred rows a final return row takes


def _within(tokens: int, spans) -> bool:
    return any(lo <= tokens <= hi for lo, hi in spans)


class Builds:
    """The builds of one instance: :meth:`of` a call, and :meth:`warm_calls` that reach each of them.

    ``m_max`` / ``max_tok``: the most tokens of a call / of one pass. ``fits64``: the capacity's 64-row tile table fits the
    scheduler; ``fits_narrow``: 256-column tiles do. ``merge_to``: the most tokens a merging pass may have. ``shared``: with
    a shared expert on the big path, whose tiles fill GEMM2's tail. ``uncached``: the cco windows are.
    """

    def __init__(self, layout: Layout, b16: bool, *, m_max: int, max_tok: int, num_cu: int, comb_blocks: int,
                 fits64: bool, fits_narrow: bool, merge_to: int, uncached: bool, shared: bool):  # fmt: skip
        t = self.tuning = tuning(layout, b16)
        self.layout, self.m_max, self.max_tok = layout, m_max, max_tok
        self.num_cu, self.comb_blocks, self.merge_to = num_cu, comb_blocks, merge_to
        self.tile128_from = t.tile128_from if fits64 else 0
        self.fits_narrow = fits_narrow
        self.merge = t.merge if uncached else None
        self.late_claims = (1, 0) if shared else t.late_claims
        #: whether a full pass fits the loads-first combine: then every call takes it
        self.all_loads_first = self._fits_loads_first(max_tok)
        self.loads_first_to = 0 if self.all_loads_first else t.loads_first_to
        self.wide = t.wide
        if t.wide is None:
            self.wide = ((0, ANY),) if layout.inter >= WIDE_FROM_INTER else ()
        # without a span of its own: 96 of 256 workgroups start GEMM2 at once from these many tokens (None: never)
        self.early_from = (
            2048 if layout.world == 4 else 4096 if layout.world == 8 and b16 else None
        )

    def _fits_loads_first(self, tokens: int) -> bool:
        """Whether a combine block's return slots fit its registers."""
        return -(-tokens // self.comb_blocks) * self.layout.topk <= 128

    def tile_m(self, tokens: int) -> int:
        return 128 if tokens >= self.tile128_from else 64

    def merges(self, max_tokens: int | None) -> bool:
        """Whether a call merges its return rows (``None``: one that does not say how many tokens the ranks have)."""
        mt = min(self.m_max, self.max_tok) if max_tokens is None else max_tokens
        return self.merge is not None and self.merge.lo <= mt <= self.merge_to

    def of(self, tokens: int, max_tokens: int | None = None) -> Build:
        """The build of a rank with ``tokens`` in a call of ``max_tokens``. A rank with less than 3/4 of the largest count
        takes the build of that many: its experts get rows from every rank."""
        load = tokens if max_tokens is None else max(tokens, max_tokens * 12 // 16)
        if self.merges(max_tokens):
            b = self._of(max(load, self.merge.lo), max_tokens)
            return b._replace(
                late_claims=False, epilogue_claims=False, merge=MERGE_ROWS
            )
        return self._of(load, max_tokens)

    def _of(self, tokens: int, max_tokens: int | None) -> Build:
        t, lay, m = self.tuning, self.layout, self.tile_m(tokens)
        short = tokens <= CHUNK_ROWS
        wide = _within(tokens, self.wide)
        narrow = self.fits_narrow and tokens <= 2
        act = tokens < self.comb_blocks
        late = wide and _within(tokens, (self.late_claims,))
        tails = (32, 64) if m == 128 else (32, 0) if tokens <= 2 else (0, 0)
        if m == 128:
            tails = next(
                ((s, d) for lo, hi, s, d in t.tails if lo <= tokens <= hi), tails
            )
        # an expert's rows average at most 27/32 of a tile: its weights are read once
        rows = tokens * lay.topk * lay.world
        once = 32 * rows <= 27 * m * lay.epr * lay.world
        return Build(
            tile_m=m,
            short_runs=short,
            one_wg_layout=short and t.one_wg_layout,
            act_combine=act,
            loads_first=not act
            and tokens <= self.loads_first_to
            and self._fits_loads_first(tokens),
            stream_weights=4 <= tokens and (tokens <= 128 or once),
            narrow=narrow,
            tail_rows=tails,
            fold=not short and m == 128 and _within(tokens, t.folds),
            publish=not short
            and (_within(tokens, t.publish) if m == 128 else tokens <= t.publish64_to),
            one_xcd=not short and tokens <= t.one_xcd_to,
            spread=tokens >= SPREAD_FROM[lay.epr > 64] and m == 128 and wide,
            early=self._early(tokens, max_tokens, m == 128 and not short),
            wide=wide,
            # a full tile runs slower with it
            pad_skip=not wide and tokens <= 2048,
            late_claims=late,
            epilogue_claims=not late and _within(tokens, t.epilogue_claims),
            both_engines=tokens >= t.both_engines_from,
            merge=0,
        )

    def _early(self, tokens: int, max_tokens: int | None, spans_ok: bool) -> tuple:
        """(workgroups, sixteenths) of :class:`Early`, by the call's largest token count where the layout has spans."""
        lo = self.early_from
        largest = max(tokens, max_tokens or 0) if self.tuning.early else tokens
        span = next((s for s in self.tuning.early if s.lo <= largest <= s.hi), None)
        # on 4 ranks a rank with fewer tokens has less GEMM1 work: the rule without spans
        if span and not (self.layout.world == 4 and tokens < largest and largest >= lo):
            if spans_ok:
                return span.workgroups * self.num_cu // 256, span.sixteenths
            largest = tokens
        on = lo is not None and largest >= lo
        return (96 * self.num_cu // 256 if on else 0), 0

    def warm_calls(self, lo: int, phase=None) -> list[tuple[int, int | None]]:
        """One ``(tokens, max_tokens)`` for each build a call whose ``max_tokens`` is at least ``lo`` can reach.
        ``phase``: ``(f, steps)``, a part of the kernel that depends on ``max_tokens`` too, ``f(max_tokens)``, and the
        token counts where it changes."""
        top = min(self.m_max, self.max_tok)
        # max_tokens matters through these thresholds only
        steps = {t for s in self.tuning.early for t in (s.lo, s.hi + 1)}
        if self.tuning.early and self.early_from:
            steps.add(self.early_from)
        if self.merge:
            steps |= {self.merge.lo, self.merge_to + 1}
        if phase:
            steps |= set(phase[1])
        first: dict[tuple, tuple[int, int | None]] = {}
        for tokens in range(1, top + 1):
            least = max(tokens, lo)
            mts = {s for s in steps | {least, tokens + 1} if least <= s <= top}
            for mt in (*sorted(mts), None):
                part = phase and phase[0](self.m_max if mt is None else mt)
                first.setdefault((self.of(tokens, mt), part), (tokens, mt))
        return list(first.values())
