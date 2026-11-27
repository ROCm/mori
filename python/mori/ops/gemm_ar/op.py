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
"""Host op-layer for the fused GEMM + all-reduce. See ``README.md``."""

from __future__ import annotations

from typing import NamedTuple

import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.tensor_utils import from_gpu_ptr

from ._gemm_a16w16_8wave import BLOCK_K as BF16_BLOCK_K
from .kernels_fused import BLOCK_K, compile_fused_gemm_scatter
from .kernels_fused_bf16 import compile_fused_gemm_scatter_bf16
from .kernels_sdma import build_sdma_phases
from .layout import GATHER_TRANSPORTS, WIRE_DTYPES, ArConfig

# A destination's row band is BLOCK_M rows, so M has to divide into whole bands
# per destination. Both are also the tile the kernel is compiled for: 128x256 is
# what the block-scale path needs, because its per-K-block promotion doubles the
# accumulator VGPRs and 256x256 would spill.
DEFAULT_BLOCK_M = 128
DEFAULT_BLOCK_N = 256

# The tile granules the kernel is written for. Its mainloop builds N_TILES_A =
# BLOCK_M/64 and N_TILES_B = BLOCK_N/128 MFMA accumulators and the LDS staging
# halves each dimension, so a tile that is not a whole multiple of these does
# not describe a real schedule -- the kernel asserts it (`_gemm_a8w8_8wave.py`,
# the `BLOCK_M >= 128 and ... % 128 == 0` assert). These are the same numbers as
# DEFAULT_BLOCK_M/N, but for a different reason: those are the measured best
# tile, these are the only shapes that exist at all.
TILE_M_GRANULE = 128
TILE_N_GRANULE = 256

# The block-scale group, on both operands: A is 1x128, B is 128x128.
SCALE_BLOCK_K = 128

# The ue8m0 group, on both operands: A is 1x32, B is 32x32. DeepSeek-V4.1-Flash
# quantises this way (`weight_block_size [32, 32]`, `scale_fmt "ue8m0"`).
MXFP8_BLOCK = 32

#: What the GEMM's operands are quantised as.
#:
#: ``"blockscale"``  A 1x128 fp32 scales, B 128x128. DeepSeek-V4-Pro.
#: ``"mxfp8"``       32-wide ue8m0 on both, fed to the scaled MFMA as
#:                   instruction operands. DeepSeek-V4.1-Flash.
#: ``"mxfp8_raw"``   the same numbers, in the quantiser's own row-major bytes,
#:                   which the kernel stages through LDS. Needs no host
#:                   shuffle; faster cold and at large M, can be a few percent
#:                   slower hot at small M or short K.
#: ``"bf16"``        not quantised: BF16 A and a row-major (not preshuffled)
#:                   BF16 B, no scales. For layers the checkpoint keeps in BF16,
#:                   e.g. Kimi-K3's attention o_proj (kernels_fused_bf16.py).
#:
#: They differ in more than a group size: the mxfp8 forms need BLOCK_M=256 (see
#: MXFP8_BLOCK_M); ``"mxfp8"`` takes its A scale through ``preshuffle_a_scale``
#: as int32 and ``"mxfp8_raw"`` takes uint8, where blockscale takes fp32. All
#: are checked, not assumed.
MXFP8_QUANTS = ("mxfp8", "mxfp8_raw")
BF16_QUANT = "bf16"
QUANTS = ("blockscale",) + MXFP8_QUANTS + (BF16_QUANT,)


#: mxfp8's BLOCK_M is not a preference. The kernel packs a lane's four M tiles
#: into one dword and picks the byte with the MFMA's ``opsel``, and there are
#: four tiles only when ``BLOCK_M // 64 == 4``. ``"mxfp8_raw"`` has no packing,
#: but 256 is the only tile it has been measured and tested at, so it is held
#: to the same one. blockscale has no such rule --
#: its 128 is the measured tile (256x256 spills the doubled accumulator VGPRs),
#: so other granule-legal tiles stay expressible there.
MXFP8_BLOCK_M = 256


#: The BF16 mainloop has no second accumulator, so the template's 256x256 fits;
#: 128 is also built (it doubles the grid at small M).
BF16_BLOCK_MS = (128, 256)


def _default_block_m(quant: str) -> int:
    if quant == BF16_QUANT:
        return 256
    return MXFP8_BLOCK_M if quant in MXFP8_QUANTS else DEFAULT_BLOCK_M


def _quant_tile_constraint(quant: str, block_m: int) -> str | None:
    """Why this BLOCK_M cannot serve this quantisation, or None."""
    if quant in MXFP8_QUANTS and block_m != MXFP8_BLOCK_M:
        return (
            f"quant={quant!r} requires block_m={MXFP8_BLOCK_M}, got {block_m}: "
            f"the packed A scale puts a lane's four M tiles in one dword, which "
            f"is four tiles only at BLOCK_M//64 == 4"
        )
    if quant == BF16_QUANT and block_m not in BF16_BLOCK_MS:
        return f"quant='bf16' requires block_m in {BF16_BLOCK_MS}, got {block_m}"
    return None


# Chunks are how many separate pushes a destination receives, and so how early
# the first bytes leave. More is better until the pieces get small enough that
# the SDMA per-packet cost shows; 8 is the measured knee.
MAX_CHUNKS = 8

# The mainloop prefetches K block 1 and then runs tail steps K_ITERS-2 and
# K_ITERS-1, so a single-K-block pipeline does not exist: K_ITERS must be >= 2.
# K=128 otherwise passes the divisibility check and returns finite garbage
# (relL2 1.41 against 2.4e-3 at K=256).
MIN_K = 2 * BLOCK_K


# Distinct M values one instance can serve, when not given explicitly.
#
# Each needs its own counter set (ArConfig.counter_shape_slots), and the default
# is *every* M the window can legally take: a padded M is a multiple of
# world_size*block_m and at most m_max, so there are m_max/(world_size*block_m)
# of them and a legal call can never exhaust the table.
#
# It is sized that way because running out was not graceful. A server's M
# changes with the batch -- 4096, 5120, 6144, 7168, ... at this shape -- so a
# fixed 8 ran out within seconds of real traffic, and SGLang turns any exception
# from this path into a permanent fallback, so the whole optimisation switched
# itself off. A counter set is world_size*MAX_CHUNKS*4 bytes, 256 B at tp8, so
# 16 of them cost 4 KiB of a 700 MiB window; rationing them bought nothing.
def default_max_shapes(m_pad_max: int, world_size: int, block_m: int) -> int:
    """How many distinct padded M values fit under ``m_pad_max``."""
    return max(1, m_pad_max // (world_size * block_m))


def padded_m(m: int, world_size: int, block_m: int = DEFAULT_BLOCK_M) -> int:
    """``m`` rounded up to a whole number of row bands per destination."""
    granule = world_size * block_m
    return (m + granule - 1) // granule * granule


def counter_chunks(m_pad: int, world_size: int, block_m: int = DEFAULT_BLOCK_M) -> int:
    """The largest chunk count that divides the row bands per destination.

    Chunks must divide evenly or the completion counter's modulo test never
    fires and the push is never issued. At small M there are fewer bands than
    ``MAX_CHUNKS``, so take the largest divisor rather than failing: a fixed 8
    has nothing to divide at ``m_pad = 4096`` (4 bands).

    Worth taking the largest: at M=15360 the divisor rule measures 1104.8us
    against 1434.0us for a chunk count of 1.
    """
    bands = m_pad // (world_size * block_m)
    if bands < 1:
        raise ValueError(
            f"m_pad={m_pad} is smaller than one row band per destination "
            f"(world_size*block_m = {world_size * block_m}), so there is nothing "
            f"to chunk"
        )
    return max(c for c in range(1, min(MAX_CHUNKS, bands) + 1) if bands % c == 0)


class _RowPlan(NamedTuple):
    """Physical rows and completion protocol; together they key the cache."""

    m_pad: int
    chunk_bands: int = 0
    relaxed_rows: bool = False


#: The arch the wo_b profile was fitted on. Elsewhere it falls back to the
#: default plan rather than applying MI355X timings to other hardware.
_SCHEDULE_ARCH = "gfx950"


def _device_arch() -> str | None:
    """The current GPU's gfx target (``gfx950``), or None without a GPU."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).gcnArchName.split(":")[0]


class _Schedule:
    """Finite MI355X wo_b profile, with legacy dispatch for unmeasured inputs.

    Keys are logical M, before padding/quantization. Never infer logical M from
    the previous padded_m() call: preparation and graph replay can interleave.
    """

    def __init__(
        self,
        world_size,
        n,
        k,
        block_m,
        block_n,
        quant,
        schedule,
        scatter_dtype,
        gather_dtype,
        gather_transport,
    ):
        if schedule not in ("default", "wo_b"):
            raise ValueError(f"unknown schedule={schedule!r}; use 'default' or 'wo_b'")
        self.world_size, self.block_m = world_size, block_m
        self.overrides = {}
        if schedule == "wo_b" and block_n == 256 and _device_arch() == _SCHEDULE_ARCH:
            target = (world_size, n, k, block_m, quant)
            bf16 = scatter_dtype == gather_dtype == "bf16"
            if target == (8, 7168, 2048, 128, "blockscale") and bf16:
                self.overrides = {
                    8200: _RowPlan(9216, 2),
                    11264: _RowPlan(11264, 1),
                    13312: _RowPlan(13312, 1),
                }
            if target == (4, 5120, 2048, 256, "mxfp8"):
                # Both FP8 wire combinations were measured with LSA gather;
                # BF16 scatter + FP8 gather has no fitted joint profile.
                fp8 = scatter_dtype == "fp8" and (
                    gather_dtype == "bf16" or gather_transport == "lsa"
                )
                if bf16 or fp8:
                    self.overrides = {
                        4200: _RowPlan(4224, 1, True),
                        8200: _RowPlan(8256, 1, True),
                    }
                    if bf16:
                        self.overrides[11264] = _RowPlan(11264, 2)
        self.counter_capacity = 16 if self.overrides else MAX_CHUNKS

    def plan(self, m: int) -> _RowPlan:
        if m < 1:
            raise ValueError(f"M must be positive, got {m}")
        return self.overrides.get(
            m, _RowPlan(padded_m(m, self.world_size, self.block_m))
        )

    def max_shapes(self, capacity: int) -> int:
        # Reserve the legacy M slots plus the fitted plans. In particular,
        # logical 8200 and physical 9216 can use different chunk protocols.
        return default_max_shapes(capacity, self.world_size, self.block_m) + sum(
            p.m_pad <= capacity for p in self.overrides.values()
        )


def _tile_constraints(
    block_m: int, block_n: int, n_granule: int | None = None
) -> str | None:
    """Why this tile is not one the kernel can build, or None.

    Checked before anything divides by a tile size. ``padded_m`` and
    ``default_max_shapes`` both do, so a ``block_m`` of 0 raises
    ZeroDivisionError from inside the padding arithmetic if this runs later --
    and the kernel's own assert is bare, so reaching it gives an empty
    AssertionError on the first real call rather than a reason at the boundary.
    """
    for name, value, granule in (
        ("block_m", block_m, TILE_M_GRANULE),
        ("block_n", block_n, n_granule or TILE_N_GRANULE),
    ):
        if value < granule or value % granule:
            return (
                f"{name}={value} must be a positive multiple of {granule}: the "
                f"mainloop's MFMA tiling and LDS staging are written for that "
                f"granule"
            )
    return None


def permlane_tile_constraint(block_n: int) -> str | None:
    """Why ``block_n`` cannot be stored by the permlane epilogue, or None.

    An equality, not a floor: ``_PermlaneStoreC._emit`` pairs *exactly* two
    N-tiles and asserts ``n_tiles_b == 2``. The mainloop is happy with any
    count, so a wider tile compiles right up to the store.

    Lives here, next to ``_tile_constraints``, because every predicate that
    answers "can this shape be served" has to apply it *without* compiling --
    `supports_gemm` cannot reach the kernel's own assert. The assert stays as
    the backstop for callers that build a kernel directly.
    """
    if block_n != DEFAULT_BLOCK_N:
        return (
            f"block_n={block_n} must be {DEFAULT_BLOCK_N}: the permlane "
            f"epilogue's lane transpose pairs exactly two N-tiles"
        )
    return None


def _option_constraint(
    quant: str,
    block_m: int,
    block_n: int,
    scatter_dtype: str,
    gather_dtype: str,
    gather_transport: str,
) -> str | None:
    """Why the constructor rejects these options, or None.

    The constructor's option checks, shared with ``supports`` so the two
    cannot disagree. ``quant`` must already be one of ``QUANTS``.
    """
    # mxfp8 takes exactly one BLOCK_M and bf16 only those in BF16_BLOCK_MS
    # (see _quant_tile_constraint). Reject a mismatch loudly rather than
    # compiling a kernel whose scale indexing does not match the operand
    # handed in.
    why = _quant_tile_constraint(quant, block_m)
    if why is not None:
        return why
    if quant == BF16_QUANT and scatter_dtype != "bf16":
        return "quant='bf16' supports only the bf16 scatter wire"
    if scatter_dtype not in WIRE_DTYPES:
        return f"scatter_dtype={scatter_dtype!r} is not one of {WIRE_DTYPES}"
    if gather_dtype not in WIRE_DTYPES:
        return f"gather_dtype={gather_dtype!r} is not one of {sorted(WIRE_DTYPES)}"
    if gather_transport not in GATHER_TRANSPORTS:
        return (
            f"gather_transport={gather_transport!r} is not one of "
            f"{sorted(GATHER_TRANSPORTS)}"
        )
    # Stricter than the mainloop granule checked below: the permlane store
    # needs block_n == 256 exactly, so the wider multiples _tile_constraints
    # admits never get past here. _tile_constraints keeps them because it
    # describes the mainloop, which does build them.
    why = permlane_tile_constraint(block_n)
    if why is not None:
        return why
    # The tile has to be legal before the padding arithmetic runs: both
    # padded_m and default_max_shapes divide by world_size * block_m.
    why = _tile_constraints(block_m, block_n)
    if why is not None:
        return f"unsupported tile: {why}"
    return None


def _pipe_constraint(
    pipe_groups: int,
    world_size: int,
    quant: str,
    scatter_dtype: str,
    gather_dtype: str,
) -> str | None:
    """Why the op cannot run ``pipe_groups``, or None (always None when it is 0)."""
    if not pipe_groups:
        return None
    if not isinstance(pipe_groups, int) or not 1 <= pipe_groups <= 4:
        return f"pipe_groups must be 0 (off) or 1-4, got {pipe_groups!r}"
    if quant == BF16_QUANT:
        return (
            "pipe_groups needs an fp8 quantisation: the BF16 GEMM has no pipe epilogue"
        )
    if scatter_dtype != "bf16" or gather_dtype != "bf16":
        return "pipe_groups is for BF16 on both wire legs"
    if world_size > 4:
        # Its counters live in the gather's band counters: 4 group tickets and one
        # posted-chunk count per destination.
        return f"pipe_groups is for world_size <= 4, got {world_size}"
    return None


def _gemm_constraints(
    n: int, k: int, block_n: int, quant: str = "blockscale"
) -> str | None:
    """Why the GEMM cannot take this shape, or None. See :func:`supports`."""
    if quant == BF16_QUANT:
        # No scale groups; K is the BF16 mainloop's BLOCK_K, two of them at least.
        if k % BF16_BLOCK_K or k < 2 * BF16_BLOCK_K:
            return (
                f"K={k} must be a multiple of {BF16_BLOCK_K} and >= {2 * BF16_BLOCK_K}"
            )
        if n % block_n:
            return f"N={n} must be a multiple of block_n={block_n}"
        return None
    # K % 128 holds for both, for different reasons: it is blockscale's group,
    # and it is the scaled MFMA's K step.
    if k % SCALE_BLOCK_K:
        why = "the block-scale group" if quant == "blockscale" else "the MFMA's K step"
        return f"K={k} must be a multiple of {SCALE_BLOCK_K} ({why})"
    if k < MIN_K:
        return (
            f"K={k} is below the minimum {MIN_K}: the mainloop prefetches a "
            f"second K block and runs two tail steps, so K/{BLOCK_K} must be >= 2"
        )
    if n % block_n:
        return f"N={n} must be a multiple of block_n={block_n}"
    b_group = MXFP8_BLOCK if quant in MXFP8_QUANTS else SCALE_BLOCK_K
    if n % b_group:
        return f"N={n} must be a multiple of {b_group} (the B scale group)"
    return None


def _build_cfg(
    *,
    world_size: int,
    m_pad: int,
    n: int,
    block_m: int,
    gather_dtype: str,
    gather_transport: str,
    counter_capacity: int,
    shape_slots: int,
    shape_index: int,
    capacity_m: int = 0,
    scatter_dtype: str = "bf16",
    chunk_bands: int = 0,
) -> ArConfig:
    """The one place an ``ArConfig`` is built, so every caller agrees.

    ``supports``, ``window_bytes_for`` and the op itself all come through here,
    which is what keeps the support predicate from drifting away from what
    execution actually accepts.
    """
    cfg = ArConfig(
        world_size=world_size,
        m=m_pad,
        n=n,
        recv_slots=world_size,
        counter_chunks=(
            (m_pad // world_size + block_m * chunk_bands - 1) // (block_m * chunk_bands)
            if chunk_bands
            else counter_chunks(m_pad, world_size, block_m)
        ),
        counter_capacity=counter_capacity,
        counter_shape_slots=shape_slots,
        counter_shape_index=shape_index,
        capacity_m=capacity_m,
        gather_dtype=gather_dtype,
        gather_transport=gather_transport,
        scatter_dtype=scatter_dtype,
    )
    cfg.validate()
    return cfg


def supports(
    m: int,
    n: int,
    k: int,
    world_size: int,
    *,
    block_m: int | None = None,
    block_n: int = DEFAULT_BLOCK_N,
    gather_dtype: str = "bf16",
    gather_transport: str = "lsa",
    quant: str = "blockscale",
    scatter_dtype: str = "bf16",
    schedule: str = "default",
    pipe_groups: int = 0,
) -> bool:
    """Whether this shape is *expressible*, which is not whether it is faster.

    Profitability depends on how much GEMM there is to hide the transfer behind
    and is the caller's call -- see the measured curve in ``README.md``.

    The collective half is answered by building the config and validating it,
    rather than by a second copy of its rules: a predicate that says yes where
    construction raises, or vice versa, is worse than no predicate.
    """
    if quant not in QUANTS:
        return False
    # block_m follows the quantisation unless the caller pins it; passing the
    # wrong one is a rejection rather than a silent reinterpretation.
    block_m = _default_block_m(quant) if block_m is None else block_m
    # World size and the constructor's option checks, the tile among them,
    # first: everything below divides by world_size * block_m.
    if world_size < 1:
        return False
    if (
        _option_constraint(
            quant, block_m, block_n, scatter_dtype, gather_dtype, gather_transport
        )
        is not None
    ):
        return False
    if m <= 0 or _gemm_constraints(n, k, block_n, quant) is not None:
        return False
    if _pipe_constraint(pipe_groups, world_size, quant, scatter_dtype, gather_dtype):
        return False
    try:
        planner = _Schedule(
            world_size,
            n,
            k,
            block_m,
            block_n,
            quant,
            schedule,
            scatter_dtype,
            gather_dtype,
            gather_transport,
        )
        plan = planner.plan(m)
        _build_cfg(
            world_size=world_size,
            m_pad=plan.m_pad,
            chunk_bands=plan.chunk_bands,
            scatter_dtype=scatter_dtype,
            n=n,
            block_m=block_m,
            gather_dtype=gather_dtype,
            gather_transport=gather_transport,
            counter_capacity=planner.counter_capacity,
            shape_slots=default_max_shapes(
                padded_m(m, world_size, block_m), world_size, block_m
            ),
            shape_index=0,
        )
    except ValueError:
        return False
    return True


#: The one fp8 encoding the kernel implements. The launch reinterprets the
#: tensor as bytes, so the check has to be on the *encoding*, not on the width:
#:
#: * ``float8_e4m3fnuz`` is also one byte, but its exponent bias is 8 where OCP's
#:   is 7, so the same byte means twice the value. The MMA atom is fixed to
#:   ``fx.Float8E4M3FN`` (``_gemm_a8w8_8wave.py``), so admitting FNUZ would read
#:   every A and every B element at 2x and return a result 4x too large --
#:   finite, plausible, and wrong. sglang reaches this on gfx942, where
#:   ``normalize_e4m3fn_to_e4m3fnuz`` converts weights to FNUZ.
#: * A wider dtype reinterprets two rows as one, likewise finite nonsense.
#:
#: Widening this needs a kernel path for the new encoding and a numerical test
#: per accepted dtype -- matching element size is not evidence of anything.
FP8_DTYPES = (torch.float8_e4m3fn,)


def _flatten_a_scale(a_scale: torch.Tensor, m: int, kb: int) -> torch.Tensor:
    """A's block scales in the physical order the kernel indexes.

    The kernel reads element ``(row, kb)`` at ``kb * M + row``. This does not
    guess which spelling of that a caller meant, because two of them are
    indistinguishable:

    * **1-D** -- already in physical order. Taken as is.
    * **[K/128, M]** -- the physical shape. Taken as is.
    * **[M, K/128] column-major** (stride ``(1, M)``) -- the logical shape whose
      storage is *already* ``kb``-major. Transposed here, which is free.
      ``reshape(-1)`` on it would copy in logical row order and pair every scale
      with the wrong K block (relL2 0.26 against 2.4e-3).
    * **[M, K/128] row-major** -- **rejected**. It is either a genuinely logical
      ``[M, K/128]`` tensor, which needs transposing, or a ``kb``-major buffer
      wearing a shape that does not describe it, which must be read flat.
      ``aiter_per1x128_quant(transpose_scale=True)`` returns the second: it
      writes transposed data and keeps the ``(M, K/128)`` shape. Shape and
      stride are identical in both cases, so the caller has to say which by
      passing ``.reshape(-1)`` or ``.t()``.

    Guessing here is what broke SGLang: treating the row-major case as logical
    took the model's perplexity from 3.26 to 862511 while every shape-level test
    stayed green, because the tests build the logical tensor the rule assumes.
    """
    if a_scale.dim() == 1:
        if a_scale.numel() != m * kb:
            raise ValueError(
                f"a_scale has {a_scale.numel()} elements, expected M*K/128 = {m * kb}"
            )
        return a_scale
    if a_scale.dim() != 2:
        raise ValueError(
            f"a_scale must be [K/128, M], [M, K/128] column-major, or flat; got "
            f"shape {tuple(a_scale.shape)}"
        )
    shape = tuple(a_scale.shape)
    if shape == (kb, m):
        return a_scale.reshape(-1)
    if shape == (m, kb):
        if a_scale.stride() == (1, m):
            return a_scale.t().reshape(-1)
        raise ValueError(
            f"a_scale is {shape} row-major, which is ambiguous: a logical "
            f"[M, K/128] needs transposing, while a K/128-major buffer with this "
            f"shape -- what aiter_per1x128_quant(transpose_scale=True) returns -- "
            f"must be read flat. Pass a_scale.reshape(-1) for the second or "
            f"a_scale.t() for the first."
        )
    raise ValueError(
        f"a_scale shape {shape} matches neither [M, K/128] = {(m, kb)} nor its "
        f"transpose"
    )


def _flatten_mxfp8_a_scale(a_scale: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """A's ue8m0 scales as ``preshuffle_a_scale`` emits them.

    Deliberately stricter than :func:`_flatten_a_scale`: there is no logical 2-D
    spelling to disambiguate here, because the layout is not a transpose of
    anything. Inside each 64-row group the order goes from ``ti*16 + r`` to
    ``r*4 + ti`` so a lane's four M tiles land in one dword, which no 2-D shape
    describes. Callers build it with ``preshuffle_a_scale`` (or have their
    quantiser write it directly) and pass it flat; anything else is rejected
    rather than reinterpreted.

    int32 rather than the uint8 the scales really are: the MFMA's scale operand
    is a 32-bit register, and four packed bytes are one element of it.
    """
    want = m * k // (4 * MXFP8_BLOCK)  # four ue8m0 bytes to an int32
    if a_scale.dim() != 1:
        raise ValueError(
            f"a_scale must be the flat buffer preshuffle_a_scale returns; got "
            f"shape {tuple(a_scale.shape)}. The packed layout is a permutation "
            f"within each 64-row group, so no 2-D shape describes it."
        )
    if a_scale.numel() != want:
        raise ValueError(
            f"a_scale has {a_scale.numel()} elements, expected M*K/128 = {want} "
            f"(M*K/32 ue8m0 bytes, four to an int32)"
        )
    return a_scale


def _flatten_mxfp8_raw_scale(
    name: str, scale: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    """A ``[rows, cols]`` row-major ue8m0 scale, flat, as ``mxfp8_raw`` reads it.

    The 2-D form is taken in its logical order whatever its strides -- that is
    the quantiser's ``[M, K/32]`` (or ``[N/32, K/32]``) and nothing else -- and
    a flat one is taken as already row major. Bytes, not int32: the kernel
    copies 16 of a row at a time into LDS and reads them back one by one.
    """
    if scale.dtype != torch.uint8:
        raise ValueError(f"{name} must be torch.uint8, got {scale.dtype}")
    if scale.device.type != "cuda":
        raise ValueError(f"{name} must be on a GPU, got {scale.device}")
    if scale.dim() == 2 and tuple(scale.shape) == (rows, cols):
        return scale.reshape(-1)
    if scale.dim() == 1 and scale.numel() == rows * cols:
        return scale
    raise ValueError(
        f"{name} must be {(rows, cols)} uint8 or that flat, got "
        f"{tuple(scale.shape)}"
    )


class _PinnedLaunch:
    """A compiled FlyDSL kernel with its dispatch resolved once.

    ``JitFunction.__call__`` re-derives the cache key on every call before it
    reaches the ``CallState`` that does the work: an ``inspect`` signature bind,
    a snapshot of ~35 referenced globals, a drift check against them, a
    compile-hint resolve and a runtime-pairing check. Measured on the fused wo_b
    at M=5120: **31.9us for a phase and 85.9us for the GEMM**, against 5.9us of
    actual ``hipModuleLaunchKernel``. Four launches per call is 181.6us of
    Python, and the phases are sequential, so it sits on the critical path
    between them -- enough to make a layer whose GPU work is 526us take 707us.

    So let the first call go through the normal path, then keep the
    ``CallState`` it produced and hand it the argument tuple directly. Safe
    because ``CallState`` re-reads every argument each call -- it pre-allocates
    the ctypes storage, not the values.

    The tuple order is *verified*, not assumed: at capture time this binds the
    same arguments through FlyDSL's own signature and checks element-by-element
    that the tuple it would build is identical. Getting that order wrong would
    not fail, it would feed the kernel the wrong pointers.
    """

    __slots__ = ("_fn", "_state")

    def __init__(self, fn):
        self._fn = fn
        self._state = None

    def __call__(self, *args, stream):
        if self._state is not None:
            return self._state(args + (stream,))
        out = self._fn(*args, stream=stream)
        self._pin(args, stream)
        return out

    def _pin(self, args, stream):
        """Capture the CallState, or give up and stay on the normal path."""
        try:
            cache = self._fn._call_state_cache
            # One JitFunction per compiled shape here, so one entry. More than
            # one means it is shared and the entry cannot be chosen blind.
            if len(cache) != 1:
                return
            state = next(iter(cache.values()))
            bound = self._fn._sig.bind(*args, stream=stream)
            bound.apply_defaults()
            want = tuple(bound.arguments.values())
            ours = args + (stream,)
            if len(want) != len(ours) or any(a is not b for a, b in zip(want, ours)):
                return
        except Exception:  # noqa: BLE001 - any surprise means stay on the slow path
            return
        self._state = state


class _Plan(NamedTuple):
    """One M's compiled pipeline.

    ``tail`` is already resolved from ``parts["fused_order"]`` into the
    launchers to call, in order -- the hot path should not be looking phase
    names up in a dict that also holds the order under a string key.
    """

    gemm: object
    tail: tuple
    input: torch.Tensor
    output: torch.Tensor
    #: The unresolved phase table, kept for :meth:`GemmAllReduceOp.self_test`,
    #: which needs the standalone ``scatter`` that ``fused_order`` omits.
    parts: dict


class GemmAllReduceOp:
    """Fused GEMM + all-reduce over cco SDMA: fp8 (blockscale / mxfp8) or BF16.

    Owns the symmetric window and a per-M kernel cache; one instance serves one
    ``(n, k)`` weight shape and any ``M`` up to ``m_max``.

    The window cannot grow once allocated, so size ``m_max`` for the largest M
    the deployment will see, not for the first one it does.

    ``pipe_groups`` (off by default; 1-4, BF16 on both wire legs, world_size <= 4)
    pipelines the reduce and the gather behind the scatter. The GEMM posts every
    destination's chunks in order and signals each of ``pipe_groups`` groups; one
    kernel then reduces each group as it lands and posts its gather on the scatter's
    own queue, with no drain kernel and no barrier between the legs. An M whose plan
    cannot pipeline (relaxed rows, or chunk bands that do not divide) keeps the
    default schedule. Measured on DeepSeek-V4.1-Flash ``wo_b`` at TP4: see the
    README's "Pipelined reduce and gather".
    """

    #: Which of ``build_sdma_phases``' sequences this op runs: the split one is
    #: what :meth:`self_test` drives without a GEMM, the fused one follows the
    #: GEMM whose epilogue already pushed. A subclass that stops earlier swaps
    #: these and :meth:`_output_view`, and nothing else.
    _SPLIT_ORDER = "order"
    _FUSED_ORDER = "fused_order"
    _COLLECTIVE = "all-reduce"

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        block_m: int | None = None,
        block_n: int = DEFAULT_BLOCK_N,
        sdma_queues: int = 1,
        gather_dtype: str = "bf16",
        gather_transport: str = "lsa",
        quant: str = "blockscale",
        max_shapes: int | None = None,
        scatter_dtype: str = "bf16",
        schedule: str = "default",
        pipe_groups: int = 0,
    ):
        # Cleanup state before anything can raise. The rollback below calls
        # close(), which clears these; initialising them after the try block
        # meant any acquisition failure died in cleanup with an AttributeError,
        # masking the real error and skipping the handle release it exists for.
        self._closed = True  # so a failed constructor leaves close() a no-op
        self.mem = self.win = self.dev_comm = None
        self._cache: dict[_RowPlan, _Plan] = {}
        self._pad_in: torch.Tensor | None = None
        self._no_scale: torch.Tensor | None = None

        if quant not in QUANTS:
            raise ValueError(f"quant={quant!r} is not one of {sorted(QUANTS)}")
        # Default block_m to the quantisation's own (see _default_block_m).
        if block_m is None:
            block_m = _default_block_m(quant)
        why = _option_constraint(
            quant, block_m, block_n, scatter_dtype, gather_dtype, gather_transport
        )
        if why is not None:
            raise ValueError(why)
        if m_max < 1 or sdma_queues < 1:
            raise ValueError(
                f"m_max and sdma_queues must both be >= 1; got m_max={m_max} "
                f"sdma_queues={sdma_queues}"
            )
        why = _pipe_constraint(
            pipe_groups, comm.nranks, quant, scatter_dtype, gather_dtype
        )
        if why is not None:
            raise ValueError(why)
        if comm.nranks < 1:
            raise ValueError("world_size must be positive")
        self._schedule = _Schedule(
            comm.nranks,
            n,
            k,
            block_m,
            block_n,
            quant,
            schedule,
            scatter_dtype,
            gather_dtype,
            gather_transport,
        )
        if max_shapes is None:
            max_shapes = self._schedule.max_shapes(
                padded_m(m_max, comm.nranks, block_m)
            )
        if max_shapes < 1:
            raise ValueError(f"max_shapes must be >= 1; got {max_shapes}")
        why = _gemm_constraints(n, k, block_n, quant)
        if why is not None:
            raise ValueError(f"unsupported shape: {why}")
        self.comm = comm
        self.rank = comm.rank
        # Communicator calls it nranks; DevCommHandle calls the same thing
        # world_size. Normalise here so the op's own surface has one name.
        self.world_size = comm.nranks
        self.n, self.k = n, k
        self.quant = quant
        self.block_m, self.block_n = block_m, block_n
        self.sdma_queues = sdma_queues
        #: fp8 halves the all-gather's bytes, which is ~40% of a fused layer.
        #: It costs relL2 ~2.1e-2 against a bf16 wire that is exact -- e4m3's
        #: mantissa, not a tuning knob -- so it is off unless asked for.
        self.gather_dtype = gather_dtype
        self.scatter_dtype = scatter_dtype
        self.schedule = schedule
        #: Only meaningful with fp8. "lsa" pulls each peer's slice over xGMI and
        #: widens it on the way in -- one kernel instead of an SDMA push plus a
        #: dequantise, and it does not read the landed fp8 back out of HBM.
        #: Measured 957us against SDMA's 1019 on the fused layer.
        self.gather_transport = gather_transport
        #: Groups of scatter chunks the pipelined reduce and gather work in; 0 = off.
        self.pipe_groups = pipe_groups
        self.max_shapes = max_shapes
        self.m_max = padded_m(m_max, self.world_size, block_m)
        #: Which counter set each M uses, assigned in first-seen order. The sets
        #: are disjoint, so two M values never elect on each other's residue.
        self._shape_slot: dict[_RowPlan, int] = {}

        self.window_bytes = self._make_cfg(self.m_max).window_bytes
        try:
            self.mem = comm.alloc_mem(self.window_bytes)
            self.win = comm.register_window(self.mem.ptr, self.mem.size)
            # Counters live in this window and are read before they are first
            # written, so it has to start zeroed.
            from_gpu_ptr(self.mem.ptr, (self.window_bytes,), torch.uint8).zero_()

            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = 0
            reqs.gda_counter_count = 0
            # One queue per (source, destination) pair is all the pipeline uses
            # -- a destination is one xGMI link, and splitting a transfer across
            # queues only costs bandwidth. Asking for world_size would create
            # world_size queues *per peer* (56 on an 8-rank node, to use 7);
            # inside a process that already holds SDMA engines that overruns the
            # per-engine queue slots and hsaKmtCreateQueueExt fails.
            reqs.sdma_queue_count = sdma_queues
            self.dev_comm = comm.create_dev_comm(reqs)
        except Exception:
            # Roll back whatever was acquired: the communicator holds a strong
            # reference to each handle, so a half-built op leaks the window for
            # as long as the communicator lives.
            self._closed = False
            self.close()
            raise
        self._closed = False

    @staticmethod
    def window_bytes_for(
        world_size: int,
        *,
        m_max: int,
        n: int,
        block_m: int | None = None,
        gather_dtype: str = "bf16",
        gather_transport: str = "lsa",
        max_shapes: int | None = None,
        k: int | None = None,
        quant: str = "blockscale",
        scatter_dtype: str = "bf16",
        schedule: str = "default",
        pipe_groups: int = 0,
    ) -> int:
        """Window bytes, using the same scheduling/capacity rules as the op.

        Pass the constructor's quant, schedule and wire modes here too. ``k``
        is required for a fitted schedule, since it identifies the target.
        """
        if quant not in QUANTS:
            raise ValueError(f"unknown quant={quant!r}")
        if schedule != "default" and k is None:
            raise ValueError("k is required for a non-default schedule")
        # pipe_groups uses counters the window already has: checked, not sized.
        why = _pipe_constraint(
            pipe_groups, world_size, quant, scatter_dtype, gather_dtype
        )
        if why is not None:
            raise ValueError(why)
        block_m = _default_block_m(quant) if block_m is None else block_m
        why = _tile_constraints(block_m, DEFAULT_BLOCK_N) or _quant_tile_constraint(
            quant, block_m
        )
        if why is not None:
            raise ValueError(why)
        if world_size < 1 or m_max < 1 or (max_shapes is not None and max_shapes < 1):
            raise ValueError("world_size, m_max and max_shapes must be positive")
        planner = _Schedule(
            world_size,
            n,
            k,
            block_m,
            DEFAULT_BLOCK_N,
            quant,
            schedule,
            scatter_dtype,
            gather_dtype,
            gather_transport,
        )
        capacity = padded_m(m_max, world_size, block_m)
        plan = planner.plan(capacity)
        return _build_cfg(
            world_size=world_size,
            m_pad=capacity,
            n=n,
            block_m=block_m,
            gather_dtype=gather_dtype,
            gather_transport=gather_transport,
            scatter_dtype=scatter_dtype,
            chunk_bands=plan.chunk_bands,
            counter_capacity=planner.counter_capacity,
            shape_slots=(
                max_shapes if max_shapes is not None else planner.max_shapes(capacity)
            ),
            shape_index=0,
            capacity_m=capacity,
        ).window_bytes

    def padded_m(self, m: int) -> int:
        """Physical rows for logical ``m``; pass ``logical_m=m`` when calling.

        With schedule="wo_b", padding and chunk selection are a joint plan.
        This method is stateless and can be called in any preparation order.
        """
        return self._schedule.plan(m).m_pad

    def _row_plan(self, m: int, logical_m: int | None = None) -> _RowPlan:
        plan = self._schedule.plan(m if logical_m is None else logical_m)
        if plan.m_pad != m:
            raise ValueError(
                f"M={m} does not match planned padded M={plan.m_pad}; "
                "use padded_m()/pad_rows() and pass the original logical_m"
            )
        if m > self.m_max:
            raise ValueError(f"M={m} exceeds the window's m_max={self.m_max}")
        return plan

    def _slot_for(self, m: _RowPlan) -> int:
        """This M's counter set, assigned on first sight and then fixed."""
        slot = self._shape_slot.get(m)
        if slot is None:
            if len(self._shape_slot) >= self.max_shapes:
                raise ValueError(
                    f"this op already serves {self.max_shapes} distinct M values "
                    f"{sorted(self._shape_slot)} and M={m} would need another "
                    f"counter set; raise max_shapes, or pad to fewer distinct M"
                )
            slot = len(self._shape_slot)
            self._shape_slot[m] = slot
        return slot

    def _make_cfg(self, m: int, logical_m: int | None = None) -> ArConfig:
        plan = self._row_plan(m, logical_m)
        return _build_cfg(
            world_size=self.world_size,
            m_pad=m,
            n=self.n,
            block_m=self.block_m,
            gather_dtype=self.gather_dtype,
            scatter_dtype=self.scatter_dtype,
            chunk_bands=plan.chunk_bands,
            gather_transport=self.gather_transport,
            # Pinned to the capacity, not to this M's chunk count: the control
            # region has to sit at the same offsets for every M the instance
            # serves, or one shape reads the previous shape's payload as locks.
            counter_capacity=self._schedule.counter_capacity,
            shape_slots=self.max_shapes,
            shape_index=self._slot_for(plan),
            # Every M this instance serves gets the same map. Without it the
            # regions of two shapes overlap and a call reads the previous
            # shape's leftovers -- see ArConfig.capacity_m.
            capacity_m=self.m_max,
        )

    def _compiled(self, m: int, logical_m: int | None = None):
        """Kernel plus SDMA phases for this M, compiled on first sight."""
        row_plan = self._row_plan(m, logical_m)
        hit = self._cache.get(row_plan)
        if hit is not None:
            return hit
        cfg = self._make_cfg(m, logical_m)
        if self.quant == BF16_QUANT:
            # The default fused-SDMA shape only; _Schedule fits no chunk_bands /
            # relaxed_rows plan for bf16, so the row plan never asks for them.
            gemm = compile_fused_gemm_scatter_bf16(
                cfg,
                self.rank,
                K=self.k,
                BLOCK_M=self.block_m,
                BLOCK_N=self.block_n,
                sdma_queues=self.sdma_queues,
                fuse=True,
            )
        else:
            gemm = compile_fused_gemm_scatter(
                cfg,
                self.rank,
                K=self.k,
                BLOCK_M=self.block_m,
                BLOCK_N=self.block_n,
                b_preshuffled=True,
                fuse=True,
                transport="sdma",
                quant=self.quant,
                chunk_bands=row_plan.chunk_bands,
                relaxed_rows=row_plan.relaxed_rows,
                sdma_queues=self.sdma_queues,
                # The three C-store stages are off by default in
                # compile_fused_gemm_scatter, and blockscale requires swap_ab.
                swap_ab=True,
                permlane=True,
                lane_transpose=True,
                pipe_groups=self._pipe_groups_for(cfg, row_plan),
            )
        parts = build_sdma_phases(
            cfg,
            self.rank,
            queues=self.sdma_queues,
            pipe_groups=self._pipe_groups_for(cfg, row_plan),
        )
        # fused_order rather than a literal list: the fp8 wire inserts a
        # quantise and a dequantise around the gather, and a hardcoded
        # drain/reduce/gather would skip them and reduce into zeros.
        # Pinned launchers on the hot path; `parts` keeps the raw ones, which is
        # what self_test uses (it runs a different order, once).
        tail = tuple(_PinnedLaunch(parts[name]) for name in parts[self._FUSED_ORDER])
        hit = _Plan(
            gemm=_PinnedLaunch(gemm),
            tail=tail,
            parts=parts,
            input=from_gpu_ptr(
                self.mem.ptr + (cfg.output_off if cfg.fp8_scatter else cfg.input_off),
                (m, self.n),
                torch.bfloat16,
            ),
            output=self._output_view(cfg, m),
        )
        self._cache[row_plan] = hit
        return hit

    def _pipe_groups_for(self, cfg: ArConfig, row_plan: _RowPlan) -> int:
        """The signal groups this M's plan runs: the largest g <= ``pipe_groups``
        that divides its chunks, or 0 where the plan cannot pipeline (relaxed rows,
        chunk bands that do not divide, the BF16 GEMM), which keeps the default
        schedule."""
        if not self.pipe_groups or self.quant == BF16_QUANT or row_plan.relaxed_rows:
            return 0
        bands = row_plan.m_pad // self.world_size // self.block_m
        if row_plan.chunk_bands and bands % row_plan.chunk_bands:
            return 0
        chunks = cfg.counter_chunks
        return max(
            g for g in range(1, min(self.pipe_groups, chunks) + 1) if chunks % g == 0
        )

    def _output_view(self, cfg: ArConfig, m: int) -> torch.Tensor:
        """What :meth:`__call__` returns: the whole all-reduced ``[m, n]``."""
        return from_gpu_ptr(self.mem.ptr + cfg.output_off, (m, self.n), torch.bfloat16)

    def self_test(self, m: int | None = None) -> None:
        """Verify that the collective actually moves bytes. Raises if it does not.

        The failure this exists for is silent. A mori built without
        ``BUILD_CCO_SDMA=ON`` -- which used to be the default, and is what older
        images ship -- still has every symbol, still launches every kernel, and
        still returns from every put. The puts simply do nothing. The all-reduce
        then returns mostly the local slice, the model keeps answering fluently,
        the profile keeps showing all the kernels, and the fused path measures
        **faster** than it is because it is not moving any data. An end-to-end
        run read -6.8% instead of -2.3% that way, and the only signal that caught
        it was perplexity: 862511 against 3.26.

        So: write ``rank + 1`` over the whole input region, run the *split* order
        (``scatter -> reduce -> gather``; ``scatter -> reduce -> rs_barrier``
        for the reduce-scatter), and check every element of the output came back as
        ``sum(1..world_size)``. With the puts inert each rank sees only its own
        contribution and the check fails.

        Uses the split order rather than the fused one on purpose: the fused
        order opens with ``drain``, which assumes the GEMM epilogue has already
        pushed, so without a GEMM it would drain nothing and reduce whatever the
        window happened to hold.

        Runs at ``m_max`` by default, which compiles the shape the first real
        call needs anyway rather than burning a second one.
        """
        if self.mem is None:
            raise RuntimeError(f"this {type(self).__name__} has been closed")
        logical_m = self.m_max if m is None else m
        m = self.padded_m(logical_m)

        try:
            from mori.cco.device._build_flags import BUILD_CCO_SDMA
        except ImportError:
            BUILD_CCO_SDMA = None
        built_without_sdma = BUILD_CCO_SDMA is False

        plan = self._compiled(m, logical_m)
        cfg = self._make_cfg(m, logical_m)
        want = self.world_size * (self.world_size + 1) / 2
        if cfg.fp8_scatter:
            from_gpu_ptr(
                self.mem.ptr + cfg.input_off, (m, self.n), torch.float8_e4m3fn
            ).fill_(float(self.rank + 1))
            from_gpu_ptr(
                self.mem.ptr + cfg.input_scale_off,
                (m, cfg.scatter_tiles_per_row),
                torch.float32,
            ).fill_(1.0)
        else:
            plan.input.fill_(float(self.rank + 1))
        plan.output.zero_()

        stream = fx.Stream(torch.cuda.current_stream())
        for name in plan.parts[self._SPLIT_ORDER]:
            plan.parts[name](self.dev_comm.ptr, self.win.handle, stream=stream)
        torch.cuda.current_stream().synchronize()

        got = plan.output.float()
        worst = (got - want).abs().max().item() / want
        # The bf16 wire is exact on small integers; the fp8 gather rounds, but
        # e4m3 represents integers this small exactly once the row scale is
        # applied, so a percent is generous either way.
        if not worst <= 1e-2:
            hint = (
                " mori was built with BUILD_CCO_SDMA=OFF, so the SDMA puts are "
                "compiled out and do nothing. It is ON by default; this build "
                "turned it off."
                if built_without_sdma
                else " Check that mori was built with BUILD_CCO_SDMA=ON and that "
                "MORI_ENABLE_SDMA=1 is set: without either, every put silently "
                "does nothing."
            )
            raise RuntimeError(
                f"gemm_ar self-test failed: the {self._COLLECTIVE} returned "
                f"{got.flatten()[0].item():g} where {want:g} was expected "
                f"(worst relative error {worst:.3g} at M={m}, world_size="
                f"{self.world_size}).{hint}"
            )

    def close(self) -> None:
        """Release this op's window and memory. Idempotent.

        The communicator holds a strong reference to each handle, so dropping
        the op is not enough -- without this the window (about 700 MiB at the
        model shape) lives until the communicator does. Ownership of ``comm``
        stays with the caller.

        Synchronise first if anything may still be in flight: the phases are
        launched on the current stream and this frees memory they address.
        """
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        self._pad_in = None
        # Window first, then the memory behind it: deregister before free.
        #
        # The dev-comm is deliberately left to the communicator, which is also
        # what EpDispatchCombineOp does. Destroying it here and then letting the
        # communicator tear down aborts the process (exit 255, after this op's
        # own work has finished) -- its SDMA queues are comm-scoped, and the
        # queue count is fixed by the first ccoDevCommCreate on a comm anyway.
        # The window is what this exists to release: ~700 MiB at the model shape,
        # against a handful of queues.
        for handle in (self.win, self.mem):
            if handle is not None:
                handle.close()
        self.win = self.mem = None

    def __enter__(self) -> GemmAllReduceOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def pad_rows(self, x: torch.Tensor, m_pad: int) -> torch.Tensor:
        """Zero-extend ``x`` to ``m_pad`` rows, in a buffer reused across calls.

        A GEMM row and a reduce-scatter row both depend only on the same input
        row, so the added rows produce zeros that the caller slices off. Pad
        *before* quantising: that is what keeps the A scale's column-major
        ``[K/128, M]`` layout intact without touching it.

        The returned tensor is a view of a buffer this op reuses, so a later
        ``pad_rows`` call overwrites it. Clone it to keep it.
        """
        if x.dim() != 2:
            raise ValueError(
                f"expected a 2-D [M, K] tensor, got shape {tuple(x.shape)}"
            )
        m, k = x.shape
        if m_pad < m:
            raise ValueError(f"m_pad={m_pad} is smaller than the input's M={m}")
        # Key on dtype and device as well as capacity: reusing a bf16 buffer for
        # an fp32 input would silently round it, and this promises zero-extension
        # and nothing else.
        buf = self._pad_in
        if (
            buf is None
            or buf.shape[0] < m_pad
            or buf.shape[1] != k
            or buf.dtype != x.dtype
            or buf.device != x.device
        ):
            buf = self._pad_in = torch.zeros((m_pad, k), dtype=x.dtype, device=x.device)
        buf = buf[:m_pad]
        buf[:m].copy_(x)
        buf[m:].zero_()
        return buf

    def __call__(
        self,
        a_fp8: torch.Tensor,
        b_preshuffled: torch.Tensor,
        a_scale: torch.Tensor | None = None,
        b_scale: torch.Tensor | None = None,
        *,
        logical_m: int | None = None,
    ) -> torch.Tensor:
        """One fused GEMM + all-reduce; returns a view of the window's output.

        ``a_fp8`` is ``[M, K]`` with ``M`` a multiple of ``world_size *
        block_m`` (see :meth:`padded_m`), ``b_preshuffled`` is ``[N, K]``
        through :func:`preshuffle_b`.

        The scales follow ``quant``:

        ``blockscale``
            ``a_scale`` may be ``[M, K/128]`` (the logical shape, either memory
            order), ``[K/128, M]``, or already flat in physical order -- see
            :func:`_flatten_a_scale`, which is where the distinction is made
            rather than assumed. ``b_scale`` is ``[N/128, K/128]`` row-major.
            Both fp32.

        ``mxfp8``
            ``a_scale`` is what :func:`~mori.ops.gemm_ar.preshuffle_a_scale`
            returns: flat int32, ``M*K/128`` elements, and **only** flat -- the
            packed layout is a permutation inside each 64-row group, so no 2-D
            shape describes it. ``b_scale`` is the ``[N/32, K/32]`` ue8m0 bytes
            K-block major and widened, i.e. ``e.t().contiguous().to(int32)``,
            flat. Both int32.

        ``mxfp8_raw``
            ``a_scale`` is ``[M, K/32]`` and ``b_scale`` ``[N/32, K/32]``, the
            ue8m0 bytes as the quantiser emits them: uint8, row major, 2-D or
            flat.

        ``bf16``
            ``a_fp8`` is BF16 ``[M, K]`` and ``b_preshuffled`` the BF16 weight
            as the checkpoint stores it, ``[N, K]`` row major -- *not* through
            :func:`preshuffle_b`. No scales; pass None.

        ``logical_m`` is the original row count before padding. Pass it when
        using the fitted schedule so chunk selection matches padded_m().
        The result still includes padding; slice it to logical_m if needed.

        The returned tensor aliases the window and is overwritten by the next
        call. Clone it to keep it. One instance is not usable concurrently: the
        window, the kernel cache and the padding buffer are all shared, and the
        phases run on the current stream.
        """
        m = a_fp8.shape[0]
        self._row_plan(m, logical_m)
        self._check_operands(a_fp8, b_preshuffled, a_scale, b_scale, m)
        if self.quant == BF16_QUANT:
            return self._call_bf16(a_fp8, b_preshuffled, m, logical_m)
        if self.quant == "mxfp8_raw":
            a_scale = _flatten_mxfp8_raw_scale(
                "a_scale", a_scale, m, self.k // MXFP8_BLOCK
            )
            b_scale = _flatten_mxfp8_raw_scale(
                "b_scale", b_scale, self.n // MXFP8_BLOCK, self.k // MXFP8_BLOCK
            )
        elif self.quant == "mxfp8":
            a_scale = _flatten_mxfp8_a_scale(a_scale, m, self.k)
        else:
            a_scale = _flatten_a_scale(a_scale, m, self.k // SCALE_BLOCK_K)
        plan = self._compiled(m, logical_m)
        stream = fx.Stream(torch.cuda.current_stream())
        plan.gemm(
            a_fp8.contiguous().view(torch.int8).view(-1),
            b_preshuffled.contiguous().view(torch.int8).view(-1),
            plan.input.view(-1),
            a_scale,
            b_scale.reshape(-1),
            m,
            self.n,
            self.dev_comm.ptr,
            self.win.handle,
            stream=stream,
        )
        for phase in plan.tail:
            phase(self.dev_comm.ptr, self.win.handle, stream=stream)
        return plan.output

    def _call_bf16(self, a, b, m: int, logical_m: int | None) -> torch.Tensor:
        """``__call__`` for ``quant='bf16'``: int16 operand views, no scales."""
        plan = self._compiled(m, logical_m)
        if self._no_scale is None:
            # The BF16 launch keeps the fp8 signature; its scale slots are unread.
            self._no_scale = torch.zeros(1, dtype=torch.int32, device=a.device)
        stream = fx.Stream(torch.cuda.current_stream())
        plan.gemm(
            a.contiguous().view(torch.int16).view(-1),
            b.contiguous().view(torch.int16).view(-1),
            plan.input.view(-1),
            self._no_scale,
            self._no_scale,
            m,
            self.n,
            self.dev_comm.ptr,
            self.win.handle,
            stream=stream,
        )
        for phase in plan.tail:
            phase(self.dev_comm.ptr, self.win.handle, stream=stream)
        return plan.output

    def _check_operands(self, a_fp8, b_preshuffled, a_scale, b_scale, m: int) -> None:
        """Reject what the launch boundary would otherwise reinterpret as bytes.

        ``a_fp8``/``b_preshuffled`` go in as ``int8``, so a bf16 tensor of the
        right shape reaches the kernel and comes back finite and wrong. These
        are all metadata checks -- no device work, nothing that shows in a
        profile.
        """
        if self.mem is None:
            raise RuntimeError(f"this {type(self).__name__} has been closed")
        if self.quant == BF16_QUANT:
            # Reinterpreted as int16 at the launch, so anything but bf16 of the
            # right shape would run and return finite nonsense.
            for name, t, shape in (
                ("a", a_fp8, (m, self.k)),
                ("b", b_preshuffled, (self.n, self.k)),
            ):
                if t.dim() != 2 or tuple(t.shape) != shape:
                    raise ValueError(f"{name} must be {shape}, got {tuple(t.shape)}")
                if t.dtype != torch.bfloat16:
                    raise ValueError(
                        f"quant='bf16' needs {name} in bfloat16, got {t.dtype}"
                    )
                if t.device.type != "cuda":
                    raise ValueError(f"{name} must be on a GPU, got {t.device}")
            if a_scale is not None or b_scale is not None:
                raise ValueError("quant='bf16' takes no scales; pass None")
            return
        kb = self.k // SCALE_BLOCK_K
        for name, t, shape in (
            ("a_fp8", a_fp8, (m, self.k)),
            ("b_preshuffled", b_preshuffled, (self.n, self.k)),
        ):
            if t.dim() != 2 or tuple(t.shape) != shape:
                raise ValueError(f"{name} must be {shape}, got {tuple(t.shape)}")
            if t.dtype not in FP8_DTYPES:
                raise ValueError(
                    f"{name} must be one of {[str(d) for d in FP8_DTYPES]}, got "
                    f"{t.dtype}; the launch reinterprets it as raw bytes, so a "
                    f"wider dtype runs and returns nonsense rather than failing"
                )
            if t.device.type != "cuda":
                raise ValueError(f"{name} must be on a GPU, got {t.device}")
        # mxfp8's scales are ue8m0 exponent bytes read as int32, four packed to
        # an element on A and one per 32x32 block on B. blockscale's are fp32.
        # The dtype is load-bearing on both: the kernel indexes dwords, so a
        # tensor of the right element count in the wrong dtype spans the wrong
        # bytes and returns finite nonsense. mxfp8_raw's are checked where
        # they are flattened, in __call__.
        if self.quant == "mxfp8_raw":
            return
        if self.quant == "mxfp8":
            want_dtype = torch.int32
            sizes = (
                ("a_scale", a_scale, m * self.k // (4 * MXFP8_BLOCK)),
                (
                    "b_scale",
                    b_scale,
                    (self.n // MXFP8_BLOCK) * (self.k // MXFP8_BLOCK),
                ),
            )
        else:
            want_dtype = torch.float32
            sizes = (
                ("a_scale", a_scale, m * kb),
                ("b_scale", b_scale, (self.n // SCALE_BLOCK_K) * kb),
            )
        for name, t, numel in sizes:
            if t.dtype != want_dtype:
                raise ValueError(f"{name} must be {want_dtype}, got {t.dtype}")
            if t.numel() != numel:
                raise ValueError(f"{name} must have {numel} elements, got {t.numel()}")
            if t.device.type != "cuda":
                raise ValueError(f"{name} must be on a GPU, got {t.device}")


class GemmReduceScatterOp(GemmAllReduceOp):
    """Fused GEMM (fp8 or BF16) + reduce-scatter over cco SDMA, for sequence
    parallelism.

    The same pipeline as :class:`GemmAllReduceOp` stopped one phase early: the
    GEMM's epilogue pushes each destination's row band as it is produced, the
    reduce sums my band, and there is no gather. Rank ``r`` gets rows
    ``[r*M/P, (r+1)*M/P)`` of ``sum over ranks of A_r @ B_r.T`` -- the row-band
    split ``torch.distributed.reduce_scatter_tensor`` makes on dim 0, and what a
    sequence-parallel layer keeps after a RowParallelLinear.

    No kernel differs from the all-reduce's. What changes is the order run after
    the GEMM (``fused_rs_order``: drain, reduce, then a barrier-only kernel that
    stands in for the gather's -- see ``build_sdma_phases``) and the returned
    view, which is my band only. The wire options do not apply: the only leg is
    the scatter, which is bf16.

    The window is the all-reduce's, so it still holds a whole ``[m_max, n]``
    output region of which this op writes ``1/P``. Shrinking it changes the
    layout every other region is placed by, and is left for when the memory is
    shown to matter.
    """

    _SPLIT_ORDER = "rs_order"
    _FUSED_ORDER = "fused_rs_order"
    _COLLECTIVE = "reduce-scatter"

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        block_m: int | None = None,
        block_n: int = DEFAULT_BLOCK_N,
        sdma_queues: int = 1,
        quant: str = "blockscale",
        max_shapes: int | None = None,
    ):
        super().__init__(
            comm,
            n=n,
            k=k,
            m_max=m_max,
            block_m=block_m,
            block_n=block_n,
            sdma_queues=sdma_queues,
            quant=quant,
            max_shapes=max_shapes,
        )

    @staticmethod
    def window_bytes_for(
        world_size: int,
        *,
        m_max: int,
        n: int,
        block_m: int | None = None,
        max_shapes: int | None = None,
        k: int | None = None,
        quant: str = "blockscale",
    ) -> int:
        """Symmetric-window bytes an op for this shape will allocate.

        Pass the constructor's ``quant`` (and ``block_m``, if it set one): the
        tile, and so the padding, follows the quant when ``block_m`` is None.
        """
        return GemmAllReduceOp.window_bytes_for(
            world_size,
            m_max=m_max,
            n=n,
            block_m=block_m,
            max_shapes=max_shapes,
            k=k,
            quant=quant,
        )

    def _output_view(self, cfg: ArConfig, m: int) -> torch.Tensor:
        """My reduced row band, ``[m / world_size, n]``."""
        return from_gpu_ptr(
            self.mem.ptr + cfg.output_off + self.rank * cfg.slice_bytes,
            (cfg.slice_rows, self.n),
            torch.bfloat16,
        )

    def __call__(
        self,
        a_fp8: torch.Tensor,
        b_preshuffled: torch.Tensor,
        a_scale: torch.Tensor | None = None,
        b_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One fused GEMM + reduce-scatter; returns a view of my row band.

        Operands are exactly :meth:`GemmAllReduceOp.__call__`'s -- for
        ``quant="bf16"``, BF16 ``a`` and the checkpoint's row-major ``[N, K]``
        BF16 weight, no scales. The result is
        ``[M / world_size, N]``: rows ``rank*M/P`` onward of the summed GEMM. It
        aliases the window and is overwritten by the next call.

        ``M`` has to be a multiple of ``world_size * block_m`` here too, and that
        padding decides where the bands split -- a caller whose own split is over
        the unpadded token count has to pad to this granule before it shards.
        """
        return super().__call__(a_fp8, b_preshuffled, a_scale, b_scale)

    def _row_plan(self, m: int, logical_m: int | None = None) -> _RowPlan:
        # The inherited message points at ``logical_m``, which this op's
        # ``__call__`` does not take: here M itself has to be padded.
        try:
            return super()._row_plan(m, logical_m)
        except ValueError as e:
            if m > self.m_max or logical_m is not None:
                raise
            raise ValueError(
                f"M={m} is not a multiple of world_size*block_m; pad the rows "
                f"to padded_m({m})={self.padded_m(m)} before sharding them"
            ) from e
