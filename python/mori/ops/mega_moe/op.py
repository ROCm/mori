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
"""``MegaMoeOp``: an expert-parallel MoE layer (dispatch, GEMM1 + activation, GEMM2, combine) in one kernel launch over
cco SDMA, gfx950.

Every rank owns ``experts / world_size`` experts. A call takes this rank's tokens, sends each one (quantised once to 1x32
MX fp8) to the ranks of its top-k experts with the copy engines, runs GEMM1 and GEMM2 on the rows that land here, sends
each row back to its token's rank, and returns the top-k weighted sum. The phases overlap inside the launch: GEMM1 tiles
start as their rows land, GEMM2 tiles as GEMM1's finish, and the return's copies leave while GEMM2 computes. See
``README.md``.
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from typing import NamedTuple

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements
from mori.cco import cco as _cco
from mori.tensor_utils import from_gpu_ptr

from . import fused as _fused
from . import gemm1 as _gemm1
from . import gemm2 as _gemm2
from . import route_state as _rs
from ._vendor.gemm_util import GatedAct
from ._vendor.tensor_shim import _run_compiled
from .combine import ReturnLayout, build_combine, fin_words
from .device import align, max_row_tiles, state_words, uniform_i32
from .dispatch import Arena, PrepareLds
from .gemm1_tile import pool_bytes
from .gemm2_tables import Config, cdone_words
from .receive import MERGE_MAX_TOKENS, MergeRule, lds_words
from .shared_bf16 import SITU, SharedBf16
from .shared_mx import SharedMx
from .small import (
    SmallPath,
    peer_ptrs,
    small_cap_rule,
    small_window_bytes,
    small_window_cap,
)
from .tuning import (
    ACT,
    CHUNK_ROWS,
    NAMES,
    SHARED_BF16,
    SHARED_MX,
    Build,
    Builds,
    Layout,
    base_layout,
    small_top,
    tuning,
)
from .weights import MegaMoeWeights

# earlier versions key their kernel cache on the kernel's own source, not on the helpers it calls
if tuple(int(v) for v in flydsl.__version__.split(".")[:2]) < (0, 5):
    raise ImportError(f"MegaMoeOp needs FlyDSL 0.5 or later, got {flydsl.__version__}")

#: rows of each run, at most, that the prepare puts itself, before the last tokens are quantised (whole chunks)
_EARLY_ROWS = 512
#: the head chunks of each run: small, so the first experts' rows land early
_HEAD_ROWS = (32,) * 16
#: return: m-tiles a completion counter covers; rows of a packet with fp8 and bf16 rows (about 20 KB, where a copy
#: engine reaches the link's rate); rows between two progress words of the early combine
_RET_CHUNK = 2
_RET_PKT = (4, 2)
_RET_PROG = 32
#: the receive capacity's padding unit an expert, in rows
_UNIT = 128
#: the widest ``hidden`` whose 128-row GEMM1 tiles fit the LDS
_WIDEST_128 = 7168
_FP8_ROW_GROUP = 32
#: a pass is halved until the return send buffer has room for this many times its rows (fp8, bf16 rows)
_SEND_LEAST = (1, 4)
#: bytes of the return send buffer at least: a word trails its rows by up to 8 packets or 160 KB on each of two queues
_SEND_MIN = 512 << 10
#: per-rank VMM besides the windows: the device communicators (two) and VMM rounding
_VMM_EXTRA = 512 << 20


# --- sizes ----------------------------------------------------------------------------------------


class _ReceiveTables(NamedTuple):
    """The receiver's expert-major tables the layout writes, GEMM1 reads and GEMM2 reads back."""

    nvm: int
    tile_expert: torch.Tensor
    num_valid: torch.Tensor
    srcmap: torch.Tensor
    wts: torch.Tensor
    expert_tile_end: torch.Tensor
    out: torch.Tensor
    out_scale: torch.Tensor


def _row_bytes(hidden: int, b16: bool) -> int:
    """Bytes of one return row: bf16, or fp8 with one e8m0 scale per 32 values."""
    return 2 * hidden if b16 else hidden + hidden // _FP8_ROW_GROUP


def _send_room(shape: Layout, max_tok: int, b16: bool) -> int:
    """Rows of ``S`` that fit beside ``R``: under 2 GiB, or 4 GiB with bf16 rows (their byte offsets are unsigned)."""
    rb = _row_bytes(shape.hidden, b16)
    return (
        ((1 << (32 if b16 else 31)) - 1 - align(max_tok * shape.topk, _UNIT) * rb)
        // rb
        // 128
        * 128
    )


def _receive_rows(shape: Layout, max_tok: int) -> int:
    """Expert-major rows a rank can receive in one pass: every (source token, k), and the padding of each expert's rows to
    whole m-tiles."""
    return shape.world * max_tok * shape.topk + (shape.epr + 2) * _UNIT


def _receive_tables(shape: Layout, max_tok: int, device) -> _ReceiveTables:
    nvm = _receive_rows(shape, max_tok)
    blocks = -(-nvm // 32)
    i32 = dict(dtype=torch.int32, device=device)
    scales = align(nvm, 256) * align(shape.inter // 32, 8)
    return _ReceiveTables(
        nvm=nvm,
        tile_expert=torch.zeros(blocks, **i32),
        num_valid=torch.zeros(2, **i32),
        srcmap=torch.zeros(nvm, **i32),
        wts=torch.zeros(nvm, dtype=torch.float32, device=device),
        expert_tile_end=torch.zeros(shape.epr, **i32),
        out=torch.zeros((nvm, shape.inter), dtype=torch.float8_e4m3fn, device=device),
        out_scale=torch.zeros(scales + shape.inter, dtype=torch.uint8, device=device),
    )


def _return_layout(shape: Layout, max_tok: int, send_slack: float, b16: bool) -> tuple[ReturnLayout, int]:  # fmt: skip
    """The return window ``[ S | R | inv | flags | done | counter ... ]`` and the byte offset of
    ``comb_inp`` behind it (the rows past the end of ``S``)."""
    slot_cap = max_tok * shape.topk
    least = -(-_SEND_MIN // _row_bytes(shape.hidden, b16))
    send_rows = align(max(int(slot_cap * send_slack), least), _UNIT)
    send_rows = min(send_rows, _send_room(shape, max_tok, b16))
    lay = ReturnLayout(
        shape.world,
        send_rows,
        align(slot_cap, _UNIT),
        _row_bytes(shape.hidden, b16),
        slot_cap,
    )
    lay.check()
    return lay, -(-lay.total_bytes // 256) * 256


def _dispatch_arena(shape: Layout, max_tok: int) -> Arena:
    a = Arena(shape.world, max_tok, shape.hidden, CHUNK_ROWS, shape.topk, shape.epr, 1, _HEAD_ROWS)  # fmt: skip
    early = 1  # whole chunks within _EARLY_ROWS, at least one
    while a.bound(early + 1) <= _EARLY_ROWS:
        early += 1
    return dataclasses.replace(a, early_chunks=early)


def _tiles_fit(arena: Arena, tile_m: int) -> bool:
    """Whether the tile scheduler's tables for the receive capacity fit the comm workgroup's LDS pool (that of GEMM1's narrow
    tiles, the smallest)."""
    npes, epr = arena.npes, arena.experts_per_rank
    n = lds_words(-(-arena.max_routes // tile_m), npes * epr, tile_m == 128)
    return 4 * n <= pool_bytes(tile_m, 256)


def _pass_tok(shape: Layout, max_tok: int, b16: bool) -> int:
    """Tokens per rank one pass of the kernel serves: ``max_tok``, halved until GEMM1's tile table fits
    at 128-row tiles, the dispatch window and GEMM1's output (``inter`` 0: not checked, an upper bound) each stay under
    2 GiB (32-bit buffer offsets), and the return send buffer has room beside ``R`` for ``_SEND_LEAST`` times the pass's
    rows. A call of more tokens runs as several passes (MiniMax M3 on 8 ranks: 16384).
    """
    while max_tok > 16:
        a = _dispatch_arena(shape, max_tok)
        if (
            _tiles_fit(a, 128)
            and a.total_bytes < 1 << 31
            and _receive_rows(shape, max_tok) * shape.inter < 1 << 31
            and _send_room(shape, max_tok, b16)
            >= _SEND_LEAST[b16] * max_tok * shape.topk
        ):
            break
        max_tok //= 2
    return max_tok


def _check_links(dev_comm, world: int) -> None:
    """Every rank is in this rank's address space, with an SDMA queue to each."""
    if dev_comm.lsa_size != world:
        raise RuntimeError(
            f"MegaMoeOp needs every rank in one LSA domain (one node); lsa_size={dev_comm.lsa_size}, world_size={world}"
        )
    if dev_comm.sdma_num_queue < 1:
        raise RuntimeError(
            "MegaMoeOp needs an SDMA queue per peer but the communicator has none: "
            "build mori with BUILD_CCO_SDMA=ON and set MORI_ENABLE_SDMA=1"
        )


def _power_of_two(m_max: int) -> int:
    if m_max < 1 or m_max & (m_max - 1):
        raise ValueError(f"m_max must be a power of two, got {m_max}")
    return m_max


# --- the kernels ----------------------------------------------------------------------------------


@functools.cache
def _build_probe(rank: int, world_size: int):
    """Self-test kernel: wave ``p`` puts 64 bytes from this rank's window to peer ``p``'s, at
    ``dst + 64 * rank``, and waits for the copy (no signal)."""
    import mori.cco.device.flydsl as cco

    @flyc.kernel(name=f"mega_moe_probe_r{rank}", known_block_size=[512, 1, 1])
    def probe(dev_comm: fx.Int64, win: fx.Int64, src: fx.Int64, dst: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        wave = uniform_i32(tid // fx.Int32(64))
        if (
            (wave < fx.Int32(world_size))
            & (wave != fx.Int32(rank))
            & (lane == fx.Int32(0))
        ):
            sdma = cco.DevComm(dev_comm).sdma()
            sdma.put(
                wave,
                win,
                dst + fx.Int64(64 * rank),
                win,
                src,
                fx.Int64(64),
                0,
                coop=cco.CoopScope.THREAD,
                local_signal=False,
                remote_signal=False,
            )
            sdma.quiet(wave)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        win: fx.Int64,
        src: fx.Int64,
        dst: fx.Int64,
        stream: fx.Stream,
    ):
        probe(dev_comm, win, src, dst).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch


class MegaMoeOp:
    """An EP MoE layer in one launch: SDMA dispatch, GEMM1 (+ activation), GEMM2 and SDMA combine.

    Weights are MX fp4 (1x32 e8m0 scales), activations are quantised to 1x32 MX fp8 inside
    the layer (a8w4); the output is bf16. One instance serves any token count from 0 to ``m_max``
    per rank, and every MoE layer of a shape: the weights can be bound at construction or passed per
    call. It owns two cco windows, three with the small path, which cannot grow.

    Two paths, chosen by the call's EP-wide token bound (``max_tokens``, else ``m_max``): the big path, and for decode, on
    MiniMax M3, DeepSeek V4.1 Flash, V4 Pro and Kimi K3, the small path (see ``small``).

    Collective: every rank constructs it with the same shape and calls it the same number of
    times, in the same order, with the same layer's ``expert_weights`` in a given call (a
    mismatch gives wrong output, silently). Every rank needs its own token count only (it may
    differ per rank, and may be 0). Without ``out=`` the result aliases the operator's buffer and
    the next call overwrites it.

    Experts: ids are physical expert slots. Rank ``r`` owns ``[r * experts / world, (r + 1) *
    experts / world)``, and its weights hold exactly those, in order. With EPLB or redundant
    experts, the caller maps logical ids to physical slots before the call, and ``experts`` is
    the physical count: at most 128 a rank, whose W1 (``experts / world * inter * hidden`` bytes) stays
    under 2 GiB.

    Concurrency: calls on one instance must not overlap, and neither may calls of two instances
    on different streams (each call is a persistent grid that waits for the peers' grids), so
    two-batch overlap of two layer calls is not possible. A kernel that waits on this one must
    not run at the same time either.

    Failure: the kernel waits for its peers without a time limit. If a rank raises before its
    launch (a refused input, an OOM) or dies, the other ranks wait in the kernel for good, and
    nothing recovers the communicator: treat an exception from a call as fatal for the
    communicator.

    SDMA queues: the op creates two device communicators that ask for two SDMA queues per peer, one on each
    engine of the peer's link. Large calls on some layouts return rows over both; with one
    queue, or both on one engine (a driver that needs ``MORI_SDMA_ALIGN_DEVICE_DOORBELL=1``), they use one. A
    communicator's queue count is fixed by the first device communicator that asks for queues.
    """

    # fmt: off
    def __init__(self, comm, *, experts: int, topk: int, hidden: int, inter: int, m_max: int,
                 expert_weights: MegaMoeWeights | None = None, act: str = "silu", swiglu_limit: float | None = None,
                 swiglu_alpha: float = 1.702, situ_beta: float | None = None, situ_linear_beta: float | None = None,
                 comb_rows: str = "bf16", shared_inter: int = 0, shared_hidden: int = 0,
                 small: int | None = None, send_slack: float = 4.0):
        # fmt: on
        """
        ``experts``, ``topk``, ``hidden``, ``inter``: the layer's shape; ``experts`` over all ranks.

        ``m_max``: the most tokens a rank passes in one call, a power of two up to 32768; the windows are sized for it.
        Past what one pass of the kernel holds (MiniMax M3 on 8 ranks: 16384) a call runs as several passes.

        ``expert_weights``: this rank's experts, as :func:`mori.ops.mega_moe.preshuffle_weights` returns them, bound to
        the instance; ``None``: every call passes its layer's.

        ``act``: GEMM1's gated activation, compiled into the kernels:

        - ``"silu"``: ``silu(gate) * up``;
        - ``"swigluoai"`` (MiniMax M3): ``gate * sigmoid(swiglu_alpha * gate) * (up + 1)``, needs a ``swiglu_limit``;
        - ``"situv2"`` (Kimi K3): ``situ_beta * tanh(gate / situ_beta) * sigmoid(gate) * situ_linear_beta * tanh(up /
          situ_linear_beta)``, needs both betas (the config's ``activation_situ_beta`` / ``activation_situ_linear_beta``:
          4 and 25) and takes no ``swiglu_limit``.

        ``swiglu_limit``: ``L > 0`` clamps the gate above at ``L`` and up to ``[-L, L]`` first; ``None``: no clamp.

        ``comb_rows``: the format of the expert rows on their way back. ``"bf16"``: each row ``bf16(f32(row) *
        f32(weight))``, summed in f32 in top-k slot order and rounded once. ``"fp8"``: 1x32 MX fp8, half the bytes; on
        the small path only DeepSeek V4 sends fp8, from a rank that receives many rows.

        ``shared_inter``: the layer's shared expert is computed in the same launch and added: the call returns
        ``bf16(f32(routed) + f32(shared))``, both rounded to bf16 first. Needs ``shared_inter == inter``, a
        ``swiglu_limit``, MiniMax M3, DeepSeek V4.1 Flash or V4 Pro with its activation, and ``expert_weights.shared``
        (:func:`mori.ops.mega_moe.preshuffle_shared_weights`). It gives the bits of AITER's dense path but at the token
        counts where that path's K order is one the fused tiles do not have (``shared_dense`` of a call). 0: routed only.

        ``shared_hidden`` (Kimi K3: 7168, with ``shared_inter=6144``): the shared expert reads and writes the full hidden
        states, not the routed experts' latent ones: a call takes ``shared_x=`` and returns ``(routed, shared)``.

        ``small``: the small path's capacity in tokens a rank; it adds a third window. ``None``: what the layout's calls
        need, where it is supported (gfx950 with 256 CUs, uncached cco windows, one of the models above with its activation
        and ``swiglu_limit``), else off; ``0``: off; ``256`` / ``512`` / ``1024``: that many, ``ValueError`` where it is not
        supported (Kimi K3's shared expert: 1024). With ``m_max`` up to 512 it takes every call within the capacity; above,
        only those with a bound up to where the big path is faster (``small_to`` in ``tuning.py``).

        ``send_slack``: big path: the return send buffer holds this many times the rows of a pass, as far as 32-bit offsets
        allow, and at least 512 KB; rows past it take a slower path (CU stores into the token rank's window).

        Every rank must pass the same arguments. Ranks that differ in ``m_max``, ``small``, ``comb_rows``, ``send_slack`` or
        the shared expert get a ``ValueError`` here; a rank whose own arguments are refused raises alone."""
        self.state = self._small = self.mem = self.win = None
        self._kernels: dict[tuple, object] = {}
        self.record = self._stats = None  # _keep_records
        self._combines: dict[tuple, object] = {}
        self._warned = False  # that a rank fuses rows in another order than the dense kernels
        self.comm, self.rank, self.world_size = comm, comm.rank, comm.nranks
        self.device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(self.device)
        self.num_cu = props.multi_processor_count
        self._check_shape(experts, topk, hidden, inter, m_max)
        if not send_slack > 0:
            raise ValueError(f"send_slack must be > 0, got {send_slack}")
        self._check_act(act, swiglu_limit, swiglu_alpha, situ_beta, situ_linear_beta)
        if comb_rows not in ("fp8", "bf16"):
            raise ValueError(f"comb_rows must be 'fp8' or 'bf16', got {comb_rows!r}")
        self.comb_rows, self._b16 = comb_rows, comb_rows == "bf16"
        self._check_shared(int(shared_inter or 0), int(shared_hidden or 0))

        # tokens of one pass (at least 16 rows of window)
        shape = self.shape
        self.max_tok = _pass_tok(shape, max(16, m_max), self._b16)
        arena = _dispatch_arena(shape, self.max_tok)
        prepare_lds = PrepareLds(arena, self.num_cu - 1).size
        if not _tiles_fit(arena, 128) or prepare_lds > pool_bytes(128, 256):
            raise ValueError(
                f"m_max={m_max} is too large for topk={topk}, hidden={hidden} on {self.world_size} ranks: "
                "its tables do not fit in LDS"
            )
        # 64-row tiles while their table takes at most 2 * hidden bytes; narrow ones where the XCD lists hold their
        # column tiles (at most 32) and their LDS pool the prepare
        fits64 = _tiles_fit(arena, 64) and 4 * lds_words(-(-arena.max_routes // 64)) <= 2 * hidden
        fits_narrow = 2 * inter <= 32 * 256 and prepare_lds <= pool_bytes(64 if fits64 else 128, 256)
        self.comb_blocks = 2 * self.num_cu
        uncached = _cco.window_uncached()
        self._choose = Builds(
            shape, self._b16, m_max=m_max, max_tok=self.max_tok, num_cu=self.num_cu, comb_blocks=self.comb_blocks,
            fits64=fits64, fits_narrow=fits_narrow, merge_to=MERGE_MAX_TOKENS, uncached=uncached,
            shared=bool(self.shared_inter),
        )  # fmt: skip
        if hidden > _WIDEST_128 and m_max >= self._choose.tile128_from:
            raise ValueError(
                f"hidden={hidden}: above {_WIDEST_128} only on an instance whose calls all run 64-row GEMM1 tiles (m_max up "
                f"to 1024), got m_max={m_max}"
            )
        # the combine that sums a token once its rows landed (no acquire: uncached windows)
        early = self._choose.tuning.early_combine
        early = not self._b16 if early is None else early
        self._early_combine = early and topk >= 4 and uncached

        # the small path's capacity (0: off) and the largest max_tokens it serves
        shared = bool(self.shared_inter or self.shared_hidden)
        self._small_cap = small_cap_rule(
            small, shape, m_max=m_max, b16=self._b16, shared=shared, act=act, swiglu_limit=self.swiglu_limit or 0.0,
            arch=props.gcnArchName.split(":")[0], num_cu=self.num_cu, uncached=uncached,
        )  # fmt: skip
        self._small_top = min(self._small_cap, small_top(shape, self._b16, shared, m_max))

        try:
            self._allocate(arena, send_slack)
            self._weights = expert_weights and self._bind(expert_weights)
            torch.cuda.synchronize()  # a copy _bind made is there for a call on any stream
        except Exception:
            self.close()
            raise

    # --- the constructor's checks -------------------------------------------------------------------

    def _check_shape(self, experts, topk, hidden, inter, m_max) -> None:
        world = self.world_size
        if not 2 <= world <= 8:
            raise ValueError(f"MegaMoeOp needs 2-8 ranks in one node, got {world}")
        if min(experts, hidden, inter) < 1:
            raise ValueError(f"experts, hidden and inter must be positive, got {experts}, {hidden}, {inter}")
        if experts % world:
            raise ValueError(f"experts={experts} must divide evenly over {world} ranks")
        epr = experts // world
        if epr > 128:
            raise ValueError(f"at most 128 experts per rank, got {epr} ({experts} on {world} ranks)")
        # the B loaders' byte offsets are signed 32-bit
        if epr * inter * hidden >= 1 << 31:
            raise ValueError(f"{epr} experts per rank: their W1 ({epr * inter * hidden} B) is 2 GiB or more")
        if not 1 <= topk <= 16:
            raise ValueError(f"topk must be in [1, 16], got {topk}")
        # GEMM1 loads a row's scales in 16-byte units (512 values); the XCD lists hold inter's column tiles
        if hidden % 512 or hidden > 8192:
            raise ValueError(f"hidden must be a multiple of 512 up to 8192, got {hidden}")
        if inter % 256 or inter > 8192:
            raise ValueError(f"inter must be a multiple of 256 up to 8192, got {inter}")
        if _power_of_two(m_max) > 1 << 15:
            raise ValueError(f"m_max must be at most {1 << 15}, got {m_max}")
        if self.num_cu > 256:
            raise ValueError(f"at most 256 CUs, got {self.num_cu}")
        self.shape = Layout(world, epr, hidden, inter, topk)
        self.experts, self.epr, self.topk = experts, epr, topk
        self.hidden, self.inter, self.m_max = hidden, inter, m_max

    def _check_act(self, act, limit, alpha, beta, linear_beta) -> None:
        betas = (beta, linear_beta)
        if limit is not None and not limit > 0:
            raise ValueError(f"swiglu_limit must be None (no clamp) or > 0, got {limit}")
        if act not in ("silu", "swigluoai", "situv2"):
            raise ValueError(f"act must be 'silu', 'swigluoai' or 'situv2', got {act!r}")
        if act == "swigluoai" and limit is None:
            raise ValueError("swigluoai requires a swiglu_limit")
        if act == "situv2" and (limit is not None or not all(b is not None and b > 0 for b in betas)):
            raise ValueError(
                f"situv2 needs situ_beta > 0 and situ_linear_beta > 0 and takes no swiglu_limit, got {betas} and {limit}"
            )
        if act != "situv2" and betas != (None, None):
            raise ValueError(f"situ_beta / situ_linear_beta are for act='situv2', got act={act!r}")
        self.act, self.swiglu_alpha = act, float(alpha)
        self.swiglu_limit = None if limit is None else float(limit)
        self.situ_betas = tuple(float(b) for b in betas) if act == "situv2" else None

    def _check_shared(self, inter: int, hidden: int) -> None:
        """Sets ``shared_inter`` (a term of the sum) or ``shared_hidden`` (a second output, ``shared_inter`` 0)."""
        self.shared_inter, self.shared_hidden = inter, hidden
        self._second_inter = 0
        if hidden:
            if SHARED_BF16.get(base_layout(self.shape)) != (hidden, inter) or self.situ_betas != SITU:
                names = ", ".join(
                    f"{NAMES[k]} (shared_hidden={h}, shared_inter={i})"
                    for k, (h, i) in SHARED_BF16.items()
                )
                raise ValueError(
                    f"shared_hidden={hidden}, shared_inter={inter}: a shared expert on the full hidden states is for "
                    f"{names} with act='situv2' and betas {SITU} only, got {self.shape}, {self.act!r}, {self.situ_betas}"
                )
            self.shared_inter, self._second_inter = 0, inter
        elif inter:
            if self.act == "situv2":
                raise ValueError(
                    f"shared_inter={inter}: Kimi K3's shared expert takes the full hidden states and is added after the "
                    "routed sum's norm and up-projection: pass shared_hidden=7168 too, for a second output"
                )
            base = base_layout(self.shape)
            if base not in SHARED_MX:
                raise ValueError(
                    f"shared_inter={inter}: the fused shared expert supports {', '.join(NAMES[k] for k in SHARED_MX)} "
                    f"only, got {self.shape}"
                )
            want = ACT[base]
            if inter != self.inter or self.swiglu_limit is None or self.act != want:
                raise ValueError(
                    f"shared_inter={inter}: the shared expert needs shared_inter == inter ({self.inter}), act={want!r} "
                    f"and a swiglu_limit > 0, got act={self.act!r}, swiglu_limit={self.swiglu_limit}"
                )

    # --- the constructor's allocations ----------------------------------------------------------------

    def _allocate(self, arena: Arena, send_slack: float) -> None:
        """The windows, device communicators and buffers. Collective."""
        comm, shape, world = self.comm, self.shape, self.world_size
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = 2
        # the return's device communicator: its signals apart from the dispatch's
        self.dev_comm = comm.create_dev_comm(reqs)
        _check_links(self.dev_comm, world)  # _agree reads the peers' memory
        # the return window, with comb_inp behind it
        self.layout, self.off_comb = _return_layout(shape, self.max_tok, send_slack, self._b16)
        self._agree()  # before anything the ranks' arguments size
        dispatch_comm = comm.create_dev_comm(reqs)
        _check_links(dispatch_comm, world)
        self.state = _gemm1.State(comm, dispatch_comm, arena, self.num_cu, self.device)
        a = arena
        self.window = from_gpu_ptr(self.state.mem.ptr, (2 * a.n_rows, a.row_bytes), torch.uint8)
        self.tables = _receive_tables(shape, self.max_tok, self.device)

        lay = self.layout
        self.mem = comm.alloc_mem(self.off_comb + lay.slot_cap * lay.row_bytes)
        self.win = comm.register_window(self.mem.ptr, self.mem.size)
        from_gpu_ptr(self.mem.ptr, (self.mem.size,), torch.uint8).zero_()
        # the return's queues a peer: a second one helps only on the link's other engine
        self._ret_queues = 2 if self.dev_comm.sdma_num_queue >= 2 and self.dev_comm.sdma_paired_engines else 1
        i32 = dict(dtype=torch.int32, device=self.device)
        # -1: no row for this slot; the combine puts it back after reading
        self.inv = from_gpu_ptr(self.mem.ptr + lay.off_inv, (lay.slot_cap,), torch.int32)
        self.inv.fill_(-1)
        # each peer's comb_inp: GEMM2 stores rows past the end of S there
        p2p = peer_ptrs(self.dev_comm, self.mem.ptr + self.off_comb, world)
        self.p2p_comb = torch.tensor(p2p, dtype=torch.int64, device=self.device)
        p2p_pc = peer_ptrs(self.state.dev_comm, self.state.mem.ptr + a.off_phys_cnt, world)
        self.p2p_phys_cnt = torch.tensor(p2p_pc, dtype=torch.int64, device=self.device)
        self._rs_ids_buf = torch.empty((self.m_max, self.topk), dtype=torch.int32, device=self.device)
        self._route_update: dict = {}
        self.decode_sbm: int = int(tuning(self.shape, self._b16).decode_sbm)
        self.cdone = torch.zeros(cdone_words(self.tables.nvm), **i32)
        # [rows past the end of S, rows outside their cell's run], read by stats()
        self.row_stats = torch.zeros(2, **i32)
        # the combine's blocks-done counters: a line per 32 blocks, then the top one
        n_fin = fin_words(self.comb_blocks)
        # by whether the combine is the active blocks' (it zeroes them; the other one counts modulo)
        self.combine_fin = {act: torch.zeros(n_fin, **i32) for act in (False, True)}
        self.out = torch.empty(max(self.max_tok, self.m_max) * self.hidden, dtype=torch.bfloat16, device=self.device)
        # the row tiles' ready counters, over the rows this rank receives; every call leaves them zero
        wide = bool(self._choose.wide)
        self.max_row_tiles = max_row_tiles(self.tables.nvm, self.epr, 128 if wide else 256)
        self.row_tiles = torch.zeros(state_words(self.max_row_tiles), **i32)
        self.hbar = torch.zeros(_fused.hbar_words(self.num_cu), **i32)
        # the shared expert's part on the big path: a term of the sum, or a second output (on both paths)
        self._mx = self._second = None
        if self.shared_hidden:
            self._second = SharedBf16(
                hidden=self.shared_hidden, inter=self._second_inter, m_max=self.m_max, rows=self.max_tok,
                num_cu=self.num_cu, device=self.device,
            )  # fmt: skip
        if self.shared_inter:
            self._mx = SharedMx(
                shape, act=self.act, swiglu_limit=self.swiglu_limit, swiglu_alpha=self.swiglu_alpha,
                max_tok=self.max_tok, num_cu=self.num_cu, device=self.device,
            )  # fmt: skip
        self._keep_records()
        if self._small_cap:
            try:
                self._small = SmallPath(self, self._small_cap)
            except RuntimeError as e:
                mib = small_window_bytes(self.shape, self._small_cap) >> 20
                raise RuntimeError(
                    f"the small path (a {mib} MiB window) failed: {e}. "
                    "Size the VMM with vmm_bytes_for(..., small=), or pass small=0"
                ) from e
        self._tabs = {act: self._make_table(act) for act in (False, True)}
        torch.cuda.synchronize()
        comm.barrier()

    def _agree(self) -> None:
        """The arguments every rank must pass alike, exchanged in a window of one size on every rank; raises on every
        rank, naming the ones that differ."""
        pairs = (
            ("small=", self._small_cap),
            ("comb_rows=", int(self._b16)),
            ("m_max=", self.m_max),
            ("the pass size", self.max_tok),
            ("send_slack= (rows)", self.layout.send_rows),
            ("shared_inter=", int(bool(self.shared_inter))),
            ("shared_hidden=", self.shared_hidden),
        )
        mem = self.comm.alloc_mem(256)
        win = self.comm.register_window(mem.ptr, mem.size)
        try:
            mine = from_gpu_ptr(mem.ptr, (len(pairs),), torch.int32)
            mine.copy_(torch.tensor([w for _, w in pairs], dtype=torch.int32, device=self.device))
            torch.cuda.synchronize()
            self.comm.barrier()
            peers = peer_ptrs(self.dev_comm, mem.ptr, self.world_size)
            got = [from_gpu_ptr(p, (len(pairs),), torch.int32).tolist() for p in peers]
            self.comm.barrier()
        finally:
            win.close()
            mem.close()
        bad = [i for i in range(len(pairs)) if len({g[i] for g in got}) != 1]
        if bad:
            diff = "; ".join(f"{pairs[i][0]}: {[g[i] for g in got]}" for i in bad)
            raise ValueError(f"ranks disagree on {diff} (per rank): set them alike on every rank")

    # --- sizing -------------------------------------------------------------------------------

    @staticmethod
    def window_bytes_for(world_size: int, *, experts: int, topk: int, hidden: int, m_max: int, inter: int | None = None,
                         comb_rows: str = "bf16", shared_inter: int = 0, shared_hidden: int = 0,
                         small: int | None = None, send_slack: float = 4.0) -> int:  # fmt: skip
        """Bytes of the windows the constructor allocates with the same arguments; an upper bound without ``inter``.
        ``shared_inter`` and ``shared_hidden`` change nothing: the shared expert's buffers are ordinary device memory. To
        size the communicator, use :meth:`vmm_bytes_for`."""
        shape = Layout(world_size, experts // world_size, hidden, inter or 0, topk)
        b16 = comb_rows == "bf16"
        max_tok = _pass_tok(shape, max(16, _power_of_two(m_max)), b16)
        lay, off_comb = _return_layout(shape, max_tok, send_slack, b16)
        shared = bool(shared_inter or shared_hidden)
        sw = small_window_bytes(shape, small_window_cap(small, shape, m_max, b16, shared))
        return _dispatch_arena(shape, max_tok).total_bytes + off_comb + lay.slot_cap * lay.row_bytes + sw

    @staticmethod
    def vmm_bytes_for(world_size: int, **size) -> int:
        """The ``per_rank_vmm`` for ``Communicator.init`` that one instance needs: its windows
        (:meth:`window_bytes_for`, the same arguments) plus its device communicators' resource windows and the rounding
        of each allocation to the VMM granularity. Add the needs of every other operator alive on the
        same communicator."""
        return MegaMoeOp.window_bytes_for(world_size, **size) + _VMM_EXTRA

    # --- call records -------------------------------------------------------------------------

    def _keep_records(self) -> None:
        """With the traffic metrics on, a record of every call (``mori/metrics/call_record.hpp``). ``record``: the block's
        address, its layout's world size, the sampled tokens; the kernels are built for it."""
        from mori import cpp

        if not cpp.metrics_enabled():
            return
        raw = getattr(self.comm, "_raw", None)
        stats = cpp.EpTrafficStats(
            rank=self.rank, world_size=self.world_size, gpu_per_node=self.world_size, impl="mega_moe", kernel="mega_moe",
            peers=raw.pe_identities() if hasattr(raw, "pe_identities") else [], topk=self.topk,
            sampled_tokens=cpp.metrics_ep_tokens(), experts=self.epr,
        )  # fmt: skip
        if stats.device_ptr:
            self._stats = stats
            self.record = (stats.device_ptr, (self.epr + 1) // 2, cpp.metrics_ep_tokens())

    def call_records(self, since: int = 0) -> dict | None:
        """The latest finished calls (big path: passes), oldest first, as numpy columns; ``None`` unless the traffic metrics
        are on (``MORI_METRICS_ENABLE=1``). ``since``: only calls after this ``seq``. A row a call: ``seq``, ``layer`` (the
        call's ``layer_id``), ``tokens`` of this rank, ``start_us`` and ``us``, ``rows`` (token rows of each of this rank's
        experts) and, with ``MORI_METRICS_EP_TOKENS=n``, ``experts``: the expert ids of n of its tokens. Reads host memory
        only; a call is there once the next one has started."""
        if self._stats is None:
            return None
        from ..dispatch_combine_v2._call_record import layer_columns

        return layer_columns(
            self._stats.records(since), self.epr, self.topk, self.record[2], self._stats.ticks_per_second
        )

    # --- builds -------------------------------------------------------------------------------

    def _combine(self, active_only: bool, loads_first: bool):
        """The combine of the blocks that own a token, or of all (``loads_first``: :class:`.tuning.Build`'s)."""
        slots_once = self._choose.all_loads_first or loads_first and not active_only
        key = active_only, slots_once
        if key not in self._combines:
            self._combines[key] = build_combine(
                layout=self.layout, rank=self.rank, hidden=self.hidden, topk=self.topk, blocks=self.comb_blocks, b16=self._b16,
                active_only=active_only, slots_once=slots_once,
                early=self._early_combine and slots_once and not active_only, shared_out=bool(self.shared_inter),
                queues=self._ret_queues,
            )  # fmt: skip
        return self._combines[key]

    def _kernel(self, b: Build, fp4: bool, second):
        """The launcher of build ``b``. ``fp4``: with the MX shared expert's phase for MXFP4 weights; ``second``: with the
        BF16 one's (:meth:`SharedBf16.phase`'s key)."""
        key = b, fp4, second
        k = self._kernels.get(key)
        if k is not None:
            return k
        rule = None
        if b.merge:
            m = self._choose.merge
            # a deferred row leaves as bf16: with fp8 rows it takes two places of S
            rule = MergeRule(
                rows=b.merge, send_rows=self.layout.send_rows, places=1 if self._b16 else 2,
                deferred_at=self.state.deferred_at, link_at=self.state.link_at, share=m.share,
                all_rows=m.all_from * self.topk, to_one=round(64 * (1 - (1 - 1 / self.world_size) ** self.topk)),
            )  # fmt: skip
        act = GatedAct(act=self.act, swiglu_limit=self.swiglu_limit or 0.0, swiglu_alpha=self.swiglu_alpha,
                       situ_betas=self.situ_betas)  # fmt: skip
        row_tiles = self.row_tiles.data_ptr(), self.max_row_tiles
        gemm1 = _gemm1.build(
            self.state.arena, b, rank=self.rank, inter=self.inter, num_cu=self.num_cu, act=act, merge=rule,
            row_tiles=row_tiles, return_chunk=_RET_CHUNK,
        )  # fmt: skip
        combine = self._combine(b.act_combine, b.loads_first)
        gemm2 = _gemm2.build(Config(
            self.shape, b, rank=self.rank, num_cu=self.num_cu, max_tok=self.max_tok,
            out_rows=align(self.tables.nvm, 256), layout=self.layout, b16=self._b16,
            row_tiles=row_tiles, chunk_tiles=_RET_CHUNK, pkt_rows=_RET_PKT[int(self._b16)],
            prog_rows=_RET_PROG if combine.storage else 0,  # the early combine alone reads the progress words
            dual=b.both_engines and self._ret_queues == 2, queues=self._ret_queues, merge=rule,
            prologue_claims=self._choose.merge is not None and self._choose.merge.prologue_claims,
            places=self.state.places_at(bool(b.early[0])) if b.spread else (0, 0),
        ))  # fmt: skip
        shared = self._mx.phase(fp4) if self._mx else self._second.phase(second) if second else None
        launch = _fused.compile_fused(
            gemm1, gemm2, combine, num_cu=self.num_cu, rank=self.rank, row_tiles=row_tiles, shared=shared,
            record=self.record,
        )  # fmt: skip
        self._kernels[key] = launch
        return launch

    def _make_table(self, active: bool) -> torch.Tensor:
        """GEMM2's and the combine's scalars, the int64 table the kernel reads behind its GEMM1 phase (``fused.G2_TAB``),
        one per combine done counter. Built once: the kernel writes the two per-call entries (``c_out``, ``c_tokens``)
        from its arguments."""
        t = self.tables
        vals = dict(
            tile_end=t.expert_tile_end.data_ptr(), srcmap=t.srcmap.data_ptr(),
            weights=t.wts.data_ptr(), num_valid=t.num_valid.data_ptr(),
            counts=self.state.return_table.data_ptr(), send_base=self.mem.ptr, dev_comm=self.dev_comm.ptr,
            win=self.win.handle, cdone=self.cdone.data_ptr(), stats=self.row_stats.data_ptr(),
            c_inv=self.inv.data_ptr(), c_out=0, c_comb_inp=self.mem.ptr + self.off_comb,
            c_fin=self.combine_fin[active].data_ptr(), c_tokens=0,
        )  # fmt: skip
        return torch.tensor([int(vals[k]) for k in _fused.G2_TAB], dtype=torch.int64, device=self.device)

    # --- the call -----------------------------------------------------------------------------

    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, *,
                 expert_weights: MegaMoeWeights | None = None, max_tokens: int | None = None,
                 out: torch.Tensor | None = None, shared_dense=None, shared_x: torch.Tensor | None = None,
                 shared_out: torch.Tensor | None = None, route: _rs.RouteState | None = None,
                 stream: torch.cuda.Stream | None = None, layer_id: int = 0) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """One layer call. Collective: every rank calls, in the same order, with the same layer.

        ``x`` bf16 ``[T, hidden]``, ``topk_weights`` fp32 ``[T, topk]`` and ``topk_ids`` int32
        ``[T, topk]`` (global expert ids; ``-1`` = no expert: the slot adds nothing, a token of only
        ``-1`` gets zeros; ids >= ``experts`` are undefined; a token's other ids are distinct, only the big path takes
        repeated ones), ``0 <= T <= m_max``, all contiguous and on the
        instance's device, which must be the current device. ``T`` may differ per rank (0 included). Returns bf16
        ``[T, hidden]``: the top-k weighted sum of the experts' outputs (a ``routed_scaling_factor`` must be folded
        into ``topk_weights``), plus the shared expert (``shared_inter``, or ``shared_dense``); with ``shared_hidden`` the
        tuple ``(routed, shared)``.

        ``expert_weights``: this call's layer (:func:`preshuffle_weights`), instead of the bound
        one; every rank passes the same layer.

        ``max_tokens``: the largest T any rank passes in this call, the same on every rank
        (``T <= max_tokens <= m_max``; a rank passing another value hangs the call). ``None`` stands for
        ``m_max``. It picks the path and the kernel: pass it whenever it is known.

        ``out``: a caller-owned contiguous bf16 ``[T, hidden]`` to write, not ``x``; without it the result is a view of the
        instance's buffer, overwritten by the next call. ``stream``: where to issue (default: the current one).

        ``shared_x`` (an op with ``shared_hidden``): the shared expert's input, bf16 ``[T, shared_hidden]``; its output goes
        to ``shared_out`` if given, else to a buffer of the instance, overwritten by the next call.

        ``shared_dense`` (not with ``shared_hidden``): the layer's dense shared expert as the framework runs it, a callable
        ``x`` -> bf16 ``[T, hidden]``, called on ``stream`` (not at ``T = 0``). Each rank uses its own.

        - Routed op: its rows are added after the call (``routed.add_(shared)``).
        - ``shared_inter``: a rank uses it, instead of fusing its rows, where the dense kernels for ``T`` rows compute in
          an order the fused tiles do not reproduce (without it the rank fuses, and the op warns once), or where they are
          faster.

        ``route``: optional :class:`RouteState` for per-step LPLB remapping and optional async SDMA EPLB.
        When ``route.migrator`` is set and ``route.post_step`` is false, the fused LPLB + EPLB kernel runs
        after the layer; when ``route.post_step`` is true, only LPLB runs here and the caller invokes
        ``route.step_layer()`` outside the graph.

        ``layer_id``: a number below 32768 for the call's record (:meth:`call_records`).

        The first call in a range of T compiles a kernel variant: call :meth:`warmup` first, at load time and before
        capturing a CUDA graph. Then any T and ``out`` can be captured."""
        if self.state is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(
                f"the current device is cuda:{torch.cuda.current_device()}, this MegaMoeOp is on {self.device}"
            )
        w = self._weights
        if expert_weights is not None:
            with torch.cuda.stream(stream):  # _bind copies weights that are not contiguous (None: the current stream)
                w = self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        if route is not None:
            if not isinstance(route, _rs.RouteState):
                raise TypeError(f"route must be a RouteState, got {type(route).__name__}")
            if route.world_size != self.world_size or route.num_physical_experts != self.world_size * self.epr:
                raise ValueError(
                    f"route shape ({route.world_size} ranks, {route.num_physical_experts} physical experts) "
                    f"does not match op ({self.world_size} ranks, {self.world_size * self.epr} physical experts)"
                )
            if route.migrator is not None:
                if route.layer_id is None:
                    raise ValueError("route.layer_id is required when route.migrator is set")
                route.migrator._validate_layer_weights(route.layer_id, w)
        tokens = self._check_inputs(x, topk_ids, topk_weights)
        if max_tokens is not None:
            max_tokens = int(max_tokens)
            if not tokens <= max_tokens <= self.m_max:
                raise ValueError(f"max_tokens={max_tokens} must be in [T={tokens}, m_max={self.m_max}]")
        out = self._check_out(out, tokens)
        second = self._check_second(shared_x, shared_out, shared_dense, tokens)
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        bound = self.m_max if max_tokens is None else max_tokens
        small = self._small is not None and bound <= self._small_top
        dense = shared_dense is not None and tokens > 0
        fuse = bool(self.shared_inter)
        if fuse:
            part, fp4 = self._small if small else self._mx, w.shared.fmt == "mxfp4"
            if dense:
                fuse = not part.dense_rows(tokens, fp4)
            elif tokens and not self._warned and not part.same_bits(tokens, fp4):
                self._warned = True
                warnings.warn(
                    f"MegaMoeOp: AITER's dense shared expert for {tokens} rows accumulates K in an order the fused one does "
                    "not have: the output differs in its last bits (pass shared_dense= to run the dense one there)",
                    stacklevel=2,
                )
            dense = not fuse
        if route is not None and tokens > 0:
            topk_ids = _rs.fast_eplb_route(
                topk_ids, route, rank=self.rank, out=self._rs_ids_buf[:tokens], stream=st
            )
        num_passes = 1
        self._layer_id = int(layer_id) & 0x7FFF if self.record is not None else 0
        if small:
            self._call_small(x, topk_weights, topk_ids, w, out, st, fuse, second)
        else:
            if dense and self.shared_inter:
                # the combine adds the routed sum to the dense rows
                with torch.cuda.stream(st):
                    out.copy_(shared_dense(x))
                dense = False
            num_passes = self._call_big(
                x, topk_weights, topk_ids, w, out, st, max_tokens, fuse, second
            )
        if route is not None:
            self._run_route_state_update(route, small, st, num_passes=num_passes)
        if dense:
            with torch.cuda.stream(st):
                out.add_(shared_dense(x))
        return out if second is None else (out, second[1])

    def _call_small(self, x, wts, ids, w, out, st, fuse: bool, second) -> None:
        tokens, side = int(x.shape[0]), None
        if second is not None:
            # the launch computes the second output too, at some token counts all but its GEMM1
            sh, s = self._second, w.shared
            side = second[0], s.w1, sh.q, s.w2, second[1], sh.part
            if tokens and self._small.side_row(tokens)[1].g1 is None:
                with torch.cuda.stream(st):
                    sh.gemm1(second[0], s)
        routed_only = bool(self.shared_inter) and not fuse
        self._small(x, wts, ids, tokens, w, out.data_ptr(), st, routed_only=routed_only, side=side,
                    layer_id=self._layer_id)

    def _call_big(self, x, wts, ids, w, out, st, max_tokens: int | None, fuse: bool, second) -> int:
        """The big path, in ``n = ceil(bound / max_tok)`` passes of ``ceil(bound / n)`` rows (``bound``: ``max_tokens``, else
        ``m_max``), so every rank runs the same ``n``."""
        bound = self.m_max if max_tokens is None else max_tokens
        n = max(1, -(-bound // self.max_tok))
        step, tokens = -(-bound // n), int(x.shape[0])
        for i in range(n):
            a, b = min(tokens, i * step), min(tokens, (i + 1) * step)
            self._pass(
                x[a:b], wts[a:b], ids[a:b], w, out[a:b], st, max(0, min(step, bound - i * step)), max_tokens is not None,
                fuse, second and (second[0][a:b], second[1][a:b]),
            )  # fmt: skip
        return n

    def _pass(self, x, wts, ids, w, out, st, bound: int, known: bool, fuse: bool, second) -> None:
        """One launch of the big path. ``bound``: the pass's largest token count, ``known``: from the call's
        ``max_tokens``; ``fuse``: with this rank's shared expert."""
        tokens = int(x.shape[0])
        b = self._choose.of(tokens, bound if known else None)
        phase, plane, shared_w = None, (0, 0), (0, 0, 0, 0)
        if second is not None:
            phase = self._second.phase_key(bound)
            if phase is None:
                with torch.cuda.stream(st):
                    self._second.run_alone(*second, w.shared)
            else:
                plane = self._second.phase_args(*second, bound)
                shared_w = w.shared.w1.data_ptr(), 0, w.shared.w2.data_ptr(), 0
        elif fuse:
            shared_w = tuple(t.data_ptr() for t in w.shared[:4])
        launch = self._kernel(b, self._mx is not None and w.shared.fmt == "mxfp4", phase)
        window = self.window.view(torch.float8_e4m3fn)
        args = _gemm1.launch_args(self.state, self.tables, window, w, x, ids, wts, self._layer_id)
        # (an empty tensor has no address)
        out_ptr = out.data_ptr() or self.out.data_ptr()
        _run_compiled(
            launch, *args, w.w2.view(-1), w.w2_scale.view(-1), fx.Int64(self.p2p_comb.data_ptr()),
            fx.Int64(self._tabs[b.act_combine].data_ptr()), fx.Int64(self.hbar.data_ptr()), fx.Int64(out_ptr | tokens << 48),
            *(fx.Int64(v) for v in (*shared_w, *plane)), fx.Stream(st.cuda_stream),
        )  # fmt: skip

    def _run_route_state_update(
        self,
        route: _rs.RouteState,
        small: bool,
        st: torch.cuda.Stream,
        *,
        num_passes: int = 1,
    ) -> None:
        n_passes = max(1, min(int(num_passes), 16))
        if small:
            assert self._small is not None and self._small.p2p_phys_cnt is not None
            p2p_ptr = self._small.p2p_phys_cnt.data_ptr()
            exp_ptr = self._small.epoch_word.data_ptr()
            stride = self._small.phys_cnt_stride
        else:
            p2p_ptr = self.p2p_phys_cnt.data_ptr()
            exp_ptr = self.state.expected.data_ptr()
            stride = self.state.arena.phys_cnt_stride
        if route.migrator is not None and not route.post_step:
            route.migrator._launch_fused_step(
                route,
                p2p_phys_cnt_ptr=p2p_ptr,
                expected_ptr=exp_ptr,
                phys_cnt_stride=stride,
                slot_direct=small,
                default_sbm=self.decode_sbm,
                num_passes=n_passes,
                stream=st,
            )
            return
        key = (small, stride)
        ru = self._route_update.get(key)
        if ru is None:
            ru = _rs.compile_route_state_update(
                npes=self.world_size,
                epr=self.epr,
                phys_cnt_stride=stride,
                slot_direct=small,
                default_sbm=self.decode_sbm,
            )
            self._route_update[key] = ru
        _run_compiled(
            ru,
            fx.Int64(route.data_ptr()),
            fx.Int64(p2p_ptr),
            fx.Int64(exp_ptr),
            fx.Int32(n_passes),
            fx.Stream(st.cuda_stream),
        )

    def warmup(self, *, expert_weights: MegaMoeWeights | None = None, use_route_state: bool = False, migrator=None) -> None:
        """Compile every kernel variant a call of this instance can use, so that no call compiles while serving or inside a
        CUDA graph capture. Collective: it makes one call per variant, with every id ``-1`` (nothing routed), so every rank
        calls it at the same point. Uses ``expert_weights`` or the bound weights."""
        if self.state is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        w = self._weights if expert_weights is None else self._bind(expert_weights)
        if w is None:
            raise ValueError("no weights: pass expert_weights= here or bind them at construction")
        calls = []  # (tokens, max_tokens, with shared_dense)
        small_to = self._small_top
        if self._small is not None:
            fp4 = w.shared is not None and w.shared.fmt == "mxfp4"
            calls += [(t, small_to, False) for t in self._small.warm_tokens(small_to, fp4=fp4)]
            calls += [(t, small_to, True) for t in self._small.warm_tokens(small_to, routed_only=True, fp4=fp4)]
        if self.m_max > small_to:
            second = self._second
            phase = second and (second.phase_key, second.phase_steps)
            calls += [(t, mt, False) for t, mt in self._choose.warm_calls(small_to + 1, phase)]
        warned, self._warned = self._warned, True  # these calls' outputs are nobody's
        for tokens, max_tokens, dense in calls:
            x = torch.zeros((tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
            ids = torch.full((tokens, self.topk), -1, dtype=torch.int32, device=self.device)
            wts = torch.zeros((tokens, self.topk), dtype=torch.float32, device=self.device)
            sx = None
            if self._second is not None:
                sx = torch.zeros((tokens, self.shared_hidden), dtype=torch.bfloat16, device=self.device)
            self(x, wts, ids, expert_weights=w, max_tokens=max_tokens, shared_x=sx,
                 shared_dense=torch.zeros_like if dense else None)  # fmt: skip
        self._warned = warned
        if self._second is not None and self._small is not None:
            self._second.warmup(w.shared)
        if use_route_state or migrator is not None:
            st_cur = torch.cuda.current_stream(self.device)
            n_phys = self.world_size * self.epr
            scratch_l2p = torch.arange(n_phys, dtype=torch.int32, device=self.device).unsqueeze(1)
            scratch_rc = torch.ones(n_phys, dtype=torch.int32, device=self.device)
            scratch_rs = _rs.make_route_state(
                scratch_l2p,
                scratch_rc,
                world_size=self.world_size,
                policy=_rs.LplbPolicy(algo="off"),
            )
            scratch_ids = torch.zeros((1, self.topk), dtype=torch.int32, device=self.device)
            _rs.fast_eplb_route(
                scratch_ids,
                scratch_rs,
                rank=self.rank,
                out=self._rs_ids_buf[:1],
                stream=st_cur,
            )
            paths = [
                (
                    False,
                    self.state.arena.phys_cnt_stride,
                    self.p2p_phys_cnt.data_ptr(),
                    self.state.expected.data_ptr(),
                )
            ]
            if self._small is not None and self._small.p2p_phys_cnt is not None:
                paths.append(
                    (
                        True,
                        self._small.phys_cnt_stride,
                        self._small.p2p_phys_cnt.data_ptr(),
                        self._small.epoch_word.data_ptr(),
                    )
                )
            for slot_direct, stride, p2p_ptr, exp_ptr in paths:
                key = (slot_direct, stride)
                ru = self._route_update.get(key)
                if ru is None:
                    ru = _rs.compile_route_state_update(
                        npes=self.world_size,
                        epr=self.epr,
                        phys_cnt_stride=stride,
                        slot_direct=slot_direct,
                        default_sbm=self.decode_sbm,
                    )
                    self._route_update[key] = ru
                _run_compiled(
                    ru,
                    fx.Int64(scratch_rs.data_ptr()),
                    fx.Int64(p2p_ptr),
                    fx.Int64(exp_ptr),
                    fx.Int32(1),
                    fx.Stream(st_cur.cuda_stream),
                )
                if migrator is not None:
                    migrator._warmup_fused(
                        phys_cnt_stride=stride,
                        slot_direct=slot_direct,
                        p2p_phys_cnt_ptr=p2p_ptr,
                        expected_ptr=exp_ptr,
                        default_sbm=self.decode_sbm,
                        stream=st_cur,
                    )
            if migrator is not None:
                migrator.warmup_post_step(stream=st_cur)
        torch.cuda.synchronize(self.device)

    def stats(self, reset: bool = True) -> dict[str, int]:
        """Counters over the calls since the last reset (every layer this instance served). Waits
        for the device.

        ``p2p_rows``: expert rows that went past the end of the return send buffer and took the
        CU-store path. Nothing is dropped; a large count means ``send_slack`` is small for the
        routing. ``misplaced_rows``: rows whose place was outside their expert's part of the
        run: 0 unless the layout has a bug (the tests check it)."""
        torch.cuda.synchronize(self.device)
        rows, bad = (int(v) for v in self.row_stats.tolist())
        if reset:
            self.row_stats.zero_()
        return {"p2p_rows": rows, "misplaced_rows": bad}

    # --- the call's checks ----------------------------------------------------------------------

    def _bind(self, weights) -> MegaMoeWeights:
        """``weights`` checked and viewed as the kernel's bytes, copied on the current stream where not contiguous."""
        if not isinstance(weights, MegaMoeWeights):
            raise TypeError(
                "expert_weights must be a MegaMoeWeights (preshuffle_weights, or MegaMoeWeights.from_aiter), "
                f"got {type(weights).__name__}"
            )
        e, h, i = self.epr, self.hidden, self.inter
        want = {
            "w1": e * 2 * i * h // 2,
            "w2": e * h * i // 2,
            "w1_scale": e * 2 * i * h // 32,
            "w2_scale": e * h * i // 32,
        }
        for name, numel in want.items():
            t = getattr(weights, name)
            nbytes = t.numel() * t.element_size()
            if nbytes != numel:
                raise ValueError(f"{name} must hold {numel} bytes, got {nbytes}")
            if t.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        shared = None
        if self._mx is not None:
            shared = self._mx.checked(weights.shared)
        elif self._second is not None:
            shared = self._second.checked(weights.shared)
        return MegaMoeWeights(*(t.contiguous().view(torch.uint8) for t in weights[:4]), shared)

    def _check_inputs(self, x, ids, wts) -> int:
        tokens = int(x.shape[0])
        if not 0 <= tokens <= self.m_max:
            raise ValueError(f"tokens={tokens} must be in [0, {self.m_max}]")
        for name, t in (("x", x), ("topk_ids", ids), ("topk_weights", wts)):
            if t.device != self.device:
                raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, self.hidden) or not x.is_contiguous():
            raise ValueError(f"x must be a contiguous bf16 [{tokens}, {self.hidden}], got {x.dtype} {tuple(x.shape)}")
        if ids.dtype != torch.int32 or tuple(ids.shape) != (tokens, self.topk) or not ids.is_contiguous():
            raise ValueError(f"topk_ids must be a contiguous int32 [{tokens}, {self.topk}]")
        if wts.dtype != torch.float32 or tuple(wts.shape) != (tokens, self.topk) or not wts.is_contiguous():
            raise ValueError(f"topk_weights must be a contiguous float32 [{tokens}, {self.topk}]")
        return tokens

    def _check_out(self, out, tokens: int) -> torch.Tensor:
        """The call's output rows: ``out`` checked, or a view of the instance's buffer."""
        if out is None:
            return self.out[: tokens * self.hidden].view(tokens, self.hidden)
        if out.dtype != torch.bfloat16 or tuple(out.shape) != (tokens, self.hidden) or not out.is_contiguous():
            raise ValueError(f"out must be a contiguous bf16 [{tokens}, {self.hidden}]")
        if out.device != self.device:
            raise ValueError(f"out must be on {self.device}, got {out.device}")
        return out

    def _check_second(self, sx, so, dense, tokens: int) -> tuple | None:
        """``shared_hidden``: the call's shared rows ``(x, out)``, else None."""
        if self._second is None:
            if sx is not None or so is not None:
                raise ValueError("shared_x / shared_out: the op was built without shared_hidden=")
            return None
        if sx is None or dense is not None:
            raise ValueError("an op built with shared_hidden= needs shared_x= and takes no shared_dense=")
        so = self._second.output(tokens) if so is None else so
        for name, t in (("shared_x", sx), ("shared_out", so)):
            ok = t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == self.device
            if not ok or tuple(t.shape) != (tokens, self.shared_hidden):
                raise ValueError(
                    f"{name} must be a contiguous bf16 [{tokens}, {self.shared_hidden}] on {self.device}, got "
                    f"{t.dtype} {tuple(t.shape)} on {t.device}"
                )
        return sx, so

    # --- self-test and lifetime -------------------------------------------------------------------

    def self_test(self) -> None:
        """Verify that the copy engines move bytes between every pair of ranks; raise if they do
        not. Collective. A mori built with ``BUILD_CCO_SDMA=OFF``, or run without
        ``MORI_ENABLE_SDMA=1``, has no queues and the constructor refuses it; this also catches a
        queue that exists but moves nothing."""
        if self.state is None:
            raise RuntimeError("this MegaMoeOp has been closed")
        a, ws = self.state.arena, self.world_size
        src = from_gpu_ptr(self.state.mem.ptr, (64,), torch.uint8)
        dst = from_gpu_ptr(self.state.mem.ptr + a.off_r, (ws, 64), torch.uint8)
        src.fill_(self.rank + 1)
        dst.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()
        _run_compiled(
            _build_probe(self.rank, ws), fx.Int64(self.state.dev_comm.ptr), fx.Int64(self.state.win.handle),
            fx.Int64(0), fx.Int64(a.off_r), fx.Stream(torch.cuda.current_stream().cuda_stream),
        )  # fmt: skip
        torch.cuda.synchronize()
        self.comm.barrier()
        for p in range(ws):
            if p != self.rank and not bool((dst[p] == p + 1).all()):
                raise RuntimeError(
                    f"mega_moe self-test failed: the bytes from rank {p} did not arrive. Check that "
                    "mori was built with BUILD_CCO_SDMA=ON and that MORI_ENABLE_SDMA=1 is set."
                )
        src.zero_()
        dst.zero_()
        torch.cuda.synchronize()
        self.comm.barrier()

    def close(self) -> None:
        """Release the windows and their memory. Idempotent; synchronise first if a call may still
        be in flight. The device communicators are left to the communicator."""
        self._kernels.clear()
        self._combines.clear()
        for part in (self._small, self.state, self.win, self.mem):
            if part is not None:
                part.close()
        self._small = self.state = self.win = self.mem = None
        self._stats = self.record = None

    def __enter__(self) -> MegaMoeOp:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["MegaMoeOp"]
