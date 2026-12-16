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
"""MXFP8 GEMM + all-reduce + MXFP8 quant for decode-sized M on gfx950 at TP4.

Per rank, two launches per call:

1. aiter's MXFP8 GEMM of ``a [M, K]`` by ``w [N, K]`` into a BF16 buffer this op owns,
   with the kernel picked per M from a table (:data:`GEMM_TABLES`);
2. one kernel (``ar_quant.hip``) that all-reduces that buffer over the ranks and
   quantises the sum to MXFP8 with 1x32 groups, picked by M (:func:`plan`):

   - M <= 6: a Lamport one-shot on an 11-bit wire;
   - M <= 102: a Lamport two-shot on an 11-bit wire;
   - M >= 103: a two-stage pull whose all-gather goes over a 12-bit wire.

The wires are narrower than BF16, so ``y`` is not the BF16 all-reduce's bits. With
Gaussian operands at DeepSeek-V4.1-Flash ``wo_b``'s shape (N=5120, K=2048 per rank), the
mean relative error of ``y`` against fp32 math was 0.00242, against 0.00223 with a BF16
wire and aiter's gate of 0.003; real ``wo_b`` activations are not yet checked. Every
rank decodes the same bytes, so every rank returns the same ``y``.
``y_fp8`` and ``y_scale`` are aiter's ``dynamic_mxfp8_quant`` of that ``y``, bit for bit.

The wires have no code for NaN or Inf, so unlike aiter's BF16 chain the op does not carry
them through. A NaN in any rank's GEMM output comes out finite. A single ±Inf stays
±Inf, but the values encoded with it round to zero: the one-shot drops that rank's share
of the other 7 values of its 8-value pack, the two-shot zeroes those 7 values, and the
two-stage zeroes the other 31 values of its 32-group. A +Inf and a -Inf at the same
position on two ranks never give NaN: they give a finite value, or in the two-shot, when
one of them is on the rank that reduces that position, that rank's infinity.

The peers' buffers are hipMalloc memory exchanged by IPC handles, as aiter's custom
all-reduce does; nothing here uses a cco window. See README.md for the measurements.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import socket
import subprocess
from pathlib import Path
from typing import NamedTuple, Sequence

import torch
import torch.distributed as dist

_SRC = Path(__file__).resolve().parent / "ar_quant.hip"

#: The architecture the kernels are built for (they use gfx950's scaled fp8 converts).
ARCH = "gfx950"
#: World sizes the op accepts: the measured configuration. The kernels are written for 4 or
#: 8 ranks, but the grids and tables here were tuned at 4.
WORLD_SIZES = (4,)

#: The one-shot runs up to this M, if the message is at most ONESHOT_MAX_BYTES.
ONESHOT_MAX_M = 6
ONESHOT_MAX_BYTES = 64 * 1024
#: The two-stage pull runs from this M (aiter's custom all-reduce switches here too).
TWO_STAGE_MIN_M = 103
#: From this M the GEMM writes an uncached output buffer, which leaves no dirty L2 lines
#: for the peers' pulls to wait on.
UNCACHED_MIN_M = 384
#: Positions per block of the Lamport one-shot and two-shot.
ONESHOT_PPB = 64
TWOSHOT_PPB = 32
#: The two-stage grid: (m_lo, m_hi, blocks, packs per thread per step); other M take
#: TWO_STAGE_DEFAULT.
TWO_STAGE_GRID = ((103, 383, 64, 2), (384, 768, 48, 1))
TWO_STAGE_DEFAULT = (80, 1)

#: aiter's GEMM kernel per M bucket, by (N, K): each row serves M up to its bound, the last
#: row serves any larger M. "aiter" is aiter's own pick (gemm_a8w8_blockscale_bpreshuffle).
#: Picked on MI355X with cold weights at N=5120, K=2048; other shapes take aiter's pick.
GEMM_TABLES = {
    (5120, 2048): (
        (6, "flydsl_mxpsh_16x32x512_F8_F8_B16_w0_x0_sk1_pf_nt"),
        (48, "flydsl_mxpsh_48x32x512_F8_F8_B16_w0_x0_sk1_pf_nt"),
        (96, "aiter"),
        (192, "flydsl_bmm_mxfp8_mfma_t64x64x256_w1x4_nb4_sk1_bd2_nt_xcd4"),
        (384, "flydsl_bmm_mxfp8_mfma_t128x64x128_w2x2_nb4_sk1_nt_xcd4"),
        (768, "flydsl_bmm_mxfp8_mfma_t128x128x128_w1x4_nb3_sk1_bd2_xcd4"),
    ),
}

_NBUF = 3  # Lamport inboxes are triple-buffered
_ALIGN = 2 << 20
_PACK = 16  # bytes per pack: 8 BF16 values


class DecodePlan(NamedTuple):
    """What one M runs."""

    gemm: str  # an aiter kernel name, or "aiter" for aiter's own pick
    ar: str  # "oneshot", "twoshot" or "two_stage"
    blocks: int  # the two-stage grid's upper bound (0 for the Lamport kernels)
    packs_per_thread: int  # the two-stage's packs per thread per step (0 otherwise)
    uncached: bool  # the GEMM writes the uncached output buffer


def plan(m: int, *, n: int, k: int, gemm_table=None) -> DecodePlan:
    """The GEMM kernel and the all-reduce kernel for ``M = m``.

    ``gemm_table`` replaces ``GEMM_TABLES[(n, k)]``: ``[(bound, kernel name), ...]`` in
    increasing bound order; an empty one runs aiter's pick at every M.
    """
    if m < 1:
        raise ValueError(f"M={m}: at least 1")
    table = GEMM_TABLES.get((n, k), ()) if gemm_table is None else tuple(gemm_table)
    gemm = "aiter"
    if table:
        gemm = next((name for bound, name in table if m <= bound), table[-1][1])
    if m <= ONESHOT_MAX_M and m * n * 2 <= ONESHOT_MAX_BYTES:
        return DecodePlan(gemm, "oneshot", 0, 0, False)
    if m < TWO_STAGE_MIN_M:
        return DecodePlan(gemm, "twoshot", 0, 0, False)
    blocks, u = TWO_STAGE_DEFAULT
    for lo, hi, b, uu in TWO_STAGE_GRID:
        if lo <= m <= hi:
            blocks, u = b, uu
            break
    return DecodePlan(gemm, "two_stage", blocks, u, m >= UNCACHED_MIN_M)


def shape_constraint(world_size: int, *, n: int, k: int, m_max: int) -> str | None:
    """Why the op cannot take this configuration, or ``None`` if it can."""
    if world_size not in WORLD_SIZES:
        return f"world_size={world_size}: the op is tuned and tested at {WORLD_SIZES}"
    if n <= 0 or n % 128:
        # Every rank's part must hold whole 32-groups (4 packs) at every M, M=1 included.
        return f"N={n}: a positive multiple of 128"
    if k <= 0 or k % 32:
        return f"K={k}: a positive multiple of 32 (one MX scale per 32)"
    if m_max < 1:
        return f"m_max={m_max}: at least 1"
    return None


def supports(n: int, k: int, world_size: int, *, m_max: int) -> bool:
    """Whether the op can take this configuration, as the other fused ops'
    ``supports``; :func:`shape_constraint` says why not."""
    return shape_constraint(world_size, n=n, k=k, m_max=m_max) is None


def preshuffle_w(w_fp8: torch.Tensor) -> torch.Tensor:
    """``w [N, K]`` float8_e4m3fn in the layout the GEMM takes (aiter's 16x16 shuffle)."""
    from aiter.ops.shuffle import shuffle_weight

    return shuffle_weight(w_fp8, layout=(16, 16))


def _run_gemm(name, a_fp8, a_scale, w, w_scale, out):
    """aiter's MXFP8 GEMM under ``name``; ``w_scale`` is the raw [N/32, K/32] block scale."""
    if name == "aiter":
        import aiter

        aiter.gemm_a8w8_blockscale_bpreshuffle(a_fp8, w, a_scale, w_scale, out=out)
        return
    if name.startswith(("flydsl_mxpsh_", "flydsl_mxfp8_8w_")):
        from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
            run_gemm_a8w8_mxfp8_gfx950,
        )

        run_gemm_a8w8_mxfp8_gfx950(a_fp8, w, a_scale, w_scale, out, name, "32x32")
        return
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8

    m, k = a_fp8.shape
    run_bmm_a8w8_mxfp8(
        a_fp8.view(m, 1, k),
        w.view(1, *w.shape),
        a_scale.view(m, 1, a_scale.shape[-1]),
        w_scale.view(1, *w_scale.shape),
        out.view(m, 1, out.shape[-1]),
        kernel_name=name,
    )


_LIBS: dict[int, ctypes.CDLL] = {}


def _hipcc() -> str:
    return shutil.which("hipcc") or os.path.join(
        os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc"
    )


def _load_lib(world_size: int) -> ctypes.CDLL:
    """Build ``ar_quant.hip`` for ``world_size`` ranks once per source, flags and compiler
    (under a file lock, so the ranks of a node build it once) and load it."""
    if world_size in _LIBS:
        return _LIBS[world_size]
    from mori.jit.cache import get_cache_root
    from mori.jit.core import FileBaton
    from mori.cco.device.bitcode import _toolchain_id

    flags = ["-O3", f"--offload-arch={ARCH}", f"-DNG={world_size}", "-shared", "-fPIC"]
    hipcc = _hipcc()
    # The compiler's HIP and clang versions are in the key too: containers on two ROCm
    # releases often share one JIT cache, and must not load each other's library.
    key = hashlib.sha256(
        _SRC.read_bytes() + " ".join(flags).encode() + _toolchain_id(hipcc).encode()
    ).hexdigest()[:12]
    root = get_cache_root() / "gemm_ar_decode"
    lib = root / f"libarq_{key}.so"
    if not lib.exists():
        root.mkdir(parents=True, exist_ok=True)
        with FileBaton(root / f"libarq_{key}.flock", wait_for=lib) as baton:
            if not baton.skipped and not lib.exists():
                tmp = lib.with_name(
                    f".{lib.stem}.{socket.gethostname()}.{os.getpid()}.tmp.so"
                )
                try:
                    run = subprocess.run(
                        [hipcc, *flags, str(_SRC), "-o", str(tmp)],
                        capture_output=True,
                        text=True,
                    )
                    if run.returncode != 0:
                        raise RuntimeError(
                            f"gemm_ar_decode: hipcc failed on {_SRC}:\n{run.stderr[-4000:]}"
                        )
                    os.replace(tmp, lib)
                finally:
                    tmp.unlink(missing_ok=True)
    cdll = ctypes.CDLL(str(lib))
    vp, i32, i64, u64, sz = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_size_t,
    )
    cdll.arq_world.restype = i32
    cdll.arq_sig_bytes.restype = sz
    cdll.arq_max_blocks.restype = i32
    cdll.arq_malloc_uncached.argtypes = [ctypes.POINTER(vp), sz]
    cdll.arq_malloc.argtypes = [ctypes.POINTER(vp), sz]
    cdll.arq_free.argtypes = [vp]
    cdll.arq_memset_sync.argtypes = [vp, i32, sz]
    cdll.arq_memset32_sync.argtypes = [vp, ctypes.c_uint32, sz]
    cdll.arq_ipc_handle.argtypes = [vp, vp]
    cdll.arq_ipc_open.argtypes = [vp, ctypes.POINTER(vp)]
    cdll.arq_ipc_close.argtypes = [vp]
    cdll.arq_launch_lamport.argtypes = [
        i32,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        i32,
        i32,
        i64,
        i32,
        u64,
    ]
    cdll.arq_twoshot_occupancy.argtypes = [ctypes.POINTER(i32)]
    cdll.arq_launch_two_stage.argtypes = [vp, vp, vp, vp, vp, i32, i32, i32, i32, u64]
    cdll.arq_quant.argtypes = [vp, vp, vp, i32, u64]
    if cdll.arq_world() != world_size:
        raise RuntimeError(
            f"gemm_ar_decode: {lib} was built for {cdll.arq_world()} ranks"
        )
    _LIBS[world_size] = cdll
    return cdll


def _check(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"gemm_ar_decode: {what} failed with hipError {err}")


def _wrap(ptr: int, shape, device) -> torch.Tensor:
    """A torch int16 view of device memory this op owns (through __cuda_array_interface__)."""

    class _Mem:
        __cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": "<i2",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }

    t = torch.as_tensor(_Mem(), device=device)
    if t.data_ptr() != ptr:
        raise RuntimeError(
            "gemm_ar_decode: __cuda_array_interface__ did not alias the buffer"
        )
    return t


class GemmAllReduceDecodeOp:
    """MXFP8 GEMM + all-reduce + MXFP8 1x32 quant, for decode-sized M at TP4 on gfx950.

    One instance serves one ``(N, K)`` weight shape and any ``1 <= M <= m_max``. Every
    rank of ``group`` constructs it together (it exchanges IPC handles over ``group``,
    which must support ``all_gather_object``, e.g. gloo) with the same arguments.

    A call takes, per rank, ``a_fp8 [M, K]`` float8_e4m3fn with ``a_scale [M, K/32]``
    float8_e8m0fnu (1x32), and the rank's weight shard ``w [N, K]`` through
    :func:`preshuffle_w` with ``w_scale [N/32, K/32]`` float8_e8m0fnu (32x32), all
    contiguous on the op's device; it checks their dtypes, shapes, device and layout on
    the host. It returns ``y = sum over ranks of dequant(a) @ dequant(w).T`` as
    ``[M, N]`` BF16, and ``y_fp8`` ``[M, N]`` float8_e4m3fn with ``y_scale [M, N/32]``
    float8_e8m0fnu, its MXFP8 1x32 quant. The outputs are views of buffers this op owns,
    rewritten by the next call.

    The call runs on the current stream of the op's device, whichever device is current,
    with no host synchronisation, and can be captured in a CUDA graph. Rows are
    independent: padding rows of ``a`` never reach other rows.
    """

    def __init__(
        self,
        group,
        *,
        n: int,
        k: int,
        m_max: int,
        device=None,
        gemm_table: Sequence[tuple[int, str]] | None = None,
    ):
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        reason = shape_constraint(self.world_size, n=n, k=k, m_max=m_max)
        if reason:
            raise ValueError(f"GemmAllReduceDecodeOp: {reason}")
        dev = torch.device("cuda" if device is None else device)
        if dev.type != "cuda":
            raise ValueError(f"GemmAllReduceDecodeOp: device={dev}: a GPU")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        arch = torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
        if arch != ARCH:
            raise ValueError(f"GemmAllReduceDecodeOp: built for {ARCH}, not {arch}")
        self.group, self.n, self.k, self.m_max = group, n, k, m_max
        self._plans = [None] + [
            plan(m, n=n, k=k, gemm_table=gemm_table) for m in range(1, m_max + 1)
        ]
        self._lib = lib = _load_lib(self.world_size)
        self._opened: list[int] = []
        self._owned: list[int] = []
        # Closed until _setup has finished; a failed one frees what it took.
        self._closed = True
        ws, dev = self.world_size, self.device
        with torch.cuda.device(dev):
            try:
                self._setup(lib, ws, dev)
            except BaseException:
                self._release()
                raise
        self._closed = False

    def _alloc(self, nbytes: int, uncached: bool) -> int:
        p = ctypes.c_void_p()
        fn = self._lib.arq_malloc_uncached if uncached else self._lib.arq_malloc
        _check(fn(ctypes.byref(p), nbytes), "hipMalloc")
        self._owned.append(p.value)
        return p.value

    def _exchange(self, ptr: int) -> list[int]:
        """Every rank's address of its buffer at ``ptr``, mapped into this process."""
        h = ctypes.create_string_buffer(64)
        _check(self._lib.arq_ipc_handle(ptr, h), "hipIpcGetMemHandle")
        handles = [None] * self.world_size
        dist.all_gather_object(handles, h.raw, group=self.group)
        out = []
        for r, raw in enumerate(handles):
            if r == self.rank:
                out.append(ptr)
                continue
            q = ctypes.c_void_p()
            _check(
                self._lib.arq_ipc_open(
                    ctypes.create_string_buffer(raw, 64), ctypes.byref(q)
                ),
                "hipIpcOpenMemHandle",
            )
            self._opened.append(q.value)
            out.append(q.value)
        return out

    def _setup(self, lib, ws, dev):
        n, m_max = self.n, self.m_max
        # The two-shot's inboxes hold the largest M it runs (TWO_STAGE_MIN_M - 1). A Lamport
        # grid must be resident at once: its largest grid (a round counter per block)
        # against what the device holds, checked before anything is allocated.
        m_two_shot = min(m_max, TWO_STAGE_MIN_M - 1)
        self._max_part = (m_two_shot * n * 2 // _PACK + ws - 1) // ws
        grid = (self._max_part + TWOSHOT_PPB - 1) // TWOSHOT_PPB
        occ = ctypes.c_int(0)
        _check(lib.arq_twoshot_occupancy(ctypes.byref(occ)), "occupancy")
        cus = torch.cuda.get_device_properties(dev).multi_processor_count
        if grid > occ.value * cus:
            raise ValueError(
                f"GemmAllReduceDecodeOp: N={n} needs a {grid}-block two-shot grid, "
                f"above the {occ.value} x {cus} resident blocks"
            )
        # The GEMM's output is read by the peers (the two-stage pull), so it is memory this
        # op allocates and frees itself: an IPC-shared block of torch's caching allocator can
        # be handed to another owner while a peer still maps it.
        y_bytes = (m_max * n * 2 + _ALIGN - 1) // _ALIGN * _ALIGN
        self._y_in_ptr = self._alloc(y_bytes, uncached=False)
        self._y_in = _wrap(self._y_in_ptr, (m_max, n), dev).view(torch.bfloat16)
        ins = self._exchange(self._y_in_ptr)
        self._y_uc = None
        uc = ins
        if m_max >= UNCACHED_MIN_M:
            y_uc_ptr = self._alloc(y_bytes, uncached=True)
            self._y_uc = _wrap(y_uc_ptr, (m_max, n), dev).view(torch.bfloat16)
            uc = self._exchange(y_uc_ptr)
        self._y = torch.empty(m_max, n, dtype=torch.bfloat16, device=dev)
        self._q = torch.empty(m_max, n, dtype=torch.uint8, device=dev)
        self._qs = torch.empty(m_max, n // 32, dtype=torch.uint8, device=dev)
        # Lamport inboxes, armed with 0xFF: the one-shot's [NBUF][ws][max_packs1] units, then
        # the two-shot's reduce-scatter and all-gather [NBUF][ws][max_part] units each, for
        # the largest M the two-shot runs (TWO_STAGE_MIN_M - 1). A unit is 12 bytes; the
        # regions are sized for 16.
        self._max_packs1 = ONESHOT_MAX_BYTES // _PACK
        one = _NBUF * ws * self._max_packs1 * _PACK
        two = _NBUF * ws * self._max_part * _PACK
        self._inbox_bytes = (one + 2 * two + _ALIGN - 1) // _ALIGN * _ALIGN
        self._inbox = self._alloc(self._inbox_bytes, uncached=True)
        _check(lib.arq_memset_sync(self._inbox, 0xFF, self._inbox_bytes), "memset")
        inboxes = self._exchange(self._inbox)
        # The two-stage's flags (Sig) and the owner's encoded part at M = m_max, per rank.
        self._sig_bytes = int(lib.arq_sig_bytes())
        part = (m_max * n * 2 // _PACK + ws - 1) // ws
        meta_bytes = (self._sig_bytes + part * _PACK + _ALIGN - 1) // _ALIGN * _ALIGN
        self._meta = self._alloc(meta_bytes, uncached=True)
        _check(lib.arq_memset_sync(self._meta, 0, meta_bytes), "memset")
        sigs = self._exchange(self._meta)
        arr = ctypes.c_void_p * ws
        # Keep the ctypes arrays alive: the launches pass pointers to them.
        self._arrays = (
            arr(*inboxes),
            arr(*[b + one for b in inboxes]),
            arr(*ins),
            arr(*uc),
            arr(*sigs),
        )
        self._peers1, self._peers2, self._ins, self._ins_uc, self._sigs = (
            ctypes.cast(a, ctypes.c_void_p) for a in self._arrays
        )
        self._rc1 = torch.zeros(
            (self._max_packs1 + ONESHOT_PPB - 1) // ONESHOT_PPB,
            dtype=torch.int32,
            device=dev,
        )
        self._rc2 = torch.zeros(grid, dtype=torch.int32, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)  # every inbox armed before any rank sends

    def plan(self, m: int) -> DecodePlan:
        """What ``M = m`` runs on this instance."""
        if not 1 <= m <= self.m_max:
            raise ValueError(f"M={m}: 1 to m_max={self.m_max}")
        return self._plans[m]

    def _check_operands(self, a_fp8, w_preshuffled, a_scale, w_scale) -> int:
        """M of a call, once its operands' dtypes, shapes, device and layout are what the
        GEMM takes (host-side only: nothing here runs in a graph replay). The GEMMs read
        raw row-major pointers, so a strided view (a transposed scale, a column slice)
        would be read in the wrong order."""
        n, k = self.n, self.k
        m = a_fp8.shape[0] if a_fp8.dim() == 2 else None
        fp8, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
        for name, t, dtype, shape in (
            ("a_fp8", a_fp8, fp8, (m, k)),
            ("a_scale", a_scale, e8m0, (m, k // 32)),
            ("w_preshuffled", w_preshuffled, fp8, (n, k)),
            ("w_scale", w_scale, e8m0, (n // 32, k // 32)),
        ):
            if (
                t.dtype != dtype
                or tuple(t.shape) != shape
                or t.device != self.device
                or not t.is_contiguous()
            ):
                want = ", ".join("M" if d is None else str(d) for d in shape)
                strided = "" if t.is_contiguous() else "a non-contiguous "
                raise ValueError(
                    f"GemmAllReduceDecodeOp: {name} must be a contiguous [{want}] {dtype} "
                    f"on {self.device}, not {strided}{list(t.shape)} {t.dtype} on "
                    f"{t.device}"
                )
        return m

    def __call__(
        self,
        a_fp8: torch.Tensor,
        w_preshuffled: torch.Tensor,
        a_scale: torch.Tensor,
        w_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._check_open()
        m = self._check_operands(a_fp8, w_preshuffled, a_scale, w_scale)
        # The GEMM and the all-reduce both go to this op's device and its current stream,
        # whichever device is current.
        with torch.cuda.device(self.device):
            return self._launch(m, a_fp8, w_preshuffled, a_scale, w_scale)

    def _launch(self, m, a_fp8, w_preshuffled, a_scale, w_scale):
        p = self.plan(m)
        y_in = (self._y_uc if p.uncached else self._y_in)[:m]
        _run_gemm(p.gemm, a_fp8, a_scale, w_preshuffled, w_scale, y_in)
        y, q, qs = self._y[:m], self._q[:m], self._qs[:m]
        packs = m * self.n * 2 // _PACK
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if p.ar == "two_stage":
            err = self._lib.arq_launch_two_stage(
                self._ins_uc if p.uncached else self._ins,
                self._sigs,
                y.data_ptr(),
                q.data_ptr(),
                qs.data_ptr(),
                self.rank,
                packs,
                p.blocks,
                p.packs_per_thread,
                stream,
            )
        elif p.ar == "oneshot":
            err = self._lib.arq_launch_lamport(
                1,
                y_in.data_ptr(),
                y.data_ptr(),
                q.data_ptr(),
                qs.data_ptr(),
                self._peers1,
                self._rc1.data_ptr(),
                self.rank,
                packs,
                self._max_packs1,
                ONESHOT_PPB,
                stream,
            )
        else:
            err = self._lib.arq_launch_lamport(
                0,
                y_in.data_ptr(),
                y.data_ptr(),
                q.data_ptr(),
                qs.data_ptr(),
                self._peers2,
                self._rc2.data_ptr(),
                self.rank,
                packs // self.world_size,
                self._max_part,
                TWOSHOT_PPB,
                stream,
            )
        _check(err, f"launch {p.ar}")
        return y, q.view(torch.float8_e4m3fn), qs.view(torch.float8_e8m0fnu)

    def quant_only(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The op's MXFP8 1x32 quant alone, of a BF16 ``[R, N]`` tensor (for tests)."""
        self._check_open()
        if (
            x.dtype != torch.bfloat16
            or x.dim() != 2
            or x.shape[1] % 32
            or x.device != self.device
        ):
            raise ValueError(
                f"quant_only takes a BF16 [R, N] tensor with N % 32 == 0 on {self.device}"
            )
        x = x.contiguous()
        q = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
        qs = torch.empty(
            x.shape[0], x.shape[1] // 32, dtype=torch.uint8, device=x.device
        )
        with torch.cuda.device(self.device):
            err = self._lib.arq_quant(
                x.data_ptr(),
                q.data_ptr(),
                qs.data_ptr(),
                x.numel() // 8,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        _check(err, "quant")
        return q.view(torch.float8_e4m3fn), qs.view(torch.float8_e8m0fnu)

    def debug_preset_counters(self, value: int) -> None:
        """Set every round counter and flag on the device to ``value`` (collective), so a
        test can run calls across a 2^32 wrap."""
        self._check_open()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        with torch.cuda.device(self.device):  # the memsets sync the current device
            _check(
                self._lib.arq_memset_sync(self._inbox, 0xFF, self._inbox_bytes),
                "memset",
            )
            _check(
                self._lib.arq_memset32_sync(
                    self._meta, int(value) & 0xFFFFFFFF, self._sig_bytes // 4
                ),
                "memset",
            )
        self._rc1.fill_(int(value) % _NBUF)
        self._rc2.fill_(int(value) % _NBUF)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "GemmAllReduceDecodeOp: closed; its buffers and peer mappings are gone"
            )

    def close(self) -> None:
        """Release the IPC mappings and the buffers (collective). Calls after it raise."""
        if self._closed:
            return
        self._closed = True
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        for p in self._opened:
            self._lib.arq_ipc_close(p)
        self._opened = []
        dist.barrier(group=self.group)  # no peer maps our buffers any more
        self._release()

    def _release(self) -> None:
        """Close this rank's peer mappings and free its buffers, with no collective:
        what close() has left, or what a constructor that failed part way took."""
        for p in self._opened:
            self._lib.arq_ipc_close(p)
        self._y_in = self._y_uc = None
        self._arrays = ()
        for p in self._owned:
            self._lib.arq_free(p)
        self._opened, self._owned = [], []
