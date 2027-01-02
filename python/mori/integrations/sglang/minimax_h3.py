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
"""MiniMax-H3's Ulysses attention in SGLang Diffusion on mori's fused bf16 ops.

An SGLang diffusion plugin: the entry point ``mori_h3`` in the group
``sglang.multimodal_gen.plugins``, installed with mori. It is off unless
``MORI_H3_FUSED=1``: SGLang loads every installed plugin when ``SGLANG_PLUGINS`` is
unset, so without the variable it registers nothing.

When on, it hooks ``MiniMaxH3Attention.forward``. Where a call qualifies (Ulysses
without ring, TP 1, plain bf16 weights, a dense varlen attention backend, M a whole
number of 128-row granules), the hook runs

    recv = GemmA2AOp(x, W_qkv')     [P*M, 3*H/P*D]: q | k | v of this rank's heads,
                                    every token, in sequence order
    q, k = RMSNorm + RoPE           SGLang's own function, on the cos/sin rows of
                                    every token, gathered over the group
    attention(q, k, v) -> A2aGemmOp's send buffer   [P*M, H/P*D], written in place
    return A2aGemmOp(send, W_out)   [M, hidden]

instead of SGLang's qkv GEMM -> q/k RMSNorm + RoPE -> all-to-all -> attention ->
all-to-all -> out_proj GEMM. Every other call runs SGLang's forward. ``W_qkv'`` is
the qkv weight with its rows regrouped per destination (``[Q_r | K_r | V_r]`` for
each rank ``r``), built once per weight.

RMSNorm and RoPE work per token and head, so moving them after the exchange changes
no arithmetic. The GEMMs are not SGLang's (FlyDSL against hipBLASLt), so the outputs
differ at bf16 rounding.

The plugin also hooks H3's packed-sequence builders to pad the sequence to
``MORI_H3_ALIGN`` rows (default 1024, 8 ranks x 128), so that every rank's M is a
whole number of granules; H3 pads to 64. The padding is its own trailing segment, so
the real tokens do not see it.

Once per process it checks that SGLang's H3 attention is the code the fused path was
validated against (``VALIDATED_SOURCES``), and keeps SGLang's path where it is not.

Environment:

- ``MORI_H3_FUSED=1``: turn the plugin on. Read at every call too, so a process can
  run both paths.
- ``MORI_H3_M_MAX``: rows per rank the ops' windows are sized for at least. The
  default is H3's longest request over the Ulysses ranks (``LONGEST_SEQUENCE``),
  14080 at Ulysses 8. A larger M runs SGLang's path.
- ``MORI_H3_ALIGN``: the packed-sequence alignment (default 1024); 0 keeps H3's.
- ``MORI_H3_ALLOW_UNVALIDATED=1``: run the fused path on an H3 attention whose
  source differs from the validated one.
- ``MORI_H3_CHECK=N``, ``MORI_H3_CHECK_EVERY=N``: for the first N fused calls, or
  every N-th, also run SGLang's forward on the same input and log the relative L2
  between the two. For correctness runs: it costs a second forward.
- ``MORI_H3_COUNTS=PREFIX``: write each rank's counts to ``PREFIX.rank<N>.json``.
- ``MORI_H3_ATTN_OUT=copy``: the attention returns its output, which is copied into
  the send buffer, instead of writing it there.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import importlib
import inspect
import json
import logging
import os
import sys
import textwrap
import weakref

import torch
import torch.distributed as dist

log = logging.getLogger(__name__)

#: The bf16 ops' row granule: every rank's M must be a multiple of it.
GRANULE = 128
#: The packed rows of H3's longest request on the canvas it is tuned for: 15 s at
#: 1344x768, fl2va with both keyframes: 107 latent frames and 2 keyframes of 1008
#: rows, 1206 audio rows and up to 1562 text tokens, padded to 1024. (t2va: 109,568.)
LONGEST_SEQUENCE = 112_640

#: The hooks' targets: the attention forward, and H3's packed-sequence builders,
#: which read the module constant ``ALIGN_NAME`` at call time.
H3_MODULE = "sglang.multimodal_gen.runtime.models.dits.minimax_h3"
FORWARD_TARGET = f"{H3_MODULE}.MiniMaxH3Attention.forward"
_H3_STAGES = (
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages"
    ".minimax_h3"
)
PACKER_TARGETS = (
    f"{_H3_STAGES}.packed_sequence.minimax_h3_packed_sequence",
    f"{_H3_STAGES}.packed_sequence.minimax_h3_packed_sequence_ref2va_blocks",
    f"{_H3_STAGES}.stages.comfyui_step.comfyui_layout_to_packed",
)
ALIGN_NAME = "MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT"
DEFAULT_ALIGN = 1024

#: ``MiniMaxH3Attention.forward``'s arguments after ``x``, all keyword-only. A call
#: with any other argument runs SGLang's path.
FORWARD_KWARGS = frozenset(
    (
        "rope_cache",
        "cu_seqlens",
        "cu_seqlens_host",
        "max_seqlen",
        "subblock_sparse_query_block_mask",
        "ulysses_active",
        "ring_active",
        "x_prequant",
    )
)

#: The H3 code the fused path reproduces, by its path in the H3 module, and the first
#: 16 hex digits of the sha256 of its dedented source in the SGLang the path was
#: validated on (0.5.24.dev809+gde0f49183).
VALIDATED_SOURCES = {
    "MiniMaxH3Attention.forward": "994c0a65113a814e",
    "MiniMaxH3Attention._attend": "7490735cbea66361",
    "_apply_qk_norm_rope": "b897ca6367c37730",
    "_minimax_h3_attention_core_impl": "8183b79915f286ab",
}
#: The same for the AITER backend's ``forward_varlen``, whose aiter call the in-place
#: attention repeats with ``out=``. Another version of it runs as it is, and its
#: output is copied into the send buffer.
AITER_FORWARD_VARLEN_SOURCE = "489dc629660489a0"

#: Attention backends that are not dense varlen attention.
_SPARSE_BACKENDS = frozenset(
    (
        "VIDEO_SPARSE_ATTN_H3",
        "SUBBLOCK_SPARSE_ATTN",
        "HYBRID_WINDOW_ATTN_H3",
        "CUBE_SPARSE_ATTN",
    )
)

_STATE = None  # the communicator and the two ops, built on the first fused call
_ORIG_FORWARD = None
_COUNTS = {"fused": 0, "fallback": 0}
_FALLBACK_REASONS: dict[str, int] = {}
_M_SEEN: dict[int, int] = {}  # fused calls per M (rows per rank)
_SOURCE_CHECKS: dict[str, list[str]] = {}  # per H3 module: the entries that differ
_AITER_INPLACE: dict[type, bool] = {}
_DUMP_REGISTERED = False


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "on")


def enabled() -> bool:
    """Whether ``MORI_H3_FUSED`` turns the fused path on."""
    return _env_on("MORI_H3_FUSED")


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "-1"))


def _say(msg: str) -> None:
    """Log ``msg``, and print it on stderr: SGLang's workers give loggers outside
    ``sglang`` no handler."""
    log.info(msg)
    print(f"[mori_h3 rank {_rank()}] {msg}", file=sys.stderr, flush=True)


def _dump_counts() -> None:
    """Write this rank's counts to ``$MORI_H3_COUNTS.rank<N>.json`` when that is set:
    the record of which path a run took."""
    prefix = os.environ.get("MORI_H3_COUNTS")
    if not prefix:
        return
    try:
        with open(f"{prefix}.rank{_rank()}.json", "w") as f:
            json.dump({**counts(), "rank": _rank(), "pid": os.getpid()}, f)
    except OSError as e:
        log.warning("mori_h3: counts not written: %s", e)


def _register_counts_dump() -> None:
    global _DUMP_REGISTERED
    if not _DUMP_REGISTERED:
        atexit.register(_dump_counts)
        _DUMP_REGISTERED = True


# --- the SGLang code the fused path stands in for -----------------------------


def source_digest(fn) -> str:
    """The first 16 hex digits of the sha256 of ``fn``'s dedented source (a wrapper's
    is its ``__wrapped__``'s, as ``inspect`` reads it)."""
    src = textwrap.dedent(inspect.getsource(fn))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def _digest_or_none(fn) -> str | None:
    try:
        return source_digest(fn)
    except (OSError, TypeError):
        return None


def unvalidated_sources(mod) -> list[str]:
    """The ``VALIDATED_SOURCES`` entries whose source in ``mod``, SGLang's H3 module,
    is missing or differs from the validated one. Read once per module."""
    hit = _SOURCE_CHECKS.get(mod.__name__)
    if hit is None:
        hit = []
        for path, digest in VALIDATED_SOURCES.items():
            obj = mod
            for name in path.split("."):
                obj = getattr(obj, name, None)
            if obj is None or _digest_or_none(obj) != digest:
                hit.append(path)
        _SOURCE_CHECKS[mod.__name__] = hit
    return hit


def _aiter_inplace_ok(impl) -> bool:
    """Whether ``impl``'s ``forward_varlen`` is the aiter call the in-place attention
    repeats."""
    cls = type(impl)
    ok = _AITER_INPLACE.get(cls)
    if ok is None:
        fn = getattr(cls, "forward_varlen", None)
        ok = fn is not None and _digest_or_none(fn) == AITER_FORWARD_VARLEN_SOURCE
        _AITER_INPLACE[cls] = ok
        if not ok:
            _say(
                f"{cls.__qualname__}.forward_varlen is not the validated aiter call: "
                "its output is copied into the send buffer"
            )
    return ok


# --- the ops ---------------------------------------------------------------------


class _State:
    """One cco communicator over the Ulysses group and the two ops, shared by every
    block: they serve any M up to ``m_max`` and take the weight per call."""

    def __init__(self, *, n_qkv, hidden, inner, m_max, ws, rank, group, cpu_group):
        """``group`` is the Ulysses process group, ``cpu_group`` a CPU group over the
        same ranks, and ``rank`` this rank's index in them. Collective."""
        from mori.cco import Communicator, UniqueId
        from mori.ops.a2a_gemm import A2aGemmOp
        from mori.ops.gemm_a2a import GemmA2AOp

        self.ws, self.rank, self.group, self.m_max = ws, rank, group, m_max
        first = dist.get_process_group_ranks(group)[0]
        payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
        dist.broadcast_object_list(payload, src=first, group=cpu_group)
        vmm = (
            GemmA2AOp.window_bytes_for(ws, n=n_qkv, m_max=m_max, quant="bf16")
            + A2aGemmOp.window_bytes_for(ws, k=inner, m_max=m_max, quant="bf16")
            + (256 << 20)  # headroom for the communicator's own allocations
        )
        self.comm = Communicator.init(
            ws, rank, UniqueId.from_bytes(payload[0]), per_rank_vmm=vmm
        )
        self.qkv = GemmA2AOp(self.comm, n=n_qkv, k=hidden, m_max=m_max, quant="bf16")
        self.oproj = A2aGemmOp(self.comm, n=hidden, k=inner, m_max=m_max, quant="bf16")
        # Both raise if the copy engines move nothing (no SDMA in the build or env).
        self.qkv.self_test()
        self.oproj.self_test()
        torch.cuda.synchronize()
        self._rope_key = None
        self._rope_full = None
        _say(
            f"ops ready, P={ws} m_max={m_max}, windows "
            f"{self.qkv.window_bytes / 2**20:.0f} + "
            f"{self.oproj.window_bytes / 2**20:.0f} MiB"
        )

    def global_rope(self, rope_cache):
        """The cos/sin rows of every token of the sequence, in order, and their
        positions: this rank's rows (``cos_sin[positions]``) gathered over the group.
        Built once per request: every block of every step passes the same tensors,
        on every rank."""
        cos_sin, positions = rope_cache
        key = self._rope_key
        if key is not None and key[0]() is cos_sin and key[1]() is positions:
            return self._rope_full
        local = cos_sin.index_select(0, positions).contiguous()
        full = torch.empty(
            (self.ws * local.shape[0], local.shape[1]),
            dtype=local.dtype,
            device=local.device,
        )
        dist.all_gather_into_tensor(full, local, group=self.group)
        pos = torch.arange(full.shape[0], device=full.device, dtype=positions.dtype)
        self._rope_key = (weakref.ref(cos_sin), weakref.ref(positions))
        self._rope_full = (full, pos)
        return self._rope_full


def _m_max(m: int, ws: int) -> int:
    """The m_max a first call at ``m`` on ``ws`` ranks builds the ops with:
    ``MORI_H3_M_MAX`` (default: ``LONGEST_SEQUENCE`` over the ranks) or ``m``,
    whichever is larger, in whole granules."""
    env = os.environ.get("MORI_H3_M_MAX")
    m_max = max(int(env) if env else -(-LONGEST_SEQUENCE // ws), m)
    return -(-m_max // GRANULE) * GRANULE


def _state(attn, m: int) -> _State:
    global _STATE
    if _STATE is None:
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sp_group,
        )

        sp = get_sp_group()
        if sp.ring_world_size != 1:
            raise RuntimeError("mori_h3 needs Ulysses without ring")
        _STATE = _State(
            n_qkv=attn.qkv_proj.weight.shape[0],
            hidden=attn.qkv_proj.weight.shape[1],
            inner=attn.out_proj.weight.shape[1],
            m_max=_m_max(m, sp.ulysses_world_size),
            ws=sp.ulysses_world_size,
            rank=sp.ulysses_rank,
            group=sp.ulysses_group,
            # With ring 1 the SP group's CPU group spans the Ulysses group.
            cpu_group=sp.cpu_group,
        )
    return _STATE


def _qkv_weight(attn, ws: int) -> torch.Tensor:
    """The qkv weight with rows ``[Q_r | K_r | V_r]`` per destination ``r``: the GEMM's
    column shard ``r`` is then rank ``r``'s heads' q, k and v. Rebuilt when the
    parameter changes (a reload or a merged LoRA)."""
    w = attn.qkv_proj.weight
    try:
        key = (w.data_ptr(), w._version)
    except RuntimeError:  # a weight made under inference_mode has no version counter
        key = (w.data_ptr(), None)
    cached = getattr(attn, "_mori_qkv_w", None)
    if cached is not None and attn._mori_qkv_key == key:
        return cached
    three_inner, hidden = w.shape
    inner = three_inner // 3
    with torch.no_grad():
        perm = (
            w.view(3, ws, inner // ws, hidden)
            .transpose(0, 1)
            .reshape(three_inner, hidden)
            .contiguous()
        )
    attn._mori_qkv_w = perm
    attn._mori_qkv_key = key
    return perm


# --- one call --------------------------------------------------------------------


def _why_not(attn, mod, x, kw) -> str | None:
    """None when the fused path applies to this call, else why it does not. Every
    rank of the group gets the same answer: all it reads is the same on every rank,
    and the ops are collective."""
    if not enabled():
        return "disabled"
    if not kw.keys() <= FORWARD_KWARGS:
        return f"unexpected arguments {sorted(kw.keys() - FORWARD_KWARGS)}"
    if not kw.get("ulysses_active", False) or kw.get("ring_active", False):
        return "not ulysses-only"
    if kw.get("x_prequant") is not None:
        return "prequantized input"
    if kw.get("rope_cache") is None:
        return "no rope cache"
    if "cu_seqlens" not in kw or "max_seqlen" not in kw:
        return "no cu_seqlens or max_seqlen"
    if getattr(attn, "hybrid", None) is not None:
        return "hybrid attention"
    if attn.tp_size != 1:
        return "tp > 1"
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return "compiling or capturing"
    if attn.bcg_breakpoint and mod.is_in_breakable_cuda_graph():
        return "breakable cuda graph"
    for lin in (attn.qkv_proj, attn.out_proj):
        if lin.weight.dtype != torch.bfloat16 or getattr(lin, "bias", None) is not None:
            return "weights not plain bf16"
        qm = getattr(lin, "quant_method", None)
        if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
            return f"quantized ({type(qm).__name__})"
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        return "input not contiguous bf16 [M, hidden]"
    m = x.shape[0]
    if m % GRANULE:
        return f"M={m} not whole {GRANULE}-row granules"
    if _STATE is not None and m > _STATE.m_max:
        return f"M={m} above the ops' m_max"
    mod._minimax_h3_bind_attention_backend(attn, torch.bfloat16)
    name = getattr(attn._attention_backend_enum, "name", None)
    if name is None or name in _SPARSE_BACKENDS:
        return f"backend {name}"
    bad = unvalidated_sources(mod)
    if bad and not _env_on("MORI_H3_ALLOW_UNVALIDATED"):
        return f"not the validated source: {', '.join(bad)}"
    return None


def _attend_into(attn, q, k, v, out, cu_seqlens, cu_seqlens_host, max_seqlen):
    """SGLang's varlen attention, its output written into ``out``.

    On the AITER backend, aiter's kernel is called with exactly the arguments
    SGLang's ``forward_varlen`` passes, plus ``out=``, so the send buffer is written
    in place. Any other backend runs its own ``forward_varlen``, and the result is
    copied in."""
    impl = attn._attention_impl
    if (
        attn._attention_backend_enum.name == "AITER"
        and os.environ.get("MORI_H3_ATTN_OUT", "inplace") != "copy"
        and _aiter_inplace_ok(impl)
    ):
        import aiter
        from sglang.multimodal_gen.runtime.layers.attention.backends import (
            aiter as sgl_aiter,
        )

        cu = cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
        aiter.flash_attn_varlen_func(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=impl.softmax_scale,
            causal=impl.causal,
            how_v3_bf16_cvt=sgl_aiter.AITER_BF16_CVT_MODE,
            out=out,
        )
        return
    res = impl.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        cu_seqlens_host=cu_seqlens_host,
    )
    out.copy_(res.view(out.shape))


def fused_attention(attn, mod, x, rope_cache, cu_seqlens, cu_seqlens_host, max_seqlen):
    """The fused path for one block: ``x [M, hidden]`` -> ``[M, hidden]``.

    The result is the o-projection op's output buffer, which its next call at the
    same M overwrites; H3's block consumes it before the next block's attention."""
    m = x.shape[0]
    st = _state(attn, m)
    ws = st.ws
    heads, hd = attn.num_heads // ws, attn.head_dim
    s = ws * m
    recv = st.qkv(x, _qkv_weight(attn, ws))  # [S, 3 * heads * hd]
    w = heads * hd
    q = recv[:, :w].view(s, heads, hd)
    k = recv[:, w : 2 * w].view(s, heads, hd)
    v = recv[:, 2 * w :].view(s, heads, hd)
    cos_sin, positions = st.global_rope(rope_cache)
    q, k = mod._apply_qk_norm_rope(
        q, k, attn.q_norm, attn.k_norm, hd, cos_sin, positions
    )
    send = st.oproj.send_buffer(m)  # [S, heads * hd]
    _attend_into(
        attn, q, k, v, send.view(s, heads, hd), cu_seqlens, cu_seqlens_host, max_seqlen
    )
    return st.oproj(send, attn.out_proj.weight)


def _dispatch(mod, orig, attn, x, *args, **kwargs):
    """One call of ``MiniMaxH3Attention.forward``: the fused path where it applies,
    else ``orig``, SGLang's forward, with the call's own arguments."""
    why = "positional arguments" if args else _why_not(attn, mod, x, kwargs)
    if (_COUNTS["fused"] + _COUNTS["fallback"]) % 500 == 499:
        _dump_counts()
    if why is not None:
        _COUNTS["fallback"] += 1
        if why not in _FALLBACK_REASONS:
            _say(f"SGLang's path for {getattr(attn, 'prefix', '?')}: {why}")
        _FALLBACK_REASONS[why] = _FALLBACK_REASONS.get(why, 0) + 1
        return orig(attn, x, *args, **kwargs)
    _COUNTS["fused"] += 1
    m = x.shape[0]
    if m not in _M_SEEN:
        _say(f"fused path for M={m} rows per rank ({attn.prefix})")
    _M_SEEN[m] = _M_SEEN.get(m, 0) + 1
    out = fused_attention(
        attn,
        mod,
        x,
        kwargs["rope_cache"],
        kwargs["cu_seqlens"],
        kwargs.get("cu_seqlens_host"),
        kwargs["max_seqlen"],
    )
    if _CHECK["left"] > 0 or (
        _CHECK["every"] and _COUNTS["fused"] % _CHECK["every"] == 0
    ):
        _check_against_sglang(orig, attn, x, out, kwargs)
    return out


#: ``MORI_H3_CHECK=N``: for the first N fused calls, also run SGLang's forward on the
#: same input and record the relative L2 between the two outputs;
#: ``MORI_H3_CHECK_EVERY=N``: the same for every N-th fused call, all run long. Every
#: rank checks the same calls, so both paths' collectives stay in step.
_CHECK = {
    "left": int(os.environ.get("MORI_H3_CHECK", "0")),
    "every": int(os.environ.get("MORI_H3_CHECK_EVERY", "0")),
    "done": [],
}


def _check_summary(what: str) -> None:
    done = _CHECK["done"]
    vals = sorted(v for _, _, v in done)
    worst = max(done, key=lambda t: t[2])
    _say(
        f"check vs SGLang's forward, {what}: {len(vals)} calls, relL2 median "
        f"{vals[len(vals) // 2]:.3e}, max {worst[2]:.3e} ({worst[0]}, fused call "
        f"{worst[1]}), first {done[0][2]:.3e} ({done[0][0]})"
    )


def _check_against_sglang(orig, attn, x, out, kwargs) -> None:
    ref = orig(attn, x, **kwargs)
    d = float((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
    _CHECK["done"].append((attn.prefix, _COUNTS["fused"], d))
    if _CHECK["left"] > 0:
        _CHECK["left"] -= 1
        if _CHECK["left"] == 0:
            _check_summary("the first calls")
            _dump_counts()
    elif len(_CHECK["done"]) % 40 == 0:
        _check_summary("so far")
        _dump_counts()


# --- ways in ---------------------------------------------------------------------


def _around_forward(orig, self, x, *args, **kwargs):
    """The plugin's AROUND hook on ``MiniMaxH3Attention.forward``."""
    mod = sys.modules[type(self).__module__]
    return _dispatch(mod, orig, self, x, *args, **kwargs)


def _around_packer(orig, *args, **kwargs):
    """The plugin's AROUND hook on an H3 packed-sequence builder: set the alignment
    its module reads, then build."""
    m = sys.modules[orig.__module__]
    align = int(os.environ.get("MORI_H3_ALIGN", DEFAULT_ALIGN))
    if align and getattr(m, ALIGN_NAME, None) != align:
        _say(f"{m.__name__}.{ALIGN_NAME} {getattr(m, ALIGN_NAME, None)} -> {align}")
        setattr(m, ALIGN_NAME, align)
    return orig(*args, **kwargs)


def sglang_plugin() -> None:
    """The SGLang diffusion plugin's entry point. SGLang calls it in every process
    that applies hooks, its workers included, before it applies them. Registers
    nothing unless ``MORI_H3_FUSED=1``."""
    if not enabled():
        return
    from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry, HookType

    HookRegistry.register(FORWARD_TARGET, _around_forward, HookType.AROUND)
    for target in PACKER_TARGETS:
        HookRegistry.register(target, _around_packer, HookType.AROUND)
    _register_counts_dump()


def install(mod=None) -> None:
    """Patch ``MiniMaxH3Attention.forward`` in this process, for a script that builds
    SGLang's blocks itself (the block benchmark); ``sglang generate`` and ``sglang
    serve`` load ``sglang_plugin`` instead. The fused path still needs
    ``MORI_H3_FUSED=1`` at call time. Idempotent."""
    global _ORIG_FORWARD
    if mod is None:
        mod = importlib.import_module(H3_MODULE)
    cls = mod.MiniMaxH3Attention
    if getattr(cls.forward, "_mori_h3", False):
        return
    _ORIG_FORWARD = orig = cls.forward

    @functools.wraps(orig)
    def forward(self, x, *args, **kwargs):
        return _dispatch(mod, orig, self, x, *args, **kwargs)

    forward._mori_h3 = True
    cls.forward = forward
    _register_counts_dump()


def uninstall(mod=None) -> None:
    """Undo ``install``."""
    if mod is None:
        mod = importlib.import_module(H3_MODULE)
    if _ORIG_FORWARD is not None:
        mod.MiniMaxH3Attention.forward = _ORIG_FORWARD


def counts() -> dict:
    """This process's calls: fused, fallback and why, fused per M, and the checks
    against SGLang's forward."""
    return {
        **_COUNTS,
        "fallback_reasons": dict(_FALLBACK_REASONS),
        "fused_m": {str(k): v for k, v in sorted(_M_SEEN.items())},
        "check_vs_sglang": _CHECK["done"],
    }
