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
"""The cco fusion hooks from the host: payloads, chunk plans, candidate hooks.

A fused op's transfer moves a payload the hooks do not interpret: up to two
segments per chunk, the data and optionally its scales. Describing the payload
rather than the format is what lets one hook serve bf16 C, fp8 C with its
scales, ptpc rows with their per-row scales and K-block-major blockscale or
mxfp8 scale bands.

Segment ``s`` of chunk ``c`` to peer ``p`` moves ``width`` bytes x ``height``
rows with row pitch ``pitch``, from window offset ``src + p*src_peer +
c*chunk`` to ``dst + c*chunk``. One row is a plain put, more rows a 2D put.

The hooks that move a payload (``cco_fusion_gemm_ar_tile_done``, ``_ag_gemm_post``,
``_a2a_gemm_post``) take two segments as fourteen uint64 scalars, ``s0_src`` ..
``s1_pitch``. A FlyDSL kernel passes :class:`Segment` values, a Triton kernel
the scalars; either way they are compile-time constants that fold after
inlining::

    data = Segment(src=in_off, src_peer=slice_bytes, dst=recv_off,
                   chunk=chunk_bytes, width=chunk_bytes)
    scales = Segment(src=scale_off, src_peer=scale_slice, dst=recv_scale_off,
                     chunk=scale_chunk, width=scale_chunk)
    raw_cco.cco_fusion_ag_gemm_post(..., seg0=data, seg1=scales)          # FlyDSL
    cco.fusion_ag_gemm_post(..., s0_src=IN_OFF, s0_src_peer=SLICE_BYTES,  # Triton
                        s0_dst=RECV_OFF, s0_chunk=CHUNK, s0_width=CHUNK)

A blockscale band -- one run of ``rows * 4`` bytes per K block, ``M * 4``
bytes apart -- is ``Segment(..., width=rows * 4, height=k_blocks,
pitch=m * 4)``.

:func:`compile_hooks` builds a changed copy of the hooks into a bitcode of its
own, which kernels link next to the installed one: the installed hooks and the
changed ones run side by side in one process (docs/fused-hooks.md).
"""

import functools
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from .ops import SEGMENT_FIELDS


@dataclass(frozen=True, kw_only=True)
class Segment:
    """One run (or a 2D rectangle) of a chunk's payload; offsets in bytes.

    Keyword-only: the fields are not in the hooks' order (``SEGMENT_FIELDS``:
    src, src_peer, dst, ...), so a positional ``Segment(a, b, c)`` would put
    ``b`` where the hooks read the source peer's offset."""

    src: int
    dst: int
    width: int
    chunk: int = 0
    src_peer: int = 0
    height: int = 1
    pitch: int = 0

    def __post_init__(self):
        for name in SEGMENT_FIELDS:
            v = getattr(self, name)
            if not isinstance(v, int) or v < 0:
                raise ValueError(
                    f"Segment.{name} must be a non-negative int, got {v!r}"
                )
        if self.height > 1 and self.pitch < self.width:
            raise ValueError(
                f"a 2D segment needs pitch >= width, got pitch={self.pitch} width={self.width}"
            )

    def args(self) -> tuple:
        """The seven FFI scalars, in the hooks' order (``SEGMENT_FIELDS``)."""
        return tuple(getattr(self, name) for name in SEGMENT_FIELDS)


#: "No second segment": width 0.
NO_SEGMENT = Segment(src=0, dst=0, width=0)


def segment_args(first: Segment, second: Segment | None = None) -> tuple:
    """Fourteen scalars: ``first`` then ``second`` (or :data:`NO_SEGMENT`)."""
    if first.width == 0:
        raise ValueError("the first segment must move something")
    return first.args() + (second or NO_SEGMENT).args()


#: The producer fences as cco_fusion_gemm_ag_tile_done numbers them: none,
#: leader (thread 0's system fence), all (every lane's), release (thread 0's
#: system-scope release).
PRODUCER_FENCES = {"none": 0, "leader": 1, "all": 2, "release": 3}

#: A tile counter's orderings as the hooks number them (gemm_ar's atomic_order,
#: gemm_a2a's ctr_order; "monotonic" is relaxed).
COUNTER_ORDERS = {"monotonic": 0, "acquire": 1, "release": 2, "acq_rel": 3}

#: Chunks a chunk plan holds (cco_fusion_gemm_a2a_tile_done).
MAX_PLAN_CHUNKS = 16


def chunk_plan_args(sizes) -> tuple:
    """Four uint64 words for a chunk plan of up to :data:`MAX_PLAN_CHUNKS` chunks.

    ``sizes`` are the chunks' row tiles in order (an even plan repeats one size);
    chunk ``i`` is the u16 at bits ``16 * (i % 4)`` of word ``i // 4``. Passed
    as constants, the hook's lookup folds to a compare and select per boundary.
    """
    sizes = tuple(sizes)
    if not 1 <= len(sizes) <= MAX_PLAN_CHUNKS:
        raise ValueError(
            f"a chunk plan has 1..{MAX_PLAN_CHUNKS} chunks, got {len(sizes)}"
        )
    for v in sizes:
        if not isinstance(v, int) or not 1 <= v <= 0xFFFF:
            raise ValueError(f"chunk sizes are 1..65535 row tiles, got {v!r}")
    words = [0, 0, 0, 0]
    for i, v in enumerate(sizes):
        words[i // 4] |= v << (16 * (i % 4))
    return tuple(words)


class HookLibrary:
    """Fusion hooks built from a source other than the installed one.

    The source is a copy of ``src/cco/device/cco_fusion_hooks.hpp``
    (``mori.cco.device.bitcode.fusion_hooks_source()``), changed or not. Its
    hooks are compiled into a bitcode of their own, each name prefixed with
    :attr:`prefix`, and get bindings from their own signatures
    (:func:`mori.cco.device.fusion_abi.parse_hooks`), so a hook may gain or
    lose parameters, and a new hook may appear. A kernel that calls them links
    this bitcode next to the installed one; a kernel that does not is
    untouched. So in one process, one op can run on the installed hooks and its
    copy on these, for a same-process A/B of a hook change.

    * FlyDSL: :attr:`flydsl` in place of ``mori.cco.device.flydsl._bindings``,
      ``hooks.flydsl.cco_fusion_gemm_ar_tile_done(...)``.
    * Triton: :attr:`triton` in place of ``mori.ir.triton.cco``,
      ``H.fusion_gemm_ar_tile_done(...)`` with ``H = hooks.triton`` a global of the
      kernel's module, and the launch takes ``extern_libs=hooks.extern_libs()``.

    The headers stay the installed ones (a ``cco_device_common.hpp`` beside the
    source replaces that one), and only the hooks are renamed: the source may
    not define other functions with external linkage.

    ``pure`` ({hook: bool}) overrides the purity :func:`compile_hooks` describes.
    """

    def __init__(self, source, *, name: str = "hooks", pure: dict | None = None):
        from .fusion_abi import parse_hooks

        self.source = Path(source).resolve()
        # What the bindings and the prefix come from, so it is also what the
        # bitcode is built from, whenever that happens.
        self._text = text = self.source.read_text()
        self.version, self.hooks = parse_hooks(text)
        if not name.isidentifier():
            raise ValueError(f"name {name!r} is not an identifier")
        pure = {hook: bool(v) for hook, v in (pure or {}).items()}
        unknown = sorted(set(pure) - set(self.hooks))
        if unknown:
            raise ValueError(
                f"pure= names {', '.join(unknown)}, which {self.source} does not define"
            )
        for hook, value in pure.items():
            self.hooks[hook] = replace(self.hooks[hook], pure=value)
        #: Every symbol's prefix, from the source's content and ``pure``. Purity
        #: changes a Triton kernel's code, but its cache keys on the bitcodes'
        #: paths, which hold the prefix.
        digest = hashlib.sha256(text.encode())
        if pure:
            digest.update(repr(sorted(pure.items())).encode())
        self.prefix = f"{name}{digest.hexdigest()[:8]}_"
        self._paths = {}

    def bitcode(self, cov=None, *, arch=None) -> str:
        """The hooks' bitcode for ``arch`` (default: this machine's GPU), built
        once, from the source as it was when this library read it. Like the cco
        device bitcode, one build serves FlyDSL and Triton (both code object
        versions; ``cov`` is accepted and ignored)."""
        if arch not in self._paths:
            from .bitcode import build_hooks_bitcode
            from .fusion_abi import check_bitcode

            symbols = [f"cco_fusion_{n}" for n in self.hooks]
            symbols.append(f"cco_fusion_abi_v{self.version}")
            path = build_hooks_bitcode(
                self.source,
                prefix=self.prefix,
                symbols=symbols,
                arch=arch,
                text=self._text,
            )
            check_bitcode(path, prefix=self.prefix, version=self.version)
            self._paths[arch] = path
        return self._paths[arch]

    @functools.cached_property
    def flydsl(self):
        """The hooks as FlyDSL bindings: ``cco_fusion_<name>``, keyword-only."""
        from .flydsl._bindings import fusion_namespace

        return fusion_namespace(
            self.hooks,
            prefix=self.prefix,
            bitcode=self.bitcode,
            version=self.version,
        )

    @functools.cached_property
    def triton(self):
        """The hooks as a module of Triton externs: ``fusion_<name>``."""
        from mori.ir.triton.cco.ops import fusion_module

        return fusion_module(
            self.hooks,
            prefix=self.prefix,
            bitcode=self.bitcode,
            version=self.version,
            name=f"mori_fusion_hooks_{self.prefix[:-1]}",
        )

    def extern_libs(self, arch=None) -> dict:
        """A Triton launch's ``extern_libs``: the cco bitcode (with its NIC
        parameters) and these hooks, for ``arch`` (default: this machine's GPU).

        Triton links a library into a kernel only if its key is in the name of
        a symbol the kernel calls, so the key is the prefix."""
        from mori.ir.triton.cco.runtime import get_extern_libs

        return {**get_extern_libs(arch), self.prefix: self.bitcode(arch=arch)}

    def __repr__(self):
        return f"HookLibrary({str(self.source)!r}, prefix={self.prefix!r})"


def compile_hooks(
    source, *, name: str = "hooks", pure: dict | None = None
) -> HookLibrary:
    """A :class:`HookLibrary` of the hooks in ``source``; the bitcode is built
    (and cached) when a kernel first calls one of them.

    A compiler may hoist, merge or drop a call to a pure hook (Triton does), so
    a hook keeps the registry's purity only while its parameters and their
    types are the registry's; any other hook is impure. ``pure`` ({hook: bool},
    e.g. ``{"gemm_a2a_tile_m": False}``) overrides that, for a hook whose body gains
    or loses side effects under the same signature."""
    return HookLibrary(source, name=name, pure=pure)


__all__ = [
    "HookLibrary",
    "compile_hooks",
    "Segment",
    "NO_SEGMENT",
    "segment_args",
    "chunk_plan_args",
    "MAX_PLAN_CHUNKS",
    "PRODUCER_FENCES",
    "COUNTER_ORDERS",
]
