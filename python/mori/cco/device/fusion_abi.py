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
"""The fusion hooks' signatures: keyword calls, the C++ source, the ABI check.

A hook takes int32 and uint64 scalars in a fixed order, up to 32 of them. The
bindings (``mori.cco.device.flydsl._bindings``, ``mori.ir.triton.cco``) take
them as keywords instead, named as the C++ parameters in snake_case, and
:func:`bind` puts them in order. So a call names every argument it passes, and
a hook that gains a parameter with a default keeps its existing calls.

Two kinds of keyword stand for several parameters:

* ``seg0`` / ``seg1``: a :class:`~mori.cco.device.fusion.Segment` (or ``None``
  for no segment) for the seven ``s0_*`` / ``s1_*`` scalars. A Segment is a
  Python value, so this suits FlyDSL kernels, which run Python while they are
  traced; a Triton kernel passes the scalars.
* ``plan``: a chunk plan's sizes in row tiles, for ``plan0`` .. ``plan3``
  (:func:`~mori.cco.device.fusion.chunk_plan_args`).

:func:`parse_hooks` reads the signatures from a hooks source. The tests hold the
registry to the C++ with it, and a modified copy of the source gets its
bindings from it (:func:`mori.cco.device.fusion.compile_hooks`). A bitcode
carries the hooks' ABI version in a symbol name, ``cco_fusion_abi_v<N>``;
:func:`check_bitcode` reads it before a binding first calls into that bitcode.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .ops import CCO_DEVICE_FUNCTIONS, FUSION_ABI_VERSION, SEGMENT_FIELDS

_PLAN = ("plan0", "plan1", "plan2", "plan3")
_CPP_TYPES = {"int": "int32", "uint64_t": "uint64"}
_ABI_MARKER = "cco_fusion_abi_v"


class FusionAbiError(RuntimeError):
    """A hooks source or a bitcode does not match the bindings."""


@dataclass(frozen=True)
class HookSpec:
    """One hook's signature: ``cco_fusion_<name>(params) -> int32``."""

    name: str
    params: tuple
    types: tuple
    defaults: dict = field(default_factory=dict, compare=False, hash=False)
    pure: bool = False
    ret: str = "int32"

    @property
    def symbol(self) -> str:
        return f"cco_fusion_{self.name}"

    def describe(self) -> str:
        """The keyword signature, defaults marked: ``name(a, b, c=0)``."""
        parts = [
            f"{p}={self.defaults[p]}" if p in self.defaults else p for p in self.params
        ]
        return f"{self.symbol}({', '.join(parts)})"


def snake(name: str) -> str:
    """A C++ parameter's keyword: ``mTilesPerChunk`` -> ``m_tiles_per_chunk``."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _registry() -> dict:
    hooks = {}
    for meta in CCO_DEVICE_FUNCTIONS.values():
        if meta["family"] != "sdma_fusion":
            continue
        name = meta["symbol"][len("cco_fusion_") :]
        hooks[name] = HookSpec(
            name,
            tuple(meta["params"]),
            tuple(meta["args"]),
            dict(meta["defaults"]),
            pure=meta["pure"],
            ret=meta["ret"],
        )
    return hooks


#: The installed hooks' signatures, from the registry in ops.py.
HOOKS = _registry()


# ---- keyword calls ----


def _segment_values(value) -> tuple:
    from .fusion import NO_SEGMENT, Segment

    if value is None:
        value = NO_SEGMENT
    if not isinstance(value, Segment):
        raise TypeError(f"expected a Segment or None, got {value!r}")
    return value.args()


def _first_segment_values(value) -> tuple:
    if value is None or getattr(value, "width", None) == 0:
        raise ValueError("seg0, the first segment, must move something")
    return _segment_values(value)


def _plan_values(value) -> tuple:
    from .fusion import chunk_plan_args

    return chunk_plan_args(value)


def _composites(spec: HookSpec) -> dict:
    out = {}
    for n, expand in ((0, _first_segment_values), (1, _segment_values)):
        names = tuple(f"s{n}_{f}" for f in SEGMENT_FIELDS)
        if set(names) <= set(spec.params):
            out[f"seg{n}"] = (names, expand)
    if set(_PLAN) <= set(spec.params):
        out["plan"] = (_PLAN, _plan_values)
    return out


def bind(spec: HookSpec, kwargs: dict, *, unwrap=None) -> tuple:
    """``spec``'s arguments in its order, from keyword arguments.

    Fills in the defaults and expands ``seg0`` / ``seg1`` / ``plan``; raises
    TypeError for a missing, unknown or doubly given argument. The values
    themselves pass through untouched, so they may be ints or kernel values.
    ``unwrap`` maps a composite's value first (Triton's constexpr).
    """
    kw = dict(kwargs)
    composites = _composites(spec)
    for key, (names, expand) in composites.items():
        if key not in kw:
            continue
        given = [n for n in names if n in kw]
        if given:
            raise TypeError(
                f"{spec.symbol}: pass {key}= or {', '.join(given)}=, not both"
            )
        value = kw.pop(key)
        kw.update(zip(names, expand(unwrap(value) if unwrap else value)))
    unknown = [k for k in kw if k not in spec.params]
    if unknown:
        known = list(spec.params) + list(composites)
        hints = []
        for k in unknown:
            close = difflib.get_close_matches(k, known, n=1)
            hints.append(f"{k} (did you mean {close[0]}?)" if close else k)
        raise TypeError(
            f"{spec.symbol} got unknown keyword argument(s): {', '.join(hints)}. "
            f"It takes {spec.describe()}"
        )
    missing = [p for p in spec.params if p not in kw and p not in spec.defaults]
    if missing:
        raise TypeError(
            f"{spec.symbol} is missing keyword argument(s): {', '.join(missing)}. "
            f"It takes {spec.describe()}"
        )
    return tuple(kw[p] if p in kw else spec.defaults[p] for p in spec.params)


# ---- the C++ source ----

_HOOK_RE = re.compile(r"\bCCO_DEV\s+(\w+)\s+cco_fusion_(\w+)\s*\(")
_VERSION_RE = re.compile(r"^\s*#\s*define\s+CCO_FUSION_ABI_VERSION\s+(\d+)\s*$", re.M)
_SEG_RE = re.compile(r"CCO_FUSION_SEG_PARAMS\s*\(\s*(\d+)\s*\)")
# The macro's definition: its parameter and its body, continuation lines included.
_SEG_DEFINE_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+CCO_FUSION_SEG_PARAMS\([ \t]*(\w+)[ \t]*\)"
    r"((?:[^\n]*\\\n)*[^\n]*)",
    re.M,
)
_PARAM_RE = re.compile(r"(int|uint64_t)\s+(\w+)")


def _strip_comments(text: str) -> str:
    # The hooks hold no string literal with a comment marker in it.
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _split_params(text: str) -> list:
    parts, depth, cur = [], 0, []
    for c in text:
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
            continue
        depth += {"(": 1, ")": -1}.get(c, 0)
        cur.append(c)
    parts.append("".join(cur))
    return [" ".join(p.split()) for p in parts if p.strip()]


def _segment_fields(code: str) -> list:
    """``[(field, type)]`` of a segment, in the order the source's
    ``#define CCO_FUSION_SEG_PARAMS(n)`` lists them: ``uint64_t s##n##SrcPeer``
    is ``("src_peer", "uint64")``."""
    found = _SEG_DEFINE_RE.findall(code)
    if len(found) != 1:
        raise FusionAbiError(
            f"{'no' if not found else 'more than one'} "
            "`#define CCO_FUSION_SEG_PARAMS(n)` in the source"
        )
    n, body = found[0]
    field_re = re.compile(rf"(int|uint64_t)\s+s\s*##\s*{n}\s*##\s*(\w+)")
    fields = []
    for p in _split_params(body.replace("\\\n", " ")):
        m = field_re.fullmatch(p)
        if m is None:
            raise FusionAbiError(
                f"CCO_FUSION_SEG_PARAMS: parameter `{p}` is not "
                f"`int s##{n}##<Name>` or `uint64_t s##{n}##<Name>`"
            )
        fields.append((snake(m.group(2)), _CPP_TYPES[m.group(1)]))
    return fields


def parse_hooks(text: str, *, registry: dict | None = None) -> tuple:
    """``(version, {name: HookSpec})`` of a hooks source.

    Every ``CCO_DEV int cco_fusion_<name>(...)`` is a hook; a parameter is
    ``int <name>``, ``uint64_t <name>`` or ``CCO_FUSION_SEG_PARAMS(n)``, which
    stands for the fields the source's ``#define`` of that macro lists, in its
    order (``s<n>_src``, ...). A hook the registry (by default :data:`HOOKS`)
    knows keeps the defaults of the parameters it still has, and its purity only
    if its parameters and their types are the registry's. Any other hook is
    impure, and a hook the registry does not know has no defaults.
    """
    registry = HOOKS if registry is None else registry
    code = _strip_comments(text)
    version = _VERSION_RE.search(code)
    if version is None:
        raise FusionAbiError("no `#define CCO_FUSION_ABI_VERSION <n>` in the source")
    seg_fields = _segment_fields(code)
    hooks = {}
    for m in _HOOK_RE.finditer(code):
        ret, name = m.group(1), m.group(2)
        start = end = m.end()
        depth = 1
        while depth:
            if end >= len(code):
                raise FusionAbiError(f"cco_fusion_{name}: unbalanced parentheses")
            depth += {"(": 1, ")": -1}.get(code[end], 0)
            end += 1
        if ret != "int":
            raise FusionAbiError(f"cco_fusion_{name} returns {ret}; a hook returns int")
        if name in hooks:
            raise FusionAbiError(f"cco_fusion_{name} is defined twice")
        params, types = [], []
        for p in _split_params(code[start : end - 1]):
            seg = _SEG_RE.fullmatch(p)
            if seg:
                params += [f"s{seg.group(1)}_{f}" for f, _ in seg_fields]
                types += [t for _, t in seg_fields]
                continue
            pm = _PARAM_RE.fullmatch(p)
            if pm is None:
                raise FusionAbiError(
                    f"cco_fusion_{name}: parameter `{p}` is not `int <name>`, "
                    "`uint64_t <name>` or CCO_FUSION_SEG_PARAMS(n)"
                )
            types.append(_CPP_TYPES[pm.group(1)])
            params.append(snake(pm.group(2)))
        if len(set(params)) != len(params):
            raise FusionAbiError(f"cco_fusion_{name}: two parameters share a name")
        known = registry.get(name)
        defaults = (
            {k: v for k, v in known.defaults.items() if k in params} if known else {}
        )
        # A compiler may hoist, merge or drop a call to a pure hook, so a hook
        # keeps the registry's purity only with the registry's signature: one
        # whose parameters changed may have a body with side effects.
        pure = (
            known is not None
            and known.pure
            and (known.params, known.types) == (tuple(params), tuple(types))
        )
        hooks[name] = HookSpec(name, tuple(params), tuple(types), defaults, pure=pure)
    if not hooks:
        raise FusionAbiError("no `CCO_DEV int cco_fusion_<name>(...)` in the source")
    return int(version.group(1)), hooks


def registry_mismatches(text: str, registry: dict | None = None) -> list:
    """How a hooks source differs from the registry, one line per difference."""
    registry = HOOKS if registry is None else registry
    version, hooks = parse_hooks(text, registry=registry)
    out = []
    if version != FUSION_ABI_VERSION:
        out.append(
            f"CCO_FUSION_ABI_VERSION is {version}, FUSION_ABI_VERSION {FUSION_ABI_VERSION}"
        )
    for name in sorted(set(hooks) | set(registry)):
        src, reg = hooks.get(name), registry.get(name)
        if src is None:
            out.append(f"cco_fusion_{name} is registered but not in the source")
        elif reg is None:
            out.append(f"cco_fusion_{name} is in the source but not registered")
        elif (src.params, src.types) != (reg.params, reg.types):
            out.append(
                f"cco_fusion_{name}: the source has {_typed(src)}, "
                f"the registry {_typed(reg)}"
            )
    return out


def _typed(spec: HookSpec) -> str:
    return ", ".join(f"{t} {p}" for p, t in zip(spec.params, spec.types))


def abi_fingerprint(hooks: dict | None = None) -> str:
    """A digest of the hooks' names, parameter names and types, in order."""
    hooks = HOOKS if hooks is None else hooks
    text = "\n".join(f"{n}({_typed(h)})" for n, h in sorted(hooks.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---- a bitcode's version ----

_checked: set = set()


def bitcode_abi_version(path, prefix: str = "") -> int | None:
    """The fusion ABI version a bitcode carries, or None if it has no hooks.

    The version is in a function's name, ``<prefix>cco_fusion_abi_v<N>``, and a
    bitcode keeps its symbol names verbatim in its string table, so this reads
    the file's bytes rather than parsing the bitcode.
    """
    data = Path(path).read_bytes()
    marker = (prefix + _ABI_MARKER).encode()
    i = data.find(marker)
    if i < 0:
        return None
    digits = re.match(rb"\d+", data[i + len(marker) :])
    return int(digits.group()) if digits else None


def check_bitcode(path, *, prefix: str = "", version: int = FUSION_ABI_VERSION):
    """Raise FusionAbiError unless the bitcode at ``path`` has hooks of ``version``."""
    key = (str(path), prefix, version)
    if key in _checked:
        return
    found = bitcode_abi_version(path, prefix)
    if found is None:
        raise FusionAbiError(
            f"{path} has no fusion hooks ({prefix}{_ABI_MARKER}<N>): it was built "
            "without BUILD_CCO_SDMA, or before the hooks had an ABI version. "
            "Rebuild it, or unset MORI_CCO_BC if that points to it."
        )
    if found != version:
        raise FusionAbiError(
            f"{path} has fusion hooks ABI v{found}, the bindings v{version}: "
            "the bitcode and the Python package come from different sources. "
            "Rebuild the bitcode from this package's sources."
        )
    _checked.add(key)


__all__ = [
    "FusionAbiError",
    "HookSpec",
    "HOOKS",
    "SEGMENT_FIELDS",
    "abi_fingerprint",
    "bind",
    "bitcode_abi_version",
    "check_bitcode",
    "parse_hooks",
    "registry_mismatches",
    "snake",
]
