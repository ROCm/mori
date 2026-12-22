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
"""Triton ``@core.extern`` wrappers for the CCO device API.

Functions are generated from :mod:`mori.cco.device.ops`.  Handles cross the
boundary as ``uint64`` values:

* ``dev_comm`` is :attr:`mori.cco.DevCommHandle.ptr`.
* a window is :attr:`mori.cco.RegisteredWindow.handle`.

The C++ wrapper monomorphizes CCO template axes into symbol names.  For example,
``gda_put_iw_inc`` calls ``cco_gda_put__iw__inc`` directly, and
``gda_put_iw_inc_deferred`` the ``GdaDoorbell.DEFERRED`` handle's
``cco_gda_put__iw__inc__deferred``.

The fusion hooks (``fusion_*``) take keyword arguments only, named as the C++
parameters in snake_case (:mod:`mori.cco.device.fusion_abi`)::

    cco.fusion_gemm_ar_tile_n(linear=pid, n_blocks=num_pid_n)
"""

import types

import triton.language as tl
from triton.language import core

from mori.cco.device.fusion_abi import HOOKS as _FUSION_HOOKS
from mori.cco.device.fusion_abi import bind as _bind_fusion
from mori.cco.device.fusion_abi import check_bitcode as _check_fusion_bitcode
from mori.cco.device.ops import (
    CCO_DEVICE_FUNCTIONS,
    FUSION_ABI_VERSION,
    CoopScope,
    GdaDoorbell,
    GdaFlags,
    SignalOp,
    Team,
    ThreadMode,
    SdmaOptFlags,
    SdmaFlags,
    gda_doorbell_tag,
)

from .runtime import _LIB_KEY

_LIB_NAME = "libmori_cco_device"

_TYPE_MAP = {
    "int32": tl.int32,
    "uint64": tl.uint64,
}


def _set_name(fn, name, meta):
    fn.__name__ = name
    fn.__qualname__ = name
    fn.__doc__ = f"Triton extern for ``{meta['symbol']}``."
    if hasattr(fn, "fn"):
        fn.fn.__name__ = name
        fn.fn.__qualname__ = name
        fn.fn.__doc__ = fn.__doc__


def _make_extern(name: str, meta: dict):
    symbol = meta["symbol"]
    arg_types = tuple(_TYPE_MAP[arg] for arg in meta["args"])
    ret_type = _TYPE_MAP[meta["ret"]]
    is_pure = meta.get("pure", False)

    @core.extern
    def _fn(
        *args,
        _semantic=None,
        _sym=symbol,
        _at=arg_types,
        _rt=ret_type,
        _pure=is_pure,
    ):
        cast_args = [
            tl.cast(arg, typ, _semantic=_semantic) for arg, typ in zip(args, _at)
        ]
        return core.extern_elementwise(
            _LIB_NAME,
            "",
            cast_args,
            {_at: (_sym, _rt)},
            is_pure=_pure,
            _semantic=_semantic,
        )

    _set_name(_fn, name, meta)
    return _fn


def _make_extern_noargs(name: str, meta: dict):
    symbol = meta["symbol"]
    ret_type = _TYPE_MAP[meta["ret"]]
    is_pure = meta.get("pure", False)

    @core.extern
    def _fn(_semantic=None, _sym=symbol, _rt=ret_type, _pure=is_pure):
        return core.extern_elementwise(
            _LIB_NAME,
            "",
            [],
            {(): (_sym, _rt)},
            is_pure=_pure,
            _semantic=_semantic,
        )

    _set_name(_fn, name, meta)
    return _fn


def _build_all():
    return {
        name: (
            _make_extern_noargs(name, meta)
            if not meta["args"]
            else _make_extern(name, meta)
        )
        for name, meta in CCO_DEVICE_FUNCTIONS.items()
    }


_all_ops = _build_all()
globals().update(_all_ops)


def _linked_bitcode(semantic, key, bitcode):
    """The bitcode the kernel being compiled links under extern_libs ``key``:
    the launch's entry, else ``bitcode(arch=...)`` for the arch Triton compiles
    for (``HIPOptions.arch``, which ``TRITON_OVERRIDE_ARCH`` sets), not this
    machine's."""
    options = getattr(getattr(semantic, "builder", None), "options", None)
    path = dict(getattr(options, "extern_libs", None) or ()).get(key)
    return path if path else bitcode(arch=getattr(options, "arch", None))


def _make_fusion_extern(spec, *, prefix="", bitcode=None, version=FUSION_ABI_VERSION):
    """Keyword-only call of fusion hook ``spec``, symbol ``prefix`` +
    ``cco_fusion_<name>``, defined in ``bitcode`` (a callable returning its
    path for ``arch=``; None: the cco device bitcode).

    Binding the keywords happens while Triton compiles the kernel, so the
    extern the kernel calls is the positional one, with the same arguments a
    positional call would pass. Each call first checks the ABI version of the
    bitcode the kernel links (once per bitcode).
    """
    name = f"fusion_{spec.name}"
    meta = {
        "symbol": prefix + spec.symbol,
        "args": list(spec.types),
        "ret": spec.ret,
        "pure": spec.pure,
    }
    raw = _make_extern(name, meta)
    if bitcode is None:

        def bitcode(arch=None):
            from mori.cco.device.bitcode import find_cco_bitcode

            return find_cco_bitcode(arch=arch)

    # A launch names the bitcode under the cco bitcode's key (get_extern_libs),
    # or a candidate's under its prefix (HookLibrary.extern_libs).
    key = prefix or _LIB_KEY

    @core.extern
    def _fn(*args, _semantic=None, **kwargs):
        if args:
            raise TypeError(f"{name} takes keyword arguments only: {spec.describe()}")
        linked = _linked_bitcode(_semantic, key, bitcode)
        _check_fusion_bitcode(linked, prefix=prefix, version=version)
        values = _bind_fusion(spec, kwargs, unwrap=core._unwrap_if_constexpr)
        return raw(*values, _semantic=_semantic)

    _set_name(_fn, name, meta)
    _fn.__doc__ = f"Keyword-only Triton call of {spec.describe()}."
    if hasattr(_fn, "fn"):
        _fn.fn.__doc__ = _fn.__doc__
    return _fn


def fusion_module(
    hooks, *, prefix="", bitcode=None, version=FUSION_ABI_VERSION, name=None
):
    """A module of ``fusion_<name>`` for every hook in ``hooks`` ({name:
    HookSpec}), calling ``prefix + cco_fusion_<name>``: what
    ``mori.cco.device.fusion.compile_hooks`` hands a Triton kernel in place of
    this module. A module, because a Triton kernel may read a global only if it
    is a module (or a constexpr, or a JIT function)."""
    mod = types.ModuleType(name or f"mori_fusion_hooks_{prefix or 'cco'}")
    for hook, spec in hooks.items():
        setattr(
            mod,
            f"fusion_{hook}",
            _make_fusion_extern(spec, prefix=prefix, bitcode=bitcode, version=version),
        )
    return mod


# The installed hooks, keyword-only; they replace the positional fusion_* above.
_fusion_ops = {
    f"fusion_{hook}": _make_fusion_extern(spec) for hook, spec in _FUSION_HOOKS.items()
}
globals().update(_fusion_ops)

_GDA_FLUSH_FAMILIES = ("gda_flush", "gda_flush_peer", "gda_flush_async", "gda_counter")


@core.extern
def _with_doorbell(name, doorbell, *args, _semantic=None):
    """Calls extern ``name`` in GdaDoorbell mode ``doorbell`` (both constexpr),
    e.g. gda_put_iw_none -> gda_put_iw_none_deferred."""
    name = core._unwrap_if_constexpr(name)
    flush = CCO_DEVICE_FUNCTIONS[name]["family"] in _GDA_FLUSH_FAMILIES
    tag = gda_doorbell_tag(core._unwrap_if_constexpr(doorbell), flush=flush)
    return _all_ops[name + tag[1:]](*args, _semantic=_semantic)


__all__ = list(_all_ops) + [
    "fusion_module",
    "CoopScope",
    "SignalOp",
    "ThreadMode",
    "Team",
    "GdaDoorbell",
    "GdaFlags",
    "SdmaOptFlags",
    "SdmaFlags",
]
