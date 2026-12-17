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
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""Internal plumbing for the cco FlyDSL bindings.

Two pieces:

* :func:`_ffi` — pairs a ``flydsl.expr.extern.ffi`` prototype with the cco device
  bitcode via ``link_extern`` so every binding auto-links
  ``libmori_cco_device.bc`` (or another bitcode it is given: candidate fusion
  hooks, ``mori.cco.device.fusion.compile_hooks``). Construction is lazy: the
  bitcode is located only on first call (the ``.bc`` need not exist at import).
  cco has no global singleton state, so ``module_init_fn`` is always ``None``.

* :func:`cco_struct` — a method-carrying FlyDSL struct decorator. ``@fx.struct``
  rebuilds a data-only class from the field annotations (dropping methods);
  ``cco_struct`` re-attaches the user's methods/properties. Since the class
  implements ``__construct_from_ir_values__``, scf.if/for reconstruct the value
  as the *same* (method-augmented) class, so the handle keeps its behavior across
  control flow.
"""

try:
    import flydsl.expr as fx
except ImportError as e:  # optional dependency
    raise ImportError(
        "cco FlyDSL bindings require FlyDSL. Install it with: pip install flydsl"
    ) from e

from mori.cco.device.bitcode import find_cco_link_libs, needs_nic_params

# ── FFI factory ──


def _load_flydsl():
    try:
        from flydsl.expr.extern import ffi
        from flydsl.compiler.extern_link import link_extern

        return ffi, link_extern
    except ImportError as e:
        raise ImportError(
            "FlyDSL not found. cco FlyDSL bindings require flydsl.expr.extern.ffi "
            "and flydsl.compiler.extern_link.link_extern."
        ) from e


class _LazyExtern:
    """Builds the linked extern on first call (defers bitcode lookup), per bitcode.

    ``bitcode`` is the path of the bitcode that defines ``symbol``, or a
    callable that returns it for ``arch=`` (candidate hooks, built per arch).
    None is the cco device bitcode, with its NIC parameters. Both are for the
    arch the kernel is compiled for. FlyDSL links it into each kernel that
    calls the extern, so kernels in one process can link different bitcodes.
    ``on_link(path)`` runs once per bitcode, before its first call.
    """

    def __init__(self, symbol, args, ret, pure=False, bitcode=None, on_link=None):
        self._symbol, self._args, self._ret, self._pure = symbol, list(args), ret, pure
        self._bitcode, self._on_link = bitcode, on_link
        self._by_bitcode = {}

    def __call__(self, *args):
        # The arch FlyDSL compiles this kernel for: FLYDSL_GPU_ARCH, else this
        # machine's GPU; FlyDSL <= 0.4 reads ARCH first, which get_rocm_arch()
        # alone would miss.
        try:
            from flydsl.compiler.backends import get_backend

            arch = get_backend().target.arch
        except (ImportError, RuntimeError):  # older FlyDSL, or no target named
            arch = None  # this machine's, as find_cco_link_libs() detects it
        if self._bitcode is None:
            # Asked on every call (the lookup caches): the arch and MORI_CCO_NIC may
            # differ from one kernel to the next.
            bitcode, *params = find_cco_link_libs(arch)
        elif callable(self._bitcode):
            # The same arch as the cco bitcode the kernel links next to it.
            bitcode, params = self._bitcode(arch=arch), []
        else:
            bitcode, params = self._bitcode, []
        fn = self._by_bitcode.get(bitcode)
        if fn is None:
            if self._on_link is not None:
                self._on_link(bitcode)
            ffi, link_extern = _load_flydsl()
            fn = self._by_bitcode[bitcode] = link_extern(
                ffi(self._symbol, self._args, self._ret, is_pure=self._pure),
                bitcode_path=bitcode,
                module_init_fn=None,
            )
        out = fn(*args)  # registers the bitcode with the kernel being traced
        # The NIC parameters go after it: a library is linked only for symbols
        # already referenced, and it is the bitcode that references them. Only
        # for a wrapper that reads them, so the kernel's link libraries say
        # whether it is one NIC's.
        if params and needs_nic_params(self._symbol):
            from flydsl.compiler.kernel_function import CompilationContext

            ctx = CompilationContext.get_current()
            if ctx is not None:
                for path in params:
                    ctx.add_link_lib(path)
        return out


def _ffi(symbol, args, ret, pure=False, bitcode=None, on_link=None):
    """Lazy ``link_extern(ffi(...), bitcode_path=...)``: by default
    libmori_cco_device.bc plus its NIC parameters."""
    return _LazyExtern(symbol, args, ret, pure=pure, bitcode=bitcode, on_link=on_link)


# ── method-carrying struct decorator ──


def cco_struct(klass):
    methods = {
        k: v
        for k, v in list(vars(klass).items())
        if not k.startswith("__") and (callable(v) or isinstance(v, property))
    }
    cls = fx.struct(klass)  # rebuilds a pure data class from field annotations
    for k, v in methods.items():
        setattr(cls, k, v)
    return cls
