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
"""Launch a ``@flyc.jit`` launcher without FlyDSL's per-call dispatch.

A plain call to a launcher costs more than the launch itself. How much depends
on the FlyDSL version, and :class:`PinnedLaunch` pays it once on each of them.
"""

from __future__ import annotations

import inspect
import logging

import flydsl
import flydsl.compiler as flyc

logger = logging.getLogger(__name__)

# flydsl >= 0.5.1: flyc.compile(..., compile_only=True) launches nothing and returns a handle.
_compile = getattr(flyc, "compile", None)
HAS_COMPILE_ONLY = (
    _compile is not None
    and "compile_only" in inspect.signature(type(_compile).__call__).parameters
)

_warned = False


def _compile_only_env() -> bool:
    """FlyDSL's COMPILE_ONLY switch: launchers compile and launch nothing."""
    try:
        from flydsl.utils import env

        return bool(env.compile.compile_only)
    except Exception:  # noqa: BLE001 - no such switch on this flydsl
        return False


def _warn_plain(fn) -> None:
    global _warned
    if _warned:
        return
    _warned = True
    logger.warning(
        "flydsl %s traces %s on every call and it cannot be pinned (no compile-only "
        "handle before 0.5.1, or the arguments are not in signature order): expect "
        "tens of ms of host time per launch",
        getattr(flydsl, "__version__", "unknown"),
        getattr(getattr(fn, "func", fn), "__name__", fn),
    )


class PinnedLaunch:
    """A ``@flyc.jit`` launcher whose dispatch is resolved by its first call.

    The first call compiles and launches; later calls only launch. Its arguments
    fix the specialization: later calls may change only runtime values
    (addresses, scalars, the stream). Call it the way the hot paths call a
    launcher: every argument positional, ``stream`` by keyword.

    What a plain call pays every time, and what this does instead:

    * flydsl >= 0.5 traces the launcher and its kernels (its cache is keyed on
      the traced IR): tens of milliseconds. From 0.5.1 the first call here takes
      a ``flyc.compile(..., compile_only=True)`` handle and later calls use it.
    * flydsl <= 0.4 re-derives its cache key -- a signature bind, a snapshot of
      the referenced globals, a drift check: 32 us for a phase and 86 us for the
      fused GEMM at M=5120, against 6 us of ``hipModuleLaunchKernel``. Here the
      first call goes through the launcher and later calls reuse the
      ``CallState`` it left, which re-reads every argument on each call.

    flydsl 0.5.0 has neither, so there every call stays a plain one.

    The argument order is verified, not assumed: the first call binds its
    arguments through the launcher's signature and pins only if that gives the
    tuple it is about to pass. A wrong order would not fail, it would feed the
    kernel the wrong pointers.
    """

    __slots__ = ("_fn", "_handle", "_state")

    def __init__(self, fn):
        self._fn = fn
        self._handle = None  # flydsl >= 0.5.1: the compiled handle
        self._state = None  # flydsl <= 0.4: the launcher's CallState

    @property
    def pinned(self) -> bool:
        """Whether calls now skip the launcher's dispatch."""
        return self._handle is not None or self._state is not None

    def __call__(self, *args, stream):
        if self._handle is not None:
            return self._handle(*args, stream)
        if self._state is not None:
            return self._state(args + (stream,))
        if _compile_only_env():
            return self._fn(*args, stream=stream)
        if HAS_COMPILE_ONLY and self._in_order(args, stream):
            handle = _compile(self._fn, *args, stream, compile_only=True)
            out = handle(*args, stream)
            self._handle = handle
            return out
        out = self._fn(*args, stream=stream)
        self._pin(args, stream)
        return out

    def _in_order(self, args, stream) -> bool:
        """Whether ``args + (stream,)`` is the launcher's own positional order."""
        try:
            bound = inspect.signature(self._fn.func).bind(*args, stream=stream)
            bound.apply_defaults()
            want = tuple(bound.arguments.values())
        except Exception:  # noqa: BLE001 - any surprise means do not pin
            return False
        ours = args + (stream,)
        return len(want) == len(ours) and all(a is b for a, b in zip(want, ours))

    def _pin(self, args, stream) -> None:
        """flydsl <= 0.4: keep the CallState the first call left."""
        try:
            cache = getattr(self._fn, "_call_state_cache", None)
            if cache is None:  # flydsl >= 0.5 traced, and will again
                _warn_plain(self._fn)
                return
            # One JitFunction per compiled shape here, so one entry. More than
            # one means it is shared and the entry cannot be chosen blind.
            if len(cache) == 1 and self._in_order(args, stream):
                self._state = next(iter(cache.values()))
        except Exception:  # noqa: BLE001 - any surprise means stay on the plain path
            return
