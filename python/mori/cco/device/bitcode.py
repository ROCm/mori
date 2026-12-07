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
"""
Locate (or JIT-compile) the cco device bitcode (libmori_cco_device.bc).

The bitcode holds the ``extern "C"`` cco GDA/LSA device wrappers (``cco_gda_put``
/ ``cco_lsa_ptr`` / ``cco_devcomm_rank`` / ...) built from
``src/cco/device/cco_device_wrapper.cpp``. Self-contained — independent of the
shmem resolver in ``mori.ir.bitcode`` — but it *reuses* the shmem JIT machinery
in ``mori.jit`` (hipcc + cache), since cco has no global-state shim to link.

Resolution order:
  1. ``MORI_CCO_BC`` environment variable (explicit override)
  2. JIT compile for the runtime arch+NIC (cached), unless ``MORI_DISABLE_JIT``
  3. Pre-built: alongside this package / ``<repo>/lib`` / ``<repo>/build*/lib``

:func:`build_hooks_bitcode` compiles a modified copy of the fusion hooks
(``src/cco/device/cco_fusion_hooks.hpp``) into a bitcode of its own, with every
hook's name prefixed, for kernels that link it next to this one
(``mori.cco.device.fusion.compile_hooks``).
"""

import os
import re
from pathlib import Path

_BC_FILENAME = "libmori_cco_device.bc"
_FLYDSL_COV = 6  # FlyDSL ROCm backend uses ABI 600 -> code object version 6
_cached_paths: dict[int, str] = {}


def _sdma_enabled() -> bool:
    """JIT the device wrapper with SDMA? env > baked _build_flags.py > OFF.

    The baked flag (written by setup.py) records what the host lib was built
    with, so `BUILD_CCO_SDMA=ON pip install .` works at runtime without re-setting
    the env; the env still overrides it.
    """
    env = os.environ.get("BUILD_CCO_SDMA")
    if env is not None:
        return env.strip().upper() in {"1", "ON", "TRUE", "YES"}
    try:
        from mori.cco.device._build_flags import BUILD_CCO_SDMA as _baked

        return bool(_baked)
    except Exception:
        return False


def _prebuilt_candidates() -> list[Path]:
    here = Path(__file__).resolve().parent
    mori_root = here.parents[3]  # python/mori/cco/device/ -> repo root
    out = [here / _BC_FILENAME, mori_root / "lib" / _BC_FILENAME]
    out += [p / "lib" / _BC_FILENAME for p in mori_root.glob("build*")]
    return out


def _device_dir(mori_root: Path) -> Path:
    return mori_root / "src" / "cco" / "device"


def _key_paths(mori_root: Path) -> list[Path]:
    """What the device bitcode is built from, for the cache key: the wrapper's
    directory (the wrapper, the fusion hooks and the header they share) and the
    cco and core headers."""
    return [
        _device_dir(mori_root),
        mori_root / "include" / "mori" / "cco",
        mori_root / "include" / "mori" / "core",
    ]


def _build_cached(
    cfg,
    cache_dir: Path,
    filename: str,
    tu: Path | str,
    include_dirs,
    *,
    cov,
    defines,
    check_ir=None,
) -> str:
    """Compile ``tu`` (a source path, or the text of one) to
    ``cache_dir/filename``, once across processes; ``check_ir(text)`` vets the
    IR before the file is published."""
    import tempfile

    from mori.jit.core import FileBaton, _hipcc_device_bc, _strip_lifetime_intrinsics

    bc_path = cache_dir / filename
    if bc_path.is_file():
        return str(bc_path)
    lock_path = cache_dir / f".{filename}.flock"
    with FileBaton(lock_path, wait_for=str(bc_path)) as baton:
        if baton.skipped or bc_path.is_file():
            return str(bc_path)
        with tempfile.TemporaryDirectory() as td:
            if not isinstance(tu, Path):
                text, tu = tu, Path(td) / "tu.cpp"
                tu.write_text(text)
            raw = Path(td) / "raw.bc"
            _hipcc_device_bc(cfg, tu, include_dirs, raw, cov=cov, extra_defines=defines)
            # Waiters take bc_path as soon as it exists, and opt creates its
            # output before writing it: build aside, then rename into place.
            tmp_bc = cache_dir / f".{filename}.{os.getpid()}.tmp"
            try:
                _strip_lifetime_intrinsics(cfg, raw, tmp_bc)
                if check_ir is not None:
                    # _strip_lifetime_intrinsics leaves the stripped IR as text.
                    check_ir(raw.with_suffix(".ll").read_text())
                os.replace(tmp_bc, bc_path)
            finally:
                tmp_bc.unlink(missing_ok=True)
    return str(bc_path)


def _jit_compile(cov: int) -> str | None:
    """Compile cco_device_wrapper.cpp to bitcode for the runtime arch+NIC (cached).

    Reuses mori.jit (same hipcc/opt/cache as shmem). Returns the path, or None if
    JIT is unavailable (no source tree / hipcc).
    """
    try:
        from mori.jit.config import (
            detect_build_config,
            detect_nic_type,
            get_mori_source_root,
        )
        from mori.jit.cache import get_cache_dir
        from mori.jit.core import _collect_include_dirs, is_ccqe_enabled

        mori_root = get_mori_source_root()
        if mori_root is None:
            return None
        wrapper = _device_dir(mori_root) / "cco_device_wrapper.cpp"
        if not wrapper.is_file():
            return None

        cfg = detect_build_config()
        nic = detect_nic_type()
        # SDMA path is compile-gated (BUILD_CCO_SDMA). Resolved from env or the
        # baked-in build flag so it matches the host libmori_cco.so. Folded into
        # the cache dir below so on/off bitcode never aliases.
        sdma_on = _sdma_enabled()
        # _hipcc_device_bc adds -DIONIC_CCQE when the ionic CQs are collapsed, which
        # changes the GDA CQ poll; a bitcode cached under the other mode would
        # misread completions and hang. So the mode is part of the key.
        cache_dir = get_cache_dir(
            cfg.arch, _key_paths(mori_root), nic, cov=cov, ccqe=is_ccqe_enabled()
        )
        if sdma_on:
            cache_dir = cache_dir / "sdma"
            cache_dir.mkdir(parents=True, exist_ok=True)
        return _build_cached(
            cfg,
            cache_dir,
            _BC_FILENAME,
            wrapper,
            _collect_include_dirs(mori_root),
            cov=cov,
            defines=[f"-DBUILD_CCO_SDMA={1 if sdma_on else 0}"],
        )
    except Exception:
        return None


def fusion_hooks_source() -> Path:
    """The installed fusion hooks' source, the one in libmori_cco_device.bc."""
    from mori.jit.config import get_mori_source_root

    mori_root = get_mori_source_root()
    if mori_root is None:
        raise FileNotFoundError("no mori source tree or _jit-sources to read")
    return _device_dir(mori_root) / "cco_fusion_hooks.hpp"


def build_hooks_bitcode(source, *, prefix: str, symbols, cov: int) -> str:
    """Compile a fusion hooks source alone, every name in ``symbols`` prefixed.

    ``source`` is a copy of ``cco_fusion_hooks.hpp``, changed or not. It is
    compiled with the flags of the device bitcode and BUILD_CCO_SDMA=1, and its
    ``#include "cco_device_common.hpp"`` finds a header beside it first, then
    the installed one. ``symbols`` (the hooks and the ABI marker) are renamed by
    the preprocessor, ``-D<name>=<prefix><name>``, so the source needs no
    change. Any other function it defines with external linkage would collide
    with the device bitcode's, so the build refuses one. Cached by the content
    of the source, the headers beside it and the installed headers. Raises on
    a compile error; the compiler's output is on stdout.
    """
    from mori.jit.cache import get_cache_dir
    from mori.jit.config import (
        detect_build_config,
        detect_nic_type,
        get_mori_source_root,
    )
    from mori.jit.core import _collect_include_dirs, is_ccqe_enabled

    source = Path(source).resolve()
    if not prefix.isidentifier():
        raise ValueError(f"the prefix {prefix!r} is not an identifier")
    mori_root = get_mori_source_root()
    if mori_root is None:
        raise FileNotFoundError("no mori source tree or _jit-sources to build with")
    cfg = detect_build_config()
    siblings = sorted(
        p for p in source.parent.iterdir() if p.suffix in (".hpp", ".h") and p != source
    )
    cache_dir = (
        get_cache_dir(
            cfg.arch,
            [source, *siblings, *_key_paths(mori_root)],
            detect_nic_type(),
            cov=cov,
            ccqe=is_ccqe_enabled(),
        )
        / f"hooks-{prefix}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    symbols = sorted(set(symbols))
    defines = ["-DBUILD_CCO_SDMA=1"] + [f"-D{s}={prefix}{s}" for s in symbols]

    def check_ir(text):
        defined = set(re.findall(r'^define\b[^@\n]*@"?([\w.$]+)"?\(', text, re.M))
        missing = [s for s in symbols if prefix + s not in defined]
        if missing:
            raise RuntimeError(f"{source}: the build defines no {', '.join(missing)}")
        external = re.findall(
            r"^define\s+(?!(?:[\w]+\s+)*(?:internal|private|linkonce_odr|linkonce|"
            r'weak_odr|weak|available_externally)\b)[^@\n]*@"?([\w.$]+)"?\(',
            text,
            re.M,
        )
        stray = sorted(n for n in external if not n.startswith(prefix))
        if stray:
            raise RuntimeError(
                f"{source} defines {', '.join(stray)} with external linkage. Only "
                "the cco_fusion_* hooks are renamed, so the name would collide "
                "with the device bitcode's: make it static or put it in an "
                "anonymous namespace."
            )

    return _build_cached(
        cfg,
        cache_dir,
        "hooks.bc",
        f'#include "{source}"\n',
        [*_collect_include_dirs(mori_root), _device_dir(mori_root)],
        cov=cov,
        defines=defines,
        check_ir=check_ir,
    )


def find_cco_bitcode(cov: int = _FLYDSL_COV) -> str:
    """Return the absolute path to ``libmori_cco_device.bc`` (cov-specific)."""
    cached = _cached_paths.get(cov)
    if cached is not None:
        return cached

    env = os.environ.get("MORI_CCO_BC")
    if env and os.path.isfile(env):
        _cached_paths[cov] = env
        return env

    jit_disabled = os.environ.get("MORI_DISABLE_JIT", "").lower() in ("1", "true", "on")
    if not jit_disabled:
        p = _jit_compile(cov)
        if p:
            _cached_paths[cov] = p
            return p

    for p in _prebuilt_candidates():
        if p.is_file():
            _cached_paths[cov] = str(p)
            return str(p)

    raise FileNotFoundError(
        f"{_BC_FILENAME} not found and JIT unavailable.\n"
        f"Searched: {[str(c) for c in _prebuilt_candidates()]}\n"
        "Build it with `bash tools/build_cco_bitcode.sh` (-> lib/), set "
        "MORI_CCO_BC=/path/to/libmori_cco_device.bc, or enable JIT "
        "(unset MORI_DISABLE_JIT, needs a source/editable install)."
    )


def get_bitcode_path(cov: int = _FLYDSL_COV) -> str:
    """Alias for :func:`find_cco_bitcode`."""
    return find_cco_bitcode(cov)
