#!/usr/bin/env python3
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
"""Assert a mori install -- or a built wheel -- is complete, not merely importable.

``import mori`` says almost nothing about a build. setup.py only *warns* when a
native extension's build dependency is missing and then reports success, so an
install that quietly lost mori.cco.cco -- and with it the flydsl EP backend --
imports perfectly and passes a bare smoke check. That is exactly how a build
with no Cython shipped ``available_backends() == ['hip']``.

Two modes, because the two catch different things:

``--wheel PATH``  inspects the artifact that actually ships, before anything
                  installs it. No GPU and no ROCm needed, so it can gate a
                  publish step on the machine that built it.
(no arguments)    inspects the installed package -- regular or editable --
                  which also covers a wheel that was complete but installed
                  wrong.
"""

import argparse
import importlib.util
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from typing import NoReturn

# Extensions every configuration must ship. Deliberately only the unconditional
# ones: anything behind a BUILD_* flag would make this fail on a legitimate
# partial build. mori.cco.cco qualifies -- setup.py gates it on Cython being
# importable, never on a build flag.
_REQUIRED_EXTENSIONS = ("mori/cco/cco",)

# Only UMBP's own module may need these: the gRPC stack, its companions, and UMBP's
# storage backends, none of which a plain ROCm host has. Every other mori .so backs
# mori.ops/io/shmem/cco, which must import without them.
_UMBP_PYBINDS = "libmori_umbp_pybinds.so"
_UMBP_ONLY_DEPS = (
    "libgrpc",
    "libgpr",
    "libprotobuf",
    "libabsl_",
    "libupb",
    "libre2",
    "libcares",
    "libaddress_sorting",
    "libaio",
    "libisal",
    "liburing",
    "libspdk",
)


def _fail(msg: str) -> NoReturn:
    print(f"verify_install: FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _elf_needed(data: bytes) -> list:
    """DT_NEEDED entries of an ELF64 little-endian shared object."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
        for i in range(shnum)
    ]
    needed = []
    for sh in sections:
        if sh[1] != 6:  # SHT_DYNAMIC
            continue
        strtab_off = sections[sh[6]][4]
        for off in range(sh[4], sh[4] + sh[5], 16):
            tag, val = struct.unpack_from("<qQ", data, off)
            if tag == 0:  # DT_NULL
                break
            if tag == 1:  # DT_NEEDED
                end = data.index(b"\0", strtab_off + val)
                needed.append(data[strtab_off + val : end].decode())
    return needed


def _check_no_umbp_deps(where: str, libs: dict) -> None:
    """Fail unless every library but UMBP's module is readable and free of UMBP-only deps.

    `libs` maps a library path to its bytes. Fails closed: a missing
    libmori_pybinds.so or a library whose DT_NEEDED cannot be read is a failure,
    not a pass.
    """
    if not any(os.path.basename(n) == "libmori_pybinds.so" for n in libs):
        _fail(f"{where} has no libmori_pybinds.so")
    for lib, data in sorted(libs.items()):
        if os.path.basename(lib) == _UMBP_PYBINDS:
            continue
        try:
            needed = _elf_needed(data)
        except (struct.error, ValueError, IndexError):
            needed = []
        if not needed:
            _fail(f"{where}: cannot read the dependencies of {lib}")
        bad = [d for d in needed if d.startswith(_UMBP_ONLY_DEPS)]
        if bad:
            _fail(
                f"{where}: {lib} needs {bad}, so mori.ops/io/shmem would not import on a "
                f"host without them. Only {_UMBP_PYBINDS} may link UMBP's dependencies."
            )


def check_wheel(path: str) -> None:
    """Assert the wheel carries every required compiled extension."""
    name = os.path.basename(path)
    with zipfile.ZipFile(path) as zf:
        members = zf.namelist()
        libs = {
            m: zf.read(m)
            for m in members
            if m.startswith("mori/") and m.endswith(".so")
        }
        texts = {
            m: zf.read(m).decode()
            for m in members
            if m.startswith(_CCO_AOT) and m.endswith(".txt")
        }

    for prefix in _REQUIRED_EXTENSIONS:
        if not any(m.startswith(prefix) and m.endswith(".so") for m in members):
            _fail(
                f"{name} ships no {prefix}*.so. The extension was skipped at "
                "build time -- check the build log for 'Cython not found' -- and "
                "the wheel is incomplete even though the build reported success."
            )

    _check_no_umbp_deps(name, libs)
    # umbp_master ships only with BUILD_UMBP=ON, and then UMBP's module must too.
    if "mori/umbp_master" in members and f"mori/{_UMBP_PYBINDS}" not in members:
        _fail(
            f"{name} ships UMBP but no mori/{_UMBP_PYBINDS}; check setup.py package_data"
        )
    _check_netmon_in_wheel(name, zf_infos(path))
    _check_xgmi_netmon_in_wheel(name, zf_infos(path))
    _check_cco_bitcode_in_wheel(name, members, texts)
    _check_modules_in_wheel(name, members)
    print(f"verify_install: {name} carries every required extension")


def _check_modules_in_wheel(name: str, members: list) -> None:
    """Every module of this checkout's python/mori: a directory without an
    ``__init__.py`` is no package to setup.py and drops out silently. (_jit-sources
    is a build's copy, shipped by patterns.)"""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
    modules = {
        os.path.relpath(os.path.join(d, f), root)
        for d, _, files in os.walk(os.path.join(root, "mori"))
        for f in files
        if f.endswith(".py") and "_jit-sources" not in d
    }
    missing = sorted(modules - set(members))
    if missing:
        _fail(f"{name} lacks {len(missing)} modules of python/mori: {missing[:5]}")


_CCO_AOT = "mori/cco/device/aot/"
_CCO_AOT_FILES = (
    "libmori_cco_device.bc",
    "nic_mlx5.ll",
    "nic_bnxt.ll",
    "nic_ionic.ll",
    "nic_ionic_ccqe.ll",
    "toolchain.txt",
)


def _check_cco_bitcode_in_wheel(name: str, members: list, texts: dict) -> None:
    """The cco bitcode a wheel carries is whole, and one per arch.

    A build missing a NIC parameter module resolves, then fails at the first
    kernel on that NIC. Two builds of one arch mean something stale was packaged.
    Whether the key matches the sources is checked on the installed package
    (_check_cco_bitcode_installed).
    """
    builds = {}
    for m in members:
        parts = m[len(_CCO_AOT) :].split("/") if m.startswith(_CCO_AOT) else []
        if len(parts) == 3 and parts[2]:
            builds.setdefault((parts[0], parts[1]), set()).add(parts[2])
    for (arch, key), files in sorted(builds.items()):
        missing = [f for f in _CCO_AOT_FILES if f not in files]
        if missing:
            _fail(f"{name}: cco bitcode {arch}/{key} lacks {missing}")
    archs = [arch for arch, _ in builds]
    twice = sorted({a for a in archs if archs.count(a) > 1})
    if twice:
        _fail(f"{name}: more than one cco bitcode build for {twice}; one is stale")
    wanted = [
        a for a in re.split(r"[;,\s]+", os.environ.get("MORI_CCO_AOT_ARCHS", "")) if a
    ]
    absent = [a for a in wanted if a not in archs]
    if absent:
        _fail(
            f"{name}: MORI_CCO_AOT_ARCHS names {absent}, but it has no cco bitcode for them"
        )
    for arch, key in sorted(builds):
        made_by = texts.get(f"{_CCO_AOT}{arch}/{key}/toolchain.txt", "").splitlines()
        print(
            f"verify_install: {name} carries cco bitcode for {arch}, made by {made_by[-1]}"
        )


def _check_cco_bitcode_installed() -> None:
    """Every cco bitcode in the installed package is the one the lookup will take."""
    from mori.cco.device import bitcode
    from mori.jit.config import get_mori_source_root

    root = bitcode.default_aot_dir()
    shipped = sorted(d for d in root.glob("*/*") if d.is_dir()) if root.is_dir() else []
    for build in shipped:
        want = bitcode.build_dir(root, build.parent.name, get_mori_source_root())
        if build != want:
            _fail(
                f"{build} is in the package, but the lookup takes {want}: it was built "
                "from other sources"
            )
    if shipped:
        archs = sorted({d.parent.name for d in shipped})
        print(
            f"verify_install: the packaged cco bitcode for {archs} matches the sources"
        )


_NETMON_BIN = "mori/bin/ainic-netmon"
_NETMON_MODULES = ("mori/netmon_entry.py", "mori/_netmon_report.py")


def zf_infos(path: str) -> dict:
    with zipfile.ZipFile(path) as zf:
        return {i.filename: i for i in zf.infolist()}


def _check_netmon_in_wheel(name: str, infos: dict) -> None:
    """ainic-netmon (BUILD_NETMON, default ON): binary executable, entry modules present."""
    if _NETMON_BIN not in infos:
        print(f"verify_install: {name} ships no ainic-netmon (BUILD_NETMON=OFF build)")
        return
    if not (infos[_NETMON_BIN].external_attr >> 16) & 0o111:
        _fail(f"{name}: {_NETMON_BIN} is not executable")
    missing = [m for m in _NETMON_MODULES if m not in infos]
    if missing:
        _fail(f"{name} ships {_NETMON_BIN} but not {missing}")
    print(f"verify_install: {name} carries ainic-netmon and its entry points")


_XGMI_NETMON_BIN = "mori/bin/xgmi-netmon"
_XGMI_NETMON_MODULE = "mori/xgmi_netmon_entry.py"


def _check_xgmi_netmon_in_wheel(name: str, infos: dict) -> None:
    """xgmi-netmon (BUILD_XGMI_NETMON, default ON): binary executable, entry module present."""
    if _XGMI_NETMON_BIN not in infos:
        print(
            f"verify_install: {name} ships no xgmi-netmon (BUILD_XGMI_NETMON=OFF build)"
        )
        return
    if not (infos[_XGMI_NETMON_BIN].external_attr >> 16) & 0o111:
        _fail(f"{name}: {_XGMI_NETMON_BIN} is not executable")
    if _XGMI_NETMON_MODULE not in infos:
        _fail(f"{name} ships {_XGMI_NETMON_BIN} but not {_XGMI_NETMON_MODULE}")
    print(f"verify_install: {name} carries xgmi-netmon and its entry point")


def _check_xgmi_netmon_installed(pkg: str) -> None:
    exe = os.path.join(pkg, "bin", "xgmi-netmon")
    if not os.path.exists(exe):
        print("verify_install: xgmi-netmon not installed (BUILD_XGMI_NETMON=OFF build)")
        return
    if not os.access(exe, os.X_OK):
        _fail(f"{exe} is not executable")
    # `version` needs no GPU, privileges or ROCm.
    out = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=30)
    if out.returncode != 0 or not out.stdout.startswith("xgmi-netmon"):
        _fail(f"{exe} version failed: {out.stderr.strip() or out.stdout.strip()}")
    import mori.xgmi_netmon_entry  # noqa: F401

    print(f"verify_install: {out.stdout.strip()} runs from {exe}")


def _check_netmon_installed(pkg: str) -> None:
    exe = os.path.join(pkg, "bin", "ainic-netmon")
    if not os.path.exists(exe):
        print("verify_install: ainic-netmon not installed (BUILD_NETMON=OFF build)")
        return
    if not os.access(exe, os.X_OK):
        _fail(f"{exe} is not executable")
    # `version` needs no NIC, privileges or ROCm.
    out = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=30)
    if out.returncode != 0 or not out.stdout.startswith("ainic-netmon"):
        _fail(f"{exe} version failed: {out.stderr.strip() or out.stdout.strip()}")
    import mori.netmon_entry  # noqa: F401

    print(f"verify_install: {out.stdout.strip()} runs from {exe}")


def _drop_accidental_paths() -> str:
    """Drop the paths that let a checkout answer ``import mori`` by accident.

    The cwd, ``tools/`` and the repo root are never where an installer puts the
    package, so anything resolving through them is the source tree standing in
    for an install.

    ``<repo>/python`` is deliberately kept: only ``pip install -e .`` puts it on
    the path, through its own .pth file, so dropping it would fail this check on
    every editable tree -- the layout README.md recommends for development, and
    the one the gfx1250 images ship.

    Returns the repo root so the caller can report which layout it found.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    # Subtracted, not just omitted: the editable root has to survive even when
    # it is also the cwd, and by then the two are the same string.
    blocked = {os.getcwd(), here, repo} - {os.path.join(repo, "python")}
    sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) not in blocked]
    os.chdir(tempfile.gettempdir())
    return repo


def check_install() -> None:
    """Assert the installed package exposes its extensions and EP backends."""
    repo = _drop_accidental_paths()

    try:
        import mori
    except ImportError as exc:
        _fail(
            f"mori is not importable ({exc}). Nothing is installed -- the repo "
            "itself is deliberately off sys.path here, so a checkout cannot "
            "stand in for an install."
        )

    # An editable install resolves inside the checkout by design, so report the
    # layout rather than treat it as suspect. Nothing below gets weaker: a
    # source tree cannot produce the compiled extension either way.
    editable = os.path.abspath(mori.__file__).startswith(repo + os.sep)
    layout = "editable" if editable else "installed"
    print(f"verify_install: mori {mori.__version__} ({layout}) from {mori.__file__}")

    # The package `mori.cco` imports cleanly from source; the submodule of the
    # same name is the compiled extension, and only it proves the build ran.
    try:
        import mori.cco.cco  # noqa: F401
    except ImportError as exc:
        _fail(
            f"mori.cco.cco is missing ({exc}). The install shipped cco.pyx but no "
            "compiled extension, so the build skipped it -- check the build log "
            "for 'Cython not found'. The flydsl EP backend goes with it."
        )

    print("verify_install: mori.cco.cco (Cython extension) imported")

    from mori.ops.dispatch_combine_v2.dispatch_combine_op import EpDispatchCombineOp

    backends = EpDispatchCombineOp.available_backends()
    print(f"verify_install: available_backends() = {backends}")
    if "hip" not in backends:
        _fail("the hip EP backend did not register")
    # flydsl is optional (docker/Dockerfile.dev --build-arg WITH_FLYDSL=1), so
    # demand the backend only where the package is actually installed. It routes
    # through mori.cco, which is what made it vanish alongside the extension.
    if importlib.util.find_spec("flydsl") and "flydsl" not in backends:
        _fail("flydsl is installed but registered no EP backend")

    # mori.ops is imported by now; UMBP's module must still be unloaded, and nothing
    # mori.ops/io/shmem loads may need UMBP's dependencies.
    if _UMBP_PYBINDS[: -len(".so")] in sys.modules:
        _fail(f"importing mori.ops loaded {_UMBP_PYBINDS}")
    pkg = os.path.dirname(os.path.abspath(mori.__file__))
    libs = {}
    for root, _, files in os.walk(pkg):
        for f in files:
            if f.endswith(".so"):
                with open(os.path.join(root, f), "rb") as fh:
                    libs[os.path.relpath(os.path.join(root, f), pkg)] = fh.read()
    _check_no_umbp_deps(pkg, libs)
    print(
        "verify_install: mori.ops/io/shmem libraries need none of UMBP's dependencies"
    )
    _check_netmon_installed(pkg)
    _check_xgmi_netmon_installed(pkg)
    _check_cco_bitcode_installed()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel",
        metavar="PATH",
        help="check a built wheel's contents instead of the installed package",
    )
    args = parser.parse_args()

    if args.wheel:
        check_wheel(args.wheel)
    else:
        check_install()
    print("verify_install: OK")


if __name__ == "__main__":
    main()
