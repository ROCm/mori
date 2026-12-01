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
The cco device bitcode (libmori_cco_device.bc): locate it, or build it.

The bitcode holds the ``extern "C"`` cco GDA/LSA/SDMA device wrappers
(``cco_gda_put`` / ``cco_lsa_ptr`` / ``cco_devcomm_rank`` / ...) built from
``src/cco/device/cco_device_wrapper.cpp``.

One bitcode per GPU arch serves every NIC and both code object versions. What
used to be a build flag is a parameter left in the IR: two external constants
(the NIC provider, ionic CCQE) that a small text module, linked right after the
bitcode, defines. The kernel compiler then folds the wrappers to the one
provider. So a kernel links two files, in this order::

    libmori_cco_device.bc   nic_<mlx5|bnxt|ionic|ionic_ccqe>.ll

``find_cco_link_libs()`` returns both. Only the GDA wrappers read the parameters,
and the FlyDSL and Triton bindings link the second file only for a kernel that
calls one: a kernel of the LSA and SDMA wrappers links the bitcode alone.

Building ahead of time and building on first use are the same function. Each
build goes to ``<root>/<arch>/<key>/``, where the key hashes the sources the
wrapper includes and the compile flags; only the root differs::

    python -m mori.cco.device.aot --arch gfx942 gfx950 gfx1250

needs hipcc but no GPU and no NIC, and writes into the installed package (or
``--out``). Each build records the toolchain that made it (``toolchain.txt``).
Resolution order:

  1. ``MORI_CCO_BC``: an explicit bitcode; its ``nic_*.ll`` are looked up beside it
  2. a build made ahead of time: ``MORI_CCO_AOT_DIR``, then ``<package>/aot``
  3. the JIT cache, compiling there on a miss (needs hipcc) unless ``MORI_DISABLE_JIT``

Steps 2 and 3 take only a build keyed to the installed sources: a bitcode of
other sources does not fail, it corrupts memory.

The NIC parameter module is the one this machine's host side will use, or
``MORI_CCO_NIC`` when kernels are compiled to run elsewhere.

This file imports nothing of mori but mori.jit, so a checkout can load it by path
before the extension is built (setup.py and tools/build_cco_bitcode.sh do).
"""

import argparse
import hashlib
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_BC_FILENAME = "libmori_cco_device.bc"
_TOOLCHAIN_FILENAME = "toolchain.txt"
_WRAPPER = Path("src") / "cco" / "device" / "cco_device_wrapper.cpp"
_AOT_ENV = "MORI_CCO_AOT_DIR"

# The two parameters left in the IR, and the modules that set them. Provider
# values are core::ProviderType; the wrapper static_asserts these three.
_PROVIDER_SYMBOL = "__mori_cco_gda_provider"
_CCQE_SYMBOL = "__mori_ionic_ccqe"
_NIC_PARAMS = {
    "mlx5": (1, 0),
    "bnxt": (2, 0),
    "ionic": (3, 0),
    "ionic_ccqe": (3, 1),
}

# The wrappers that read the parameters: every GDA one, and no other.
NIC_PARAMS_USERS = "cco_gda_"

_cached_libs: "dict[str | None, list[str]]" = {}


def _sdma_enabled() -> bool:
    """Was the host library built with SDMA? env > baked _build_flags.py > OFF.

    The bitcode does not depend on it: the SDMA wrappers are always compiled in
    (they do not change any struct), and a library built without SDMA reports no
    queues. Tests use this to skip SDMA cases.
    """
    env = os.environ.get("BUILD_CCO_SDMA")
    if env is not None:
        return env.strip().upper() in {"1", "ON", "TRUE", "YES"}
    flags = Path(__file__).with_name("_build_flags.py")
    return flags.is_file() and "BUILD_CCO_SDMA = True" in flags.read_text()


def needs_nic_params(symbol: str) -> bool:
    """Whether the wrapper *symbol* reads the NIC parameters.

    A kernel that calls none of these is the same for every NIC and links the
    bitcode alone. The bindings link the parameter module only for these, so a
    kernel's link libraries are exactly what it depends on (what a kernel cache
    keys on). A wrapper wrongly left out fails to link; it is never miscompiled.
    """
    return symbol.startswith(NIC_PARAMS_USERS)


def nic_config() -> str:
    """The NIC parameter module to link: mlx5, bnxt, ionic or ionic_ccqe.

    By default what this machine's host side will use. MORI_CCO_NIC names it
    instead, for compiling kernels that run on another machine; it changes
    nothing else, so the host side and every other kernel still follow detection.
    """
    from mori.jit.config import detect_nic_type
    from mori.jit.core import is_ccqe_enabled

    nic = detect_nic_type()
    # The host creates a collapsed CQ exactly when is_ccqe_enabled() says so; a
    # kernel told otherwise polls it as a ring and hangs.
    here = "ionic_ccqe" if nic == "ionic" and is_ccqe_enabled() else nic
    stated = os.environ.get("MORI_CCO_NIC", "").strip().lower()
    if not stated:
        return here
    if stated not in _NIC_PARAMS:
        raise ValueError(f"MORI_CCO_NIC={stated!r} is not one of {sorted(_NIC_PARAMS)}")
    ib = "/sys/class/infiniband"
    if stated != here and os.path.isdir(ib) and os.listdir(ib):
        logger.warning(
            "MORI_CCO_NIC=%s, but this machine's NICs call for %s: kernels compiled "
            "now are for another machine and will hang or fault if run here",
            stated,
            here,
        )
    return stated


def _compile_flags(arch: str) -> "list[str]":
    """hipcc flags of the bitcode. Nothing here depends on the machine or the build."""
    return [
        "-c",
        "--cuda-device-only",
        "-emit-llvm",
        f"--offload-arch={arch}",
        "-fgpu-rdc",
        "-std=c++17",
        "-O2",
        "-D__HIP_PLATFORM_AMD__",
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
        "-DBUILD_CCO_SDMA=1",
    ]


def _key_sources(mori_root: Path) -> "list[Path]":
    """The mori sources the wrapper may include. The build checks this is all of them."""
    include = mori_root / "include" / "mori"
    top_level = sorted(p for p in include.glob("*.h*") if p.is_file())
    return [mori_root / _WRAPPER, include / "cco", include / "core", *top_level]


def _build_key(mori_root: Path, arch: str) -> str:
    """Directory name of one build: the sources it includes and its flags."""
    from mori.jit.cache import _hash_tree

    sources = _hash_tree(_key_sources(mori_root))
    flags = "|".join(_compile_flags(arch))
    return hashlib.sha256(f"{sources}|{flags}".encode()).hexdigest()[:12]


def _check_key_covers(mori_root: Path, include_trace: str) -> None:
    """Fail if the compile read a mori file that the build key does not hash.

    *include_trace* is the compiler's -H output. Without this a new #include
    outside _key_sources would leave stale bitcode in place after an edit.
    """
    own = [(mori_root / d).resolve() for d in ("include", "src", "3rdparty")]
    covered = [p.resolve() for p in _key_sources(mori_root)]
    for line in include_trace.splitlines():
        match = re.match(r"^\.+ (\S.*)$", line)
        if match is None:
            continue
        path = Path(match.group(1)).resolve()
        if not any(tree in path.parents for tree in own):
            continue  # a system or HIP header
        if not any(c == path or c in path.parents for c in covered):
            raise RuntimeError(
                f"{path} is included by {_WRAPPER} but is not in the bitcode's build "
                "key: add it to _key_sources()"
            )


def build_dir(root: Path, arch: str, mori_root: Path) -> Path:
    """Where the build of *mori_root*'s sources for *arch* lives under *root*."""
    return Path(root) / arch / _build_key(mori_root, arch)


def _aot_roots() -> "list[Path]":
    roots = []
    env = os.environ.get(_AOT_ENV)
    if env:
        roots.append(Path(env))
    roots.append(default_aot_dir())
    return roots


def default_aot_dir() -> Path:
    """Where ``python -m mori.cco.device.aot`` writes by default."""
    return Path(__file__).resolve().parent / "aot"


def _jit_root() -> Path:
    from mori.jit.cache import get_cache_root

    return get_cache_root() / "cco_bitcode"


def _strip_fixed_parameters(ir_text: str) -> str:
    """Take out of the IR what would tie the bitcode to one consumer.

    llvm.lifetime intrinsics: Triton's LLVM rejects them. The code object version:
    FlyDSL (v6) and Triton (v5) each refuse a bitcode carrying the other's module
    flag, and the kernel's own module sets it anyway. Clang before ROCm 7.2 also
    writes it as the global __oclc_ABI_version.
    """
    ir_text = re.sub(r"^.*llvm\.lifetime\..*$", "", ir_text, flags=re.MULTILINE)
    abi = re.search(
        r"^@__oclc_ABI_version = [^\n]*?((?:addrspace\(\d+\) )?constant i32) \d+[^\n]*$",
        ir_text,
        re.MULTILINE,
    )
    if abi is not None:
        used = ir_text.count("@__oclc_ABI_version") > 1
        declaration = f"@__oclc_ABI_version = external {abi.group(1)}" if used else ""
        ir_text = ir_text.replace(abi.group(0), declaration)
    node = re.search(
        r'^(!\d+) = !\{i32 \d+, !"amdhsa_code_object_version", i32 \d+\}$',
        ir_text,
        re.MULTILINE,
    )
    if node is None:
        return ir_text

    def drop(match: "re.Match[str]") -> str:
        kept = [
            n.strip() for n in match.group(1).split(",") if n.strip() != node.group(1)
        ]
        return "!llvm.module.flags = !{" + ", ".join(kept) + "}"

    return re.sub(
        r"^!llvm\.module\.flags = !\{([^}]*)\}", drop, ir_text, flags=re.MULTILINE
    )


def _nic_params_ir(ir_text: str, provider: int, ccqe: int) -> str:
    """The module that defines the bitcode's two parameters, as textual IR."""
    header = [line for line in ir_text.splitlines()[:16] if line.startswith("target ")]
    lines = ["; Parameters of libmori_cco_device.bc. Link after it.", *header, ""]
    for symbol, value in ((_PROVIDER_SYMBOL, provider), (_CCQE_SYMBOL, ccqe)):
        decl = re.search(
            rf"^@{symbol} = external [^\n]*?(addrspace\(\d+\) )?constant i32",
            ir_text,
            re.MULTILINE,
        )
        if decl is None:
            raise RuntimeError(f"{symbol} is not declared by the cco device bitcode")
        lines.append(
            f"@{symbol} = hidden local_unnamed_addr {decl.group(1) or ''}"
            f"constant i32 {value}, align 4"
        )
    return "\n".join(lines) + "\n"


def _toolchain(rocm_path: "str | None" = None) -> "tuple[str, str]":
    """(hipcc, opt). Raises FileNotFoundError when ROCm's compiler is missing."""
    from mori.jit.config import _find_tool

    rocm_path = rocm_path or os.environ.get("ROCM_PATH", "/opt/rocm")
    hipcc = os.path.join(rocm_path, "bin", "hipcc")
    if not os.path.isfile(hipcc):
        raise FileNotFoundError(f"hipcc not found at {hipcc}")
    return hipcc, _find_tool(rocm_path, "opt")


def _toolchain_id(hipcc: str) -> str:
    """The HIP and clang versions `hipcc --version` reports."""
    out = subprocess.run(
        [hipcc, "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout
    return (
        "\n".join([line.strip() for line in out.splitlines() if line.strip()][:2])
        + "\n"
    )


def toolchain_of(bc_path: Path) -> str:
    """The toolchain recorded for the build *bc_path* belongs to ("" if none)."""
    record = Path(bc_path).with_name(_TOOLCHAIN_FILENAME)
    return record.read_text() if record.is_file() else ""


def _run(cmd: "list[str]") -> str:
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if result.returncode:
        raise RuntimeError(
            f"{cmd[0]} failed ({result.returncode}):\n{result.stdout[-4000:]}"
        )
    return result.stdout


def build_cco_bitcode(
    arch: str,
    root: Path,
    *,
    mori_root: "Path | None" = None,
    rocm_path: "str | None" = None,
    force: bool = False,
) -> Path:
    """Build the bitcode and its NIC parameter modules for *arch* under *root*.

    The one build used ahead of time and on first use. Needs hipcc and the mori
    sources, no GPU and no NIC. Returns the bitcode path; a build already there is
    kept unless *force*.

    *rocm_path* names the ROCm whose hipcc compiles it (default: ``ROCM_PATH``).
    A bitcode can be read only by an LLVM at least as new as the one that wrote
    it, so one that ships in a wheel is built with the oldest ROCm in use. When it
    is named, a build already there is kept only if that toolchain made it.
    """
    from mori.jit.config import get_mori_source_root
    from mori.jit.core import FileBaton

    mori_root = mori_root or get_mori_source_root()
    if mori_root is None or not (mori_root / _WRAPPER).is_file():
        raise FileNotFoundError(f"mori sources not found (need {_WRAPPER})")

    out_dir = build_dir(root, arch, mori_root)
    bc_path = out_dir / _BC_FILENAME
    if bc_path.is_file() and not force:
        if rocm_path is None:
            return bc_path
        if toolchain_of(bc_path) == _toolchain_id(_toolchain(rocm_path)[0]):
            return bc_path
        force = True  # there, but made by another toolchain than the one asked for
    hipcc, opt = _toolchain(rocm_path)
    made_by = _toolchain_id(hipcc)
    out_dir.mkdir(parents=True, exist_ok=True)

    with FileBaton(
        out_dir / f".{_BC_FILENAME}.flock", wait_for=None if force else bc_path
    ) as baton:
        if not force and (baton.skipped or bc_path.is_file()):
            return bc_path
        with tempfile.TemporaryDirectory(prefix="mori_cco_bc_") as tmp:
            raw_bc, raw_ll, out_ll = (
                Path(tmp) / n for n in ("raw.bc", "raw.ll", "out.ll")
            )
            cmd = [hipcc, *_compile_flags(arch), "-H"]
            for d in (mori_root, mori_root / "include", mori_root / "src"):
                cmd += ["-I", str(d)]
            trace = _run([*cmd, str(mori_root / _WRAPPER), "-o", str(raw_bc)])
            _check_key_covers(mori_root, trace)
            _run([opt, "-S", str(raw_bc), "-o", str(raw_ll)])
            ir_text = _strip_fixed_parameters(raw_ll.read_text())
            out_ll.write_text(ir_text)

            # Readers take the bitcode as soon as it exists: write everything
            # else first, then move the bitcode into place.
            suffix = f".{os.getpid()}.tmp"
            files = {
                f"nic_{name}.ll": _nic_params_ir(ir_text, provider, ccqe)
                for name, (provider, ccqe) in _NIC_PARAMS.items()
            }
            files[_TOOLCHAIN_FILENAME] = made_by
            for name, text in files.items():
                tmp_file = out_dir / f".{name}{suffix}"
                tmp_file.write_text(text)
                os.replace(tmp_file, out_dir / name)
            tmp_bc = out_dir / f".{_BC_FILENAME}{suffix}"
            try:
                _run([opt, str(out_ll), "-o", str(tmp_bc)])
                os.replace(tmp_bc, bc_path)
            finally:
                tmp_bc.unlink(missing_ok=True)
    return bc_path


def _find_built(arch: str) -> "Path | None":
    """A build of the current sources: made ahead of time, else in the JIT cache."""
    from mori.jit.config import get_mori_source_root

    mori_root = get_mori_source_root()
    if mori_root is None or not (mori_root / _WRAPPER).is_file():
        # The sources are the key. Without them a build cannot be matched to this
        # mori, and a bitcode of another version corrupts memory rather than fails.
        raise FileNotFoundError(f"mori sources not found (need {_WRAPPER})")
    for root in (*_aot_roots(), _jit_root()):
        bc = build_dir(root, arch, mori_root) / _BC_FILENAME
        if bc.is_file():
            return bc
    return None


def _locate(arch: "str | None", build: bool = True) -> Path:
    env = os.environ.get("MORI_CCO_BC")
    if env:
        if not os.path.isfile(env):
            raise FileNotFoundError(f"MORI_CCO_BC={env} is not a file")
        return Path(env)

    if arch is None:
        from mori.jit.config import detect_gpu_arch

        try:
            arch = detect_gpu_arch(os.environ.get("ROCM_PATH", "/opt/rocm"))
        except RuntimeError as e:
            raise FileNotFoundError(f"{_BC_FILENAME}: {e}") from e
    built = _find_built(arch)
    if built is not None:
        return built

    where = f"{[str(r) for r in _aot_roots()]} and the JIT cache"
    how = f"`python -m mori.cco.device.aot --arch {arch}`"
    jit_off = os.environ.get("MORI_DISABLE_JIT", "").lower() in ("1", "true", "on")
    if not build or jit_off:
        why = "MORI_DISABLE_JIT is set" if jit_off else "build=False"
        raise FileNotFoundError(
            f"No {_BC_FILENAME} for {arch} of these sources in {where}, and "
            f"{why}. Build it with {how}."
        )
    try:
        return build_cco_bitcode(arch, _jit_root())
    except Exception as e:
        raise FileNotFoundError(
            f"No {_BC_FILENAME} for {arch} of these sources in {where}, and building "
            f"it on first use failed:\n{e}\n"
            f"Build it where hipcc is available with {how}, or set MORI_CCO_BC."
        ) from e


def find_cco_link_libs(arch: "str | None" = None, *, build: bool = True) -> "list[str]":
    """What a kernel links, in order: the bitcode, then its NIC parameter module.

    The order matters: both frameworks link a library only for symbols already
    referenced, and the parameters are referenced by the bitcode. A bitcode built
    for one NIC (before the parameters existed) is linked alone.

    *arch* defaults to this machine's GPU. With ``build=False`` only a prebuilt
    bitcode is taken.
    """
    libs = _cached_libs.get(arch)
    if libs is None:
        bc = _locate(arch, build)
        libs = [str(bc)]
        params = bc.with_name(f"nic_{nic_config()}.ll")
        if params.is_file():
            libs.append(str(params))
        elif _PROVIDER_SYMBOL.encode() in bc.read_bytes():  # names are stored as bytes
            raise FileNotFoundError(
                f"{bc} takes its NIC as a link-time parameter, but {params.name} is "
                "not next to it: copy the whole build directory, not the bitcode alone"
            )
        _cached_libs[arch] = libs
    return list(libs)


def find_cco_bitcode(cov: "int | None" = None, *, arch: "str | None" = None) -> str:
    """Return the absolute path to ``libmori_cco_device.bc``.

    *cov* is accepted for older callers and ignored: one bitcode serves both code
    object versions. Link it together with its parameters: ``find_cco_link_libs()``.
    """
    return find_cco_link_libs(arch)[0]


def get_bitcode_path(cov: "int | None" = None) -> str:
    """Alias for :func:`find_cco_bitcode`."""
    return find_cco_bitcode(cov)


def main(argv: "list[str] | None" = None) -> int:
    """`python -m mori.cco.device.aot`: build the bitcode ahead of time."""
    from mori.jit.config import _SUPPORTED_ARCHS, _match_archs, detect_gpu_arch

    parser = argparse.ArgumentParser(
        prog="python -m mori.cco.device.aot",
        description="Build the cco device bitcode ahead of time. Needs hipcc; no GPU, no NIC.",
    )
    parser.add_argument(
        "--arch",
        nargs="+",
        choices=_SUPPORTED_ARCHS,
        metavar="ARCH",
        help=f"GPU archs to build, from {_SUPPORTED_ARCHS} "
        "(default: MORI_GPU_ARCHS, else this machine's GPU)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=f"output root (default: {default_aot_dir()}; elsewhere, point {_AOT_ENV} at it)",
    )
    parser.add_argument(
        "--rocm-path",
        help="ROCm whose hipcc compiles it (default: ROCM_PATH). Readers need an LLVM "
        "at least as new, so pick the oldest ROCm the bitcode must serve",
    )
    parser.add_argument(
        "--force", action="store_true", help="rebuild even if already built"
    )
    args = parser.parse_args(argv)

    archs = args.arch or _match_archs(os.environ.get("MORI_GPU_ARCHS", ""))
    if not archs:
        try:
            archs = [detect_gpu_arch(os.environ.get("ROCM_PATH", "/opt/rocm"))]
        except RuntimeError:
            parser.error("no GPU detected: name the archs with --arch")
    root = args.out or default_aot_dir()

    from concurrent.futures import ThreadPoolExecutor

    def build(arch: str):
        start = time.time()
        try:
            path = build_cco_bitcode(
                arch, root, rocm_path=args.rocm_path, force=args.force
            )
            return arch, path, time.time() - start
        except Exception as e:
            return arch, e, time.time() - start

    failed = 0
    with ThreadPoolExecutor(max_workers=len(archs)) as pool:
        for arch, result, seconds in pool.map(build, archs):
            if isinstance(result, Exception):
                failed += 1
                print(
                    f"[mori-cco] {arch}: FAILED ({seconds:.0f}s)\n{result}",
                    file=sys.stderr,
                )
            else:
                size = result.stat().st_size / 1e6
                made_by = (toolchain_of(result).splitlines() or ["unknown toolchain"])[
                    -1
                ]
                print(f"[mori-cco] {arch}: {result} ({size:.2f} MB, {seconds:.0f}s)")
                print(f"[mori-cco] {arch}: built by {made_by.split(' (')[0]}")
    return 1 if failed else 0
