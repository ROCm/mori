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
"""The cco device bitcode: one per GPU arch, the NIC and CCQE given at kernel link.

None of this needs a GPU or a NIC; the build case needs hipcc.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from mori.cco.device import bitcode
from mori.jit import config as jit_config
from mori.jit import core as jit_core
from mori.jit.config import _find_tool, get_mori_source_root

_IR = """\
target datalayout = "e-p:64:64-p1:64:64-A5-G1"
target triple = "amdgcn-amd-amdhsa"

@__oclc_ABI_version = weak_odr hidden local_unnamed_addr addrspace(4) constant i32 600
@__mori_cco_gda_provider = external protected local_unnamed_addr addrspace(1) constant i32, align 4
@__mori_ionic_ccqe = external protected local_unnamed_addr addrspace(1) constant i32, align 4

define i32 @cco_x() {
  call void @llvm.lifetime.start.p5(i64 4, ptr addrspace(5) null)
  ret i32 0
}

!llvm.module.flags = !{!0, !1}
!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
!1 = !{i32 1, !"wchar_size", i32 4}
"""

_ENV = (
    "MORI_CCO_BC",
    "MORI_CCO_AOT_DIR",
    "MORI_CCO_NIC",
    "MORI_DEVICE_NIC",
    "MORI_DISABLE_JIT",
    "MORI_GPU_ARCHS",
    "MORI_JIT_CACHE_DIR",
)


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """No cached lookup, none of the settings a lookup reads, and an empty
    package AOT dir: a wheel may ship builds there (gfx1250 among them), and
    _aot_roots() searches it whatever MORI_CCO_AOT_DIR says."""
    monkeypatch.setattr(bitcode, "_cached_libs", {})
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(bitcode, "default_aot_dir", lambda: tmp_path / "no-aot")
    return monkeypatch


def test_bitcode_drops_what_ties_it_to_one_consumer():
    out = bitcode._strip_fixed_parameters(_IR)
    assert "llvm.lifetime" not in out
    assert (
        "!llvm.module.flags = !{!1}" in out
    )  # the code object version is the kernel's to set
    assert '!"wchar_size"' in out
    assert "__oclc_ABI_version" not in out  # unused: gone, not left at one version
    used = _IR.replace(
        "ret i32 0", "%v = load i32, ptr addrspace(4) @__oclc_ABI_version\n  ret i32 %v"
    )
    assert (
        "@__oclc_ABI_version = external addrspace(4) constant i32\n"
        in bitcode._strip_fixed_parameters(used)
    )


@pytest.mark.parametrize("name, values", sorted(bitcode._NIC_PARAMS.items()))
def test_nic_parameter_module_defines_both_constants(name, values):
    text = bitcode._nic_params_ir(_IR, *values)
    assert 'target datalayout = "e-p:64:64-p1:64:64-A5-G1"' in text
    assert (
        f"@__mori_cco_gda_provider = hidden local_unnamed_addr addrspace(1) constant i32 {values[0]},"
        in text
    )
    assert (
        f"@__mori_ionic_ccqe = hidden local_unnamed_addr addrspace(1) constant i32 {values[1]},"
        in text
    )


def test_provider_numbers_are_the_enum_the_device_code_switches_on():
    root = get_mori_source_root()
    if root is None:
        pytest.skip("mori sources not available")
    header = (
        root / "include/mori/core/transport/rdma/core_device_types.hpp"
    ).read_text()
    enum = dict(re.findall(r"^\s*(MLX5|BNXT|PSD)\s*=\s*(\d+),", header, re.MULTILINE))
    assert {nic: provider for nic, (provider, _) in bitcode._NIC_PARAMS.items()} == {
        "mlx5": int(enum["MLX5"]),
        "bnxt": int(enum["BNXT"]),
        "ionic": int(enum["PSD"]),
        "ionic_ccqe": int(enum["PSD"]),
    }


@pytest.mark.parametrize(
    "nic, ccqe, expected",
    [
        ("mlx5", False, "mlx5"),
        ("bnxt", True, "bnxt"),
        ("ionic", False, "ionic"),
        ("ionic", True, "ionic_ccqe"),
    ],
)
def test_nic_parameters_follow_what_the_host_side_will_use(fresh, nic, ccqe, expected):
    fresh.setattr(jit_config, "detect_nic_type", lambda: nic)
    fresh.setattr(jit_core, "is_ccqe_enabled", lambda: ccqe)
    assert bitcode.nic_config() == expected


def test_mori_cco_nic_names_the_parameters_for_another_machine(fresh):
    fresh.setattr(jit_config, "detect_nic_type", lambda: "mlx5")
    fresh.setattr(jit_core, "is_ccqe_enabled", lambda: False)
    fresh.setenv("MORI_CCO_NIC", "ionic_ccqe")
    assert bitcode.nic_config() == "ionic_ccqe"
    fresh.setenv("MORI_CCO_NIC", "ionic-ccqe")
    with pytest.raises(ValueError, match="MORI_CCO_NIC"):
        bitcode.nic_config()


def _fake_build(root: Path, arch: str) -> Path:
    out = bitcode.build_dir(root, arch, get_mori_source_root())
    out.mkdir(parents=True)
    (out / bitcode._BC_FILENAME).write_bytes(b"BC __mori_cco_gda_provider")
    for name in bitcode._NIC_PARAMS:
        (out / f"nic_{name}.ll").write_text("")
    (out / bitcode._TOOLCHAIN_FILENAME).write_text("clang A\n")
    return out


def _no_compiler(*_args, **_kwargs):
    raise AssertionError("nothing may compile here")


def test_ahead_of_time_build_is_found_without_a_compiler(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = _fake_build(tmp_path, "gfx950")
    fresh.setenv("MORI_CCO_AOT_DIR", str(tmp_path))
    fresh.setenv("MORI_GPU_ARCHS", "gfx950")
    fresh.setenv("MORI_CCO_NIC", "ionic_ccqe")
    fresh.setattr(bitcode, "build_cco_bitcode", _no_compiler)
    fresh.setattr(bitcode, "_toolchain", _no_compiler)
    # Bitcode first: both frameworks link a library only for symbols already referenced.
    assert bitcode.find_cco_link_libs() == [
        str(out / bitcode._BC_FILENAME),
        str(out / "nic_ionic_ccqe.ll"),
    ]
    assert bitcode.find_cco_bitcode(cov=5) == bitcode.find_cco_bitcode(cov=6)


def test_build_on_first_use_goes_to_the_jit_cache(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    fresh.setenv("MORI_JIT_CACHE_DIR", str(tmp_path / "jit"))
    fresh.setenv("MORI_GPU_ARCHS", "gfx942")
    fresh.setenv("MORI_CCO_NIC", "mlx5")
    built = []

    def fake_build(arch, root, **_kwargs):
        built.append((arch, Path(root)))
        return _fake_build(Path(root), arch) / bitcode._BC_FILENAME

    fresh.setattr(bitcode, "build_cco_bitcode", fake_build)
    libs = bitcode.find_cco_link_libs()
    # The same build function, pointed at the JIT cache instead of the AOT dir.
    assert built == [("gfx942", tmp_path / "jit" / "cco_bitcode")]
    assert Path(libs[1]).name == "nic_mlx5.ll"


def test_nothing_built_and_jit_off_is_an_error_not_an_old_file(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    fresh.setenv("MORI_JIT_CACHE_DIR", str(tmp_path / "jit"))
    fresh.setenv("MORI_GPU_ARCHS", "gfx950")
    fresh.setenv("MORI_DISABLE_JIT", "1")
    fresh.setattr(bitcode, "build_cco_bitcode", _no_compiler)
    with pytest.raises(FileNotFoundError, match="mori.cco.device.aot --arch gfx950"):
        bitcode.find_cco_link_libs()


def test_without_sources_no_build_is_taken_on_trust(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    _fake_build(tmp_path, "gfx950")  # present, but nothing to match it against
    fresh.setenv("MORI_CCO_AOT_DIR", str(tmp_path))
    fresh.setenv("MORI_GPU_ARCHS", "gfx950")
    fresh.setattr(jit_config, "get_mori_source_root", lambda: None)
    with pytest.raises(FileNotFoundError, match="mori sources not found"):
        bitcode.find_cco_link_libs()


def test_explicit_bitcode_links_alone_only_if_it_was_built_for_one_nic(fresh, tmp_path):
    bc = tmp_path / "libmori_cco_device.bc"
    bc.write_bytes(b"BC cco_gda_put__it__none")
    fresh.setenv("MORI_CCO_BC", str(bc))
    fresh.setenv("MORI_CCO_NIC", "bnxt")
    assert bitcode.find_cco_link_libs() == [str(bc)]  # carries its own NIC

    fresh.setattr(bitcode, "_cached_libs", {})
    bc.write_bytes(b"BC cco_gda_put__it__none __mori_cco_gda_provider")
    with pytest.raises(FileNotFoundError, match="nic_bnxt.ll"):
        bitcode.find_cco_link_libs()  # copied without its parameter modules
    (tmp_path / "nic_bnxt.ll").write_text("")
    assert bitcode.find_cco_link_libs() == [str(bc), str(tmp_path / "nic_bnxt.ll")]

    fresh.setattr(bitcode, "_cached_libs", {})
    fresh.setenv("MORI_CCO_BC", str(tmp_path / "missing.bc"))
    with pytest.raises(FileNotFoundError, match="MORI_CCO_BC"):
        bitcode.find_cco_link_libs()


def test_a_named_arch_gets_its_own_build_and_build_false_never_compiles(
    fresh, tmp_path
):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = {arch: _fake_build(tmp_path, arch) for arch in ("gfx942", "gfx950")}
    fresh.setenv("MORI_CCO_AOT_DIR", str(tmp_path))
    fresh.setenv("MORI_JIT_CACHE_DIR", str(tmp_path / "jit"))
    fresh.setenv("MORI_GPU_ARCHS", "gfx942")  # this machine's
    fresh.setenv("MORI_CCO_NIC", "mlx5")
    fresh.setattr(bitcode, "build_cco_bitcode", _no_compiler)
    # One process compiling for several archs: each its own, whatever came first.
    assert bitcode.find_cco_link_libs() == bitcode.find_cco_link_libs("gfx942")
    for arch in ("gfx950", "gfx942"):
        assert bitcode.find_cco_link_libs(arch) == [
            str(out[arch] / bitcode._BC_FILENAME),
            str(out[arch] / "nic_mlx5.ll"),
        ]
    assert bitcode.find_cco_bitcode(arch="gfx950") == str(
        out["gfx950"] / bitcode._BC_FILENAME
    )
    with pytest.raises(FileNotFoundError, match="build=False"):
        bitcode.find_cco_link_libs("gfx1250", build=False)


def test_flydsl_binding_links_the_bitcode_of_the_arch_flydsl_compiles_for(monkeypatch):
    pytest.importorskip("flydsl")
    from mori.cco.device.flydsl import _internal

    asked, externs, linked = [], [], []

    def find(arch=None, **_kwargs):
        asked.append(arch)
        return [f"/{arch}/libmori_cco_device.bc"]

    def link_extern(proto, bitcode_path, module_init_fn):
        externs.append(bitcode_path)
        return lambda *args: linked.append(bitcode_path)

    monkeypatch.setattr(_internal, "find_cco_link_libs", find)
    monkeypatch.setattr(
        _internal, "_load_flydsl", lambda: (lambda *a, **k: None, link_extern)
    )
    extern = _internal._ffi("cco_lsa_ptr", ["uint64"], "uint64")
    monkeypatch.delenv("ARCH", raising=False)
    for arch in ("gfx950", "gfx1250", "gfx950"):
        monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
        extern(1)
    # FlyDSL <= 0.4 compiles for ARCH when it is set, whatever FLYDSL_GPU_ARCH says;
    # 0.5 dropped ARCH.
    from flydsl.utils import env as flydsl_env

    reads_arch = hasattr(type(flydsl_env.compile), "arch")
    monkeypatch.setenv("ARCH", "gfx942")
    extern(1)
    calls = ("gfx950", "gfx1250", "gfx950", "gfx942" if reads_arch else "gfx950")
    assert asked == list(calls)  # every call asks: the lookup is what caches
    assert linked == [f"/{a}/libmori_cco_device.bc" for a in calls]
    # One extern per bitcode, built on its first call.
    assert externs == [f"/{a}/libmori_cco_device.bc" for a in dict.fromkeys(calls)]


def test_flydsl_binding_links_the_nic_parameters_only_for_wrappers_that_read_them(
    monkeypatch,
):
    pytest.importorskip("flydsl")
    from flydsl.compiler.kernel_function import CompilationContext

    from mori.cco.device.flydsl import _internal

    linked = []
    ctx = type("Ctx", (), {"add_link_lib": lambda self, path: linked.append(path)})()
    monkeypatch.setattr(CompilationContext, "get_current", classmethod(lambda cls: ctx))
    monkeypatch.setattr(
        _internal, "find_cco_link_libs", lambda arch=None: ["/bc", "/nic_mlx5.ll"]
    )
    monkeypatch.setattr(
        _internal,
        "_load_flydsl",
        lambda: (lambda *a, **k: None, lambda *a, **k: (lambda *args: None)),
    )
    # LSA, SDMA and DevComm wrappers are the same for every NIC: the bitcode alone.
    for symbol in ("cco_lsa_ptr", "cco_sdma_quiet_queue", "cco_devcomm_rank"):
        _internal._ffi(symbol, ["uint64"], "uint64")(1)
    assert linked == []
    gda = _internal._ffi("cco_gda_wait_signal__thread", ["uint64"], "int32")
    gda(1)
    assert linked == ["/nic_mlx5.ll"]
    # The next kernel may be for another NIC (MORI_CCO_NIC): asked again each call.
    monkeypatch.setattr(
        _internal, "find_cco_link_libs", lambda arch=None: ["/bc", "/nic_ionic.ll"]
    )
    gda(1)
    assert linked == ["/nic_mlx5.ll", "/nic_ionic.ll"]


def test_build_key_must_cover_every_mori_file_the_wrapper_includes(tmp_path):
    inc = tmp_path / "include" / "mori"
    (inc / "cco").mkdir(parents=True)
    (inc / "umbp").mkdir()
    for name in ("cco/cco.hpp", "cco/table.inc", "hip_compat.hpp", "umbp/x.hpp"):
        (inc / name).write_text("")
    covered = f". {inc}/cco/cco.hpp\n.. {inc}/hip_compat.hpp\n. /opt/rocm/include/hip/hip_runtime.h\n"
    # A toolchain that lives under the checkout (a venv) is not mori's to hash.
    covered += f". {tmp_path}/.venv/rocm/include/hip/hip_runtime.h\n"
    bitcode._check_key_covers(tmp_path, covered)
    with pytest.raises(RuntimeError, match="umbp/x.hpp.*_key_sources"):
        bitcode._check_key_covers(tmp_path, covered + f"... {inc}/umbp/x.hpp\n")
    # In a hashed directory, but of a suffix the key does not hash.
    with pytest.raises(RuntimeError, match="cco/table.inc.*_KEY_SUFFIXES"):
        bitcode._check_key_covers(tmp_path, covered + f".. {inc}/cco/table.inc\n")


def test_build_key_covers_the_recipe_as_well_as_the_sources(fresh, tmp_path):
    root = get_mori_source_root()
    if root is None:
        pytest.skip("mori sources not available")
    key = bitcode._build_key(root, "gfx950")
    assert key != bitcode._build_key(root, "gfx942")
    # What is stripped and the NIC parameter modules are made by bitcode.py: a
    # change there must not leave the builds it made before in place.
    edited = tmp_path / "bitcode.py"
    edited.write_bytes(Path(bitcode.__file__).read_bytes() + b"# edited\n")
    fresh.setattr(bitcode, "__file__", str(edited))
    assert bitcode._build_key(root, "gfx950") != key


def test_a_named_toolchain_keeps_only_a_build_it_made(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = _fake_build(tmp_path, "gfx950")
    fresh.setattr(bitcode, "_toolchain", lambda rocm_path=None: ("hipcc", "opt"))
    fresh.setattr(bitcode, "_run", _no_compiler)

    fresh.setattr(bitcode, "_toolchain_id", lambda hipcc: "clang B\n")
    # Not named: whatever is there serves.
    assert bitcode.build_cco_bitcode("gfx950", tmp_path) == out / bitcode._BC_FILENAME
    # Named, and another one made it: rebuilt rather than silently kept.
    with pytest.raises(AssertionError, match="nothing may compile"):
        bitcode.build_cco_bitcode("gfx950", tmp_path, rocm_path="/opt/rocm-b")
    fresh.setattr(bitcode, "_toolchain_id", lambda hipcc: "clang A\n")
    assert bitcode.build_cco_bitcode(
        "gfx950", tmp_path, rocm_path="/opt/rocm-a"
    ).is_file()


def _fake_toolchain(fresh, made_by: str, *, final_step_fails: bool = False):
    """Stand in for hipcc and opt: `made_by` compiles _IR."""
    calls = []

    def run(cmd):
        calls.append(cmd[0])
        out = Path(cmd[-1])
        if cmd[0] == "hipcc":
            out.write_bytes(b"raw")
        elif "-S" in cmd:
            out.write_text(_IR)
        elif final_step_fails:
            raise RuntimeError("opt failed")
        else:
            out.write_bytes(f"BC by {made_by} __mori_cco_gda_provider".encode())
        return ""

    fresh.setattr(bitcode, "_toolchain", lambda rocm_path=None: ("hipcc", "opt"))
    fresh.setattr(bitcode, "_toolchain_id", lambda hipcc: made_by)
    fresh.setattr(bitcode, "_run", run)
    return calls


@pytest.mark.parametrize("missing", ["nic_ionic.ll", "toolchain.txt"])
def test_a_build_missing_a_file_is_made_again(fresh, tmp_path, missing):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = _fake_build(tmp_path, "gfx950")
    (out / missing).unlink()
    calls = _fake_toolchain(fresh, "clang A\n")
    bc = bitcode.build_cco_bitcode("gfx950", tmp_path)
    assert calls == ["hipcc", "opt", "opt"]
    assert (out / missing).is_file() and bc.read_bytes().startswith(b"BC by clang A")
    assert bitcode.build_cco_bitcode("gfx950", tmp_path) == bc and len(calls) == 3


def test_a_rebuild_cut_short_does_not_pass_the_old_bitcode_off_as_the_new(
    fresh, tmp_path
):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = _fake_build(tmp_path, "gfx950")  # made by "clang A"
    bc = out / bitcode._BC_FILENAME
    old = bc.read_bytes()

    _fake_toolchain(fresh, "clang B\n", final_step_fails=True)
    with pytest.raises(RuntimeError, match="opt failed"):
        bitcode.build_cco_bitcode("gfx950", tmp_path, rocm_path="/opt/rocm-b")
    # The old bitcode is still what lookups read, but nothing calls it clang B's.
    assert bc.read_bytes() == old and bitcode.toolchain_of(bc) != "clang B\n"
    assert [f.name for f in out.iterdir() if ".tmp" in f.name] == []

    calls = _fake_toolchain(fresh, "clang B\n")
    bitcode.build_cco_bitcode("gfx950", tmp_path, rocm_path="/opt/rocm-b")
    assert calls == ["hipcc", "opt", "opt"]  # made again, not kept
    assert bc.read_bytes().startswith(b"BC by clang B")
    assert bitcode.toolchain_of(bc) == "clang B\n"


def test_a_failed_compile_leaves_the_build_already_there_untouched(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = _fake_build(tmp_path, "gfx950")
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    fresh.setattr(bitcode, "_toolchain", lambda rocm_path=None: ("hipcc", "opt"))
    fresh.setattr(bitcode, "_toolchain_id", lambda hipcc: "clang B\n")
    fresh.setattr(bitcode, "_run", _no_compiler)
    with pytest.raises(AssertionError, match="nothing may compile"):
        bitcode.build_cco_bitcode("gfx950", tmp_path, force=True)
    after = {f.name: f.read_bytes() for f in out.iterdir() if f.suffix != ".flock"}
    assert after == before


def test_lookup_follows_a_setting_changed_inside_the_process(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    _fake_build(tmp_path / "a", "gfx950")
    fresh.setattr(jit_config, "detect_nic_type", lambda: "mlx5")
    fresh.setattr(jit_core, "is_ccqe_enabled", lambda: False)
    fresh.setattr(bitcode, "build_cco_bitcode", _no_compiler)
    fresh.setenv("MORI_CCO_AOT_DIR", str(tmp_path / "a"))

    def nic():
        return Path(bitcode.find_cco_link_libs("gfx950")[1]).name

    # Kernels for several target machines compiled by one process.
    assert nic() == "nic_mlx5.ll"
    fresh.setenv("MORI_CCO_NIC", "ionic_ccqe")
    assert nic() == "nic_ionic_ccqe.ll"
    fresh.delenv("MORI_CCO_NIC")
    assert nic() == "nic_mlx5.ll"

    other = _fake_build(tmp_path / "b", "gfx950")
    fresh.setenv("MORI_CCO_AOT_DIR", str(tmp_path / "b"))
    assert bitcode.find_cco_link_libs("gfx950")[0] == str(other / bitcode._BC_FILENAME)
    explicit = tmp_path / "explicit.bc"
    explicit.write_bytes(b"BC for one nic")
    fresh.setenv("MORI_CCO_BC", str(explicit))
    assert bitcode.find_cco_link_libs("gfx950") == [str(explicit)]


def test_build_leaves_nic_and_ccqe_as_link_time_parameters(tmp_path):
    """The real build: one bitcode, four parameter modules, each resolving it."""
    root = get_mori_source_root()
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    if root is None or not os.path.isfile(os.path.join(rocm, "bin", "hipcc")):
        pytest.skip("needs hipcc and the mori sources")
    arch = (os.environ.get("MORI_GPU_ARCHS") or "gfx942").split(";")[0].split(",")[0]
    bc = bitcode.build_cco_bitcode(arch, tmp_path)
    assert sorted(
        p.name for p in bc.parent.iterdir() if not p.name.startswith(".")
    ) == [
        "libmori_cco_device.bc",
        "nic_bnxt.ll",
        "nic_ionic.ll",
        "nic_ionic_ccqe.ll",
        "nic_mlx5.ll",
        "toolchain.txt",
    ]
    assert "clang version" in bitcode.toolchain_of(bc)
    data = bc.read_bytes()
    assert b"__mori_cco_gda_provider" in data and b"__mori_ionic_ccqe" in data
    try:
        nm, link, dis = (
            _find_tool(rocm, t) for t in ("llvm-nm", "llvm-link", "llvm-dis")
        )
    except FileNotFoundError as e:
        pytest.skip(f"built, but this ROCm cannot inspect it: {e}")

    def symbols(path, flag):
        out = subprocess.run(
            [nm, flag, "--format=posix", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return {line.split()[0] for line in out.stdout.splitlines() if line}

    # The parameters are all the bitcode needs from outside: no device library.
    assert symbols(bc, "--undefined-only") == {
        "__mori_cco_gda_provider",
        "__mori_ionic_ccqe",
    }
    defined = symbols(bc, "--defined-only")
    # SDMA is always compiled in, whatever the host library was built with.
    assert {"cco_gda_put__it__none", "cco_sdma_quiet_queue", "cco_lsa_ptr"} <= defined
    assert {"cco_gda_put__it__wadd", "cco_gda_counter__warp", "cco_gda_rank"} <= defined
    text = subprocess.run(
        [dis, "-o", "-", str(bc)], check=True, capture_output=True, text=True
    ).stdout
    assert "amdhsa_code_object_version" not in text and "__oclc_ABI_version" not in text

    # needs_nic_params() against the bitcode: a wrapper reads the parameters,
    # itself or through what it calls, exactly when the rule says so.
    bodies = dict(
        re.findall(
            r'^define [^@\n]*@"?([-\w.$]+)"?\([^\n]*\{\n(.*?)^\}', text, re.M | re.S
        )
    )
    reads = {}

    def reads_params(name, seen=()):
        if name not in reads:
            refs = set(re.findall(r'@"?([-\w.$]+)"?', bodies[name]))
            reads[name] = bool(
                refs & {"__mori_cco_gda_provider", "__mori_ionic_ccqe"}
            ) or any(
                reads_params(r, (*seen, name))
                for r in refs
                if r in bodies and r not in seen and r != name
            )
        return reads[name]

    wrappers = [name for name in bodies if name.startswith("cco_")]
    assert len(wrappers) > 100
    wrong = [w for w in wrappers if reads_params(w) != bitcode.needs_nic_params(w)]
    assert wrong == []

    for params in bc.parent.glob("nic_*.ll"):
        linked = tmp_path / f"{params.stem}.bc"
        subprocess.run([link, str(bc), str(params), "-o", str(linked)], check=True)
        assert symbols(linked, "--undefined-only") == set()
    shutil.rmtree(bc.parent)


def test_gfx1250s_bitcode_assembles(tmp_path):
    """The bitcode is built for gfx1250 too, with -emit-llvm, which keeps inline
    asm as text: an instruction gfx1250 lacks (gfx9's s_waitcnt in a fusion
    hook) builds fine and fails only when a kernel links it. Assembling the
    bitcode on its own parses every function's asm, the hooks' among them."""
    root = get_mori_source_root()
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    if root is None or not os.path.isfile(os.path.join(rocm, "bin", "hipcc")):
        pytest.skip("needs hipcc and the mori sources")
    try:
        clang = _find_tool(rocm, "clang")
    except FileNotFoundError as e:
        pytest.skip(f"built, but this ROCm cannot assemble it: {e}")
    bc = bitcode.build_cco_bitcode("gfx1250", tmp_path)
    run = subprocess.run(
        [clang, "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1250", "-c", str(bc)]
        + ["-o", str(tmp_path / "cco.o")],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    shutil.rmtree(bc.parent)
