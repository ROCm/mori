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
def fresh(monkeypatch):
    """No cached lookup and none of the settings a lookup reads."""
    monkeypatch.setattr(bitcode, "_cached_libs", None)
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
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
    fresh.setattr(bitcode, "default_aot_dir", lambda: tmp_path / "none")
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
    fresh.setattr(bitcode, "default_aot_dir", lambda: tmp_path / "none")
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

    fresh.setattr(bitcode, "_cached_libs", None)
    bc.write_bytes(b"BC cco_gda_put__it__none __mori_cco_gda_provider")
    with pytest.raises(FileNotFoundError, match="nic_bnxt.ll"):
        bitcode.find_cco_link_libs()  # copied without its parameter modules
    (tmp_path / "nic_bnxt.ll").write_text("")
    assert bitcode.find_cco_link_libs() == [str(bc), str(tmp_path / "nic_bnxt.ll")]

    fresh.setattr(bitcode, "_cached_libs", None)
    fresh.setenv("MORI_CCO_BC", str(tmp_path / "missing.bc"))
    with pytest.raises(FileNotFoundError, match="MORI_CCO_BC"):
        bitcode.find_cco_link_libs()


def test_build_key_must_cover_every_mori_file_the_wrapper_includes(tmp_path):
    inc = tmp_path / "include" / "mori"
    (inc / "cco").mkdir(parents=True)
    (inc / "umbp").mkdir()
    (inc / "hip_compat.hpp").write_text("")
    covered = f". {inc}/cco/cco.hpp\n.. {inc}/hip_compat.hpp\n. /opt/rocm/include/hip/hip_runtime.h\n"
    # A toolchain that lives under the checkout (a venv) is not mori's to hash.
    covered += f". {tmp_path}/.venv/rocm/include/hip/hip_runtime.h\n"
    bitcode._check_key_covers(tmp_path, covered)
    with pytest.raises(RuntimeError, match="umbp/x.hpp.*_key_sources"):
        bitcode._check_key_covers(tmp_path, covered + f"... {inc}/umbp/x.hpp\n")


def test_a_named_toolchain_keeps_only_a_build_it_made(fresh, tmp_path):
    if get_mori_source_root() is None:
        pytest.skip("mori sources not available")
    out = _fake_build(tmp_path, "gfx950")
    (out / bitcode._TOOLCHAIN_FILENAME).write_text("clang A\n")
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
    text = subprocess.run(
        [dis, "-o", "-", str(bc)], check=True, capture_output=True, text=True
    ).stdout
    assert "amdhsa_code_object_version" not in text and "__oclc_ABI_version" not in text

    for params in bc.parent.glob("nic_*.ll"):
        linked = tmp_path / f"{params.stem}.bc"
        subprocess.run([link, str(bc), str(params), "-o", str(linked)], check=True)
        assert symbols(linked, "--undefined-only") == set()
    shutil.rmtree(bc.parent)
