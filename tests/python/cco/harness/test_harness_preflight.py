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
"""tools/cco/harness/preflight.py on the CPU: parsers on canned tool output, and the rules."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[4] / "tools" / "cco" / "harness"


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"cco_harness_{name}", HARNESS / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


preflight = _load("preflight")


def _agent(n, name, kind, marketing, cus=None):
    cu_line = f"  Compute Unit:            {cus}\n" if cus is not None else ""
    return f"""*******
Agent {n}
*******
  Name:                    {name}
  Uuid:                    {kind}-XX
  Marketing Name:          {marketing}
  Vendor Name:             AMD
  Device Type:             {kind}
{cu_line}  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--{name}:sramecc+:xnack-
"""


ROCMINFO = (
    "ROCk module version 6.12.12 is loaded\n"
    + _agent(
        1,
        "AMD EPYC 9575F 64-Core Processor",
        "CPU",
        "AMD EPYC 9575F 64-Core Processor",
        cus=128,
    )
    + _agent(2, "gfx950", "GPU", "AMD Instinct MI355X", cus=256)
    + _agent(3, "gfx950", "GPU", "AMD Instinct MI355X", cus=256)
)
MI300X = {"name": "gfx942", "marketing_name": "AMD Instinct MI300X", "cus": 304}
MI308X = {"name": "gfx942", "marketing_name": "AMD Instinct MI308X", "cus": 80}
IDLE = """============================ ROCm System Management Interface ============================
================================== KFD Processes ==================================
No KFD PIDs currently running
==================================================================================
"""
BUSY = """================================ KFD Processes =================================
KFD process information:
PID     PROCESS NAME  GPU(s)  VRAM USED   SDMA USED  CU OCCUPANCY
41213   python3       8       1234567890  0          0
=================================================================================
"""
TOPO = """=============================== Link Type between two GPUs ===============================
       GPU0         GPU1         GPU2
GPU0   0            XGMI         XGMI
GPU1   XGMI         0            PCIE
GPU2   XGMI         PCIE         0
================================== End of ROCm SMI Log ===================================
"""


def good_info(**overrides):
    info = {
        "host": "node",
        "env": {"MORI_ENABLE_SDMA": "1"},
        "repo": {
            "path": "/src/mori",
            "commit": "a" * 40,
            "branch": "b",
            "dirty": False,
        },
        "mori": {
            "path": "/src/mori/python/mori",
            "version": "1.0",
            "build_cco_sdma": True,
        },
        "rocm": {"version": "10.1.0", "source": "x"},
        "gpus": [{"name": "gfx950", "marketing_name": "AMD Instinct MI355X"}] * 8,
        "gpu_processes": [],
        "links": {"GPU0-GPU1": "XGMI", "GPU1-GPU0": "XGMI"},
        "dmabuf_move_notify": {"value": "y", "source": "/boot/config"},
    }
    info.update(overrides)
    return info


def levels(findings):
    return {f["code"]: f["level"] for f in findings}


def test_parsers_on_tool_output():
    assert preflight.parse_rocminfo(ROCMINFO) == [
        {"name": "gfx950", "marketing_name": "AMD Instinct MI355X", "cus": 256},
        {"name": "gfx950", "marketing_name": "AMD Instinct MI355X", "cus": 256},
    ]
    assert preflight.parse_rocminfo(
        _agent(1, "gfx942", "GPU", "AMD Instinct MI300X")
    ) == [{"name": "gfx942", "marketing_name": "AMD Instinct MI300X", "cus": None}]
    assert preflight.parse_showpids(IDLE) == []
    assert preflight.parse_showpids(BUSY) == [{"pid": 41213, "name": "python3"}]
    assert preflight.parse_showpids("garbage") is None
    links = preflight.parse_topotype(TOPO)
    assert (
        links["GPU0-GPU1"] == "XGMI"
        and links["GPU1-GPU2"] == "PCIE"
        and len(links) == 6
    )
    assert preflight.parse_build_flags("# generated\nBUILD_CCO_SDMA = True\n") is True
    assert preflight.parse_build_flags("BUILD_CCO_SDMA = False\n") is False
    assert preflight.parse_build_flags("") is None
    assert preflight.parse_kconfig("CONFIG_A=y\nCONFIG_DMABUF_MOVE_NOTIFY=y\n") == "y"
    assert preflight.parse_kconfig("# CONFIG_DMABUF_MOVE_NOTIFY is not set\n") == "n"
    assert preflight.parse_kconfig("CONFIG_A=y\n") is None


def test_a_good_environment_passes():
    assert levels(preflight.evaluate(good_info())) == {}


@pytest.mark.parametrize(
    "overrides, code, level",
    [
        ({"gpus": [{"name": "gfx1250", "marketing_name": "x"}]}, "arch", "FAIL"),
        ({"gpus": None}, "gpus", "FAIL"),
        ({"gpu_processes": [{"pid": 1, "name": "python3"}]}, "busy", "FAIL"),
        ({"gpu_processes": None}, "busy", "FAIL"),
        (
            {"mori": {"path": None, "version": None, "build_cco_sdma": None}},
            "mori",
            "FAIL",
        ),
        (
            {"mori": {"path": "/src/mori/python/mori", "build_cco_sdma": False}},
            "sdma-build",
            "FAIL",
        ),
        ({"env": {}}, "sdma-env", "FAIL"),
        ({"rocm": {"version": "7.2.26015", "source": "x"}}, "rocm-7.2", "WARN"),
        (
            {"dmabuf_move_notify": {"value": None, "source": None}},
            "dmabuf-move-notify",
            "WARN",
        ),
        ({"links": {"GPU0-GPU1": "PCIE"}}, "links", "WARN"),
        (
            {
                "mori": {
                    "path": "/sgl-workspace/mori/python/mori",
                    "build_cco_sdma": True,
                }
            },
            "mori-source",
            "WARN",
        ),
        (
            {"repo": {"path": "/src/mori", "commit": "a" * 40, "dirty": True}},
            "repo-dirty",
            "WARN",
        ),
    ],
)
def test_rules(overrides, code, level):
    assert levels(preflight.evaluate(good_info(**overrides))).get(code) == level


def test_overrides_relax_the_rules():
    busy = good_info(gpu_processes=[{"pid": 1, "name": "x"}])
    assert levels(preflight.evaluate(busy, allow_busy=True))["busy"] == "WARN"
    # BUILD_CCO_SDMA changes only the device JIT: it cannot make up for a host library built
    # without SDMA, nor take SDMA out of one built with it
    unbuilt = good_info(env={"MORI_ENABLE_SDMA": "1", "BUILD_CCO_SDMA": "ON"})
    unbuilt["mori"] = {"path": "/src/mori/python/mori", "build_cco_sdma": False}
    assert levels(preflight.evaluate(unbuilt))["sdma-build"] == "FAIL"
    off = good_info(env={"MORI_ENABLE_SDMA": "1", "BUILD_CCO_SDMA": "OFF"})
    assert levels(preflight.evaluate(off))["sdma-build"] == "FAIL"
    assert levels(preflight.evaluate(good_info(env={}), require_sdma=False)) == {}
    assert (
        levels(
            preflight.evaluate(good_info(gpus=[{"name": "gfx1250"}]), require_arch="")
        )
        == {}
    )


def test_an_mi300x_passes_without_naming_the_architecture():
    assert levels(preflight.evaluate(good_info(gpus=[MI300X] * 8))) == {}
    assert (
        levels(
            preflight.evaluate(
                good_info(gpus=[MI300X] * 8),
                require_arch="gfx942",
                require_gpu="MI300X",
            )
        )
        == {}
    )


@pytest.mark.parametrize(
    "gpus, kwargs, code",
    [
        ([MI300X, {"name": "gfx950", "marketing_name": "x"}], {}, "arch"),
        ([MI300X] * 8, {"require_arch": "gfx950"}, "arch"),
        (
            [{"name": "gfx950", "marketing_name": "x"}] * 8,
            {"require_arch": "gfx942"},
            "arch",
        ),
        ([MI308X] * 8, {"require_gpu": "MI300X"}, "gpu-model"),
        ([MI300X] * 7 + [MI308X], {"require_gpu": "mi300x"}, "gpu-model"),
    ],
)
def test_the_architecture_and_model_must_match(gpus, kwargs, code):
    assert (
        levels(preflight.evaluate(good_info(gpus=gpus), **kwargs)).get(code) == "FAIL"
    )


def test_every_supported_architecture_has_a_facts_file():
    facts = HARNESS.parents[2] / ".claude" / "skills" / "kernel-roofline-model" / "arch"
    for arch, name in preflight.SUPPORTED_ARCHS.items():
        assert (facts / name).is_file(), arch


def test_main_passes_the_required_architecture_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(
        preflight, "collect", lambda repo=None: good_info(gpus=[MI308X] * 8)
    )
    out = tmp_path / "env.json"
    assert preflight.main(["--out", str(out), "--require-arch", "gfx942"]) == 0
    assert preflight.main(["--out", str(out), "--require-gpu", "MI300X"]) == 1
    record = json.loads(out.read_text())
    assert [f["code"] for f in record["findings"]] == ["gpu-model"]


def test_collect_reads_the_tools_through_the_runner():
    outputs = {
        ("rocminfo",): (0, ROCMINFO),
        ("rocm-smi", "--showpids"): (0, IDLE),
        ("rocm-smi", "--showtopotype"): (0, TOPO),
        ("amd-smi", "version"): (
            0,
            "AMDSMI Tool: 26.0 | AMDSMI Library version: 26.0 | ROCm version: 10.1.0\n",
        ),
    }

    def fake(cmd, timeout=60):
        return outputs.get(tuple(cmd), (None, "not found"))

    info = preflight.collect(run=fake)
    assert [g["name"] for g in info["gpus"]] == ["gfx950", "gfx950"]
    assert info["gpu_processes"] == []
    assert info["links"]["GPU2-GPU1"] == "PCIE"
    assert "repo" not in info
    json.dumps(info)  # the record must serialize


def test_main_writes_the_record_and_exits_on_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(
        preflight,
        "collect",
        lambda repo=None: good_info(gpu_processes=[{"pid": 7, "name": "x"}]),
    )
    out = tmp_path / "env.json"
    assert preflight.main(["--out", str(out)]) == 1
    record = json.loads(out.read_text())
    assert record["result"] == "FAIL" and record["findings"][0]["code"] == "busy"
    assert preflight.main(["--out", str(out), "--allow-busy"]) == 0


def test_git_queries_allow_a_checkout_owned_by_someone_else(monkeypatch, tmp_path):
    seen = []

    def fake(cmd, timeout=60):
        seen.append(cmd)
        return 0, "abc\n"

    monkeypatch.setattr(preflight, "sh", fake)
    assert preflight._git(tmp_path, "rev-parse", "HEAD") == "abc"
    assert seen[0][:3] == ["git", "-c", f"safe.directory={tmp_path}"]


def _fake_kfd(root, archs, vram=None):
    """A KFD sysfs tree: one node per architecture, vram[pid][gpu_index] bytes."""
    kfd = root / "kfd"
    for i, arch in enumerate(archs):
        node = kfd / "topology" / "nodes" / str(i)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(f"{1000 + i}\n")
        major, minor, step = int(arch[3]), int(arch[4], 16), int(arch[5], 16)
        version = major * 10000 + minor * 100 + step
        (node / "properties").write_text(
            f"cpu_cores_count 0\ngfx_target_version {version}\n"
        )
    for pid, held in (vram or {}).items():
        proc = kfd / "proc" / str(pid)
        proc.mkdir(parents=True)
        for index, size in held.items():
            (proc / f"vram_{1000 + index}").write_text(f"{size}\n")
    return kfd


def test_gfx_name_and_gpu_spec():
    assert preflight.gfx_name(90500) == "gfx950"
    assert preflight.gfx_name(90402) == "gfx942"
    assert preflight.parse_gpus("0-7") == list(range(8))
    assert preflight.parse_gpus("0,2") == [0, 2]
    assert preflight.parse_gpus("2") == [2]


def test_selected_gpus_are_surveyed_from_kfd(tmp_path):
    kfd = _fake_kfd(tmp_path, ["gfx950"] * 4, vram={4242: {2: 1 << 30}, 4243: {2: 0}})
    survey = preflight.survey_selected([0, 2, 9], kfd=kfd)
    assert survey["count"] == 4
    free, held, missing = survey["selected"]
    assert free["index"] == 0 and free["arch"] == "gfx950" and free["holders"] == []
    assert [h["pid"] for h in held["holders"]] == [4242]  # 4243 holds no memory
    assert missing == {"index": 9, "present": False}
    assert preflight.survey_selected([0], kfd=tmp_path / "absent") is None


def test_selected_gpus_narrow_the_busy_check(tmp_path):
    kfd = _fake_kfd(tmp_path, ["gfx950"] * 4, vram={4242: {3: 1 << 30}})
    busy_node = good_info(gpu_processes=[{"pid": 4242, "name": "python3"}])

    # GPU 3 is held, but the run uses 0-2: the node-wide refusal does not apply
    free = preflight.evaluate(
        busy_node, selected=preflight.survey_selected([0, 1, 2], kfd=kfd)
    )
    assert levels(free) == {}

    taken = preflight.evaluate(
        busy_node, selected=preflight.survey_selected([3], kfd=kfd)
    )
    assert levels(taken)["busy"] == "FAIL"
    assert (
        "GPU 3 held by 4242/" in [f["message"] for f in taken if f["code"] == "busy"][0]
    )
    assert (
        levels(
            preflight.evaluate(
                busy_node,
                allow_busy=True,
                selected=preflight.survey_selected([3], kfd=kfd),
            )
        )["busy"]
        == "WARN"
    )


def test_a_selected_gpu_of_another_architecture_is_refused(tmp_path):
    kfd = _fake_kfd(tmp_path, ["gfx950", "gfx942"])
    survey = preflight.survey_selected([0, 1], kfd=kfd)
    findings = preflight.evaluate(good_info(), require_arch="gfx950", selected=survey)
    assert levels(findings)["arch"] == "FAIL"
    assert (
        "GPU 1 is gfx942" in [f["message"] for f in findings if f["code"] == "arch"][0]
    )


def test_main_accepts_the_shorter_flag_names(tmp_path, monkeypatch):
    seen = {}

    def fake_evaluate(
        info, require_arch=None, allow_busy=False, require_sdma=True, *rest
    ):
        seen.update(require_arch=require_arch, require_sdma=require_sdma)
        return []

    monkeypatch.setattr(preflight, "collect", lambda repo=None: good_info())
    monkeypatch.setattr(preflight, "evaluate", fake_evaluate)
    out = tmp_path / "env.json"
    assert preflight.main(["--out", str(out), "--arch", "gfx942", "--no-sdma"]) == 0
    assert seen == {"require_arch": "gfx942", "require_sdma": False}


def test_mori_is_only_required_where_its_build_flag_is(tmp_path):
    absent = good_info(mori={"path": None, "version": None, "build_cco_sdma": None})
    assert levels(preflight.evaluate(absent))["mori"] == "FAIL"
    # ep.py's status probe runs without SDMA and sets PYTHONPATH per run: a WARN, not a refusal
    assert levels(preflight.evaluate(absent, require_sdma=False))["mori"] == "WARN"
