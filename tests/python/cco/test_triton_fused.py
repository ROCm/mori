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
"""The Triton GEMMs of the fused ops (``--gemm-impl triton``): their launch
configurations without aiter, every op's benchmark on 8 GPUs, and the stream
they launch on.

CI's image has no aiter, so every launch configuration there is a pinned copy of
aiter 99211b6f4's: ``bf16_config``'s, and ``fp8_config``'s for the four fp8
quantisations (``ag_gemm_config`` is its ptpc). The first cases hide aiter and
check what the fallback gives, on the CPU.

The GPU cases drive each op's benchmark, every run of an op from one torchrun
launch (``bench_runs.py``), at shapes where aiter's tables give the pinned tile
too. Every run validates against the benchmark's fp32 reference and prints each
rank's output hash (``--print-hash``). The GEMM decides the arithmetic, so the
tile order and the transport must not change a bit:

* A producer (gemm_ar, gemm_ag, gemm_a2a) runs split and fused; the fused
  output has to be the split one's on every rank.
* A consumer (ag_gemm, a2a_gemm) runs gemm-only, split and fused, and every
  output has to be gemm-only's. Then ``--back-to-back`` calls, a different rank
  held before each, have to validate, and the negative control, ``--no-gate``
  with the same held calls, has to fail.

A pull request runs ptpc, the one format of every op; ``ci_full`` adds the
producers' BF16, blockscale and mxfp8.

The launchers take the FlyDSL launchers' ``stream`` but Triton launches on
torch's current stream, so they refuse any other.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

from . import kfd_settle

#: Each fp8 quantisation's pinned tile, (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K).
PINNED_TILES = {
    "ptpc": (128, 128, 128),
    "blockscale": (128, 256, 128),
    "mxfp8": (128, 128, 256),
    "mxfp8_raw": (128, 128, 256),
}


def _hide_aiter(monkeypatch):
    """Make every import of aiter fail, as in an image without it."""
    for name in [n for n in sys.modules if n.split(".")[0] == "aiter"] + ["aiter"]:
        monkeypatch.setitem(sys.modules, name, None)


@pytest.mark.parametrize("quant", list(PINNED_TILES))
def test_fp8_config_falls_back_to_the_pinned_tile_without_aiter(quant, monkeypatch):
    pytest.importorskip("triton")
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    _hide_aiter(monkeypatch)
    with pytest.warns(UserWarning, match="using the pinned copy"):
        config = fp8_config(quant, 4096, 5120, 2048)
    assert config["config_source"] == "pinned-99211b6f4", config
    tile = tuple(config[f"BLOCK_SIZE_{d}"] for d in "MNK")
    assert tile == PINNED_TILES[quant], config
    # What every fused caller requires of a config.
    assert config["NUM_KSPLIT"] == 1 and not config.get("FUSED_SPLITK"), config
    assert config["SPLITK_BLOCK_SIZE"] == 2048, config


@pytest.mark.parametrize("quant", list(PINNED_TILES))
def test_fp8_config_still_needs_aiter_at_or_below_m_512(quant, monkeypatch):
    """The small-M buckets are not pinned: there the missing aiter is the error."""
    pytest.importorskip("triton")
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    _hide_aiter(monkeypatch)
    with pytest.raises(ImportError):
        fp8_config(quant, 512, 5120, 2048)


def test_ag_gemm_config_is_fp8_configs_ptpc(monkeypatch):
    pytest.importorskip("triton")
    from mori.ops.ag_gemm.kernels_triton import ag_gemm_config
    from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

    _hide_aiter(monkeypatch)
    with pytest.warns(UserWarning):
        assert ag_gemm_config(4096, 6400, 7168) == fp8_config("ptpc", 4096, 6400, 7168)


REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHES = REPO_ROOT / "benchmark" / "cco" / "flydsl"
DRIVER = Path(__file__).with_name("bench_runs.py")
WORLD = 8

#: SDMA queues of a finished process group take seconds to come back; launching
#: the next one straight away fails in hsaKmtCreateQueueExt (anvil.cpp).
_SETTLE_SECONDS = 15
_QUEUE_EXHAUSTED = "anvil.cpp"

#: Every rank prints a run's OUTHASH lines before rank 0 prints the run's
#: RESULT_JSON (the ranks meet in a collective in between), and the next run's
#: after it. Matched anywhere rather than per line: a rank's newline is a write of
#: its own, so two ranks' records can share a line.
_RECORD = re.compile(r"OUTHASH (\S+?) rank=(\d+) ([0-9a-f]{64})|RESULT_JSON (\{.*\})")

#: Every run: the Triton GEMM, the output hashes, and few timed calls.
TRITON = "--gemm-impl triton --print-hash --warmup 2 --iters 3".split()


def _launch(bench, runs, records=None, last=False, extra_env=None):
    """``bench`` once per argument list in ``runs``, all from one torchrun launch
    on 8 GPUs, with ``extra_env`` added to its environment; ``records``
    RESULT_JSON records (one per run by default), in order. Each carries the
    hashes printed before it as ``outhash``: {rank: [sha, ...]}, in the order the
    rank printed them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("flydsl")
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    env.update(extra_env or {})
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={WORLD}",
            str(DRIVER),
            str(BENCHES / bench),
            json.dumps(runs),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    out = result.stdout + result.stderr
    # pytest shows a test's output only when it fails: a failed check then comes
    # with every rank's lines, including the benchmark's account of its wrong rows.
    # Labelled, as a launch whose queues ran out is retried once.
    print(f"--- {bench}, launch {2 if last else 1} ---\n{out}")
    if result.returncode != 0 and _QUEUE_EXHAUSTED in out and not last:
        time.sleep(_SETTLE_SECONDS * 3)
        return _launch(bench, runs, records, last=True, extra_env=extra_env)
    got, hashes = [], {}
    for tag, rank, sha, record in _RECORD.findall(result.stdout):
        if not record:
            hashes.setdefault(int(rank), []).append((tag, sha))
            continue
        record = json.loads(record)
        # Every tag starts with its run's mode: the hashes went to the right run.
        tags = {t for h in hashes.values() for t, _ in h}
        assert all(t.startswith(record["mode"] + "-") for t in tags), (record, tags)
        record["outhash"] = {r: [sha for _, sha in h] for r, h in hashes.items()}
        got.append(record)
        hashes = {}
    assert len(got) == (len(runs) if records is None else records), out[-4000:]
    # A failed validation is each test's to report; any other non-zero exit is not.
    assert result.returncode == 0 or not all(r["validated"] for r in got), out[-4000:]
    return got


def _validated(record):
    assert record["gemm_impl"] == "triton", record
    assert record["validated"] and record["rel_l2"] < 3e-3, record


#: Each producer's benchmark, the fused run's own arguments, and each format's
#: shape: M above 512, where the pinned tiles start, and an (N, K) aiter has no
#: other tile for (no tuned table, or mxfp8's tuned one, with the pinned tile).
PRODUCERS = {
    "gemm_ar": (
        "gemm_ar/bench_gemm_ar.py",
        "",
        {
            "ptpc": "--quant ptpc -m 4096 -n 1024 -k 512",
            "bf16": "--quant bf16 -m 4096 -n 1024 -k 512",
            "blockscale": "--quant blockscale -m 4096 -n 1024 -k 512",
            "mxfp8": "--quant mxfp8 -m 4096 -n 5120 -k 2048",
        },
    ),
    "gemm_ag": (
        "gemm_ag/bench_gemm_ag.py",
        "--chunks 2",
        {
            "ptpc": "--quant ptpc -m 1024 -N 1024 -k 1024",
            "bf16": "--in-dtype bf16 --out-dtype fp32 -m 1024 -N 1024 -k 1024",
            "blockscale": "--quant blockscale -m 1024 -N 1024 -k 1024",
            "mxfp8": "--quant mxfp8 -m 1024 -N 5120 -k 2048",
        },
    ),
    "gemm_a2a": (
        "gemm_a2a/bench_gemm_a2a.py",
        "--chunks 4",
        {
            "ptpc": "--quant ptpc -m 1024 -n 2048 -k 1024",
            "blockscale": "--quant blockscale -m 1024 -n 2048 -k 1024",
            "mxfp8": "--quant mxfp8 -m 1024 -n 5120 -k 2048",
        },
    ),
}


def _producer(op, *formats, full=False):
    marks = [pytest.mark.ci_full] if full else []
    return pytest.param(op, formats, id="-".join([op, *formats]), marks=marks)


@pytest.mark.parametrize(
    "op, formats",
    [
        _producer("gemm_ar", "ptpc"),
        _producer("gemm_ar", "bf16", "blockscale", "mxfp8", full=True),
        _producer("gemm_ag", "ptpc"),
        _producer("gemm_ag", "bf16", "blockscale", "mxfp8", full=True),
        _producer("gemm_a2a", "ptpc"),
        _producer("gemm_a2a", "blockscale", "mxfp8", full=True),
    ],
)
def test_a_fused_producer_lands_its_split_runs_bytes(op, formats):
    """Split and fused validate, each format at its shape, and the fused output
    is the split one's on every rank, byte for byte."""
    bench, fused_args, shapes = PRODUCERS[op]
    runs = []
    for fmt in formats:
        shape = [*TRITON, *shapes[fmt].split()]
        runs.append([*shape, "--mode", "split-sdma"])
        runs.append([*shape, "--mode", "fused-sdma", *fused_args.split()])
    records = _launch(bench, runs)
    for fmt, split, fused in zip(formats, records[0::2], records[1::2]):
        _validated(split)
        _validated(fused)
        assert sorted(split["outhash"]) == list(range(WORLD)), (fmt, split)
        assert fused["outhash"] == split["outhash"], (fmt, split, fused)


#: ag_gemm's runs: 512 rows a rank, so the GEMM's M is 4096.
AG_GEMM = [*TRITON, *"-m 512 -N 1024 -k 1024".split()]


#: Known issue 6 (.claude/skills/known-issues): lines of a freed uncached window
#: can stay dirty in its GPU's L2 and be written back, at the next code-object
#: load, over whatever has since taken the memory. Each run closes its
#: communicator before the next opens one. The case runs as CI runs it, with the
#: release flushing the L2 first, and with a cached window, which leaves no such
#: lines.
AG_GEMM_ENVS = {
    "default": {},
    "l2-flush-on-free": {"MORI_FLUSH_L2_ON_UNCACHED_FREE": "1"},
    "cached-window": {"CCO_UNCACHED_WINDOW": "0"},
}

#: amdgpu module parameters the host line shows.
_AMDGPU_PARAMS = ("mtype_local", "noretry", "sched_policy", "cwsr_enable", "mes")


def _host_line():
    """One line about the host, to tell CI runners apart: the kernel, the amdgpu
    module and some of its parameters, whether the CPU runs under a hypervisor
    and the DMI vendor and product, and the first GPU's device id, XCCs,
    firmware, partition modes and SR-IOV state (a VF has no ``sriov_*`` files).
    A value that cannot be read is "?"."""

    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return "?"

    try:
        sysfs = Path("/sys")
        params = " ".join(
            f"{p}={read(sysfs / 'module/amdgpu/parameters' / p)}"
            for p in _AMDGPU_PARAMS
        )
        flags = next(
            (
                line
                for line in read("/proc/cpuinfo").splitlines()
                if line.startswith("flags")
            ),
            "",
        )
        dmi = sysfs / "class/dmi/id"
        parts = [
            f"kernel {os.uname().release}",
            f"amdgpu {read(sysfs / 'module/amdgpu/version')} "
            f"{read(sysfs / 'module/amdgpu/srcversion')} ({params})",
            f"hypervisor flag {'yes' if 'hypervisor' in flags.split() else 'no'}",
            f"DMI {read(dmi / 'sys_vendor')} / {read(dmi / 'product_name')}",
        ]
        nodes = (sysfs / "class/kfd/kfd/topology/nodes").glob("*")
        for node in sorted(nodes, key=lambda p: int(p.name)):
            props = dict(
                line.split(maxsplit=1)
                for line in read(node / "properties").splitlines()
                if " " in line
            )
            if props.get("simd_count", "0") == "0":
                continue
            dev = sysfs / f"class/drm/renderD{props.get('drm_render_minor')}/device"
            parts.append(
                f"GPU {int(props.get('device_id', 0)):#06x} "
                f"gfx {props.get('gfx_target_version')} xcc {props.get('num_xcc')} "
                f"fw mec {props.get('fw_version')} sdma {props.get('sdma_fw_version')} "
                f"{read(dev / 'current_compute_partition')}/"
                f"{read(dev / 'current_memory_partition')} "
                f"sriov_numvfs {read(dev / 'sriov_numvfs')} of "
                f"{read(dev / 'sriov_totalvfs')}"
            )
            break
        return "; ".join(parts)
    except Exception as e:  # noqa: BLE001 - the line is a diagnostic only
        return f"unavailable ({type(e).__name__}: {e})"


@pytest.mark.parametrize(
    "extra_env", list(AG_GEMM_ENVS.values()), ids=list(AG_GEMM_ENVS)
)
def test_ag_gemm_lands_gemm_onlys_bytes_and_needs_its_gate(extra_env, capsys):
    """Split and fused validate, the fused GEMM on the hook's walk (two bands) and
    on its own order (one), with gemm-only's output for both operand sets. Their
    calls back to back, a different rank held before each, validate and land
    the same bytes. The fused kernel without its gate fails: it reads the peers'
    rows before they arrive. It runs in its own order because the hook's walk
    puts this rank's own rows first, which gives the peers' rows time to land,
    and back to back, so a held rank's rows are certain to be late."""
    if not extra_env:
        # Shown passing or not: the case fails on one CI runner, not the other.
        with capsys.disabled():
            print(f"\nhost: {_host_line()}")
    runs = {
        "gemm-only": "--mode gemm-only",
        "split": "--mode split-sdma --back-to-back 8",
        "fused": "--mode fused-sdma --chunks 2 --back-to-back 8",
        "fused-own": "--mode fused-sdma --chunks 1 --triton-order own --back-to-back 8",
        "no-gate": "--mode fused-sdma --chunks 1 --triton-order own --no-gate "
        "--back-to-back 8",
    }
    records = _launch(
        "ag_gemm/bench_ag_gemm.py",
        [[*AG_GEMM, *a.split()] for a in runs.values()],
        extra_env=extra_env,
    )
    got = dict(zip(runs, records))
    want = got["gemm-only"]["outhash"]
    _validated(got["gemm-only"])
    assert sorted(want) == list(range(WORLD)), want
    # Per rank: the two operand sets' outputs, then every back-to-back call's.
    b2b = {r: shas[2:] for r, shas in got["split"]["outhash"].items()}
    assert sorted(b2b) == list(range(WORLD)), got["split"]
    assert all(len(shas) == 1 for shas in b2b.values()), got["split"]
    for name in ("split", "fused", "fused-own"):
        _validated(got[name])
        assert got[name]["outhash"] == {r: want[r] + b2b[r] for r in want}, got[name]
    assert not got["no-gate"]["validated"], got["no-gate"]


#: a2a_gemm's runs: K is 8 shards of 256, whole K steps of the tile.
A2A_GEMM = [*TRITON, *"-m 1024 -n 1024 -k 2048 --wait tile --min-seconds 0".split()]


def test_a2a_gemm_lands_gemm_onlys_bytes_and_needs_its_gate():
    """Split and fused validate, the fused GEMM on the hook's walk (two bands) and
    on its own order (one), with gemm-only's output for both operand sets, then
    back to back, a different rank held before each call. The fused kernel
    without its gate fails: it reads the peers' K segments before they arrive,
    certainly a held rank's in its back-to-back calls."""
    runs = [
        "--modes gemm-only split-sdma fused-sdma --chunks 2 --back-to-back 8",
        "--modes fused-sdma --chunks 1 --triton-order own --back-to-back 8",
        "--modes fused-sdma --chunks 1 --triton-order own --no-gate --back-to-back 8",
    ]
    records = _launch(
        "a2a_gemm/bench_a2a_gemm.py",
        [[*A2A_GEMM, *a.split()] for a in runs],
        records=5,
    )
    *gated, no_gate = records
    modes = [r["mode"] for r in records]
    assert modes == ["gemm-only", "split-sdma"] + ["fused-sdma"] * 3, modes
    want = gated[0]["outhash"]
    assert sorted(want) == list(range(WORLD)), want
    assert all(len(shas) == 2 for shas in want.values()), want
    for r in gated:
        _validated(r)
        assert r["outhash"] == want, r
    assert not no_gate["validated"], no_gate


# Last, after the launches: this one makes streams in this process.
def test_the_launchers_refuse_a_stream_that_is_not_the_current_one():
    torch = pytest.importorskip("torch")
    fx = pytest.importorskip("flydsl.expr")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from mori.ops.gemm_ar.kernels_triton_bf16 import _check_stream

    side = torch.cuda.Stream()
    for given in (None, fx.Stream(torch.cuda.current_stream())):
        _check_stream(given)
    with pytest.raises(ValueError, match="current stream"):
        _check_stream(fx.Stream(side))
    with torch.cuda.stream(side):
        for given in (fx.Stream(side), side, side.cuda_stream):
            _check_stream(given)
        with pytest.raises(ValueError, match="current stream"):
            _check_stream(fx.Stream(None))  # the null stream
