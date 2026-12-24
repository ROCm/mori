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
quantisations (``ag_gemm_config`` is its ptpc), except mori's gfx950 ptpc tile
where an op's layout takes it. The first cases hide aiter and check what the
fallback gives, and where the gfx950 tile is taken, on the CPU.

The GPU cases drive each op's benchmark, every run of an op from one torchrun
launch (``bench_runs.py``), at shapes where aiter's tables give the pinned tile
too. Every run validates against the benchmark's fp32 reference and prints each
rank's output hash (``--print-hash``). The GEMM decides the arithmetic, so the
tile order and the transport must not change a bit:

* A producer (gemm_ar, gemm_ag, gemm_a2a) runs split and fused; the fused
  output has to be the split one's on every rank. gemm_a2a's fused run goes
  twice, with each publication of the staged C: the default (write-through
  with no fence on gfx942 and gfx950) and cached with the leader fence.
* A consumer (ag_gemm, a2a_gemm) runs gemm-only, split and fused, and every
  output has to be gemm-only's. Then ``--back-to-back`` calls, a different rank
  held before each, have to validate, and the negative control, ``--no-gate``
  with the same held calls, has to fail.

A pull request runs ptpc, the one format of every op; ``ci_full`` adds the
producers' BF16, blockscale and mxfp8. On gfx950 every op runs once more at a
shape that takes the gfx950 ptpc tile, with the same checks.

The launchers take the FlyDSL launchers' ``stream`` but Triton launches on
torch's current stream, so they refuse any other.
"""

import json
import os
import re
import subprocess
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


#: Each op's gfx950 ptpc config, at a shape in the tile's range that its layout
#: takes: gemm_ar 4096 x 7168 x 2048 on 8 ranks (512 rows a peer), gemm_a2a
#: 8192 x 18432 x 8192 (2304-wide shards), a2a_gemm 8192 x 8192 x 8192 (1024-wide
#: K shards, 256-row window tiles), ag_gemm 16384 x 6400 x 7168 (512-row bands).
GFX950_CONFIGS = {
    "gemm_ar": lambda: _fp8().gemm_ar_fp8_config(
        "ptpc", 4096, 7168, 2048, world_size=8
    ),
    "gemm_a2a": lambda: _gemm_a2a().gemm_a2a_config(
        "ptpc", 8192, 18432, 8192, world_size=8
    ),
    "a2a_gemm": lambda: _a2a_gemm().a2a_gemm_config(
        8192, 8192, 8192, k_shard=1024, block_m=256
    ),
    "ag_gemm": lambda: _ag_gemm().ag_gemm_config(16384, 6400, 7168, chunk_rows=512),
}

#: And where each keeps the table's: not ptpc, K under 1024, tiles that fill
#: under 80 % of their waves on 256 CUs, the tile not whole in the layout, no
#: layout given.
TABLE_CONFIGS = {
    "blockscale": lambda: _fp8().gemm_ar_fp8_config(
        "blockscale", 4096, 7168, 2048, world_size=8
    ),
    "short-k": lambda: _fp8().gemm_ar_fp8_config("ptpc", 4096, 7168, 512, world_size=8),
    "few-tiles": lambda: _fp8().gemm_ar_fp8_config(
        "ptpc", 2048, 4096, 2048, world_size=8
    ),
    "last-wave": lambda: _fp8().gemm_ar_fp8_config(
        "ptpc", 2048, 10240, 2048, world_size=8
    ),
    "peer-rows": lambda: _fp8().gemm_ar_fp8_config(
        "ptpc", 9216, 7168, 2048, world_size=8
    ),
    "chunks": lambda: _fp8().gemm_ar_fp8_config(
        "ptpc", 4096, 7168, 2048, world_size=8, counter_chunks=4
    ),
    "shard": lambda: _gemm_a2a().gemm_a2a_config(
        "ptpc", 8192, 9216, 8192, world_size=8
    ),
    "n-stripe": lambda: _gemm_a2a().gemm_a2a_config(
        "ptpc", 8192, 18432, 8192, world_size=8, n_stripe=2
    ),
    "k-shard": lambda: _a2a_gemm().a2a_gemm_config(
        8192, 8192, 8192, k_shard=1088, block_m=256
    ),
    "row-tile": lambda: _a2a_gemm().a2a_gemm_config(
        8192, 8192, 8192, k_shard=1024, block_m=128
    ),
    "rows": lambda: _a2a_gemm().a2a_gemm_config(8320, 8192, 8192, k_shard=1024),
    "a2a-no-layout": lambda: _gemm_a2a().gemm_a2a_config("ptpc", 8192, 18432, 8192),
    "a2ag-no-layout": lambda: _a2a_gemm().a2a_gemm_config(8192, 8192, 8192),
    "ag-no-layout": lambda: _ag_gemm().ag_gemm_config(16384, 6400, 7168),
    "fp8_config": lambda: _fp8().fp8_config("ptpc", 4096, 7168, 2048),
}


def _fp8():
    from mori.ops.gemm_ar import kernels_triton_fp8

    return kernels_triton_fp8


def _gemm_a2a():
    from mori.ops.gemm_a2a import kernels_triton

    return kernels_triton


def _a2a_gemm():
    from mori.ops.a2a_gemm import kernels_triton

    return kernels_triton


def _ag_gemm():
    from mori.ops.ag_gemm import kernels_triton

    return kernels_triton


def _on_gfx950(monkeypatch, yes=True):
    """As on a 256-CU gfx950 with a Triton that takes llvm_fn_attrs (``yes``), or
    not."""
    monkeypatch.setattr(_fp8(), "_gfx950_cus", lambda: 256 if yes else 0)


@pytest.mark.parametrize("op", list(GFX950_CONFIGS))
def test_the_gfx950_ptpc_tile_where_the_layout_takes_it(op, monkeypatch):
    pytest.importorskip("triton")
    _hide_aiter(monkeypatch)
    _on_gfx950(monkeypatch)
    config = GFX950_CONFIGS[op]()
    assert config["config_source"] == "gfx950", config
    assert config == dict(
        _fp8().GFX950_PTPC_CONFIG, SPLITK_BLOCK_SIZE=config["SPLITK_BLOCK_SIZE"],
        config_source="gfx950",
    )  # fmt: skip
    assert config["llvm_fn_attrs"] == (
        "amdgpu-agpr-alloc=0,amdgpu-sched-strategy=iterative-ilp"
    ), config
    _on_gfx950(monkeypatch, yes=False)
    with pytest.warns(UserWarning, match="using the pinned copy"):
        config = GFX950_CONFIGS[op]()
    assert config["config_source"] == "pinned-99211b6f4", config


@pytest.mark.parametrize("case", list(TABLE_CONFIGS))
def test_the_table_config_elsewhere(case, monkeypatch):
    pytest.importorskip("triton")
    _hide_aiter(monkeypatch)
    _on_gfx950(monkeypatch)
    with pytest.warns(UserWarning, match="using the pinned copy"):
        config = TABLE_CONFIGS[case]()
    assert config["config_source"] == "pinned-99211b6f4", config
    assert "llvm_fn_attrs" not in config, config


def test_the_gfx950_query_raises_rather_than_falls_back(monkeypatch):
    """A device query that fails raises: a rank that fell back to the table alone
    would cut the rows into other bands than its peers. With no GPU, 0."""
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    fp8 = _fp8()

    def broken(device):
        raise RuntimeError("device query failed")

    monkeypatch.setattr(fp8, "_triton_takes_llvm_fn_attrs", lambda: True)
    monkeypatch.setattr(fp8, "_gfx950_device_cus", broken)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(RuntimeError, match="device query failed"):
        fp8._gfx950_cus()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fp8._gfx950_cus() == 0


def test_the_gfx950_rule_asks_the_device_before_the_layout(monkeypatch):
    """Off gfx950 the caller's fits is not asked at all, and gemm_a2a refuses an
    n_stripe below 1 up front: with 0, fits divided by zero on any GPU."""
    pytest.importorskip("triton")
    _on_gfx950(monkeypatch, yes=False)

    def fits(bm, bn, bk):
        raise AssertionError("fits asked off gfx950")

    assert _fp8()._gfx950_ptpc_config(8192, 18432, 8192, fits) is None
    for n_stripe in (0, -1):
        with pytest.raises(ValueError, match="n_stripe must be 1 or more"):
            _gemm_a2a().gemm_a2a_config(
                "ptpc", 8192, 18432, 8192, world_size=8, n_stripe=n_stripe
            )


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


def _launch(bench, runs, records=None, last=False):
    """``bench`` once per argument list in ``runs``, all from one torchrun launch
    on 8 GPUs; ``records`` RESULT_JSON records (one per run by default), in
    order. Each carries the hashes printed before it as ``outhash``: {rank: [sha,
    ...]}, in the order the rank printed them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("flydsl")
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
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
    if result.returncode != 0 and _QUEUE_EXHAUSTED in out and not last:
        time.sleep(_SETTLE_SECONDS * 3)
        return _launch(bench, runs, records, last=True)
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


#: A producer's fused runs past the first: gemm_a2a's cached publication.
MORE_FUSED = {"gemm_a2a": ["--no-peer-uncached"]}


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
    more = MORE_FUSED.get(op, [])
    runs = []
    for fmt in formats:
        shape = [*TRITON, *shapes[fmt].split()]
        runs.append([*shape, "--mode", "split-sdma"])
        for extra in ["", *more]:
            fused = [*shape, "--mode", "fused-sdma", *fused_args.split()]
            runs.append([*fused, *extra.split()])
    records = _launch(bench, runs)
    if op == "gemm_a2a":
        # Write-through with no fence where Triton compiles ".wt" to sc0 sc1.
        default = (True, "none") if _write_through_default() else (False, "leader")
    per = 2 + len(more)
    for i, fmt in enumerate(formats):
        split, *fused = records[i * per : (i + 1) * per]
        _validated(split)
        assert sorted(split["outhash"]) == list(range(WORLD)), (fmt, split)
        for record in fused:
            _validated(record)
            assert record["outhash"] == split["outhash"], (fmt, split, record)
        if op == "gemm_a2a":
            publication = [(r["peer_uncached"], r["fence"]) for r in fused]
            assert publication == [default, (False, "leader")], publication


def _write_through_default():
    """``write_through_default()`` on this machine's GPU, asked in a process of
    its own so that this one opens no GPU."""
    probe = kfd_settle.run(
        [
            sys.executable,
            "-c",
            "from mori.ops.gemm_a2a.kernels_triton import write_through_default; "
            "print('WRITE_THROUGH', write_through_default())",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    found = re.search(r"^WRITE_THROUGH (True|False)$", probe.stdout, re.M)
    if probe.returncode or not found:
        pytest.fail(f"the write-through probe failed:\n{probe.stdout}{probe.stderr}")
    return found.group(1) == "True"


#: The fused kernel's C store in its TTGIR, as a buffer store and as a global one.
TTGIR_BUFFER_STORE = (
    "amdg.buffer_store %c, %c_ptr[%c_ptrs_76], %c_mask_82 cacheModifier = wt "
    "{contiguity = 4 : i32} : tensor<128x128xbf16, #mma>"
)
TTGIR_GLOBAL_STORE = (
    "tt.store %c_ptrs_82, %c, %c_mask_88 cacheModifier = wt : "
    "tensor<128x128x!tt.ptr<bf16>, #mma>"
)


def test_the_triton_gemm_a2a_checks_its_write_through_stores():
    """With no fence the C stores alone publish C. The kernel's own stores are
    its C stores, the tail's global and flat: a compiled kernel with a global
    store left in its TTGIR (a C store the AMDGCN cannot tell from the tail's),
    or whose buffer stores lack sc0 sc1, or that has none, does not store C
    write-through."""
    pytest.importorskip("triton")
    from types import SimpleNamespace

    from mori.ops.gemm_a2a.kernels_triton import _stores_write_through

    c_wt = "buffer_store_dwordx2 v[14:15], v22, s[12:15], 0 offen sc0 sc1"
    c_cached = "buffer_store_dwordx2 v[14:15], v22, s[12:15], 0 offen"
    tail = "global_store_dwordx2 v[24:25], v[0:1], off sc1"

    def kernel(*stores, ttgir=TTGIR_BUFFER_STORE):
        amdgcn = "".join(f"\t{s}\n" for s in stores)
        return SimpleNamespace(asm={"ttgir": ttgir, "amdgcn": amdgcn})

    assert _stores_write_through(kernel(c_wt, tail, c_wt))
    assert not _stores_write_through(kernel(c_wt, c_cached, tail))
    assert not _stores_write_through(kernel(tail))
    # Lowered in part to global stores: the buffer ones are not all of C.
    mixed = f"{TTGIR_BUFFER_STORE}\n{TTGIR_GLOBAL_STORE}"
    assert not _stores_write_through(kernel(c_wt, tail, ttgir=mixed))
    # With no TTGIR to read, nothing shows C is only buffer stores.
    assert not _stores_write_through(SimpleNamespace(asm={"amdgcn": f"\t{c_wt}\n"}))


def _compile_gemm_a2a(monkeypatch, **kw):
    """compile_triton_gemm_a2a for ptpc at M=1024 N=8192 K=1024 on 8 ranks, on the
    CPU: the cco bitcode and the XCD count, which need a GPU, stubbed."""
    from mori.ops.gemm_a2a import kernels_triton
    from mori.ops.gemm_a2a.layout import a2a_config

    monkeypatch.setattr(kernels_triton.cco, "get_extern_libs", lambda *a, **k: {})
    monkeypatch.setattr(kernels_triton, "_num_xcds", lambda: 8)
    cfg = a2a_config(
        world_size=8, m=1024, n=8192, block_m=128, block_n=256, staged=True,
        counter_chunks=1,
    )  # fmt: skip
    config = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128)
    return kernels_triton.compile_triton_gemm_a2a(
        cfg, 0, K=1024, quant="ptpc", config=config, **kw
    )


def test_the_triton_gemm_a2a_publication_defaults(monkeypatch):
    """Fused, write-through and no fence where Triton compiles ".wt" to sc0 sc1,
    else cached stores and the leader fence; cached stores default to the leader
    fence wherever they are asked for."""
    pytest.importorskip("triton")
    from mori.ops.gemm_a2a import kernels_triton

    def publication(**kw):
        return _compile_gemm_a2a(monkeypatch, **kw).publication

    for wt, want in ((True, (True, "none")), (False, (False, "leader"))):
        monkeypatch.setattr(kernels_triton, "write_through_default", lambda wt=wt: wt)
        assert publication() == want
        assert publication(fence="all") == (wt, "all")
        assert publication(peer_uncached=False) == (False, "leader")
        assert publication(peer_uncached=True, fence="all") == (True, "all")
        assert publication(fuse=False) is None


def test_the_triton_gemm_a2a_checks_each_kernel_before_it_runs(monkeypatch):
    """Write-through, each compiled kernel's C stores are checked before it first
    runs, once per set of operands. Where they are not write-through, a
    defaulted peer_uncached falls back to cached stores with the given fence, or
    the leader fence, with a warning, and the launch lists the publications that
    ran; peer_uncached=True, or fence="none", which needs write-through, raises.
    On the CPU, with a stand-in for the jitted kernel."""
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from mori.cco.device.fusion import PRODUCER_FENCES
    from mori.ops.gemm_a2a import kernels_triton

    class Kernel:
        """warmup gives the compiled kernels in ``compiled``, one per call; a
        launch records its C_CACHE and FENCE."""

        def __init__(self, *compiled):
            self.compiled = list(compiled)
            self.warmups, self.runs = 0, []

        def warmup(self, *args, grid, **kwargs):
            self.warmups += 1
            return self.compiled.pop(0)

        def __getitem__(self, grid):
            return lambda *a, **kw: self.runs.append((kw["C_CACHE"], kw["FENCE"]))

    def compiled(store):
        return SimpleNamespace(
            asm={"ttgir": TTGIR_BUFFER_STORE, "amdgcn": f"\t{store}\n"}
        )

    wt = compiled("buffer_store_dwordx4 v[0:3], v4, s[0:3], 0 offen sc0 sc1")
    cached = compiled("buffer_store_dwordx4 v[0:3], v4, s[0:3], 0 offen")
    M, N, K = 1024, 8192, 1024
    operands = (
        torch.zeros(M * K, dtype=torch.int8), torch.zeros(N * K, dtype=torch.int8),
        torch.zeros(M * N, dtype=torch.bfloat16), torch.zeros(M), torch.zeros(N),
        M, N, 0, 0,
    )  # fmt: skip
    write_through = (".wt", PRODUCER_FENCES["none"])
    leader = ("", PRODUCER_FENCES["leader"])
    monkeypatch.setattr(kernels_triton, "write_through_default", lambda: True)

    # Calls on the same operands check their kernel once. Other operands (another
    # C) run a new kernel, here not write-through: from it on, the default runs
    # cached stores with the leader fence, and the launch lists both.
    kernel = Kernel(wt, cached)
    monkeypatch.setattr(kernels_triton, "_gemm_a8w8_kernel", kernel)
    launch = _compile_gemm_a2a(monkeypatch)
    assert launch.publications == []
    launch(*operands)
    launch(*operands)
    assert kernel.runs == [write_through, write_through]
    assert kernel.warmups == 1
    assert launch.publications == [(True, "none")]
    other = list(operands)
    other[2] = torch.zeros(M * N, dtype=torch.bfloat16)
    with pytest.warns(UserWarning, match="cached stores and fence 'leader'"):
        launch(*other)
    launch(*operands)
    assert kernel.runs[2:] == [leader, leader]
    assert kernel.warmups == 2
    assert launch.publication == (False, "leader")
    assert launch.publications == [(True, "none"), (False, "leader")]

    # A fence given keeps: only the stores fall back.
    kernel = Kernel(cached)
    monkeypatch.setattr(kernels_triton, "_gemm_a8w8_kernel", kernel)
    launch = _compile_gemm_a2a(monkeypatch, fence="all")
    assert launch.publication == (True, "all")
    with pytest.warns(UserWarning, match="cached stores and fence 'all'"):
        launch(*operands)
    assert kernel.runs == [("", PRODUCER_FENCES["all"])]
    assert launch.publications == [(False, "all")]

    # Write-through asked for, or fence="none", which needs it: raised before
    # the kernel runs.
    for kw in (dict(peer_uncached=True), dict(fence="none")):
        kernel = Kernel(cached)
        monkeypatch.setattr(kernels_triton, "_gemm_a8w8_kernel", kernel)
        launch = _compile_gemm_a2a(monkeypatch, **kw)
        with pytest.raises(RuntimeError, match="peer_uncached=False and a fence"):
            launch(*operands)
        assert kernel.runs == [] and launch.publications == []


#: ag_gemm's runs: 512 rows a rank, so the GEMM's M is 4096.
AG_GEMM = [*TRITON, *"-m 512 -N 1024 -k 1024".split()]


def test_ag_gemm_lands_gemm_onlys_bytes_and_needs_its_gate():
    """Split and fused validate, the fused GEMM on the hook's walk (two bands) and
    on its own order (one), with gemm-only's output for both operand sets. Their
    calls back to back, a different rank held before each, validate and land
    the same bytes. The fused kernel without its gate fails: it reads the peers'
    rows before they arrive. It runs in its own order because the hook's walk
    puts this rank's own rows first, which gives the peers' rows time to land,
    and back to back, so a held rank's rows are certain to be late."""
    runs = {
        "gemm-only": "--mode gemm-only",
        "split": "--mode split-sdma --back-to-back 8",
        "fused": "--mode fused-sdma --chunks 2 --back-to-back 8",
        "fused-own": "--mode fused-sdma --chunks 1 --triton-order own --back-to-back 8",
        "no-gate": "--mode fused-sdma --chunks 1 --triton-order own --no-gate "
        "--back-to-back 8",
    }
    records = _launch(
        "ag_gemm/bench_ag_gemm.py", [[*AG_GEMM, *a.split()] for a in runs.values()]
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


def _gfx950_probe():
    """This machine's device arch, whether its Triton takes ``llvm_fn_attrs``, and
    ``_gfx950_cus()``, asked of a child process: this one makes no GPU context
    before its launches. A probe that fails or hangs fails the test."""
    pytest.importorskip("triton")
    probe = (
        "import torch; from mori.ops.gemm_ar import kernels_triton_fp8 as k; "
        "p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None; "
        "arch = getattr(p, 'gcnArchName', '-').split(':')[0]; "
        "print('GFX950', arch, k._triton_takes_llvm_fn_attrs(), k._gfx950_cus())"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the gfx950 probe did not finish in 300 s")
    found = [
        ln.split() for ln in result.stdout.splitlines() if ln.startswith("GFX950 ")
    ]
    if result.returncode or not found:
        pytest.fail(
            f"the gfx950 probe failed (exit {result.returncode}):\n"
            f"{result.stderr[-3000:]}"
        )
    _, arch, attrs, cus = found[-1]
    return arch, attrs == "True", int(cus)


#: Each op's runs at a shape that takes the gfx950 ptpc tile, and how many
#: records they print: the producers split and fused, the consumers gemm-only,
#: split and fused. gemm_ar asks for 2 chunks: a peer's 512 rows are 2 bands of
#: the tile, which the bench's default 8 chunks would not fit.
GFX950_RUNS = {
    "gemm_ar": (
        "gemm_ar/bench_gemm_ar.py",
        "--quant ptpc -m 4096 -n 4096 -k 2048 --chunks 2",
        ["--mode split-sdma", "--mode fused-sdma"],
        2,
    ),
    "gemm_a2a": (
        "gemm_a2a/bench_gemm_a2a.py",
        "--quant ptpc -m 4096 -n 4096 -k 2048",
        ["--mode split-sdma", "--mode fused-sdma --chunks 4"],
        2,
    ),
    "ag_gemm": (
        "ag_gemm/bench_ag_gemm.py",
        "-m 512 -N 4096 -k 2048",
        ["--mode gemm-only", "--mode split-sdma", "--mode fused-sdma --chunks 2"],
        3,
    ),
    "a2a_gemm": (
        "a2a_gemm/bench_a2a_gemm.py",
        "-m 4096 -n 4096 -k 2048 --wait tile --min-seconds 0",
        ["--modes gemm-only split-sdma fused-sdma --chunks 2"],
        3,
    ),
}


@pytest.mark.parametrize("op", list(GFX950_RUNS))
def test_an_op_on_the_gfx950_tile_lands_the_same_bytes(op):
    """At a shape in its range, every run of the op takes the gfx950 ptpc tile and
    validates, and every output is the first run's: a producer's fused output
    the split one's, a consumer's every output gemm-only's."""
    arch, attrs, cus = _gfx950_probe()
    if arch != "gfx950":
        pytest.skip(f"needs gfx950, this device is {arch}")
    if not attrs:
        pytest.skip("needs a Triton whose HIP backend takes llvm_fn_attrs")
    assert cus > 0, "gfx950 with llvm_fn_attrs, but _gfx950_cus() is 0"
    bench, shape, runs, count = GFX950_RUNS[op]
    records = _launch(
        bench, [[*TRITON, *shape.split(), *r.split()] for r in runs], records=count
    )
    want = records[0]["outhash"]
    assert sorted(want) == list(range(WORLD)), records[0]
    for record in records:
        _validated(record)
        config = record.get("triton_config") or record.get("gemm_config")
        assert config["config_source"] == "gfx950", record
        assert record["outhash"] == want, record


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
