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
"""``mori.ops.a2a_gemm``: the window layout on the CPU, and every mode end to end.

The GPU half drives ``bench_a2a_gemm.py`` under torchrun, every mode, chunk
count and wait mode in one process, with ``--acquire none`` -- the variant that
leans on cco's uncached window rather than a cache invalidate. Each case validates every row of C twice with different
operands, then ``--back-to-back`` issues calls with no host sync between them,
holding a different rank before each, and validates every call -- the case
where a rank a call ahead refills a ``recv`` slot a held rank is still reading.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mori.ops.a2a_gemm import BLOCK_K, MAX_CHUNKS, MAX_WORLD, A2aGemmConfig
from mori.ops.a2a_gemm.layout import BF16_BYTES, BLOCK_K_BF16

from . import isa_4w

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH = REPO_ROOT / "benchmark" / "cco" / "flydsl" / "a2a_gemm" / "bench_a2a_gemm.py"
_OUTHASH = re.compile(r"OUTHASH (\S+?) rank=(\d+) ([0-9a-f]{64})")


def test_control_send_and_recv_do_not_overlap_and_are_page_aligned():
    cfg = A2aGemmConfig(world_size=8, m_local=1024, k=8192, chunks=4)
    cfg.validate()
    assert cfg.sig_base_slot_off(7) + 4 <= cfg.bar_off
    assert cfg.sig_base_off + MAX_WORLD * 4 <= cfg.bar_off
    assert cfg.bar_slot_off(1, 7) + 4 <= cfg.control_bytes <= cfg.send_off
    assert cfg.send_off % 4096 == 0 and cfg.recv_off % 4096 == 0
    assert cfg.send_slot_off(7) + cfg.slab_bytes <= cfg.recv_off
    assert cfg.recv_slot_off(7) + cfg.slab_bytes <= cfg.window_bytes


def test_a_slab_is_one_destinations_rows_over_one_head_shard():
    cfg = A2aGemmConfig(world_size=4, m_local=2048, k=6144, chunks=4)
    assert cfg.k_shard == 1536 and cfg.k_steps_per_shard == 1536 // BLOCK_K
    assert cfg.slab_bytes == 2048 * 1536
    assert cfg.chunk_bytes * cfg.chunks == cfg.slab_bytes
    assert cfg.remote_bytes_per_rank == 3 * 2048 * 1536


def test_own_segment_reads_send_unless_told_otherwise():
    cfg = A2aGemmConfig(world_size=4, m_local=512, k=2048)
    own = cfg.segment_off(2, 2, self_from_send=True)
    assert own == cfg.send_slot_off(2) - cfg.send_off
    assert (
        cfg.segment_off(2, 2, self_from_send=False)
        == cfg.recv_slot_off(2) - cfg.send_off
    )
    assert (
        cfg.segment_off(1, 2, self_from_send=True)
        == cfg.recv_slot_off(1) - cfg.send_off
    )
    # The A descriptor spans send through recv.
    assert (
        cfg.segment_off(3, 2, self_from_send=True) + cfg.slab_bytes <= cfg.operand_bytes
    )


def test_a_bf16_slab_is_twice_the_bytes_in_twice_the_k_steps():
    """bf16 doubles every payload byte and halves the K step's elements; a K
    step is 128 bytes either way."""
    fp8 = A2aGemmConfig(world_size=8, m_local=3968, k=7168, block_m=128)
    bf16 = A2aGemmConfig(
        world_size=8, m_local=3968, k=7168, block_m=128, elem_bytes=BF16_BYTES
    )
    bf16.validate()
    assert bf16.block_k == BLOCK_K_BF16 and BLOCK_K_BF16 * 2 == BLOCK_K
    assert bf16.k_steps_per_shard == 2 * fp8.k_steps_per_shard == 896 // 64
    assert bf16.slab_bytes == 2 * fp8.slab_bytes == 3968 * 896 * 2
    assert bf16.chunk_bytes * bf16.chunks == bf16.slab_bytes
    assert bf16.recv_off % 4096 == 0
    assert bf16.recv_slot_off(7) + bf16.slab_bytes <= bf16.window_bytes
    # Element offsets into the int16 A view are whole: every segment starts on
    # an even byte.
    for src in range(8):
        assert bf16.segment_off(src, 3, self_from_send=True) % BF16_BYTES == 0


def test_window_bytes_for_refuses_what_the_constructor_refuses():
    """bf16's window depends on ``chunks`` (uneven bands pad the recv slots), so
    sizing takes the constructor's ``chunks``, and refuses a count or a quant
    the constructor would refuse rather than size a window for it."""
    from mori.ops.a2a_gemm import A2aGemmOp

    size = dict(k=7168, m_max=3968, quant="bf16")
    assert A2aGemmOp.window_bytes_for(8, chunks=MAX_CHUNKS, **size) > 0
    for bad in (0, MAX_CHUNKS + 1):
        with pytest.raises(ValueError, match="chunks must be in"):
            A2aGemmOp.window_bytes_for(8, chunks=bad, **size)
    with pytest.raises(ValueError, match="quant="):
        A2aGemmOp.window_bytes_for(8, k=7168, m_max=4096, quant="fp16")


def test_uneven_bands_pad_the_recv_slots_and_the_last_put_stays_in_the_window():
    """MiniMax-H3's 3968 rows per rank are 31 tiles of 128, a prime: four bands
    are 8, 8, 8 and 7 tiles, and the last band's put still moves 8 tiles' bytes.
    Its source reads run past the slab into the window, never out of it, and its
    destination is the slot's padding, never the next slot."""
    cfg = A2aGemmConfig(
        world_size=8, m_local=3968, k=7168, block_m=128, chunks=4, elem_bytes=BF16_BYTES
    )
    cfg.validate()
    row = cfg.k_shard * BF16_BYTES
    assert cfg.m_tiles_per_chunk == 8 and cfg.chunk_rows == 1024
    assert cfg.chunk_bytes == 1024 * row
    assert cfg.recv_slot_bytes == 4096 * row == cfg.slab_bytes + 128 * row
    for src in range(7):
        nxt = cfg.recv_slot_off(src + 1)
        assert cfg.recv_slot_off(src) + cfg.recv_slot_bytes == nxt
    last = cfg.chunks - 1
    # Source: send[7]'s last band, read whole.
    src_end = cfg.send_slot_off(7) + last * cfg.chunk_bytes + cfg.chunk_bytes
    assert src_end > cfg.send_slot_off(7) + cfg.slab_bytes  # past the slab...
    assert src_end <= cfg.window_bytes  # ...but inside the window
    # Destination: recv[7]'s last band, inside its own slot.
    assert cfg.recv_slot_off(7) + cfg.chunks * cfg.chunk_bytes <= cfg.recv_end
    assert cfg.segment_off(7, 0, self_from_send=True) + cfg.recv_slot_bytes == (
        cfg.operand_bytes
    )
    # Even bands keep the slots slab-sized.
    even = A2aGemmConfig(
        world_size=8, m_local=4096, k=7168, block_m=128, chunks=4, elem_bytes=BF16_BYTES
    )
    assert even.recv_slot_bytes == even.slab_bytes


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(world_size=4, m_local=2304, k=6144, chunks=4),  # bands of 3 of 9 tiles
        dict(world_size=4, m_local=768, k=6144, chunks=4),  # more bands than tiles
        dict(world_size=4, m_local=600, k=6144),  # not whole 128-row granules
        dict(world_size=4, m_local=512, k=6144, chunks=MAX_CHUNKS + 1),
        dict(world_size=9, m_local=512, k=9216),
        dict(world_size=8, m_local=512, k=6144 + 512),  # k_shard not whole K steps
        dict(world_size=4, m_local=512, k=6144, block_m=192),
        dict(world_size=8, m_local=512, k=8 * 96, elem_bytes=BF16_BYTES),
        dict(world_size=4, m_local=512, k=6144, elem_bytes=4),
    ],
)
def test_validate_rejects_what_the_kernel_cannot_express(kwargs):
    with pytest.raises(ValueError):
        A2aGemmConfig(**kwargs).validate()


def test_the_bf16_defaults_import_from_the_package():
    """docs/fused-a2a-gemm.md imports BF16_CHUNKS, BF16_WAIT and bf16_bands from
    the package, beside default_chunks and default_wait; like them, they
    resolve from op.py on first access. No GPU."""
    pytest.importorskip("flydsl")
    import mori.ops.a2a_gemm as pkg
    from mori.ops.a2a_gemm import op

    assert [name for name in pkg.__all__ if not hasattr(pkg, name)] == []
    for name in ("BF16_CHUNKS", "BF16_WAIT", "bf16_bands"):
        assert name in pkg.__all__ and getattr(pkg, name) is getattr(op, name)


def test_the_4_wave_bf16_gemm_refuses_what_it_cannot_run():
    """256x256 tiles of bf16, per-tile waits and a B under 2^31 elements only,
    refused before anything compiles. No GPU."""
    pytest.importorskip("flydsl")
    from mori.ops.a2a_gemm import compile_bf16_a2a_gemm_4w

    shape = dict(world_size=8, m_local=512, k=8 * 256)
    ok = A2aGemmConfig(**shape, elem_bytes=BF16_BYTES)
    for cfg, kw in (
        (A2aGemmConfig(**shape), {}),  # fp8
        (A2aGemmConfig(**shape, block_m=128, elem_bytes=BF16_BYTES), {}),
        (ok, dict(BLOCK_N=128)),
        (ok, dict(N=1024 + 128)),
        (ok, dict(N=(1 << 31) // ok.k)),  # B's offsets are 32-bit
        (ok, dict(wait="segment")),
        (ok, dict(acquire="wb")),
        (ok, dict(self_from_send=False)),
    ):
        with pytest.raises(ValueError):
            compile_bf16_a2a_gemm_4w(cfg, 0, **{"N": 1024, **kw})


requires_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="needs at least 2 GPUs"
)


WORKER = Path(__file__).with_name("a2a_gemm_worker.py")


def _torchrun(script, *args, timeout=1800, with_output=False):
    """Run ``script`` on every GPU; return its ``RESULT_JSON`` lines (and the
    whole output, ``with_output``). A hang is a failure, and the timeout is what
    turns it into one."""
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    world = min(8, torch.cuda.device_count())
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(script),
            *args,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out[-4000:]
    rows = [
        json.loads(ln.removeprefix("RESULT_JSON "))
        for ln in out.splitlines()
        if ln.startswith("RESULT_JSON ")
    ]
    return (world, rows, out) if with_output else (world, rows)


@requires_gpus
# A pull request runs "none", the README's variant; "inv" is the op's default,
# which test_a2a_gemm_op.py runs on every pull request.
@pytest.mark.parametrize(
    "acquire", [pytest.param("inv", marks=pytest.mark.ci_full), "none"]
)
def test_every_mode_is_exact_to_the_fp8_floor_back_to_back(acquire):
    world, rows = _torchrun(
        BENCH,
        "-m", "512",
        "-n", "1024",
        "-k", str(min(8, torch.cuda.device_count()) * 256),
        "--chunks", "1", "2",
        "--wait", "segment", "tile",
        "--acquire", acquire,
        "--warmup", "2",
        "--iters", "3",
        "--min-seconds", "0",
        "--back-to-back", "8",
    )  # fmt: skip
    seen = {(r["mode"], r["chunks"], r["wait"]) for r in rows}
    assert seen == {
        ("gemm-only", None, None),
        ("split-rccl", None, None),
        ("split-sdma", None, None),
        *{("fused-sdma", c, w) for c in (1, 2) for w in ("segment", "tile")},
    }, seen
    for r in rows:
        assert r["validated"] and r["rel_l2"] < 3e-3, r


def _hashes_by_rank(out):
    """``OUTHASH <tag> rank=<r> <sha>`` records -> {rank: {tag: [sha, ...]}}, in
    the order each rank printed them (one per validated call: two operand sets
    per case). Matched anywhere in the output rather than per line: with
    unbuffered output a rank's newline is a write of its own, so the ranks'
    records can run together on one line."""
    got = {}
    for tag, rank, sha in _OUTHASH.findall(out):
        got.setdefault(rank, {}).setdefault(tag, []).append(sha)
    return got


@requires_gpus
@pytest.mark.parametrize("block_m, block_n", [(256, 256), (128, 128)])
def test_bf16_every_mode_is_bit_exact_to_the_others_back_to_back(block_m, block_n):
    """The bf16 GEMM (kernels_bf16.py) in every mode. Each tile accumulates the
    same K steps in the same order whatever the mode, so every mode's C is the
    same bytes as gemm-only's, not just close to the reference; 128x128 is the
    tile MiniMax-H3's 3968-row shard needs."""
    world, rows, out = _torchrun(
        BENCH,
        "--dtype", "bf16",
        "--block-m", str(block_m),
        "--block-n", str(block_n),
        "-m", "512",
        "-n", "1024",
        "-k", str(min(8, torch.cuda.device_count()) * 256),
        "--chunks", "1", "2",
        "--wait", "segment", "tile",
        "--acquire", "none",
        "--warmup", "2",
        "--iters", "3",
        "--min-seconds", "0",
        "--back-to-back", "8",
        "--print-hash",
        with_output=True,
    )  # fmt: skip
    seen = {(r["mode"], r["chunks"], r["wait"]) for r in rows}
    assert seen == {
        ("gemm-only", None, None),
        ("split-rccl", None, None),
        ("split-sdma", None, None),
        *{("fused-sdma", c, w) for c in (1, 2) for w in ("segment", "tile")},
    }, seen
    for r in rows:
        assert r["dtype"] == "bf16" and r["block_n"] == block_n, r
        assert r["validated"] and r["rel_l2"] < 3e-3, r
    hashes = _hashes_by_rank(out)
    assert len(hashes) == world, sorted(hashes)
    for rank, by_tag in hashes.items():
        want = by_tag["gemm-only-m512-c1"]
        assert len(want) == 2, by_tag
        for tag, got in by_tag.items():
            # fused-sdma prints one line per wait mode under the same tag.
            assert got == want * (len(got) // 2), (rank, tag, got, want)


@requires_gpus
@pytest.mark.parametrize(
    "dtype, block_m, m", [("fp8", 256, 768), ("bf16", 128, 640), ("bf16", 256, 640)]
)
def test_uneven_bands_land_the_same_bytes_as_gemm_only(dtype, block_m, m):
    """Bands of ``ceil(m_tiles/chunks)`` tiles, the last one short: 3 tiles in
    2 + 1, 5 in 3 + 2 and 2 + 2 + 1. The short band's put moves a whole band's
    bytes into the recv slot's padding, so every fused C is still gemm-only's,
    byte for byte, back to back. 640 rows at block_m=256 are 2.5 tiles: the
    partial last tile reads padding past its rows and stores none of them."""
    world, rows, out = _torchrun(
        BENCH,
        "--dtype", dtype,
        "--block-m", str(block_m),
        "--modes", "gemm-only", "split-sdma", "fused-sdma",
        "-m", str(m),
        "-n", "1024",
        "-k", str(min(8, torch.cuda.device_count()) * 256),
        "--chunks", "1", "2", "3",
        "--wait", "segment", "tile",
        "--acquire", "none",
        "--warmup", "2",
        "--iters", "3",
        "--min-seconds", "0",
        "--back-to-back", "8",
        "--print-hash",
        with_output=True,
    )  # fmt: skip
    seen = {(r["mode"], r["chunks"], r["wait"]) for r in rows}
    assert seen == {
        ("gemm-only", None, None),
        ("split-sdma", None, None),
        *{("fused-sdma", c, w) for c in (1, 2, 3) for w in ("segment", "tile")},
    }, seen
    for r in rows:
        assert r["validated"] and r["rel_l2"] < 3e-3, r
    hashes = _hashes_by_rank(out)
    assert len(hashes) == world, sorted(hashes)
    for rank, by_tag in hashes.items():
        want = by_tag[f"gemm-only-m{m}-c1"]
        assert len(want) == 2, by_tag
        for tag, got in by_tag.items():
            assert got == want * (len(got) // 2), (rank, tag, got, want)


@requires_gpus
@pytest.mark.parametrize("k_steps", [2, 3, pytest.param(14, marks=pytest.mark.ci_full)])
def test_bf16_four_waves_land_the_eight_wave_bytes(k_steps):
    """The 4-wave GEMM (kernels_bf16_4w.py) beside the 8-wave one, in every mode,
    in the same rounds. Its loop runs K tiles in pairs and finds each tile's
    source at run time: with 2 K tiles per source every pair crosses into the
    next source, with 3 every other pair does, and 14 is MiniMax-H3's (K 7168
    at P=8). 640 rows are 2.5 row tiles, in 1, 2 and 3 bands. Every C, back to
    back too, is the 8-wave gemm-only's bytes."""
    world, rows, out = _torchrun(
        BENCH,
        "--dtype", "bf16",
        "--waves", "8", "4",
        "-m", "640",
        "-n", "1024",
        "-k", str(min(8, torch.cuda.device_count()) * k_steps * BLOCK_K_BF16),
        "--chunks", "1", "2", "3",
        "--wait", "segment", "tile",
        "--acquire", "none",
        "--warmup", "2",
        "--iters", "3",
        "--min-seconds", "0",
        "--back-to-back", "8",
        "--print-hash",
        with_output=True,
    )  # fmt: skip
    seen = {(r["mode"], r["chunks"], r["wait"], r["waves"]) for r in rows}
    unfused = ("gemm-only", "split-rccl", "split-sdma")
    assert seen == {
        *{(mode, None, None, v) for mode in unfused for v in (8, 4)},
        *{("fused-sdma", c, w, 8) for c in (1, 2, 3) for w in ("segment", "tile")},
        # The 4-wave GEMM skips --wait segment.
        *{("fused-sdma", c, "tile", 4) for c in (1, 2, 3)},
    }, seen
    for r in rows:
        assert r["validated"] and r["rel_l2"] < 3e-3, r
    hashes = _hashes_by_rank(out)
    assert len(hashes) == world, sorted(hashes)
    for rank, by_tag in hashes.items():
        # gemm-only on 8 waves, then on 4: the same two outputs twice.
        want = by_tag["gemm-only-m640-c1"]
        assert len(want) == 4 and want[2:] == want[:2], (rank, want)
        for tag, got in by_tag.items():
            assert got == want[:2] * (len(got) // 2), (rank, tag, got, want)


#: isa_4w.compile_isa's worker for a2a_gemm's 4-wave kernel at world 8 (argv:
#: fused | plain, M, N, K, chunks, rank).
_ISA_WORKER = r"""
import sys

import flydsl.expr as fx
import torch

from mori.ops.a2a_gemm import A2aGemmConfig
from mori.ops.a2a_gemm.kernels_bf16_4w import compile_bf16_a2a_gemm_4w
from mori.ops.a2a_gemm.layout import BF16_BYTES

fuse = sys.argv[1] == "fused"
m, n, k, chunks, rank = map(int, sys.argv[2:7])
cfg = A2aGemmConfig(8, m, k, 256, chunks, elem_bytes=BF16_BYTES)
launch = compile_bf16_a2a_gemm_4w(
    cfg, rank, N=n, fuse=fuse, self_from_send=True, wait="tile", acquire="none"
)
a = torch.empty(cfg.operand_bytes // 2, dtype=torch.int16)
b = torch.empty(n * k, dtype=torch.int16)
c = torch.empty(m * n, dtype=torch.bfloat16)
try:
    launch(a, b, c, 0, 0, stream=fx.Stream(None))
except Exception as e:
    print(f"no launch: {type(e).__name__}")
"""


@pytest.mark.parametrize(
    "mode, k, chunks, rank", [("fused", 1536, 3, 7), ("plain", 1024, 1, 0)]
)
def test_bf16_four_waves_read_their_accumulators_only_after_the_finish(
    tmp_path, mode, k, chunks, rank
):
    """isa_4w's check on a2a_gemm's 4-wave kernel, whose loop also carries the
    walk's tokens. Fused at K=1536 (3 K tiles per source: 24 tiles, ten pairs)
    on rank 7, whose sources wrap; plain (gemm-only and split) at K=1024."""
    pytest.importorskip("flydsl")
    ins = isa_4w.compile_isa(tmp_path, _ISA_WORKER, mode, 640, 1024, k, chunks, rank)
    isa_4w.check_accumulators(ins)


@pytest.fixture(scope="module")
def band_counts():
    """Every band-count case, keyed case/wait, from one launch."""
    _, rows = _torchrun(WORKER, "--case", "all", timeout=900)
    return {r["case"]: r["ranks"] for r in rows}


@requires_gpus
@pytest.mark.parametrize("wait", ["segment", "tile"])
@pytest.mark.parametrize("case", ["wrap", "mixed"])
def test_band_counts_survive_the_wrap_and_a_change_of_chunks(case, wait, band_counts):
    """``wrap``: signal counters preset just below 2^32, so the bands of the
    fourth call carry them across -- an unsigned compare against an offset
    target spins forever there. ``mixed``: one arm, then calls alternating
    c4 and c2 -- a target counted as ``epoch * chunks`` reads early or hangs."""
    for verdicts in band_counts[f"{case}/{wait}"]:
        assert len(verdicts) == 6, verdicts
        assert all(v["ok"] for v in verdicts), verdicts
