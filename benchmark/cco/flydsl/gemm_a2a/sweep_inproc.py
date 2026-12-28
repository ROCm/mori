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
"""Every case of a sweep in one process, on one communicator.

``sweep_models.py`` launches torchrun once per case and settles 25 s between
launches, so a box spends most of a sweep with its GPUs idle -- which a cluster
that reclaims idle GPUs reads, correctly, as idle. Here one job builds every
case on the same communicator, window and dev-comm, interleaves the rounds
in-process, and times each case with ``bench_gemm_a2a``'s ``stream`` mode
(launches back to back, an event between each, for about ``--min-seconds``,
in a batch count every rank agrees on),
so the GPUs stay busy from the first case to the last.

The window is sized for the largest case and zeroed before each one: the
election counters, call counter and credits are read before they are written.

Kernels are built once per process and reused by later rounds: FlyDSL traces a
kernel in Python on every build, cache hit or not, and that trace is most of a
case's wall time. Rows already in ``--out`` are skipped, so a stopped sweep
resumes where it was.

    torchrun --nproc_per_node=8 sweep_inproc.py --suite models --quant ptpc \\
        --alt-tile --rounds 3 --out models.jsonl
    torchrun --nproc_per_node=4 sweep_inproc.py --suite minimax --rounds 1 \\
        --round-offset 0 --out minimax.jsonl

``--arms ab`` replaces each suite's arms with GemmA2AOp's chunking and counter
before and after the wave rule, at the op's tile: ``default_chunks``' count with
the ``acq_rel`` counter (before), the same count relaxed, and one chunk per wave
relaxed (after), with ``gemm-only`` for scale:

    torchrun --nproc_per_node=8 sweep_inproc.py --suite models --arms ab --out ab8.jsonl
    torchrun --nproc_per_node=4 sweep_inproc.py --suite minimax --arms ab --out ab4.jsonl

``--arms tiles`` checks the tile rule and the boundary schedule: both tiles with
one chunk per wave, and the boundary schedule at the rule's tile, at M=2048 to
16384, on shapes either side of ``layout.LINK_BOUND_WK`` (``models``: 70B,
405B, 8B and Qwen3-32B at the launch's world size; ``minimax``: M3 dense and
indexer, 70B and 405B):

    torchrun --nproc_per_node=8 sweep_inproc.py --suite models --arms tiles --out t8.jsonl
    torchrun --nproc_per_node=4 sweep_inproc.py --suite minimax --arms tiles --out t4.jsonl

``--arms confirm`` runs GemmA2AOp's fused defaults before and after the tile rule
and the schedule rule on the same shapes: the P=8 tile rule with the kernel's
order, against ``default_block_m`` with world_size and k and ``--schedule auto``.

``--arms publish`` compares the fused tail's publication at the op's defaults
otherwise: the staged C cached with thread 0's system fence on every tile
(``fenced``, the publication before) against write-through with no fence
(``write-through``, the default), with the staging GEMM alone for scale.
``wt+release`` adds thread 0's system-scope release to write-through
(``gemm_ag``'s default publication): an L2 writeback per tile with no dirty C
in it, so what it costs is the operation itself.
``--suite h3`` is MiniMax-H3's bf16 QKV at P=8 (``--quant bf16``), and
``--waves 4`` runs it on the 4-wave bf16 GEMM:

    torchrun --nproc_per_node=8 sweep_inproc.py --suite models --arms publish --out p8.jsonl
    torchrun --nproc_per_node=8 sweep_inproc.py --suite h3 --quant bf16 --arms publish \\
        --out h3.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_gemm_a2a as B  # noqa: E402

from mori.cco import (  # noqa: E402
    CCODevCommRequirements,
    Communicator,
    GDA_CONNECTION_NONE,
)
from mori.ops.gemm_a2a.layout import (  # noqa: E402
    boundary_schedule,
    default_block_m,
    default_chunks,
)
import mori.ops.gemm_a2a.kernels_fused_bf16 as _KB  # noqa: E402

#: The two QKV shapes of the README's model tables, at P=8.
MODELS = {"70B": dict(n=10240, k=8192), "405B": dict(n=18432, k=16384)}
MS = (2048, 4096, 8192, 16384)
CONFIGS = [
    ("gemm-only", []),
    ("split-sdma", []),
    ("split-rccl", []),
    ("fused-sdma", ["--chunks", "4"]),
    ("fused-sdma", ["--chunks", "8"]),
]
ALT_CONFIGS = [
    ("gemm-only", []),
    ("fused-sdma", ["--chunks", "4"]),
    ("fused-sdma", ["--chunks", "8"]),
]

#: MiniMax-M3's QKV under Ulysses SP4 (aiter #6689's large path): dense is
#: Q|K|V per destination, 2304 columns; indexer adds IQ|IK, 2560, which mori can
#: only express with IK's 128 weight rows replicated per destination (+3.9%
#: compute against aiter's computed-once IK).
MINIMAX = {"dense": dict(n=9216, k=6144), "indexer": dict(n=10240, k=6144)}
MINIMAX_ARMS = {  # M -> (block_m, chunks); the first is GemmA2AOp's pick at P=4
    2048: [(128, 8), (128, 4), (256, 4)],
    4096: [(256, 8), (128, 8), (256, 4)],
    8192: [(256, 8), (128, 16), (256, 16)],
}

#: MiniMax-H3's QKV under Ulysses SP8, bf16 (``--suite h3``, ``--arms publish``
#: only): 2688 columns per destination, a ragged shard of 10.5 tiles; M rows per
#: rank for 5 / 10 / 15 s of 1344x768 t2va (the whole sequence, video, audio
#: and text padded to 1024, over 8 ranks): 18.5, 36 and 53.5 row tiles of 256.
H3 = {"qkv": dict(n=21504, k=5376)}
H3_MS = (4736, 9216, 13696)


def _memo(fn):
    """``fn`` with its results kept per argument list (configs are frozen
    dataclasses, so their repr is their identity)."""
    built = {}

    def wrapped(*args, **kwargs):
        key = repr((args, sorted(kwargs.items())))
        if key not in built:
            built[key] = fn(*args, **kwargs)
        return built[key]

    return wrapped


for _name in (
    "compile_fused_gemm_a2a",
    "compile_gemm_local",
    "build_sdma_phases",
):
    setattr(B, _name, _memo(getattr(B, _name)))
# The bench imports the bf16 builder when it runs a case, from the module.
_KB.compile_bf16_gemm_a2a = _memo(_KB.compile_bf16_gemm_a2a)


def _done(path: str) -> set:
    """(round, key) of the rows ``path`` already holds."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(d["round"], d["key"]) for d in map(json.loads, f) if "us" in d}


def _ab_arms(m: int, n: int, quant: str, world: int, num_cus: int):
    """(label, mode, extra argv) of ``--arms ab`` at one shape, at the op's tile."""
    bm = default_block_m(m, n, quant, num_cus=num_cus)
    c = default_chunks(m, n // world, bm)
    return [
        ("gemm-only", "gemm-only", []),
        (f"c{c} acq_rel", "fused-sdma", ["--chunks", str(c), "--ctr-order", "acq_rel"]),
        (f"c{c}", "fused-sdma", ["--chunks", str(c)]),
        ("waves", "fused-sdma", ["--chunk-rule", "waves"]),
    ]


def _publish_arms(quant: str):
    """(label, mode, extra argv) of ``--arms publish`` at one shape: the op's
    tile, chunk rule and schedule, with the staging GEMM alone for scale."""
    tile = ["--block-m", "256", "--block-n", "256"] if quant == "bf16" else []
    tile = tile or ["--block-m", "0"]
    fused = ["--chunk-rule", "waves", "--schedule", "auto", *tile]
    return [
        ("gemm-staging", "gemm-staging", tile),
        ("fenced", "fused-sdma", [*fused, "--no-peer-uncached", "--fence", "leader"]),
        ("write-through", "fused-sdma", fused),
        ("wt+release", "fused-sdma", [*fused, "--fence", "release"]),
    ]


#: ``--arms tiles``: QKV shapes either side of LINK_BOUND_WK at each world size.
#: 8B (Llama-3.1-8B, K=4096) and 70B at P=4 are link-bound by the rule; Qwen3-32B
#: (K=5120) at P=8 sits just above it.
TILE_SHAPES = {
    "models": {
        "70B": dict(n=10240, k=8192),
        "405B": dict(n=18432, k=16384),
        "8B": dict(n=6144, k=4096),
        "32B": dict(n=10240, k=5120),
    },
    "minimax": {
        "dense": dict(n=9216, k=6144),
        "indexer": dict(n=10240, k=6144),
        "70B": dict(n=10240, k=8192),
        "405B": dict(n=18432, k=16384),
    },
}


def _tile_arms(m: int, n: int, k: int, quant: str, world: int, num_cus: int):
    """(label, extra argv) of ``--arms tiles`` at one shape."""
    pick = default_block_m(m, n, quant, num_cus=num_cus, world_size=world, k=k)
    arms = [(f"t{bm}", ["--block-m", str(bm)]) for bm in (128, 256)]
    # The boundary arm only where the schedule applies on every rank.
    if all(
        boundary_schedule(m // pick, n // world // 256, world, r, num_cus) is not None
        for r in range(world)
    ):
        arms.append(
            (f"boundary t{pick}", ["--block-m", str(pick), "--schedule", "boundary"])
        )
    return arms


def _cases(a, world: int, num_cus: int):
    out = []
    if a.suite == "h3" and (a.arms != "publish" or a.quant != "bf16"):
        raise SystemExit("--suite h3 takes --arms publish --quant bf16 only")
    if a.waves != 8 and (a.arms != "publish" or a.quant != "bf16"):
        raise SystemExit("--waves 4 takes --arms publish --quant bf16 only")
    waves = ["--waves", str(a.waves)] if a.waves != 8 else []
    if a.arms == "publish":
        shapes = {"models": MODELS, "minimax": MINIMAX, "h3": H3}[a.suite]
        ms = {"models": MS, "minimax": tuple(MINIMAX_ARMS), "h3": H3_MS}[a.suite]
        for m in ms:
            for name, shape in shapes.items():
                n, k = shape["n"], shape["k"]
                if waves:
                    name = f"{name}/4w"
                for label, mode, extra in _publish_arms(a.quant):
                    argv = ["--mode", mode, "-m", str(m), "-n", str(n), "-k", str(k)]
                    argv += ["--quant", a.quant, *extra, *waves]
                    out.append((f"{name}@M{m} {label}", name, m, argv))
    elif a.arms == "confirm":
        for m in MS:
            for name, shape in TILE_SHAPES[a.suite].items():
                n, k = shape["n"], shape["k"]
                before = default_block_m(m, n, a.quant, num_cus=num_cus)
                for label, extra in (
                    (f"before t{before}", ["--block-m", str(before)]),
                    ("after", ["--block-m", "0", "--schedule", "auto"]),
                ):
                    argv = [
                        "--mode",
                        "fused-sdma",
                        "-m",
                        str(m),
                        "-n",
                        str(n),
                        "-k",
                        str(k),
                    ]
                    argv += ["--quant", a.quant, "--chunk-rule", "waves", *extra]
                    out.append((f"{name}@M{m} {label}", name, m, argv))
    elif a.arms == "tiles":
        for m in MS:
            for name, shape in TILE_SHAPES[a.suite].items():
                n, k = shape["n"], shape["k"]
                for label, extra in _tile_arms(m, n, k, a.quant, world, num_cus):
                    argv = [
                        "--mode",
                        "fused-sdma",
                        "-m",
                        str(m),
                        "-n",
                        str(n),
                        "-k",
                        str(k),
                    ]
                    argv += ["--quant", a.quant, "--chunk-rule", "waves", *extra]
                    out.append((f"{name}@M{m} {label}", name, m, argv))
    elif a.arms == "ab":
        shapes = MODELS if a.suite == "models" else MINIMAX
        ms = MS if a.suite == "models" else tuple(MINIMAX_ARMS)
        for m in ms:
            for name, shape in shapes.items():
                n, k = shape["n"], shape["k"]
                for label, mode, extra in _ab_arms(m, n, a.quant, world, num_cus):
                    argv = ["--mode", mode, "-m", str(m), "-n", str(n), "-k", str(k)]
                    argv += ["--quant", a.quant, "--block-m", "0", *extra]
                    out.append((f"{name}@M{m} {label}", name, m, argv))
    elif a.suite == "models":
        for m in MS:
            for name, shape in MODELS.items():
                n, k = shape["n"], shape["k"]
                configs = [(mode, list(extra), 0) for mode, extra in CONFIGS]
                if a.alt_tile and a.quant == "ptpc" and m % 256 == 0:
                    pick = default_block_m(m, n, a.quant, num_cus=num_cus)
                    alt = 128 if pick == 256 else 256
                    configs += [(mode, list(extra), alt) for mode, extra in ALT_CONFIGS]
                for mode, extra, bm in configs:
                    key = f"{name}@M{m} {mode} {' '.join(extra)}".strip()
                    if bm:
                        key += f" --block-m {bm}"
                    argv = ["--mode", mode, "-m", str(m), "-n", str(n), "-k", str(k)]
                    argv += ["--quant", a.quant, "--block-m", str(bm), *extra]
                    if mode != "gemm-only":
                        argv += ["--phase-split"]
                    out.append((key, name, m, argv))
    else:
        for case, shape in MINIMAX.items():
            for m, arms in MINIMAX_ARMS.items():
                for i, (bm, c) in enumerate(arms):
                    key = f"{case}@M{m} fused-sdma bm{bm} c{c}" + (
                        " (op default)" if i == 0 else ""
                    )
                    argv = ["--mode", "fused-sdma", "-m", str(m), "-n", str(shape["n"])]
                    argv += ["-k", str(shape["k"]), "--block-m", str(bm)]
                    argv += ["--chunks", str(c)]
                    out.append((key, case, m, argv))
                if case == "dense":
                    for mode in ("gemm-only", "split-rccl"):
                        argv = ["--mode", mode, "-m", str(m), "-n", str(shape["n"])]
                        argv += ["-k", str(shape["k"]), "--block-m", "0"]
                        out.append((f"{case}@M{m} {mode}", case, m, argv))
    common = ["--warmup", str(a.warmup), "--iters", str(a.iters)]
    common += ["--timing", "stream", "--min-seconds", str(a.min_seconds)]
    return [
        (key, name, m, B.build_parser().parse_args(argv + common))
        for key, name, m, argv in out
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("models", "minimax", "h3"), required=True)
    ap.add_argument("--quant", default="ptpc")
    ap.add_argument("--alt-tile", action="store_true")
    ap.add_argument(
        "--arms",
        choices=("default", "ab", "tiles", "confirm", "publish"),
        default="default",
    )
    # --arms publish --quant bf16: 4 runs the 4-wave bf16 GEMM.
    ap.add_argument("--waves", type=int, choices=(8, 4), default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round-offset", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--min-seconds", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    local_rank, rank, world, uid = B._setup_distributed()
    B.TIMING, B.MIN_SECONDS = "stream", a.min_seconds
    num_cus = torch.cuda.get_device_properties(local_rank).multi_processor_count
    cases = _cases(a, world, num_cus)
    done = [_done(a.out) if rank == 0 else None]
    dist.broadcast_object_list(done, src=0)
    done = done[0]
    # Resolve each case's tile and size its window once, up front.
    sizes = []
    for _, _, _, args in cases:
        P = B._plan_case(args, world, rank, local_rank)
        sizes.append(P.alloc_bytes)
        del P
    torch.cuda.empty_cache()
    cap = max(sizes)
    with Communicator.init(
        world, rank, uid, per_rank_vmm=2 * cap + (256 << 20)
    ) as comm:
        mem = comm.alloc_mem(cap)
        win = comm.register_window(mem.ptr, mem.size)
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = 1
        dc = comm.create_dev_comm(reqs)
        out = open(a.out, "a") if rank == 0 else None
        for r in range(a.rounds):
            rnd = a.round_offset + r
            order = cases if rnd % 2 == 0 else cases[::-1]
            for key, name, m, args in order:
                if (rnd, key) in done:
                    continue
                P = B._plan_case(args, world, rank, local_rank)
                t0 = time.time()
                res = B._run_case(comm, mem, win, args, P, rank, world, dev_comm=dc)
                del P
                if rank == 0:
                    rec = {
                        "round": rnd,
                        "key": key,
                        "shape": name,
                        "suite": a.suite,
                        "wall_s": round(time.time() - t0, 1),
                        **res,
                    }
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    print(
                        f"r{rnd} {key:<48} {res['us']:>9.1f}us "
                        f"ok={res['validated']}",
                        flush=True,
                    )
        if out:
            out.close()
        win.close()
        mem.close()
    dist.barrier()
    if rank == 0:
        print("INPROCDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
