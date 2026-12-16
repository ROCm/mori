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
"""GemmAllReduceDecodeOp's all-reduce and quant on real ranks, without aiter
(torchrun --nproc_per_node=4).

The op's GEMM is stubbed out: a call's ``a_fp8 [M, 2N]`` carries the bytes of a BF16
``[M, N]`` term, and the stub copies them where the GEMM writes its output (the op is
built with K = 2N for that), so the all-reduce and the quant run as in a real call. Per
case (N, m_max, the M called):
- **accuracy:** ``y`` against the fp32 sum of the ranks' terms, element by element,
  within the plan's wire bound (gemm_ar_decode_reference.wire_bound);
- **the quant:** ``y_fp8`` and ``y_scale`` against aiter's MX formula on ``y``;
- **agreement:** every rank returns the same ``y``;
- **new data each call:** two term sets per M, copied in place before each call, so
  repeated calls, graph replays and the calls after a 2^32 counter preset each see the
  other set than the call before, and must repeat the eager bytes for their own set;
- **garbage padding rows**, NaN and Inf included, never reach valid rows;
- **the two-shot's inbox edges,** where the last block's top lanes lie past the slot:
  M = m_max = 7 at N=2560, and M=102 at N=2688 with m_max=128 (the slot is sized for
  M=102). A re-arm past the slot only hangs when it races a unit in flight, so the edge
  M is called back to back many times; after each synchronised call there, the units
  such a re-arm would hit are read back (:func:`_edge_units_hold_data`);
- **refusals:** a transposed ``a_scale`` raises ValueError, a call after ``close()``
  RuntimeError;
- **a launch's own error:** with a HIP error left on the thread just before it, the
  quant's launch still returns 0.

Prints ``RESULT_JSON {...}`` on rank 0 and exits non-zero on any failure. Every rank
dumps its stacks and exits after ``--timeout`` seconds, so a hung kernel fails the run
instead of holding the GPUs.
"""

import argparse
import faulthandler
import json
import os
import sys
from typing import NamedTuple

import torch
import torch.distributed as dist

from gemm_ar_decode_reference import mx_quant_mismatches, wire_bound

FP8, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
# Two sets, not three: a Lamport inbox comes back every third call, and with three sets
# a unit left from its previous round would hold the same bytes as the new one.
SETS = 2


class Case(NamedTuple):
    n: int
    m_max: int
    ms: tuple  # the M called, eager, repeated, in the graph and after the wrap
    edge: int = 0  # the case's only two-shot M, whose part fills the inbox slot
    calls: int = 0  # calls at the edge M back to back, with no host sync


CASES = (
    # DeepSeek-V4.1-Flash wo_b's N at every plan: the one-shot, the two-shot, the
    # two-stage from cached and from uncached GEMM output.
    Case(5120, 768, (1, 6, 7, 102, 103, 384, 768)),
    # part = max_part = 560 positions: 17.5 two-shot blocks.
    Case(2560, 7, (7,), edge=7, calls=20000),
    # The two-shot's slot sized for M=102 (8568 positions, 267.75 blocks), and the
    # two-stage at an N where its grid is below the plan's cap (34 and 42 blocks).
    Case(2688, 128, (102, 103, 128), edge=102, calls=4000),
)


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _same(outs, ref):
    return all(torch.equal(_bits(a), _bits(b)) for a, b in zip(outs, ref))


def _terms(m, n, dev, g):
    """A rank's BF16 [M, N] term: Gaussian, scaled per 32-group by 2^-4 to 2^4 (packs of
    different exponents), with about 1% of the groups zero."""
    x = torch.randn(m, n // 32, 32, device=dev, generator=g)
    x = x * torch.exp2(torch.randint(-4, 5, (m, n // 32, 1), device=dev, generator=g))
    x[torch.rand(m, n // 32, device=dev, generator=g) < 0.01] = 0
    return x.view(m, n).to(torch.bfloat16)


def _edge_units_hold_data(op, rank, world, dev):
    """After a synchronised two-shot call, with every block on one round: do block 0's
    units from rank 0 in both inboxes of that round still hold data?

    They are what a re-arm past the last block's slot hits: for peer NG - 1 the slot
    after its last one is source 0's in the next buffer, which is this round's. A unit
    never has an all-ones dword, the armed value, and is only re-armed in the next
    round. White box: op.py's layout, an inbox of [NBUF][ws][max_part] 12-byte units,
    the all-gather's after the reduce-scatter's, after the one-shot's region.
    """
    if rank == 0:  # nothing sends rank 0 its own units
        return True
    import mori.ops.gemm_ar_decode.op as decode_op

    nbuf, slot = decode_op._NBUF, op._max_part
    r = (int(op._rc2[0]) - 1) % nbuf
    base = op._inbox + nbuf * world * op._max_packs1 * decode_op._PACK
    for first in (r * world * slot, (nbuf + r) * world * slot):
        mem = decode_op._wrap(base + 12 * first, (6 * decode_op.TWOSHOT_PPB,), dev)
        if bool((mem.view(torch.int32) == -1).any()):
            return False
    return True


def run_case(case, gloo, rank, world, dev, fails, stats):
    from mori.ops.gemm_ar_decode import GemmAllReduceDecodeOp

    n, m_max, ms = case.n, case.m_max, case.ms
    tag = f"N={n} m_max={m_max}"
    op = GemmAllReduceDecodeOp(gloo, n=n, k=2 * n, m_max=m_max)
    # Operands of the right dtypes and shapes for the op's checks; the stub ignores them.
    w = torch.zeros(n, 2 * n, dtype=torch.uint8, device=dev).view(FP8)
    w_scale = torch.full((n // 32, n // 16), 127, dtype=torch.uint8, device=dev)
    w_scale = w_scale.view(E8M0)
    a_scale = {
        m: torch.full((m, n // 16), 127, dtype=torch.uint8, device=dev).view(E8M0)
        for m in ms
    }
    g = torch.Generator(device=dev).manual_seed(n * 1000 + rank)
    sets = {m: [_terms(m, n, dev, g) for _ in range(SETS)] for m in ms}
    x_in = {m: torch.empty(m, n, dtype=torch.bfloat16, device=dev) for m in ms}

    def call(m, x=None):
        x = x_in[m] if x is None else x
        return tuple(t.clone() for t in op(x.view(FP8), w, a_scale[m], w_scale))

    def check(m, x, out):
        y, q, qs = out
        ar = op.plan(m).ar
        terms = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(terms, x)
        terms = torch.stack(terms)
        err = (y.double() - terms.float().sum(0).double()).abs()
        bound = wire_bound(terms, ar)
        stats["bound_use"] = max(stats["bound_use"], (err / bound).max().item())
        over = int((err > bound).sum())
        if over:
            fails.append(f"{tag} M={m}: {over} elements of y beyond the {ar} bound")
        bad, flips = mx_quant_mismatches(y, q, qs)
        stats["fp8_tie_flips"] += flips
        if bad:
            fails.append(
                f"{tag} M={m}: {bad} y_fp8 / y_scale bytes off aiter's formula"
            )
        ys = [torch.empty_like(y) for _ in range(world)]
        dist.all_gather(ys, y)
        if any(not torch.equal(_bits(t), _bits(ys[0])) for t in ys):
            fails.append(f"{tag} M={m}: the ranks' y differ")

    def check_edge(m, what):
        if m == case.edge and not _edge_units_hold_data(op, rank, world, dev):
            fails.append(f"{tag} M={m}: {what} re-armed units of its own round")

    # eager: each set once against the references, then calls alternating the sets
    eager = {}
    for m in ms:
        eager[m] = []
        for j in range(SETS):
            x_in[m].copy_(sets[m][j])
            eager[m].append(call(m))
            torch.cuda.synchronize()
            check(m, sets[m][j], eager[m][j])
            check_edge(m, f"eager call {j}")
        for i in range(3 * SETS):  # every Lamport buffer of the rotation with each set
            x_in[m].copy_(sets[m][i % SETS])
            if not _same(call(m), eager[m][i % SETS]):
                fails.append(f"{tag} M={m}: repeated call {i} differs from eager")
            check_edge(m, f"repeated call {i}")

    # the edge M back to back, no host sync, each call's y compared on the device
    if case.calls:
        m = case.edge
        args = [(s.view(FP8), w, a_scale[m], w_scale) for s in sets[m]]
        refs = [e[0].view(torch.int16) for e in eager[m]]
        differ = torch.zeros((), dtype=torch.int64, device=dev)
        for i in range(case.calls):
            y = op(*args[i % SETS])[0]
            differ += (y.view(torch.int16) != refs[i % SETS]).any()
        torch.cuda.synchronize()
        stats["back_to_back_calls"] += case.calls
        if int(differ):
            fails.append(f"{tag} M={m}: {int(differ)} of {case.calls} calls differ")

    # graph replay: one graph holding a call per M, the sets rotated between replays
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(ms[0])  # warm the capture stream
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outs = {m: call(m) for m in ms}
    torch.cuda.current_stream().wait_stream(stream)
    for rep in range(2 * SETS):
        for m in ms:
            x_in[m].copy_(sets[m][rep % SETS])
        graph.replay()
        torch.cuda.synchronize()
        for m in ms:
            if not _same(outs[m], eager[m][rep % SETS]):
                fails.append(f"{tag} M={m}: graph replay {rep} differs from eager")

    # garbage padding rows (any BF16 bits, NaN and Inf included): rows < v unchanged
    for m in ms:
        v = max(m - 5, 1)
        if v == m:
            continue
        x = sets[m][0].clone()
        x[v:] = torch.randint(
            -(2**15), 2**15, (m - v, n), dtype=torch.int16, device=dev, generator=g
        ).view(torch.bfloat16)
        got = call(m, x)
        if any(
            not torch.equal(_bits(a[:v]), _bits(e[:v]))
            for a, e in zip(got, eager[m][0])
        ):
            fails.append(f"{tag} M={m}: garbage padding rows reached valid rows")

    # counters across a 2^32 wrap
    op._debug_preset_counters(2**32 - 3)
    for i in range(6):
        for m in ms:
            x_in[m].copy_(sets[m][i % SETS])
            if not _same(call(m), eager[m][i % SETS]):
                fails.append(f"{tag} M={m}: call {i} after the counter preset differs")
    torch.cuda.synchronize()
    del graph

    # A strided operand is refused, not read in the wrong order: a transposed a_scale.
    m = max(ms)
    strided = (
        torch.full((n // 16, m), 127, dtype=torch.uint8, device=dev).view(E8M0).t()
    )
    try:
        op(x_in[m].view(FP8), w, strided, w_scale)
        fails.append(f"{tag}: a non-contiguous a_scale was accepted")
    except ValueError as e:
        if "non-contiguous" not in str(e):
            fails.append(f"{tag}: a non-contiguous a_scale was refused with {e}")

    # A launch reports its own error, not one an earlier call left on this thread: plant
    # one (hipSetDevice of a device that does not exist), then launch the quant at once.
    x = sets[m][0]
    q8 = torch.empty(x.shape, dtype=torch.uint8, device=dev)
    sc = torch.empty(x.shape[0], x.shape[1] // 32, dtype=torch.uint8, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    torch.cuda.synchronize()
    lib = op._lib  # its HIP runtime's symbols, through the library's own dependencies
    if lib.hipSetDevice(9999) == 0 or lib.hipPeekAtLastError() == 0:
        fails.append(f"{tag}: could not leave a HIP error behind")
    elif lib.arq_quant(
        x.data_ptr(), q8.data_ptr(), sc.data_ptr(), x.numel() // 8, stream
    ):
        fails.append(f"{tag}: the quant's launch reported an earlier call's error")
    lib.hipGetLastError()  # never leave it for torch's next launch check
    torch.cuda.synchronize()

    op.close()
    try:
        op(x_in[m].view(FP8), w, a_scale[m], w_scale)
        fails.append(f"{tag}: a call after close() was accepted")
    except RuntimeError as e:
        if "closed" not in str(e):
            fails.append(f"{tag}: a call after close() raised {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=480.0)
    args = ap.parse_args()
    faulthandler.dump_traceback_later(args.timeout, exit=True)

    import mori.ops.gemm_ar_decode.op as decode_op

    def gemm_stub(name, a_fp8, a_scale, w, w_scale, out):
        out.copy_(a_fp8.view(torch.bfloat16))

    decode_op._run_gemm = gemm_stub

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()

    fails = []
    stats = {"bound_use": 0.0, "fp8_tie_flips": 0, "back_to_back_calls": 0}
    for case in CASES:
        run_case(case, gloo, rank, world, dev, fails, stats)

    every = [None] * world
    dist.all_gather_object(every, (fails, stats))
    fails = [f"rank {r}: {f}" for r, (fs, _) in enumerate(every) for f in fs]
    if rank == 0:
        result = {
            "world": world,
            "cases": [c._asdict() for c in CASES],
            "bound_use_max": max(st["bound_use"] for _, st in every),
            "fp8_tie_flips": sum(st["fp8_tie_flips"] for _, st in every),
            "back_to_back_calls": every[0][1]["back_to_back_calls"],
            "fails": fails,
        }
        print("RESULT_JSON " + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
