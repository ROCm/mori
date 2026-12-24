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
"""Ranks for ``test_gemm_ar_op.py``: exercises ``GemmAllReduceOp`` itself.

Separate from ``bench_gemm_ar.py`` on purpose. That driver calls the low-level
builders, so every number it produces is silent about the public wrapper -- the
column-major A scale, the per-M control layout and the operand checks all live
between the two, and had no coverage at all until this existed.

Prints one ``RESULT_JSON`` line per case from rank 0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.cco import Communicator, UniqueId
from mori.cco.device.flydsl.signals import local_store_u32, signal_ptr
from mori.ops.gemm_ar import (
    GemmAllReduceOp,
    GemmReduceScatterOp,
    preshuffle_a_scale,
    preshuffle_b,
)
from mori.ops.gemm_ar.layout import MAX_WORLD
from mori.tensor_utils import from_gpu_ptr

SCALE_BK = 128
MXFP8_BK = 32

#: GPU-side stall for the slow-reader case: tens of milliseconds at gfx950's
#: clock, against a whole call of well under one at the test shape.
SLOW_PEER_CYCLES = 100_000_000


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _operands(rank: int, m: int, n: int, k: int, salt: int = 0):
    """fp8 operands with block scales, in the layouts the model produces.

    ``sa`` is built column-major, which is what
    ``aiter_per1x128_quant(transpose_scale=True)`` and sglang's
    ``materialize_bpreshuffle_fp8_scale`` return, and is the case the public op
    used to flatten in the wrong order.
    """
    g = torch.Generator(device="cuda").manual_seed(1234 + rank + 7919 * salt)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    kb = k // SCALE_BK
    sa = (
        torch.rand(m, kb, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    )
    sa = sa.t().contiguous().t()  # logical [M, kb], physically [kb, M]
    sb = (
        torch.rand(n // SCALE_BK, kb, generator=g, device="cuda", dtype=torch.float32)
        * 0.01
        + 0.01
    )
    return a, b, sa, sb


def _reference(world: int, m: int, n: int, k: int, salt: int = 0) -> torch.Tensor:
    """All-reduced fp32 reference, built from the same recipe on every rank."""
    acc = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    kb = k // SCALE_BK
    for r in range(world):
        a, b, sa, sb = _operands(r, m, n, k, salt)
        af, bf = a.float(), b.float()
        part = torch.zeros(m, n, device="cuda", dtype=torch.float32)
        for j in range(kb):
            sl = slice(j * SCALE_BK, (j + 1) * SCALE_BK)
            blk = af[:, sl] @ bf[:, sl].t()
            part += blk * sa[:, j : j + 1] * sb[:, j].repeat_interleave(SCALE_BK)[:n]
        acc += part
    return acc


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (
        torch.linalg.vector_norm(got.float() - ref) / torch.linalg.vector_norm(ref)
    ).item()


def _bf16_operands(rank: int, m: int, n: int, k: int, salt: int = 0):
    """BF16 A and the BF16 weight as the checkpoint keeps it, ``[N, K]``."""
    g = torch.Generator(device="cuda").manual_seed(4321 + rank + 7919 * salt)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.bfloat16)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.bfloat16)
    return a, b


def _bf16_reference(world: int, m: int, n: int, k: int, salt: int = 0):
    acc = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    for r in range(world):
        a, b = _bf16_operands(r, m, n, k, salt)
        acc += a.float() @ b.float().t()
    return acc


def _call(op, quant, rank, m, n, k, salt):
    """One call with this rank's operands for ``quant``, and the fp32 sum."""
    world = op.world_size
    if quant == "bf16":
        a, b = _bf16_operands(rank, m, n, k, salt)
        return op(a, b).clone(), _bf16_reference(world, m, n, k, salt)
    a, b, sa, sb = _operands(rank, m, n, k, salt=salt)
    return op(a, preshuffle_b(b), sa, sb).clone(), _reference(world, m, n, k, salt)


def _reduce_across_ranks(record: dict) -> dict:
    """Every rank's verdicts folded into one record for rank 0 to print.

    Errors take the worst rank and booleans the least favourable, except the
    ``*_vs_other_band`` errors, which must be large everywhere and so take the
    smallest. Integer counts go in per rank, as a list.
    """
    world = dist.get_world_size()
    gathered = [None] * world
    dist.all_gather_object(gathered, record)
    out = {}
    for key, value in record.items():
        values = [g[key] for g in gathered]
        if isinstance(value, bool):
            out[key] = all(values)
        elif isinstance(value, float):
            out[key] = min(values) if key.endswith("_vs_other_band") else max(values)
        elif isinstance(value, int):
            out[key] = values
        else:
            out[key] = value
    return out


def _emit(rank: int, **record) -> None:
    if rank == 0:
        print("RESULT_JSON " + json.dumps(record, sort_keys=True), flush=True)


def case_scale_order(op, rank, world, m, n, k):
    """The documented [M, K/128] column-major scale must give the fp8 floor.

    Passing the same tensor through reshape(-1) -- the old behaviour -- walks the
    logical rows and pairs each scale with the wrong K block.
    """
    a, b, sa, sb = _operands(rank, m, n, k)
    ref = _reference(world, m, n, k)
    bs = preshuffle_b(b)

    got = op(a, bs, sa, sb).clone()
    logical = _rel_l2(got, ref)

    # The two other accepted spellings must agree with it bitwise.
    flat = op(a, bs, sa.t().reshape(-1), sb).clone()
    physical = op(a, bs, sa.t(), sb).clone()

    _emit(
        rank,
        case="scale_order",
        rel_l2=logical,
        flat_matches=bool(torch.equal(got, flat)),
        physical_matches=bool(torch.equal(got, physical)),
    )


def _peer_c(peer: int, m: int, n: int, k: int) -> torch.Tensor:
    """Peer's *unreduced* GEMM output at this shape, in bf16.

    What the scatter pushes into my recv slot for that peer, so it is also what
    a stale copy of that push would leave behind.
    """
    a, b, sa, sb = _operands(peer, m, n, k)
    af, bf = a.float(), b.float()
    out = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    kb = k // SCALE_BK
    for j in range(kb):
        sl = slice(j * SCALE_BK, (j + 1) * SCALE_BK)
        out += (
            (af[:, sl] @ bf[:, sl].t())
            * sa[:, j : j + 1]
            * sb[:, j].repeat_interleave(SCALE_BK)[:n]
        )
    return out.to(torch.bfloat16)


def _row_report(got, ref, m):
    """Which rows are wrong, as a contiguous-block summary.

    A fixed wrong value hit intermittently means the race decides *whether* a
    region is read stale, not *what* is in it -- so the row map is what points
    at the region.
    """
    err = (got.float() - ref).abs().amax(dim=1)
    scale = ref.abs().amax(dim=1).clamp_min(1e-6)
    bad = (err / scale > 0.05).nonzero().flatten()
    if bad.numel() == 0:
        return {"bad_rows": 0}
    return {
        "bad_rows": int(bad.numel()),
        "m": m,
        "first_bad": int(bad[0]),
        "last_bad": int(bad[-1]),
        "contiguous": bool(bad.numel() == int(bad[-1]) - int(bad[0]) + 1),
    }


def case_alternating_m(op, rank, world, m_small, m_large, n, k):
    """Two M values through one instance, alternating, then repeated.

    The control region moves with counter_chunks unless it is sized for the
    capacity, and election counters that carry a residue between shapes elect
    on it. Either one hangs or corrupts the second call.
    """
    results = {}
    for label, m in (
        ("first_small", m_small),
        ("first_large", m_large),
        ("again_small", m_small),
        ("again_large", m_large),
    ):
        a, b, sa, sb = _operands(rank, m, n, k)
        got = op(a, preshuffle_b(b), sa, sb).clone()
        ref = _reference(world, m, n, k)
        results[label] = _rel_l2(got, ref)
        if results[label] > 0.01:
            rep = _row_report(got, ref, m)
            # Hypothesis: the bad range is exactly where the *previous* shape's
            # recv slot for peer 1 sat, and still holds that peer's scatter
            # payload from the previous call.
            if rep["bad_rows"] and m_small != m:
                stale = _peer_c(1, m_small, n, k)[: rep["bad_rows"]]
                seen = got[rep["first_bad"] : rep["last_bad"] + 1]
                rep["matches_previous_scatter"] = bool(torch.equal(seen, stale))
                rep["max_abs_diff_vs_stale"] = float(
                    (seen.float() - stale.float()).abs().max()
                )
            results[f"{label}_rows"] = rep
    _emit(
        rank,
        case=f"alternating_m_{m_small}_{m_large}",
        **results,
    )


def case_self_test(op, rank, world, n, k):
    """self_test must pass on a working stack, and its check must have teeth.

    The second half matters more than the first: a check that cannot fail is
    exactly what let a whole end-to-end campaign run against a mori whose SDMA
    puts were compiled out.
    """
    op.self_test()
    ok = True
    # Now break it the way a dead transport would: run `reduce -> gather` with no
    # scatter, which is what an inert put amounts to.
    #
    # The landing slots have to be zeroed first, and that is not a detail. This
    # op has already served several cases, so the slots still hold a previous
    # call's peer data -- reducing that produces a plausible sum and the check
    # passes, which is the same stale-read effect that made an inert transport
    # look correct in the first place. Without this the teeth test has none.
    from mori.tensor_utils import from_gpu_ptr

    cfg = op._make_cfg(op.m_max)
    from_gpu_ptr(op.mem.ptr + cfg.recv_off, (cfg.recv_bytes,), torch.uint8).zero_()
    plan = op._compiled(op.m_max)
    plan.input.fill_(float(rank + 1))
    plan.output.zero_()
    import flydsl.expr as _fx

    stream = _fx.Stream(torch.cuda.current_stream())
    for name in plan.parts["order"]:
        if name == "scatter":
            continue
        plan.parts[name](op.dev_comm.ptr, op.win.handle, stream=stream)
    torch.cuda.current_stream().synchronize()
    want = world * (world + 1) / 2
    detected = bool((plan.output.float() - want).abs().max().item() / want > 1e-2)
    _emit(
        rank,
        case="self_test",
        passes_on_working_stack=ok,
        detects_missing_scatter=detected,
    )


def _mxfp8_operands(rank: int, m: int, n: int, k: int, salt: int = 0):
    """ue8m0 operands, in the layouts DeepSeek-V4.1-Flash's loader produces.

    Exponent bytes rather than arbitrary floats because that is what ue8m0 is:
    every scale is exactly a power of two, which is why the scaled MFMA can take
    them as instruction operands and apply them losslessly.
    """
    g = torch.Generator(device="cuda").manual_seed(4321 + rank + 7919 * salt)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    ea = torch.randint(
        120, 123, (m, k // MXFP8_BK), generator=g, device="cuda", dtype=torch.int32
    )
    eb = torch.randint(
        120,
        123,
        (n // MXFP8_BK, k // MXFP8_BK),
        generator=g,
        device="cuda",
        dtype=torch.int32,
    )
    return a, b, ea, eb


def _mxfp8_reference(world: int, m: int, n: int, k: int) -> torch.Tensor:
    acc = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    for r in range(world):
        a, b, ea, eb = _mxfp8_operands(r, m, n, k)
        af, bf = a.float(), b.float()
        sav, sbv = torch.exp2(ea.float() - 127.0), torch.exp2(eb.float() - 127.0)
        for j in range(k // MXFP8_BK):
            sl = slice(j * MXFP8_BK, (j + 1) * MXFP8_BK)
            acc += (
                (af[:, sl] @ bf[:, sl].t())
                * sav[:, j : j + 1]
                * sbv[:, j].repeat_interleave(MXFP8_BK)[None, :n]
            )
    return acc


def case_mxfp8(comm, rank, world, m, n, k, quant="mxfp8"):
    """``quant="mxfp8"`` end to end: DeepSeek-V4.1-Flash's quantisation.

    Its own op rather than a case on the shared one: mxfp8 compiles at
    BLOCK_M=256 where blockscale needs 128, so the two cannot share a window --
    the padding granule and the counter slots both come from block_m.

    The A scale goes through ``preshuffle_a_scale`` and the B scale is the
    ``[N/32, K/32]`` exponent bytes K-block major, which is exactly what
    sglang's ``prepare_mxfp8_native_weight`` leaves on the layer.
    ``"mxfp8_raw"`` takes both as the quantiser's row-major bytes instead.
    """
    with GemmAllReduceOp(comm, n=n, k=k, m_max=m, quant=quant) as op:
        op.self_test()
        a, b, ea, eb = _mxfp8_operands(rank, m, n, k)
        if quant == "mxfp8_raw":
            sa, sb = ea.to(torch.uint8), eb.to(torch.uint8)
        else:
            sa, sb = preshuffle_a_scale(ea), eb.t().reshape(-1).contiguous()
        got = op(a, preshuffle_b(b), sa, sb).clone()
    _emit(
        rank,
        case=quant,
        rel_l2=_rel_l2(got, _mxfp8_reference(world, m, n, k)),
        m=m,
    )


def case_reduce_scatter(
    comm, rank, world, n, k, m_small, m_large, quant="blockscale", case=None
):
    """``GemmReduceScatterOp``: my row band of the sum, and nothing else.

    Its own op because the window is shared with nothing: the all-reduce's
    output region is written whole by the gather, this one only band by band,
    so reusing an all-reduce op's window would let a stale gathered band pass
    for a reduced one.

    Covers what the all-reduce cases cover for it -- the self-test and its
    teeth, two M values through one instance, fresh operands each call -- plus
    the two things only this op can get wrong: the returned shape, and that the
    band is *mine* (row ``rank*M/P``), which a wrong offset would still return
    at the right shape and at the fp8 floor for some other rank's rows.
    """
    import flydsl.expr as _fx
    from mori.tensor_utils import from_gpu_ptr

    out = {}
    with GemmReduceScatterOp(comm, n=n, k=k, m_max=m_large, quant=quant) as op:
        op.self_test()
        out["self_test_passes"] = True

        cfg = op._make_cfg(op.m_max)
        from_gpu_ptr(op.mem.ptr + cfg.recv_off, (cfg.recv_bytes,), torch.uint8).zero_()
        plan = op._compiled(op.m_max)
        plan.input.fill_(float(rank + 1))
        plan.output.zero_()
        stream = _fx.Stream(torch.cuda.current_stream())
        for name in plan.parts["rs_order"]:
            if name != "scatter":
                plan.parts[name](op.dev_comm.ptr, op.win.handle, stream=stream)
        torch.cuda.current_stream().synchronize()
        want = world * (world + 1) / 2
        out["detects_missing_scatter"] = bool(
            (plan.output.float() - want).abs().max().item() / want > 1e-2
        )

        for i, m in enumerate((m_small, m_large, m_small, m_large)):
            got, ref = _call(op, quant, rank, m, n, k, salt=i)
            band = m // world
            out[f"call{i}_m{m}_shape_ok"] = list(got.shape) == [band, n]
            out[f"call{i}_m{m}"] = _rel_l2(got, ref[rank * band : (rank + 1) * band])
            # Another rank's band, to show the check above can tell them apart.
            other = (rank + 1) % world
            out[f"call{i}_m{m}_vs_other_band"] = _rel_l2(
                got, ref[other * band : (other + 1) * band]
            )

        # A peer that is slow to *read*. The reduce reads recv slots the peers
        # fill, and the next call's epilogue pushes into the same slots, so a
        # rank that is still reducing when its peer starts the next call reads
        # the next call's bytes. Hold one rank between its drain and its reduce
        # -- a different one each call -- so the others are certainly ahead.
        # Without the trailing barrier in fused_rs_order this is the race;
        # with it the ahead ranks wait there.
        m = m_large
        plan = op._compiled(m)
        names = plan.parts["fused_rs_order"]
        out["slow_peer_order"] = list(names)
        # The plan cache is keyed by the row plan, not by M: a plan stored
        # under M is never read, and the hold below would silently not run.
        key = op._row_plan(m)
        assert op._cache[key] is plan, "the plan cache key changed under the test"
        holds = [0]

        def hold(*_, stream):
            holds[0] += 1
            torch.cuda._sleep(SLOW_PEER_CYCLES)

        def run_held(prefix, fast):
            held = list(fast)
            held.insert(names.index("reduce"), hold)
            for i in range(4):
                slow = i % world == rank
                op._cache[key] = plan._replace(tail=tuple(held) if slow else fast)
                got, ref = _call(op, quant, rank, m, n, k, salt=10 + i)
                band = m // world
                out[f"{prefix}{i}"] = _rel_l2(got, ref[rank * band : (rank + 1) * band])
            op._cache[key] = plan

        run_held("slow", plan.tail)
        # The rank held on call i is i % world; the test checks each rank's count.
        out["holds"] = holds[0]
        # Negative control, last because it leaves the instance's recv slots
        # in an unknown state: the same schedule without the trailing barrier
        # must corrupt a held rank's band, or the check above proves nothing.
        bar = names.index("rs_barrier")
        torch.cuda.synchronize()
        comm.barrier()
        run_held("unbarriered", plan.tail[:bar] + plan.tail[bar + 1 :])
        torch.cuda.synchronize()
        comm.barrier()
    _emit(rank, case=case or "reduce_scatter", **_reduce_across_ranks(out))


def case_bf16_all_reduce(comm, rank, world, n, k, m_small, m_large):
    """``quant="bf16"``: BF16 A, the checkpoint's row-major BF16 weight, no
    scales. Two M through one instance with fresh operands each call, the fp8
    gather over LSA, and the operand checks the BF16 path does instead of the
    fp8 ones."""
    out = {}
    with GemmAllReduceOp(comm, n=n, k=k, m_max=m_large, quant="bf16") as op:
        op.self_test()
        for i, m in enumerate((m_small, m_large, m_small)):
            got, ref = _call(op, "bf16", rank, m, n, k, salt=20 + i)
            out[f"call{i}_m{m}"] = _rel_l2(got, ref)
        a, b = _bf16_operands(rank, m_small, n, k)
        for name, args in (
            ("fp8_a", (a.to(torch.float8_e4m3fn), b)),
            ("with_scale", (a, b, torch.ones(m_small, device="cuda"), None)),
            ("wrong_n", (a, b[: n - 256])),
        ):
            try:
                op(*args)
                out[f"refuses_{name}"] = False
            except ValueError:
                out[f"refuses_{name}"] = True
    with GemmAllReduceOp(
        comm,
        n=n,
        k=k,
        m_max=m_large,
        quant="bf16",
        gather_dtype="fp8",
        gather_transport="lsa",
    ) as op:
        got, ref = _call(op, "bf16", rank, m_large, n, k, salt=30)
        out["fp8_gather"] = _rel_l2(got, ref)
    _emit(rank, case="bf16_all_reduce", **_reduce_across_ranks(out))


def case_close_is_idempotent(comm, rank, n, k, m_max):
    """close() releases, twice is a no-op, and a closed op refuses to run."""
    op = GemmAllReduceOp(comm, n=n, k=k, m_max=m_max)
    op.close()
    op.close()
    refused = False
    try:
        op(
            torch.zeros(m_max, k, device="cuda", dtype=torch.float8_e4m3fn),
            torch.zeros(n, k, device="cuda", dtype=torch.float8_e4m3fn),
            torch.zeros(m_max * (k // SCALE_BK), device="cuda", dtype=torch.float32),
            torch.zeros(
                (n // SCALE_BK) * (k // SCALE_BK), device="cuda", dtype=torch.float32
            ),
        )
    except RuntimeError:
        refused = True
    with GemmAllReduceOp(comm, n=n, k=k, m_max=m_max):
        pass  # context manager closes on exit
    _emit(rank, case="close", refused_after_close=refused)


def case_changing_data(op, rank, world, m, n, k, calls):
    """Same M, different operands each call.

    Every existing test and benchmark feeds identical operands on every
    iteration, so a phase that reads a peer's slice before it has landed returns
    the *previous* call's bytes -- which are bit-identical to the right answer.
    Changing the data between calls is what makes such a read visible.
    """
    out = {}
    for i in range(calls):
        a, b, sa, sb = _operands(rank, m, n, k, salt=i)
        got = op(a, preshuffle_b(b), sa, sb).clone()
        out[f"call{i}"] = _rel_l2(got, _reference(world, m, n, k, salt=i))
    _emit(rank, case="changing_data", **out)


#: counter_wrap's shapes (mxfp8, BLOCK_M 256, the default schedule), as row bands
#: per destination: 8 and 3 chunks, which pipe_groups=3 runs in 2 and 3 groups,
#: and 1 chunk, which the case keeps on the default sequence. M is the bands times
#: world_size * 256: 8192, 3072 and 1024 at 4 ranks, 16384, 6144 and 2048 at 8.
WRAP_BANDS = (8, 3, 1)


def _wrap_ms(world: int) -> tuple[int, ...]:
    return tuple(bands * world * 256 for bands in WRAP_BANDS)


WRAP_PIPE_GROUPS = 3
#: Rounds per pass; a round calls every M twice, eagerly and by graph replay.
WRAP_ROUNDS = 40
#: Rounds of the pass whose pipe kicks on every poll.
WRAP_KICK_ROUNDS = 10
#: How far below the wrap a pass starts. A round moves the flag by 8 (one push
#: kernel per pipelined call, two per default one) and the consumed totals by 10
#: (the groups), so both cross it in the first half of the pass.
WRAP_BELOW = 150


def _u32(value: int) -> int:
    return value & 0xFFFFFFFF


def _as_i32(value: int) -> int:
    """A u32 as the int32 a torch tensor holds."""
    value = _u32(value)
    return value - (1 << 32) if value >> 31 else value


def _capture(call) -> torch.cuda.CUDAGraph:
    """One call in a graph, after a warm call on a side stream (which runs)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    return graph


def _sdma_signal_slots(op) -> list:
    """This rank's u64 SDMA signal slots, one per source rank, on the queue the
    pipe's senders post to (``rank % sdma_queues``).

    They live in the device communicator's resource window, which only a kernel
    can ask for the address of. The kernel's annotations are strings in this
    file, and FlyDSL looks them up in the module's globals: ``Int64`` imported
    in here instead would make both parameters i32 and cut the pointers to
    their low 32 bits.
    """
    world, queue = op.world_size, op.rank % op.sdma_queues
    addrs = torch.zeros(2 * world, device="cuda", dtype=torch.int32)

    @flyc.kernel(known_block_size=[64, 1, 1])
    def signal_slots(dev_comm: Int64, dst: Int64):
        sdma = cco.DevComm(dev_comm).sdma()
        if fx.thread_idx.x == 0:
            for src in range_constexpr(world):
                addr = fx.Uint64(sdma.signal_slot(fx.Int32(src), fx.Int32(queue)))
                out = fx.Int64(dst) + fx.Int64(8 * src)
                local_store_u32(signal_ptr(out), fx.Uint32(addr))
                local_store_u32(signal_ptr(out + fx.Int64(4)), fx.Uint32(addr >> 32))

    @flyc.jit
    def run(dev_comm: Int64, dst: Int64, stream=fx.Stream(None)):
        signal_slots(dev_comm, dst).launch(
            grid=(1, 1, 1), block=[64, 1, 1], stream=stream
        )

    run(op.dev_comm.ptr, addrs.data_ptr())
    torch.cuda.synchronize()
    return [
        from_gpu_ptr(addr, (1,), torch.int64)
        for addr in addrs.view(torch.int64).tolist()
    ]


def _control(op, m: int) -> dict:
    """The op's control region as int32 views: the counters that run on from
    call to call, and the regions that every call must leave at zero (the tile
    counters, the submit locks, the gather's tickets and posted counts)."""
    cfg = op._make_cfg(m)
    world = op.world_size
    ctl = from_gpu_ptr(op.mem.ptr, (cfg.signal_bytes // 4,), torch.int32)

    def at(off, count):
        return ctl[off // 4 : off // 4 + count]

    return dict(
        flag=at(cfg.flag_off, 1),
        start=at(cfg.start_off, world),
        # Row 1 of the start array: the pipe's consumed signal totals.
        consumed=at(cfg.start_off + MAX_WORLD * 4, world),
        end=at(cfg.end_off, world),
        zero=dict(
            tile_counters=at(cfg.counter_region_off, cfg.counter_bytes // 4),
            locks=at(cfg.lock_off, cfg.lock_bytes // 4),
            gather_counters=at(
                cfg.gather_counter_region_off, cfg.gather_counter_bytes // 4
            ),
        ),
    )


def _preset(ctl, slots, rank, value, start=None) -> None:
    """Every running counter to ``value`` on every rank, between calls.

    The flag and the start and end rows as if the last barrier had used
    ``value``; the pipe's consumed totals and the signals they follow, which
    agree between calls, both to ``value``. ``start`` sets the start row apart,
    as a row left behind. The counters that go back to zero after every call
    are left there.
    """
    torch.cuda.synchronize()
    dist.barrier()
    for key in ("flag", "end"):
        ctl[key].fill_(_as_i32(value))
    ctl["start"].fill_(_as_i32(value if start is None else start))
    for src, slot in enumerate(slots):
        if src != rank:
            ctl["consumed"][src].fill_(_as_i32(value))
            slot.fill_(value)
    torch.cuda.synchronize()
    dist.barrier()


def _advance(expect, groups) -> None:
    """One call's effect on the running counters. The default sequence runs
    two push kernels, the drain on the start row and the gather on the end row;
    the pipe runs one, pipe_drain, which writes its flag to both rows, and every
    peer's consumed total and signal move by the call's groups."""
    expect["flag"] += 1
    expect["start"] = expect["flag"]
    if groups:
        expect["consumed"] += groups
    else:
        expect["flag"] += 1
    expect["end"] = expect["flag"]


def _check_counters(ctl, slots, rank, label, expect, fails) -> None:
    torch.cuda.synchronize()
    dist.barrier()  # every rank's last barrier has written my rows
    world = len(slots)
    flag = [_u32(v) for v in ctl["flag"].tolist()]
    if flag != [_u32(expect["flag"])]:
        fails.append(f"{label}: flag {flag}, expected {_u32(expect['flag'])}")
    for row in ("start", "end"):
        got = [_u32(v) for v in ctl[row].tolist()]
        if got != [_u32(expect[row])] * world:
            fails.append(f"{label}: {row} row {got}, expected {_u32(expect[row])}")
    for src, slot in enumerate(slots):
        if src == rank:
            continue
        consumed = _u32(ctl["consumed"][src].item())
        signal = slot.item()
        if consumed != _u32(expect["consumed"]) or signal != expect["consumed"]:
            fails.append(
                f"{label}: from rank {src} consumed {consumed} and signal {signal}, "
                f"expected {expect['consumed']}"
            )
    _check_zero(ctl, label, fails)


def _check_zero(ctl, label, fails) -> None:
    for name, region in ctl["zero"].items():
        left = torch.count_nonzero(region).item()
        if left:
            fails.append(f"{label}: {left} {name} not back at zero")


def case_counter_wrap(comm, rank, world, n, k):
    """The counters that run on from call to call, started just below 2^32 and
    then 2^31, with a few hundred calls across each wrap.

    Those are the push kernels' flag and barrier rows and the pipe's consumed
    totals with the signals the copy engine counts beside them; they are set
    between calls, as if the op had been running that long. Everything else
    goes back to zero after every call, which is checked, not set. One op runs
    the pipe at 2 and 3 groups and the default sequence at one chunk (held
    there whatever the op's rule for one chunk), eagerly and by graph replay,
    flipping A's sign before every call so a read of the previous call's data
    shows, and every output must equal, bit for bit, the one the fresh op
    returned for that sign. Then the start row alone is set 2^31 + 100 behind:
    one pipelined call must bring it up to its flag, and a default-sequence call
    after it must still come out right. A last pass rebuilds the pipe's reduce
    to kick its queues on every poll that finds nothing has moved, beside the
    GEMM's scatter and the gather posting to the same queues.
    """
    from mori.cco.device.flydsl.launch import PinnedLaunch
    from mori.ops.gemm_ar.kernels_sdma import build_sdma_phases

    fails, worst = [], 0.0
    wrap_ms = _wrap_ms(world)
    wrap_default_m = wrap_ms[-1]
    with GemmAllReduceOp(
        comm,
        n=n,
        k=k,
        m_max=max(wrap_ms),
        quant="mxfp8",
        pipe_groups=WRAP_PIPE_GROUPS,
    ) as op:
        groups_for = op._pipe_groups_for
        op._pipe_groups_for = lambda cfg, plan: (
            0 if plan.m_pad == wrap_default_m else groups_for(cfg, plan)
        )
        calls, flips, outs, fresh, groups = {}, {}, {}, {}, {}
        for m in wrap_ms:
            a, b, ea, eb = _mxfp8_operands(rank, m, n, k)
            bp = preshuffle_b(b)
            sa, sb = preshuffle_a_scale(ea), eb.t().reshape(-1).contiguous()

            def call(a=a, bp=bp, sa=sa, sb=sb):
                return op(a, bp, sa, sb)

            def flip(bits=a.view(torch.uint8)):
                bits.bitwise_xor_(0x80)

            calls[m], flips[m] = call, flip
            ref = _mxfp8_reference(world, m, n, k)
            outs[m] = call()
            fresh[m] = {1: outs[m].clone()}
            flip()
            fresh[m][-1] = call().clone()
            flip()
            worst = max(worst, _rel_l2(fresh[m][1], ref), _rel_l2(fresh[m][-1], -ref))
            groups[m] = op._pipe_groups_for(op._make_cfg(m), op._row_plan(m))
        graphs = {m: _capture(calls[m]) for m in wrap_ms}
        ctl, slots = _control(op, wrap_ms[0]), _sdma_signal_slots(op)
        _check_zero(ctl, "fresh op", fails)

        sign = dict.fromkeys(wrap_ms, 1)
        expect = {}

        def one(m, how, graphs=None) -> bool:
            """One call at M with A's sign flipped; True if the output is the
            fresh op's for that sign."""
            flips[m]()
            sign[m] = -sign[m]
            if how == "eager":
                calls[m]()
            else:
                graphs[m].replay()
            _advance(expect, groups[m])
            torch.cuda.synchronize()
            return torch.equal(outs[m], fresh[m][sign[m]])

        def run(label, rounds, graphs):
            bad = dict.fromkeys(wrap_ms, 0)
            for i in range(rounds):
                for m in wrap_ms:
                    for how in ("eager", "graph"):
                        if not one(m, how, graphs):
                            if not bad[m]:
                                fails.append(
                                    f"{label}: M={m} round {i} {how} differs from "
                                    "the fresh op's output"
                                )
                            bad[m] += 1
            for m, count in bad.items():
                if count > 1:
                    fails.append(f"{label}: M={m} {count} calls differ in all")

        for label, top in (("2^32", 1 << 32), ("2^31", 1 << 31)):
            value = top - WRAP_BELOW
            _preset(ctl, slots, rank, value)
            expect.update(flag=value, start=value, end=value, consumed=value)
            run(f"below {label}", WRAP_ROUNDS, graphs)
            _check_counters(ctl, slots, rank, f"below {label}", expect, fails)

        # The start row 2^31 + 100 behind the flag, where a long enough run of
        # pipelined calls would leave it if pipe_drain did not write it: the next
        # pipelined call must bring it up to its flag, so the default sequence's
        # drain after that waits as it should.
        value = (1 << 32) - WRAP_BELOW
        behind = value - (1 << 31) - 100
        _preset(ctl, slots, rank, value, start=behind)
        expect.update(flag=value, start=behind, end=value, consumed=value)
        label = "start row behind"
        for m in (wrap_ms[0], wrap_default_m):
            if not one(m, "eager"):
                fails.append(f"{label}: M={m} differs from the fresh op's output")
            _check_counters(ctl, slots, rank, f"{label}, after M={m}", expect, fails)

        for m in wrap_ms:
            if groups[m]:
                key = op._row_plan(m)
                plan = op._compiled(m)
                parts = build_sdma_phases(
                    op._make_cfg(m),
                    rank,
                    queues=op.sdma_queues,
                    pipe_groups=groups[m],
                    pipe_kick_ticks=0,
                )
                op._cache[key] = plan._replace(
                    parts=parts,
                    tail=tuple(PinnedLaunch(parts[p]) for p in parts[op._FUSED_ORDER]),
                )
        kick_graphs = {}
        for m in wrap_ms:
            kick_graphs[m] = _capture(calls[m])
            _advance(expect, groups[m])  # the warm call
        run("kick on every poll", WRAP_KICK_ROUNDS, kick_graphs)
        _check_counters(ctl, slots, rank, "kick on every poll", expect, fails)

    every = [None] * world
    dist.all_gather_object(every, (fails, worst))
    _emit(
        rank,
        case="counter_wrap",
        rel_l2=max(w for _, w in every),
        fails=[f"rank {r}: {f}" for r, (fs, _) in enumerate(every) for f in fs],
        groups={str(m): g for m, g in groups.items()},
    )


#: Every case this worker knows, and the operands each wants, so the whole file
#: can be served by one spawn.
#:
#: Six separate 2-rank launches is what it cost before, and the queues do not
#: recycle that fast: back-to-back 8-rank jobs fail in hsaKmtCreateQueueExt
#: (anvil.cpp:237), and the ones that fell over were as often the *neighbouring*
#: file's as this one's. One process, one communicator, every case.
ALL_CASES = [
    ("scale_order", {"m": 512}),
    ("alternating_m", {"m_small": 512, "m_large": 1024}),
    ("alternating_m", {"m_small": 2048, "m_large": 4096}),
    ("changing_data", {"m": 512, "calls": 5}),
    ("self_test", {"m": 1024}),
]


def run_all(comm, rank, world, n, k):
    """Every case in one process, sharing one communicator.

    m_max covers the largest M any case asks for, so one op serves them all --
    which is also closer to how a server uses it than a fresh op per shape.
    """
    m_max = max(max(kw.get("m", 0), kw.get("m_large", 0)) for _, kw in ALL_CASES)
    with GemmAllReduceOp(comm, n=n, k=k, m_max=m_max) as op:
        for case, kw in ALL_CASES:
            if case == "scale_order":
                case_scale_order(op, rank, world, kw["m"], n, k)
            elif case == "alternating_m":
                case_alternating_m(op, rank, world, kw["m_small"], kw["m_large"], n, k)
            elif case == "changing_data":
                case_changing_data(op, rank, world, kw["m"], n, k, kw["calls"])
            elif case == "self_test":
                case_self_test(op, rank, world, n, k)
    # Both of these need their own op, so they come after the shared one is
    # released: mxfp8 compiles at a different BLOCK_M, and close() is about the
    # lifecycle.
    case_mxfp8(comm, rank, world, world * 256, n, k)
    case_mxfp8(comm, rank, world, world * 256, n, k, quant="mxfp8_raw")
    case_reduce_scatter(comm, rank, world, n, k, 512, 1024)
    case_bf16_all_reduce(comm, rank, world, n, k, 512, 1024)
    case_reduce_scatter(
        comm, rank, world, n, k, 512, 1024, quant="bf16", case="bf16_reduce_scatter"
    )
    case_close_is_idempotent(comm, rank, n, k, 512)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("-n", type=int, default=1024)
    p.add_argument("-k", type=int, default=512)
    p.add_argument("-m", type=int, default=0)
    p.add_argument("--m-small", type=int, default=0)
    p.add_argument("--m-large", type=int, default=0)
    p.add_argument("--calls", type=int, default=4)
    args = p.parse_args()

    rank, world, uid = _setup()
    if args.case == "all":
        # The cases carry their own shapes; the command line has none.
        m_max = max(max(kw.get("m", 0), kw.get("m_large", 0)) for _, kw in ALL_CASES)
    elif args.case == "counter_wrap":
        m_max = max(_wrap_ms(world))
    else:
        m_max = max(args.m, args.m_large, args.m_small)
    vmm = 2 * GemmAllReduceOp.window_bytes_for(world, m_max=m_max, n=args.n) + (
        256 << 20
    )
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        if args.case == "all":
            run_all(comm, rank, world, args.n, args.k)
            return 0
        if args.case == "counter_wrap":
            case_counter_wrap(comm, rank, world, args.n, args.k)
            return 0
        if args.case == "close":
            case_close_is_idempotent(comm, rank, args.n, args.k, m_max)
            return 0
        with GemmAllReduceOp(comm, n=args.n, k=args.k, m_max=m_max) as op:
            if args.case == "scale_order":
                case_scale_order(op, rank, world, args.m, args.n, args.k)
            elif args.case == "self_test":
                case_self_test(op, rank, world, args.n, args.k)
            elif args.case == "changing_data":
                case_changing_data(op, rank, world, args.m, args.n, args.k, args.calls)
            elif args.case == "alternating_m":
                case_alternating_m(
                    op, rank, world, args.m_small, args.m_large, args.n, args.k
                )
            else:
                raise SystemExit(f"unknown case {args.case}")
    dist.barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
