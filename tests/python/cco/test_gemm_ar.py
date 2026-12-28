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
"""Numerics for ``mori.ops.gemm_ar``: the GEMM, the epilogue, and the layout math.

Three layers, cheapest first. The counter-region tests are pure arithmetic and
need no GPU. ``test_blockscale_*`` and ``test_swap_ab_*`` run the GEMM on one
GPU against an fp32 reference, with no cco at all -- they are what catches the
kernel drifting. The ``_run_bench`` tests spawn ranks and check the modes agree.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from mori.ops.gemm_ar import (
    layout,
    preshuffle_a_scale,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH = REPO_ROOT / "benchmark" / "cco" / "flydsl" / "gemm_ar" / "bench_gemm_ar.py"


# --------------------------------------------------------------------------
# counter-region layout (no GPU)
# --------------------------------------------------------------------------


def test_counter_region_sizes_with_chunks_and_never_overlaps_payload():
    a = layout.ArConfig(world_size=8, m=4096, n=7168, counter_chunks=1)
    b = layout.ArConfig(world_size=8, m=4096, n=7168, counter_chunks=4)
    a.validate()
    b.validate()
    # own region, past the last _flag slot
    assert a.counter_off >= a.flag_off + a.max_blocks * 4
    assert a.counter_off % layout.SIGNAL_ALIGN == 0
    # grows with chunks, and the payload is pushed out to match
    assert b.counter_bytes >= a.counter_bytes
    assert b.input_off >= a.input_off
    assert a.counter_off + a.counter_bytes <= a.input_off
    assert b.counter_off + b.counter_bytes <= b.input_off


def test_counter_slot_is_dest_major():
    c = layout.ArConfig(world_size=8, m=4096, n=7168, counter_chunks=2)
    assert c.counter_slot(0, 0) == 0
    assert c.counter_slot(0, 1) == 1
    assert c.counter_slot(1, 0) == 2
    assert c.counter_slot(7, 1) == 15
    with pytest.raises(IndexError):
        c.counter_slot(8, 0)
    with pytest.raises(IndexError):
        c.counter_slot(0, 2)


def test_validate_rejects_zero_chunks():
    with pytest.raises(ValueError, match="counter_chunks"):
        layout.ArConfig(world_size=8, m=4096, n=7168, counter_chunks=0).validate()


def test_pipe_groups_needs_the_puts_and_its_band_counters():
    """The pipelined reduce waits on the signal each group's last put carries, and
    keeps its tickets and posted counts in the gather's band counters: 4 + world
    size of them. Without the puts it would wait for good; with fewer bands the
    counters would run into the next shape's. Both builders refuse before
    compiling anything, at 4 ranks below the default 8 and at 8 ranks below 12,
    which is more than the default."""
    from mori.ops.gemm_ar.kernels_fused import compile_fused_gemm_scatter
    from mori.ops.gemm_ar.kernels_sdma import build_sdma_phases

    cfg = layout.ArConfig(world_size=4, m=4096, n=5120, counter_chunks=4)
    with pytest.raises(ValueError, match="pipe_groups needs emit_put"):
        compile_fused_gemm_scatter(
            cfg, 0, K=2048, BLOCK_M=256, BLOCK_N=256, emit_put=False, pipe_groups=2
        )
    narrow = layout.ArConfig(
        world_size=4, m=4096, n=5120, counter_chunks=4, gather_bands=2, recv_slots=4
    )
    with pytest.raises(ValueError, match="gather_bands must be >= 8"):
        build_sdma_phases(narrow, 0, queues=1, pipe_groups=2)
    assert layout.gather_bands_for(2, 4) == layout.GATHER_BANDS == 8
    assert layout.gather_bands_for(0, 8) == 8
    assert layout.gather_bands_for(2, 8) == layout.pipe_counter_slots(8) == 12
    default8 = layout.ArConfig(
        world_size=8, m=8192, n=7168, counter_chunks=8, recv_slots=8
    )
    with pytest.raises(ValueError, match="gather_bands must be >= 12 at world_size 8"):
        build_sdma_phases(default8, 0, queues=1, pipe_groups=2)
    with pytest.raises(ValueError, match="gather_bands must be >= 12 at world_size 8"):
        compile_fused_gemm_scatter(
            default8,
            0,
            K=2048,
            BLOCK_M=128,
            BLOCK_N=256,
            quant="blockscale",
            swap_ab=True,
            pipe_groups=2,
        )


def test_bf16_wire_layout_is_unchanged_by_the_fp8_option():
    """Adding the fp8 wire must not move a single bf16 offset.

    The bf16 path is what ships today and what every recorded measurement is
    on, so the fp8 regions have to be additive. On bf16 ``gout`` aliases
    ``output`` and every scale region is zero-sized.
    """
    c = layout.ArConfig(world_size=8, m=16384, n=7168, recv_slots=8, counter_chunks=8)
    c.validate()
    assert c.scatter_dtype == "bf16" and c.gather_dtype == "bf16"
    # The point of pinning this is to catch layout drift nobody meant, so it
    # moves only with a stated reason. 734009088 was the size the running
    # server logged before the fp8 regions existed; +128 is the gather band
    # counters, one SIGNAL_ALIGN region added when the reduce learned to fire
    # the gather's puts itself.
    assert c.window_bytes == 734009088 + 128
    assert c.gout_off == c.output_off
    assert c.gout_bytes == 0
    assert c.scatter_scale_bytes == 0
    assert c.gather_scale_bytes == 0
    assert c.recv_scale_bytes == 0
    assert c.scatter_slice_bytes == c.slice_bytes
    assert c.gather_slice_bytes == c.slice_bytes


def test_fp8_wire_halves_the_payload_and_every_region_is_disjoint():
    c = layout.ar_config(
        world_size=8,
        m=16384,
        n=7168,
        recv_slots=8,
        counter_chunks=8,
        comm_dtype="fp8",
    )
    c.validate()
    assert c.scatter_slice_bytes * 2 == c.slice_bytes
    assert c.gather_slice_bytes * 2 == c.slice_bytes
    assert c.scatter_nbytes * 2 == c.nbytes
    # output stays bf16: it is the consumer's tensor, not a wire format.
    assert c.nbytes == c.m * c.n * 2

    regions = [
        ("input", c.input_off, c.scatter_nbytes),
        ("input_scale", c.input_scale_off, c.scatter_scale_bytes),
        ("output", c.output_off, c.nbytes),
        ("gout", c.gout_off, c.gout_bytes),
        ("gout_scale", c.gout_scale_off, c.gather_scale_bytes),
        ("tmp", c.tmp_off, c.tmp_bytes),
        ("recv", c.recv_off, c.recv_bytes),
        ("recv_scale", c.recv_scale_off, c.recv_scale_bytes),
    ]
    regions.sort(key=lambda r: r[1])
    for (an, ao, asz), (bn, bo, _) in zip(regions, regions[1:]):
        assert ao + asz <= bo, f"{an} [{ao}, {ao + asz}) overruns {bn} at {bo}"
    last_n, last_o, last_sz = regions[-1]
    assert last_o + last_sz <= c.window_bytes, f"{last_n} past the window"


def test_fp8_scale_slots_are_peer_major_and_stay_inside_their_region():
    c = layout.ar_config(
        world_size=8,
        m=16384,
        n=7168,
        recv_slots=8,
        counter_chunks=8,
        comm_dtype="fp8",
    )
    per_peer = c.scatter_scale_slice_bytes
    assert per_peer == c.slice_rows * c.scatter_tiles_per_row * 4
    for peer in range(8):
        off = c.recv_scale_slot_off(peer)
        assert off == c.recv_scale_off + peer * per_peer
        assert off + per_peer <= c.recv_scale_off + c.recv_scale_bytes
    # the gather leg is one scale per row, so a slice's scales are slice_rows
    assert c.gather_scale_slice_bytes == c.slice_rows * 4
    for peer in range(8):
        off = c.gout_scale_slice_off(peer)
        assert (
            off + c.gather_scale_slice_bytes <= c.gout_scale_off + c.gather_scale_bytes
        )


def test_the_two_wire_legs_are_independent():
    """Each leg sizes only its own regions.

    They are separate because the gather leg is where nearly all the time is and
    where fp8 costs one rounding, while the scatter leg is already hidden behind
    the GEMM and its fp8 error compounds across ranks -- so being able to take
    one without the other is the point, not a convenience.
    """
    gather_only = layout.ArConfig(
        world_size=8, m=4096, n=7168, recv_slots=8, gather_dtype="fp8"
    )
    gather_only.validate()
    assert gather_only.scatter_slice_bytes == gather_only.slice_bytes  # untouched
    assert gather_only.gather_slice_bytes * 2 == gather_only.slice_bytes
    assert gather_only.scatter_scale_bytes == 0
    assert gather_only.gather_scale_bytes > 0

    scatter_only = layout.ArConfig(
        world_size=8, m=4096, n=7168, recv_slots=8, scatter_dtype="fp8"
    )
    scatter_only.validate()
    assert scatter_only.scatter_slice_bytes * 2 == scatter_only.slice_bytes
    assert scatter_only.gather_slice_bytes == scatter_only.slice_bytes
    assert scatter_only.gather_scale_bytes == 0
    assert scatter_only.gout_off == scatter_only.output_off  # nothing to stage


def test_scatter_scale_granularity_is_finer_than_per_row():
    """The substitution that makes the scatter leg implementable at all.

    A GEMM block owns BLOCK_M x BLOCK_N of C, so with N=7168 and BLOCK_N=256 a
    row spans 28 blocks and a per-row amax is not available in the epilogue.
    Per-(row, N-tile) is what a block can compute, and it is 28 scales per row
    rather than 1 -- finer, so it cannot be less accurate than what was asked
    for.
    """
    c = layout.ar_config(
        world_size=8,
        m=16384,
        n=7168,
        recv_slots=8,
        counter_chunks=8,
        comm_dtype="fp8",
    )
    assert c.scatter_tiles_per_row == 28
    assert c.scatter_scale_bytes >= c.gather_scale_bytes * 28
    # and it is cheap: scales are a few percent of the payload they describe
    assert c.scatter_scale_bytes < c.scatter_nbytes * 0.02


# --------------------------------------------------------------------------
# the anti-rot guard: the pinned copy still computes what the pipeline does
# --------------------------------------------------------------------------


@pytest.mark.single_gpu
@pytest.mark.parametrize("m,n,k", [(512, 512, 256), (1024, 768, 512)])
def test_ptpc_matches_an_fp32_reference(m, n, k):
    """The per-token/per-channel path, against fp32 done in torch.

    ``ptpc`` is the vendored 8-wave pipeline's native quantisation and the form
    every earlier measurement is on, so it needs a guard of its own even though
    the model runs ``blockscale``. Single GPU, no cco: this is what catches the
    copied pipeline in ``kernels_fused.py`` drifting from
    ``_gemm_a8w8_8wave.py``.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter, preshuffle_b

    g = torch.Generator(device="cuda").manual_seed(7)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    sa = torch.rand(m, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    sb = torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    b_shuf = preshuffle_b(b)

    ref = (a.float() @ b.float().T) * sa[:, None] * sb[None, :]

    # world_size=1 is not a legal ArConfig, and it does not need to be: with
    # fuse=False nothing in the epilogue reads the window, so any valid cfg of
    # the right (m, n) picks the same tile shape.
    cfg = layout.ArConfig(world_size=2, m=m, n=n)
    gemm = compile_fused_gemm_scatter(
        cfg, 0, K=k, BLOCK_M=256, BLOCK_N=256, b_preshuffled=True, fuse=False
    )
    got = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
    gemm(
        a.contiguous().view(torch.int8).view(-1),
        b_shuf.contiguous().view(torch.int8).view(-1),
        got.view(-1),
        sa,
        sb,
        m,
        n,
        0,  # dev_comm: unused when fuse=False
        0,  # win: ditto
        stream=fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()

    rel = ((got.float() - ref).norm() / ref.norm()).item()
    assert rel < 3e-3, (
        f"ptpc relL2 {rel:.3e} against the fp32 reference; the pinned copy in "
        f"kernels_fused.py may have drifted from _gemm_a8w8_8wave.py"
    )


@pytest.mark.single_gpu
@pytest.mark.parametrize("m,n,k", [(4096, 7168, 256), (16384, 7168, 512)])
def test_ptpc_tail_reads_complete_lds(m, n, k):
    """The peeled tail must not read LDS its producing loads have not finished.

    The last two K steps are peeled out of the main loop, and they pre-read the
    final step's B0 and A0 tiles. If nothing drains those tiles' global->LDS
    loads first, the reads can take stale LDS: a few wrong rows, no NaN, and
    only on some launches. K=256 is the shape where the main loop runs zero
    times, so no wait inside the loop can cover it; [16384, 7168] K=512 is the
    shape that corrupted under the loop's original wait count.

    Checked element-wise rather than by relL2: the corruption can sit close
    enough to the fp8 floor that a norm-based gate passes it. The output is
    NaN-poisoned before each launch so a skipped store cannot hide behind the
    previous run's values.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter, preshuffle_b

    g = torch.Generator(device="cuda").manual_seed(0)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    sa = torch.rand(m, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    sb = torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    b_shuf = preshuffle_b(b)
    ref = (
        ((a.float() @ b.float().T) * sa[:, None] * sb[None, :])
        .to(torch.bfloat16)
        .float()
    )
    floor = 0.01 * ref.square().mean().sqrt()

    cfg = layout.ArConfig(world_size=2, m=m, n=n)
    gemm = compile_fused_gemm_scatter(
        cfg, 0, K=k, BLOCK_M=256, BLOCK_N=256, b_preshuffled=True, fuse=False
    )
    a_flat = a.contiguous().view(torch.int8).view(-1)
    b_flat = b_shuf.contiguous().view(torch.int8).view(-1)
    got = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    stream = fx.Stream(torch.cuda.current_stream())

    # Whether the race fires depends on how the waves interleave, so one clean
    # launch proves nothing.
    reps = 12
    bad_runs = 0
    worst = 0
    for _ in range(reps):
        got.fill_(float("nan"))
        gemm(a_flat, b_flat, got.view(-1), sa, sb, m, n, 0, 0, stream=stream)
        torch.cuda.synchronize()
        diff = (got.float() - ref).abs()
        bad = int((diff > 0.05 * ref.abs().clamp(min=floor)).sum())
        bad += int((~torch.isfinite(got.float())).sum())
        bad_runs += bad > 0
        worst = max(worst, bad)
    assert bad_runs == 0, (
        f"{bad_runs}/{reps} launches had elements off by >5% (worst {worst}); "
        f"the peeled tail is reading LDS before its producers finish"
    )


@pytest.mark.single_gpu
@pytest.mark.parametrize("m,n,k", [(1024, 512, 512), (2048, 7168, 2048)])
def test_blockscale_lands_at_the_fp8_floor(m, n, k):
    """``quant="blockscale"`` -- the model's quantisation -- against fp32.

    The model's ROCm path quantises A 1x128 and B 128x128 with **fp32** scales,
    so this is the operating point the fused-vs-split numbers are drawn at. Not
    a bitwise check against anything: the reference accumulates in a different
    order, so the gate is the fp8 floor.

    The scale layouts are the ones the model's own blockscale GEMM consumes --
    ``sa`` logically ``[M, K/128]`` but **column-major** (sglang's
    ``materialize_bpreshuffle_fp8_scale`` is ``t().contiguous().t()``), ``sb``
    ``[N/128, K/128]`` row-major. Sweeping the four combinations, only this one
    lands at the floor; the others give 0.17-0.32.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter, preshuffle_b

    BK = 128
    g = torch.Generator(device="cuda").manual_seed(11)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    sa = (
        torch.rand(m, k // BK, generator=g, device="cuda", dtype=torch.float32) * 0.01
        + 0.01
    )
    sb = (
        torch.rand(n // BK, k // BK, generator=g, device="cuda", dtype=torch.float32)
        * 0.01
        + 0.01
    )
    sa = sa.t().contiguous().t()
    b_shuf = preshuffle_b(b)

    af, bf = a.float(), b.float()
    ref = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    for i in range(k // BK):
        ks = slice(i * BK, (i + 1) * BK)
        ref += (
            (af[:, ks] @ bf[:, ks].T)
            * sa[:, i][:, None]
            * sb[:, i].repeat_interleave(BK)[None, :]
        )
    rn = ref.norm()

    cfg = layout.ArConfig(world_size=2, m=m, n=n)
    gemm = compile_fused_gemm_scatter(
        cfg,
        0,
        K=k,
        BLOCK_M=128,
        BLOCK_N=256,
        b_preshuffled=True,
        fuse=False,
        swap_ab=True,
        permlane=True,
        lane_transpose=True,
        quant="blockscale",
    )
    ours = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
    gemm(
        a.contiguous().view(torch.int8).view(-1),
        b_shuf.contiguous().view(torch.int8).view(-1),
        ours.view(-1),
        sa.t().reshape(-1).contiguous(),
        sb.reshape(-1).contiguous(),
        m,
        n,
        0,
        0,
        stream=fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()

    rel = ((ours.float() - ref).norm() / rn).item()
    assert rel < 3e-3, f"blockscale relL2 {rel:.3e} against the fp32 reference"


@pytest.mark.single_gpu
@pytest.mark.parametrize("scale_prefetch", [None, True])
@pytest.mark.parametrize("quant", ["mxfp8", "mxfp8_raw"])
@pytest.mark.parametrize(
    "m,n,k",
    # K=256, 640 and 1280 put the raw path's last scale chunk at 2, 1 and 2 of
    # its 4 K steps: one chunk only, then the prologue's two, then one refilled
    # in the loop. K=256 has no main-loop step for the prefetch, only the peeled
    # ones; K=8192 is past SCALE_PREFETCH_MIN_K, so the default turns it on.
    [
        (1024, 512, 256),
        (1024, 512, 512),
        (1024, 512, 640),
        (2048, 5120, 1280),
        (2048, 5120, 2048),
        pytest.param(512, 512, 8192, marks=pytest.mark.ci_full),
    ],
)
def test_mxfp8_lands_at_the_fp8_floor(m, n, k, quant, scale_prefetch):
    """``quant="mxfp8"`` -- DeepSeek-V4.1-Flash's quantisation -- against fp32.

    32-wide ue8m0 on both sides, which is the scaled MFMA's own operand format:
    the four scales of a K=128 step are gathered *across lanes* (lane ``16*s+r``
    supplies block ``s`` of row ``r``) and applied in hardware, so unlike
    ``blockscale`` there is no promote arithmetic in the mainloop at all.

    The scales must be exact powers of two -- ue8m0 is an exponent with no
    mantissa -- so the only error here is the fp8 rounding of the operands,
    same floor as the other two quantisations. A wrong lane mapping does not
    land near the floor: it misses by the ratio of two random powers of two.

    ``n=5120, k=2048`` is ``wo_b`` per rank at TP4 on V4.1-Flash. ``k=256``
    runs no main-loop step at all, only the two peeled ones; ``k=8192`` is above
    the K where ``scale_prefetch`` turns on by default, and ``True`` forces it
    everywhere.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter, preshuffle_b

    BK = 32
    g = torch.Generator(device="cuda").manual_seed(11)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    # ue8m0 exponent bytes around 2**-7; the kernel reads them as int32 at
    # op_sel 0, so the byte sits in the low 8 bits.
    ea = torch.randint(
        120, 123, (m, k // BK), generator=g, device="cuda", dtype=torch.int32
    )
    eb = torch.randint(
        120, 123, (n // BK, k // BK), generator=g, device="cuda", dtype=torch.int32
    )
    sa, sb = torch.exp2(ea.float() - 127.0), torch.exp2(eb.float() - 127.0)
    b_shuf = preshuffle_b(b)

    af, bf = a.float(), b.float()
    ref = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    for i in range(k // BK):
        ks = slice(i * BK, (i + 1) * BK)
        ref += (
            (af[:, ks] @ bf[:, ks].T)
            * sa[:, i][:, None]
            * sb[:, i].repeat_interleave(BK)[None, :]
        )
    rn = ref.norm()

    cfg = layout.ArConfig(world_size=2, m=m, n=n)
    if quant == "mxfp8_raw" and scale_prefetch:
        # Its scales come from LDS slots refilled every four steps, so a read
        # one step ahead could cross into a chunk not yet staged.
        with pytest.raises(ValueError, match="mxfp8_raw"):
            compile_fused_gemm_scatter(
                cfg,
                0,
                K=k,
                BLOCK_M=256,
                BLOCK_N=256,
                b_preshuffled=True,
                fuse=False,
                swap_ab=True,
                permlane=True,
                lane_transpose=True,
                quant=quant,
                scale_prefetch=scale_prefetch,
            )
        return
    gemm = compile_fused_gemm_scatter(
        cfg,
        0,
        K=k,
        BLOCK_M=256,
        BLOCK_N=256,
        b_preshuffled=True,
        fuse=False,
        swap_ab=True,
        permlane=True,
        lane_transpose=True,
        quant=quant,
        scale_prefetch=scale_prefetch,
    )
    if quant == "mxfp8_raw":
        # The quantiser's own row-major bytes, staged through LDS.
        sa, sb = ea.to(torch.uint8).reshape(-1), eb.to(torch.uint8).reshape(-1)
    else:
        # A goes through preshuffle_a_scale (K-block major, four M tiles to a
        # dword); B stays K-block major [K/32, N/32] int32.
        sa, sb = preshuffle_a_scale(ea), eb.t().reshape(-1).contiguous()
    ours = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
    gemm(
        a.contiguous().view(torch.int8).view(-1),
        b_shuf.contiguous().view(torch.int8).view(-1),
        ours.view(-1),
        sa,
        sb,
        m,
        n,
        0,
        0,
        stream=fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()

    rel = ((ours.float() - ref).norm() / rn).item()
    assert rel < 3e-3, f"{quant} relL2 {rel:.3e} against the fp32 reference"


@pytest.mark.single_gpu
@pytest.mark.parametrize("block_n", [128, 256])
@pytest.mark.parametrize(
    "m,n,k",
    [(1024, 5120, 4096), pytest.param(512, 1024, 8192, marks=pytest.mark.ci_full)],
)
def test_scale_prefetch_is_bitwise_identical_on_both_tiles(m, n, k, block_n):
    """Prefetch on by default against forced off, on both N tiles.

    Only the order of the scale loads changes, so the output may not change by
    a bit; the floor check in ``test_mxfp8_lands_at_the_fp8_floor`` could not
    see a stale A1 half that happened to be close. ``block_n=128`` is
    ``Mxfp8GemmOp``'s narrow tile (no permlane), where the end-of-step wait
    did not cover ``a_next1``'s second load once the prefetch moved the scale
    loads -- and the wait for them -- ahead of it. Both K are past
    ``SCALE_PREFETCH_MIN_K``, so ``None`` means on.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter, preshuffle_b

    g = torch.Generator(device="cuda").manual_seed(13)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    ea = torch.randint(
        120, 123, (m, k // 32), generator=g, device="cuda", dtype=torch.int32
    )
    eb = torch.randint(
        120, 123, (n // 32, k // 32), generator=g, device="cuda", dtype=torch.int32
    )
    sa, sb = preshuffle_a_scale(ea), eb.t().reshape(-1).contiguous()
    b_shuf = preshuffle_b(b).contiguous().view(torch.int8).view(-1)
    cfg = layout.ArConfig(world_size=2, m=m, n=n)
    wide = block_n == 256
    outs = {}
    for prefetch in (None, False):
        gemm = compile_fused_gemm_scatter(
            cfg,
            0,
            K=k,
            BLOCK_M=256,
            BLOCK_N=block_n,
            b_preshuffled=True,
            fuse=False,
            swap_ab=True,
            permlane=wide,
            lane_transpose=wide,
            quant="mxfp8",
            scale_prefetch=prefetch,
        )
        out = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
        # A few calls each: an ordering hole shows up as a call that differs.
        for _ in range(4):
            gemm(
                a.contiguous().view(torch.int8).view(-1),
                b_shuf,
                out.view(-1),
                sa,
                sb,
                m,
                n,
                0,
                0,
                stream=fx.Stream(torch.cuda.current_stream()),
            )
            torch.cuda.synchronize()
            outs.setdefault(prefetch, []).append(out.clone())
    ref = outs[False][0]
    for prefetch, runs in outs.items():
        for i, got in enumerate(runs):
            assert torch.equal(got, ref), (prefetch, i)


@pytest.mark.single_gpu
@pytest.mark.parametrize("k", [4096, pytest.param(8192, marks=pytest.mark.ci_full)])
def test_fused_kernel_compiles_with_the_default_scale_prefetch(k, monkeypatch):
    """The fused all-reduce kernel at K past ``SCALE_PREFETCH_MIN_K``, built
    the way ``GemmAllReduceOp`` builds it, so the prefetch is on by default.

    Compile only (FlyDSL's ``COMPILE_ONLY``): the main loop is the one the
    bitwise test above runs with ``fuse=False``, and what ``fuse=True`` adds
    is the epilogue's puts, which need a communicator to execute but not to
    compile. Off is compiled alongside as the control.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter

    monkeypatch.setenv("COMPILE_ONLY", "1")
    m, n = 512, 1024
    cfg = layout.ArConfig(world_size=2, m=m, n=n)
    a = torch.zeros(m * k, device="cuda", dtype=torch.int8)
    b = torch.zeros(n * k, device="cuda", dtype=torch.int8)
    c = torch.zeros(m * n, device="cuda", dtype=torch.bfloat16)
    sa = torch.zeros(m * k // 128, device="cuda", dtype=torch.int32)
    sb = torch.zeros(n * k // 32, device="cuda", dtype=torch.int32)
    for prefetch in (None, False):
        gemm = compile_fused_gemm_scatter(
            cfg,
            0,
            K=k,
            BLOCK_M=256,
            BLOCK_N=256,
            b_preshuffled=True,
            fuse=True,
            transport="sdma",
            quant="mxfp8",
            swap_ab=True,
            permlane=True,
            lane_transpose=True,
            scale_prefetch=prefetch,
        )
        gemm(a, b, c, sa, sb, m, n, 0, 0, stream=fx.Stream(torch.cuda.current_stream()))


@pytest.mark.parametrize("quant", ["ptpc", "blockscale"])
def test_scale_prefetch_refuses_a_quant_without_mxfp8_scales(quant):
    """An explicit ``scale_prefetch=True`` used to be dropped for these."""
    pytest.importorskip("flydsl")
    from mori.ops.gemm_ar import compile_fused_gemm_scatter

    with pytest.raises(ValueError, match="scale_prefetch"):
        compile_fused_gemm_scatter(
            layout.ArConfig(world_size=2, m=512, n=512),
            0,
            K=4096,
            BLOCK_M=256,
            BLOCK_N=256,
            b_preshuffled=True,
            fuse=False,
            swap_ab=True,
            permlane=True,
            lane_transpose=True,
            quant=quant,
            scale_prefetch=True,
        )


@pytest.mark.single_gpu
@pytest.mark.parametrize("m,n,k", [(512, 512, 256), (4096, 7168, 1024)])
def test_swap_ab_is_bitwise_identical(m, n, k):
    """Exchanging the MFMA operands must not change a single bit.

    ``fx.gemm(atom, c, b, a, c)`` computes ``(A B)^T`` in the accumulator's own
    layout: same products, same fp32 accumulation order along k, only the
    register-to-(row, col) mapping differs. Adding ``permlane`` only moves whole
    16-lane rows between registers. So both are exactly reproducible, and
    anything less than bit-equality means an index or a lane mapping drifted,
    not that the arithmetic changed.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    pytest.importorskip("flydsl")
    import flydsl.expr as fx
    from mori.ops.gemm_ar import compile_fused_gemm_scatter, preshuffle_b

    g = torch.Generator(device="cuda").manual_seed(7)
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    sa = torch.rand(m, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    sb = torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    b_shuf = preshuffle_b(b)

    cfg = layout.ArConfig(world_size=2, m=m, n=n)

    # The reference is the same kernel with the operands unswapped, which is the
    # property under test: swapping must be a pure register relabelling.
    ref_gemm = compile_fused_gemm_scatter(
        cfg,
        0,
        K=k,
        BLOCK_M=256,
        BLOCK_N=256,
        b_preshuffled=True,
        fuse=False,
        swap_ab=False,
    )
    ref = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
    ref_gemm(
        a.contiguous().view(torch.int8).view(-1),
        b_shuf.contiguous().view(torch.int8).view(-1),
        ref.view(-1),
        sa,
        sb,
        m,
        n,
        0,
        0,
        stream=fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()

    for extra in (
        {},
        {"permlane": True},
        {"permlane": True, "lane_transpose": True},
        {"permlane": True, "lane_transpose": True, "hoist_scales": True},
    ):
        gemm = compile_fused_gemm_scatter(
            cfg,
            0,
            K=k,
            BLOCK_M=256,
            BLOCK_N=256,
            b_preshuffled=True,
            fuse=False,
            swap_ab=True,
            **extra,
        )
        got = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
        gemm(
            a.contiguous().view(torch.int8).view(-1),
            b_shuf.contiguous().view(torch.int8).view(-1),
            got.view(-1),
            sa,
            sb,
            m,
            n,
            0,
            0,
            stream=fx.Stream(torch.cuda.current_stream()),
        )
        torch.cuda.synchronize()
        assert torch.equal(
            got, ref
        ), f"swap_ab {extra} is not bit-identical to the unswapped path"


def test_fused_kernel_reads_no_config_object():
    """Config the fused kernel reads must reach it as scalars.

    FlyDSL keys its compile cache on a kernel's scalar closure values; an
    ``ArConfig`` read inside the body is not part of the key, so two configs
    differing only there could share a cached kernel with the wrong offsets.
    """
    import re

    src = (REPO_ROOT / "python/mori/ops/gemm_ar/kernels_fused.py").read_text()
    start = src.index("    @flyc.kernel(name=_kname")
    body = src[start : src.index("\n    @flyc.jit", start)]
    assert not re.findall(r"\bcfg\.\w+", body)


def test_rotated_tile_order_is_a_permutation_of_the_linear_one():
    """Reordering tiles must not change which tiles exist -- checked on the host.

    Reproduces the kernel's index math in Python so a mapping bug is caught
    without an 8-GPU run.
    """
    ws, m, n, block_m, block_n = 8, 4096, 7168, 256, 256
    n_blocks = n // block_n
    m_tiles_per_peer = (m // ws) // block_m
    total = (m // block_m) * n_blocks
    for rank in range(ws):
        seen = set()
        for idx in range(total):
            rest, bn = divmod(idx, n_blocks)
            tile_i, dest_seq = divmod(rest, ws)
            dest_i = (dest_seq + rank) % ws
            seen.add((dest_i * m_tiles_per_peer + tile_i, bn))
        assert len(seen) == total
        assert seen == {
            (bm, bn) for bm in range(m // block_m) for bn in range(n_blocks)
        }


# --------------------------------------------------------------------------
# GPU smoke: every mode reaches the same answer
# --------------------------------------------------------------------------


def _run_bench(world_size, mode, m, n, k, extra=()):
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={world_size}",
        str(BENCH),
        "--mode",
        mode,
        "-m",
        str(m),
        "-n",
        str(n),
        "-k",
        str(k),
        "--warmup",
        "1",
        "--iters",
        "3",
        *extra,
    ]
    result = subprocess.run(
        command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=1200
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    records = [
        json.loads(line.removeprefix("RESULT_JSON "))
        for line in output.splitlines()
        if line.startswith("RESULT_JSON ")
    ]
    assert len(records) == 1, output
    return records[0]


def test_fused_is_stable_across_repeats():
    """A single passing run proves nothing about the fused path.

    Its epilogue publishes tiles from 448 blocks and elects one of them to issue
    the transfer, so every ordering bug in it is intermittent -- and each
    individual relL2 looks "small" on its own. Two real races were shipped here
    behind exactly that: a shared SDMA queue when a destination has more than one
    chunk, and a counter atomic that had lost its acquire half. Both passed a
    one-shot check repeatedly before failing.

    Needs the full world size: the race needs more than one chunk per
    destination, and at 2 ranks the wo_b shape only has one.
    """
    if torch.cuda.device_count() < 8:
        pytest.skip("the fused race only reproduces at world_size=8")
    pytest.importorskip("flydsl")
    seen = []
    for _ in range(3):
        record = _run_bench(8, "fused-sdma", 4096, 7168, 1024)
        seen.append(record["rel_l2"])
    assert all(v == pytest.approx(seen[0], rel=1e-6) for v in seen), (
        f"fused all-reduce is not deterministic across runs: relL2 = {seen}. "
        "That is an ordering bug in the epilogue, not numerical noise."
    )
    assert all(v < 5e-3 for v in seen), seen


@pytest.mark.gpu_group
@pytest.mark.parametrize("mode", ["split-sdma", "fused-sdma", "split-lsa"])
def test_gemm_ar_modes_agree(mode):
    """All three paths must land on the same all-reduced result.

    The tolerance is fp8 quantization error, not collective error -- the
    collective itself is asserted bit-exact in ``test_flydsl_ar.py``. The point
    here is that the three modes agree with *each other*, which is what caught
    the missing release fence in the fused epilogue (it showed up as 3.8e-3
    against split's 2.35e-3, both individually "small").
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    pytest.importorskip("flydsl")
    record = _run_bench(2, mode, 512, 1024, 256)
    assert record["validated"] is True
    assert record["max_rank_time_us"] > 0
    assert record["rel_l2"] < 5e-3


@pytest.mark.gpu_group
@pytest.mark.parametrize(
    "mode,k,extra",
    [
        # Every mode the BF16 kernel serves, at an odd K step count (192 / 64).
        ("gemm-only", 192, ()),
        ("split-sdma", 192, ()),
        ("fused-sdma", 192, ()),
        # K_ITERS == 2: no main-loop step, only the two peeled ones.
        ("fused-sdma", 128, ()),
        # Kimi-K3's shared-expert down_proj and attention o_proj, K per rank.
        ("fused-sdma", 768, ()),
        ("fused-sdma", 1536, ()),
        # The narrow row tile, the other one the BF16 op accepts.
        ("fused-sdma", 768, ("--block-m", "128")),
        # Reduce-scatter only, and the fp8 all-gather wire.
        ("fused-sdma", 768, ("--collective", "rs")),
        ("fused-sdma", 768, ("--gather-dtype", "fp8", "--gather-transport", "lsa")),
    ],
)
def test_bf16_gemm_all_reduce_validates(mode, k, extra):
    """``--quant bf16``: the BF16 GEMM, alone and with the all-reduce.

    The bench validates every row of the result against an fp32 reference and
    gates it two-sided where the wire is lossy, so ``validated`` is the
    assertion; the rest checks that the configuration asked for is the one that
    ran.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    pytest.importorskip("flydsl")
    record = _run_bench(2, mode, 512, 1024, k, ("--quant", "bf16", *extra))
    assert record["validated"] is True, record
    assert record["quant"] == "bf16" and record["k"] == k, record
    if "fp8" in extra:
        assert record["gather_dtype"] == "fp8", record
    else:
        assert record["rel_l2"] < 3e-3, record
