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
"""Latency of the EPv2 intranode op, at the op API rather than the raw kernels.

Every backend is driven through EpDispatchCombineOp, so one script covers all of
them and BACKENDS=flydsl,hip compares them in a single process on one input.

dispatch and combine ALTERNATE, one pair per iteration, because that is the order
a layer runs them in.

dispatch is called with return_routing=True, the way a serving stack calls it, so
the routing handle is inside the measured window. Each leg gets its own cuda event
pair; the loop does not sync, since a synchronize costs 5-20 us against a 30 us
kernel. Means over ITERS, not percentiles -- at these sizes the tail is the
machine, and a mean over enough iterations is the number that composes.

Every point is correctness-gated first: an identity expert makes combine[t] equal
U[t]*input[t], where U[t] is how many distinct PEs token t routed to. A geometry
that computes garbage never gets a bandwidth number. That check is deliberately
one invariant, not a matrix -- test_op.py owns dtypes, quant, scatter, StdMoE,
scales and recv-cap, across both backends.

Two machine-readable outputs sit alongside the human table. A final JSON line in
aiter's print_json_table shape carries every point, one row per (backend, mode,
m), so a parent driver reads results instead of parsing columns. And with
MORI_SMI_MONITOR=1 each point also replays under amdsmi: the clocks a number was
measured at belong with the number, since a throttled part reports a different
time for the same kernel. That replay is a window of its own, AFTER warmup and
graph capture, because ITERS pairs are ~10 ms against a 50 ms sampling tick.

    torchrun --standalone --nproc_per_node=8 bench_ep.py
    BACKENDS=flydsl,hip COMB_MODE=pull SWEEP=512,4096 ITERS=200 torchrun ... bench_ep.py
    BACKENDS=hip,hip@128,hip@256 COMB_MODE=pull torchrun ... bench_ep.py   # dispatch grids
    MORI_SMI_MONITOR=1 MORI_SMI_DURATION=1.0 torchrun ... bench_ep.py
"""

import math
import os
import re
import sys
import time

import torch
import torch.distributed as dist

import mori.cco as cco
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp
from mori.ops.dispatch_combine_v2.hip_backend import ll128_layout
from mori.ops.dispatch_combine_v2.quant_types import is_gfx125x, resolve_quant_type
from mori.tensor_utils import from_gpu_ptr

import _data
import _report
import _smi

HIDDEN = int(os.environ.get("HIDDEN", 7168))
TOPK = int(os.environ.get("TOPK", 8))
EPR = int(os.environ.get("EPR", 32))
WARMUP = int(os.environ.get("WARMUP", 10))
ITERS = int(os.environ.get("ITERS", 50))
# Per-token scale row transported alongside the payload (the block-scale a quantized
# MoE hands to dispatch). scale_bytes = SCALE_DIM * SCALE_TS must be a multiple of 4,
# which hip_backend asserts. The effective SCALE_DIM is resolved once the dispatch
# dtype is known (see below): fp8/fp4 default scales ON, bf16 OFF. An explicit
# SCALE_DIM env value overrides that default (SCALE_DIM=0 forces scales off).
_SCALE_DIM_ENV = os.environ.get("SCALE_DIM")
SCALE_TS = int(os.environ.get("SCALE_TS", 1))
# Half of these are not powers of two: a branch that is fast only where the token count
# divides the grid looks fine at 128 / 512 / 4096.
SWEEP = [
    int(x) for x in os.environ.get("SWEEP", "100,128,200,512,1000,4096").split(",")
]
# Comma-separated; MORI_V2_KERNEL_BACKEND still works for a single backend.
BACKENDS = [
    b
    for b in os.environ.get(
        "BACKENDS", os.environ.get("MORI_V2_KERNEL_BACKEND", "hip")
    ).split(",")
    if b
]
MODES = os.environ.get("MODES", "eager,graph").split(",")
# "inplace": the expert already wrote into the staging view, so combine elides the
# copy -- what a real pipeline does. "staged": a separate buffer, copy included.
COMBINE_IN = os.environ.get("COMBINE_IN", "inplace")
COMB_MODE = os.environ.get("COMB_MODE", "push")
# ASYNC_LL=1 benches the AsyncLL family (hip backend) through the ordinary
# dispatch()/combine() entry points, which run both halves back to back. That is
# the right comparison against v1's --kernel-type async_ll bench, which likewise
# times the whole phase; the send/recv seam only pays off with real work in it,
# and this bench has none to put there.
ASYNC_LL = int(os.environ.get("ASYNC_LL", 0)) == 1
# V2_SDMA=1: v2_sdma ops (hip backend, own grid: leave DBN/DWPB/CBN unset). Like
# AsyncLL it pairs each dispatch with the next combine, so PAIRED's rules apply:
# COMB_MODE=pull, no combine weights, the NaN reply landing and CHECK_REPEAT.
V2SDMA = int(os.environ.get("V2_SDMA", 0)) == 1
PAIRED = ASYNC_LL or V2SDMA
# "sdma" (copy engine, overlappable) or "lsa" (peer stores, faster on one node).
ASYNC_LL_TRANSPORT = os.environ.get("ASYNC_LL_TRANSPORT", "sdma")
# The AsyncLL combine's quant_type (none, fp8_blockwise_1x128, fp8_blockwise_1x32).
#
# ASYNC_LL=1 needs COMB_MODE=pull (push hands it a quant type it refuses); its CHECK
# compares the combined rows only (no combine weights), to fp8 accuracy if quantized.
ASYNC_LL_QUANT = os.environ.get("ASYNC_LL_QUANT", "none")
if COMB_MODE not in ("pull", "push", "scatter"):
    raise ValueError(f"COMB_MODE={COMB_MODE!r}: want pull|push|scatter")
_PUSH = COMB_MODE == "push"
# COMB_MODE=scatter is the unquantized scatter combine; test_op.py checks it.
_SCATTER = COMB_MODE == "scatter"
# COMB_MODE=push is the quantized combine: gfx125x's push, or the gfx942/gfx950
# scatter. Only the push has a check here; test_op.py checks the scatter.
_GFX125X = is_gfx125x()
PUSH_QUANT = resolve_quant_type(
    os.environ.get("PUSH_QUANT") or "fp4_blockwise", gfx125x=_GFX125X
)
_PUSH_FP8 = PUSH_QUANT.startswith("fp8")
PUSH_QRULE = os.environ.get("PUSH_QRULE")
if not PUSH_QRULE:
    PUSH_QRULE = "blk" if PUSH_QUANT.endswith("_1x128") else "mx"
if PUSH_QRULE not in ("mx", "blk") or (_PUSH_FP8 and _GFX125X and PUSH_QRULE != "mx"):
    raise ValueError(
        f"PUSH_QRULE={PUSH_QRULE!r}: want mx|blk (mx only for {PUSH_QUANT})"
    )
_PUSH_QGROUP = 32 if PUSH_QRULE == "mx" else 128
_PUSH_WIRE = (
    (
        (HIDDEN if _PUSH_FP8 else HIDDEN // 2)
        + (HIDDEN // 32 if _PUSH_QGROUP == 32 else HIDDEN // 128 * 4)
        + 127
    )
    // 128
    * 128
)
CHECK = int(os.environ.get("CHECK", 1))
if (COMB_MODE == "push" and not _GFX125X) or _SCATTER:
    CHECK = 0
# Checked rounds past the first (payload x * 2^k): push, and PAIRED ops back to back.
CHECK_REPEAT = int(os.environ.get("CHECK_REPEAT", 0))
PUSH_QCHECK_DEV = int(os.environ.get("PUSH_QCHECK_DEV", 0))
# ROUTE=rand (default): TOPK distinct experts per token, drawn at random.
# ROUTE=ring: position p = token * TOPK + j lands on rank p % world. With TOPK >= world
# every token reaches every rank, so the largest SWEEP point fills each receive buffer
# to exactly its capacity -- the case that overwrites anything parked at the end of the
# landing zone.
# ROUTE=grouped: group-limited routing (EXPERT_GROUPS=8, TOPK_GROUPS=4 by default), plus
# SHARED_EXPERTS=1 trailing columns pinned to the token's own rank. At EP4 a token then
# reaches 2-3 ranks, not every one, and the ranks receive unevenly.
# ROUTE=noself: rand without the experts of the token's own rank, so no rank
# receives from itself.
ROUTE = os.environ.get("ROUTE", "rand")
# Payload distribution and RNG seed: DATA_INIT=zero|constant|uniform|norm, SEED,
# CONST_VAL. Same names and meanings as aiter's test_common, so the two harnesses
# describe the same input. Defaults reproduce this file's previous behaviour.
INIT, SEED, CONST_VAL = _data.env_config()
# One machine-readable line per run, aiter's print_json_table format. JSON=0 to
# drop it; the human table above it is unchanged either way.
JSON = int(os.environ.get("JSON", 1))
# Clock/power telemetry, off unless asked for: it adds a replay window per point.
SMI_ON, SMI_INTERVAL, SMI_DURATION = _smi.env_config()
# What dispatch transports; combine is always bf16, so anything else is asymmetric.
_DISP = os.environ.get("DISP", "bf16")
_DISP_DT = {
    "bf16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
    "fp4": torch.float4_e2m1fn_x2,
}[_DISP]
_DISP_NBYTES = {torch.bfloat16: 2, torch.float8_e4m3fn: 1}.get(_DISP_DT, 0.5)
_FP4 = _DISP_DT is torch.float4_e2m1fn_x2
# Resolve the per-token scale width now that the dispatch dtype is known. Quantized
# dispatch (fp8/fp4) carries a block-scale row, so default it on and exercise the
# scale-transport path a real quantized pipeline uses; bf16 has no scales. Both fp8
# and fp4 default to hidden/32 bytes/token (224 B at hidden=7168, E8M0-style,
# SCALE_TS=1). An explicit SCALE_DIM env value wins, including SCALE_DIM=0 (off).
if _SCALE_DIM_ENV is not None:
    SCALE_DIM = int(_SCALE_DIM_ENV)
elif _DISP_DT is torch.bfloat16:
    SCALE_DIM = 0
else:
    SCALE_DIM = HIDDEN // 32
# What the correctness gate covers, as one token. A bool cannot say it: fp4 and
# an all-zero payload verify the dispatch bytes but never compare combine's
# output, and a row claiming "verified" next to a combine_us nobody checked is
# the machine-readable half losing what the human summary spells out.
VERIFY_SCOPE = (
    "none"
    if not CHECK
    else (
        "dispatch_bytes"
        if _data.verifies_nothing(INIT) or (_FP4 and not _PUSH)
        else ("dispatch_bytes+push_bytes" if _PUSH else "dispatch_bytes+combine")
    )
)
# Geometry. Unset = the backend's tuned default.
_G = {
    k: (int(os.environ[k]) if os.environ.get(k) else None)
    for k in ("DBN", "DWPB", "CBN", "CWPB")
}


def slower_than_larger(rows, margin=1.05):
    """(row, larger-m row) for every point whose pair takes longer than a point with
    more tokens. A smaller call never has to: it runs a branch or a grid it should not.
    """
    timed = [r for r in rows if "pair_us" in r]
    found = []
    for r in timed:
        larger = [
            q
            for q in timed
            if q["m"] > r["m"]
            and (q["backend"], q["mode"]) == (r["backend"], r["mode"])
        ]
        fastest = min(larger, key=lambda q: q["pair_us"], default=None)
        if fastest and r["pair_us"] > margin * fastest["pair_us"]:
            found.append((r, fastest))
    return found


def regrid(cfg, common, blocks, warp=None):
    """cfg with its dispatch blocks set to `blocks` (and warps to `warp` if given);
    the combine and the bucket edges are kept."""
    geom = dict(
        dispatch_block_num=blocks,
        combine_block_num=cfg.combine_block_num,
        combine_warp_num_per_block=cfg.combine_warp_num_per_block,
    )
    if warp:
        geom["warp_num_per_block"] = warp
    if cfg.schedule:
        geom["schedule"] = tuple(
            (edge, blocks, warp or dw, cb, cw) for edge, _, dw, cb, cw in cfg.schedule
        )
    return EpDispatchCombineConfig(**common, **geom)


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    n_experts = world * EPR
    M = max(SWEEP)
    # Inputs before the communicator: comm_create leaves a latched HIP error that
    # the next torch call reports as its own.
    #
    # Payload and routing draw from SEPARATE streams. Sharing one made the routing
    # depend on how much randomness the payload happened to consume, so changing
    # SWEEP -- which changes M, which changes the payload's shape -- silently
    # resampled the routing and moved the measured time.
    gp = _data.make_generator(_data.seed_for(SEED, rank))
    gr = _data.make_generator(_data.seed_for(SEED, rank, routing=True))
    inp = _data.make_payload((M, HIDDEN), INIT, gp, _DISP_DT, constant=CONST_VAL).to(
        dev
    )
    wts = torch.rand(M, TOPK, generator=gr, dtype=torch.float32).to(dev)
    if ROUTE == "ring":
        pos = (rank + torch.arange(M) * world).unsqueeze(1) * TOPK + torch.arange(TOPK)
        idx = ((pos % world) * EPR + (pos // world) % EPR).to(torch.int32).to(dev)
    elif ROUTE == "rand":
        idx = (
            torch.stack(
                [torch.randperm(n_experts, generator=gr)[:TOPK] for _ in range(M)]
            )
            .to(torch.int32)
            .to(dev)
        )
    elif ROUTE == "noself":
        idx = torch.stack(
            [torch.randperm(n_experts - EPR, generator=gr)[:TOPK] for _ in range(M)]
        )
        idx = (idx + (idx >= rank * EPR).long() * EPR).to(torch.int32).to(dev)
    elif ROUTE == "grouped":
        # A token picks TOPK_GROUPS of EXPERT_GROUPS groups on a ring, then the same
        # number of experts in each. Its SHARED_EXPERTS columns stay on its own rank.
        expert_groups = int(os.environ.get("EXPERT_GROUPS", 8))
        topk_groups = int(os.environ.get("TOPK_GROUPS", 4))
        shared_experts = int(os.environ.get("SHARED_EXPERTS", 1))
        routed_topk = TOPK - shared_experts
        routed_per_rank = EPR - shared_experts
        experts_per_group = world * routed_per_rank // expert_groups
        ranks_per_group = max(1, experts_per_group // routed_per_rank)
        experts_per_group_rank = experts_per_group // ranks_per_group
        picks_per_group = routed_topk // topk_groups
        # Tokens interleave over the ranks: rank r holds tokens r, r + world, ...
        token = rank + torch.arange(M) * world
        group_slot = torch.arange(topk_groups).view(1, -1, 1)
        pick = torch.arange(picks_per_group).view(1, 1, -1)
        # Position on the group ring; its group is group_pos % expert_groups.
        group_pos = token.view(-1, 1, 1) * topk_groups + group_slot
        # How many times that group was picked before, so its experts rotate.
        group_visit = (group_pos // expert_groups) * picks_per_group + pick
        routed = (
            (group_pos % expert_groups) * experts_per_group
            + (group_visit % ranks_per_group) * experts_per_group_rank
            + (group_visit // ranks_per_group) % experts_per_group_rank
        ).reshape(M, routed_topk)
        # Routed expert ids -> dispatch ids, whose ranks hold EPR slots each.
        routed_ids = (routed // routed_per_rank) * EPR + routed % routed_per_rank
        shared_ids = (
            rank * EPR + routed_per_rank + torch.arange(shared_experts)
        ).expand(M, shared_experts)
        idx = torch.cat([routed_ids, shared_ids], 1).to(torch.int32).to(dev)
    else:
        raise ValueError(f"ROUTE={ROUTE!r}: expected rand, ring, grouped or noself")
    # Per-token scale rows, transported when SCALE_DIM>0 (fp8/fp4 by default). Shaped
    # exactly as repro_epv2_topk9.py: sc_n_i32 int32 lanes viewed as bytes, trimmed to
    # SCALE_DIM so scale_type_size=1 * scale_dim holds. Deterministic (arange + rank
    # offset) so a run reproduces; dispatch moves them verbatim (opaque bytes).
    scales = None
    if SCALE_DIM:
        sc_n_i32 = (SCALE_DIM + 3) // 4
        scales = (
            (torch.arange(M, dtype=torch.int32) + rank * 100003)
            .view(M, 1)
            .repeat(1, sc_n_i32)
            .view(torch.uint8)[:, :SCALE_DIM]
            .contiguous()
            .to(dev)
        )
    # Unique destination PEs per token: what an identity expert makes combine sum.
    hit = torch.zeros(M, world, dtype=torch.bool).scatter_(
        1, (idx.cpu().long() // EPR), True
    )
    U = hit.sum(1)
    X = U - hit[:, rank].long()

    def gather_all(t):
        parts = [torch.empty_like(t.cpu()) for _ in range(world)]
        dist.all_gather(parts, t.cpu().contiguous())
        return torch.stack(parts)

    all_idx, all_wts = gather_all(idx), gather_all(wts)

    obj = [cco.Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    # Sized for bf16, the widest, and for one arena per backend.
    vmm = len(BACKENDS) * 2 * (world * M * HIDDEN * 2 * 2 + (16 << 20)) + (512 << 20)
    comm = cco.Communicator.init(world, rank, obj[0], vmm)

    geom_name = re.compile(r"([a-z]+)(?:@([1-9]\d*)(?:x([1-9]\d*))?)?")

    def build(name):
        """One op per BACKENDS entry; "<backend>@<blocks>[x<warps>]" is regrid() of
        the plain op (x<warps> defaults to DWPB)."""
        m = geom_name.fullmatch(name)
        if not m:
            raise ValueError(
                f"BACKENDS entry {name!r}: want <backend>[@<blocks>[x<warps>]]"
            )
        backend, blocks, warps = m.group(1), m.group(2), m.group(3)
        common = dict(
            rank=rank,
            world_size=world,
            hidden_dim=HIDDEN,
            max_num_inp_token_per_rank=M,
            num_experts_per_rank=EPR,
            num_experts_per_token=TOPK,
            data_type=torch.bfloat16,
            dispatch_data_type=None if _DISP_DT is torch.bfloat16 else _DISP_DT,
            combine_data_type=None if _DISP_DT is torch.bfloat16 else torch.bfloat16,
            scale_dim=SCALE_DIM,
            scale_type_size=SCALE_TS,
            kernel_backend=backend,
            quant_type=(
                PUSH_QUANT if _PUSH else (ASYNC_LL_QUANT if ASYNC_LL else "none")
            ),
            combine_mode="scatter" if _SCATTER else "gather",
            async_ll=ASYNC_LL,
            async_ll_transport=ASYNC_LL_TRANSPORT,
            v2_sdma=V2SDMA,
        )
        cfg = EpDispatchCombineConfig(
            **common,
            dispatch_block_num=_G["DBN"],
            warp_num_per_block=_G["DWPB"],
            combine_block_num=_G["CBN"],
            combine_warp_num_per_block=_G["CWPB"],
        )
        if blocks:
            # Both set the grid themselves and would time the plain op's kernels.
            if PAIRED or (
                backend == "hip" and _GFX125X and ll128_layout(cfg) is not None
            ):
                raise ValueError(
                    f"BACKENDS entry {name!r}: "
                    f"{'v2_sdma' if V2SDMA else 'AsyncLL' if ASYNC_LL else 'the gfx1250 LL128 plan for this shape'}"
                    " sets its own grid, so <backend>@<blocks> does not apply"
                )
            cfg = regrid(cfg, common, int(blocks), int(warps) if warps else _G["DWPB"])
        op = EpDispatchCombineOp(cfg, comm)
        op.bench_name = name
        return op

    ops = {b: build(b) for b in BACKENDS}

    if rank == 0:
        print(
            f"# EP{world} hidden={HIDDEN} topk={TOPK} epr={EPR} "
            f"init={INIT} seed={SEED} scale_dim={SCALE_DIM}x{SCALE_TS}B "
            f"disp={_DISP_DT} comb=bf16 backends={BACKENDS} modes={MODES} "
            f"iters={ITERS} combine_in={COMBINE_IN} check={CHECK} comb_mode={COMB_MODE}"
            f" route={ROUTE}"
            + (f" push_quant={PUSH_QUANT} rule={PUSH_QRULE}" if _PUSH else "")
            + (
                f" asyncll_quant={ASYNC_LL_QUANT}"
                if ASYNC_LL
                else (
                    f" v2_sdma=1 v2_sdma_combine="
                    f"{os.environ.get('MORI_V2_SDMA_COMBINE', 'auto')}"
                    if V2SDMA
                    else ""
                )
            ),
            flush=True,
        )

    def lockstep():
        torch.cuda.synchronize()
        dist.barrier()

    def check_dispatch(op, total, routing):
        """Every received row must equal, BYTE FOR BYTE, the source row it claims.

        dispatch only transports -- "mori does no quantizing here: fp8/fp4 payloads
        arrive already packed" (hip_backend.py) -- so the bytes that land must be
        the bytes that were sent, for every wire dtype. Comparing them needs no
        conversion and no arithmetic, which is what makes this the one check fp4
        can pass: torch has no fp4 cast kernel at all, and combine cannot take fp4
        anyway. It is also sharper than the end-to-end check, which sums U copies
        and can average a wrong byte away.

        Each rank's payload is a pure function of (SEED, its rank), so a receiver
        can regenerate any sender's tensor locally and look up the row that the
        reverse map says a slot came from. That determinism is what makes this
        possible; before the seed was configurable it was not.
        """
        if not CHECK:
            return 0
        if total == 0:
            print(f"[EMPTY] rank {rank} received no token", flush=True)
        tis = routing.disp_tok_id_to_src_tok_id_local[:total].cpu()
        src_pe, src_tok = (tis // M).to(torch.int64), (tis % M).to(torch.int64)
        got = op.recv_tokens()[:total].cpu().view(torch.uint8)
        bad = 0
        for pe in src_pe.unique().tolist():  # one regeneration per source rank
            sel = src_pe == pe
            ref = _data.make_payload(
                (M, HIDDEN),
                INIT,
                _data.make_generator(_data.seed_for(SEED, int(pe))),
                _DISP_DT,
                constant=CONST_VAL,
            ).view(torch.uint8)
            bad += int((got[sel] != ref[src_tok[sel]]).any(dim=1).sum())
        sbad = sctl = 0
        if SCALE_DIM:
            sc_n_i32 = (SCALE_DIM + 3) // 4
            gs = op.recv_scales()[:total].cpu().contiguous().view(torch.uint8)
            gs = gs[:, :SCALE_DIM]

            def sref(tok):
                v = (tok + src_pe * 100003).to(torch.int32).view(-1, 1)
                return v.repeat(1, sc_n_i32).view(torch.uint8)[:, :SCALE_DIM]

            sbad = int((gs != sref(src_tok)).any(dim=1).sum())
            sctl = int((gs != sref(src_tok + 1)).any(dim=1).sum())
        inr = (src_pe >= 0) & (src_pe < world)
        pe_c = torch.where(inr, src_pe, torch.zeros_like(src_pe))
        got_i = op.recv_indices()[:total].cpu()
        got_w = op.recv_weights()[:total].cpu()
        ibad = int(((got_i != all_idx[pe_c, src_tok]).any(dim=1) | ~inr).sum())
        wbad = int(((got_w != all_wts[pe_c, src_tok]).any(dim=1) | ~inr).sum())
        pe_n = (pe_c + 1) % world
        mctl = int(
            (
                (got_i != all_idx[pe_n, src_tok]).any(dim=1)
                | (got_w != all_wts[pe_n, src_tok]).any(dim=1)
            ).sum()
        )
        n = torch.tensor(
            [bad, sbad, sctl, total if SCALE_DIM else 0, ibad, wbad, mctl, total]
        )
        dist.all_reduce(n)
        if rank == 0 and n[0].item():
            print(
                f"  [{op.bench_name}] DISPATCH BYTE MISMATCH: "
                f"{int(n[0])} rows across {world} ranks",
                flush=True,
            )
        mt_ok = int(n[4]) == 0 and int(n[5]) == 0 and int(n[6]) == int(n[7])
        if rank == 0:
            print(
                f"  [{op.bench_name}] METACHECK rows={int(n[7])} idx_bad={int(n[4])} "
                f"wts_bad={int(n[5])} ctl={int(n[6])} ok={int(mt_ok)}",
                flush=True,
            )
            if not mt_ok:
                print(
                    f"  [{op.bench_name}] DISPATCH BYTE MISMATCH (ids / weights): "
                    f"{int(n[4])} / {int(n[5])} rows across {world} ranks, control "
                    f"{int(n[6])} of {int(n[7])}",
                    flush=True,
                )
        sc_ok = int(n[1]) == 0 and int(n[2]) == int(n[3])
        if rank == 0 and SCALE_DIM:
            print(
                f"  [{op.bench_name}] SCALECHECK rows={int(n[3])} bad={int(n[1])} "
                f"ctl={int(n[2])} ok={int(sc_ok)}",
                flush=True,
            )
            if not sc_ok:
                print(
                    f"  [{op.bench_name}] DISPATCH BYTE MISMATCH (scales): "
                    f"{int(n[1])} rows across {world} ranks, control {int(n[2])} "
                    f"of {int(n[3])}",
                    flush=True,
                )
        return (
            int(n[0])
            + (0 if sc_ok else max(1, int(n[1])))
            + (0 if mt_ok else max(1, int(n[4]) + int(n[5])))
        )

    def bf16_payload(pe):
        return _data.make_payload(
            (M, HIDDEN),
            INIT,
            _data.make_generator(_data.seed_for(SEED, int(pe))),
            torch.bfloat16,
            constant=CONST_VAL,
        )

    def push_quant_rows(total, routing):
        tis = routing.disp_tok_id_to_src_tok_id_local[:total].cpu()
        src_pe, src_tok = (tis // M).to(torch.int64), (tis % M).to(torch.int64)
        rows = torch.empty(total, HIDDEN, dtype=torch.bfloat16)
        for pe in src_pe.unique().tolist():
            sel = src_pe == pe
            rows[sel] = bf16_payload(pe)[src_tok[sel]]
        return rows.to(dev)

    _FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

    def fp4_rne(v):
        g = _FP4_GRID.to(v.device)
        v = v.clamp(max=6.0).contiguous()
        idx = torch.searchsorted(g, v).clamp(1, 7)
        lo, hi = g[idx - 1], g[idx]
        up = (hi - v < v - lo) | ((hi - v == v - lo) & (idx % 2 == 0))
        return torch.where(up, hi, lo)

    def push_quant_deq(x):
        m15 = (x.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0x7FFF).amax(
            dim=-1, keepdim=True
        )
        byte = torch.clamp(((m15 + 0x3F) >> 7) - 2, min=1)
        conv = byte.clamp(min=1)
        sc_conv = torch.pow(2.0, (conv - 127).float())
        sc_byte = torch.pow(2.0, (byte - 127).float())
        return torch.sign(x) * fp4_rne(x.abs() / sc_conv) * sc_byte

    # The e8m0 scale brings the group's amax within e4m3's 448; |x / sc| <= 448
    # by construction, so the cast never saturates.
    def push_quant_deq8(x):
        m15 = (x.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0x7FFF).amax(
            dim=-1, keepdim=True
        )
        byte = torch.clamp(((m15 + 0x1F) >> 7) - 8, min=1)
        sc = torch.pow(2.0, (byte - 127).float())
        return (x / sc).to(torch.float8_e4m3fn).float() * sc

    def push_quant_blk(x):
        amax = x.abs().amax(dim=-1, keepdim=True).double()
        pos = amax > 0
        six = torch.full_like(amax, 6.0)
        sc = torch.where(pos, amax / six, torch.ones_like(amax)).float()
        inv = torch.where(pos, six / amax, torch.zeros_like(amax)).float()
        return torch.sign(x) * fp4_rne(x.abs() * inv), sc

    def push_quant_ref(x, u):
        if _PUSH_FP8:
            return (u * push_quant_deq8(x)).to(torch.bfloat16).float()
        if PUSH_QRULE == "mx":
            return (u * push_quant_deq(x)).to(torch.bfloat16).float()
        q, sc = push_quant_blk(x)
        qs = q.double() * sc.double()
        acc = torch.zeros_like(x)
        for k in range(1, int(u.max()) + 1):
            acc = torch.where(u >= k, (acc.double() + qs).float(), acc)
        return acc.to(torch.bfloat16).float()

    def push_quant_stats(x, u, got, t0=0):
        grp = x.shape[-1]
        amax = x.abs().amax(dim=2, keepdim=True)
        _, ex = torch.frexp(amax)
        # One step bounds the rounding error of the group's largest binade.
        step = torch.ldexp(
            torch.ones_like(amax), (ex - (4 if _PUSH_FP8 else 2)).clamp(min=-127)
        )
        err = (got - u * x).abs()
        tol = u * step + (u * x).abs() * 2.0**-8 + 1e-30
        bad = int((~(err <= tol)).flatten(1).any(dim=1).sum())
        nonfinite = int((~torch.isfinite(got)).sum())
        max_err = float(torch.nan_to_num(err / (u * step), nan=float("inf")).max())
        first = ""
        ref = push_quant_ref(x, u)
        miss = got != ref
        inexact = int(miss.flatten(1).any(dim=1).sum())
        if inexact:
            i = int(miss.flatten().nonzero()[0])
            t, g = i // (x.shape[1] * grp), (i // grp) % x.shape[1]
            first = (
                f" first@rank{rank}:tok{t0 + t}:grp{g}:el{i % grp}"
                f" x={float(x.flatten()[i]):.6g} got={float(got.flatten()[i]):.6g}"
                f" ref={float(ref.flatten()[i]):.6g} u={float(u.flatten()[t]):g}"
                f" amax={float(amax[t, g, 0]):.6g}"
                f" row_miss={int(miss[t].sum())} grp_miss={int(miss[t, g].sum())}"
                f" grps_miss={int(miss[t].any(dim=1).sum())}"
            )
        return [bad, inexact, nonfinite], max_err, first

    def check_push_quant(out, ct, scale=1.0):
        grp = _PUSH_QGROUP
        x_all = (bf16_payload(rank)[:ct].float() * scale).view(ct, HIDDEN // grp, grp)
        u_all = U[:ct].float().view(ct, 1, 1)
        got_all = out[:ct].cpu().float().view(ct, HIDDEN // grp, grp)
        tot, max_err, first = [0, 0, 0], 0.0, ""
        for t0 in range(0, ct, 1024):
            sl = slice(t0, min(ct, t0 + 1024))
            c, e, f = push_quant_stats(x_all[sl], u_all[sl], got_all[sl], t0)
            tot = [a + b for a, b in zip(tot, c)]
            max_err = max(max_err, e)
            first = first or f
        devdiff = 0
        if PUSH_QCHECK_DEV:
            c, _, _ = push_quant_stats(x_all.to(dev), u_all.to(dev), got_all.to(dev))
            devdiff = sum(abs(a - b) for a, b in zip(c, tot))
        n = torch.tensor([tot[0], ct, tot[1], tot[2], devdiff], dtype=torch.float64)
        dist.all_reduce(n)
        m = torch.tensor([max_err], dtype=torch.float64)
        dist.all_reduce(m, op=dist.ReduceOp.MAX)
        firsts = [None] * world
        dist.all_gather_object(firsts, first)
        if rank == 0:
            print(
                f"  [PUSHQUANT] ct={ct} x{scale:g} rows={int(n[1])} bad={int(n[0])} "
                f"max_err={float(m[0]):.3f} steps rule={PUSH_QRULE} quant={PUSH_QUANT}"
                f" exact_bad={int(n[2])}"
                f" nonfinite={int(n[3])}"
                + (f" dev_diff={int(n[4])}" if PUSH_QCHECK_DEV else "")
                + "".join(f for f in firsts if f),
                flush=True,
            )
        return int(n[0]) + int(n[2])

    def bf16_landing(op):
        get = getattr(op, "push_landing", None)
        if get is None:
            return None
        try:
            return get()
        except ValueError:
            return None

    def prime(op, ct, i_, w_, x_, s_=None):
        """One full pair, untimed. Reads total_recv for the host, builds the buffer
        the timed loop will reuse, and with CHECK verifies the result through that
        same buffer -- so the gate covers exactly what gets timed, staged copy
        included. Must be a PAIR: a bare dispatch would leave total_recv set, and
        dispatch accumulates into it while only combine clears it, so the next
        combine would stage twice the tokens and run past the arena.
        Returns (total_recv, buf, ok, checked)."""
        route = dict(return_routing=True, max_num_inp_token_across_ranks=ct)
        *_, total_t, r = op.dispatch(i_, w_, s_, x_, **route)
        lockstep()  # the reverse map is only valid after this barrier
        total = int(total_t.cpu().item())
        dispatch_bad = check_dispatch(op, total, r)
        stage = op.combine_in_view()[:total]
        # An all-zero payload reduces the identity-expert check to 0 == 0, which
        # holds however wrong the kernel is. fp4 cannot go through combine at all
        # (hip has no fp4 combine), so for it check_dispatch is the whole story.
        checked = bool(CHECK) and not _FP4 and not _data.verifies_nothing(INIT)
        push_checked = bool(CHECK) and _PUSH and not _data.verifies_nothing(INIT)
        if _PUSH:
            checked = False
        if checked:  # identity expert: stage the dispatched tokens unchanged
            stage.copy_(op.recv_tokens()[:total].to(stage.dtype))
        if checked and PAIRED:  # NaN landing: a reduce that reads a reply early fails
            land_inp = "inter_combine_inp"
            from_gpu_ptr(
                op.arena.local_ptr(land_inp), (op.arena.size(land_inp),), torch.uint8
            ).fill_(255)
            lockstep()
        land = bf16_landing(op) if checked else None
        if land is not None:
            land.zero_()
            lockstep()
        if push_checked:
            stage.copy_(push_quant_rows(total, r))
            op.push_landing().zero_()
            lockstep()
        if COMBINE_IN == "staged":
            buf = stage.clone()
        elif COMBINE_IN == "cached":
            buf = op.combine_in_view().clone()[:total]
        else:
            buf = stage
        out, outw = op.combine(
            buf,
            weights=(
                w_ if checked and not _PUSH and land is None and not PAIRED else None
            ),
            routing=r,
        )
        lockstep()
        if dispatch_bad:
            return total, buf, False, True
        if push_checked:
            ok = check_push_quant(out, ct) == 0
            for k in range(1, CHECK_REPEAT + 1):
                *_, total_t, r = op.dispatch(i_, w_, s_, x_, **route)
                lockstep()
                assert int(total_t.cpu().item()) == total, (
                    int(total_t.cpu().item()),
                    total,
                )
                buf.copy_(push_quant_rows(total, r) * float(2**k))
                lockstep()
                out, _ = op.combine(buf, routing=r)
                lockstep()
                ok = check_push_quant(out, ct, float(2**k)) == 0 and ok
            return total, buf, ok, True
        if not checked:
            return total, buf, True, bool(CHECK)
        exp = U[:ct].view(ct, 1).float() * inp[:ct].float().cpu()
        lossy = _DISP_DT is torch.float8_e4m3fn or (
            ASYNC_LL and ASYNC_LL_QUANT != "none"
        )
        atol, rtol = (1.0, 1.5e-1) if lossy else (2e-2, 2e-2)
        bad = torch.tensor(
            [0 if torch.allclose(out.float().cpu(), exp, atol=atol, rtol=rtol) else 1]
        )
        dist.all_reduce(bad)
        if rank == 0 and bad.item():
            print(
                f"  ct={ct:<5d} [{op.bench_name}] CHECK FAIL "
                f"({int(bad.item())}/{world} ranks, identity expert, U in "
                f"[{int(U[:ct].min())},{int(U[:ct].max())}])",
                flush=True,
            )
        if PAIRED:  # no weights; repeats with no lockstep, so a stale reply shows
            rep = torch.zeros(1, dtype=torch.int64)
            for k in range(1, CHECK_REPEAT + 1):
                *_, r = op.dispatch(i_, w_, s_, x_, **route)
                buf.copy_(op.recv_tokens()[:total].to(buf.dtype) * float(2**k))
                out, _ = op.combine(buf, routing=r)
                got = out.float().cpu() / 2**k
                rep += not torch.allclose(got, exp, atol=atol, rtol=rtol)
            dist.all_reduce(rep)
            if rank == 0 and rep.item():
                print(
                    f"  ct={ct:<5d} [{op.backend_name}] CHECK_REPEAT FAIL "
                    f"({int(rep.item())} rank-rounds)",
                    flush=True,
                )
            return total, buf, bad.item() == 0 and rep.item() == 0, True
        if land is not None:
            *_, total_t, r = op.dispatch(i_, w_, s_, x_, **route)
            lockstep()
            assert int(total_t.cpu().item()) == total, (
                int(total_t.cpu().item()),
                total,
            )
            stage.copy_(op.recv_tokens()[:total].to(stage.dtype))
            _, outw = op.combine(stage, weights=w_, routing=r)
            lockstep()
        w_ref = wts[:ct].float().cpu()
        ew = U[:ct].view(ct, 1).float() * w_ref
        gw = outw.float().cpu()
        wbad = int((~torch.isclose(gw, ew, rtol=1e-6, atol=1e-7)).any(dim=1).sum())
        wctl = int(
            (~torch.isclose(gw, ew + w_ref, rtol=1e-6, atol=1e-7)).any(dim=1).sum()
        )
        nw = torch.tensor([wbad, wctl, ct])
        dist.all_reduce(nw)
        wt_ok = int(nw[0]) == 0 and int(nw[1]) == int(nw[2])
        if rank == 0:
            print(
                f"  [{op.bench_name}] WTSCHECK rows={int(nw[2])} bad={int(nw[0])} "
                f"ctl={int(nw[1])} ok={int(wt_ok)}",
                flush=True,
            )
        return total, buf, bad.item() == 0 and wt_ok, True

    def time_pairs(mode, one_pair, capture, split_legs):
        """ITERS (dispatch, combine) pairs; mean us per leg.

        Warmup is lock-stepped per iteration: at small token counts a rank that
        starts call N+1 before every rank finished N can overwrite an unconsumed
        cross-device barrier flag, and both ranks hang. The timed loop is not --
        the kernels' own barrier keeps the ranks within one iteration."""
        for _ in range(WARMUP):
            one_pair()
            lockstep()
        lockstep()

        if mode == "graph":
            gd, gc = capture()
            for _ in range(WARMUP):
                gd.replay()
                gc.replay()
            lockstep()
            run_d, run_c = gd.replay, gc.replay
        else:
            run_d, run_c = capture()

        ev = [
            [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
            for _ in range(3)
        ]
        for i in range(ITERS):
            ev[0][i].record()
            run_d()
            ev[1][i].record()
            run_c()
            ev[2][i].record()
        torch.cuda.synchronize()
        dist.barrier()
        hd = sum(ev[0][i].elapsed_time(ev[1][i]) for i in range(ITERS)) / ITERS * 1000
        hc = sum(ev[1][i].elapsed_time(ev[2][i]) for i in range(ITERS)) / ITERS * 1000

        e2e = slope = -1.0
        rep = int(os.environ.get("E2E_R", 10))

        def graph_of(npairs):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(npairs):
                    one_pair()
            lockstep()
            for _ in range(WARMUP):
                g.replay()
            lockstep()
            return g

        def replay_us(g, n):
            a = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
            b = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
            for k in range(n):
                a[k].record()
                g.replay()
                b[k].record()
            torch.cuda.synchronize()
            dist.barrier()
            return sum(a[k].elapsed_time(b[k]) for k in range(n)) / n * 1000

        if mode == "graph" and rep > 0:
            n_e2e = int(os.environ.get("E2E_N", 20))
            alt = int(os.environ.get("E2E_ALT", 4))
            g_r, g_2r = graph_of(rep), graph_of(2 * rep)
            t_r = t_2r = 0.0
            for _ in range(alt):
                t_r += replay_us(g_r, n_e2e)
                t_2r += replay_us(g_2r, n_e2e)
            t_r, t_2r = t_r / alt, t_2r / alt
            e2e = t_r / rep
            slope = (t_2r - t_r) / rep
        gd_us = gc_us = -1.0
        gd_lo = gd_hi = gc_lo = gc_hi = float("nan")
        evflags = 0
        gevr = int(os.environ.get("GEV_R", 20))
        hip = None
        if mode == "graph" and gevr > 0:
            import ctypes

            try:
                hip = ctypes.CDLL("libamdhip64.so")
            except OSError as exc:
                if rank == 0:
                    print(f"  [GEV] off, cannot load libamdhip64.so: {exc}", flush=True)
        if hip is not None:
            hip.hipEventRecordWithFlags.restype = ctypes.c_int
            hip.hipEventRecordWithFlags.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
            ]

            hip.hipEventCreateWithFlags.restype = ctypes.c_int
            hip.hipEventCreateWithFlags.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
            ]
            hip.hipEventElapsedTime.restype = ctypes.c_int
            hip.hipEventElapsedTime.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]

            evflags = int(os.environ.get("GEV_EVFLAGS", "0"), 0)

            def make_ev():
                e = ctypes.c_void_p()
                r = hip.hipEventCreateWithFlags(ctypes.byref(e), evflags)
                if r != 0:
                    raise RuntimeError(f"hipEventCreateWithFlags(0x{evflags:x}) rc={r}")
                return e

            rd, rc_leg = split_legs()
            gev = [[make_ev() for _ in range(3)] for _ in range(gevr)]

            def rec_ext(e):
                r = hip.hipEventRecordWithFlags(
                    e,
                    ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                    1,
                )
                if r != 0:
                    raise RuntimeError(f"hipEventRecordWithFlags rc={r}")

            def el_us(a, b):
                ms = ctypes.c_float()
                r = hip.hipEventElapsedTime(ctypes.byref(ms), a, b)
                if r != 0:
                    raise RuntimeError(f"hipEventElapsedTime rc={r}")
                return ms.value * 1000.0

            # LATE_US: rank 0 reaches every dispatch that much after the others, as
            # the last rank to arrive does in serving. Its gd then runs from the
            # last arrival to its own end -- the tail the others cannot hide.
            late_us = float(os.environ.get("LATE_US", "0") or 0)
            late_cyc = 0
            if late_us > 0:
                # torch.cuda._sleep counts device clock cycles; take the rate here.
                cal = 2_000_000
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                torch.cuda._sleep(cal)
                e0.record()
                torch.cuda._sleep(cal)
                e1.record()
                torch.cuda.synchronize()
                per_us = cal / (e0.elapsed_time(e1) * 1000.0)
                late_cyc = int(late_us * per_us)
                if rank == 0:
                    print(
                        f"[LATE] rank 0 sleeps {late_us:g} us = {late_cyc} cycles "
                        f"({per_us:.1f}/us) before every dispatch",
                        flush=True,
                    )
            gg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gg):
                for i in range(gevr):
                    if late_cyc and rank == 0:
                        torch.cuda._sleep(late_cyc)
                    rec_ext(gev[i][0])
                    rd()
                    rec_ext(gev[i][1])
                    rc_leg()
                    rec_ext(gev[i][2])
            lockstep()
            for _ in range(WARMUP):
                gg.replay()
            lockstep()
            n_gev = int(os.environ.get("GEV_N", 20))
            skip = 1 if gevr > 1 else 0
            npair = gevr - skip
            ds, cs = [], []
            for _ in range(n_gev):
                gg.replay()
                lockstep()
                ds.append(
                    sum(el_us(gev[i][0], gev[i][1]) for i in range(skip, gevr)) / npair
                )
                cs.append(
                    sum(el_us(gev[i][1], gev[i][2]) for i in range(skip, gevr)) / npair
                )
            gd_us, gc_us = sum(ds) / n_gev, sum(cs) / n_gev
            gd_lo, gd_hi = min(ds), max(ds)
            gc_lo, gc_hi = min(cs), max(cs)

            def quart(xs):
                s = sorted(xs)
                n = len(s)
                mid = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
                return mid, s[n // 4], s[(3 * n) // 4]

            gd_med, gd_p25, gd_p75 = quart(ds)
            gc_med, gc_p25, gc_p75 = quart(cs)
        d, c = (gd_us, gc_us) if gd_us > 0 else (hd, hc)
        if rank == 0 and e2e > 0:
            src = "gev" if gd_us > 0 else "periter"
            print(
                f"[E2E] mode={mode} src={src} d={d:.2f} c={c:.2f} sum={d + c:.2f} "
                f"hd={hd:.2f} hc={hc:.2f} hsum={hd + hc:.2f} "
                f"e2e={e2e:.2f} slope={slope:.2f} cost={hd + hc - e2e:.2f} "
                f"R={rep} iters={ITERS}",
                flush=True,
            )
        if rank == 0 and gd_us > 0:
            print(
                f"[GEV] mode={mode} gd={gd_us:.2f} gc={gc_us:.2f} "
                f"gsum={gd_us + gc_us:.2f} "
                f"over={gd_us + gc_us - e2e if e2e > 0 else float('nan'):.2f} "
                f"overslope={gd_us + gc_us - slope if slope > 0 else float('nan'):.2f} "
                f"gdlo={gd_lo:.2f} gdhi={gd_hi:.2f} gclo={gc_lo:.2f} gchi={gc_hi:.2f} "
                f"gdmed={gd_med:.2f} gdp25={gd_p25:.2f} gdp75={gd_p75:.2f} "
                f"gcmed={gc_med:.2f} gcp25={gc_p25:.2f} gcp75={gc_p75:.2f} "
                f"evflags=0x{evflags:x} R={gevr} N={n_gev}",
                flush=True,
            )
        return d, c, run_d, run_c

    def smi_window(label, pair_us, run_d, run_c):
        """Replay the pair under the GPU monitor and gather every rank's clocks.

        A window of its own, after the timed loop, because ITERS pairs are ~10 ms
        against a 50 ms sampling tick -- too short to sample even once. Warmup,
        graph capture and input generation are already behind us, which is what
        "do not include init in the telemetry" asks for. Nothing here is timed.

        The replay count must be IDENTICAL on every rank: these kernels barrier
        across devices, so a per-rank duration loop would leave one rank waiting
        on a peer that has stopped. It is computed on rank 0 and broadcast.
        Launches are batched between synchronizations so a 40 us pair still keeps
        the GPU busy across a tick instead of measuring the sync gap.
        """
        if not SMI_ON or pair_us <= 0:
            return None
        plan = torch.zeros(2, dtype=torch.int64)
        if rank == 0:
            batch = max(1, min(1024, int(SMI_INTERVAL * 1e6 / pair_us)))
            plan[0] = batch
            plan[1] = max(1, math.ceil(SMI_DURATION * 1e6 / (pair_us * batch)))
        dist.broadcast(plan, src=0)
        batch, rounds = int(plan[0]), int(plan[1])

        mon, err = None, None
        try:
            mon = _smi.GpuMonitor(torch.cuda.current_device(), interval_s=SMI_INTERVAL)
            mon.start()
        except Exception as e:  # noqa: BLE001 - telemetry never fails the bench
            err = f"rank {rank}: {type(e).__name__}: {e}"
        # Every rank must agree on whether the replay happens, or the ranks that
        # skip it deadlock the ones that do not.
        bad = torch.tensor([1 if err else 0])
        dist.all_reduce(bad)
        if bad.item():
            if mon is not None:
                mon.stop()
            if rank == 0:
                print(f"  [smi] disabled: {err or 'a peer rank failed'}", flush=True)
            return None

        lockstep()
        t0 = time.perf_counter()
        for _ in range(rounds):
            for _ in range(batch):
                run_d()
                run_c()
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        mon.stop()
        dist.barrier()

        want = max(1, int(SMI_DURATION / SMI_INTERVAL))
        metrics = mon.summary(start_s=t0, end_s=t1)
        inside = [s for s in mon.samples if t0 <= s["timestamp_s"] <= t1]
        # Count samples that CARRY THE CLOCK, not samples that exist. A metric
        # query that raises is swallowed so one bad read cannot stop the polling
        # thread, but the sample is still appended with only its timestamp -- so
        # counting samples would report a healthy "ok" for a rank whose clock was
        # never readable at all, which is the rank this telemetry exists to find.
        n_clk = sum(1 for s in inside if s.get("gfx_clk_mhz") is not None)
        if n_clk == 0:
            status = "no_metrics"
        elif n_clk >= max(2, want // 2):
            status = "ok"
        else:
            status = "insufficient"
        local = {
            "label": label,
            "device": torch.cuda.current_device(),
            "rank": rank,
            "interval_s": SMI_INTERVAL,
            "duration_s": t1 - t0,
            "launches": rounds * batch,
            "samples": len(inside),
            "clock_samples": n_clk,
            "sample_status": status,
            "metrics": metrics,
        }
        every = [None] * world
        dist.all_gather_object(every, local)
        if rank != 0:
            return None
        for r in every:
            _smi.emit(r)
        return every

    def case(ct, name, mode):
        """The columns that identify a point: the case arguments, aiter's order."""
        return {
            "backend": name,
            "mode": mode,
            "ep": world,
            "m": ct,  # tokens per rank, aiter's row key for problem size
            "hidden": HIDDEN,
            "topk": TOPK,
            "experts_per_rank": EPR,
            "dispatch_dtype": _DISP,
            "scale_dim": SCALE_DIM,
            "scale_type_size": SCALE_TS,
            "combine_dtype": "bf16",
            "combine_mode": COMB_MODE,
            "combine_in": COMBINE_IN,
            "data_init": INIT,
            "seed": SEED,
            "iters": ITERS,
        }

    def clocks(records):
        """Cross-rank clock columns. The MIN over ranks is the point of these:
        one throttled GPU sets the pair time for all of them, and a mean hides it.

        A rank whose clock never read is EXCLUDED from that min, so the status
        column has to say so: silently narrowing the min to the readable ranks
        would report the healthiest GPUs as if they were all of them.
        """
        if not records:
            return {}
        med = [
            r["metrics"]["gfx_clk_mhz"]["median"]
            for r in records
            if "gfx_clk_mhz" in r["metrics"]
        ]
        pwr = [
            r["metrics"]["power_w"]["median"]
            for r in records
            if "power_w" in r["metrics"]
        ]
        out = {}
        if med:
            out["gfx_clk_mhz"] = round(sum(med) / len(med), 1)
            out["gfx_clk_mhz_min"] = round(min(med), 1)
        if pwr:
            out["power_w"] = round(sum(pwr) / len(pwr), 1)
        seen = {r["sample_status"] for r in records}
        # Worst rank wins, and how many ranks the numbers above came from.
        for worst in ("no_metrics", "insufficient", "ok"):
            if worst in seen:
                break
        out["smi_status"] = worst
        out["smi_ranks"] = f"{len(med)}/{len(records)}"
        return out

    rows = []
    failures = checked = points = 0
    for ct in SWEEP:
        i_, w_, x_ = inp[:ct], wts[:ct], idx[:ct]
        s_ = scales[:ct] if SCALE_DIM else None
        route = dict(return_routing=True, max_num_inp_token_across_ranks=ct)
        for name, op in ops.items():
            points += 1
            total, buf, ok, was_checked = prime(op, ct, i_, w_, x_, s_)
            checked += was_checked
            if not ok:
                failures += 1
                # A failed point stays in the table as a row with err_msg, so a
                # gap in the sweep cannot be mistaken for a tier nobody ran.
                rows += [
                    dict(case(ct, name, mode), err_msg="correctness check failed")
                    for mode in MODES
                ]
                continue  # never report bandwidth for a kernel computing garbage

            def one_pair():
                """A layer's two all2all legs, in order, nothing in between."""
                *_, r = op.dispatch(i_, w_, s_, x_, **route)
                op.combine(buf, routing=r)

            def capture_pair():
                """One graph per leg, so the pair still alternates on replay. The
                dispatch graph rewrites the same dest_map every time and the
                combine graph was captured against that handle."""
                gd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gd):
                    *_, r_cap = op.dispatch(i_, w_, s_, x_, **route)
                lockstep()
                gc = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gc):
                    op.combine(buf, routing=r_cap)
                lockstep()
                return gd, gc

            held = [None]  # eager's combine needs the handle its dispatch produced

            def eager_d():
                *_, r = op.dispatch(i_, w_, s_, x_, **route)
                held[0] = r

            def eager_legs():
                return eager_d, lambda: op.combine(buf, routing=held[0])

            for mode in MODES:
                d_us, c_us, run_d, run_c = time_pairs(
                    mode,
                    one_pair,
                    capture_pair if mode == "graph" else eager_legs,
                    eager_legs,
                )
                got = torch.tensor(
                    [d_us, c_us, float(total), float(X[:ct].sum())],
                    dtype=torch.float64,
                )
                dist.all_reduce(got)
                n = world
                d_us_m, c_us_m = float(got[0]) / n, float(got[1]) / n
                recv_m = float(got[2]) / n
                switch_m = float(got[3]) / n
                # Bytes off one rank over that leg's time, BOTH cross-rank means,
                # so the reported bandwidth follows from the recv_tokens and us
                # this same row reports. Mixing a local byte count with a mean
                # time gave a row whose columns did not agree with each other,
                # and recv counts vary between ranks with the routing. The legs
                # differ whenever dispatch is narrower than combine.
                d_row = HIDDEN * _DISP_NBYTES + SCALE_DIM * SCALE_TS
                d_bw = recv_m * d_row / (1000**3) / (d_us_m / 1e6)
                c_row = _PUSH_WIRE if _PUSH else HIDDEN * 2
                c_bw = recv_m * c_row / (1000**3) / (c_us_m / 1e6)
                d_bus = switch_m * d_row / (1000**3) / (d_us_m / 1e6)
                c_bus = switch_m * c_row / (1000**3) / (c_us_m / 1e6)
                if rank == 0:
                    print(
                        f"  ct={ct:<5d} [{name}/{mode}] "
                        f"dispatch {got[0]/n:7.1f} us ({d_bw:6.1f} GB/s)  "
                        f"combine {got[1]/n:7.1f} us ({c_bw:6.1f} GB/s)  "
                        f"pair {(got[0]+got[1])/n:7.1f} us  recv~{got[2]/n:.0f}  "
                        f"bus dispatch {d_bus:6.1f} GB/s combine {c_bus:6.1f} GB/s "
                        f"switch~{switch_m:.0f}",
                        flush=True,
                    )
                lockstep()
                smi = smi_window(
                    f"bench_ep/dispatch_combine/backend={name}/mode={mode}"
                    f"/M={ct}/disp={_DISP}",
                    d_us_m + c_us_m,
                    run_d,
                    run_c,
                )
                lockstep()
                # The state the timed rounds left: one more checked prime.
                recheck = (
                    not (was_checked and PAIRED) or prime(op, ct, i_, w_, x_, s_)[2]
                )
                failures += not recheck
                if rank == 0:
                    rows.append(
                        dict(
                            case(ct, name, mode),
                            recv_tokens=round(recv_m),
                            dispatch_us=round(d_us_m, 2),
                            combine_us=round(c_us_m, 2),
                            pair_us=round(d_us_m + c_us_m, 2),
                            dispatch_gbps=round(d_bw, 1),
                            combine_gbps=round(c_bw, 1),
                            switch_tokens=round(switch_m),
                            dispatch_bus_gbps=round(d_bus, 1),
                            combine_bus_gbps=round(c_bus, 1),
                            verified=VERIFY_SCOPE,
                            **clocks(smi),
                            **(
                                {}
                                if recheck
                                else {"err_msg": "re-check after timing failed"}
                            ),
                        )
                    )

    if rank == 0:
        # Say how many points were verified, not just that none failed -- with
        # CHECK=0 or DISP=fp4 nothing is compared, and a skipped check is not a
        # passing one.
        # Say what was actually verified. fp4 skips the identity-expert check
        # (hip has no fp4 combine) but its dispatch bytes ARE compared.
        if _PUSH and CHECK and not _data.verifies_nothing(INIT):
            why = f" (push: dispatch bytes + {PUSH_QUANT} combine output)"
        elif _FP4:
            why = " (fp4: dispatch bytes only, combine not compared)"
        elif not CHECK:
            why = " (CHECK=0)"
        elif _data.verifies_nothing(INIT):
            why = f" ({INIT} payload: dispatch bytes only, combine check is vacuous)"
        else:
            why = ""
        print(
            f"# {'FAIL' if failures else 'PASS'}: {failures} failed, "
            f"{checked}/{points} points verified{why}"
        )
        for r, q in slower_than_larger(rows):
            print(
                f"# SLOW: ct={r['m']} [{r['backend']}/{r['mode']}] pair {r['pair_us']} us, "
                f"longer than ct={q['m']} at {q['pair_us']} us"
            )
        if JSON:
            _report.print_json_table("mori ep dispatch_combine_v2 summary", rows)
    for op in ops.values():
        op.close()
    comm.destroy()
    dist.destroy_process_group()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
