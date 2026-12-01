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
"""AsyncLL (hip backend, ccoSdma transport) correctness on one node.

A torchrun script, not a pytest file -- it needs eight ranks and a cco
communicator, like its neighbours here.

    MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=8 test_asyncll.py

Env: HIDDEN, TOPK, EPR, M, LOOP (at least 3), SHAPES to override the swept list,
TRANSPORT=sdma|lsa, QUANT (combine quant_type, default none), GRAPH_REPLAYS
(default 32; 0 skips the graph regression),
BACK_TO_BACK (rounds with no host sync, default 6; 0 skips) and TWO_OPS (layers
of the two-op interleave, default 4; 0 skips; twice as many rounds of two ops on two
streams sharing the SDMA queues).

What is checked, and why these and not more:

  * **arrival count** -- every source token routed to any expert of mine arrives
    exactly once. Top-k agnostic, so it is the check that survives a top-k the
    positional comparison cannot handle, and an orphan or duplicated slot breaks
    it. This is the invariant v1's lane-tiling regression was found with.
  * **origin decode** -- the reverse map must decode to a live (rank, token).
    It catches a slot that was allocated but never written, which the count alone
    does not: an orphan leaves the recorded origin at whatever was there before.
  * **round trip** -- an identity expert must return each token scaled by its
    number of DISTINCT destination ranks. That is the end-to-end statement, and
    it is what fails if dedup, the slot maps or the reduction disagree.
  * **received fields** -- hidden, indices and optional top-k weights match the
    source row exactly, including a zero-input rank receiving its peers' weights.

Both split and ordinary APIs run weighted -> unweighted -> weighted calls on one
op. A small graph additionally replays fresh payload/weights with a zero-input
receiver and with all ranks empty. Graph replay is checked after every call.

Three scenarios target the protocol rather than the data path:

  * **back-to-back** -- several rounds with no host sync between them, checked
    only after the last. Everything above syncs after each phase, which closes
    the windows the recv-count and combine-epoch races live in.
  * **call order** -- every out-of-order call (dispatch twice, combine twice,
    combine before dispatch, ...) is refused on the host before launching, and
    the op is usable afterwards, both by finishing the open round and by reset().
    Before the check existed these were wrong data, a GPU fault, or a hang.
  * **two ops interleaved** -- two ops, each on its own communicator, called in
    the single-stream order of a two-batch overlap, with no host sync. SDMA
    queues are process-wide, so the ops must take different queue offsets or each
    recv's drain also waits for the other op's transfers.

Segmented receive (async_ll_recv_layout; SEGMENTED=0 skips; on other transports
it only checks that "segmented" is refused and "auto" resolves to "compact") runs bf16 and fp8 with scales, the fp8 op built with
"auto": every segment holds exactly its source's tokens, every other row is
invalidated (expert, weight, scales), total_recv is the row count and
segment_counts() the per-source counts, through stride changes, shrinking counts
under one stride, a compact round on the same op, refused arguments, a stride one
rank gets wrong and a round one rank runs compact (both must be counted on every
rank); then two segmented ops in the TBO order with no host sync.

INTRANODE_KERNEL=v2_sdma builds every op intranode_kernel="v2_sdma" and runs
the compact scenarios on its one-kernel dispatch:
ordinary API only (the split calls, a segmented op and a segment_stride are
checked to be refused), the compact graph with its epoch started so the replays
cross the count trigger's 8-bit wrap and the pair trigger's 32-bit wrap, the
compact reserve cases, and one op whose rounds cross every hint threshold (one
and two copy queues per link, the pair and the streamed combine) with the epoch
moved so a streamed round's 16-bit progress tag equals an earlier one's (a
stale progress word must not pass); a hint one rank gets wrong must be counted
on every rank. Its rounds first NaN-fill the combine landing, so a reduce that
reads a row before it lands fails the round trip. Negative control, which must
FAIL: MORI_JIT_EXTRA_FLAGS=-DMORI_ASYNCLL_SYNC_NO_GATE=1 with
MORI_V2_SDMA_STREAM_MIN=0 builds and runs the streamed combine without its
progress wait. MORI_V2_SDMA_COMBINE=stream, or MORI_V2_SDMA_STREAM_MIN=0, runs every
scenario on the streamed combine; add MORI_JIT_EXTRA_FLAGS=-DMORI_ASYNCLL_SYNC_LMIN=1
so even the small shapes stream in several chunks.

The swept shapes are chosen for the two things that have actually broken:
top-k that does not divide the wavefront (64 % 6 == 4, DeepSeek-V4's shape), and
ranks that are handed no tokens at all.
"""

import copy
import os
import sys

import torch
import torch.distributed as dist
from mori.cco.communicator import Communicator
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp
from mori.ops.dispatch_combine_v2.internode_regions import asyncll_reserve_words
from mori.tensor_utils import from_gpu_ptr

# (hidden, topk, experts_per_rank, max_tokens)
_DEFAULT_SHAPES = [
    (2048, 8, 8, 32),  # small and square
    (7168, 8, 32, 128),  # the shape the bench and the tuning tables use
    (4096, 6, 48, 128),  # 64 % 6 == 4: trailing lanes alias the next warp's token
    (4096, 9, 32, 96),  # 64 % 9 == 1
    (2048, 12, 16, 64),  # 64 % 12 == 4
]


# QUANT=fp8_blockwise_1x128|fp8_blockwise_1x32 builds the shape, graph and
# back-to-back ops with the quantized combine and checks their round trips to fp8
# accuracy instead of exactly.
_QUANT = os.environ.get("QUANT", "none")
# INTRANODE_KERNEL=v2_sdma: every op built intranode_kernel="v2_sdma", the compact
# scenarios on the one-kernel dispatch, ordinary API only. Its combine is one call, so
# the compact "alias" case holds no rank between send and reduce there: it checks the
# in-place expert output only.
_SYNC = os.environ.get("INTRANODE_KERNEL", "v2") == "v2_sdma"
_SYNC_COMBINE = os.environ.get("MORI_V2_SDMA_COMBINE", "auto") if _SYNC else False


def _cfg(**kwargs):
    if _SYNC:
        kwargs["intranode_kernel"] = "v2_sdma"
    return EpDispatchCombineConfig(**kwargs)


# The split calls; under v2_sdma, which refuses them, the whole phase.
def _dispatch_send(op, *args, **kwargs):
    return (op.dispatch if _SYNC else op.dispatch_send)(*args, **kwargs)


def _dispatch_recv(op):
    if not _SYNC:
        op.dispatch_recv()


def _combine_send(op, *args, **kwargs):
    return (op.combine if _SYNC else op.combine_send)(*args, **kwargs)


def _combine_recv(op):
    if not _SYNC:
        op.combine_recv()


def _poison_combine_landing(op):
    """NaN (0xff bytes) over the combine landing. Only while no rank is in a
    combine: peers' replies land there."""
    from mori.tensor_utils import from_gpu_ptr

    name = "inter_combine_inp"
    view = from_gpu_ptr(op.arena.local_ptr(name), (op.arena.size(name),), torch.uint8)
    view.fill_(255)


def _combine_close(got, want):
    """(ok, max |diff|) of a combine result against its bf16 reference: exact
    to bf16 rounding unquantized; every row within the fp8 wire's error
    otherwise (e4m3 rounds an element by at most 1/16 of its value, so a row's
    relative error stays below 5% and its direction is kept)."""
    got, want = got.float(), want.float()
    diff = (got - want).abs().max().item() if got.numel() else 0.0
    if _QUANT == "none":
        return torch.allclose(got, want, atol=1e-2, rtol=1e-2), diff
    if not got.numel():
        return True, diff
    # A row whose reference is all zeros has to be held to exactly 0 instead: the
    # relative checks below cannot see it, since cosine_similarity returns 0 for a
    # zero vector and rel divides by the 1e-6 clamp, so such a row fails whatever
    # came back. No shape in this file produces one today; a routing with dropped
    # slots does, because a padding row combines to zero.
    zero = want.abs().amax(dim=1) == 0
    if (got[zero] != 0).any():
        return False, diff
    got, want = got[~zero], want[~zero]
    if not got.numel():
        return True, diff
    rel = (got - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(got, want, dim=1)
    return bool((rel < 0.05).all() and (cos > 0.998).all()), diff


def _shapes():
    raw = os.environ.get("SHAPES")
    if not raw:
        if "HIDDEN" in os.environ or "TOPK" in os.environ:
            return [
                (
                    int(os.environ.get("HIDDEN", "7168")),
                    int(os.environ.get("TOPK", "8")),
                    int(os.environ.get("EPR", "32")),
                    int(os.environ.get("M", "128")),
                )
            ]
        return _DEFAULT_SHAPES
    return [tuple(int(x) for x in row.split(",")) for row in raw.split(";")]


class Dist:
    def __init__(self):
        self.rank = int(os.environ["RANK"])
        self.world = int(os.environ["WORLD_SIZE"])
        if not dist.is_initialized():
            dist.init_process_group(backend="gloo")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    def bcast_uid(self, uid):
        objs = [uid if self.rank == 0 else None]
        dist.broadcast_object_list(objs, src=0)
        return objs[0]

    def allreduce_sum(self, value):
        t = torch.tensor([value], dtype=torch.int64)
        dist.all_reduce(t)
        return int(t.item())


def _routing(rank, world, m, topk, epr, dev, gen, num_tokens):
    """Random top-k over every expert, plus the per-rank token count."""
    total_experts = epr * world
    idx = torch.stack(
        [
            torch.randperm(total_experts, generator=gen, device=dev)[:topk]
            for _ in range(m)
        ]
    ).to(torch.int32)
    return idx[:num_tokens]


def _gather_inputs(x, indices, weights, world):
    """Gather actual source rows; GPU and CPU RNGs need not generate equal data."""
    local = (
        x.shape[0],
        indices.cpu(),
        x.cpu(),
        None if weights is None else weights.cpu(),
    )
    gathered = [None] * world
    dist.all_gather_object(gathered, local)
    return gathered


def _check_dispatch(
    d, out, out_indices, out_weights, total, reverse, gathered, m, epr, tag
):
    """Count, origin, and exact source-row comparisons after dispatch completes."""
    recv = int(total[0].item())
    invalid = torch.tensor([int(not 0 <= recv <= out.shape[0])], dtype=torch.int64)
    dist.all_reduce(invalid)
    if invalid.item():
        raise RuntimeError(f"{tag}: receive count outside the output capacity")

    failures = 0
    expected = sum(
        d.rank in {int(e) // epr for e in row.tolist()}
        for _, source_indices, _, _ in gathered
        for row in source_indices
    )
    if recv != expected:
        print(f"[rank {d.rank}] {tag}: recv={recv}, expected={expected}", flush=True)
        failures += 1

    origins = reverse[:recv].cpu().to(torch.int64)
    source_ranks, source_tokens = origins // m, origins % m
    bad_origin = sum(
        not (0 <= pe < d.world and 0 <= token < gathered[pe][0])
        for pe, token in zip(source_ranks.tolist(), source_tokens.tolist())
    )
    if bad_origin:
        print(f"[rank {d.rank}] {tag}: {bad_origin} invalid source origins", flush=True)
        failures += 1

    # None means the caller did not request weight transport; its output weights
    # are not defined. The next weighted call still has to replace every row.
    has_weights = gathered[d.rank][3] is not None
    actual = {"hidden": out[:recv].cpu(), "indices": out_indices[:recv].cpu()}
    if has_weights:
        actual["weights"] = out_weights[:recv].cpu()
    for pe, (source_n, source_idx, source_x, source_w) in enumerate(gathered):
        selected = (
            (source_ranks == pe) & (source_tokens >= 0) & (source_tokens < source_n)
        )
        if not selected.any().item():
            continue
        token_ids = source_tokens[selected]
        expected_fields = {
            "hidden": source_x[token_ids],
            "indices": source_idx[token_ids],
        }
        if has_weights:
            expected_fields["weights"] = source_w[token_ids]
        for field, want in expected_fields.items():
            got = actual[field][selected]
            if not torch.equal(got, want):
                bad_rows = int((got != want).any(dim=1).sum().item())
                print(
                    f"[rank {d.rank}] {tag}: recv {field} mismatch in {bad_rows} "
                    f"rows from rank {pe}",
                    flush=True,
                )
                failures += 1
    return recv, failures


def _check_arena(op, rank, tag):
    """The arena follows the op's resolved MORI_ASYNCLL_DIRECT (asyncll_regions)."""
    direct = getattr(op, "_asyncll_direct_on", False)
    if rank == 0:
        print(f"# {tag}: arena {op.arena.total_bytes} B, direct={direct}", flush=True)
    if op.arena.has("inter_combine_staging") != direct:
        return 0
    print(f"[rank {rank}] {tag}: arena does not follow direct={direct}", flush=True)
    return 1


def run_shape(d, comm, hidden, topk, epr, m, loops):
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    cfg = _cfg(
        rank=rank,
        world_size=world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        kernel_backend="hip",
        async_ll=True,
        async_ll_transport=os.environ.get("TRANSPORT", "sdma"),
        quant_type=_QUANT,
    )
    failures = 0
    with EpDispatchCombineOp(cfg, comm) as op:
        failures += _check_arena(op, rank, f"asyncll h={hidden} k={topk} m={m}")
        for it in range(loops):
            # A different token count per rank per iteration, including zero:
            # a rank with no tokens still has to publish its count or every peer
            # waits on it forever, and the per-token divisions must not divide by
            # that zero either.
            counts = [((r + it) * 7) % (m + 1) for r in range(world)]
            n = counts[rank]
            gen = torch.Generator(device=dev).manual_seed(1234 + rank * 17 + it)
            x = torch.randn(m, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
            w = torch.rand(m, topk, generator=gen, device=dev, dtype=torch.float32)
            idx_full = _routing(rank, world, m, topk, epr, dev, gen, m)
            idx, xin, win = idx_full[:n], x[:n], w[:n]

            weights = None if it % 3 == 1 else win
            gathered = _gather_inputs(xin, idx, weights, world)
            idx_cpu = gathered[rank][1]
            for split in (False,) if _SYNC else (True, False):
                api = "split" if split else "ordinary"
                tag = f"h={hidden} k={topk} it={it} api={api} weights={weights is not None}"
                dispatch = op.dispatch_send if split else op.dispatch
                out, out_weights, _, out_indices, total, routing = dispatch(
                    xin, weights, None, idx, return_routing=True
                )
                if split:
                    op.dispatch_recv()
                torch.cuda.synchronize()
                dist.barrier()
                recv, bad = _check_dispatch(
                    d,
                    out,
                    out_indices,
                    out_weights,
                    total,
                    routing.disp_tok_id_to_src_tok_id_local,
                    gathered,
                    m,
                    epr,
                    tag,
                )
                failures += bad

                combine = op.combine_send if split else op.combine
                cout, _ = combine(out[:recv].clone(), None, idx, routing=routing)
                if split:
                    op.combine_recv()
                torch.cuda.synchronize()
                dist.barrier()

                if n:
                    uniq = torch.tensor(
                        [len({int(e) // epr for e in row.tolist()}) for row in idx_cpu],
                        dtype=torch.float32,
                    )
                    want = (gathered[rank][2].float() * uniq[:, None]).to(
                        torch.bfloat16
                    )
                    got = cout[:n].cpu()
                    ok, diff = _combine_close(got, want)
                    if not ok:
                        print(
                            f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                            flush=True,
                        )
                        failures += 1

            # Asking for the weight fold has to FAIL, not return zeros: on this
            # API a non-None `weights` is a REQUEST, and AsyncLL's combine
            # payload carries no per-token metadata to fold. Every call above
            # passes None, which is how a wrong weight branch sat here unnoticed
            # until the cross-node harness -- which requests weights
            # unconditionally -- ran into it.
            #
            # The op refuses it at the call, before staging anything or touching
            # the call-order state, which is why it is safe here between rounds;
            # run_call_order checks that a refused request leaves the op usable.
            if it == 0 and not _SYNC:  # v2_sdma folds (run_sync_fold_replay)
                try:
                    _combine_send(op, out[:recv].clone(), win, idx, routing=routing)
                except NotImplementedError:
                    pass
                else:
                    print(
                        f"[rank {rank}] h={hidden} k={topk}: combine accepted a "
                        "weight-fold request it cannot serve",
                        flush=True,
                    )
                    failures += 1
    return failures


def run_graph(d, comm, empty_all, replays):
    """Small exact-data regression; all allocations precede graph replay."""
    hidden, topk, epr, m = 2048, 6, 8, 16
    n = 0 if empty_all or d.rank == 0 else m
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", d.rank)))
    cfg = _cfg(
        rank=d.rank,
        world_size=d.world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        kernel_backend="hip",
        async_ll=True,
        async_ll_transport=os.environ.get("TRANSPORT", "sdma"),
        quant_type=_QUANT,
    )
    # With at least two ranks, peers deterministically route live tokens to rank
    # zero, whose empty weights tensor has a null data_ptr on HIP.
    idx_cpu = torch.arange(n * topk, dtype=torch.int32).view(n, topk) % (d.world * epr)
    indices = idx_cpu.to(dev)
    base_x = (
        (torch.arange(n).view(n, 1) % 2)
        + (torch.arange(hidden).view(1, hidden) % 2)
        + 2 * (d.rank % 4)
        + 1
    )
    base_w = (
        torch.arange(n * topk, dtype=torch.float32).view(n, topk) + d.rank * 100000 + 1
    )
    x = torch.empty((n, hidden), dtype=torch.bfloat16, device=dev)
    weights = torch.empty((n, topk), dtype=torch.float32, device=dev)
    uniq = torch.tensor(
        [len(set((row // epr).tolist())) for row in idx_cpu],
        dtype=torch.float32,
    ).view(n, 1)
    failures = 0
    scenario = "all_zero" if empty_all else "zero_source_receives"
    with EpDispatchCombineOp(cfg, comm) as op:
        stage = op.combine_in_view()
        last = {}

        def update(generation):
            # Hidden <= 40 and at most six contributions: the identity sum is
            # <= 240 and exact in bf16. Float32 weight watermarks change on every
            # replay, even when the hidden watermark wraps after 32 generations.
            x.copy_((base_x + generation % 32).to(torch.bfloat16))
            weights.copy_(base_w + generation * 1024)

        def pair():
            out, out_weights, _, out_indices, total, routing = _dispatch_send(
                op, x, weights, None, indices, return_routing=True
            )
            _dispatch_recv(op)
            # Capture the lazy reverse-map clone after recv. Its GPU copy then
            # executes on EACH replay; reading a cached host routing snapshot
            # only after the first replay would retain the previous slot order.
            reverse = routing.disp_tok_id_to_src_tok_id_local
            stage.copy_(out)
            cout, _ = _combine_send(op, stage, routing=routing)
            _combine_recv(op)
            last.update(
                out=out,
                weights=out_weights,
                indices=out_indices,
                total=total,
                reverse=reverse,
                combined=cout,
            )

        def check(generation):
            torch.cuda.synchronize()
            dist.barrier()
            gathered = _gather_inputs(x, indices, weights, d.world)
            tag = f"graph={scenario} generation={generation}"
            recv, bad = _check_dispatch(
                d,
                last["out"],
                last["indices"],
                last["weights"],
                last["total"],
                last["reverse"],
                gathered,
                m,
                epr,
                tag,
            )
            if not empty_all and d.world > 1 and d.rank == 0 and recv == 0:
                print(
                    f"[rank 0] {tag}: zero-input rank received no peer tokens",
                    flush=True,
                )
                bad += 1
            want = (gathered[d.rank][2].float() * uniq).to(torch.bfloat16)
            got = last["combined"].cpu()
            if not (
                torch.equal(got, want)
                if _QUANT == "none"
                else _combine_close(got, want)[0]
            ):
                print(
                    f"[rank {d.rank}] {tag}: exact identity round trip failed",
                    flush=True,
                )
                bad += 1
            return bad

        if _SYNC:
            # SYNC_EPOCH_START overrides; the default crosses the 8- and 32-bit wraps.
            op.cross_device_flag.fill_(
                int(os.environ.get("SYNC_EPOCH_START", "4294967290"))
            )
            _poison_combine_landing(op)
            torch.cuda.synchronize()
            dist.barrier()
        update(0)
        pair()
        failures += check("prime")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pair()
        torch.cuda.synchronize()
        dist.barrier()
        for generation in range(1, replays + 1):
            update(generation)
            if _SYNC:  # the graph's dispatch does not touch it
                _poison_combine_landing(op)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            failures += check(generation)
        del graph
        torch.cuda.synchronize()
        dist.barrier()
    return failures


def run_back_to_back(d, comm, rounds):
    """Several rounds with NO host sync between them, every round checked after.

    Every other scenario here synchronizes and barriers after each phase, which
    is exactly what closes the windows AsyncLL's races live in: the recv-count
    slot is cleared by combine's send leg and re-armed by the next dispatch, and
    the combine epoch is published while a fast peer may already be starting the
    next round. A race in that hand-off is invisible to a test that lets every
    rank finish before anyone starts again -- the LSA count-reset bug was found
    by a benchmark, not by this file. Here ranks are free to run rounds ahead of
    each other, the way a model's layers do.

    Results are copied off the arena on the stream as each round completes, so
    nothing the next round overwrites is read late, and the host only looks once
    every round has been enqueued. Each round has different data, a different
    per-rank token count (some zero), alternates the split and ordinary APIs,
    and one round drops the weights -- the toggle the dispatch_recv weights bug
    (a0b9dfcb) lived in.
    """
    hidden, topk, epr, m = 4096, 6, 16, 64  # 64 % 6 != 0, as in the sweep
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    cfg = _cfg(
        rank=rank,
        world_size=world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        kernel_backend="hip",
        async_ll=True,
        async_ll_transport=os.environ.get("TRANSPORT", "sdma"),
        quant_type=_QUANT,
    )

    # Every round's inputs, and every rank's view of them, exist before the
    # first launch: all_gather_object is a host collective and would be a sync.
    plans = []
    for r in range(rounds):
        n = ((rank + r) * 5) % (m + 1)
        gen = torch.Generator(device=dev).manual_seed(4321 + rank * 31 + r)
        x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
        w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
        idx = _routing(rank, world, m, topk, epr, dev, gen, n)
        weights = None if r == 2 else w
        plans.append((x, weights, idx, _gather_inputs(x, idx, weights, world)))
    torch.cuda.synchronize()
    dist.barrier()

    failures = 0
    with EpDispatchCombineOp(cfg, comm) as op:
        stage = op.combine_in_view()
        kept = []
        for r, (x, weights, idx, _) in enumerate(plans):
            split = r % 2 == 0 and not _SYNC
            if split:
                out, out_w, _, out_idx, total, routing = op.dispatch_send(
                    x, weights, None, idx, return_routing=True
                )
                op.dispatch_recv()
            else:
                out, out_w, _, out_idx, total, routing = op.dispatch(
                    x, weights, None, idx, return_routing=True
                )
            # Stream-ordered copies: they run after this round's recv and before
            # the next round's dispatch can overwrite the region.
            snap = {
                "out": out.clone(),
                "weights": out_w.clone(),
                "indices": out_idx.clone(),
                "total": total.clone(),
                "reverse": routing.disp_tok_id_to_src_tok_id_local,
            }
            stage.copy_(out)  # identity expert
            if split:
                cout, _ = op.combine_send(stage, routing=routing)
                op.combine_recv()
            else:
                cout, _ = op.combine(stage, routing=routing)
            snap["combined"] = cout[: x.shape[0]].clone()
            kept.append(snap)

        torch.cuda.synchronize()
        dist.barrier()

        for r, ((x, weights, idx, gathered), snap) in enumerate(zip(plans, kept)):
            api = "split" if r % 2 == 0 and not _SYNC else "ordinary"
            tag = f"back_to_back round={r} api={api} weights={weights is not None}"
            _, bad = _check_dispatch(
                d,
                snap["out"],
                snap["indices"],
                snap["weights"],
                snap["total"],
                snap["reverse"],
                gathered,
                m,
                epr,
                tag,
            )
            failures += bad
            n = x.shape[0]
            if n:
                uniq = torch.tensor(
                    [
                        len({int(e) // epr for e in row.tolist()})
                        for row in gathered[rank][1]
                    ],
                    dtype=torch.float32,
                )
                want = (gathered[rank][2].float() * uniq[:, None]).to(torch.bfloat16)
                got = snap["combined"].cpu()
                ok, diff = _combine_close(got, want)
                if not ok:
                    print(
                        f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                        flush=True,
                    )
                    failures += 1
    return failures


def run_two_ops_interleaved(d, comm_a, comm_b, layers):
    """Two ops interleaved as single-stream TBO issues them, no host sync.

    Checks that two opted-in ops get different SDMA queues, that an op closed
    before B or one on the shared queue does not move B off the free queue,
    that LSA takes no queue, and that results stay correct. The capacities
    differ, as a TBO child's does.
    """
    hidden, topk, epr = 4096, 6, 16
    caps = (64, 32)
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    transport = os.environ.get("TRANSPORT", "sdma")

    def config(m, own_queue=True):
        return _cfg(
            rank=rank,
            world_size=world,
            hidden_dim=hidden,
            max_num_inp_token_per_rank=m,
            num_experts_per_rank=epr,
            num_experts_per_token=topk,
            data_type=torch.bfloat16,
            kernel_backend="hip",
            async_ll=True,
            async_ll_transport=transport,
            async_ll_own_sdma_queue=own_queue,
        )

    plans = []
    for k, m in enumerate(caps):
        per_op = []
        for layer in range(layers):
            n = ((rank + layer + 3 * k) * 5) % (m + 1)
            gen = torch.Generator(device=dev).manual_seed(
                9876 + rank * 31 + layer * 7 + k
            )
            x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
            w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
            idx = _routing(rank, world, m, topk, epr, dev, gen, n)
            per_op.append((x, w, idx, _gather_inputs(x, idx, w, world)))
        plans.append(per_op)
    torch.cuda.synchronize()
    dist.barrier()

    failures = 0
    op_a = EpDispatchCombineOp(config(caps[0]), comm_a)
    with EpDispatchCombineOp(config(caps[1]), comm_b) as gone:
        gone_offset = gone._sdma_queue_offset
    with EpDispatchCombineOp(config(caps[1], own_queue=False), comm_b) as shared:
        shared_offset = shared._sdma_queue_offset
    with op_a, EpDispatchCombineOp(config(caps[1]), comm_b) as op_b:
        ops = (op_a, op_b)
        num_queues = op_a._dev_comm.sdma_num_queue
        offsets = [op._sdma_queue_offset for op in ops]
        if transport == "sdma" and num_queues > 1:
            ok = offsets[0] != offsets[1] and offsets[1] == gone_offset
        else:
            ok = offsets == [0, 0]
        if not ok or shared_offset != 0:
            print(
                f"[rank {rank}] SDMA queue offsets: A/B {offsets}, closed op "
                f"{gone_offset}, shared-queue op {shared_offset}, of {num_queues} "
                f"({transport})",
                flush=True,
            )
            failures += 1
        if rank == 0:
            print(
                f"# asyncll two ops: sdma queues {num_queues}, offsets {offsets}, "
                f"closed op {gone_offset}, shared-queue op {shared_offset}",
                flush=True,
            )

        stages = [op.combine_in_view() for op in ops]
        kept = [[None] * layers for _ in ops]
        couts = [None, None]

        def send(k, layer):
            x, w, idx, _ = plans[k][layer]
            return _dispatch_send(ops[k], x, w, None, idx, return_routing=True)

        def recv_and_return(k, layer, sent):
            out, out_w, _, out_idx, total, routing = sent
            _dispatch_recv(ops[k])
            # Stream-ordered copies: they run before this op's next dispatch can
            # overwrite the region.
            kept[k][layer] = {
                "out": out.clone(),
                "weights": out_w.clone(),
                "indices": out_idx.clone(),
                "total": total.clone(),
                "reverse": routing.disp_tok_id_to_src_tok_id_local.clone(),
            }
            stages[k].copy_(out)  # identity expert
            couts[k], _ = _combine_send(ops[k], stages[k], routing=routing)

        def finish_combine(k, layer):
            _combine_recv(ops[k])
            kept[k][layer]["combined"] = couts[k][: plans[k][layer][0].shape[0]].clone()

        for layer in range(layers):
            sent_a = send(0, layer)
            if layer:
                finish_combine(1, layer - 1)
            sent_b = send(1, layer)
            recv_and_return(0, layer, sent_a)
            recv_and_return(1, layer, sent_b)
            finish_combine(0, layer)
        finish_combine(1, layers - 1)

        torch.cuda.synchronize()
        dist.barrier()

        for k, m in enumerate(caps):
            for layer, ((x, w, idx, gathered), snap) in enumerate(
                zip(plans[k], kept[k])
            ):
                tag = f"two_ops op={'AB'[k]} layer={layer}"
                _, bad = _check_dispatch(
                    d,
                    snap["out"],
                    snap["indices"],
                    snap["weights"],
                    snap["total"],
                    snap["reverse"],
                    gathered,
                    m,
                    epr,
                    tag,
                )
                failures += bad
                n = x.shape[0]
                if n:
                    uniq = torch.tensor(
                        [
                            len({int(e) // epr for e in row.tolist()})
                            for row in gathered[rank][1]
                        ],
                        dtype=torch.float32,
                    )
                    want = (gathered[rank][2].float() * uniq[:, None]).to(
                        torch.bfloat16
                    )
                    got = snap["combined"].cpu()
                    if not torch.allclose(
                        got.float(), want.float(), atol=1e-2, rtol=1e-2
                    ):
                        diff = (got.float() - want.float()).abs().max().item()
                        print(
                            f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                            flush=True,
                        )
                        failures += 1
    return failures


def run_two_streams_shared_queue(d, comm_a, comm_b, rounds, m=64, hint=None, n_max=64):
    """Two ops on the shared SDMA queues (no async_ll_own_sdma_queue), each on its own
    stream, issued back to back with no host sync: their kernels run at the same time
    and post to the same queues, which the commit chain keeps apart. `hint`
    (max_num_inp_token_across_ranks) of 512 or more with few tokens (`n_max`) gives
    v2_sdma two-queue rounds whose passes leave one queue without runs."""
    hidden, topk, epr = 4096, 6, 16
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))

    def config():
        return _cfg(
            rank=rank,
            world_size=world,
            hidden_dim=hidden,
            max_num_inp_token_per_rank=m,
            num_experts_per_rank=epr,
            num_experts_per_token=topk,
            data_type=torch.bfloat16,
            kernel_backend="hip",
            async_ll=True,
            async_ll_transport="sdma",
        )

    plans = []
    for k in range(2):
        per_op = []
        for rnd in range(rounds):
            n = ((rank + rnd + 5 * k) * 7) % (n_max + 1)
            gen = torch.Generator(device=dev).manual_seed(
                4242 + rank * 31 + rnd * 7 + k
            )
            x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
            w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
            idx = _routing(rank, world, m, topk, epr, dev, gen, n)
            per_op.append((x, w, idx, _gather_inputs(x, idx, w, world)))
        plans.append(per_op)
    torch.cuda.synchronize()
    dist.barrier()

    failures = 0
    streams = [torch.cuda.Stream(device=dev) for _ in range(2)]
    kept = [[None] * rounds for _ in range(2)]
    with (
        EpDispatchCombineOp(config(), comm_a) as op_a,
        EpDispatchCombineOp(config(), comm_b) as op_b,
    ):
        ops = (op_a, op_b)
        offsets = [op._sdma_queue_offset for op in ops]
        if offsets != [0, 0]:
            print(f"[rank {rank}] two streams: queue offsets {offsets}", flush=True)
            failures += 1
        for st in streams:
            st.wait_stream(torch.cuda.current_stream())
        for rnd in range(rounds):
            for k in range(2):
                x, w, idx, _ = plans[k][rnd]
                with torch.cuda.stream(streams[k]):
                    out, out_w, _, out_idx, total, routing = ops[k].dispatch(
                        x,
                        w,
                        None,
                        idx,
                        return_routing=True,
                        max_num_inp_token_across_ranks=hint,
                    )
                    snap = {
                        "out": out.clone(),
                        "weights": out_w.clone(),
                        "indices": out_idx.clone(),
                        "total": total.clone(),
                        "reverse": routing.disp_tok_id_to_src_tok_id_local.clone(),
                    }
                    stage = ops[k].combine_in_view()
                    stage.copy_(out)  # identity expert
                    cout, _ = ops[k].combine(stage, routing=routing)
                    snap["combined"] = cout[: x.shape[0]].clone()
                    kept[k][rnd] = snap
        torch.cuda.synchronize()
        dist.barrier()

    for k in range(2):
        for rnd, ((x, w, idx, gathered), snap) in enumerate(zip(plans[k], kept[k])):
            tag = f"two_streams op={'AB'[k]} round={rnd}"
            _, bad = _check_dispatch(
                d,
                snap["out"],
                snap["indices"],
                snap["weights"],
                snap["total"],
                snap["reverse"],
                gathered,
                m,
                epr,
                tag,
            )
            failures += bad
            if x.shape[0]:
                uniq = torch.tensor(
                    [
                        len({int(e) // epr for e in row.tolist()})
                        for row in gathered[rank][1]
                    ],
                    dtype=torch.float32,
                )
                want = (gathered[rank][2].float() * uniq[:, None]).to(torch.bfloat16)
                got = snap["combined"].cpu()
                if not torch.allclose(got.float(), want.float(), atol=1e-2, rtol=1e-2):
                    diff = (got.float() - want.float()).abs().max().item()
                    print(
                        f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                        flush=True,
                    )
                    failures += 1
    return failures


def run_call_order(d, comm):
    """Every out-of-order call raises before launching, and reset() recovers.

    AsyncLL's signal slots couple one call to the next, so an unpaired call does
    not fail where it is made: it leaves state a LATER round misreads. Measured
    by the reviewer of #768 before the host check existed --

        dispatch twice        wrong recv counts (560 vs 548), wrong combine output
        dispatch_send twice   slot counter past the per-PE stride
        combine twice         every GPU faulted (a ~2^64-byte SDMA copy)

    so each sequence here must be refused on the HOST, as a RuntimeError, before
    any kernel runs. The refusal is deterministic and identical on every rank,
    which is what keeps this collective-safe: no rank launches a half that its
    peers declined.

    Then a refused call has to leave the op usable. Two ways back are checked:
    finishing the round that was legally in progress, and reset() -- which the
    error message names -- followed by a fully verified round.
    """
    hidden, topk, epr, m = 2048, 8, 8, 32
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    cfg = _cfg(
        rank=rank,
        world_size=world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        kernel_backend="hip",
        async_ll=True,
        async_ll_transport=os.environ.get("TRANSPORT", "sdma"),
        quant_type=_QUANT,
    )
    gen = torch.Generator(device=dev).manual_seed(777 + rank)
    x = torch.randn(m, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
    w = torch.rand(m, topk, generator=gen, device=dev, dtype=torch.float32)
    idx = _routing(rank, world, m, topk, epr, dev, gen, m)
    gathered = _gather_inputs(x, idx, w, world)

    failures = 0

    def lockstep():
        torch.cuda.synchronize()
        dist.barrier()

    def refused(tag, fn, kind=RuntimeError):
        nonlocal failures
        try:
            fn()
        except kind:
            return
        except Exception as e:  # the wrong refusal is a failure too
            print(
                f"[rank {rank}] order {tag}: raised {type(e).__name__}: {e}", flush=True
            )
        else:
            print(f"[rank {rank}] order {tag}: was accepted", flush=True)
        failures += 1

    def verified_round(tag):
        nonlocal failures
        out, out_w, _, out_idx, total, routing = op.dispatch(
            x, w, None, idx, return_routing=True
        )
        lockstep()
        recv, bad = _check_dispatch(
            d,
            out,
            out_idx,
            out_w,
            total,
            routing.disp_tok_id_to_src_tok_id_local,
            gathered,
            m,
            epr,
            f"order {tag}",
        )
        failures += bad
        op.combine(out[:recv].clone(), routing=routing)
        lockstep()

    with EpDispatchCombineOp(cfg, comm) as op:
        # Idle: nothing to receive or combine.
        refused("combine before dispatch", lambda: op.combine(x, routing=None))
        refused(
            "combine_send before dispatch", lambda: op.combine_send(x, routing=None)
        )
        refused("combine_recv while idle", op.combine_recv)
        refused("dispatch_recv while idle", op.dispatch_recv)
        # Refused for its ARGUMENTS rather than its order: nothing launched, so
        # the state must not move either, or the verified round below would be
        # refused as a second dispatch.
        over = torch.zeros(m + 1, hidden, dtype=torch.bfloat16, device=dev)
        refused(
            "dispatch over capacity",
            lambda: op.dispatch(over, w, None, idx),
            kind=ValueError,
        )
        refused(
            "snapshot on async_ll",
            lambda: op.dispatch(x, w, None, idx, return_routing=True, snapshot=True),
            kind=ValueError,
        )
        verified_round("first round after refusals")

        # dispatch() already ran its recv half.
        *_, routing = op.dispatch(x, w, None, idx, return_routing=True)
        lockstep()
        refused("dispatch twice", lambda: op.dispatch(x, w, None, idx))
        refused(
            "dispatch_send after dispatch", lambda: op.dispatch_send(x, w, None, idx)
        )
        refused("dispatch_recv after dispatch()", op.dispatch_recv)
        # A refused weight-fold request must not advance the state either.
        refused(
            "combine weight fold",
            lambda: op.combine_send(x, w, idx, routing=routing),
            kind=NotImplementedError,
        )
        op.combine_send(op.combine_in_view(), routing=routing)
        refused("combine_send twice", lambda: op.combine_send(x, routing=routing))
        refused("dispatch while combining", lambda: op.dispatch(x, w, None, idx))
        op.combine_recv()
        lockstep()
        refused("combine twice", lambda: op.combine(x, routing=routing))
        refused("combine_recv twice", op.combine_recv)

        op.dispatch_send(x, w, None, idx)
        refused("dispatch_send twice", lambda: op.dispatch_send(x, w, None, idx))
        refused("combine before dispatch_recv", lambda: op.combine(x, routing=routing))
        op.dispatch_recv()
        lockstep()
        # Leave this round unfinished and recover the way the error says to. The
        # dispatch is complete on every rank (recv waits for every peer's count),
        # so nothing is still in flight into the arena reset() is about to zero.
        refused("dispatch with a round open", lambda: op.dispatch(x, w, None, idx))
        op.reset()
        lockstep()
        verified_round("after reset")
        verified_round("second round after reset")
    return failures


# --- segmented receive (async_ll_recv_layout) ---------------------------------


def _seg_config(d, hidden, topk, epr, m, layout, fp8, own_queue=False):
    """An SDMA AsyncLL op with the segmented layout ("segmented" or "auto"); fp8
    adds MXFP8-like scales (one e8m0 byte per 32 elements), the layout sglang
    dispatches."""
    extra = {}
    if fp8:
        extra.update(
            dispatch_data_type=torch.float8_e4m3fn,
            combine_data_type=torch.bfloat16,
            scale_dim=hidden // 32,
            scale_type_size=1,
        )
    if own_queue:
        extra["async_ll_own_sdma_queue"] = True
    return _cfg(
        rank=d.rank,
        world_size=d.world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        kernel_backend="hip",
        async_ll=True,
        async_ll_transport="sdma",
        async_ll_recv_layout=layout,
        **extra,
    )


def _seg_inputs(d, dev, n, hidden, topk, epr, m, fp8, seed, weighted=True):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
    if fp8:
        x = x.to(torch.float8_e4m3fn)
    w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
    idx = _routing(d.rank, d.world, m, topk, epr, dev, gen, n)
    scales = None
    if fp8:
        scales = torch.randint(
            0, 255, (n, hidden // 32), generator=gen, device=dev, dtype=torch.uint8
        )
    weights = w if weighted else None
    # (rows, indices, hidden as bytes, weights, scales, hidden as float32): bytes
    # because CPU torch has few fp8 kernels.
    local = (
        n,
        idx.cpu(),
        _seg_bytes(x).cpu(),
        None if weights is None else weights.cpu(),
        None if scales is None else scales.cpu(),
        x.float().cpu(),
    )
    gathered = [None] * d.world
    dist.all_gather_object(gathered, local)
    return x, weights, scales, idx, gathered


def _seg_bytes(t):
    return t.contiguous().view(torch.uint8)


def _seg_check_dispatch(d, snap, stride, gathered, m, epr, tag):
    """The segment layout: rows [s*S, s*S + n_s) are exactly the tokens rank s
    routed here (any order), field for field, and every other row of the segment
    points at the next rank's first expert with weight 0, zeroed scales and
    reverse entry -1. total_recv is the row count, world_size * S, and
    snap["counts"] (segment_counts()) holds each segment's live rows."""
    world, rows = d.world, d.world * stride
    failures = 0

    def fail(msg):
        nonlocal failures
        print(f"[rank {d.rank}] {tag}: {msg}", flush=True)
        failures += 1

    for name in ("out", "indices", "weights"):
        if snap[name].shape[0] != rows:
            fail(f"{name} has {snap[name].shape[0]} rows, want {rows}")
            return failures
    reverse = snap["reverse"][:rows].cpu().to(torch.int64)
    hidden = _seg_bytes(snap["out"].cpu())
    indices, weights = snap["indices"].cpu(), snap["weights"].cpu()
    scales = None if snap["scales"] is None else _seg_bytes(snap["scales"].cpu())
    invalid_expert = (d.rank + 1) % world * epr
    has_weights = gathered[d.rank][3] is not None
    total = 0
    for s, (src_n, src_idx, src_x, src_w, src_s, _) in enumerate(gathered):
        want = sorted(
            t
            for t in range(src_n)
            if d.rank in {int(e) // epr for e in src_idx[t].tolist()}
        )
        total += len(want)
        seg = reverse[s * stride : (s + 1) * stride]
        n_s = int((seg >= 0).sum().item())
        if n_s and not bool((seg[:n_s] >= 0).all()):
            fail(f"segment {s}: live rows are not a prefix")
            continue
        origin = seg[:n_s]
        toks = (origin % m).tolist()
        if bool((origin // m != s).any()) or sorted(toks) != want:
            fail(
                f"segment {s}: {n_s} rows with origins {sorted(toks)[:8]}..., want {len(want)}"
            )
            continue
        live = slice(s * stride, s * stride + n_s)
        expect = {
            "hidden": (hidden[live], src_x[toks]),
            "indices": (indices[live], src_idx[toks]),
        }
        if has_weights:
            expect["weights"] = (weights[live], src_w[toks])
        if scales is not None:
            n_scale = src_s.shape[1]
            expect["scales"] = (scales[live][:, :n_scale], src_s[toks])
        for field, (got, ref) in expect.items():
            if n_s and not torch.equal(got, ref):
                fail(f"segment {s}: {field} mismatch")
        dead = slice(s * stride + n_s, (s + 1) * stride)
        if not bool((indices[dead] == invalid_expert).all()):
            fail(f"segment {s}: empty rows not pointed at expert {invalid_expert}")
        if not bool((weights[dead] == 0).all()):
            fail(f"segment {s}: empty rows have nonzero weights")
        if scales is not None and not bool((scales[dead] == 0).all()):
            fail(f"segment {s}: empty rows have nonzero scales")
        if snap.get("counts") is not None and int(snap["counts"][s]) != len(want):
            fail(f"segment_counts()[{s}]={int(snap['counts'][s])}, want {len(want)}")
    recv = int(snap["total"][0].item())
    if recv != rows:
        fail(f"total_recv={recv}, want the row count {rows} ({total} live)")
    return failures


def _seg_identity_expert(op, out, reverse, rows, separate=False):
    """Write the identity expert's output in the segment layout, empty rows NaN so
    a combine that reads one cannot pass. separate=True returns a tensor of its
    own (combine must then stage it into the arena)."""
    stage = op.combine_in_view()
    target = torch.empty_like(stage) if separate else stage
    target.copy_(out.to(target.dtype))
    target[reverse[:rows] < 0] = float("nan")
    return target


def _seg_check_combine(d, combined, gathered, epr, tag):
    n = gathered[d.rank][0]
    if not n:
        return 0
    uniq = torch.tensor(
        [len({int(e) // epr for e in row.tolist()}) for row in gathered[d.rank][1]],
        dtype=torch.float32,
    )
    want = gathered[d.rank][5] * uniq[:, None]
    got = combined[:n].cpu().float()
    if not torch.allclose(got, want, atol=1e-2, rtol=1e-2):
        diff = (got - want).abs().max().item()
        print(f"[rank {d.rank}] {tag}: combine max |diff| {diff:.4f}", flush=True)
        return 1
    return 0


def _seg_flags(d, op, tag, want=0):
    flags = op.segment_error_flags(clear=True)
    if (flags != 0) != (want != 0) or (want and not flags & want):
        print(
            f"[rank {d.rank}] {tag}: segment error flags {flags}, want {want}",
            flush=True,
        )
        return 1
    return 0


def _seg_shape():
    """(hidden, topk, epr, m) of the segmented scenarios; SEG_SHAPE=h,k,e,m overrides."""
    raw = os.environ.get("SEG_SHAPE")
    return tuple(int(x) for x in raw.split(",")) if raw else (4096, 6, 16, 64)


def run_segmented(d, comm, layout, fp8):
    """One op, rounds checked one at a time: strides that are exact, the full
    capacity, and change between rounds; a round whose counts shrink under the
    same stride (the previous round's rows must be invalidated); a compact round
    in between on the same op; both APIs; refused arguments; and a stride that one
    rank gets wrong and a round one rank runs compact, which every rank must
    flag."""
    hidden, topk, epr, m = _seg_shape()
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    # (per-rank counts, stride or None for a compact round, weighted, split API)
    base = [((r * 7) % (m // 2)) + (r % 3 == 0) * 5 for r in range(world)]
    base[world // 2] = 0  # a rank with nothing to send still receives
    full = [min(m, c * 2 + 1) for c in base]
    small = [c // 3 for c in full]
    rounds = [
        (base, max(max(base), 1), True, True),
        (full, m, True, False),
        (small, m, False, True),
        (base, max(base) + 5, True, False),
        (small, None, True, True),
        (full, max(full), True, True),
    ]
    failures = 0
    with EpDispatchCombineOp(
        _seg_config(d, hidden, topk, epr, m, layout, fp8), comm
    ) as op:
        if op.cfg.async_ll_recv_layout != "segmented":
            print(
                f"[rank {rank}] seg {layout!r}: resolved to "
                f"{op.cfg.async_ll_recv_layout!r} on a supported config",
                flush=True,
            )
            return 1
        failures += _check_arena(op, rank, f"seg {layout!r} fp8={fp8}")
        level = layout
        for r, (counts, stride, weighted, split) in enumerate(rounds):
            n = counts[rank]
            x, weights, scales, idx, gathered = _seg_inputs(
                d, dev, n, hidden, topk, epr, m, fp8, 2468 + rank * 13 + r, weighted
            )
            tag = (
                f"seg level={level} fp8={fp8} round={r} stride={stride} "
                f"api={'split' if split else 'ordinary'} weights={weighted}"
            )
            dispatch = op.dispatch_send if split else op.dispatch
            sent = dispatch(
                x, weights, scales, idx, return_routing=True, segment_stride=stride
            )
            if split:
                op.dispatch_recv()
            out, out_w, out_s, out_idx, total, routing = sent
            reverse = routing.disp_tok_id_to_src_tok_id_local
            torch.cuda.synchronize()
            dist.barrier()
            if stride is None:
                recv, bad = _check_dispatch(
                    d,
                    _seg_bytes(out),
                    out_idx,
                    out_w,
                    total,
                    reverse,
                    [g[:4] for g in gathered],
                    m,
                    epr,
                    tag,
                )
                failures += bad
                expert = out[:recv].to(torch.bfloat16)
            else:
                snap = dict(
                    out=out,
                    weights=out_w,
                    scales=out_s,
                    indices=out_idx,
                    total=total,
                    reverse=reverse,
                    counts=op.segment_counts().cpu(),
                )
                failures += _seg_check_dispatch(d, snap, stride, gathered, m, epr, tag)
                expert = _seg_identity_expert(
                    op, out, reverse, world * stride, separate=(r == 3)
                )
            combine = op.combine_send if split else op.combine
            cout, _ = combine(expert, routing=routing)
            if split:
                op.combine_recv()
            torch.cuda.synchronize()
            dist.barrier()
            failures += _seg_check_combine(d, cout, gathered, epr, tag)
            failures += _seg_flags(d, op, tag)

        # Refused on the host before any launch; the op stays usable.
        def refused(what, fn):
            nonlocal failures
            try:
                fn()
            except ValueError:
                return
            print(f"[rank {rank}] seg level={level}: {what} was accepted", flush=True)
            failures += 1

        counts = base
        n = counts[rank]
        x, weights, scales, idx, gathered = _seg_inputs(
            d, dev, n, hidden, topk, epr, m, fp8, 97531 + rank, True
        )
        # A stride below some rank's tokens is not refused (a host error on that
        # rank alone would leave the others waiting in the receive). Every rank
        # runs the round; a rank with more rows for a peer than the stride drops
        # the rest and counts an overflow, the others stay clean, nobody hangs.
        small = max(1, max(counts) // 2)
        dest = (idx.long() // epr).cpu()
        rows_per_dest = [int((dest == pe).any(dim=1).sum()) for pe in range(world)]
        want = 1 if max(rows_per_dest, default=0) > small else 0
        # Exactly one overflow per overrun peer (self included), whichever pass counts it.
        want_overflow = sum(r > small for r in rows_per_dest)
        overflow0 = op.segment_error_counts()[0]
        *_, routing = op.dispatch(
            x, weights, scales, idx, return_routing=True, segment_stride=small
        )
        op.combine(op.combine_in_view(), routing=routing)
        torch.cuda.synchronize()
        dist.barrier()
        overflow = op.segment_error_counts()[0] - overflow0
        flags = op.segment_error_flags(clear=True)
        if flags != want or overflow != want_overflow:
            print(
                f"[rank {rank}] seg level={level}: stride {small} under rows "
                f"{rows_per_dest}: flags {flags}, want {want}; overflows "
                f"{overflow}, want {want_overflow}",
                flush=True,
            )
            failures += 1
        refused(
            "stride above the capacity",
            lambda: op.dispatch(x, weights, scales, idx, segment_stride=m + 1),
        )
        stride = max(counts)
        *_, routing = op.dispatch(
            x, weights, scales, idx, return_routing=True, segment_stride=stride
        )
        refused(
            "combine with the compact row count",
            lambda: op.combine(op.combine_in_view()[: stride - 1], routing=routing),
        )
        op.combine(op.combine_in_view(), routing=routing)
        torch.cuda.synchronize()
        dist.barrier()
        failures += _seg_flags(d, op, f"seg level={level} after refusals")

        # Rank 0 alone uses a wider stride. Every offset stays inside the buffers
        # (both strides are within the capacity), so the round only computes
        # garbage, and every rank must say so.
        wrong = stride + (8 if rank == 0 else 0)
        *_, routing = op.dispatch(
            x, weights, scales, idx, return_routing=True, segment_stride=wrong
        )
        op.combine(op.combine_in_view(), routing=routing)
        torch.cuda.synchronize()
        dist.barrier()
        failures += _seg_flags(d, op, f"seg level={level} stride mismatch", want=2)

        # Rank 0 alone runs the round compact (as a rank in a CUDA-graph round
        # would): it reads segmented landings with the compact layout and its
        # peers read its compact landing as segments. Every rank must count it,
        # rank 0 included.
        _, mismatch0 = op.segment_error_counts()
        compact = rank == 0
        sent = op.dispatch(
            x,
            weights,
            scales,
            idx,
            return_routing=True,
            segment_stride=None if compact else stride,
        )
        if compact:
            recv = int(sent[4][0].item())
            op.combine(sent[0][:recv].to(torch.bfloat16), routing=sent[5])
        else:
            op.combine(op.combine_in_view(), routing=sent[5])
        torch.cuda.synchronize()
        dist.barrier()
        tag = f"seg level={level} mode mismatch"
        if op.segment_error_counts()[1] <= mismatch0:
            print(f"[rank {rank}] {tag}: mismatch counter did not move", flush=True)
            failures += 1
        failures += _seg_flags(d, op, tag, want=2)

        # And the next round is clean again.
        sent = op.dispatch(
            x, weights, scales, idx, return_routing=True, segment_stride=stride
        )
        reverse = sent[5].disp_tok_id_to_src_tok_id_local
        torch.cuda.synchronize()
        dist.barrier()
        snap = dict(
            out=sent[0],
            weights=sent[1],
            scales=sent[2],
            indices=sent[3],
            total=sent[4],
            reverse=reverse,
            counts=op.segment_counts().cpu(),
        )
        tag = f"seg level={level} after mismatch"
        failures += _seg_check_dispatch(d, snap, stride, gathered, m, epr, tag)
        expert = _seg_identity_expert(op, sent[0], reverse, world * stride)
        cout, _ = op.combine(expert, routing=sent[5])
        torch.cuda.synchronize()
        dist.barrier()
        failures += _seg_check_combine(d, cout, gathered, epr, tag)
        failures += _seg_flags(d, op, tag)

        # reset() zeroes the device counters, so the flags' baseline must restart
        # with them: a mismatch right after a reset is flagged, not hidden until
        # the counters climb past the old baseline.
        op.reset()
        torch.cuda.synchronize()
        dist.barrier()
        tag = f"seg level={level} mismatch after reset"
        if op.segment_error_counts() != (0, 0):
            print(
                f"[rank {rank}] {tag}: counters {op.segment_error_counts()} after reset",
                flush=True,
            )
            failures += 1
        *_, routing = op.dispatch(
            x, weights, scales, idx, return_routing=True, segment_stride=wrong
        )
        op.combine(op.combine_in_view(), routing=routing)
        torch.cuda.synchronize()
        dist.barrier()
        failures += _seg_flags(d, op, tag, want=2)
    return failures


def run_segmented_two_ops(d, comm_a, comm_b, layers, fp8):
    """Two segmented ops (A built "segmented", B "auto") in the
    single-stream TBO order of run_two_ops_interleaved, no host sync, a different
    stride per op and per layer and counts that shrink under an unchanged stride."""
    hidden, topk, epr = 4096, 6, 16
    caps = (64, 48)
    modes = ("segmented", "auto")
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))

    plans = []
    for k, m in enumerate(caps):
        per_op = []
        for layer in range(layers):
            if layer % 2 == 0:
                counts = [((r + layer + 3 * k) * 5) % (m + 1) for r in range(world)]
                stride = min(m, max(max(counts), 1) + (layer % 3) * 4)
            else:
                # Half the rows under the previous layer's stride.
                counts = [c // 2 for c in counts]
            n = counts[rank]
            x, w, s, idx, gathered = _seg_inputs(
                d, dev, n, hidden, topk, epr, m, fp8, 13579 + rank * 31 + layer * 7 + k
            )
            per_op.append((x, w, s, idx, gathered, stride))
        plans.append(per_op)
    torch.cuda.synchronize()
    dist.barrier()

    failures = 0
    cfgs = [
        _seg_config(d, hidden, topk, epr, m, mode, fp8, own_queue=True)
        for m, mode in zip(caps, modes)
    ]
    op_a = EpDispatchCombineOp(cfgs[0], comm_a)
    with op_a, EpDispatchCombineOp(cfgs[1], comm_b) as op_b:
        ops = (op_a, op_b)
        kept = [[None] * layers for _ in ops]
        couts = [None, None]

        def send(k, layer):
            x, w, s, idx, _, stride = plans[k][layer]
            return ops[k].dispatch_send(
                x, w, s, idx, return_routing=True, segment_stride=stride
            )

        def recv_and_return(k, layer, sent):
            out, out_w, out_s, out_idx, total, routing = sent
            ops[k].dispatch_recv()
            reverse = routing.disp_tok_id_to_src_tok_id_local.clone()
            kept[k][layer] = {
                "out": out.clone(),
                "weights": out_w.clone(),
                "scales": None if out_s is None else out_s.clone(),
                "indices": out_idx.clone(),
                "total": total.clone(),
                "reverse": reverse,
                "counts": ops[k].segment_counts().clone(),
            }
            stride = plans[k][layer][-1]
            expert = _seg_identity_expert(ops[k], out, reverse, world * stride)
            couts[k], _ = ops[k].combine_send(expert, routing=routing)

        def finish_combine(k, layer):
            ops[k].combine_recv()
            kept[k][layer]["combined"] = couts[k][: plans[k][layer][0].shape[0]].clone()

        for layer in range(layers):
            sent_a = send(0, layer)
            if layer:
                finish_combine(1, layer - 1)
            sent_b = send(1, layer)
            recv_and_return(0, layer, sent_a)
            recv_and_return(1, layer, sent_b)
            finish_combine(0, layer)
        finish_combine(1, layers - 1)

        torch.cuda.synchronize()
        dist.barrier()
        for k, m in enumerate(caps):
            for layer in range(layers):
                *_, gathered, stride = plans[k][layer]
                snap = kept[k][layer]
                tag = f"seg two_ops op={'AB'[k]} layer={layer} stride={stride}"
                failures += _seg_check_dispatch(d, snap, stride, gathered, m, epr, tag)
                failures += _seg_check_combine(d, snap["combined"], gathered, epr, tag)
            failures += _seg_flags(d, ops[k], f"seg two_ops op={'AB'[k]}")
    return failures


def run_segmented_refused(d, comm):
    """The segmented layout needs the SDMA transport on one node; elsewhere
    "segmented" is refused and "auto" resolves to "compact"."""
    failures = 0
    try:
        cfg = _seg_config(d, 2048, 8, 8, 32, "segmented", False)
        cfg.async_ll_transport = os.environ.get("TRANSPORT", "sdma")
        EpDispatchCombineOp(cfg, comm).close()
    except ValueError:
        pass
    else:
        print(
            f"[rank {d.rank}] segmented accepted where it must be refused",
            flush=True,
        )
        failures += 1
    cfg = _seg_config(d, 2048, 8, 8, 32, "auto", False)
    cfg.async_ll_transport = os.environ.get("TRANSPORT", "sdma")
    with EpDispatchCombineOp(cfg, comm) as op:
        if op.cfg.async_ll_recv_layout != "compact":
            print(
                f"[rank {d.rank}] segmented 'auto' resolved to "
                f"{op.cfg.async_ll_recv_layout!r} where it is unsupported",
                flush=True,
            )
            failures += 1
    return failures


# --- compact reserve (MORI_ASYNCLL_COMPACT_RESERVE) ---------------------------
#
# The default compact receive on gfx950: each source reserves its rows' range in every
# receiver's views and the copy engines place them there. Inputs come from CPU generators
# seeded by (rank, round), so every rank rebuilds every source's rows without a collective,
# and the "alias" case can run its rounds with no barrier between them.
_RES_HIDDEN, _RES_TOPK, _RES_EPR, _RES_M = 2048, 8, 8, 64


def _res_inputs(rank, rnd, world, n, fp8):
    g = torch.Generator().manual_seed(9001 + 131 * rnd + rank)
    x = torch.randn(_RES_M, _RES_HIDDEN, generator=g)
    idx = torch.stack(
        [
            torch.randperm(_RES_EPR * world, generator=g)[:_RES_TOPK]
            for _ in range(_RES_M)
        ]
    ).to(torch.int32)
    sc = None
    if fp8:
        x = (x * 0.1).to(torch.float8_e4m3fn)
        sc = torch.randint(0, 255, (_RES_M, _RES_HIDDEN // 32), generator=g).to(
            torch.uint8
        )
    else:
        x = x.to(torch.bfloat16)
    return x[:n], idx[:n], None if sc is None else sc[:n]


def _res_bits(t):
    # Bytes per row: recv_scales() is an int32 view of the same bytes the source passes.
    return t.contiguous().view(torch.uint8)


def _res_check_dispatch(d, srcs, out, out_idx, out_sc, total, reverse, cap, tag):
    """total_recv == min(demand, cap); rows [0, total) a dense prefix of distinct,
    decodable origins, each row's hidden, indices (and scales) its source's."""
    recv = int(total[0].item())
    demand = sum(int(((s[1] // _RES_EPR) == d.rank).any(dim=1).sum()) for s in srcs)
    bad = 0
    if recv != min(demand, cap):
        print(f"[rank {d.rank}] {tag}: total_recv {recv}, demand {demand}, cap {cap}")
        bad += 1
    rev = reverse[:recv].cpu().long()
    if len(set(rev.tolist())) != recv:
        print(f"[rank {d.rank}] {tag}: duplicate origins", flush=True)
        bad += 1
    src, tok = rev // _RES_M, rev % _RES_M
    o, oi = _res_bits(out[:recv].cpu()), out_idx[:recv].cpu()
    osc = None if out_sc is None else out_sc[:recv].cpu()
    for s in range(d.world):
        rows = (src == s).nonzero().flatten()
        if not rows.numel():
            continue
        x, idx, sc = srcs[s]
        t = tok[rows]
        if int(t.max()) >= x.shape[0] or not bool(
            ((idx[t] // _RES_EPR) == d.rank).any(dim=1).all()
        ):
            print(f"[rank {d.rank}] {tag}: rows from rank {s} with a bad origin")
            bad += 1
            continue
        same = torch.equal(o[rows], _res_bits(x[t])) and torch.equal(oi[rows], idx[t])
        if sc is not None:
            same = same and torch.equal(_res_bits(osc[rows]), _res_bits(sc[t]))
        if not same:
            print(f"[rank {d.rank}] {tag}: rows from rank {s} differ", flush=True)
            bad += 1
    bad += int((src >= d.world).any())
    return recv, rev, bad


def run_compact_reserve(d, comm, case):
    """order: rounds with skewed starts, so reservations land out of rank order, and the
    combine must still use each source's base. cap: a receive cap below demand; rows past
    it are dropped from the round trip, and one rank sends nothing in odd rounds. fp8: fp8 dispatch with scale rows. alias: the
    expert output is the recv view itself (no clone) and rounds run with no barrier while
    some ranks hold their combine_recv back, so peers start the next dispatch first."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    fp8 = case == "fp8"
    cfg = _seg_config(d, _RES_HIDDEN, _RES_TOPK, _RES_EPR, _RES_M, "compact", fp8)
    if case == "cap":
        cfg.max_total_recv_tokens = world * _RES_M // 4
    failures, out_of_order = 0, 0
    with EpDispatchCombineOp(cfg, comm) as op:
        if not getattr(op, "_reserve_on", lambda: False)():
            return 0, None
        cap = cfg.effective_max_recv
        rounds = 6
        # Every round's inputs up front: in "alias" no host work may sit between rounds.
        # cap: rank 1 has no tokens in odd rounds (it never reserves).
        counts_all = [
            [
                (
                    ((r + rnd) * 23) % (_RES_M + 1)
                    if case == "alias"
                    else 0 if (case == "cap" and r == 1 and rnd % 2) else _RES_M
                )
                for r in range(world)
            ]
            for rnd in range(rounds)
        ]
        srcs_all = [
            [_res_inputs(r, rnd, world, counts_all[rnd][r], fp8) for r in range(world)]
            for rnd in range(rounds)
        ]
        mine_all = [
            tuple(t if t is None else t.to(dev) for t in srcs_all[rnd][rank])
            for rnd in range(rounds)
        ]
        hold = 0
        if case == "alias":
            # ~300 ms of GPU sleep, far past a peer's turnaround to its next dispatch.
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            ev[0].record()
            torch.cuda._sleep(1_000_000)
            ev[1].record()
            torch.cuda.synchronize()
            hold = int(300_000 / max(ev[0].elapsed_time(ev[1]) * 1000, 1.0) * 1_000_000)
        for rnd in range(rounds):
            counts, srcs = counts_all[rnd], srcs_all[rnd]
            x, idx, sc = mine_all[rnd]
            tag = f"compact reserve {case} round={rnd}"
            if case != "alias":
                torch.cuda.synchronize()
                dist.barrier()
                # Higher ranks start first, so they reserve first.
                torch.cuda._sleep((world - 1 - rank) * 200000)
            out, _, out_sc, out_idx, total, routing = _dispatch_send(
                op, x, None, sc, idx, return_routing=True
            )
            _dispatch_recv(op)
            torch.cuda.synchronize()
            recv, rev, bad = _res_check_dispatch(
                d,
                srcs,
                out,
                out_idx,
                out_sc if fp8 else None,
                total,
                routing.disp_tok_id_to_src_tok_id_local,
                cap,
                tag,
            )
            failures += bad
            counts_by_src = [int((rev // _RES_M == s).sum()) for s in range(world)]
            bases = op._reserve_bases().cpu().tolist()
            prefix = [sum(counts_by_src[:s]) for s in range(world)]
            if any(counts_by_src[s] and bases[s] != prefix[s] for s in range(world)):
                out_of_order += 1
            # Which (token, rank) pairs were accepted decides the round trip.
            if case == "cap":
                accepted = [None] * world
                dist.all_gather_object(accepted, rev.tolist())
                mult = torch.zeros(counts[rank])
                for dst in range(world):
                    for v in accepted[dst]:
                        if v // _RES_M == rank:
                            mult[v % _RES_M] += 1
            else:
                mult = torch.tensor(
                    [len({int(e) // _RES_EPR for e in row}) for row in idx.cpu()],
                    dtype=torch.float32,
                )
            if case == "alias":
                expert = out[:recv]  # the recv view itself, in place
            elif fp8:
                expert = out[:recv].to(torch.bfloat16)
            else:
                expert = out[:recv].clone()
            cout, _ = _combine_send(op, expert, None, idx, routing=routing)
            if case == "alias" and (rank + rnd) % 2 == 0 and not _SYNC:
                torch.cuda._sleep(hold)  # peers move on to the next dispatch
            _combine_recv(op)
            torch.cuda.synchronize()
            if counts[rank]:
                want = (srcs[rank][0].float() * mult[:, None]).to(torch.bfloat16)
                ok, diff = _combine_close(cout[: counts[rank]].cpu(), want)
                if not ok:
                    print(f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}")
                    failures += 1
        errs = op.segment_error_counts()
        if errs != (0, 0):
            print(f"[rank {rank}] compact reserve {case}: error counts {errs}")
            failures += 1
    return failures, out_of_order


def _sync_round(d, op, dev, n, hint, seed, m, hidden, topk, epr, tag):
    """One v2_sdma round with `hint` as max_num_inp_token_across_ranks: the
    combine landing NaN-filled first, then the dispatch and an identity round trip."""
    rank = d.rank
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
    w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
    idx = _routing(rank, d.world, m, topk, epr, dev, gen, n)
    gathered = _gather_inputs(x, idx, w, d.world)
    _poison_combine_landing(op)
    torch.cuda.synchronize()
    dist.barrier()
    out, out_w, _, out_idx, total, routing = op.dispatch(
        x, w, None, idx, return_routing=True, max_num_inp_token_across_ranks=hint
    )
    torch.cuda.synchronize()
    dist.barrier()
    recv, failures = _check_dispatch(
        d,
        out,
        out_idx,
        out_w,
        total,
        routing.disp_tok_id_to_src_tok_id_local,
        gathered,
        m,
        epr,
        tag,
    )
    cout, _ = op.combine(out[:recv].clone(), routing=routing)
    torch.cuda.synchronize()
    dist.barrier()
    if n:
        uniq = torch.tensor(
            [len({int(e) // epr for e in row.tolist()}) for row in gathered[rank][1]],
            dtype=torch.float32,
        )
        want = (gathered[rank][2].float() * uniq[:, None]).to(torch.bfloat16)
        ok, diff = _combine_close(cout[:n].cpu(), want)
        if not ok:
            print(f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}", flush=True)
            failures += 1
    return failures


def run_sync_refused(d, comm):
    """intranode_kernel="v2_sdma" serves compact rounds on the ordinary API: a segmented op,
    the split calls and a segment_stride are refused on the host, and the op is still
    usable after them."""
    rank = d.rank
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 2048, 8, 8, 32
    failures = 0
    try:
        EpDispatchCombineOp(
            _seg_config(d, hidden, topk, epr, m, "segmented", False), comm
        ).close()
        print(f"[rank {rank}] sync: a segmented op was accepted", flush=True)
        failures += 1
    except ValueError as e:
        if "v2_sdma" not in str(e):
            print(f"[rank {rank}] sync: refused without naming it: {e}", flush=True)
            failures += 1
    with EpDispatchCombineOp(
        _seg_config(d, hidden, topk, epr, m, "compact", False), comm
    ) as op:
        x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16)
        w = torch.rand(m, topk, device=dev)
        idx = _routing(rank, d.world, m, topk, epr, dev, None, m)
        for what, call in (
            ("dispatch_send", lambda: op.dispatch_send(x, w, None, idx)),
            ("segment_stride", lambda: op.dispatch(x, w, None, idx, segment_stride=m)),
        ):
            try:
                call()
            except ValueError:
                continue
            print(f"[rank {rank}] sync: {what} was accepted", flush=True)
            failures += 1
        failures += _sync_round(
            d, op, dev, m, m, 4111 + rank, m, hidden, topk, epr, "sync after refusals"
        )
    return failures


def run_sync_hints(d, comm):
    """One op, rounds whose hint crosses every threshold: one and two copy queues per
    link (MORI_ASYNCLL_SYNC_DUAL_MIN), the pair and the streamed combine (STREAM_MIN, with
    the default auto), and the epoch moved by 65534 after the first streamed round, so
    the next streamed round's 16-bit progress tag equals it. One rank has no tokens. A
    round below the CDUAL hint leaves the second-queue progress words at 0 (pair and
    streamed alike), so a later CDUAL round cannot take a stale word for its own."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 2048, 8, 8, 2304
    failures = 0
    with EpDispatchCombineOp(
        _seg_config(d, hidden, topk, epr, m, "compact", False), comm
    ) as op:
        for r, (hint, bump) in enumerate(
            ((m, 65534), (64, 0), (m, 0), (600, 0), (64, 0), (600, 0), (m, 0))
        ):
            n = 0 if rank == world // 2 else min(hint, 600) - (rank * 7) % 32
            tag = f"sync hints round={r} hint={hint}"
            failures += _sync_round(
                d, op, dev, n, hint, 2468 + rank * 13 + r, m, hidden, topk, epr, tag
            )
            if hint < 512:
                first = asyncll_reserve_words(world)["progress2"]
                words = from_gpu_ptr(
                    op.arena.local_ptr("send_count") + first * 8, (world,), torch.int32
                )
                if bool(words.cpu().ne(0).any()):
                    print(f"[rank {rank}] {tag}: stale progress2 words", flush=True)
                    failures += 1
            if bump:
                op.cross_device_flag.add_(bump)
                torch.cuda.synchronize()
                dist.barrier()
        errs = op.segment_error_counts()
        if errs != (0, 0):
            print(f"[rank {rank}] sync hints: error counts {errs}", flush=True)
            failures += 1
    return failures


def run_sync_hint_mismatch(d, comm):
    """Rank 0's hint off by one, on the same side of every threshold: the round is
    still right, and every rank counts the mismatch (rank 0 from each peer, each peer
    from rank 0)."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 2048, 8, 8, 64
    with EpDispatchCombineOp(
        _seg_config(d, hidden, topk, epr, m, "compact", False), comm
    ) as op:
        before = op.segment_error_counts()[1]
        hint = 49 if rank == 0 else 48
        failures = _sync_round(
            d,
            op,
            dev,
            40,
            hint,
            1357 + rank,
            m,
            hidden,
            topk,
            epr,
            "sync hint mismatch",
        )
        counted = op.segment_error_counts()[1] - before
        if world > 1 and counted <= 0:
            print(f"[rank {rank}] sync hint mismatch: not counted", flush=True)
            failures += 1
    return failures


def run_sync_fold_replay(d, comm):
    """v2_sdma's weight fold and routing replay on fp8 dispatch with scale rows and a bf16
    combine: the fold sums each token's forwarded weights over its distinct destination
    ranks, as "v2" does; a replay of the last round's handle with new tokens, weights and
    scales lands them in that round's layout (same reverse map and count) and combines
    them, fold included. A replay routes by the handle, so other indices are payload and
    move no row. A fold after a dispatch without weights, and a replay of another routing
    than the last round's, are refused, and the op stays usable."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 2048, 8, 8, 256
    sdim = hidden // 32
    failures = 0
    idx = _routing(rank, world, m, topk, epr, dev, None, m)

    def payload(seed):
        gen = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(m, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
        w = torch.rand(m, topk, generator=gen, device=dev, dtype=torch.float32)
        sc = torch.randint(
            0, 255, (m, sdim), generator=gen, device=dev, dtype=torch.uint8
        )
        x = x.to(torch.float8_e4m3fn)
        local = (m, idx.cpu(), _seg_bytes(x).cpu(), w.cpu(), sc.cpu(), x.float().cpu())
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
        return x, w, sc, gathered

    def arena_reverse(routing):
        # The handle caches its first read of the reverse map; a replay rewrites the arena's.
        src, encode = routing._reverse_src_view, routing._reverse_encode
        return src.clone() if encode is None else encode(src)

    def check_recv(tag, outs, total, rev, gathered, ids=None):
        """Rows, weights, scales and indices (`ids`' if given) against their sources, via
        the reverse map."""
        out, out_w, out_s, out_i = outs
        recv = int(total.item())
        want = sum(
            rank in {int(e) // epr for e in row.tolist()}
            for g in gathered
            for row in g[1]
        )
        if recv != want:
            print(f"[rank {rank}] {tag}: recv={recv}, expected={want}", flush=True)
            return 1
        rv = rev[:recv].cpu().long()
        src, tok = rv // m, rv % m
        fields = (
            ("hidden", _seg_bytes(out[:recv]).cpu(), 2),
            ("weights", out_w[:recv].cpu(), 3),
            ("scales", out_s[:recv].contiguous().view(torch.uint8).cpu()[:, :sdim], 4),
            ("indices", out_i[:recv].cpu(), 1),
        )
        bad = 0
        for pe in range(world):
            sel = src == pe
            for name, got, f in fields:
                ref = ids[pe] if (ids is not None and f == 1) else gathered[pe][f]
                if sel.any() and not torch.equal(got[sel], ref[tok[sel]]):
                    print(f"[rank {rank}] {tag}: {name} from {pe} differ", flush=True)
                    bad += 1
        return bad

    def round_trip(tag, out, total, routing, w, gathered):
        expert = out[: int(total.item())].to(torch.bfloat16)
        cout, cw = op.combine(expert, w, routing=routing)
        torch.cuda.synchronize()
        dist.barrier()
        bad = _seg_check_combine(d, cout, gathered, epr, tag)
        uniq = torch.tensor(
            [len({int(e) // epr for e in row.tolist()}) for row in idx.cpu()],
            dtype=torch.float32,
        )[:, None]
        if cw is None or not torch.allclose(
            cw.cpu(), w.cpu() * uniq, atol=1e-5, rtol=1e-5
        ):
            print(f"[rank {rank}] {tag}: folded weights differ", flush=True)
            bad += 1
        return bad

    with EpDispatchCombineOp(
        _seg_config(d, hidden, topk, epr, m, "compact", True), comm
    ) as op:
        x1, w1, s1, g1 = payload(11 + rank)
        *outs, total, routing = op.dispatch(
            x1, w1, s1, idx, return_routing=True, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        rev1 = routing.disp_tok_id_to_src_tok_id_local.clone()
        total1 = int(total.item())
        failures += check_recv("sync fold", outs, total, rev1, g1)
        failures += round_trip("sync fold", outs[0], total, routing, w1, g1)

        # Replay with new tokens, weights and scales: the same layout, a folded combine.
        x2, w2, s2, g2 = payload(97 + rank)
        *outs, total = op.dispatch(
            x2, w2, s2, idx, routing=routing, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        if int(total.item()) != total1:
            print(f"[rank {rank}] sync replay: total {int(total.item())} != {total1}")
            failures += 1
        rev2 = arena_reverse(routing)
        if not torch.equal(rev1[:total1].cpu(), rev2[:total1].cpu()):
            print(f"[rank {rank}] sync replay: the layout moved", flush=True)
            failures += 1
        failures += check_recv("sync replay", outs, total, rev2, g2)
        failures += round_trip("sync replay", outs[0], total, routing, w2, g2)

        # A replay with other indices: the handle's routing, the indices only payload.
        idx_b = _routing(rank, world, m, topk, epr, dev, None, m)
        ids_b = [None] * world
        dist.all_gather_object(ids_b, idx_b.cpu())
        x3, w3, s3, g3 = payload(53 + rank)
        *outs, total = op.dispatch(
            x3, w3, s3, idx_b, routing=routing, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        rev3 = arena_reverse(routing)
        if int(total.item()) != total1 or not torch.equal(
            rev1[:total1].cpu(), rev3[:total1].cpu()
        ):
            print(f"[rank {rank}] sync replay, other indices: the layout moved")
            failures += 1
        failures += check_recv("sync replay idx", outs, total, rev3, g3, ids=ids_b)
        failures += round_trip("sync replay idx", outs[0], total, routing, w3, g3)

        # A fold after a dispatch without weights is refused; the op stays usable.
        *outs, total, routing = op.dispatch(
            x1, None, s1, idx, return_routing=True, max_num_inp_token_across_ranks=m
        )
        expert = outs[0][: int(total.item())].to(torch.bfloat16)
        try:
            op.combine(expert, w1, routing=routing)
            print(
                f"[rank {rank}] sync: a fold without dispatched weights ran", flush=True
            )
            failures += 1
        except ValueError:
            pass
        op.combine(expert, routing=routing)
        torch.cuda.synchronize()
        dist.barrier()

        # A replay of another routing than the last round's (here a copied dest map) is
        # refused: the bases it would reuse are that round's.
        other = copy.copy(routing)
        other.disp_dest_tok_id_map = routing.disp_dest_tok_id_map.clone()
        try:
            op.dispatch(
                x2, w2, s2, idx, routing=other, max_num_inp_token_across_ranks=m
            )
            print(f"[rank {rank}] sync: a replay of another routing ran", flush=True)
            failures += 1
        except ValueError:
            pass
        *outs, total, routing = op.dispatch(
            x2, w2, s2, idx, return_routing=True, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        failures += check_recv(
            "sync after refusals",
            outs,
            total,
            routing.disp_tok_id_to_src_tok_id_local,
            g2,
        )
        failures += round_trip("sync after refusals", outs[0], total, routing, w2, g2)

        # reset() drops the staged bases: a replay of an earlier handle is refused.
        op.reset()
        try:
            op.dispatch(
                x2, w2, s2, idx, routing=routing, max_num_inp_token_across_ranks=m
            )
            print(f"[rank {rank}] sync: a replay after reset() ran", flush=True)
            failures += 1
        except ValueError:
            pass
    return failures


def main():
    d = Dist()
    shapes = _shapes()
    loops = max(3, int(os.environ.get("LOOP", "3")))
    graph_replays = int(os.environ.get("GRAPH_REPLAYS", "32"))
    if graph_replays < 0:
        raise ValueError("GRAPH_REPLAYS must be nonnegative")
    back_to_back = int(os.environ.get("BACK_TO_BACK", "6"))
    if back_to_back < 0:
        raise ValueError("BACK_TO_BACK must be nonnegative")
    two_ops = int(os.environ.get("TWO_OPS", "4"))
    if two_ops < 0:
        raise ValueError("TWO_OPS must be nonnegative")
    # v2_sdma refuses segmented ops (run_sync_refused).
    segmented = os.environ.get("SEGMENTED", "1") != "0" and not _SYNC

    failures = 0
    # One communicator PER SHAPE, each with its own unique id, rather than one for
    # the whole run. Each shape's arena is a differently-sized window, and on
    # ROCm 7.0-7.2.x mapping several of those into one reservation trips a clr
    # bug: hipMemSetAccess validates coverage by walking the sub-buffers from
    # index 0 regardless of the pointer it was given, so every window after the
    # first fails with "invalid argument" (known-issues skill, Issue 2). Nothing
    # to do with these kernels -- the same failure reproduces on an untouched
    # tree, in test_ep_backend_parity, which likewise builds two ops on one
    # communicator -- but the shapes are the point of this test, so it is
    # structured to stay out of the bug's way.
    for hidden, topk, epr, m in shapes:
        uid = Communicator.get_unique_id() if d.rank == 0 else None
        uid = d.bcast_uid(uid)
        win_bytes = d.world * hidden * m * 2 * 4 + (1 << 24)
        with Communicator.init(
            d.world, d.rank, uid, per_rank_vmm=6 * win_bytes + (1 << 28)
        ) as comm:
            failures += run_shape(d, comm, hidden, topk, epr, m, loops)
        if d.rank == 0:
            print(
                f"# asyncll hidden={hidden} topk={topk} epr={epr} m={m}: done",
                flush=True,
            )

    if graph_replays:
        for empty_all in (False, True):
            uid = Communicator.get_unique_id() if d.rank == 0 else None
            uid = d.bcast_uid(uid)
            win_bytes = d.world * 2048 * 16 * 2 * 4 + (1 << 24)
            with Communicator.init(
                d.world, d.rank, uid, per_rank_vmm=6 * win_bytes + (1 << 28)
            ) as comm:
                failures += run_graph(d, comm, empty_all, graph_replays)
            if d.rank == 0:
                print(
                    f"# asyncll graph empty_all={empty_all}: {graph_replays} replays done",
                    flush=True,
                )

    def own_comm(run, hidden, m):
        uid = Communicator.get_unique_id() if d.rank == 0 else None
        uid = d.bcast_uid(uid)
        win_bytes = d.world * hidden * m * 2 * 4 + (1 << 24)
        with Communicator.init(
            d.world, d.rank, uid, per_rank_vmm=6 * win_bytes + (1 << 28)
        ) as comm:
            return run(comm)

    if back_to_back:
        failures += own_comm(lambda c: run_back_to_back(d, c, back_to_back), 4096, 64)
        if d.rank == 0:
            print(f"# asyncll back-to-back: {back_to_back} rounds done", flush=True)

    if two_ops:
        # One communicator per op, as a two-batch overlap builds them.
        failures += own_comm(
            lambda ca: own_comm(
                lambda cb: run_two_ops_interleaved(d, ca, cb, two_ops), 4096, 64
            ),
            4096,
            64,
        )
        if d.rank == 0:
            print(f"# asyncll two ops interleaved: {two_ops} layers done", flush=True)
        if os.environ.get("TRANSPORT", "sdma") == "sdma":
            # The second: v2_sdma's two-queue rounds with passes that leave a queue idle.
            for m, hint, n_max in ((64, None, 64), (1024, 1024, 16)):
                failures += own_comm(
                    lambda ca: own_comm(
                        lambda cb: run_two_streams_shared_queue(
                            d, ca, cb, 2 * two_ops, m, hint, n_max
                        ),
                        4096,
                        m,
                    ),
                    4096,
                    m,
                )
            if d.rank == 0:
                print(
                    f"# asyncll two streams, shared queues: 2 x {2 * two_ops} rounds done",
                    flush=True,
                )

    if _SYNC:
        failures += own_comm(lambda c: run_sync_refused(d, c), 2048, 32)
        failures += own_comm(lambda c: run_sync_hint_mismatch(d, c), 2048, 64)
        failures += own_comm(lambda c: run_sync_hints(d, c), 2048, 2304)
        failures += own_comm(lambda c: run_sync_fold_replay(d, c), 2048, 256)
        if d.rank == 0:
            print(
                "# asyncll sync: refusals, hint mismatch, hint thresholds, fold, replay done",
                flush=True,
            )
    else:
        failures += own_comm(lambda c: run_call_order(d, c), 2048, 32)
        if d.rank == 0:
            print("# asyncll call order: done", flush=True)

    reserve_runs = "off"
    if os.environ.get("TRANSPORT", "sdma") == "sdma" and _QUANT == "none":
        ran = []
        for case in ("order", "cap", "fp8", "alias"):
            bad, ooo = own_comm(
                lambda c: run_compact_reserve(d, c, case), _RES_HIDDEN, _RES_M
            )
            failures += bad
            if ooo is None:
                continue
            ran.append(case)
            # Skewed starts must produce at least one round out of rank order somewhere,
            # or the base bookkeeping went untested.
            if case == "order" and d.world > 1 and d.allreduce_sum(ooo) == 0:
                if d.rank == 0:
                    print("# compact reserve order: every round in rank order")
                failures += 1
        reserve_runs = ", ".join(ran) or "not resolved"
        if d.rank == 0:
            print(f"# asyncll compact reserve: {reserve_runs}", flush=True)

    seg_runs = "off"
    if segmented:
        transport = os.environ.get("TRANSPORT", "sdma")
        if transport != "sdma":
            failures += own_comm(lambda c: run_segmented_refused(d, c), 2048, 32)
            seg_runs = "refused"
        else:
            for fp8 in (False, True):
                mode = "auto" if fp8 else "segmented"
                failures += own_comm(
                    lambda c: run_segmented(d, c, mode, fp8),
                    _seg_shape()[0],
                    _seg_shape()[3],
                )
                if d.rank == 0:
                    print(
                        f"# asyncll segmented mode={mode!r} fp8={fp8}: done",
                        flush=True,
                    )
            if two_ops:
                failures += own_comm(
                    lambda ca: own_comm(
                        lambda cb: run_segmented_two_ops(d, ca, cb, two_ops, True),
                        4096,
                        64,
                    ),
                    4096,
                    64,
                )
                if d.rank == 0:
                    print(
                        f"# asyncll segmented two ops interleaved: {two_ops} layers done",
                        flush=True,
                    )
            seg_runs = "segmented, auto"
        if d.rank == 0:
            print(f"# asyncll segmented: {seg_runs}", flush=True)

    total = d.allreduce_sum(failures)
    if d.rank == 0:
        print(
            f"# {'PASS' if total == 0 else 'FAIL'}: {total} failed checks across "
            f"{d.world} ranks, {len(shapes)} shapes x {loops} iterations x 2 APIs, "
            f"2 graph scenarios x {graph_replays} replays, "
            f"{back_to_back} back-to-back rounds, {two_ops} two-op layers, call order, "
            f"compact reserve {reserve_runs}, segmented {seg_runs}"
            + (
                f" (intranode_kernel=v2_sdma, combine={_SYNC_COMBINE})" if _SYNC else ""
            ),
            flush=True,
        )
    dist.destroy_process_group()
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
