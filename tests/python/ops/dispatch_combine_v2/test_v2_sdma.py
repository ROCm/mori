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
"""v2_sdma correctness on one node (every byte moved by the SDMA copy engines).

A torchrun script, not a pytest file -- it needs eight ranks and a cco
communicator, like its neighbours here.

    MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=8 test_v2_sdma.py

Env: HIDDEN, TOPK, EPR, M, LOOP (at least 3), SHAPES ("h,k,e,m;...") to override
the swept list, GRAPH_REPLAYS (default 32; 0 skips the graph regression),
EPOCH_START (the graph's first epoch, default 4294967290), BACK_TO_BACK (rounds
with no host sync, default 6; 0 skips) and TWO_OPS (layers of the two-op
interleave, default 4; 0 skips; also twice as many rounds of two ops on two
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

Every round is dispatch() then combine(): the family has no split calls. Each
shape runs weighted -> unweighted -> weighted rounds on one op. A small graph
replays fresh payload/weights with a zero-input receiver and with all ranks empty,
its epoch started so the replays cross the count trigger's 8-bit wrap and the
pair trigger's 32-bit wrap. Graph replay is checked after every call.

The scenarios that target the protocol rather than the data path:

  * **back-to-back** -- several rounds with no host sync between them, checked
    only after the last. Everything above syncs after each phase, which closes
    the windows the count-trigger and combine-epoch races live in.
  * **two ops interleaved** -- two ops, each on its own communicator and its own
    SDMA queues (v2_sdma_own_queue), called in the single-stream order of a
    two-batch overlap, with no host sync. SDMA queues are process-wide, so the
    ops must take different queue offsets (even ones where the kernels pair
    queue q with q ^ 1); an op on the shared queues takes offset 0.
  * **two streams, shared queues** -- two ops on the shared queues, each on its
    own stream, so their kernels post to the same queues at once; once more with
    a hint of 2048 and few tokens, whose two-queue rounds (gfx950) leave a queue
    idle.
  * **call order** -- every out-of-order call (dispatch twice, combine twice,
    combine before dispatch, ...) is refused on the host before launching, and
    the op is usable afterwards, both by finishing the open round and by reset().
  * **refusals** -- the split calls and segment_stride (NotImplementedError),
    snapshot=True, and configs with async_ll, another backend, a quant_type, a
    scatter combine or the segmented layout (ValueError); the op stays usable.
  * **hints** -- one op whose rounds cross every hint threshold both ways (the
    small, the one- and (gfx950) the two-queue dispatch, the pair and the
    streamed combine), replays included, each picking by its own hint, with the
    epoch moved so a streamed round's 16-bit progress tag equals an earlier
    one's (a stale progress word must not pass); a hint one rank gets wrong must
    be counted on every rank.
  * **fold and replay** -- the weight fold and routing replay on fp8 dispatch
    with scale rows; a fold without dispatched weights and a replay of another
    routing are refused.
  * **compact reserve** -- reservations out of rank order, a receive cap below
    demand, fp8 with scale rows, and the expert run in place on the recv view.

The hint rounds and the graph replays first NaN-fill the combine landing, so a
reduce that reads a row before it lands fails the round trip. Negative control,
which must FAIL: MORI_JIT_EXTRA_FLAGS=-DMORI_V2SDMA_NO_GATE=1 with
MORI_V2_SDMA_STREAM_MIN=0 builds and runs the streamed combine without its
progress wait. MORI_V2_SDMA_COMBINE=stream, or MORI_V2_SDMA_STREAM_MIN=0, runs
every scenario on the streamed combine; add
MORI_JIT_EXTRA_FLAGS=-DMORI_V2SDMA_LMIN=1 so even the small shapes stream in
several chunks. MORI_V2_SDMA_COMBINE=pair runs every scenario on the pair;
MORI_V2_SDMA_STREAM_BLOCKS and MORI_V2_SDMA_RECV_BLOCKS ("tokens:blocks,...")
set the streamed combine's and the pair receive's grids (with
MORI_V2_SDMA_COMBINE=pair, MORI_V2_SDMA_RECV_BLOCKS=0:8 gives the larger rounds
of four of the six shapes more token slices than receive waves, so they take
the slice-width search), and
-DMORI_V2SDMA_COOP_MIN=1 puts every dispatch of more than one block of tokens
(256) on the blocks' shared count.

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
from mori.ops.dispatch_combine_v2.v2_sdma_regions import (
    v2sdma_per_rank_vmm,
    v2sdma_regions,
)
from mori.tensor_utils import from_gpu_ptr

# (hidden, topk, experts_per_rank, max_tokens)
_DEFAULT_SHAPES = [
    (2048, 8, 8, 32),  # small and square
    (7168, 8, 32, 128),  # the shape the bench and the tuning tables use
    (4096, 6, 48, 128),  # 64 % 6 == 4: trailing lanes alias the next warp's token
    (4096, 9, 32, 96),  # 64 % 9 == 1
    (2048, 12, 16, 64),  # 64 % 12 == 4
    (7168, 6, 48, 16),  # hint <= MORI_V2_SDMA_SMALL_MAX: the small dispatch
]


def _cfg(d, hidden, topk, epr, m, fp8=False, **extra):
    """A v2_sdma config, bf16. fp8=True: fp8 dispatch with one e8m0 scale byte per
    32 elements (the layout sglang dispatches) and a bf16 combine."""
    kw = dict(
        rank=d.rank,
        world_size=d.world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        v2_sdma=True,  # picks the hip backend itself
    )
    if fp8:
        kw.update(
            dispatch_data_type=torch.float8_e4m3fn,
            combine_data_type=torch.bfloat16,
            scale_dim=hidden // 32,
            scale_type_size=1,
        )
    kw.update(extra)
    return EpDispatchCombineConfig(**kw)


def _own_comm(d, cfg, run, n_ops=1):
    """run(comm) on a communicator of its own, sized for n_ops ops built like cfg."""
    uid = d.bcast_uid(Communicator.get_unique_id() if d.rank == 0 else None)
    vmm = v2sdma_per_rank_vmm(cfg, n_ops)
    with Communicator.init(d.world, d.rank, uid, per_rank_vmm=vmm) as comm:
        return run(comm)


def _poison_combine_landing(op):
    """NaN (0xff bytes) over the combine landing. Only while no rank is in a
    combine: peers' replies land there."""
    name = "inter_combine_inp"
    view = from_gpu_ptr(op.arena.local_ptr(name), (op.arena.size(name),), torch.uint8)
    view.fill_(255)


def _bytes(t):
    # Bytes per row: CPU torch has few fp8 kernels, and recv_scales() is an int32
    # view of the bytes the source passes.
    return t.contiguous().view(torch.uint8)


def _combine_close(got, want):
    """(ok, max |diff|) of a combine result against its bf16 reference: exact to
    bf16 rounding."""
    got, want = got.float(), want.float()
    diff = (got - want).abs().max().item() if got.numel() else 0.0
    return torch.allclose(got, want, atol=1e-2, rtol=1e-2), diff


def _identity_want(idx, x, epr):
    """An identity expert's round trip: each row times its number of distinct
    destination ranks, in bf16."""
    uniq = torch.tensor(
        [len({int(e) // epr for e in row.tolist()}) for row in idx],
        dtype=torch.float32,
    )
    return (x.float() * uniq[:, None]).to(torch.bfloat16)


def _check_arena(op, rank, tag):
    """The op runs the v2_sdma family: its arena is v2sdma_regions, region for
    region, packed as SymmArena packs it."""
    regions = v2sdma_regions(op.cfg)
    off = 0
    for _, nbytes in regions:
        off = -(-off // 256) * 256 + nbytes
    want = max(-(-off // 256) * 256, 256)
    bad = [
        name
        for name, nbytes in regions
        if not op.arena.has(name) or op.arena.size(name) != nbytes
    ]
    if rank == 0:
        print(f"# {tag}: arena {op.arena.total_bytes} B", flush=True)
    if not bad and op.arena.total_bytes == want:
        return 0
    print(
        f"[rank {rank}] {tag}: arena is not v2sdma_regions: regions {bad} differ, "
        f"{op.arena.total_bytes} B against {want} B",
        flush=True,
    )
    return 1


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


def run_shape(d, comm, hidden, topk, epr, m, loops):
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    cfg = _cfg(d, hidden, topk, epr, m)
    failures = 0
    with EpDispatchCombineOp(cfg, comm) as op:
        failures += _check_arena(op, rank, f"v2_sdma h={hidden} k={topk} m={m}")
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
            tag = f"h={hidden} k={topk} it={it} weights={weights is not None}"
            out, out_weights, _, out_indices, total, routing = op.dispatch(
                xin, weights, None, idx, return_routing=True
            )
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

            cout, _ = op.combine(out[:recv].clone(), None, idx, routing=routing)
            torch.cuda.synchronize()
            dist.barrier()

            if n:
                want = _identity_want(gathered[rank][1], gathered[rank][2], epr)
                ok, diff = _combine_close(cout[:n].cpu(), want)
                if not ok:
                    print(
                        f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                        flush=True,
                    )
                    failures += 1
    return failures


def run_graph(d, comm, empty_all, replays):
    """Small exact-data regression; all allocations precede graph replay."""
    hidden, topk, epr, m = 2048, 6, 8, 16
    n = 0 if empty_all or d.rank == 0 else m
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", d.rank)))
    cfg = _cfg(d, hidden, topk, epr, m)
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
            out, out_weights, _, out_indices, total, routing = op.dispatch(
                x, weights, None, indices, return_routing=True
            )
            # Capture the lazy reverse-map clone after the dispatch. Its GPU copy
            # then executes on EACH replay; reading a cached host routing snapshot
            # only after the first replay would retain the previous slot order.
            reverse = routing.disp_tok_id_to_src_tok_id_local
            stage.copy_(out)
            cout, _ = op.combine(stage, routing=routing)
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
            want = _identity_want(idx_cpu, gathered[d.rank][2], epr)
            if not torch.equal(last["combined"].cpu(), want):
                print(
                    f"[rank {d.rank}] {tag}: exact identity round trip failed",
                    flush=True,
                )
                bad += 1
            return bad

        # EPOCH_START overrides; the default crosses the 8- and 32-bit wraps.
        op.cross_device_flag.fill_(int(os.environ.get("EPOCH_START", "4294967290")))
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
            _poison_combine_landing(op)  # the graph's dispatch does not touch it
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
    is exactly what closes the windows v2_sdma's races live in: the count trigger
    and the reservation counter are re-armed by each dispatch, the combine epoch
    is published while a fast peer may already be starting the next round, and a
    peer's next dispatch lands in this rank's recv views as soon as this rank's
    replies are out. A race in that hand-off is invisible to a test that lets
    every rank finish before anyone starts again. Here ranks are free to run
    rounds ahead of each other, the way a model's layers do.

    Results are copied off the arena on the stream as each round completes, so
    nothing the next round overwrites is read late, and the host only looks once
    every round has been enqueued. Each round has different data, a different
    per-rank token count (some zero), and one round drops the weights.
    """
    hidden, topk, epr, m = 4096, 6, 16, 64  # 64 % 6 != 0, as in the sweep
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    cfg = _cfg(d, hidden, topk, epr, m)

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
        for x, weights, idx, _ in plans:
            out, out_w, _, out_idx, total, routing = op.dispatch(
                x, weights, None, idx, return_routing=True
            )
            # Stream-ordered copies: they run after this round's dispatch and
            # before the next round's can overwrite the region.
            snap = {
                "out": out.clone(),
                "weights": out_w.clone(),
                "indices": out_idx.clone(),
                "total": total.clone(),
                "reverse": routing.disp_tok_id_to_src_tok_id_local,
            }
            stage.copy_(out)  # identity expert
            cout, _ = op.combine(stage, routing=routing)
            snap["combined"] = cout[: x.shape[0]].clone()
            kept.append(snap)

        torch.cuda.synchronize()
        dist.barrier()

        for r, ((x, weights, idx, gathered), snap) in enumerate(zip(plans, kept)):
            tag = f"back_to_back round={r} weights={weights is not None}"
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
                want = _identity_want(gathered[rank][1], gathered[rank][2], epr)
                ok, diff = _combine_close(snap["combined"].cpu(), want)
                if not ok:
                    print(
                        f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                        flush=True,
                    )
                    failures += 1
    return failures


def run_two_ops_interleaved(d, comm_a, comm_b, layers):
    """Two ops interleaved as single-stream TBO issues them, no host sync.

    Checks that two ops with v2_sdma_own_queue get different SDMA queue offsets
    (even ones where the kernels pair queue q with q ^ 1), that an op closed
    before B or one on the shared queues does not move B off the free offset,
    and that results stay correct. The capacities differ, as a TBO child's does.
    """
    hidden, topk, epr = 4096, 6, 16
    caps = (64, 32)
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))

    def config(m, own_queue=True):
        return _cfg(d, hidden, topk, epr, m, v2_sdma_own_queue=own_queue)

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
        # The kernels pair q with q ^ 1 (even queue counts): offsets step by 2.
        step = 2 if num_queues % 2 == 0 else 1
        if num_queues // step > 1:
            ok = (
                offsets[0] != offsets[1]
                and offsets[1] == gone_offset
                and all(o % step == 0 for o in offsets)
            )
        else:
            ok = offsets == [0, 0]
        if not ok or shared_offset != 0:
            print(
                f"[rank {rank}] SDMA queue offsets: A/B {offsets}, closed op "
                f"{gone_offset}, shared-queue op {shared_offset}, of {num_queues} "
                f"(step {step})",
                flush=True,
            )
            failures += 1
        if rank == 0:
            print(
                f"# v2_sdma two ops: sdma queues {num_queues}, offsets {offsets}, "
                f"closed op {gone_offset}, shared-queue op {shared_offset}",
                flush=True,
            )

        stages = [op.combine_in_view() for op in ops]
        kept = [[None] * layers for _ in ops]
        couts = [None, None]

        def dispatch(k, layer):
            x, w, idx, _ = plans[k][layer]
            return ops[k].dispatch(x, w, None, idx, return_routing=True)

        def expert_and_combine(k, layer, sent):
            out, out_w, _, out_idx, total, routing = sent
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
            couts[k], _ = ops[k].combine(stages[k], routing=routing)

        def keep_combined(k, layer):
            kept[k][layer]["combined"] = couts[k][: plans[k][layer][0].shape[0]].clone()

        for layer in range(layers):
            sent_a = dispatch(0, layer)
            if layer:
                keep_combined(1, layer - 1)
            sent_b = dispatch(1, layer)
            expert_and_combine(0, layer, sent_a)
            expert_and_combine(1, layer, sent_b)
            keep_combined(0, layer)
        keep_combined(1, layers - 1)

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
                if x.shape[0]:
                    want = _identity_want(gathered[rank][1], gathered[rank][2], epr)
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
    """Two ops on the shared SDMA queues (no v2_sdma_own_queue), each on its own
    stream, issued back to back with no host sync: their kernels run at the same time
    and post to the same queues, which the commit chain keeps apart. `hint`
    (max_num_inp_token_across_ranks) of MORI_V2_SDMA_DUAL_MIN (1536) or more with few
    tokens (`n_max`) gives two-queue rounds (gfx950) whose passes leave one queue
    without runs."""
    hidden, topk, epr = 4096, 6, 16
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))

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
        EpDispatchCombineOp(_cfg(d, hidden, topk, epr, m), comm_a) as op_a,
        EpDispatchCombineOp(_cfg(d, hidden, topk, epr, m), comm_b) as op_b,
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
            tag = f"two_streams op={'AB'[k]} round={rnd} hint={hint}"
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
                want = _identity_want(gathered[rank][1], gathered[rank][2], epr)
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

    v2_sdma's count triggers and combine epochs couple one call to the next
    (KernelSet.paired_rounds), so an unpaired call does not fail where it is
    made: it leaves state a LATER round misreads. So each sequence here must be
    refused on the HOST, as a RuntimeError, before any kernel runs. The refusal
    is deterministic and identical on every rank, which is what keeps this
    collective-safe: no rank launches a call that its peers declined.

    Then a refused call has to leave the op usable. Two ways back are checked:
    finishing the round that was legally in progress, and reset() -- which the
    error message names -- followed by a fully verified round.
    """
    hidden, topk, epr, m = 2048, 8, 8, 32
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    cfg = _cfg(d, hidden, topk, epr, m)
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
        # Idle: nothing to combine.
        refused("combine before dispatch", lambda: op.combine(x, routing=None))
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
            "snapshot on v2_sdma",
            lambda: op.dispatch(x, w, None, idx, return_routing=True, snapshot=True),
            kind=ValueError,
        )
        verified_round("first round after refusals")

        # A round without weights: a fold request still runs, so no peer waits,
        # then raises on every rank with tokens (all of them here).
        *_, routing = op.dispatch(x, None, None, idx, return_routing=True)
        lockstep()
        refused("dispatch twice", lambda: op.dispatch(x, w, None, idx))
        refused(
            "combine weight fold without dispatched weights",
            lambda: op.combine(op.combine_in_view(), w, routing=routing),
            kind=ValueError,
        )
        lockstep()
        # It ran, so the round is closed.
        refused("combine twice", lambda: op.combine(x, routing=routing))

        op.dispatch(x, w, None, idx)
        lockstep()
        # Leave this round unfinished and recover the way the error says to. The
        # dispatch is complete on every rank (it waits for every peer's count),
        # so nothing is still in flight into the arena reset() is about to zero.
        refused("dispatch with a round open", lambda: op.dispatch(x, w, None, idx))
        op.reset()
        lockstep()
        verified_round("after reset")
        verified_round("second round after reset")
    return failures


# --- compact reserve ----------------------------------------------------------
#
# Each source reserves its rows' range in every receiver's views and the copy engines
# place them there. Inputs come from CPU generators seeded by (rank, round), so every
# rank rebuilds every source's rows without a collective, and the "alias" case can run
# its rounds with no barrier between them.
_RES_HIDDEN, _RES_TOPK, _RES_EPR, _RES_M = 2048, 8, 8, 64
_RES_CASES = ("order", "cap", "fp8", "alias")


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


def _res_check_dispatch(d, srcs, out, out_idx, out_sc, total, reverse, cap, tag):
    """total_recv == min(demand, cap); rows [0, total) a dense prefix of distinct,
    decodable origins, each row's hidden, indices (and scales) its source's."""
    recv = int(total[0].item())
    demand = sum(int(((s[1] // _RES_EPR) == d.rank).any(dim=1).sum()) for s in srcs)
    bad = 0
    if recv != min(demand, cap):
        print(
            f"[rank {d.rank}] {tag}: total_recv {recv}, demand {demand}, cap {cap}",
            flush=True,
        )
        bad += 1
    rev = reverse[:recv].cpu().long()
    if len(set(rev.tolist())) != recv:
        print(f"[rank {d.rank}] {tag}: duplicate origins", flush=True)
        bad += 1
    src, tok = rev // _RES_M, rev % _RES_M
    o, oi = _bytes(out[:recv].cpu()), out_idx[:recv].cpu()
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
            print(
                f"[rank {d.rank}] {tag}: rows from rank {s} with a bad origin",
                flush=True,
            )
            bad += 1
            continue
        same = torch.equal(o[rows], _bytes(x[t])) and torch.equal(oi[rows], idx[t])
        if sc is not None:
            same = same and torch.equal(_bytes(osc[rows]), _bytes(sc[t]))
        if not same:
            print(f"[rank {d.rank}] {tag}: rows from rank {s} differ", flush=True)
            bad += 1
    bad += int((src >= d.world).any())
    return recv, rev, bad


def _res_cfg(d, case):
    """The compact reserve op of `case`; "cap" caps the receive below demand."""
    extra = {"max_total_recv_tokens": d.world * _RES_M // 4} if case == "cap" else {}
    return _cfg(d, _RES_HIDDEN, _RES_TOPK, _RES_EPR, _RES_M, fp8=case == "fp8", **extra)


def run_compact_reserve(d, comm, case):
    """order: rounds with skewed starts, so reservations land out of rank order, and the
    combine must still use each source's base. cap: a receive cap below demand; rows past
    it are dropped from the round trip, and one rank sends nothing in odd rounds. fp8:
    fp8 dispatch with scale rows. alias: the expert output is the recv view itself (no
    clone) and rounds run with no barrier between them; the combine is one call, so no
    rank is held between its send and its reduce. Returns (failures, rounds out of rank
    order)."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    fp8 = case == "fp8"
    cfg = _res_cfg(d, case)
    failures, out_of_order = 0, 0
    with EpDispatchCombineOp(cfg, comm) as op:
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
        for rnd in range(rounds):
            counts, srcs = counts_all[rnd], srcs_all[rnd]
            x, idx, sc = mine_all[rnd]
            tag = f"compact reserve {case} round={rnd}"
            if case != "alias":
                torch.cuda.synchronize()
                dist.barrier()
                # Higher ranks start first, so they reserve first.
                torch.cuda._sleep((world - 1 - rank) * 200000)
            out, _, out_sc, out_idx, total, routing = op.dispatch(
                x, None, sc, idx, return_routing=True
            )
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
            bases = op._v2sdma_word_view("base").cpu().tolist()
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
            cout, _ = op.combine(expert, None, idx, routing=routing)
            torch.cuda.synchronize()
            if counts[rank]:
                want = (srcs[rank][0].float() * mult[:, None]).to(torch.bfloat16)
                ok, diff = _combine_close(cout[: counts[rank]].cpu(), want)
                if not ok:
                    print(
                        f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}",
                        flush=True,
                    )
                    failures += 1
        errs = op._v2sdma_word_view("errors").cpu().tolist()
        if errs != [0, 0]:
            print(
                f"[rank {rank}] compact reserve {case}: error counts {errs}", flush=True
            )
            failures += 1
    return failures, out_of_order


# --- round hints, refusals, fold and replay -------------------------------------


def _hint_round(d, op, dev, n, hint, seed, m, hidden, topk, epr, tag, keep=None):
    """One round with `hint` as max_num_inp_token_across_ranks: the combine landing
    NaN-filled first, then the dispatch and an identity round trip. `keep`: a list
    the round's (routing, indices) are appended to, for _replay_round."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
    w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
    idx = _routing(d.rank, d.world, m, topk, epr, dev, gen, n)
    failures, routing = _round_trip(d, op, x, w, idx, hint, m, epr, tag)
    if keep is not None:
        keep.append((routing, idx))
    return failures


def _replay_round(d, op, dev, kept, hint, seed, m, hidden, topk, epr, tag):
    """A replay of `kept` (a fresh round's routing and indices) with new tokens and
    weights and its own `hint`, checked as _hint_round checks a fresh round."""
    routing, idx = kept
    n = idx.shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
    w = torch.rand(n, topk, generator=gen, device=dev, dtype=torch.float32)
    return _round_trip(d, op, x, w, idx, hint, m, epr, tag, routing)[0]


def _round_trip(d, op, x, w, idx, hint, m, epr, tag, replay=None):
    """(failures, routing) of a dispatch and an identity combine, a replay of
    `replay` if given; the combine landing NaN-filled first."""
    rank = d.rank
    gathered = _gather_inputs(x, idx, w, d.world)
    _poison_combine_landing(op)
    torch.cuda.synchronize()
    dist.barrier()
    if replay is None:
        out, out_w, _, out_idx, total, routing = op.dispatch(
            x, w, None, idx, return_routing=True, max_num_inp_token_across_ranks=hint
        )
    else:
        # Its fresh round's layout: the reverse map read then still holds.
        routing = replay
        out, out_w, _, out_idx, total = op.dispatch(
            x, w, None, idx, routing=routing, max_num_inp_token_across_ranks=hint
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
    n = x.shape[0]
    if n:
        want = _identity_want(gathered[rank][1], gathered[rank][2], epr)
        ok, diff = _combine_close(cout[:n].cpu(), want)
        if not ok:
            print(f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}", flush=True)
            failures += 1
    return failures, routing


def run_refused(d, comm):
    """What v2_sdma does not serve is refused on the host before anything launches:
    configs with async_ll, another backend, a quant_type, a scatter combine or the
    segmented layout (ValueError; v2_sdma_own_queue off v2_sdma too), and on an op
    the split calls and a segment_stride (NotImplementedError) and snapshot=True
    (ValueError). The op is still usable after them."""
    rank = d.rank
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 2048, 8, 8, 32
    failures = 0

    def refused(what, fn, kind, named=False):
        nonlocal failures
        try:
            fn()
        except kind as e:
            if not named or "v2_sdma" in str(e):
                return
            print(f"[rank {rank}] {what}: refused without naming it: {e}", flush=True)
        except Exception as e:  # the wrong refusal is a failure too
            print(f"[rank {rank}] {what}: raised {type(e).__name__}: {e}", flush=True)
        else:
            print(f"[rank {rank}] {what}: was accepted", flush=True)
        failures += 1

    # Config time: the v2_sdma check names the family.
    for what, extra in (
        ("async_ll=True", dict(async_ll=True)),
        ("kernel_backend='flydsl'", dict(kernel_backend="flydsl")),
        ("quant_type", dict(quant_type="fp8_blockwise_1x128")),
        ("combine_mode='scatter'", dict(combine_mode="scatter")),
        ("low_latency=True", dict(low_latency=True)),
        ("async_ll_transport='lsa'", dict(async_ll_transport="lsa")),
        ("a pinned dispatch grid", dict(dispatch_block_num=64)),
    ):
        refused(
            what,
            lambda extra=extra: _cfg(d, hidden, topk, epr, m, **extra),
            ValueError,
            named=True,
        )
    refused(
        "a segmented layout",
        lambda: _cfg(d, hidden, topk, epr, m, async_ll_recv_layout="segmented"),
        ValueError,
    )
    refused(
        "v2_sdma_own_queue without v2_sdma",
        lambda: _cfg(d, hidden, topk, epr, m, v2_sdma=False, v2_sdma_own_queue=True),
        ValueError,
    )

    with EpDispatchCombineOp(_cfg(d, hidden, topk, epr, m), comm) as op:
        x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16)
        w = torch.rand(m, topk, device=dev)
        idx = _routing(rank, d.world, m, topk, epr, dev, None, m)
        refused(
            "dispatch_send",
            lambda: op.dispatch_send(x, w, None, idx),
            NotImplementedError,
        )
        # No split send opens a recv half's state: the order check may refuse first.
        refused("dispatch_recv", op.dispatch_recv, (NotImplementedError, RuntimeError))
        refused(
            "segment_stride",
            lambda: op.dispatch(x, w, None, idx, segment_stride=m),
            NotImplementedError,
        )
        refused(
            "snapshot=True",
            lambda: op.dispatch(x, w, None, idx, return_routing=True, snapshot=True),
            ValueError,
        )
        *_, routing = op.dispatch(x, w, None, idx, return_routing=True)
        refused(
            "combine_send",
            lambda: op.combine_send(op.combine_in_view(), routing=routing),
            NotImplementedError,
        )
        refused("combine_recv", op.combine_recv, (NotImplementedError, RuntimeError))
        op.combine(op.combine_in_view(), routing=routing)
        torch.cuda.synchronize()
        dist.barrier()
        failures += _hint_round(
            d, op, dev, m, m, 4111 + rank, m, hidden, topk, epr, "after refusals"
        )
    return failures


def run_hints(d, comm):
    """One op, rounds whose hint crosses every threshold both ways: the small dispatch
    (MORI_V2_SDMA_SMALL_MAX, 16), one and (gfx950) two copy queues per link
    (MORI_V2_SDMA_DUAL_MIN, 1536), the pair and the streamed combine
    (MORI_V2_SDMA_STREAM_MIN, for this shape at 8 ranks 1371 on MI355X and 949 on
    MI300X, under the default auto), and the epoch moved by 65534 after the first streamed round, so the next
    streamed round's 16-bit progress tag equals it. One rank has no tokens. Some
    rounds are replayed with a hint on the other side of a threshold: a replay picks
    its dispatch and combine by its own hint."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 7168, 8, 32, 2560
    failures = 0
    with EpDispatchCombineOp(_cfg(d, hidden, topk, epr, m), comm) as op:
        # REQUIRE_PAIRED=1: the two-queue rounds must run on two engines here.
        if (
            os.environ.get("REQUIRE_PAIRED") == "1"
            and not op._dev_comm.sdma_paired_engines
        ):
            print(
                f"[rank {rank}] hints: queues q and q ^ 1 not on two engines",
                flush=True,
            )
            failures += 1
        dual, stream = op._v2sdma_thresholds.dual_min, op._v2sdma_thresholds.stream_min
        if rank == 0 and max(dual, stream) > m:
            print(f"# hints: a threshold ({dual}, {stream}) above {m} is not crossed")
        # (hint, epoch bump, the replay's hint or None). Each threshold the hints can
        # reach is crossed both ways (an env threshold of 0 or 1 is not), the
        # streamed combine's first, so round 2 streams onto round 0's tag.
        rounds = [(m, 65534, None), (64, 0, None)]
        for t in dict.fromkeys((stream, dual)):
            if 1 < t <= m:
                rounds += [(t, 0, t - 1), (t - 1, 0, t)]
        rounds += [(16, 0, None), (m, 0, 64), (600, 0, m)]
        rounds += [(min(max(dual, 600), m), 0, 16), (m, 0, None)]
        for r, (hint, bump, again) in enumerate(rounds):
            low = min(hint, again or hint, 600)
            n = 0 if rank == world // 2 else low - (rank * 7) % min(low, 32)
            tag = f"hints round={r} hint={hint}"
            kept = []
            failures += _hint_round(
                d,
                op,
                dev,
                n,
                hint,
                2468 + rank * 13 + r,
                m,
                hidden,
                topk,
                epr,
                tag,
                kept,
            )
            if again is not None:
                failures += _replay_round(
                    d,
                    op,
                    dev,
                    kept[0],
                    again,
                    8642 + rank * 13 + r,
                    m,
                    hidden,
                    topk,
                    epr,
                    f"{tag} replay hint={again}",
                )
            if bump:
                op.cross_device_flag.add_(bump)
                torch.cuda.synchronize()
                dist.barrier()
        errs = op._v2sdma_word_view("errors").cpu().tolist()
        if errs != [0, 0]:
            print(f"[rank {rank}] hints: error counts {errs}", flush=True)
            failures += 1
    return failures


def run_hint_mismatch(d, comm):
    """Rank 0's hint off by one, on the same side of every threshold: the round is
    still right, and every rank counts the mismatch (rank 0 from each peer, each peer
    from rank 0)."""
    rank, world = d.rank, d.world
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    hidden, topk, epr, m = 2048, 8, 8, 64
    with EpDispatchCombineOp(_cfg(d, hidden, topk, epr, m), comm) as op:
        before = op.hint_mismatches()
        hint = 49 if rank == 0 else 48
        failures = _hint_round(
            d, op, dev, 40, hint, 1357 + rank, m, hidden, topk, epr, "hint mismatch"
        )
        counted = op.hint_mismatches() - before
        if world > 1 and counted <= 0:
            print(f"[rank {rank}] hint mismatch: not counted", flush=True)
            failures += 1
    return failures


def run_fold_replay(d, comm):
    """The weight fold and routing replay on fp8 dispatch with scale rows and a bf16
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
        # (rows, indices, hidden as bytes, weights, scales, hidden as float32)
        local = (m, idx.cpu(), _bytes(x).cpu(), w.cpu(), sc.cpu(), x.float().cpu())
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
            ("hidden", _bytes(out[:recv]).cpu(), 2),
            ("weights", out_w[:recv].cpu(), 3),
            ("scales", _bytes(out_s[:recv]).cpu()[:, :sdim], 4),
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
        bad = 0
        n = gathered[rank][0]
        uniq = torch.tensor(
            [len({int(e) // epr for e in row.tolist()}) for row in idx.cpu()],
            dtype=torch.float32,
        )[:, None]
        if n:
            want = gathered[rank][5] * uniq
            got = cout[:n].cpu().float()
            if not torch.allclose(got, want, atol=1e-2, rtol=1e-2):
                diff = (got - want).abs().max().item()
                print(f"[rank {rank}] {tag}: combine max |diff| {diff:.4f}", flush=True)
                bad += 1
        if cw is None or not torch.allclose(
            cw.cpu(), w.cpu() * uniq, atol=1e-5, rtol=1e-5
        ):
            print(f"[rank {rank}] {tag}: folded weights differ", flush=True)
            bad += 1
        return bad

    with EpDispatchCombineOp(_cfg(d, hidden, topk, epr, m, fp8=True), comm) as op:
        x1, w1, s1, g1 = payload(11 + rank)
        *outs, total, routing = op.dispatch(
            x1, w1, s1, idx, return_routing=True, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        rev1 = routing.disp_tok_id_to_src_tok_id_local.clone()
        total1 = int(total.item())
        failures += check_recv("fold", outs, total, rev1, g1)
        failures += round_trip("fold", outs[0], total, routing, w1, g1)

        # Replay with new tokens, weights and scales: the same layout, a folded combine.
        x2, w2, s2, g2 = payload(97 + rank)
        *outs, total = op.dispatch(
            x2, w2, s2, idx, routing=routing, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        if int(total.item()) != total1:
            print(
                f"[rank {rank}] replay: total {int(total.item())} != {total1}",
                flush=True,
            )
            failures += 1
        rev2 = arena_reverse(routing)
        if not torch.equal(rev1[:total1].cpu(), rev2[:total1].cpu()):
            print(f"[rank {rank}] replay: the layout moved", flush=True)
            failures += 1
        failures += check_recv("replay", outs, total, rev2, g2)
        failures += round_trip("replay", outs[0], total, routing, w2, g2)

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
            print(f"[rank {rank}] replay, other indices: the layout moved", flush=True)
            failures += 1
        failures += check_recv("replay idx", outs, total, rev3, g3, ids=ids_b)
        failures += round_trip("replay idx", outs[0], total, routing, w3, g3)

        # A fold after a dispatch without weights runs (no peer waits), then raises
        # on every rank with tokens; the op stays usable.
        *outs, total, routing = op.dispatch(
            x1, None, s1, idx, return_routing=True, max_num_inp_token_across_ranks=m
        )
        expert = outs[0][: int(total.item())].to(torch.bfloat16)
        try:
            op.combine(expert, w1, routing=routing)
            if x1.shape[0]:
                print(
                    f"[rank {rank}] a fold without dispatched weights passed",
                    flush=True,
                )
                failures += 1
        except ValueError:
            pass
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
            print(f"[rank {rank}] a replay of another routing ran", flush=True)
            failures += 1
        except ValueError:
            pass
        *outs, total, routing = op.dispatch(
            x2, w2, s2, idx, return_routing=True, max_num_inp_token_across_ranks=m
        )
        torch.cuda.synchronize()
        dist.barrier()
        failures += check_recv(
            "after refusals",
            outs,
            total,
            routing.disp_tok_id_to_src_tok_id_local,
            g2,
        )
        failures += round_trip("after refusals", outs[0], total, routing, w2, g2)

        # reset() drops the staged bases: a replay of an earlier handle is refused.
        op.reset()
        try:
            op.dispatch(
                x2, w2, s2, idx, routing=routing, max_num_inp_token_across_ranks=m
            )
            print(f"[rank {rank}] a replay after reset() ran", flush=True)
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
    combine = os.environ.get("MORI_V2_SDMA_COMBINE", "auto")

    def cfg(hidden, topk, epr, m, **extra):
        return _cfg(d, hidden, topk, epr, m, **extra)

    failures = 0
    # One communicator PER SHAPE, each with its own unique id. On ROCm 7.0-7.2.x
    # mapping several differently-sized windows into one reservation trips a clr
    # hipMemSetAccess bug (known-issues skill, Issue 2), so every scenario below
    # also gets a communicator of its own.
    for hidden, topk, epr, m in shapes:
        failures += _own_comm(
            d,
            cfg(hidden, topk, epr, m),
            lambda c: run_shape(d, c, hidden, topk, epr, m, loops),
        )
        if d.rank == 0:
            print(
                f"# v2_sdma hidden={hidden} topk={topk} epr={epr} m={m}: done",
                flush=True,
            )

    if graph_replays:
        for empty_all in (False, True):
            failures += _own_comm(
                d,
                cfg(2048, 6, 8, 16),
                lambda c: run_graph(d, c, empty_all, graph_replays),
            )
            if d.rank == 0:
                print(
                    f"# v2_sdma graph empty_all={empty_all}: {graph_replays} replays done",
                    flush=True,
                )

    if back_to_back:
        failures += _own_comm(
            d, cfg(4096, 6, 16, 64), lambda c: run_back_to_back(d, c, back_to_back)
        )
        if d.rank == 0:
            print(f"# v2_sdma back-to-back: {back_to_back} rounds done", flush=True)

    if two_ops:
        # One communicator per op, as a two-batch overlap builds them; B's also holds
        # the closed and the shared-queue op.
        failures += _own_comm(
            d,
            cfg(4096, 6, 16, 64),
            lambda ca: _own_comm(
                d,
                cfg(4096, 6, 16, 32),
                lambda cb: run_two_ops_interleaved(d, ca, cb, two_ops),
                n_ops=3,
            ),
        )
        if d.rank == 0:
            print(f"# v2_sdma two ops interleaved: {two_ops} layers done", flush=True)
        # The second: two-queue rounds with passes that leave a queue idle.
        for m, hint, n_max in ((64, None, 64), (2048, 2048, 16)):
            failures += _own_comm(
                d,
                cfg(4096, 6, 16, m),
                lambda ca: _own_comm(
                    d,
                    cfg(4096, 6, 16, m),
                    lambda cb: run_two_streams_shared_queue(
                        d, ca, cb, 2 * two_ops, m, hint, n_max
                    ),
                ),
            )
        if d.rank == 0:
            print(
                f"# v2_sdma two streams, shared queues: 2 x {2 * two_ops} rounds done",
                flush=True,
            )

    failures += _own_comm(d, cfg(2048, 8, 8, 32), lambda c: run_refused(d, c))
    failures += _own_comm(d, cfg(2048, 8, 8, 32), lambda c: run_call_order(d, c))
    failures += _own_comm(d, cfg(2048, 8, 8, 64), lambda c: run_hint_mismatch(d, c))
    failures += _own_comm(d, cfg(7168, 8, 32, 2560), lambda c: run_hints(d, c))
    failures += _own_comm(
        d, cfg(2048, 8, 8, 256, fp8=True), lambda c: run_fold_replay(d, c)
    )
    if d.rank == 0:
        print(
            "# v2_sdma refusals, call order, hint mismatch, hint thresholds, fold, "
            "replay done",
            flush=True,
        )

    for case in _RES_CASES:
        bad, ooo = _own_comm(
            d, _res_cfg(d, case), lambda c, case=case: run_compact_reserve(d, c, case)
        )
        failures += bad
        # Skewed starts must produce at least one round out of rank order somewhere,
        # or the base bookkeeping went untested.
        if case == "order" and d.world > 1 and d.allreduce_sum(ooo) == 0:
            if d.rank == 0:
                print("# compact reserve order: every round in rank order", flush=True)
            failures += 1
    reserve_runs = ", ".join(_RES_CASES)
    if d.rank == 0:
        print(f"# v2_sdma compact reserve: {reserve_runs}", flush=True)

    total = d.allreduce_sum(failures)
    if d.rank == 0:
        print(
            f"# {'PASS' if total == 0 else 'FAIL'}: {total} failed checks across "
            f"{d.world} ranks, {len(shapes)} shapes x {loops} iterations, "
            f"2 graph scenarios x {graph_replays} replays, "
            f"{back_to_back} back-to-back rounds, {two_ops} two-op layers, call order, "
            f"compact reserve {reserve_runs}, refusals, hints, fold, replay "
            f"(v2_sdma, combine={combine})",
            flush=True,
        )
    dist.destroy_process_group()
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
