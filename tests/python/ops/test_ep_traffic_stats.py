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
"""EP traffic statistics: the per-peer token counts the kernels keep on the device.

Metrics are decided once per process, so this file starts its own workers with
``MORI_METRICS_ENABLE=1``. ``MORI_TEST_EP_STATS_WORLD`` sets the number of ranks
(default 8); ``MORI_TEST_METRICS_DUMP=<directory>`` leaves each case's counts as JSON.
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest
import torch

import mori
import mori.metrics
from tests.python.utils import TorchDistProcessManager
from tests.python.ops.dispatch_combine_test_utils import (
    EpDispatchCombineTestCase,
    start_torch_dist_process_manager,
)
from tests.python.ops.test_dispatch_combine_intranode import _make_intranode_config
from tests.python.ops.test_dispatch_combine_internode_v1 import (
    _make_internode_v1_config,
)
from tests.python.ops.test_dispatch_combine_routing_handle import (
    _do_combine,
    _do_dispatch,
    _gen_layer_data,
)

ROUNDS = 3
# Of each v2 dispatch, for its record.
SAMPLED_TOKENS = 5
HIDDEN = 512
EXPERTS_PER_TOKEN = 4
# bfloat16 tokens: hidden + expert indices + weights + source token id, padded
# to 16 B (XferBytesPerToken).
DISPATCH_BYTES_PER_TOKEN = (
    (HIDDEN * 2 + EXPERTS_PER_TOKEN * 4 + EXPERTS_PER_TOKEN * 4 + 4 + 15) // 16 * 16
)
# hidden + weights.
COMBINE_BYTES_PER_TOKEN = HIDDEN * 2 + EXPERTS_PER_TOKEN * 4


# Run in a process of its own: what is on is decided once per process.
_SWITCH = """
import os
import mori.metrics
from mori.jit.core import _tunable_defines
threads = len(os.listdir("/proc/self/task"))
mori.metrics.series()
print(
    mori.metrics.enabled(),
    "-DMORI_ENABLE_METRICS" in _tunable_defines(),
    mori.metrics.port() != -1,
    len(os.listdir("/proc/self/task")) != threads,
)
"""


@pytest.mark.parametrize(
    "env, on",
    [
        ({}, False),
        ({"MORI_METRICS_ENABLE": "0", "MORI_METRICS_PORT": "9400"}, False),
        ({"MORI_METRICS_ENABLE": "1"}, True),
    ],
)
def test_metrics_are_a_switch_that_is_off_by_default(env, on):
    """Without a MORI_METRICS_* variable nothing counts: no counting code in the kernels
    compiled at run time, no port and no thread."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MORI_METRICS_")}
    out = subprocess.run(
        [sys.executable, "-c", _SWITCH],
        env={**clean, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    enabled, compiled_in, port, threads = out.stdout.split()[-4:]
    assert (enabled, compiled_in) == (str(on), str(on))
    assert (port, threads) == ("False", "False")


@pytest.mark.parametrize("n", [1, 8, 16, 33, 64, 72])
def test_flydsl_layout_is_the_header_s(n):
    """_call_record.py repeats the offsets of include/mori/metrics/call_record.hpp."""
    path = os.path.join(
        os.path.dirname(mori.__file__), "ops/dispatch_combine_v2/_call_record.py"
    )
    spec = importlib.util.spec_from_file_location("_call_record", path)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    want = mori.cpp.ep_call_layout(n)
    names = "SEQ START OP CALLS TICKS MIRROR RING MASK RECW GAP OPEN BEGAN OVER HEADER_WORDS"
    assert [getattr(R, k) for k in names.split()] == want["header"]
    assert [R.HANDLES, R.END_SLOTS, R.REC_COUNTS, R.EARLY] == want["sizes"]
    assert [
        R.row(n), R.BACK, R.total_at(0, n), R.total_at(1, n), R.waited_at(0, n),
        R.waited_at(1, n), R.open_at(0, n), R.open_at(1, n), R.end_at(0, n), R.end_at(1, n), R.seen_at(0, n),
        R.seen_at(1, n), R.seen_at(2, n) // 2,
    ] == want["offsets"]  # fmt: skip


def _world_size():
    return int(os.environ.get("MORI_TEST_EP_STATS_WORLD", "8"))


@pytest.fixture(scope="module")
def stats_workers():
    world = _world_size()
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    with pytest.MonkeyPatch.context() as env:  # inherited by the spawned workers
        env.setenv("MORI_METRICS_ENABLE", "1")
        manager = start_torch_dist_process_manager(world_size=world)
    yield manager, world
    manager.shutdown()


@pytest.fixture
def v2_workers():
    """Fresh processes, without shmem: async_ll and v2_sdma cannot create their SDMA queues where
    something in the process holds one on the same engine."""
    world = _world_size()
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("MORI_METRICS_ENABLE", "1")
        env.setenv("MORI_METRICS_EP_TOKENS", str(SAMPLED_TOKENS))
        env.setenv("MORI_ENABLE_SDMA", "1")
        torch.multiprocessing.set_start_method("spawn", force=True)
        manager = TorchDistProcessManager(init_mori_shmem=False)
        manager.start_workers(world_size=world)
    yield manager, world
    manager.shutdown()


def _run_intranode(rank, world_size, kernel="IntraNode"):
    config = _make_intranode_config(
        rank, world_size, torch.bfloat16, HIDDEN, 128, 4, EXPERTS_PER_TOKEN
    )
    config.gpu_per_node = world_size
    config.kernel_type = getattr(mori.ops.EpDispatchCombineKernelType, kernel)
    op = mori.ops.EpDispatchCombineOp(config)
    # A kernel that times itself has its time series from the start, before any launch.
    timed = {
        s["labels"]["op"]
        for s in mori.metrics.series()
        if s["name"] == "mori_ep_kernel_seconds_total"
    }
    assert timed == {"dispatch", "combine"}, timed
    case = EpDispatchCombineTestCase(config)
    for _ in range(ROUNDS):
        # With result checks: the statistics must not disturb what EP computes.
        case.run_test_once(op, case.gen_test_data(), check_results=True)
    stats = op.get_traffic_stats()
    assert stats is not None, "metrics are on, the op must have statistics"
    series = [s for s in mori.metrics.series() if s["name"].startswith("mori_ep_")]
    return json.dumps(
        {
            "stats": {
                k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in stats.items()
            },
            "series": series,
        }
    )


def _collect(manager, world):
    out = {}
    for _ in range(world):
        rank, result = manager.result_queue.get(timeout=900)
        try:
            out[rank] = json.loads(result)
        except (TypeError, ValueError):
            pytest.fail(f"rank {rank} failed:\n{result}", pytrace=False)
    dump_dir = os.environ.get("MORI_TEST_METRICS_DUMP")
    if dump_dir:
        case = (
            os.environ.get("PYTEST_CURRENT_TEST", "case").split("::")[-1].split(" ")[0]
        )
        with open(os.path.join(dump_dir, f"metrics_series_{case}.json"), "w") as f:
            json.dump({"test": case, "ranks": out}, f)
    return out


# v1 kernel type -> its `kernel` label.
@pytest.mark.parametrize(
    "kernel, label", [("IntraNode", "intranode"), ("IntraNodeLL", "intranode_ll")]
)
def test_intranode_counts_are_consistent_across_ranks(stats_workers, kernel, label):
    manager, world = stats_workers
    for _ in range(world):
        manager.task_queue.put((_run_intranode, (world, kernel)))
    ranks = _collect(manager, world)
    stats = {r: ranks[r]["stats"] for r in range(world)}

    total = 0
    for a in range(world):
        assert stats[a]["dispatch_calls"] == ROUNDS
        assert stats[a]["combine_calls"] == ROUNDS
        # Some time, and nowhere near a second a launch.
        for op in ("dispatch", "combine"):
            assert 0 < stats[a][f"{op}_kernel_seconds"] < ROUNDS, (a, op)
        for b in range(world):
            sent = stats[a]["dispatch_sent"][b]
            assert sent == stats[b]["dispatch_recv"][a], (a, b)
            assert stats[a]["combine_sent"][b] == stats[a]["dispatch_recv"][b], (a, b)
            assert stats[a]["combine_recv"][b] == stats[a]["dispatch_sent"][b], (a, b)
            assert stats[a]["combine_sent"][b] == stats[b]["combine_recv"][a], (a, b)
            total += sent
    assert total > 0, "nothing was counted"

    gpus = set()
    for r in range(world):
        series = ranks[r]["series"]
        own = {s["labels"]["gpu"] for s in series}
        assert len(own) == 1, own
        gpu = own.pop()
        gpus.add(gpu)
        assert {s["labels"]["rank"] for s in series} == {str(r)}

        def value(name, **want):
            hits = [
                s["value"]
                for s in series
                if s["name"] == name
                and all(s["labels"].get(k) == v for k, v in want.items())
            ]
            assert len(hits) == 1, (name, want, hits)
            return hits[0]

        # Tokens that stay on the GPU are `local`, and are not XGMI traffic.
        assert (
            value(
                "mori_ep_tokens_total",
                op="dispatch",
                direction="tx",
                path="local",
                peer_gpu=gpu,
            )
            == stats[r]["dispatch_sent"][r]
        )
        assert not [
            s
            for s in series
            if s["name"] == "mori_ep_xgmi_bytes_total"
            and s["labels"]["peer_gpu"] == gpu
        ]
        xgmi_tokens = [
            s
            for s in series
            if s["name"] == "mori_ep_tokens_total" and s["labels"]["path"] == "xgmi"
        ]
        assert (
            len(xgmi_tokens) == (world - 1) * 4
        )  # peers x (dispatch, combine) x (tx, rx)
        assert not [s for s in series if s["labels"].get("path") == "rdma"]
        for s in xgmi_tokens:
            labels = s["labels"]
            per_token = (
                DISPATCH_BYTES_PER_TOKEN
                if labels["op"] == "dispatch"
                else COMBINE_BYTES_PER_TOKEN
            )
            assert (
                value(
                    "mori_ep_xgmi_bytes_total",
                    op=labels["op"],
                    direction=labels["direction"],
                    peer_gpu=labels["peer_gpu"],
                )
                == s["value"] * per_token
            )
        assert value("mori_ep_calls_total", op="dispatch", impl="v1") == ROUNDS
        for op in ("dispatch", "combine"):
            assert value(
                "mori_ep_kernel_seconds_total", op=op, impl="v1"
            ) == pytest.approx(stats[r][f"{op}_kernel_seconds"])
        assert value("mori_ep_calls_total", op="combine", kernel=label) == ROUNDS
    assert len(gpus) == world, gpus


# Inter-node kernel family, as the test config names it -> its `kernel` label.
INTERNODE_KERNELS = {
    "internode_v1": "internode_v1",
    "internode_v1_ll": "internode_v1ll",
}


def _run_internode_v1(rank, world_size, gpu_per_node, kernel="internode_v1"):
    config = _make_internode_v1_config(
        rank,
        world_size,
        kernel,
        torch.bfloat16,
        HIDDEN,
        128,
        4,
        EXPERTS_PER_TOKEN,
        gpu_per_node,
    )
    op = mori.ops.EpDispatchCombineOp(config)
    timed = {
        s["labels"]["op"]
        for s in mori.metrics.series()
        if s["name"] == "mori_ep_kernel_seconds_total"
    }
    assert timed == {"dispatch", "combine"}, timed
    case = EpDispatchCombineTestCase(config)
    for _ in range(ROUNDS):
        case.run_test_once(op, case.gen_test_data(), check_results=True)
    stats = op.get_traffic_stats()
    assert stats is not None, "metrics are on, the op must have statistics"
    series = [
        s
        for s in mori.metrics.series()
        if s["name"].startswith(("mori_ep_", "mori_gpu_rdma_"))
    ]
    return json.dumps(
        {
            "stats": {
                k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in stats.items()
            },
            "series": series,
        }
    )


def _check_hops(stats, world):
    """A rank's count towards a peer is that peer's count from it, and combine
    returns what dispatch delivered."""
    total = 0
    for a in range(world):
        assert stats[a]["dispatch_calls"] == ROUNDS
        assert stats[a]["combine_calls"] == ROUNDS
        for op in ("dispatch", "combine"):
            assert 0 < stats[a][f"{op}_kernel_seconds"] < ROUNDS, (a, op)
        for b in range(world):
            sent = stats[a]["dispatch_sent"][b]
            assert sent == stats[b]["dispatch_recv"][a], (a, b)
            assert stats[a]["combine_sent"][b] == stats[a]["dispatch_recv"][b], (a, b)
            assert stats[a]["combine_recv"][b] == stats[a]["dispatch_sent"][b], (a, b)
            total += sent
    assert total > 0, "nothing was counted"


@pytest.mark.parametrize("kernel", list(INTERNODE_KERNELS))
def test_internode_v1_kernel_on_one_node(stats_workers, kernel):
    """The inter-node kernels with every rank on one node: no RDMA hop exists."""
    manager, world = stats_workers
    for _ in range(world):
        manager.task_queue.put((_run_internode_v1, (world, world, kernel)))
    ranks = _collect(manager, world)
    _check_hops({r: ranks[r]["stats"] for r in range(world)}, world)
    for r in range(world):
        series = ranks[r]["series"]
        assert not [s for s in series if s["labels"].get("path") == "rdma"]
        calls = [
            s
            for s in series
            if s["name"] == "mori_ep_calls_total"
            and s["labels"]["kernel"] == INTERNODE_KERNELS[kernel]
        ]
        assert sorted(s["value"] for s in calls) == [ROUNDS, ROUNDS]
        for op in ("dispatch", "combine"):
            seconds = [
                s["value"]
                for s in series
                if s["name"] == "mori_ep_kernel_seconds_total"
                and s["labels"]["op"] == op
            ]
            assert seconds == [
                pytest.approx(ranks[r]["stats"][f"{op}_kernel_seconds"])
            ], (r, op)


def _rdma_transport():
    """Whether same-host ranks talk RDMA (MORI_DISABLE_P2P=1) rather than P2P."""
    return os.environ.get("MORI_DISABLE_P2P", "").lower() in ("1", "true", "on")


@pytest.mark.parametrize("kernel", list(INTERNODE_KERNELS))
def test_internode_v1_two_nodes_on_one_box(stats_workers, kernel):
    """Two emulated nodes (gpu_per_node = world / 2): the inter-node hop is only
    ever to the rank with the same place in the other node.

    Same-host peers are reached over P2P unless MORI_DISABLE_P2P=1: only then is
    there RDMA for shmem to count, at least the dispatch tokens times their size."""
    manager, world = stats_workers
    if world < 4:
        pytest.skip("needs at least 4 ranks")
    per_node = world // 2
    for _ in range(world):
        manager.task_queue.put((_run_internode_v1, (world, per_node, kernel)))
    ranks = _collect(manager, world)
    stats = {r: ranks[r]["stats"] for r in range(world)}
    _check_hops(stats, world)

    rdma_tokens = 0
    for a in range(world):
        proxy = (a + per_node) % world  # same place, other node
        for b in range(world):
            same_node = a // per_node == b // per_node
            if not same_node and b != proxy:
                assert stats[a]["dispatch_sent"][b] == 0, (a, b)
        rdma_tokens += stats[a]["dispatch_sent"][proxy]
        series = ranks[a]["series"]
        rdma = [
            s
            for s in series
            if s["name"] == "mori_ep_tokens_total"
            and s["labels"]["path"] == "rdma"
            and s["labels"]["op"] == "dispatch"
            and s["labels"]["direction"] == "tx"
        ]
        assert len(rdma) == 1 and rdma[0]["value"] == stats[a]["dispatch_sent"][proxy]
        puts = sum(
            s["value"]
            for s in series
            if s["name"] == "mori_gpu_rdma_bytes_total"
            and s["labels"]["api"] == "shmem"
            and s["labels"]["op"] == "put"
        )
        if _rdma_transport():
            assert (
                puts >= stats[a]["dispatch_sent"][proxy] * DISPATCH_BYTES_PER_TOKEN
            ), a
        else:
            assert puts == 0, "P2P transport: shmem moved nothing over RDMA"
        for s in series:
            if s["name"] != "mori_gpu_rdma_bytes_total":
                continue
            for key in ("src_ibdev", "dst_ibdev"):  # a netdev only with IPoIB or RoCE
                assert s["labels"][key], (key, s["labels"])
    assert rdma_tokens > 0, "no token crossed the two nodes"


def _run_replay(rank, world_size, kernel, gpu_per_node):
    """What a dispatch + combine pair moves the counters by, then the same pair with the
    dispatch replayed from the first one's routing handle."""
    if kernel == "intranode":
        config = _make_intranode_config(
            rank, world_size, torch.bfloat16, HIDDEN, 128, 4, EXPERTS_PER_TOKEN
        )
        config.gpu_per_node = gpu_per_node
    else:
        config = _make_internode_v1_config(
            rank,
            world_size,
            kernel,
            torch.bfloat16,
            HIDDEN,
            128,
            4,
            EXPERTS_PER_TOKEN,
            gpu_per_node,
        )
    op = mori.ops.EpDispatchCombineOp(config)
    case = EpDispatchCombineTestCase(config)
    data = _gen_layer_data(case, seed=99)
    indices = data[1][rank]

    def read():
        stats = op.get_traffic_stats()
        return {
            k: v.tolist() for k, v in stats.items() if k.endswith(("_sent", "_recv"))
        }

    out, routing = _do_dispatch(op, data, return_routing=True)
    case.sync()
    received = routing.total_recv_token_num.clone()
    want, _ = _do_combine(op, out, indices, routing=routing)
    case.sync()
    first = read()
    replayed, _ = _do_dispatch(op, data, routing=routing)
    case.sync()
    # The count a replay's signal carries is for the statistics: the caller's total stays.
    assert torch.equal(routing.total_recv_token_num, received)
    got, _ = _do_combine(op, replayed, indices, routing=routing)
    case.sync()
    assert torch.equal(got, want)
    return json.dumps({"first": first, "both": read()})


@pytest.mark.parametrize(
    "kernel, nodes", [("intranode", 1), ("internode_v1", 1), ("internode_v1", 2)]
)
def test_a_replayed_dispatch_counts_like_the_first(stats_workers, kernel, nodes):
    manager, world = stats_workers
    if world < 2 * nodes:
        pytest.skip(f"needs at least {2 * nodes} ranks")
    for _ in range(world):
        manager.task_queue.put((_run_replay, (world, kernel, world // nodes)))
    ranks = _collect(manager, world)
    for r in range(world):
        first, both = ranks[r]["first"], ranks[r]["both"]
        assert sum(first["dispatch_sent"]) > 0, r
        for key, value in first.items():
            assert both[key] == [2 * v for v in value], (r, key)


def _v2_op(rank, world_size, tokens, **options):
    """A communicator and a v2 op on it, as context managers."""
    import torch.distributed as dist

    from mori.cco import Communicator, UniqueId
    from mori.ops.dispatch_combine_v2 import (
        EpDispatchCombineConfig,
        EpDispatchCombineOp,
    )

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, 0)
    config = EpDispatchCombineConfig(
        rank=rank,
        world_size=world_size,
        hidden_dim=HIDDEN,
        max_num_inp_token_per_rank=tokens,
        num_experts_per_rank=V2_EXPERTS,
        num_experts_per_token=EXPERTS_PER_TOKEN,
        data_type=torch.bfloat16,
        **options,
    )
    comm = Communicator.init(
        world_size, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=1 << 30
    )
    return comm, lambda: EpDispatchCombineOp(config, comm)


V2_EXPERTS = 4
# The ops of _run_v2_records.
V2_OPS = {
    "hip": dict(kernel_backend="hip"),
    "flydsl": dict(kernel_backend="flydsl"),
    "scatter": dict(kernel_backend="hip", combine_mode="scatter"),
    "async_ll": dict(kernel_backend="hip", async_ll=True),
    "v2_sdma": dict(kernel_backend="hip", v2_sdma=True),
}


def _run_v2_records(rank, world_size, name):
    """Dispatches, two of them open at once where the op allows it and then combined the other
    way round: what the records say of each call next to what the routes say."""
    from mori.ops.dispatch_combine_v2 import EpDispatchRoutingHandle

    tokens, device = 48, torch.device("cuda", rank)
    paired = name in ("scatter", "async_ll", "v2_sdma")  # no snapshot handles
    gen = torch.Generator().manual_seed(rank)
    bad, layer, ids_of, sent_to = [], 0, {}, {}
    comm, make = _v2_op(rank, world_size, tokens, **V2_OPS[name])
    hint = dict(max_num_inp_token_across_ranks=tokens) if name == "v2_sdma" else {}
    with comm, make() as op:
        for _ in range(ROUNDS):
            opened = []
            for _ in range(1 if paired else 2):
                layer += 1
                n = int(torch.randint(1, tokens + 1, (1,), generator=gen))
                scores = torch.rand(n, world_size * V2_EXPERTS, generator=gen)
                ids = scores.argsort(1)[:, :EXPERTS_PER_TOKEN].int()
                reached = torch.zeros(n, world_size, dtype=torch.bool)
                reached.scatter_(1, (ids // V2_EXPERTS).long(), True)
                ids_of[layer], sent_to[layer] = ids, reached.sum(0).tolist()
                x = torch.randn(n, HIDDEN, device=device).bfloat16()
                got = op.dispatch(
                    x,
                    torch.ones(n, EXPERTS_PER_TOKEN, device=device),
                    None,
                    ids.to(device),
                    return_routing=True,
                    snapshot=not paired,
                    layer_id=layer,
                    **hint,
                )
                torch.cuda.synchronize()
                comm.barrier()
                rows, routing = got[0].clone(), got[5]
                if opened:  # one of the two through a save and a restore
                    routing = EpDispatchRoutingHandle.from_tensors(
                        routing.tensors(), cur_rank_num_token=n, call=routing.call
                    )
                opened.append((rows, routing))
            for rows, routing in reversed(opened):
                op.combine(rows, None, routing=routing)
                torch.cuda.synchronize()
                comm.barrier()
        records, stats = op.call_records(), op.get_traffic_stats()
        half = int(records["seq"][len(records["seq"]) // 2])
        later = op.call_records(since=half)
    # The last combine is in the totals, and in the records once another call has started.
    calls = 2 * layer
    if stats["dispatch_calls"] + stats["combine_calls"] != calls:
        bad.append(f"{stats['dispatch_calls']} + {stats['combine_calls']} calls")
    for way in ("sent", "recv"):
        back = "recv" if way == "sent" else "sent"
        if not torch.equal(stats[f"dispatch_{way}"], stats[f"combine_{back}"]):
            bad.append(f"dispatch_{way} is not combine_{back}")
    if records["seq"].tolist() != list(range(1, calls)):
        bad.append(f"calls {records['seq'].tolist()}")
    if later["seq"].tolist() != list(range(half + 1, calls)):
        bad.append(f"calls {later['seq'].tolist()} after {half}")
    for k, layer in enumerate(records["layer"].tolist()):
        dispatched = records["op"][k] == 0
        mine = records["sent" if dispatched else "recv"][k].tolist()
        if mine != sent_to[layer]:
            bad.append(f"layer {layer}: {mine}, not {sent_to[layer]}")
        # A first launch waits for the peers to compile.
        if not 0 < records["us"][k] < 6e7:
            bad.append(f"layer {layer}: {records['us'][k]} us")
        if not dispatched:
            continue
        ids = ids_of[layer]
        if records["tokens"][k] != len(ids):
            bad.append(f"layer {layer}: {records['tokens'][k]} tokens of {len(ids)}")
        arrived = records["arrive_us"][k]
        if name != "async_ll" and not (0 <= arrived).all():
            bad.append(f"layer {layer}: arrivals {arrived}")
        if (arrived > records["us"][k] + 1).any():
            bad.append(f"layer {layer}: arrivals {arrived} in {records['us'][k]} us")
        routes = {tuple(row) for row in ids.tolist()}
        kept = [tuple(row) for row in records["experts"][k].tolist() if row[0] >= 0]
        if len(kept) != min(len(ids), SAMPLED_TOKENS) or not routes.issuperset(kept):
            bad.append(f"layer {layer}: sampled {kept}")
    return json.dumps(bad)


@pytest.mark.parametrize("name", list(V2_OPS))
def test_v2_records_every_call(v2_workers, name):
    if name == "flydsl":
        pytest.importorskip("flydsl")
    manager, world = v2_workers
    for _ in range(world):
        manager.task_queue.put((_run_v2_records, (world, name)))
    bad = {r: b for r, b in _collect(manager, world).items() if b}
    assert not bad, bad


LATE_RANK, LATE_SECONDS = 1, 0.02


def _run_v2_late(rank, world_size):
    tokens, device = 16, torch.device("cuda", rank)
    ids = torch.arange(tokens * EXPERTS_PER_TOKEN, dtype=torch.int32, device=device)
    ids = ids.view(tokens, -1) % (world_size * V2_EXPERTS)
    x = torch.ones(tokens, HIDDEN, device=device).bfloat16()
    w = torch.ones(tokens, EXPERTS_PER_TOKEN, device=device)
    comm, make = _v2_op(rank, world_size, tokens, kernel_backend="hip")
    with comm, make() as op:

        def pair():
            rows, *_, routing = op.dispatch(x, w, None, ids, return_routing=True)
            torch.cuda.synchronize()
            comm.barrier()
            op.combine(rows, None, routing=routing)
            torch.cuda.synchronize()
            comm.barrier()

        pair()  # compiles
        before = op.get_traffic_stats()["dispatch_waited_seconds"]
        for _ in range(ROUNDS):
            if rank == LATE_RANK:
                time.sleep(LATE_SECONDS)
            pair()
        waited = op.get_traffic_stats()["dispatch_waited_seconds"] - before
        published = {
            s["labels"]["peer_gpu"]
            for s in mori.metrics.series()
            if s["name"] == "mori_ep_peer_wait_seconds_total"
            and s["labels"]["op"] == "dispatch"
        }
    return json.dumps({"waited": waited.tolist(), "published": sorted(published)})


def test_the_wait_metric_names_the_late_rank(v2_workers):
    manager, world = v2_workers
    if world < 3:
        pytest.skip("needs at least 3 ranks")
    for _ in range(world):
        manager.task_queue.put((_run_v2_late, (world,)))
    late = ROUNDS * LATE_SECONDS
    for r, got in _collect(manager, world).items():
        waited = got["waited"]
        if r == LATE_RANK:
            assert max(waited) < late / 2, waited
        else:
            assert waited[LATE_RANK] > late / 2, (r, waited)
            others = [v for p, v in enumerate(waited) if p != LATE_RANK]
            assert max(others) < waited[LATE_RANK] / 2, (r, waited)
            assert got["published"], r
