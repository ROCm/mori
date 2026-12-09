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
import mori
import os

import torch
import torch.distributed as dist
import argparse
import time
from tqdm import tqdm

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")

kernel_type_map = {
    "v0": mori.ops.EpDispatchCombineKernelType.InterNode,
    "v1": mori.ops.EpDispatchCombineKernelType.InterNodeV1,
    "v1_ll": mori.ops.EpDispatchCombineKernelType.InterNodeV1LL,
    "async_ll": mori.ops.EpDispatchCombineKernelType.AsyncLL,
}

_CLI_TO_KERNEL_TYPE_NAME = {
    "v0": "InterNode",
    "v1": "InterNodeV1",
    "v1_ll": "InterNodeV1LL",
    "async_ll": "AsyncLL",
}

_FP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)

# Relative improvement a candidate needs to replace the current best during
# tuning. Default 0 (any improvement wins); raise via MORI_EP_TUNING_MARGIN
# for a clearer-win requirement. Must be relative, not an absolute unit: a
# fixed threshold cannot work across the whole operating range (e.g. a 1.0
# GB/s bandwidth margin used to be ~40% of the sweep's spread at 4 tokens
# but under 2% at large ones).
#
# `os.environ.get(k, default)` only substitutes default when the var is
# *unset* -- MORI_EP_TUNING_MARGIN="" would reach float("") and crash at
# import time, so fall back on an empty string too.
_TUNING_MARGIN = float(os.environ.get("MORI_EP_TUNING_MARGIN") or "0.0")

# Rounds benchmarked per config, shared by both --cmd bench and --cmd tuning
# (each candidate during a sweep) so the two measure on equal footing --
# bench's own number for a config should be comparable to what tuning saw
# for that same config during its sweep. Override with MORI_EP_ROUNDS.
#
# Default 30 (was 10): the CCO/GDA low-latency kernels reach steady state far
# more slowly than the shmem/IBGDA ones -- at 10 measured rounds their per-round
# fabric jitter does not average out and the mean swings ~20% run to run, while
# shmem is already stable by round 3. 30 rounds averages that jitter down to a
# few percent so a single bench is reproducible without a same-session A/B. The
# extra rounds cost is small at these token counts; lower it for a faster,
# noisier sweep.
_EP_ROUNDS = int(os.environ.get("MORI_EP_ROUNDS") or "30")

# Leading timed rounds to discard from the stats. Override with MORI_EP_DROP_ROUNDS.
#
# Default 1: drop round 0 only, the same for both backends -- kept symmetric on
# purpose so cco and shmem are measured identically rather than each tuned to its
# own warm-up length. There is a real start transient after the dist.barrier()
# that precedes the timed loop. It is worse and longer on the CCO/GDA path (first round
# ~1.6-2.5x steady, still elevated through round ~2) than on shmem (recovered by
# round 1). If you want that transient out of the reported Best/Worst, raise this
# (e.g. MORI_EP_DROP_ROUNDS=3 covers the CCO ramp); it is left at 1 by default so
# the default number matches the historical one and both backends drop the same.
_EP_DROP_ROUNDS = int(os.environ.get("MORI_EP_DROP_ROUNDS") or "1")

# In-loop warmup rounds run before the timed loop, discarded. Override with
# MORI_EP_WARMUP.
#
# Default 20 (was a hardcoded 3): 3 is enough for shmem but leaves the CCO/GDA
# kernels in their transient, which biases the first *timed* rounds high. 20
# warmup rounds put every timed round in steady state; combined with the higher
# _EP_ROUNDS above, CCO combine at small token counts stops reading ~15% high.
# Warmup rounds are cheaper than timed ones (no per-round events), so this is
# nearly free; it matters most on the CCO backend and is harmless for shmem.
_EP_WARMUP = int(os.environ.get("MORI_EP_WARMUP") or "20")

# Diagnostic only (default off): sync + cross-rank barrier after each timed round.
# The timed loop otherwise free-runs with no per-round barrier, so ranks drift and
# a round that catches a large skew reads slow -- which is the main source of the
# combine Best/Worst spread on this 2-node harness. Turning this on re-aligns the
# ranks every round, so the per-round COMBINE latency reflects the kernel rather
# than accumulated drift: if the combine spread collapses toward shmem's with this
# on, the spread was drift, not the kernel. NOTE: it also serialises rounds and
# folds the barrier wait into the NEXT round's dispatch window (the dispatch/
# combine share one boundary event), so DISPATCH numbers are meaningless in this
# mode -- read only the combine distribution. Not for real perf numbers.
_EP_PERROUND_SYNC = os.environ.get(
    "MORI_EP_PERROUND_SYNC", "0"
).strip().lower() not in (
    "",
    "0",
    "false",
    "no",
)
# Rounds folded into one e2e CUDA graph.
#
# 1 is the number that answers "what does one pair cost": a replay of a one-round graph is
# a single launch covering dispatch+combine, against the two launches the eager per-phase
# timings pay. What it buys is that launch gap, so it shows up at the short end and fades
# once the round is long -- on 2x MI300X EP16, hidden 7168, num-qp 1, e2e minus phase sum
# runs -5 to -20us from 1 to 16 tokens per rank and is +0.1us at 64, by which point the
# saving is smaller than bench's own run-to-run spread.
#
# Raising it amortizes the replay and lets consecutive rounds overlap, which moves the
# per-round figure *down*, not up: at 64 tokens, 159.3 / 155.4 / 149.3 / 149.7us for
# 1 / 2 / 4 / 8. That is a sustained-loop number rather than the cost of one pair, so it
# stays opt-in.
_E2E_ITERS = int(os.environ.get("MORI_EP_E2E_ITERS") or "1")

if _EP_ROUNDS <= _EP_DROP_ROUNDS + 1:
    # Both call sites drop the first _EP_DROP_ROUNDS rounds (`all_data[_EP_DROP_ROUNDS:]`);
    # with too few left this leaves an empty/one-row tensor and _compute_stats'
    # .min()/.max()/.mean() blow up with a shape error that says nothing about
    # rounds being the cause. Need at least 2 kept rounds.
    raise ValueError(
        f"MORI_EP_ROUNDS ({_EP_ROUNDS}) must exceed MORI_EP_DROP_ROUNDS "
        f"({_EP_DROP_ROUNDS}) by at least 2 so >=2 timed rounds remain"
    )

# Debug aid only, no effect on selection: print every candidate's full
# PrettyTable (same _print_phase_table bench uses) instead of just the
# one-line "disp sel=... comb sel=..." summary, so a candidate's raw
# Best/Worst/Average can be compared directly against a --cmd bench run of
# that same block/warp/rdma without re-deriving it from the summary line.
_TUNING_VERBOSE = os.environ.get("MORI_EP_TUNING_VERBOSE", "0") == "1"

# Variance-aware winner selection (default off). The sweep normally picks the
# config with the lowest grand-mean latency (_beats). With MORI_EP_TUNING_TAIL=1
# it instead picks, among the configs whose mean is within MORI_EP_TUNING_TAIL_TOL
# of the best mean, the one with the smallest round-to-round STD (lat_std) -- the
# most reproducible of the near-best configs, for a serving path that cares about
# a tight, predictable latency more than the last microsecond of the average.
# Selecting on the std of the per-round means (not a single worst sample) is what
# makes this robust; it is only meaningful with enough rounds (raise
# MORI_EP_ROUNDS) so the std is estimated well, and ideally averaged over several
# tuning passes. Note: on this 2-node rig the spread is largely intrinsic fabric
# jitter (a per-round barrier and the RDMA QoS lane both barely move it), so this
# trades a little mean for a modestly tighter distribution, not a dramatic one.
_TUNING_TAIL = os.environ.get("MORI_EP_TUNING_TAIL", "0") == "1"
_TUNING_TAIL_TOL = float(os.environ.get("MORI_EP_TUNING_TAIL_TOL") or "0.05")


def _beats(new_lat, new_cfg, best_lat, best_cfg):
    """Should *new_cfg* replace *best_cfg* as the tuning winner?

    Selection metric is the grand-mean latency (lower is better) -- the same
    quantity _build_phase_stats/_compute_stats compute and this file prints
    as "Average", not a separate slowest-rank bandwidth figure. Picking a
    config on one metric while reporting another let a config win the sweep
    on paper yet look worse in the printed table it was supposedly chosen
    from; using the printed number for both closes that gap by construction.

    Wins outright past the margin; within it, ties break on the
    lexicographically smaller (block_num, warp_per_block, rdma_block_num)
    tuple, so a tie resolves to the smaller geometry rather than to whichever
    candidate happened to be measured first.

    The tie-break cannot fire under the current sweep, which visits
    block/warp/rdma in ascending order: new_cfg is then always greater than
    best_cfg. That is deliberate, not an accident to rely on -- but note what
    would happen if the sweep were reordered or parallelized. The caller
    overwrites best_lat with the winner's latency, so a tie-break win at
    MORI_EP_TUNING_MARGIN > 0 installs a *worse* latency as the new baseline,
    and the next comparison is made against it: the incumbent can ratchet
    steadily worse, each step individually "within the margin". Before
    changing the visit order, split the comparison baseline from the selected
    candidate -- keep the best latency ever seen for the margin test and let
    only cfg/stats follow the tie-break.
    """
    if best_cfg is None:
        return True
    if new_lat < best_lat * (1.0 - _TUNING_MARGIN):
        return True
    if new_lat <= best_lat * (1.0 + _TUNING_MARGIN) and new_cfg < best_cfg:
        return True
    return False


def _launch_params_str(block_num, warp_per_block, rdma_block_num):
    """Render one phase's launch geometry for a table title.

    -1 means "not overridden on the command line", in which case the op resolves
    the value itself (from the tuning config, else a built-in default), so the
    number that ends up running is not known here -- say `auto` rather than
    print -1 as if it were a block count.
    """

    def _v(x):
        return "auto" if x is None or x < 0 else str(x)

    return f"block={_v(block_num)} warp={_v(warp_per_block)} rdma={_v(rdma_block_num)}"


def _is_ll_kernel(kernel_type):
    return kernel_type in (
        mori.ops.EpDispatchCombineKernelType.InterNodeV1LL,
        mori.ops.EpDispatchCombineKernelType.AsyncLL,
    )


def _headline_bw(stats, kernel_type):
    """The winner's bandwidth for the JSON's top-level bandwidth_gbps.

    Which of the recorded bandwidths is the meaningful one depends on the
    kernel: LL kernels move their payload over xGMI (reported as LL bandwidth),
    v1 over RDMA. bandwidth_gbps is that pick, so a reader does not have to
    know the rule; avg_rdma/xgmi/ll_bandwidth_gbps are all saved alongside it
    regardless.

    The grand mean -- the same number this file prints as the table's
    "Average" row, so a saved rule can be checked against a --cmd bench run of
    that block/warp/rdma without re-deriving anything. It used to be the
    slowest-rank mean instead, purely so it stayed comparable with rules
    written by older code: save_tuning_result gated overwriting on
    `new_bw > old_bw`, and reading higher than a same-performance old entry
    would have overwritten still-good rules. That gate is gone (nothing
    numeric decides overwrites now), and with it the reason to report a
    quantity nothing else prints.

    Rules already on disk keep their slowest-rank value until re-tuned, so
    bandwidth_gbps is only comparable within one tuning run's output -- which
    is all it was ever good for, given two runs come from different hosts and
    load. The slowest-rank figure is still printed next to the winner in the
    sweep's summary, as a straggler check, just not saved.
    """
    return stats["ll"][2] if _is_ll_kernel(kernel_type) else stats["rdma"][2]


def _perf_report():
    """Import the shared perf emitter module.

    This script is launched by torchrun as a file path (not ``-m``), so the
    repo root is not guaranteed to be importable; inject it first.
    """
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import tests.python.perf_report as perf_report

    return perf_report


def _rdma_atomics_disabled():
    val = os.environ.get("MORI_EP_DISABLE_RDMA_ATOMICS", "")
    return val != "" and val.lower() not in ("0", "false", "off", "no")


def _emit_internode_perf(
    bench_stats,
    world_size,
    max_tokens,
    kernel_type,
    dtype,
    combine_dtype,
    quant_type,
    num_qp,
    hidden_dim,
):
    """Emit an internode EP dispatch/combine perf record (global rank 0 only).

    ``bench_stats`` is ``(disp_tuple, comb_tuple)`` where each tuple is
    ``(xgmi, rdma, ll, lat)`` and each of those is ``(worst, best, avg)``.

    Reporting must never break the benchmark, so any failure is swallowed.
    """
    try:
        perf_report = _perf_report()

        def _best_bw(triple):
            return round(float(triple[1]), 2)

        def _avg_lat(triple):
            return round(float(triple[2]), 2)

        disp, comb = bench_stats
        disp_xgmi, disp_rdma, disp_ll, disp_lat = disp
        comb_xgmi, comb_rdma, comb_ll, comb_lat = comb

        params = {
            "world_size": world_size,
            "max_tokens": max_tokens,
            "kernel_type": kernel_type,
            "dtype": perf_report.dtype_label(dtype),
            "combine_dtype": perf_report.dtype_label(
                dtype if combine_dtype is None else combine_dtype
            ),
            "quant_type": quant_type,
            "num_qp": num_qp,
            "hidden_dim": hidden_dim,
        }
        # Only present for the atomic-free variant, so records from runs that predate the option
        # keep the same series/dedup key in tools/perf/build_report.py.
        if _rdma_atomics_disabled():
            params["atomic_free"] = True

        perf_report.record_perf(
            category="internode_ep",
            params=params,
            metrics={
                "dispatch_rdma_bw_gbps": _best_bw(disp_rdma),
                "dispatch_xgmi_bw_gbps": _best_bw(disp_xgmi),
                "dispatch_ll_bw_gbps": _best_bw(disp_ll),
                "dispatch_lat_us": _avg_lat(disp_lat),
                "combine_rdma_bw_gbps": _best_bw(comb_rdma),
                "combine_xgmi_bw_gbps": _best_bw(comb_xgmi),
                "combine_ll_bw_gbps": _best_bw(comb_ll),
                "combine_lat_us": _avg_lat(comb_lat),
            },
        )
    except Exception as exc:  # pragma: no cover
        print(f"[perf_report] internode emit failed: {exc}")


def _is_fp4x2_dtype(dtype):
    return _FP4_DTYPE is not None and dtype is _FP4_DTYPE


_FP4_E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def unpack_fp4x2(fp4x2_tensor, dtype=torch.bfloat16):
    """Unpack float4_e2m1fn_x2 tensor [*, H] to float [*, H*2]."""
    raw = fp4x2_tensor.view(torch.uint8)
    low = raw & 0x0F
    high = (raw >> 4) & 0x0F
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=dtype, device=raw.device)
    result = torch.stack([lut[low.long()], lut[high.long()]], dim=-1)
    return result.reshape(*raw.shape[:-1], raw.shape[-1] * 2)


def _save_internode_tuning_result(
    config_path,
    config,
    max_num_token,
    dispatch_hidden_dim,
    combine_hidden_dim,
    combine_data_type,
    best_disp_config,
    best_disp_bw,
    best_comb_config,
    best_comb_bw,
    best_disp_all_bw=None,  # dict with rdma/xgmi/ll/lat stats or None
    best_comb_all_bw=None,
):
    from pathlib import Path
    from mori.ops.tuning_config import (
        BANDWIDTH_METRIC_GRAND_MEAN,
        BANDWIDTH_METRIC_KEY,
        TuningConfigManager,
        dtype_to_config_str,
        build_config_filename,
        quant_type_to_config_str,
        kernel_type_to_config_str,
        detect_gpu_model,
    )
    from mori.jit.config import detect_gpu_arch

    gpu_arch = detect_gpu_arch()
    gpu_model = detect_gpu_model()
    kernel_type_name = kernel_type_to_config_str(config.kernel_type)
    disp_dtype_str = dtype_to_config_str(config.data_type)
    comb_dtype_str = dtype_to_config_str(combine_data_type)
    qt_str = quant_type_to_config_str(config.quant_type)

    metadata = {
        "gpu_arch": gpu_arch,
        "gpu_model": gpu_model,
        "kernel_type": kernel_type_name,
        "ep_size": config.world_size,
    }

    def _stats_avg(stats, key):
        return stats[key][2] if stats else 0.0

    dispatch_entry = {
        "dtype": disp_dtype_str,
        "num_tokens": max_num_token,
        "hidden_dim": dispatch_hidden_dim,
        "topk": config.num_experts_per_token,
        "block_num": best_disp_config[0],
        "rdma_block_num": best_disp_config[2],
        "warp_per_block": best_disp_config[1],
        "bandwidth_gbps": round(best_disp_bw, 2),
        "avg_rdma_bandwidth_gbps": round(_stats_avg(best_disp_all_bw, "rdma"), 2),
        "avg_xgmi_bandwidth_gbps": round(_stats_avg(best_disp_all_bw, "xgmi"), 2),
        "avg_ll_bandwidth_gbps": round(_stats_avg(best_disp_all_bw, "ll"), 2),
        "avg_latency_us": round(_stats_avg(best_disp_all_bw, "lat"), 2),
        BANDWIDTH_METRIC_KEY: BANDWIDTH_METRIC_GRAND_MEAN,
    }

    combine_entry = {
        "dtype": comb_dtype_str,
        "num_tokens": max_num_token,
        "hidden_dim": combine_hidden_dim,
        "topk": config.num_experts_per_token,
        "zero_copy": False,
        "quant_type": qt_str,
        "block_num": best_comb_config[0],
        "rdma_block_num": best_comb_config[2],
        "warp_per_block": best_comb_config[1],
        "bandwidth_gbps": round(best_comb_bw, 2),
        "avg_rdma_bandwidth_gbps": round(_stats_avg(best_comb_all_bw, "rdma"), 2),
        "avg_xgmi_bandwidth_gbps": round(_stats_avg(best_comb_all_bw, "xgmi"), 2),
        "avg_ll_bandwidth_gbps": round(_stats_avg(best_comb_all_bw, "ll"), 2),
        "avg_latency_us": round(_stats_avg(best_comb_all_bw, "lat"), 2),
        BANDWIDTH_METRIC_KEY: BANDWIDTH_METRIC_GRAND_MEAN,
    }

    if config_path == "auto":
        repo_tuning_dir = (
            Path(__file__).resolve().parents[3]
            / "python"
            / "mori"
            / "ops"
            / "tuning_configs"
        )
        dispatch_path = str(
            repo_tuning_dir
            / build_config_filename(
                gpu_arch,
                kernel_type_name,
                config.world_size,
                gpu_model,
                "dispatch",
            )
        )
        combine_path = str(
            repo_tuning_dir
            / build_config_filename(
                gpu_arch,
                kernel_type_name,
                config.world_size,
                gpu_model,
                "combine",
            )
        )
    else:
        base = config_path.rsplit(".", 1)[0] if "." in config_path else config_path
        dispatch_path = f"{base}_dispatch.json"
        combine_path = f"{base}_combine.json"

    dispatch_metadata = {**metadata, "phase": "dispatch"}
    combine_metadata = {**metadata, "phase": "combine"}

    TuningConfigManager.save_tuning_result(
        dispatch_path,
        dispatch_metadata,
        dispatch_entry,
        phase="dispatch",
    )
    TuningConfigManager.save_tuning_result(
        combine_path,
        combine_metadata,
        combine_entry,
        phase="combine",
    )
    print(f"Tuning config saved to: {dispatch_path} + {combine_path}")


def compute_rdma_algo_token_count(
    topk_idx: torch.Tensor,
    num_experts_per_rank: int,
    gpu_per_node: int,
    world_size: int,
    kernel_type=None,
) -> int:
    """Compute the RDMA algorithm token count using the same method as DeepEP.

    DeepEP (test_internode.py lines 58-61) defines the RDMA bandwidth numerator as
    the total number of (token, destination-node) pairs emitted by this rank,
    counting the local node too.  This is the "algorithm bandwidth" figure — the
    physical cross-node count is (num_nodes - 1) / num_nodes of this value.

    For the v1_ll kernel, no deduplication is performed across expert slots, so
    each token contributes one entry per node (num_token_per_rank * num_nodes).

    Args:
        topk_idx:            [T, K] int32 tensor of global expert IDs for this rank's
                             tokens (as produced by gen_test_data; no -1 entries).
        num_experts_per_rank: from EpDispatchCombineConfig.
        gpu_per_node:        GPUs per node.
        world_size:          total number of ranks.
        kernel_type:         EpDispatchCombineKernelType (optional).  When set to
                             InterNodeV1LL the count is num_token * num_nodes
                             (no dedup); otherwise the deduplicating DeepEP
                             formula is used.

    Returns:
        Integer count of (token, destination-node) pairs, equivalent to
        DeepEP's ``rdma_idx.ne(-1).sum().item()``.
    """
    num_nodes = world_size // gpu_per_node

    # v1_ll does not deduplicate across expert slots in the kernel, so every
    # token contributes one entry for every node unconditionally.
    if kernel_type == mori.ops.EpDispatchCombineKernelType.InterNodeV1LL:
        return topk_idx.shape[0] * num_nodes

    num_experts_per_node = num_experts_per_rank * gpu_per_node

    # Map each selected expert to the node that owns it — mirrors DeepEP:
    #   rdma_idx = topk_idx // (num_experts // num_nodes)
    node_idx = (topk_idx // num_experts_per_node).long()  # [T, K]

    # Mark which nodes are visited by each token (deduplicates across the K
    # expert slots) — vectorised equivalent of DeepEP's inplace_unique followed
    # by ne(-1).sum():
    #   inplace_unique(rdma_idx, num_nodes)
    #   num_rdma_token_sent = rdma_idx.ne(-1).sum().item()
    node_presence = torch.zeros(
        topk_idx.shape[0], num_nodes, dtype=torch.bool, device=topk_idx.device
    )
    node_presence.scatter_(1, node_idx, True)  # [T, num_nodes]

    return node_presence.sum().item()


class EpDispatchCombineTestCase:
    def __init__(
        self,
        rank,
        gpu_per_node,
        world_size,
        max_tokens,
        kernel_type,
        num_qp,
        quant_type="none",
        dtype=torch.bfloat16,
        hidden_dim=7168,
        combine_dtype=None,
        max_total_recv_tokens=0,
        topk=8,
        num_experts_per_rank=None,
        scale_dim=32,
        scale_type_size=4,
    ):
        self.rank = rank
        self.gpu_per_node = gpu_per_node
        self.world_size = world_size

        self.dispatch_data_type = dtype
        self.combine_data_type = combine_dtype if combine_dtype is not None else dtype
        self.dispatch_hidden_dim = (
            hidden_dim // 2 if _is_fp4x2_dtype(dtype) else hidden_dim
        )
        if _is_fp4x2_dtype(dtype) and not _is_fp4x2_dtype(self.combine_data_type):
            self.combine_hidden_dim = self.dispatch_hidden_dim * 2
        elif not _is_fp4x2_dtype(dtype) and _is_fp4x2_dtype(self.combine_data_type):
            self.combine_hidden_dim = self.dispatch_hidden_dim // 2
        else:
            self.combine_hidden_dim = self.dispatch_hidden_dim

        if num_experts_per_rank is None:
            assert (
                256 % self.world_size == 0
            ), f"world_size={self.world_size} must divide 256 (total experts)"
            num_experts_per_rank = 256 // self.world_size
        assert scale_type_size in (1, 4), "scale_type_size must be 1 (e8m0) or 4 (fp32)"
        self.config = mori.ops.EpDispatchCombineConfig(
            data_type=dtype,
            rank=self.rank,
            world_size=self.world_size,
            hidden_dim=max(self.dispatch_hidden_dim, self.combine_hidden_dim),
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
            max_num_inp_token_per_rank=max_tokens,
            num_experts_per_rank=num_experts_per_rank,
            num_experts_per_token=topk,
            warp_num_per_block=8,
            block_num=96,
            max_token_type_size=2,
            kernel_type=kernel_type_map[kernel_type],
            gpu_per_node=self.gpu_per_node,
            rdma_block_num=64,
            num_qp_per_pe=num_qp,
            quant_type=quant_type,
            max_total_recv_tokens=max_total_recv_tokens,
        )

    def setup(self):
        local_rank = self.rank % self.gpu_per_node
        torch.cuda.set_device(local_rank)
        self.device = torch.device("cuda", local_rank)

        dist.init_process_group(
            backend="cpu:gloo",
            rank=self.rank,
            world_size=self.world_size,
        )

        print("init process group done")
        world_group = torch.distributed.group.WORLD
        assert world_group is not None

        print("process group ok")
        torch._C._distributed_c10d._register_process_group("default", world_group)
        mori.shmem.shmem_torch_process_group_init("default")

        print(f"I'm pe {mori.shmem.shmem_mype()} in {mori.shmem.shmem_npes()} pes")

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(999)

    def cleanup(self):
        mori.shmem.shmem_finalize()
        dist.destroy_process_group()

    def _allgather_with_token_num_padding(self, input, max_token_num):
        shape = list(input.shape)

        pad_shape = shape.copy()
        pad_shape[0] = max_token_num - shape[0]

        target_shape = shape.copy()
        target_shape[0] = max_token_num

        output = [
            torch.zeros(
                target_shape,
                dtype=input.dtype,
                device=input.device,
            )
            for _ in range(self.world_size)
        ]
        padded_input = torch.cat(
            [
                input,
                torch.zeros(
                    pad_shape,
                    dtype=input.dtype,
                    device=input.device,
                ),
            ],
            0,
        )
        dist.all_gather(output, padded_input)
        return output

    def gen_test_data(
        self,
        max_num_token,
        use_max_token_num=False,
        only_my_rank=False,
        sentinel_pattern=None,
    ):
        hidden_dim = self.dispatch_hidden_dim
        keep_ranks = {self.rank} if only_my_rank else set(range(self.world_size))

        # gen num_tokens
        if use_max_token_num:
            num_token = torch.tensor(
                [max_num_token for i in range(self.world_size)]
            ).to(self.device)
        else:
            num_token = torch.randint(
                1,
                max_num_token + 1,
                [self.world_size],
                generator=self.rng,
                device=self.device,
            )

        # A mixed op (MORI_SMALL_LL=1) picks its path from the largest count of any rank.
        self._max_tokens_hint = int(num_token.max())

        # gen indices - vectorized version for speed
        num_total_experts = self.config.num_experts_per_rank * self.config.world_size
        all_rank_indices = [None] * self.world_size
        for r in range(self.world_size):
            num_tok = num_token[r].item()
            random_vals = torch.rand(
                num_tok,
                num_total_experts,
                generator=self.rng,
                device=self.device,
            )
            indices = torch.argsort(random_vals, dim=1)[
                :, : self.config.num_experts_per_token
            ]
            if sentinel_pattern is not None and num_tok > 0:
                k = self.config.num_experts_per_token
                if sentinel_pattern == "every_other":
                    sentinel_slots = list(range(1, k, 2))
                elif sentinel_pattern == "first_only":
                    sentinel_slots = list(range(1, k))
                elif isinstance(sentinel_pattern, int):
                    assert (
                        0 <= sentinel_pattern < k
                    ), f"sentinel_pattern={sentinel_pattern} must be in [0, k={k})"
                    sentinel_slots = list(range(k - sentinel_pattern, k))
                else:
                    raise ValueError(f"Unknown sentinel_pattern: {sentinel_pattern!r}")
                for j in sentinel_slots:
                    indices[:, j] = -1
            if r in keep_ranks:
                all_rank_indices[r] = indices.to(torch.int32)
            del random_vals, indices

        # gen weights
        all_rank_weights = [None] * self.world_size
        for r in range(self.world_size):
            w = torch.rand(
                num_token[r],
                self.config.num_experts_per_token,
                dtype=torch.float32,
                generator=self.rng,
                device=self.device,
            )
            if r in keep_ranks:
                all_rank_weights[r] = w
            else:
                del w

        # gen scales
        all_rank_scales = [None] * self.world_size
        for r in range(self.world_size):
            if self.config.scale_type_size == 1:
                # e8m0-sized scales: raw bytes, compared bitwise
                s = torch.randint(
                    0,
                    256,
                    (num_token[r], self.config.scale_dim),
                    dtype=torch.uint8,
                    generator=self.rng,
                    device=self.device,
                )
            else:
                s = torch.rand(
                    num_token[r],
                    self.config.scale_dim,
                    dtype=torch.float32,
                    generator=self.rng,
                    device=self.device,
                )
            if r in keep_ranks:
                all_rank_scales[r] = s
            else:
                del s

        all_rank_input = [None] * self.world_size
        for r in range(self.world_size):
            data_fp32 = torch.randn(
                num_token[r],
                hidden_dim,
                dtype=torch.float32,
                generator=self.rng,
                device=self.device,
            )
            if _is_fp4x2_dtype(self.dispatch_data_type):
                data = torch.randint(
                    0,
                    256,
                    (num_token[r], hidden_dim),
                    dtype=torch.uint8,
                    generator=self.rng,
                    device=self.device,
                )
                data = data.view(_FP4_DTYPE)
            else:
                data = data_fp32.to(self.dispatch_data_type)
            del data_fp32
            if r in keep_ranks:
                all_rank_input[r] = data
            else:
                del data

        return (
            num_token,
            all_rank_indices,
            all_rank_input,
            all_rank_weights,
            all_rank_scales,
        )

    def _convert_for_combine(self, dispatch_output):
        """Convert dispatch output to combine dtype if cross-type."""
        if self.combine_data_type == self.dispatch_data_type:
            return dispatch_output
        if _is_fp4x2_dtype(self.dispatch_data_type):
            return unpack_fp4x2(dispatch_output, dtype=self.combine_data_type)
        return dispatch_output.to(self.combine_data_type)

    def _dst_rank_hits(self, indices):
        """[tokens, world] bool: the ranks each token goes to (-1 slots go nowhere)."""
        valid = indices >= 0
        dst = torch.where(valid, indices // self.config.num_experts_per_rank, 0).long()
        hits = torch.zeros(
            indices.shape[0],
            self.config.world_size,
            dtype=torch.int32,
            device=indices.device,
        )
        return hits.scatter_add_(1, dst, valid.int()) > 0

    def count_token_num(self, all_rank_indices):
        ws = self.config.world_size
        gpn = self.config.gpu_per_node
        node_of = torch.arange(ws, device=self.device) // gpn
        num_nodes = (ws + gpn - 1) // gpn
        # Per-rank counts
        rank_counts = torch.zeros(ws, dtype=torch.int32, device=self.device)
        rank_counts_remote_recv = torch.zeros_like(rank_counts)
        rank_counts_remote_send = torch.zeros_like(rank_counts)

        for src_rank, indices in enumerate(all_rank_indices):
            src_node = src_rank // gpn
            hits = self._dst_rank_hits(indices)
            # All ranks that receive each token, and those of them on another node
            rank_counts += hits.sum(dim=0, dtype=torch.int32)
            rank_counts_remote_recv += (hits & (node_of != src_node)).sum(
                dim=0, dtype=torch.int32
            )
            # Sending side (dedup by node: count once if token goes to a remote node)
            node_hits = torch.zeros(
                hits.shape[0], num_nodes, dtype=torch.int32, device=self.device
            ).index_add_(1, node_of, hits.int())
            per_node = (node_hits > 0).sum(dim=0, dtype=torch.int32)
            rank_counts_remote_send[src_rank] += per_node.sum() - per_node[src_node]

        if self.config.rank == 0:
            print("Rank counts (deduplicated):", rank_counts)
        return rank_counts, rank_counts_remote_recv, rank_counts_remote_send

    def run_dispatch(
        self,
        op,
        token,
        weights,
        scales,
        indices,
        block_num=-1,
        rdma_block_num=-1,
        warp_per_block=-1,
    ):
        if op.config.kernel_type in (mori.ops.EpDispatchCombineKernelType.AsyncLL,):
            ret = op.dispatch(
                token,
                weights,
                scales,
                indices,
                block_num=block_num,
                rdma_block_num=rdma_block_num,
                warp_per_block=warp_per_block,
            )
            op.dispatch_recv(block_num=block_num, warp_per_block=warp_per_block)
        else:
            hint = {}
            if getattr(op, "accepts_max_tokens_hint", False):
                hint["max_tokens_across_ranks"] = self._max_tokens_hint
            ret = op.dispatch(
                token,
                weights,
                scales,
                indices,
                block_num=block_num,
                rdma_block_num=rdma_block_num,
                warp_per_block=warp_per_block,
                **hint,
            )
        return ret

    def run_combine(
        self,
        op,
        token,
        weights,
        indices,
        block_num=-1,
        rdma_block_num=-1,
        warp_per_block=-1,
    ):
        if op.config.kernel_type in (mori.ops.EpDispatchCombineKernelType.AsyncLL,):
            ret = op.combine(
                token,
                weights,
                indices,
                block_num=block_num,
                rdma_block_num=rdma_block_num,
                warp_per_block=warp_per_block,
            )
            op.combine_recv(block_num=block_num, warp_per_block=warp_per_block)
        else:
            ret = op.combine(
                token,
                weights,
                indices,
                block_num=block_num,
                rdma_block_num=rdma_block_num,
                warp_per_block=warp_per_block,
            )
        return ret

    def _check_combine(
        self,
        all_rank_num_token,
        all_rank_indices,
        all_rank_input,
        all_rank_weights,
        combine_output,
        combine_output_weight,
    ):
        """Each of this rank's tokens comes back summed once per distinct rank it
        went to; torch.allclose per token, for all tokens at once."""
        combine_data_type = self.combine_data_type
        n = int(all_rank_num_token[self.rank])
        indices = all_rank_indices[self.rank][:n]
        unique_pes = self._dst_rank_hits(indices).sum(dim=1)
        routed = unique_pes > 0

        inp = all_rank_input[self.rank][:n]
        if _is_fp4x2_dtype(self.dispatch_data_type):
            inp_converted = unpack_fp4x2(inp, dtype=combine_data_type)
        else:
            inp_converted = inp.to(combine_data_type)
        expected = (inp_converted.to(torch.float32) * unique_pes[:, None]).to(
            combine_data_type
        )

        atol, rtol = 1e-2, 1e-2
        tol = torch.full((n,), atol, device=self.device)
        if combine_data_type in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        ):
            tol = (2.0 * unique_pes).clamp(min=atol)
            rtol = max(rtol, 0.15)
        got, want = combine_output[:n].float(), expected.float()
        # torch.isclose with a per-token atol: equal, or within tolerance. A NaN is
        # never close, so it fails the token.
        close = (got == want) | ((got - want).abs() <= tol[:, None] + rtol * want.abs())
        bad = torch.nonzero(routed & ~close.all(dim=1)).flatten()
        if bad.numel():
            i = int(bad[0])
            pes = [
                idx // self.config.num_experts_per_rank
                for idx in indices[i].tolist()
                if idx >= 0
            ]
            unique_innode_pes = len(
                [
                    pe
                    for pe in set(pes)
                    if (pe // self.gpu_per_node == self.rank // self.gpu_per_node)
                ]
            )
            print(
                self.rank,
                f"token {i} pes {pes} unique pes {len(set(pes))} unique innode pes "
                f"{unique_innode_pes} ({bad.numel()} tokens bad)",
            )
            print(
                f"{self.rank} got: ",
                combine_output[i],
                f"{self.rank} expected: ",
                expected[i],
                all_rank_input[self.rank][i],
            )
            assert False

        if combine_output_weight is not None:
            got_weight = combine_output_weight[:n]
            expected_weight = all_rank_weights[self.rank][:n] * unique_pes[:, None]
            bad = torch.nonzero(
                routed
                & ~torch.isclose(got_weight, expected_weight, atol=1e-5, rtol=1e-5).all(
                    dim=1
                )
            ).flatten()
            if bad.numel():
                i = int(bad[0])
                if self.config.rank == 0:
                    print(f"Weight mismatch for token {i} ({bad.numel()} tokens bad):")
                    print(f"  indices[{i}]: {indices[i].tolist()}")
                    print(f"  unique_pes: {int(unique_pes[i])}")
                    print(f"  got_weight: {got_weight[i]}")
                    print(
                        f"  expected_weight (weights[{i}] * {int(unique_pes[i])}): "
                        f"{expected_weight[i]}"
                    )
                    print(f"  original weights[{i}]: {all_rank_weights[self.rank][i]}")
                    print(f"  diff: {torch.abs(got_weight[i] - expected_weight[i])}")
                    print(
                        f"  max_diff: {torch.abs(got_weight[i] - expected_weight[i]).max()}"
                    )
                assert False, f"Weight assertion failed for token {i}"

    def run_test_once(self, op, test_data, error_round, round):
        (
            all_rank_num_token,
            all_rank_indices,
            all_rank_input,
            all_rank_weights,
            all_rank_scales,
        ) = test_data

        (
            dispatch_output,
            dispatch_weights,
            dispatch_scales,
            dispatch_indices,
            dispatch_recv_num_token,
        ) = self.run_dispatch(
            op,
            all_rank_input[self.rank],
            all_rank_weights[self.rank],
            all_rank_scales[self.rank],
            all_rank_indices[self.rank],
        )
        torch.cuda.synchronize()

        rank_counts, _, _ = self.count_token_num(all_rank_indices)

        src_token_pos = op.get_dispatch_src_token_pos()
        recv_token_num = src_token_pos.numel()

        # Check recv token num
        print(f"rank {self.rank} recv {recv_token_num} tokens")
        token_num_pass = rank_counts[self.rank] == recv_token_num
        if not token_num_pass:
            print(
                f"rank {self.rank} expected token num {rank_counts[self.rank]} got {recv_token_num}"
            )
            assert False

        # Check token equality: every received row against the row it was sent
        # from, all rows at once (decode_send_flat_idx, vectorized).
        stride = op.max_num_tokens_to_send()
        pos = src_token_pos.long()
        src_pe, src_tok = pos // stride, pos % stride
        num_token = all_rank_num_token.long()
        in_range = (src_pe < self.world_size) & (
            src_tok < num_token[src_pe.clamp(max=self.world_size - 1)]
        )
        assert bool(in_range.all()), (
            f"rank {self.rank} received rows from no sent token: "
            f"{pos[~in_range][:8].tolist()}"
        )
        sent_row = (torch.cumsum(num_token, 0) - num_token)[src_pe] + src_tok

        def check_rows(name, got, per_rank, as_bytes=False):
            want = torch.cat(per_rank)[sent_row]
            got = got[:recv_token_num]
            if as_bytes:
                got, want = got.view(torch.uint8), want.view(torch.uint8)
            bad = torch.nonzero((got != want).any(dim=1)).flatten()
            if bad.numel():
                i = int(bad[0])
                print(
                    f"rank {self.rank} {name} {i} of {recv_token_num} wrong "
                    f"(from pe {int(src_pe[i])} token {int(src_tok[i])}), "
                    f"{bad.numel()} rows bad: expected {want[i]} got {got[i]}"
                )
                assert False

        check_rows(
            "token",
            dispatch_output,
            all_rank_input,
            as_bytes=_is_fp4x2_dtype(self.config.data_type),
        )
        if dispatch_weights is not None:
            check_rows("weights of token", dispatch_weights, all_rank_weights)
        check_rows("indices of token", dispatch_indices, all_rank_indices)
        check_rows("scales of token", dispatch_scales, all_rank_scales)

        if self.rank % self.gpu_per_node == 0:
            print(f"Node {self.rank // self.gpu_per_node} Dispatch Pass")

        # NOTE: weight combine not implemented yet
        if op.config.kernel_type in (mori.ops.EpDispatchCombineKernelType.AsyncLL,):
            dispatch_weights = None
        combine_input = self._convert_for_combine(dispatch_output)
        combine_output, combine_output_weight = self.run_combine(
            op, combine_input, dispatch_weights, all_rank_indices[self.rank]
        )
        torch.cuda.synchronize()
        combine_data_type = self.combine_data_type
        if not _is_fp4x2_dtype(combine_data_type):
            self._check_combine(
                all_rank_num_token,
                all_rank_indices,
                all_rank_input,
                all_rank_weights,
                combine_output,
                combine_output_weight if dispatch_weights is not None else None,
            )
        if self.rank % self.gpu_per_node == 0:
            print(f"Node {self.rank // self.gpu_per_node} Combine Pass")

    def test_dispatch_combine(self):
        error_round = set()
        op = mori.ops.EpDispatchCombineOp(self.config)
        for i in range(500):
            if self.rank == 0:
                print(f"Round {i} begin")
            test_data = self.gen_test_data(
                max_num_token=self.config.max_num_inp_token_per_rank,
                use_max_token_num=False,
            )
            if self.rank == 0:
                print(f"Round {i} gen test_data done")
            self.run_test_once(op, test_data, error_round, i)
        print(
            "rank: ",
            self.rank,
            "error times: ",
            len(error_round),
            "appear round: ",
            error_round,
        )

        del op

    def test_sentinel_dispatch_combine(
        self, sentinel_pattern="every_other", num_rounds=50
    ):
        """Default-path dispatch/combine with -1 routing sentinel expert IDs."""
        # -1 sentinel skipping is implemented for IntraNode and InterNodeV1 only.
        if self.config.kernel_type != mori.ops.EpDispatchCombineKernelType.InterNodeV1:
            if self.rank == 0:
                print(
                    "test_sentinel_dispatch_combine: skipping kernel without "
                    f"-1 sentinel support ({self.config.kernel_type})"
                )
            return
        error_round = set()
        op = mori.ops.EpDispatchCombineOp(self.config)
        for i in range(num_rounds):
            if self.rank == 0:
                print(f"Sentinel round {i} begin (pattern={sentinel_pattern!r})")
            test_data = self.gen_test_data(
                max_num_token=self.config.max_num_inp_token_per_rank,
                use_max_token_num=False,
                sentinel_pattern=sentinel_pattern,
            )
            self.run_test_once(op, test_data, error_round, i)
        if self.rank == 0:
            print(
                f"Sentinel test done: {len(error_round)} failing rounds out of {num_rounds}"
            )
        del op

    def stress_dispatch_combine(self):
        op = mori.ops.EpDispatchCombineOp(self.config)
        num_test_data = 128
        sync_interval = 128
        is_cross_type = self.combine_data_type != self.dispatch_data_type

        if self.rank == 0:
            print("Stress Test")
        test_data_list = [
            self.gen_test_data(
                max_num_token=self.config.max_num_inp_token_per_rank,
                use_max_token_num=False,
            )
            for i in range(num_test_data)
        ]
        for i in tqdm(range(5000)):
            (
                all_rank_num_token,
                all_rank_indices,
                all_rank_input,
                all_rank_weights,
                all_rank_scales,
            ) = test_data_list[i % num_test_data]
            (
                dispatch_output,
                dispatch_weights,
                dispatch_scales,
                dispatch_indices,
                dispatch_recv_num_token,
            ) = self.run_dispatch(
                op,
                all_rank_input[self.rank],
                all_rank_weights[self.rank],
                all_rank_scales[self.rank],
                all_rank_indices[self.rank],
            )
            combine_input = self._convert_for_combine(dispatch_output)
            combine_output, combine_output_weight = self.run_combine(
                op, combine_input, None, all_rank_indices[self.rank]
            )
            if i % sync_interval == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()

        if is_cross_type:
            if self.rank == 0:
                print(
                    "Skipping CUDA Graph stress test (cross-type not supported in graph)"
                )
        else:
            if self.rank == 0:
                print("Stress Test with CUDA Graph")
            test_data = self.gen_test_data(
                max_num_token=self.config.max_num_inp_token_per_rank,
                use_max_token_num=False,
            )
            (
                all_rank_num_token,
                all_rank_indices,
                all_rank_input,
                all_rank_weights,
                all_rank_scales,
            ) = test_data
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                (
                    dispatch_output,
                    dispatch_weights,
                    dispatch_scales,
                    dispatch_indices,
                    dispatch_recv_num_token,
                ) = self.run_dispatch(
                    op,
                    all_rank_input[self.rank],
                    all_rank_weights[self.rank],
                    all_rank_scales[self.rank],
                    all_rank_indices[self.rank],
                )
                combine_output, combine_output_weight = self.run_combine(
                    op, dispatch_output, None, all_rank_indices[self.rank]
                )
            torch.cuda.synchronize()

            for i in tqdm(range(5000)):
                g.replay()
                torch.cuda.synchronize()
                time.sleep(0.0001)

        del op

    def stress_accuracy_dispatch_combine(
        self, rounds=5000, num_datasets=8, check_interval=128
    ):
        """Back-to-back eager rounds like stress, with every round's results verified.

        Separate from stress on purpose: the per-round checks run between dispatch and
        combine, which changes the timing that unverified stress relies on to provoke hangs
        and faults. Supported for InterNodeV1/V1LL (not fp4).
        """
        kt = mori.ops.EpDispatchCombineKernelType
        if self.config.kernel_type not in (kt.InterNodeV1, kt.InterNodeV1LL):
            raise ValueError(
                f"stress_accuracy supports InterNodeV1/V1LL, not {self.config.kernel_type}"
            )
        if _is_fp4x2_dtype(self.dispatch_data_type) or _is_fp4x2_dtype(
            self.combine_data_type
        ):
            raise ValueError("stress_accuracy does not support fp4")
        rounds = int(os.environ.get("MORI_STRESS_ROUNDS") or rounds)
        op = mori.ops.EpDispatchCombineOp(self.config)
        if self.rank == 0:
            print(f"Stress Accuracy Test (every round verified, {rounds} rounds)")
        self._stress_verified_rounds(op, rounds, num_datasets, check_interval)
        del op

    def _stress_verified_rounds(self, op, rounds, num_datasets, check_interval):
        """Stress's back-to-back eager rounds, with every round's results verified.

        Each round is checked like run_test_once: received count, dispatched tokens/indices/
        weights/scales (exact) and combined tokens/weights. Checks run on the GPU in stream
        order -- dispatch output before combine is launched, combine output before the next
        dispatch -- and mismatch counts stay on the device; the host only syncs every
        check_interval rounds, so rounds keep running back-to-back. A signalling race shows
        up as wrong data rather than a hang, which unverified stress cannot see.
        """
        cfg = self.config
        stride = op.max_num_tokens_to_send()
        max_tok = cfg.max_num_inp_token_per_rank
        epr = cfg.num_experts_per_rank
        k = cfg.num_experts_per_token
        src_pos = op.get_dispatch_src_token_pos_buffer()

        # Same tolerances as run_test_once, including the per-token widening for fp8 combine.
        atol, rtol = 1e-2, 1e-2
        fp8_combine = self.combine_data_type in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        )
        comb_rtol = max(rtol, 0.15) if fp8_combine else rtol

        # Every rank generates every rank's data from the same seed, so each dataset is
        # padded into [world, max_tok, ...] tensors that can be gathered by (src_pe, src_tok).
        datasets = []
        for _ in range(num_datasets):
            num_token, idx_l, inp_l, w_l, s_l = self.gen_test_data(
                max_num_token=max_tok, use_max_token_num=False
            )
            d = {}
            d["inp"] = torch.zeros(
                self.world_size,
                max_tok,
                inp_l[0].shape[1],
                dtype=inp_l[0].dtype,
                device=self.device,
            )
            d["idx"] = torch.full(
                (self.world_size, max_tok, k), -1, dtype=torch.int32, device=self.device
            )
            d["w"] = torch.zeros(self.world_size, max_tok, k, device=self.device)
            d["s"] = torch.zeros(
                self.world_size,
                max_tok,
                cfg.scale_dim,
                dtype=torch.uint8 if cfg.scale_type_size == 1 else torch.float32,
                device=self.device,
            )
            recv_cnt = 0
            for r in range(self.world_size):
                n = int(num_token[r])
                d["inp"][r, :n] = inp_l[r]
                d["idx"][r, :n] = idx_l[r]
                d["w"][r, :n] = w_l[r]
                d["s"][r, :n] = s_l[r]
                recv_cnt += int(((idx_l[r] // epr) == self.rank).any(dim=1).sum())
            # combine of a token = its input times the number of distinct dest PEs
            pes = torch.sort(idx_l[self.rank].long() // epr, dim=1).values
            uniq = 1 + (pes[:, 1:] != pes[:, :-1]).sum(dim=1)
            d["comb_exp"] = (
                inp_l[self.rank].to(self.combine_data_type).float() * uniq[:, None]
            ).to(self.combine_data_type)
            d["comb_w_exp"] = w_l[self.rank] * uniq[:, None]
            d["comb_atol"] = (
                (2.0 * uniq).clamp(min=atol)
                if fp8_combine
                else torch.full_like(uniq, atol)
            ).float()[:, None]
            d["n_my"], d["recv_cnt"] = int(num_token[self.rank]), recv_cnt
            del idx_l, inp_l, w_l, s_l
            datasets.append(d)
        torch.cuda.synchronize()
        dist.barrier()

        cats = [
            "recv_count",
            "disp_token",
            "disp_index",
            "disp_weight_scale",
            "comb_token",
            "comb_weight",
        ]
        errs = torch.zeros(rounds, len(cats), dtype=torch.int64, device=self.device)
        got_total = torch.zeros(rounds, dtype=torch.int64, device=self.device)
        # Self-check of the checker: corrupt one received element at this round on rank 0.
        inject_round = int(os.environ.get("MORI_STRESS_VERIFY_INJECT_ROUND", "-1"))
        # MORI_STRESS_JITTER=<max_us>: before each dispatch every rank spins its GPU for a random
        # 0..max_us, drawn independently per rank, so ranks enter each round out of step and
        # cross-round windows (flag resets, barriers) get exercised with varying overlap.
        jitter_us = int(os.environ.get("MORI_STRESS_JITTER", "0"))
        jitter_cycles = []
        if jitter_us > 0:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            torch.cuda._sleep(1000)
            s.record()
            torch.cuda._sleep(1_000_000)
            e.record()
            torch.cuda.synchronize()
            cycles_per_us = 1_000_000 / (s.elapsed_time(e) * 1000)
            g = torch.Generator().manual_seed(1000 + self.rank)
            jitter_cycles = [
                int(us * cycles_per_us)
                for us in torch.randint(
                    0, jitter_us + 1, (rounds,), generator=g
                ).tolist()
            ]
            if self.rank == 0:
                print(f"Stress jitter: 0..{jitter_us} us per rank before each dispatch")
        t0 = time.time()
        done = 0
        failed = False
        for i in tqdm(range(rounds), disable=self.rank != 0):
            d = datasets[i % num_datasets]
            n_my, n = d["n_my"], d["recv_cnt"]
            r = self.rank
            if jitter_cycles:
                torch.cuda._sleep(jitter_cycles[i])
            out, out_w, out_s, out_idx, total = self.run_dispatch(
                op,
                d["inp"][r, :n_my],
                d["w"][r, :n_my],
                d["s"][r, :n_my],
                d["idx"][r, :n_my],
            )
            if i == inject_round and self.rank == 0 and n > 0:
                out[0].view(torch.uint8)[1] ^= 0x40
            e = errs[i]
            got_total[i] = total.view(()).long()
            e[0] = (total.view(()).long() != n).long()
            pos = src_pos[:n].long()
            spe, stok = pos // stride, pos % stride
            e[1] = (out[:n] != d["inp"][spe, stok]).any(dim=1).sum()
            e[2] = (out_idx[:n] != d["idx"][spe, stok]).any(dim=1).sum()
            if out_w is not None:
                e[3] += (out_w[:n] != d["w"][spe, stok]).any(dim=1).sum()
            if out_s is not None:
                e[3] += (out_s[:n] != d["s"][spe, stok]).any(dim=1).sum()

            comb_out, comb_w = self.run_combine(
                op, self._convert_for_combine(out), out_w, d["idx"][r, :n_my]
            )
            exp = d["comb_exp"].float()
            e[4] = (
                (
                    (comb_out[:n_my].float() - exp).abs()
                    > d["comb_atol"] + comb_rtol * exp.abs()
                )
                .any(dim=1)
                .sum()
            )
            if out_w is not None and comb_w is not None:
                e[5] = (
                    (
                        ~torch.isclose(
                            comb_w[:n_my], d["comb_w_exp"], atol=1e-5, rtol=1e-5
                        )
                    )
                    .any(dim=1)
                    .sum()
                )

            if (i + 1) % check_interval == 0 or i == rounds - 1:
                tot = torch.tensor([int(errs[: i + 1].sum())], dtype=torch.int64)
                dist.all_reduce(tot)
                done = i + 1
                if int(tot) > 0:
                    failed = True
                    bad = torch.nonzero(errs[: i + 1].sum(dim=1)).flatten().tolist()
                    if bad:
                        first = bad[0]
                        detail = {
                            c: int(v) for c, v in zip(cats, errs[first].tolist()) if v
                        }
                        print(
                            f"rank {self.rank} FAIL: first bad round {first} "
                            f"(dataset {first % num_datasets}): {detail}; recv expected "
                            f"{datasets[first % num_datasets]['recv_cnt']} got "
                            f"{int(got_total[first])}"
                        )
                    break

        totals = dict(zip(cats, errs[:done].sum(dim=0).tolist()))
        print(
            f"rank {self.rank} stress accuracy {'FAIL' if failed else 'PASS'}: {done} rounds "
            f"in {time.time() - t0:.0f}s, bad rows {totals}"
        )
        dist.barrier()
        assert not failed, f"rank {self.rank}: stress_accuracy produced wrong results"

    def measure_e2e(
        self,
        op,
        test_data,
        disp_block_num=-1,
        disp_rdma_block_num=-1,
        disp_warp_per_block=-1,
        comb_block_num=-1,
        comb_rdma_block_num=-1,
        comb_warp_per_block=-1,
        repeat=None,
    ):
        """Grand-mean latency of one dispatch->combine round, replayed from a CUDA graph.

        The per-phase numbers everywhere else are eager launches, so their sum charges a
        host launch gap twice and still omits whatever runs between the two phases --
        neither is what a caller pays for the pair. This captures _E2E_ITERS rounds into
        one graph and replays it as a unit, so at the default of one iteration the pair
        costs a single launch and the result has to land below the phase sum.

        Only the two kernels go into the graph. The cross-dtype convert the test needs
        (it has no experts, so it feeds dispatch's own output back into combine) is
        hoisted out, because a real stack hands combine the expert output already in the
        combine dtype. Kernel time depends on the routing and recv-count bookkeeping the
        op keeps on device, not on the payload values, so freezing one buffer and reusing
        it for every replay does not change the work.

        Statistics match _compute_stats -- round 0 dropped, then mean over ranks and mean
        over rounds. Returns the grand mean in µs, or None if capture fails.
        """
        if repeat is None:
            repeat = _EP_ROUNDS
        (
            _,
            all_rank_indices,
            all_rank_input,
            all_rank_weights,
            all_rank_scales,
        ) = test_data

        # combine_in=None converts inline (what the eager warmup rounds want); passing a
        # frozen buffer keeps the convert out of the captured graph.
        def one_round(combine_in=None):
            (dispatch_output, _, _, _, _) = self.run_dispatch(
                op,
                all_rank_input[self.rank],
                all_rank_weights[self.rank],
                all_rank_scales[self.rank],
                all_rank_indices[self.rank],
                block_num=disp_block_num,
                rdma_block_num=disp_rdma_block_num,
                warp_per_block=disp_warp_per_block,
            )
            self.run_combine(
                op,
                (
                    self._convert_for_combine(dispatch_output)
                    if combine_in is None
                    else combine_in
                ),
                None,
                all_rank_indices[self.rank],
                block_num=comb_block_num,
                rdma_block_num=comb_rdma_block_num,
                warp_per_block=comb_warp_per_block,
            )
            return dispatch_output

        # A replay must find the op in the same state the capture started from, so run
        # the pair eagerly first: the recv-token bookkeeping the kernels keep is what
        # decides how much work a replay does.
        for _ in range(2):
            last_dispatch_out = one_round()
        # Same-dtype needs no buffer: _convert_for_combine hands back the dispatch output
        # itself, so nothing extra lands in the graph either way.
        combine_input_buf = None
        if self.combine_data_type != self.dispatch_data_type:
            combine_input_buf = self._convert_for_combine(last_dispatch_out).clone()
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        failure = ""
        try:
            with torch.cuda.graph(graph):
                for _ in range(_E2E_ITERS):
                    one_round(combine_input_buf)
        except Exception as exc:  # noqa: BLE001 - capture support is shape-dependent
            failure = str(exc)
        # Give up together or not at all. Capture allocates, so it can fail on one rank
        # and succeed on the rest, and a lone early return would leave everyone else
        # blocked in the barrier below -- a hang, rather than a skipped metric.
        vote = torch.tensor([0 if failure else 1], dtype=torch.int32)
        dist.all_reduce(vote, op=dist.ReduceOp.MIN)
        if vote.item() == 0:
            if failure:
                print(f"E2E: rank {self.rank} could not capture the graph: {failure}")
            if self.rank == 0:
                print("E2E: skipped (capture failed on at least one rank).")
            return None
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        graph.replay()  # warm the replay itself
        torch.cuda.synchronize()
        dist.barrier()
        for i in range(repeat):
            starts[i].record()
            graph.replay()
            ends[i].record()
        torch.cuda.synchronize()

        # ms for _E2E_ITERS rounds -> µs for one round
        local = torch.tensor(
            [s.elapsed_time(e) * 1000.0 / _E2E_ITERS for s, e in zip(starts, ends)],
            dtype=torch.float64,
        )
        gathered = [
            torch.zeros(repeat, dtype=torch.float64) for _ in range(self.world_size)
        ]
        dist.all_gather(gathered, local)
        data = torch.stack(gathered)  # (world_size, repeat)
        # Drop the same leading rounds the phase stats drop, for the same reason: the
        # first replays after the barrier are still in the start transient.
        drop = _EP_DROP_ROUNDS if repeat > _EP_DROP_ROUNDS + 1 else 0
        kept = data[:, drop:]
        return kept.mean(dim=0).mean().item()

    def run_bench_once(
        self,
        max_num_token,
        op,
        test_data,
        repeat=10,
        disp_block_num=-1,
        disp_rdma_block_num=-1,
        disp_warp_per_block=-1,
        comb_block_num=-1,
        comb_rdma_block_num=-1,
        comb_warp_per_block=-1,
    ):
        num_events = 3 * repeat + 1
        events = [torch.cuda.Event(enable_timing=True) for i in range(num_events)]

        (
            all_rank_num_token,
            all_rank_indices,
            all_rank_input,
            all_rank_weights,
            all_rank_scales,
        ) = test_data

        warmup_rounds = _EP_WARMUP
        for i in range(warmup_rounds):
            (
                dispatch_output,
                dispatch_weights,
                dispatch_scales,
                dispatch_indices,
                dispatch_recv_num_token,
            ) = self.run_dispatch(
                op,
                all_rank_input[self.rank],
                all_rank_weights[self.rank],
                all_rank_scales[self.rank],
                all_rank_indices[self.rank],
                block_num=disp_block_num,
                rdma_block_num=disp_rdma_block_num,
                warp_per_block=disp_warp_per_block,
            )
            if i == warmup_rounds - 1:
                torch.cuda.synchronize()
                total_recv_num_token = dispatch_recv_num_token[0].item()
            combine_input = self._convert_for_combine(dispatch_output)
            combine_output, combine_output_weight = self.run_combine(
                op,
                combine_input,
                None,
                all_rank_indices[self.rank],
                block_num=comb_block_num,
                rdma_block_num=comb_rdma_block_num,
                warp_per_block=comb_warp_per_block,
            )
            torch.cuda.synchronize()
        total_rdma_recv_num_token = compute_rdma_algo_token_count(
            topk_idx=all_rank_indices[self.rank],
            num_experts_per_rank=self.config.num_experts_per_rank,
            gpu_per_node=self.config.gpu_per_node,
            world_size=self.config.world_size,
            kernel_type=op.config.kernel_type,
        )
        print(
            f"rank {self.rank} recv {total_recv_num_token} tokens {total_rdma_recv_num_token} rdma tokens"
        )

        if hasattr(mori.cpp, "get_debug_time_buf"):
            my_times = op.get_debug_time_buf()
            my_times.zero_()
            if hasattr(mori.cpp, "get_debug_time_offset"):
                my_offsets = op.get_debug_time_offset()
                my_offsets.zero_()

        torch.cuda.synchronize()
        dist.barrier()
        events[0].record()
        for i in range(repeat):
            (
                dispatch_output,
                dispatch_weights,
                dispatch_scales,
                dispatch_indices,
                dispatch_recv_num_token,
            ) = self.run_dispatch(
                op,
                all_rank_input[self.rank],
                all_rank_weights[self.rank],
                all_rank_scales[self.rank],
                all_rank_indices[self.rank],
                block_num=disp_block_num,
                rdma_block_num=disp_rdma_block_num,
                warp_per_block=disp_warp_per_block,
            )
            events[3 * i + 1].record()
            combine_input = self._convert_for_combine(dispatch_output)
            events[3 * i + 2].record()
            combine_output, combine_output_weight = self.run_combine(
                op,
                combine_input,
                None,
                all_rank_indices[self.rank],
                block_num=comb_block_num,
                rdma_block_num=comb_rdma_block_num,
                warp_per_block=comb_warp_per_block,
            )
            events[3 * i + 3].record()
            if _EP_PERROUND_SYNC:
                # Re-align ranks each round so the combine distribution reflects
                # the kernel, not accumulated cross-rank drift. Diagnostic only;
                # see _EP_PERROUND_SYNC. The combine events above are already
                # recorded, so combine timing stays clean; dispatch does not.
                torch.cuda.synchronize()
                dist.barrier()
        torch.cuda.synchronize()

        disp_element_size = all_rank_input[self.rank].element_size()
        disp_total_bytes = (
            total_recv_num_token * self.dispatch_hidden_dim * disp_element_size
        )
        comb_element_size = torch.tensor(
            [], dtype=self.combine_data_type
        ).element_size()
        comb_total_bytes = (
            total_recv_num_token * self.combine_hidden_dim * comb_element_size
        )
        ll_mode_scale = (
            max_num_token
            * self.config.num_experts_per_token
            / (total_recv_num_token + 1)
        )
        disp_total_rdma_bytes = (
            total_rdma_recv_num_token * self.dispatch_hidden_dim * disp_element_size
        )
        comb_total_rdma_bytes = (
            total_rdma_recv_num_token * self.combine_hidden_dim * comb_element_size
        )

        disp_duration_list = []
        comb_duration_list = []
        # events[3i+1] -> events[3i+2] is the test-only cross-dtype convert that sits
        # between the two phases. Neither phase duration contains it, so dispatch+combine
        # is strictly less than one round of this loop; keep it so the gap is visible
        # rather than showing up unexplained in an end-to-end number.
        convert_duration_list = []
        for i in range(repeat):
            disp_duration_list.append(events[3 * i].elapsed_time(events[3 * i + 1]))
            convert_duration_list.append(
                events[3 * i + 1].elapsed_time(events[3 * i + 2])
            )
            comb_duration_list.append(events[3 * i + 2].elapsed_time(events[3 * i + 3]))
        conv_kept = convert_duration_list[_EP_DROP_ROUNDS:] or convert_duration_list
        self._last_convert_us = 1000.0 * sum(conv_kept) / len(conv_kept)

        disp_rdma_bandwidth_list = [
            disp_total_rdma_bytes / (1000**3) / (t / (10**3))
            for t in disp_duration_list
        ]
        disp_bandwidth_list = [
            disp_total_bytes / (1000**3) / (t / (10**3)) for t in disp_duration_list
        ]

        comb_rdma_bandwidth_list = [
            comb_total_rdma_bytes / (1000**3) / (t / (10**3))
            for t in comb_duration_list
        ]
        comb_bandwidth_list = [
            comb_total_bytes / (1000**3) / (t / (10**3)) for t in comb_duration_list
        ]

        if hasattr(mori.cpp, "get_debug_time_buf"):
            output_filename = (
                f"trace_rank_{self.rank}_{time.strftime('%m%d_%H%M%S')}.json"
            )
            # Select per-kernel slot map to avoid collision: InternodeV1 and
            # LowLatencyAsync both define enums starting from 0, so ALL_PROFILER_SLOTS
            # (which merges them) has low_latency_async.* overwriting internode_v1.*
            # for slot IDs 0-9. Pass the correct per-kernel map explicitly.
            kt = self.config.kernel_type
            KT = mori.ops.EpDispatchCombineKernelType
            if kt in (KT.InterNode, KT.InterNodeV1, KT.InterNodeV1LL):
                slot_map = getattr(mori.cpp, "InternodeV1Slots", None)
            elif kt == KT.AsyncLL:
                slot_map = getattr(mori.cpp, "LowLatencyAsyncSlots", None)
            else:
                slot_map = None
            mori.kernel_profiler.export_to_perfetto(
                my_times, output_filename, slot_map=slot_map
            )
            if self.rank == 0:
                print(f"Profiling data exported to {output_filename}")

        return (
            disp_duration_list,
            disp_rdma_bandwidth_list,
            disp_bandwidth_list,
            comb_duration_list,
            comb_rdma_bandwidth_list,
            comb_bandwidth_list,
            ll_mode_scale,
        )

    def bench_dispatch_combine(
        self,
        max_num_token,
        disp_block_num=-1,
        disp_rdma_block_num=-1,
        disp_warp_per_block=-1,
        comb_block_num=-1,
        comb_rdma_block_num=-1,
        comb_warp_per_block=-1,
        skip_verify=False,
    ):
        op = mori.ops.EpDispatchCombineOp(self.config)
        test_data = self.gen_test_data(
            max_num_token=max_num_token,
            use_max_token_num=True,
            only_my_rank=skip_verify,
        )

        repeat = _EP_ROUNDS

        if not skip_verify:
            error_round = set()
            for i in range(1):
                if self.rank == 0:
                    print(f"WarmUp Round {i} begin")
                self.run_test_once(op, test_data, error_round, i)
            assert (
                len(error_round) == 0
            ), f"Warmup failed with errors in rounds: {error_round}"

        bench_result = self.run_bench_once(
            max_num_token,
            op,
            test_data,
            repeat,
            disp_block_num=disp_block_num,
            disp_rdma_block_num=disp_rdma_block_num,
            disp_warp_per_block=disp_warp_per_block,
            comb_block_num=comb_block_num,
            comb_rdma_block_num=comb_rdma_block_num,
            comb_warp_per_block=comb_warp_per_block,
        )
        ll_mode_scale = bench_result[-1]
        if self.rank == 0:
            d = getattr(op, "_cached_dispatch_launch", None)
            c = getattr(op, "_cached_combine_launch", None)
            print(
                f"resolved launch (block, rdma, warp): dispatch={d} combine={c} "
                f"mode={os.environ.get('MORI_EP_LAUNCH_CONFIG_MODE', 'MANUAL')} "
                f"tokens={max_num_token} cfg_max={self.config.max_num_inp_token_per_rank}"
            )
        all_data, _ = self._all_gather_bench_data(bench_result)
        # all_data: (repeat, world_size, 6)
        # cols: d_rdma(0) d_xgmi(1) d_lat(2) c_rdma(3) c_xgmi(4) c_lat(5)

        if self.rank == 0:
            _labels = [
                (
                    "dispatch",
                    (
                        ("duration", 2, "µs"),
                        ("rdma bandwidth", 0, "GB/s"),
                        ("bandwidth", 1, "GB/s"),
                    ),
                ),
                (
                    "combine",
                    (
                        ("duration", 5, "µs"),
                        ("rdma bandwidth", 3, "GB/s"),
                        ("bandwidth", 4, "GB/s"),
                    ),
                ),
            ]
            for i in range(all_data.shape[0]):
                rd = all_data[i]
                print(f"Round {i}")
                for phase, cols in _labels:
                    for name, col, unit in cols:
                        vals = [round(v, 2) for v in rd[:, col].tolist()]
                        print(
                            f"  {phase} {name} {vals}"
                            f" avg {rd[:, col].mean():.2f} {unit}"
                        )

        if repeat == 1:
            return

        kept = all_data[_EP_DROP_ROUNDS:]  # skip the cold leading rounds
        disp_stats = self._build_phase_stats(kept, 0, 1, 2, ll_mode_scale)
        comb_stats = self._build_phase_stats(kept, 3, 4, 5, ll_mode_scale)

        disp_dtype_str = str(self.config.data_type).split(".")[-1]
        comb_dtype_str = str(self.combine_data_type).split(".")[-1]
        # Name the launch config each table was produced with. Dispatch and
        # combine can be given different values, so a table without it cannot be
        # matched back to the run that produced it -- which is the whole point of
        # feeding a tuning result back through bench.
        disp_title = (
            f"Dispatch Performance ({disp_dtype_str}) "
            f"{_launch_params_str(disp_block_num, disp_warp_per_block, disp_rdma_block_num)}"
        )
        comb_title = (
            f"Combine Performance ({comb_dtype_str}) "
            f"{_launch_params_str(comb_block_num, comb_warp_per_block, comb_rdma_block_num)}"
        )
        if self.combine_data_type != self.config.data_type:
            disp_elem = torch.tensor([], dtype=self.config.data_type).element_size()
            comb_elem = torch.tensor([], dtype=self.combine_data_type).element_size()
            disp_title += f" ~{max_num_token * self.dispatch_hidden_dim * disp_elem / (1024**2):.1f} MB/rank"
            comb_title += f" ~{max_num_token * self.combine_hidden_dim * comb_elem / (1024**2):.1f} MB/rank"

        if self.rank == 0:
            self._print_phase_table(disp_title, disp_stats)
            self._print_phase_table(comb_title, comb_stats)

        e2e_us = self.measure_e2e(
            op,
            test_data,
            disp_block_num=disp_block_num,
            disp_rdma_block_num=disp_rdma_block_num,
            disp_warp_per_block=disp_warp_per_block,
            comb_block_num=comb_block_num,
            comb_rdma_block_num=comb_rdma_block_num,
            comb_warp_per_block=comb_warp_per_block,
            repeat=repeat,
        )
        if (self.rank == 0) and (e2e_us is not None):
            eager = disp_stats["lat"][2] + comb_stats["lat"][2]
            conv = getattr(self, "_last_convert_us", None)
            conv_str = f", rank-0 convert {conv:.2f} us" if conv else ""
            print(
                f"  E2E (dispatch+combine, CUDA graph x{_E2E_ITERS}): {e2e_us:.2f} us"
                f"   [eager phase sum: {eager:.2f} us{conv_str}]"
            )

        del op

        def _to_int_tuple(s):
            return tuple(round(v, 2) for v in s)

        return (
            _to_int_tuple(disp_stats["xgmi"]),
            _to_int_tuple(disp_stats["rdma"]),
            _to_int_tuple(disp_stats["ll"]),
            _to_int_tuple(disp_stats["lat"]),
        ), (
            _to_int_tuple(comb_stats["xgmi"]),
            _to_int_tuple(comb_stats["rdma"]),
            _to_int_tuple(comb_stats["ll"]),
            _to_int_tuple(comb_stats["lat"]),
        )

    # ------------------------------------------------------------------
    # Shared bench data collection — used by both bench and tuning
    # ------------------------------------------------------------------

    def _build_phase_stats(self, kept, col_rdma, col_xgmi, col_lat, ll_scale):
        """Compute (worst, best, avg) stats for one phase from gathered data.

        Returns dict with keys rdma, xgmi, ll, lat — each a (worst, best, avg)
        tuple identical to what PrettyTable prints — plus rdma_worst_rank and
        ll_worst_rank, the per-rank means' minimum. Those two are printed
        alongside the tuning summary as a straggler check and are not saved or
        used for selection; "worst" inside the tuples above is the minimum over
        individual samples, which is a different (noisier) quantity.
        """
        _s = self._compute_stats
        xgmi_s = _s(kept[:, :, col_xgmi])
        rdma_worst_rank = kept[:, :, col_rdma].mean(dim=0).min().item()
        xgmi_worst_rank = kept[:, :, col_xgmi].mean(dim=0).min().item()
        # Round-to-round std of the per-round mean latency: how reproducible this
        # config is, the metric the variance-aware tuner minimises. Uses the
        # per-round means (not all samples) so it measures run-level jitter rather
        # than the intra-round rank spread. 0.0 when there is a single round.
        lat_per_round = kept[:, :, col_lat].mean(dim=1)
        lat_std = lat_per_round.std().item() if lat_per_round.numel() > 1 else 0.0
        return {
            "rdma": _s(kept[:, :, col_rdma]),
            "xgmi": xgmi_s,
            "ll": tuple(v * ll_scale for v in xgmi_s),
            "lat": _s(kept[:, :, col_lat]),
            "lat_std": lat_std,
            "rdma_worst_rank": rdma_worst_rank,
            "ll_worst_rank": xgmi_worst_rank * ll_scale,
        }

    @staticmethod
    def _print_phase_table(title, stats):
        """Print a PrettyTable for one phase from stats dict."""
        from prettytable import PrettyTable

        def _i(s):
            return tuple(round(v, 2) for v in s)

        tbl = PrettyTable()
        tbl.title = title
        tbl.field_names = [
            "Metrics",
            "RDMA Bandwidth (GB/s)",
            "XGMI Bandwidth (GB/s)",
            "LL Bandwidth (GB/s)",
            "Latency (us)",
        ]
        rdma, xgmi, ll, lat = (
            _i(stats["rdma"]),
            _i(stats["xgmi"]),
            _i(stats["ll"]),
            _i(stats["lat"]),
        )
        tbl.add_rows(
            [
                ["Best", rdma[1], xgmi[1], ll[1], lat[0]],
                ["Worst", rdma[0], xgmi[0], ll[0], lat[1]],
                ["Average", rdma[2], xgmi[2], ll[2], lat[2]],
            ]
        )
        print(tbl)

    _GATHER_COLS = (
        "disp_rdma",
        "disp_xgmi",
        "disp_lat",
        "comb_rdma",
        "comb_xgmi",
        "comb_lat",
    )

    def _all_gather_bench_data(self, bench_result):
        """Per-iteration all_gather from all ranks (packed into one call per round).

        Returns (data, ll_mode_scale) where *data* has shape
        ``(repeat, world_size, 6)`` with full float64 precision and columns
        [disp_rdma_bw, disp_xgmi_bw, disp_lat_us,
         comb_rdma_bw, comb_xgmi_bw, comb_lat_us].
        """
        disp_dur, disp_rdma, disp_xgmi, comb_dur, comb_rdma, comb_xgmi, ll_scale = (
            bench_result
        )
        repeat = len(disp_dur)

        rounds = []
        for i in range(repeat):
            local = torch.tensor(
                [
                    disp_rdma[i],
                    disp_xgmi[i],
                    disp_dur[i] * 1000,
                    comb_rdma[i],
                    comb_xgmi[i],
                    comb_dur[i] * 1000,
                ],
                dtype=torch.float64,
            )
            gathered = [
                torch.zeros(6, dtype=torch.float64) for _ in range(self.world_size)
            ]
            dist.all_gather(gathered, local)
            rounds.append(torch.stack(gathered))

        return torch.stack(rounds), ll_scale  # (repeat, world_size, 6)

    @staticmethod
    def _compute_stats(data_2d):
        """(worst, best, avg) from a (rounds, ranks) float tensor.

        avg = mean of per-round rank-means (grand mean, same as PrettyTable).
        """
        worst = data_2d.min().item()
        best = data_2d.max().item()
        avg = data_2d.mean(dim=1).mean().item()
        return (worst, best, avg)

    def tuning_dispatch_combine(
        self, max_num_token, save_tuning_config=None, skip_verify=False, op=None
    ):
        tuning_scope = os.environ.get("MORI_TUNING_SCOPE", "full")
        if os.environ.get("MORI_EP_LAUNCH_CONFIG_MODE", "MANUAL") == "AUTO":
            raise ValueError(
                "unset MORI_EP_LAUNCH_CONFIG_MODE for --cmd tuning: under AUTO the op "
                "ignores the per-candidate block/warp/rdma"
            )
        if save_tuning_config and tuning_scope == "quick":
            raise ValueError(
                "MORI_TUNING_SCOPE=quick cannot be combined with "
                "--save-tuning-config: quick only sweeps 3 warp_per_block "
                "candidates against full's 5, plus a narrower rdma_block_num "
                "set, so a quick-scope winner is not a result worth "
                "committing as a saved config. Re-run with MORI_TUNING_SCOPE "
                "unset (or =full) to save."
            )

        if op is None:
            op = mori.ops.EpDispatchCombineOp(self.config)
        sm_count = torch.cuda.get_device_properties(
            self.rank % self.gpu_per_node
        ).multi_processor_count

        block_set = set()
        # Small-block candidates below the doubling sequence's usual 32 floor.
        # Measured on MI300X EP16 v1_ll (tok=4/8/16/32): 8 loses everywhere;
        # 16 ties the eventual winner at 4 tokens (48.83 vs 48.46us, within
        # noise) but is clearly worse from 8 tokens up (e.g. 56.29 vs
        # 49.01us dispatch at 8 tokens). Left in the sweep rather than
        # hardcoded per-arch, so a re-tune (including on a different
        # sm_count like MI308's 80) empirically finds out whether either
        # actually wins there instead of assuming this MI300X result holds.
        for extra in (8, 16):
            if extra < sm_count:
                block_set.add(extra)
        pow2 = 32
        while pow2 <= sm_count:
            block_set.add(pow2)
            pow2 <<= 1
        block_set.add(sm_count)
        block_list = sorted(block_set)

        if tuning_scope == "quick":
            warp_list = [4, 8, 16]
            _rdma_mode = "quick"
        else:
            warp_list = [4, 6, 8, 12, 16]
            _rdma_mode = "full"

        # Explicit candidate sets, e.g. MORI_TUNING_BLOCKS=64,96,128
        # MORI_TUNING_WARPS=4,6,8 MORI_TUNING_RDMA_FRACS=0.333,0.5,0.667
        def _env_list(name, cast):
            v = os.environ.get(name)
            return [cast(x) for x in v.split(",") if x.strip()] if v else None

        block_list = _env_list("MORI_TUNING_BLOCKS", int) or block_list
        warp_list = _env_list("MORI_TUNING_WARPS", int) or warp_list
        rdma_fracs = _env_list("MORI_TUNING_RDMA_FRACS", float)

        def rdma_candidates_for(bn):
            if rdma_fracs:
                return sorted(
                    set(v for v in (int(bn * f) for f in rdma_fracs) if 1 <= v < bn)
                )
            if _rdma_mode == "quick":
                return sorted(
                    set(v for v in [max(bn // 2, 1), bn * 2 // 3] if 1 <= v < bn)
                )
            return sorted(
                set(v for v in [bn // 4, bn // 2, bn * 2 // 3] if 1 <= v < bn)
            )

        total_configs = sum(
            len(warp_list) * len(rdma_candidates_for(bn)) for bn in block_list
        )
        if self.rank == 0:
            print(
                f"SM count={sm_count}, tuning_scope={tuning_scope}, "
                f"skip_verify={skip_verify}\n"
                f"block_num candidates ({len(block_list)}): {block_list}\n"
                f"warp_per_block candidates: {warp_list}\n"
                f"Selection metric: grand-mean latency (same as printed Average)\n"
                f"Total configurations: {total_configs}"
            )

        best_disp_lat = float("inf")
        best_comb_lat = float("inf")
        best_disp_config = None
        best_comb_config = None
        _zero_stats = {
            "rdma": (0, 0, 0),
            "xgmi": (0, 0, 0),
            "ll": (0, 0, 0),
            "lat": (0, 0, 0),
            "lat_std": 0.0,
            "rdma_worst_rank": 0,
            "ll_worst_rank": 0,
        }
        best_disp_stats = dict(_zero_stats)
        best_comb_stats = dict(_zero_stats)
        # Every candidate's (cfg, disp_stats, comb_stats), for the optional
        # tail-aware re-selection after the sweep (MORI_EP_TUNING_TAIL).
        sweep_records = []

        test_data = self.gen_test_data(
            max_num_token=max_num_token,
            use_max_token_num=True,
            only_my_rank=skip_verify,
        )
        if not skip_verify:
            error_round = set()
            for wr_i in range(1):
                self.run_test_once(op, test_data, error_round, wr_i)
            assert len(error_round) == 0, f"Warmup failed: {error_round}"

        disp_dtype_str = str(self.config.data_type).split(".")[-1]
        comb_dtype_str = str(self.combine_data_type).split(".")[-1]

        config_idx = 0
        for bn in block_list:
            for warp in warp_list:
                for rdma_bn in rdma_candidates_for(bn):
                    config_idx += 1
                    if self.rank == 0:
                        print(
                            f"\n{'=' * 60}\n"
                            f"[{config_idx}/{total_configs}] "
                            f"block={bn} warp={warp} rdma={rdma_bn}\n"
                            f"{'=' * 60}"
                        )
                    # Common sweep: one candidate drives both phases, so a
                    # single pass times dispatch and combine under the same
                    # geometry. The two argmins below are still independent --
                    # the winners may differ, and each is saved on its own.
                    bench_result = self.run_bench_once(
                        max_num_token,
                        op,
                        test_data,
                        repeat=_EP_ROUNDS,
                        disp_block_num=bn,
                        disp_rdma_block_num=rdma_bn,
                        disp_warp_per_block=warp,
                        comb_block_num=bn,
                        comb_rdma_block_num=rdma_bn,
                        comb_warp_per_block=warp,
                    )
                    all_data, ll_scale = self._all_gather_bench_data(bench_result)
                    kept = all_data[
                        _EP_DROP_ROUNDS:
                    ]  # skip cold leading rounds, same as bench
                    # kept: (rounds, world_size, 6)
                    # cols: d_rdma, d_xgmi, d_lat, c_rdma, c_xgmi, c_lat

                    # Stats via shared code (same as bench PrettyTable). Selection
                    # uses disp_stats["lat"][2]/comb_stats["lat"][2] below -- the
                    # exact grand-mean latency this same dict prints as "Average"
                    # (see _beats' docstring for why that identity matters).
                    disp_stats = self._build_phase_stats(kept, 0, 1, 2, ll_scale)
                    comb_stats = self._build_phase_stats(kept, 3, 4, 5, ll_scale)
                    disp_lat = disp_stats["lat"][2]
                    comb_lat = comb_stats["lat"][2]

                    cand = (bn, warp, rdma_bn)
                    if _beats(disp_lat, cand, best_disp_lat, best_disp_config):
                        best_disp_lat = disp_lat
                        best_disp_config = cand
                        best_disp_stats = disp_stats
                    if _beats(comb_lat, cand, best_comb_lat, best_comb_config):
                        best_comb_lat = comb_lat
                        best_comb_config = cand
                        best_comb_stats = comb_stats
                    if _TUNING_TAIL:
                        sweep_records.append((cand, disp_stats, comb_stats))

                    if self.rank == 0:
                        print(
                            f"  disp sel={disp_lat:.1f}us (std {disp_stats['lat_std']:.1f}) "
                            f"comb sel={comb_lat:.1f}us (std {comb_stats['lat_std']:.1f})  "
                            f"(best disp={best_disp_lat:.1f}us comb={best_comb_lat:.1f}us)"
                        )
                        if _TUNING_VERBOSE:
                            self._print_phase_table(
                                f"Dispatch ({disp_dtype_str}) "
                                f"block={bn} warp={warp} rdma={rdma_bn}",
                                disp_stats,
                            )
                            self._print_phase_table(
                                f"Combine ({comb_dtype_str}) "
                                f"block={bn} warp={warp} rdma={rdma_bn}",
                                comb_stats,
                            )

        # Optional variance-aware re-selection: among the near-best-mean configs,
        # prefer the one with the smallest round-to-round std. Overrides the
        # min-mean winner from _beats so the final table and any saved config
        # reflect the variance-aware pick.
        if _TUNING_TAIL and sweep_records:

            def _reselect(stat_idx, best_avg):
                cand_stats = [(rec[0], rec[stat_idx]) for rec in sweep_records]
                near = [
                    (cand, st)
                    for cand, st in cand_stats
                    if st["lat"][2] <= best_avg * (1.0 + _TUNING_TAIL_TOL)
                ]
                if not near:
                    return None
                # Among the near-best-mean configs, the most reproducible one:
                # smallest round-to-round std. This is the whole distribution, not
                # a single worst sample, so it is far less noisy to select on than
                # the max -- which is what makes running enough rounds (so the std
                # is meaningful) and, ideally, several tuning passes worthwhile.
                return min(near, key=lambda cs: cs[1]["lat_std"])

            d = _reselect(1, best_disp_lat)
            if d is not None:
                best_disp_config, best_disp_stats = d
                best_disp_lat = best_disp_stats["lat"][2]
            c = _reselect(2, best_comb_lat)
            if c is not None:
                best_comb_config, best_comb_stats = c
                best_comb_lat = best_comb_stats["lat"][2]
            if self.rank == 0:
                print(
                    f"\n[variance-aware] re-selected winners within "
                    f"{_TUNING_TAIL_TOL:.0%} of the best mean by smallest "
                    f"round-to-round std"
                )

        # The sweep times the two phases separately, so nothing in it says what the pair
        # costs back to back. Measure that once, and after any variance-aware
        # re-selection above, so it describes the configs actually reported and saved --
        # doing it per candidate would multiply the sweep cost for a number that plays no
        # part in the selection. Collective, so every rank has to call it.
        best_e2e_us = None
        if best_disp_config and best_comb_config:
            best_e2e_us = self.measure_e2e(
                op,
                test_data,
                disp_block_num=best_disp_config[0],
                disp_warp_per_block=best_disp_config[1],
                disp_rdma_block_num=best_disp_config[2],
                comb_block_num=best_comb_config[0],
                comb_warp_per_block=best_comb_config[1],
                comb_rdma_block_num=best_comb_config[2],
            )

        if self.rank == 0:
            print(f"\n{'=' * 70}")
            _sel_by = (
                "smallest round-to-round std within "
                f"{_TUNING_TAIL_TOL:.0%} of best mean"
                if _TUNING_TAIL
                else "grand-mean latency"
            )
            print(f"Tuning Result (best config chosen by {_sel_by})")
            print(f"{'=' * 70}")
            for label, dtype_s, cfg, st in [
                ("Dispatch", disp_dtype_str, best_disp_config, best_disp_stats),
                ("Combine ", comb_dtype_str, best_comb_config, best_comb_stats),
            ]:
                self._print_phase_table(
                    f"{label} ({dtype_s}) block={cfg[0]} warp={cfg[1]} rdma={cfg[2]}",
                    st,
                )
                # Slowest-rank bandwidth, for reference only -- neither the
                # sweep nor the saved rule uses it. Worth seeing next to the
                # table's Average because a large gap between the two means the
                # ranks disagree, i.e. that Average is smoothing over a
                # straggler rather than describing every rank.
                worst_key = (
                    "ll_worst_rank"
                    if _is_ll_kernel(self.config.kernel_type)
                    else "rdma_worst_rank"
                )
                print(
                    f"  {label.strip()} slowest-rank bandwidth: "
                    f"{st[worst_key]:.2f} GB/s "
                    f"(table Average: {_headline_bw(st, self.config.kernel_type):.2f} GB/s)"
                )
            if best_e2e_us is not None:
                phase_sum = best_disp_stats["lat"][2] + best_comb_stats["lat"][2]
                print(
                    f"  E2E (dispatch+combine, CUDA graph x{_E2E_ITERS}): "
                    f"{best_e2e_us:.2f} us   [phase sum: {phase_sum:.2f} us]"
                )
            print(f"{'=' * 70}")

            if save_tuning_config and best_disp_config and best_comb_config:
                _save_internode_tuning_result(
                    save_tuning_config,
                    config=self.config,
                    max_num_token=max_num_token,
                    dispatch_hidden_dim=self.dispatch_hidden_dim,
                    combine_hidden_dim=self.combine_hidden_dim,
                    combine_data_type=self.combine_data_type,
                    best_disp_config=best_disp_config,
                    best_disp_bw=_headline_bw(best_disp_stats, self.config.kernel_type),
                    best_disp_all_bw=best_disp_stats,
                    best_comb_config=best_comb_config,
                    best_comb_bw=_headline_bw(best_comb_stats, self.config.kernel_type),
                    best_comb_all_bw=best_comb_stats,
                )

        del op

    def profile_dispatch_combine(self, max_num_token):
        op = mori.ops.EpDispatchCombineOp(self.config)
        test_data = self.gen_test_data(
            max_num_token=max_num_token, use_max_token_num=True
        )

        repeat = 3
        if not hasattr(mori.cpp, "get_debug_time_buf"):
            raise RuntimeError(
                "to use profiling command, re-compile MORI with ENABLE_PROFILER=ON"
            )

        self.run_bench_once(max_num_token, op, test_data, repeat)


def sweep_bench_dispatch_combine(
    local_rank,
    num_node,
    gpu_per_node,
    dtype,
    max_tokens,
    kernel_type,
    num_qp,
    sweep_token_interval,
    max_total_recv_tokens=0,
):
    world_size = num_node * gpu_per_node
    node_rank = int(os.environ["RANK"])
    global_rank = node_rank * gpu_per_node + local_rank
    sweep_token_interval = int(sweep_token_interval)
    if sweep_token_interval <= 0:
        raise ValueError(f"sweep_token_interval must >= 1, got {sweep_token_interval}")
    test_case = EpDispatchCombineTestCase(
        global_rank,
        gpu_per_node,
        world_size,
        max_tokens,
        kernel_type,
        num_qp,
        dtype=dtype,
        max_total_recv_tokens=max_total_recv_tokens,
    )
    test_case.setup()

    num_iters = (max_tokens + sweep_token_interval - 1) // sweep_token_interval
    max_token_list = [i * sweep_token_interval for i in range(num_iters)]

    disp_lat_min_list = []
    disp_lat_max_list = []
    disp_lat_avg_list = []
    comb_lat_min_list = []
    comb_lat_max_list = []
    comb_lat_avg_list = []
    for max_token in max_token_list:
        if max_token == 0:
            max_token = 1
        disp_stats, comb_stats = test_case.bench_dispatch_combine(max_token)
        disp_bw, disp_rdma_bw, disp_ll_bw, disp_lat = disp_stats
        comb_bw, comb_rdma_bw, comb_ll_bw, comb_lat = comb_stats

        disp_lat_min_list.append(disp_lat[0])
        comb_lat_min_list.append(comb_lat[0])
        disp_lat_max_list.append(disp_lat[1])
        comb_lat_max_list.append(comb_lat[1])
        disp_lat_avg_list.append(disp_lat[2])
        comb_lat_avg_list.append(comb_lat[2])

    if local_rank == 0:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(max_token_list, disp_lat_min_list, label="Dispatch Min")
        plt.plot(max_token_list, comb_lat_min_list, label="Combine Min")
        plt.plot(max_token_list, disp_lat_max_list, label="Dispatch Max")
        plt.plot(max_token_list, comb_lat_max_list, label="Combine Max")
        plt.plot(max_token_list, disp_lat_avg_list, label="Dispatch Avg")
        plt.plot(max_token_list, comb_lat_avg_list, label="Combine Avg")

        plt.xticks([i * 16 for i in range(max_tokens // 16)])
        plt.title("Dispatch / Combine Latency (us)")
        plt.xlabel("# of Tokens")
        plt.ylabel("Latency (us)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("dispatch_combine_perf.png", dpi=300, bbox_inches="tight")
        test_case.cleanup()


def test_dispatch_combine(
    local_rank,
    num_node,
    gpu_per_node,
    dtype,
    max_tokens,
    kernel_type,
    num_qp,
    quant_type="none",
    cmd="test",
    sweep_token_interval=64,
    combine_dtype=None,
    disp_block_num=-1,
    disp_rdma_block_num=-1,
    disp_warp_per_block=-1,
    comb_block_num=-1,
    comb_rdma_block_num=-1,
    comb_warp_per_block=-1,
    max_total_recv_tokens=0,
    hidden_dim=7168,
    save_tuning_config=None,
    skip_verify=False,
    sentinel_pattern="every_other",
    topk=8,
    num_experts_per_rank=None,
    scale_dim=32,
    scale_type_size=4,
    config_max_tokens=None,
):
    world_size = num_node * gpu_per_node
    node_rank = int(os.environ["RANK"])
    global_rank = node_rank * gpu_per_node + local_rank
    cfg_max_tokens = config_max_tokens if config_max_tokens else max_tokens
    assert cfg_max_tokens >= max_tokens, "--config-max-tokens must be >= --max-tokens"

    if cmd in (
        "test",
        "bench",
        "stress",
        "stress_accuracy",
        "profile",
        "tuning",
        "test_sentinel",
    ):
        test_case = EpDispatchCombineTestCase(
            global_rank,
            gpu_per_node,
            world_size,
            cfg_max_tokens,
            kernel_type,
            num_qp,
            quant_type,
            dtype,
            hidden_dim=hidden_dim,
            combine_dtype=combine_dtype,
            max_total_recv_tokens=max_total_recv_tokens,
            topk=topk,
            num_experts_per_rank=num_experts_per_rank,
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
        )
        test_case.setup()
        if cmd == "test":
            test_case.test_dispatch_combine()
        elif cmd == "test_sentinel":
            test_case.test_sentinel_dispatch_combine(
                sentinel_pattern=sentinel_pattern,
            )
        elif cmd == "bench":
            bench_stats = test_case.bench_dispatch_combine(
                max_tokens,
                disp_block_num=disp_block_num,
                disp_rdma_block_num=disp_rdma_block_num,
                disp_warp_per_block=disp_warp_per_block,
                comb_block_num=comb_block_num,
                comb_rdma_block_num=comb_rdma_block_num,
                comb_warp_per_block=comb_warp_per_block,
                skip_verify=skip_verify,
            )
            if global_rank == 0 and bench_stats is not None:
                _emit_internode_perf(
                    bench_stats,
                    world_size=world_size,
                    max_tokens=max_tokens,
                    kernel_type=kernel_type,
                    dtype=dtype,
                    combine_dtype=combine_dtype,
                    quant_type=quant_type,
                    num_qp=num_qp,
                    hidden_dim=hidden_dim,
                )
        elif cmd == "stress":
            test_case.stress_dispatch_combine()
        elif cmd == "stress_accuracy":
            test_case.stress_accuracy_dispatch_combine()
        elif cmd == "profile":
            test_case.profile_dispatch_combine(max_tokens)
        elif cmd == "tuning":
            # MORI_TUNING_TOKENS=1,2,4 tunes several token counts on one op
            tokens_env = os.environ.get("MORI_TUNING_TOKENS")
            token_list = (
                [int(t) for t in tokens_env.split(",") if t.strip()]
                if tokens_env
                else [max_tokens]
            )
            assert max(token_list) <= cfg_max_tokens, (
                f"MORI_TUNING_TOKENS max {max(token_list)} exceeds the op capacity "
                f"{cfg_max_tokens}; raise --config-max-tokens"
            )
            tuning_op = mori.ops.EpDispatchCombineOp(test_case.config)
            for t in token_list:
                test_case.tuning_dispatch_combine(
                    t,
                    save_tuning_config=save_tuning_config,
                    skip_verify=skip_verify,
                    op=tuning_op,
                )
            del tuning_op
        test_case.cleanup()
    elif cmd == "sweep_bench":
        sweep_bench_dispatch_combine(
            local_rank,
            num_node,
            gpu_per_node,
            dtype,
            max_tokens,
            kernel_type,
            num_qp,
            sweep_token_interval,
            max_total_recv_tokens=max_total_recv_tokens,
        )
    else:
        raise ValueError(f"unsupported command: {cmd}")


_DATA_TYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp8_e4m3_fnuz": torch.float8_e4m3fnuz,
    "fp8_e4m3": torch.float8_e4m3fn,
}
if hasattr(torch, "float4_e2m1fn_x2"):
    _DATA_TYPE_MAP["fp4"] = torch.float4_e2m1fn_x2


parser = argparse.ArgumentParser(description="dispatch/combine internode test")
parser.add_argument(
    "--cmd",
    type=str,
    default="test",
    choices=[
        "test",
        "test_sentinel",
        "bench",
        "stress",
        "stress_accuracy",
        "sweep_bench",
        "profile",
        "tuning",
    ],
    help="Available subcommands: test, test_sentinel, bench, stress, stress_accuracy "
    "(stress with every round verified; InterNodeV1/V1LL), sweep_bench, profile, tuning",
)
parser.add_argument(
    "--dtype",
    type=str,
    default="bf16",
    choices=list(_DATA_TYPE_MAP.keys()),
    help="Data type of dispatch / combine",
)
parser.add_argument(
    "--combine-dtype",
    type=str,
    default=None,
    choices=["bf16", "fp8_e4m3_fnuz", "fp8_e4m3"],
    help="Data type for combine phase. Defaults to same as --dtype.",
)
parser.add_argument(
    "--max-tokens",
    type=int,
    default=4096,
    help="Maximum number of input tokens per rank (default: 4096)",
)
parser.add_argument(
    "--sweep-token-interval",
    type=int,
    default=2,
    help="Number of token interval when sweep bench",
)
parser.add_argument(
    "--kernel-type",
    type=str,
    default="v1",
    help="Type of kernel to test",
    choices=["v0", "v1", "v1_ll", "async_ll"],
)
parser.add_argument(
    "--num-qp",
    type=int,
    default=2,
    help="Number of qp per processing endpoint",
)
parser.add_argument(
    "--quant-type",
    type=str,
    default="none",
    choices=["none"],
    help="Quantization method used inside Combine.",
)
# Launch geometry for bench mode. Tuning selects dispatch and combine
# independently and saves a separate block/warp/rdma triple for each, so bench
# has to be able to set them separately too -- otherwise a saved tuning result
# whose two triples differ cannot be replayed through bench at all.
#
# --block-num/--warp-per-block/--rdma-block-num set both phases; the per-phase
# flags override them. Naming matches the intranode benchmark
# (tests/python/ops/bench_dispatch_combine.py).
parser.add_argument(
    "--block-num",
    type=int,
    default=None,
    help="Override block_num for both phases in bench mode.",
)
parser.add_argument(
    "--warp-per-block",
    type=int,
    default=None,
    help="Override warp_per_block for both phases in bench mode.",
)
parser.add_argument(
    "--rdma-block-num",
    type=int,
    default=None,
    help="Override rdma_block_num for both phases in bench mode.",
)
parser.add_argument(
    "--dispatch-block-num",
    type=int,
    default=None,
    help="Override block_num for dispatch only (wins over --block-num).",
)
parser.add_argument(
    "--dispatch-warp-per-block",
    type=int,
    default=None,
    help="Override warp_per_block for dispatch only (wins over --warp-per-block).",
)
parser.add_argument(
    "--dispatch-rdma-block-num",
    type=int,
    default=None,
    help="Override rdma_block_num for dispatch only (wins over --rdma-block-num).",
)
parser.add_argument(
    "--combine-block-num",
    type=int,
    default=None,
    help="Override block_num for combine only (wins over --block-num).",
)
parser.add_argument(
    "--combine-warp-per-block",
    type=int,
    default=None,
    help="Override warp_per_block for combine only (wins over --warp-per-block).",
)
parser.add_argument(
    "--combine-rdma-block-num",
    type=int,
    default=None,
    help="Override rdma_block_num for combine only (wins over --rdma-block-num).",
)
parser.add_argument(
    "--max-recv-total-tokens",
    type=int,
    default=0,
    help="Maximum total number of received tokens across all ranks (default: 0, meaning no limit)",
)
parser.add_argument(
    "--hidden-dim",
    type=int,
    default=7168,
    help="Base hidden dimension for the model (default: 7168)",
)
parser.add_argument(
    "--topk",
    type=int,
    default=8,
    help="Experts per token (default: 8)",
)
parser.add_argument(
    "--num-experts-per-rank",
    type=int,
    default=None,
    help="Experts per rank (default: 256 // world_size).",
)
parser.add_argument(
    "--scale-dim",
    type=int,
    default=32,
    help="Dispatch scale elements per token (default 32).",
)
parser.add_argument(
    "--scale-type-size",
    type=int,
    default=4,
    choices=[1, 4],
    help="Bytes per scale element: 4 = fp32 (default), 1 = e8m0.",
)
parser.add_argument(
    "--config-max-tokens",
    type=int,
    default=None,
    help="Op capacity max_num_inp_token_per_rank (default: --max-tokens). "
    "Set it above --max-tokens to bench/tune smaller batches against the buffers "
    "a serving engine allocates.",
)
parser.add_argument(
    "--save-tuning-config",
    type=str,
    default=None,
    help=(
        "Path to save tuning results as JSON config. "
        "Use 'auto' to auto-generate filename based on GPU/dtype/EP."
    ),
)
parser.add_argument(
    "--skip-verify",
    action="store_true",
    default=False,
    help="Skip correctness verification in bench mode to reduce GPU memory usage.",
)
parser.add_argument(
    "--sentinel-pattern",
    type=str,
    default="every_other",
    help=(
        "-1 routing sentinel injection for test_sentinel: every_other, "
        "first_only, or an integer suffix count (e.g. 1)."
    ),
)
args_cli = parser.parse_args()

if __name__ == "__main__":
    gpu_per_node = os.environ.get("GPU_PER_NODE", None)
    gpu_per_node = int(gpu_per_node) if gpu_per_node is not None else 8
    num_node = int(os.environ["WORLD_SIZE"])

    combine_dtype_str = (
        args_cli.combine_dtype if args_cli.combine_dtype else args_cli.dtype
    )
    dispatch_dtype = _DATA_TYPE_MAP[args_cli.dtype]
    combine_dtype = _DATA_TYPE_MAP[combine_dtype_str]

    sentinel_pattern = args_cli.sentinel_pattern
    if sentinel_pattern.isdigit():
        sentinel_pattern = int(sentinel_pattern)

    def _phase_param(per_phase, shared):
        """Per-phase flag wins over the shared one; -1 means let the op decide."""
        for v in (per_phase, shared):
            if v is not None:
                return v
        return -1

    disp_block_num = _phase_param(args_cli.dispatch_block_num, args_cli.block_num)
    disp_rdma_block_num = _phase_param(
        args_cli.dispatch_rdma_block_num, args_cli.rdma_block_num
    )
    disp_warp_per_block = _phase_param(
        args_cli.dispatch_warp_per_block, args_cli.warp_per_block
    )
    comb_block_num = _phase_param(args_cli.combine_block_num, args_cli.block_num)
    comb_rdma_block_num = _phase_param(
        args_cli.combine_rdma_block_num, args_cli.rdma_block_num
    )
    comb_warp_per_block = _phase_param(
        args_cli.combine_warp_per_block, args_cli.warp_per_block
    )

    # Only --cmd bench forwards these; test/test_sentinel/sweep build their own
    # ops and let the op resolve the geometry. Silently ignoring nine flags is
    # how a "control run" ends up measuring the default config while its author
    # believes otherwise, so say it.
    if args_cli.cmd != "bench" and any(
        v is not None
        for v in (
            args_cli.block_num,
            args_cli.warp_per_block,
            args_cli.rdma_block_num,
            args_cli.dispatch_block_num,
            args_cli.dispatch_warp_per_block,
            args_cli.dispatch_rdma_block_num,
            args_cli.combine_block_num,
            args_cli.combine_warp_per_block,
            args_cli.combine_rdma_block_num,
        )
    ):
        print(
            f"Warning: block/warp/rdma launch overrides are ignored when "
            f"--cmd {args_cli.cmd}; only --cmd bench applies them. To pin a "
            f"geometry elsewhere, use MORI_EP_LAUNCH_CONFIG_MODE=AUTO with a "
            f"tuning config."
        )

    world_size = num_node * gpu_per_node
    torch.multiprocessing.spawn(
        test_dispatch_combine,
        args=(
            num_node,
            gpu_per_node,
            dispatch_dtype,
            args_cli.max_tokens,
            args_cli.kernel_type,
            args_cli.num_qp,
            args_cli.quant_type,
            args_cli.cmd,
            args_cli.sweep_token_interval,
            combine_dtype,
            disp_block_num,
            disp_rdma_block_num,
            disp_warp_per_block,
            comb_block_num,
            comb_rdma_block_num,
            comb_warp_per_block,
            args_cli.max_recv_total_tokens,
            args_cli.hidden_dim,
            args_cli.save_tuning_config,
            args_cli.skip_verify,
            args_cli.sentinel_pattern,
            args_cli.topk,
            args_cli.num_experts_per_rank,
            args_cli.scale_dim,
            args_cli.scale_type_size,
            args_cli.config_max_tokens,
        ),
        nprocs=gpu_per_node,
        join=True,
    )
