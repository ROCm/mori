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
"""The torch path the fused ops replace: SGLang's Ulysses-8 path around
MiniMax-H3's two projections, on the benches' clock (graph replay back to back,
median gap; max over ranks), so ``gemm_a2a`` / ``a2a_gemm`` compare against it on
the same node and with the same timing:

  qkv side:    torch.mm (hipBLASLt) -> pack to [dst][M][shard] -> RCCL all_to_all
  o-proj side: RCCL all_to_all of the attention output's row blocks -> unpack
               [src][M][k_shard] -> [M, K] -> torch.mm

Each side whole and each step alone, M = 3968 / 7808 / 11520 rows per rank.

    MORI_SOCKET_IFNAME=lo torchrun --standalone --nproc_per_node=8 \
        benchmark/cco/flydsl/gemm_a2a/bench_torch_ulysses.py --out torch_path.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_gemm_a2a as B  # noqa: E402

HIDDEN, QKV, INNER = 5376, 21504, 7168
BF16 = torch.bfloat16


def _qkv_side(m, rank, ws, g, gw, report):
    """x [M, HIDDEN] @ w_qkv[QKV, HIDDEN].T, columns split by rank."""
    sq = QKV // ws
    x = (torch.randn(m, HIDDEN, generator=g, device="cuda") / 8).to(BF16)
    w = (torch.randn(QKV, HIDDEN, generator=gw, device="cuda") / 8).to(BF16)
    c = torch.empty(m, QKV, device="cuda", dtype=BF16)
    send = torch.empty(ws, m, sq, device="cuda", dtype=BF16)
    recv = torch.empty(ws * m, sq, device="cuda", dtype=BF16)

    def mm_qkv():
        torch.mm(x, w.t(), out=c)

    def pack():
        send.copy_(c.view(m, ws, sq).permute(1, 0, 2))

    def a2a_in():
        dist.all_to_all_single(recv.view(-1), send.view(-1))

    def qkv_side():
        mm_qkv()
        pack()
        a2a_in()

    # Check once: recv[s] is source s's rows of my columns.
    qkv_side()
    torch.cuda.synchronize()
    xs = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(xs, x)
    cols = slice(rank * sq, (rank + 1) * sq)
    # The sources' own product (same shape, same kernel), my columns.
    want = torch.cat([torch.mm(xi, w.t())[:, cols] for xi in xs])
    rel = ((recv.float() - want.float()).norm() / want.float().norm()).item()
    assert rel < 1e-2, f"qkv side: recv is not the sources' rows (relL2 {rel:.3e})"
    del xs, want
    report(f"M{m} sglang qkv side", m, qkv_side)
    report(f"M{m} sglang qkv mm", m, mm_qkv)
    report(f"M{m} sglang qkv pack", m, pack)
    report(f"M{m} sglang qkv a2a", m, a2a_in)


def _oproj_side(m, ws, g, gw, report):
    """The attention output [ws*M, k_shard] (all tokens, my heads): row block d
    goes to rank d, which concatenates the heads along K and multiplies."""
    ks = INNER // ws
    attn = (torch.randn(ws * m, ks, generator=g, device="cuda") / 8).to(BF16)
    wo = (torch.randn(HIDDEN, INNER, generator=gw, device="cuda") / 8).to(BF16)
    recv_o = torch.empty(ws * m, ks, device="cuda", dtype=BF16)
    a_full = torch.empty(m, INNER, device="cuda", dtype=BF16)
    y = torch.empty(m, HIDDEN, device="cuda", dtype=BF16)

    def a2a_out():
        dist.all_to_all_single(recv_o.view(-1), attn.view(-1))

    def unpack():
        a_full.view(m, ws, ks).copy_(recv_o.view(ws, m, ks).permute(1, 0, 2))

    def mm_o():
        torch.mm(a_full, wo.t(), out=y)

    def o_side():
        a2a_out()
        unpack()
        mm_o()

    report(f"M{m} sglang oproj side", m, o_side)
    report(f"M{m} sglang oproj a2a", m, a2a_out)
    report(f"M{m} sglang oproj unpack", m, unpack)
    report(f"M{m} sglang oproj mm", m, mm_o)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("-m", type=int, nargs="+", default=[3968, 7808, 11520])
    ap.add_argument("--min-seconds", type=float, default=1.5)
    a = ap.parse_args()
    local_rank, rank, ws, _ = B._setup_distributed()
    B.TIMING, B.MIN_SECONDS = "stream", a.min_seconds
    fh = open(a.out, "a") if rank == 0 else None

    def report(key, m, fn):
        us = B._median_us(fn, 10, 50)
        got = [None] * ws
        dist.all_gather_object(got, us)
        if rank == 0:
            rec = {
                "key": key,
                "m": m,
                "us": max(got),
                "per_rank_us": [round(u, 1) for u in got],
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{key:<36} {max(got):9.1f}us", flush=True)

    # Weights replicated (one seed), activations per rank.
    gw = torch.Generator(device="cuda").manual_seed(5)
    g = torch.Generator(device="cuda").manual_seed(100 + rank)
    for m in a.m:
        # Each side's tensors are its function's locals, freed when it returns.
        _qkv_side(m, rank, ws, g, gw, report)
        _oproj_side(m, ws, g, gw, report)
        torch.cuda.empty_cache()
    if fh:
        fh.close()
    dist.barrier()
    if rank == 0:
        print("BASELINE-DONE", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
