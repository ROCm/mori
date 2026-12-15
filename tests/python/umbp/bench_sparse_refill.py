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
"""Measure eager sealed-file refill on one GPU with a shared seeded miss trace."""

import argparse
import json
import os
import random
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter_ns

import numpy as np
import torch
from mori.umbp_sparse import SparseRefill
from mori.umbp_sparse.backends import FileTier, make_tier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--misses", type=int, default=32)
    parser.add_argument("--gemms", type=int, default=0)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--spdk-shm", help="also measure a ready SPDK proxy")
    parser.add_argument("--spdk-tenant", type=int)
    args = parser.parse_args()
    if (args.spdk_shm is None) != (args.spdk_tenant is None):
        parser.error("provide both the SPDK SHM name and tenant")
    rows, width = 8192, 576
    if (
        not 0 < args.misses <= rows
        or args.iterations <= 0
        or min(args.gemms, args.warmup) < 0
    ):
        parser.error("invalid sample count, miss count or overlap")
    configs = {
        "posix": {"backend": "posix"},
        "io_uring": {"backend": "io_uring"},
        "cco-proxy/posix": {"backend": "cco-proxy", "io": "posix"},
        "cco-proxy/io_uring": {"backend": "cco-proxy", "io": "io_uring"},
    }
    if args.spdk_shm:
        configs["spdk"] = {
            "backend": "spdk",
            "shm_name": args.spdk_shm,
            "tenant_id": args.spdk_tenant,
        }
    if args.direct:
        configs["hipfile"] = {"backend": "hipfile"}
    host = torch.randint(
        1,
        256,
        (rows, width),
        dtype=torch.uint8,
        device="cpu",
        generator=torch.Generator().manual_seed(741),
    )
    expected = host.clone()
    destination = torch.empty((args.misses, width), device="cuda", dtype=torch.uint8)
    dst = tuple(range(args.misses))
    matrix = torch.ones((1536, 1536), dtype=torch.bfloat16, device="cuda")
    product = torch.empty_like(matrix)
    samples = defaultdict(list)
    trace = random.Random(641)
    order = random.Random(987)
    thread_stream = torch.cuda.current_stream()
    with ExitStack() as stack:
        stores = {}
        for name, config in configs.items():
            if name != "spdk":
                config["directory"] = args.directory
            if name not in ("hipfile", "spdk"):
                config["direct"] = args.direct
            store = SparseRefill(make_tier(config, destination.device), width)
            stack.callback(store.close)
            store.publish(0, range(rows), {0: host})
            if 0 not in store.owners:
                raise RuntimeError(f"{name} failed publication")
            # Direct reads may otherwise pay for buffered fixture writeback
            # on first access. Keep this barrier out of serving admission.
            if isinstance(store.backend, FileTier) and store.backend.direct:
                for segment in store.owners[0][1]:
                    os.fdatasync(segment.file.fileno())
            stores[name] = store
        host.zero_()
        for iteration in range(args.warmup + args.iterations):
            src = tuple(trace.sample(range(rows), args.misses))
            reference = expected[list(src)]
            names = list(stores)
            order.shuffle(names)
            for name in names:
                store = stores[name]
                destination.zero_()
                thread_stream.synchronize()
                start = perf_counter_ns()
                store.submit(0, (src, dst), host, destination)
                submitted = perf_counter_ns()
                for _ in range(args.gemms):
                    torch.mm(matrix, matrix, out=product)
                if args.gemms:
                    thread_stream.synchronize()
                before_finish = perf_counter_ns()
                store.finish(0)
                thread_stream.synchronize()
                ready = perf_counter_ns()
                if not torch.equal(destination.cpu(), reference):
                    raise RuntimeError(f"{name} returned incorrect KV at {iteration}")
                if iteration >= args.warmup:
                    samples[name].append(
                        (submitted - start, ready - before_finish, ready - start)
                    )
    print(
        json.dumps(
            {
                "settings": vars(args),
                "gpu": torch.cuda.get_device_name(),
                "hip": torch.version.hip,
                "rows": rows,
                "row_bytes": width,
            }
        )
    )
    for name, values in samples.items():
        percentiles = np.percentile(np.asarray(values) / 1000, [50, 99], axis=0).T
        print(
            json.dumps(
                {
                    "backend": name,
                    "samples": len(values),
                    "us_p50_p99": dict(
                        zip(
                            ("submit", "exposed_wait", "end_to_end"),
                            percentiles.round(1).tolist(),
                            strict=True,
                        )
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
