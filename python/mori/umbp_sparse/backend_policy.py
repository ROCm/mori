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
# SPDX-License-Identifier: MIT
"""Shared cold-start and receipt rules. No drivers, framework or GPU imports."""


def select_backend(backend, ssd_backend=None):
    if backend == "dram" and ssd_backend is None:
        return "dram"
    if backend == "ssd":
        if ssd_backend is None:
            return "io_uring"
        if ssd_backend in ("io_uring", "mflashkv"):
            return ssd_backend
    raise ValueError("expected dram, or ssd with io_uring or mflashkv")


def storage_policy(env, *, driver=None):
    """Resolve once at bind. A supplied driver is an explicit physical layer override."""
    if driver is None:
        driver = select_backend(
            env.get("MORI_UMBP_BACKEND", "dram"), env.get("MORI_UMBP_SSD_BACKEND")
        )
    if driver not in ("dram", "io_uring", "mflashkv"):
        raise ValueError("unknown history driver")
    flag = env.get("MORI_UMBP_SSD_PREFETCH", "1" if driver == "io_uring" else "0")
    if flag not in ("0", "1") or (flag == "1" and driver != "io_uring"):
        raise ValueError("prefetch requires the io_uring provider")
    route = env.get("MORI_UMBP_URING_ROUTE", "auto")
    if route not in ("auto", "raid0", "round_robin") or (
        flag == "0" and route != "auto"
    ):
        raise ValueError("invalid or inactive prefetch route")
    return driver, flag == "1", route


def storage_cost(driver, prefetch, *, pages, layers, max_pairs):
    """Minimum extra bytes for a worker. The authoritative landing pool is separate."""
    if (
        driver not in ("dram", "io_uring", "mflashkv")
        or type(prefetch) is not bool
        or (prefetch and driver != "io_uring")
    ):
        raise ValueError("invalid storage cost policy")
    if any(type(x) is not int or x < 1 for x in (pages, layers, max_pairs)):
        raise ValueError("invalid storage cost geometry")
    slots = max_pairs * 4
    pages *= layers
    return {
        "ssd_extent_B": 0 if driver == "dram" else pages * 16384,
        "sealed_index_B": 0 if driver == "dram" else pages * 4,
        "file_staging_min_B": (
            (
                2 * (slots * 4096 + 4095)
                if prefetch
                else slots * 4096 + 4095 + (4 + 2 * slots) * 4 + 4
            )
            if driver == "io_uring"
            else 0
        ),
        "direct_scratch_min_B": slots * 4096 if driver == "mflashkv" else 0,
    }


def verify_storage_receipt(info, env, *, rank, pages, layers, max_pairs):
    """Verify actual resources against intent on the worker and in offline checks."""
    driver, prefetch, route = storage_policy(env)
    expected = dict(
        driver=driver,
        rank=rank,
        layers=layers,
        pages=pages,
        max_pairs=max_pairs,
        tail="dram",
        checked_before_output=driver != "dram",
        prefetch=prefetch,
        route=route,
        **storage_cost(
            driver, prefetch, pages=pages, layers=layers, max_pairs=max_pairs
        ),
    )
    for key, value in expected.items():
        if type(info.get(key)) is not type(value) or info[key] != value:
            raise ValueError(f"invalid refill receipt field {key}")
    actual = info["actual_route"]
    for key in ("host_B", "device_B", "native_host_B", "native_device_B"):
        if type(info[key]) is not int or info[key] < 0:
            raise ValueError("invalid provider allocation")
    if prefetch:
        if (
            actual not in ("raid0", "round_robin")
            or route not in ("auto", actual)
            or not info["native_host_B"]
            or not info["native_device_B"]
        ):
            raise ValueError("invalid prefetch receipt")
    elif actual is not None or info["native_host_B"] or info["native_device_B"]:
        raise ValueError("unexpected native prefetch resources")
    workspace = int(env.get("MORI_UMBP_HOST_WORKSPACE_BYTES", "0"))
    if (
        info["host_B"] > workspace
        # Native queue metadata cannot stand in for the torch-owned flights
        # or per-layer generation indices. Charge these allocations separately.
        or info["host_B"] - info["native_host_B"] < info["file_staging_min_B"]
        or info["device_B"] - info["native_device_B"]
        < info["sealed_index_B"] + info["direct_scratch_min_B"]
        or (driver == "dram" and (info["host_B"] or info["device_B"]))
    ):
        raise ValueError("refill receipt violates memory budget")
