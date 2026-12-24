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
"""MoRI cold-start policy for a single compact RC6-B worker.

The engine never opens storage. Only sealed history changes medium. The
authoritative PD landing view and the mutable tail remain mapped DRAM.
"""

import os
from dataclasses import dataclass

from .refill_config import select_backend


@dataclass(frozen=True)
class WorkerPlan:
    medium: str
    driver: str | None
    rank: int
    layers: tuple
    max_pairs: int
    grid: int
    tile_kib: int
    pages: int
    prefetch: bool = False
    route: str = "auto"

    @property
    def name(self):
        return select_backend(self.medium, self.driver)

    def __post_init__(self):
        if (
            type(self.rank) is not int
            or self.rank < 0
            or not self.layers
            or any(type(x) is not int or x < 0 for x in self.layers)
            or len(set(self.layers)) != len(self.layers)
            or type(self.pages) is not int
            or self.pages <= 1
            or type(self.max_pairs) is not int
            or not 0 < self.max_pairs < 2**25
            or type(self.grid) is not int
            or self.grid < 1
            or self.tile_kib != 4
            or self.pages * len(self.layers) * 4 >= 2**31
        ):
            raise ValueError("invalid compact refill layout")
        if (
            type(self.prefetch) is not bool
            or (self.prefetch and self.name != "io_uring")
            or self.route not in ("auto", "raid0", "round_robin")
            or (not self.prefetch and self.route != "auto")
        ):
            raise ValueError("invalid prefetch or routing selection")
        if self.name != "dram" and self.grid != 32:
            raise ValueError("SSD arena expects 32 CTAs")

    @classmethod
    def read(cls, *, rank, layers, max_pairs, grid, tile_kib, pages, env=None):
        e = os.environ if env is None else env
        medium = e.get("MORI_UMBP_BACKEND", "dram")
        driver = e.get("MORI_UMBP_SSD_BACKEND")
        name = select_backend(medium, driver)
        flag = e.get("MORI_UMBP_SSD_PREFETCH", "1" if name == "io_uring" else "0")
        if flag not in ("0", "1") or (flag == "1" and name != "io_uring"):
            raise ValueError("prefetch requires the io_uring provider")
        route = e.get("MORI_UMBP_URING_ROUTE", "auto")
        if flag == "0" and route != "auto":
            raise ValueError("routing requires asynchronous io_uring")
        return cls(
            medium,
            driver,
            rank,
            tuple(layers),
            max_pairs,
            grid,
            tile_kib,
            pages,
            flag == "1",
            route,
        )

    @property
    def ordered_gate(self):
        # Reject failed SSD steps collectively before returning output.
        return self.name != "dram"

    def backends(self):
        return (
            {}
            if self.name == "dram"
            else {p: ("ssd", {"ssd_backend": self.name}) for p in self.layers}
        )

    def receipt(self, main, tail):
        from .page_refill import MappedPages

        count = len(self.layers)
        if len(main) != count or len(tail) != count:
            raise ValueError("missing layer")
        for op in [*main, *tail]:
            if (
                op.pending is not None
                or op.source is None
                or len(op.source) != self.pages
                or op.tile_kib != self.tile_kib
                or op.max_ctas != self.grid
            ):
                raise RuntimeError("stale ticket or geometry mismatch")
        if any(type(op) is not MappedPages for op in tail):
            raise RuntimeError("non-native tail")
        if self.name == "dram":
            if any(type(op) is not MappedPages for op in main):
                raise RuntimeError("unexpected history transport")
        else:
            from .ssd_pages import SSDPages

            if any(type(op) is not SSDPages for op in main):
                raise RuntimeError("SSD selection was not honored")
            owner = main[0].worker
            if (
                owner.rank != self.rank
                or owner.name != self.name
                or owner.closed
                or owner.queue is None
                or owner.limit != self.max_pairs
                or set(owner.bound) != set(self.layers)
                or (owner.pipeline is not None) != self.prefetch
                or len(getattr(owner.queue, "flights", []))
                != (2 if self.prefetch else 0)
                or any(
                    op.worker is not owner or owner.layers[op.row] != p
                    for p, op in zip(self.layers, main, strict=True)
                )
            ):
                raise RuntimeError("wrong storage owner, driver or layer")
        actual_route = None
        if self.prefetch:
            actual_route = "raid0" if owner.queue.routed else "round_robin"
            if self.route != "auto" and actual_route != self.route:
                raise RuntimeError("wrong physical SSD route")
        return dict(
            actual_route=actual_route,
            driver=self.name,
            rank=self.rank,
            layers=count,
            pages=self.pages,
            prefetch=self.prefetch,
            route=self.route,
            max_pairs=self.max_pairs,
            tail="dram",
            **self.cost(),
        )

    def cost(self):
        # Minimum requested bytes only. No disk bandwidth or physical IO inferred.
        slots = self.max_pairs * 4
        pages = self.pages * len(self.layers)
        return {
            "ssd_extent_B": 0 if self.name == "dram" else pages * 16384,
            "sealed_index_B": 0 if self.name == "dram" else pages * 4,
            "file_staging_min_B": (
                (
                    2 * (slots * 4096 + 4095)
                    if self.prefetch
                    else slots * 4096 + 4095 + (4 + 2 * slots) * 4 + 4
                )
                if self.name == "io_uring"
                else 0
            ),
            "direct_scratch_min_B": slots * 4096 if self.name == "mflashkv" else 0,
        }

    def require_workspace(self, available):
        if type(available) is not int or available < self.cost()["file_staging_min_B"]:
            raise ValueError("insufficient extra host workspace for SSD")

    def verify_charge(self, charge, available):
        cost = self.cost()
        if (
            not cost["file_staging_min_B"] <= charge["host_B"] <= available
            or charge["device_B"]
            < cost["sealed_index_B"] + cost["direct_scratch_min_B"]
        ):
            raise RuntimeError("unexpected provider allocation")
        if self.name == "dram" and any(charge.values()):
            raise RuntimeError("unexpected DRAM side allocation")

    def activate(self, main, tail, *, fault, workspace, is_tensor, mode, width):
        """Validate bound providers and build the optional group output check.

        Call after registration and before capture. The caller owns the rank
        group, memory limits and rollback of a partially initialized arena.
        """
        from .completion import StepGate, storage_charge

        self.require_workspace(workspace)
        info = self.receipt(main, tail)
        charge = storage_charge(main, is_tensor)
        self.verify_charge(charge, workspace)
        info.update(charge, checked_before_output=self.ordered_gate)
        gate = StepGate(self, mode, fault, width=width) if self.ordered_gate else None
        return info, gate
