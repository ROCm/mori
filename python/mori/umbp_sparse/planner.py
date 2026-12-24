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
# SPDX-License-Identifier: Apache-2.0
"""Compact wave64 plan for ordered Top-K. No engine import or host page walk."""

import ctypes as ct
import re
from pathlib import Path

PLAN_ARGS = [ct.c_void_p] * 21 + [ct.c_int] * 19 + [ct.c_void_p]


def source(include, *, rows, requests, flags, entry="mori_sparse_plan"):
    """Build the stand-alone HIP unit. No dependency on a framework's include tree."""
    if (
        not all(type(i) is int for i in (rows, requests, flags))
        or not (0 < rows < 32768 and 0 < requests <= min(255, rows) and 0 <= flags <= 5)
        or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", entry)
    ):
        raise ValueError("invalid planner specialization")
    root = Path(include)
    unit = (root / "planner.hpp").read_text("utf8")
    algo = (root / "set32.hpp").read_text("utf8")
    if (
        unit.count('#include "set32.hpp"') != 1
        or unit.count("int mori_sparse_plan(") != 1
    ):
        raise ValueError("incompatible planner source")
    updates = (root / "updates.hpp").read_text("utf8").replace("#pragma once", "")
    return (
        updates
        + "\n"
        + f"#define MORI_PLAN_ROWS {rows}\n#define MORI_PLAN_REQUESTS {requests}\n"
        f"#define MORI_PLAN_FLAGS {flags}\n"
        + unit.replace('#include "set32.hpp"', algo)
        .replace("#pragma once", "")
        .replace("int mori_sparse_plan(", f"int {entry}(")
    )


class PlanWorkspace:
    """One in-flight writer. The ring owns reuse after the consumer's release."""

    def __init__(self, spec, z, offset):
        import torch

        if not spec.compact:
            raise ValueError("compact workspace required")
        n = spec.rows * 128
        self.offset = offset
        self.scratch = z(3, spec.pages * spec.parts)
        self.physical = z(n)
        self.writer = z(n)
        self.table = z(spec.rows, spec.cols * spec.parts)
        self.pairs = z(2, n, 2)
        self.count = z(2)
        self.mask4 = z(n)
        self.used = self.recorded = False
        self.released = torch.cuda.Event()


class CompactPlanner:
    """Run the fused planner on the caller's stream before history issue.

    Inputs are int32 token tile IDs [rows, 128], page table [rows/Q, cols]
    and effective lengths [rows/Q]. Negative IDs are padding. The caller
    supplies stable rank-local views, a checked home mapping and zeroed
    workspaces. No writes to IDs, lengths, page table or generation vector.
    """

    def __init__(
        self,
        arena,
        *,
        library,
        policy="set",
        cap=0,
        requests=None,
        entry="mori_sparse_plan",
    ):
        import torch

        from .refill_config import prepare_planner

        s = arena.spec
        if requests is None:
            requests = min(255, s.rows)
        if (
            not s.compact
            or s.ways != 32
            or arena.planner is not None
            or arena.pending
            or policy != "set"
            or s.trace
            or library is None
            or type(cap) is not int
            or not 0 <= cap <= 1024
            or type(requests) is not int
            or not 0 < requests <= min(s.rows, 255)
            or not 0 < s.rows < 32768
            or not 1 < s.pages <= 92160
            or s.parts not in (1, 4)
            or s.slots % 32
            or s.slots <= 0
            or not 0 < s.cols
            or requests * s.cols * s.parts >= 2**31
            or s.n * s.parts >= 2**31
            or len(arena.work) != s.flights
            or not arena.work
            or len(arena.main) != s.layers
            or len(arena.tail) != s.layers
        ):
            raise ValueError("invalid compact planner")
        cache = arena.hot_cache
        flags = cache.policy.planner_flags
        if cache.policy.static_prefix and (
            s.pages,
            s.primary,
            s.resident,
            s.parts,
            s.window,
            cap,
        ) != (73728, 24384, 4096, 1, 128, 0):
            raise ValueError("prefix requires fixed primary layout")
        if (
            arena.versions is not cache.versions
            or arena.tags is not cache.tags
            or arena.directory is not cache.directory
            or arena.step is not cache.step
        ):
            raise ValueError("planner cannot mix cache owners")
        self.lib = ct.CDLL(str(library))
        if self.lib.mori_set32_abi() != 3 or self.lib.mori_plan_geometry() != (
            (s.rows << 16) | (requests << 8) | flags
        ):
            raise RuntimeError("planner ABI, policy or geometry mismatch")
        self.launch = getattr(self.lib, entry)
        self.launch.restype = ct.c_int
        # Stream, twenty device views, nineteen scalars and optional timestamps.
        self.launch.argtypes = PLAN_ARGS
        self._requests = requests
        self._cache = cache
        self._work = tuple(arena.work)
        prepare_planner(
            arena.main, arena.tail, ((w.pairs[0], w.scratch[1]) for w in arena.work)
        )
        self.tile_reads = torch.zeros(s.layers, device=arena.device, dtype=torch.int64)
        self.mask_metadata_bytes = (
            4 * (s.layers * s.slots + s.flights * s.rows * 128) + s.layers * 8
        )
        self.valid = cache.valid
        self.cap = cap
        self.optimized = cache.policy.static_prefix
        self.stages = None
        self.direct = None
        for x in arena.main + arena.tail:
            x.fused_check = True
            x.subpage = s.parts == 4
            if s.extent and s.extent != s.pages:
                x.bind_span(s.primary + 1, s.pages)
        arena.planner = self

    def enqueue(self, a, layer, w, ids, table, lens, q):
        import torch

        s = a.spec
        rows = len(ids)
        if (
            a.hot_cache is not self._cache
            or not any(t is w for t in self._work)
            or not 0 <= layer < s.layers
            or type(q) is not int
            or q <= 0
            or rows % q
            or not 0 < rows <= s.rows
            or rows // q > self._requests
            or ids.shape != (rows, 128)
            or lens.shape != (rows // q,)
            or table.ndim != 2
            or table.size(0) != rows // q
            or not 0 < table.size(1) <= s.cols
            or any(
                t.dtype != torch.int32 or t.device != a.kv.device or t.stride(-1) != 1
                for t in (ids, lens, table)
            )
        ):
            raise ValueError("invalid plan input or foreign workspace")
        step = a.step[layer : layer + 1]
        tags = a.tags[layer]
        base = layer * s.resident
        n = s.rows * 128
        age = a.hot_cache.policy.age_limit
        stage = 0
        tensors = (
            ids,
            table,
            lens,
            w.physical,
            w.scratch,
            w.writer,
            w.table,
            w.count,
            step,
            tags,
            a.directory[layer],
            a.versions,
            a.fault,
            w.pairs,
            a.stats[layer],
            self.valid[layer],
            w.mask4,
            self.tile_reads[layer : layer + 1],
            a.home,
            a.extra[layer] if s.track else a.direct_counts[layer : layer + 1],
        )
        args = (
            s.parts,
            s.primary,
            s.n + layer * s.primary,
            stage,
            self.cap,
            s.pages * s.parts,
            s.slots,
            s.cols * s.parts,
            n,
            q,
            rows,
            table.size(1),
            table.stride(0),
            ids.stride(0),
            (base + 1) * s.parts - 1,
            (w.offset + 1) * s.parts - 1,
            age,
            int(s.track),
        )
        if min(args) < 0 or max(args) >= 2**31:
            raise ValueError("HIP geometry exceeds int32")
        rc = self.launch(
            ct.c_void_p(torch.cuda.current_stream(a.device).cuda_stream),
            *(ct.c_void_p(t.data_ptr()) for t in tensors),
            *(ct.c_int(z) for z in args),
            ct.c_int(a.hot_cache.policy.planner_flags),
            ct.c_void_p(
                0 if self.stages is None else self.stages[layer, 12:].data_ptr()
            ),
        )
        if rc:
            raise RuntimeError(f"sparse plan launch failed {rc}")

        a.main[layer].bind_mask4(w.mask4)
        audit = getattr(a, "audit", None)
        if audit is not None:
            audit(layer, 2)
