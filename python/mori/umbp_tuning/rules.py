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
"""What a pool rule is, as numbers: the fields with their defaults and ranges, and the limits a
table or a watermark pair has to keep. See src/umbp/doc/pool-rules.md for the rules themselves.
"""

from __future__ import annotations

from typing import Mapping, Sequence

MEDIA = ("HBM", "DRAM", "SSD")  # tiers, top first
# A rule's fields and their defaults (PoolRule in pool_rules.h).
RULE = {"weight": 1, "demote": True, "admit": True, "retain_s": 0, "promote": "tier"}
W_MIN, W_MAX = 1 / 16, 16.0  # the range a class weight is searched in
# retain_s steps: idle seconds after which a key is dropped instead of demoted; 0 = never.
RETAIN = (32, 64, 128, 256, 512, 1024, 2048, 4096, 0)
PROMOTE = ("tier", "never", "on_read")
MARK_MAX = 0.99  # room above the high watermark for one eviction poll of writes
MARK_STEP = 0.02  # one write moves a watermark by at most this share of the tier
IDLE_BUCKETS = 14  # buckets of the state's reuse_by_idle (kAgeBuckets in pool_rules.h)

# Names of the parameters and facts a caller may give with a table (see catalog.catalog).
HINTS_LOSING = "hints.losing"
HINTS_DENSITY = "hints.density"
HINTS_DENSE_ONLY = "hints.dense_only"


def structural(
    p: Mapping[str, object],
    pools: Mapping[str, Sequence[str]],
    chain: Sequence[str],
    tiers: Sequence[str],
    marks: Mapping[str, object],
) -> list[str]:
    """Why a complete set of values `umbp.<pool>.<tag>.<field>` / `umbp.watermarks.<tier>.<high|low>`
    cannot be written, as sentences; [] when it can.

    `chain`: pools whose classes hold the blocks of prefix chains; they are always admitted and
    demoted, since a gap in a chain loses everything after it."""
    out = []
    for pool, tags in pools.items():
        g = f"umbp.{pool}"
        if pool in chain:
            out += [
                f"{g}.{t}.{f}: chain classes are always admitted and demoted"
                for t in tags
                for f in ("admit", "demote")
                if p.get(f"{g}.{t}.{f}", True) is not True
            ]
        elif (
            tags
            and len(tiers) > 1
            and all(f"{g}.{t}.admit" in p for t in tags)
            and not any(
                p[f"{g}.{t}.admit"] and p.get(f"{g}.{t}.demote", True) for t in tags
            )
        ):
            out.append(f"{g}: no class can reach the lower tier")
    for t in marks:
        hi, lo = p.get(f"umbp.watermarks.{t}.high"), p.get(f"umbp.watermarks.{t}.low")
        if hi is not None and lo is not None and not 0 < lo < hi <= MARK_MAX:
            out.append(f"umbp.watermarks.{t}: needs 0 < low < high <= {MARK_MAX}")
    return out
