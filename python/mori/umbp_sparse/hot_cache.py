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
"""Capture-stable state for set-associative sparse KV. No framework callbacks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Set32Policy:
    """Least-recently-touched victim per set, tie breaking by ascending way.

    Expiry counts only steps with a live request. None disables expiry, zero
    forces a refill. Neither disables generation and mutable-tail checks.
    """

    window: int | None = 128
    refill: str = "demand"
    static_prefix: bool = False

    @property
    def planner_flags(self):
        """Bit zero selects the static layout. Bits 1-2 select sealed tile expansion."""
        return int(self.static_prefix) | (
            ("demand", "selective", "adjacent").index(self.refill) << 1
        )

    def __post_init__(self):
        if type(self.static_prefix) is not bool or self.refill not in (
            "demand",
            "selective",
            "adjacent",
        ):
            raise ValueError("invalid Set32 planner options")
        if self.window is not None and (
            type(self.window) is not int or not 0 <= self.window < 2**31
        ):
            raise ValueError("expected a nonnegative int32 window or None")

    @property
    def age_limit(self):
        return (2**31 - 1) if self.window is None else self.window


class Set32Cache:
    """One rank-local KV group, with independent per-layer replacement state.

    Physical page 0 is padding. A slot is either a whole page with a validity
    mask or an independent tile. Generations always belong to whole pages.
    Owners serialize writes after the last consumer and before the next plan.
    The attached graph retains these allocations for its entire lifetime.
    """

    def __init__(self, *, pages, layers, slots, parts, policy, device):
        if (
            not isinstance(policy, Set32Policy)
            or any(type(x) is not int or x < 1 for x in (pages, layers, slots, parts))
            or (policy.planner_flags and parts != 1)
            or (
                policy.static_prefix
                and (pages, slots, policy.window) != (73728, 4096, 128)
            )
            or pages < 2
            or parts not in (1, 4)
            or slots % 32
            or 3 * pages * parts >= 2**31
            or 3 * slots >= 2**31
        ):
            raise ValueError("invalid Set32 geometry or policy")
        import torch

        def zeros(*shape):
            return torch.zeros(shape, device=device, dtype=torch.int32)

        self._policy = policy
        self.versions = zeros(pages).fill_(1)
        self.epoch = zeros(1)
        self.tags = zeros(layers, 3, slots)
        self.directory = zeros(layers, pages * parts)
        self.step = zeros(layers)
        self.valid = zeros(layers, slots)

    @property
    def policy(self):
        return self._policy

    def invalidate(self, ids, *, full=False):
        """Enqueue on the producer stream. Never read page IDs on the host."""
        import torch

        if full:
            self.versions.add_(1)
        else:
            if (
                ids is None
                or ids.dtype != torch.long
                or ids.ndim != 1
                or ids.device != self.versions.device
            ):
                raise ValueError("expected rank-local physical page indices")
            self.versions.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        self.epoch.add_(1)
