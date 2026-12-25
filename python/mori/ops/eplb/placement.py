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
"""Which expert sits in which slot, on the CPU.

A layer has ``experts`` slots, rank ``r`` owns slots ``[r * per_rank, (r + 1) * per_rank)``, and every expert has one. All
functions break ties by the lowest index, so ranks that pass the same tokens get the same placement.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# the cost of a placement beside the busiest rank's tokens, see swap_experts
_SUM, _ROWS = 0.1, 0.08
# a swap that lowers the cost by less is noise of the sample
_STEP = 0.001


def identity(layers: int, experts: int) -> np.ndarray:
    """``[layers, experts]``: expert ``e`` in slot ``e``."""
    return np.tile(np.arange(experts, dtype=np.int32), (layers, 1))


def visits(slots: np.ndarray, tokens: np.ndarray, ranks: int) -> np.ndarray:
    """``[ranks]``: the part of ``tokens`` (``[n, topk]`` experts) that has an expert on each rank."""
    rank = slot_of(slots)[tokens] // (slots.size // ranks)
    return np.array([(rank == r).any(1).mean() for r in range(ranks)])


def swap_experts(
    slots: np.ndarray,
    tokens: np.ndarray,
    ranks: int,
    *,
    most: int = 16,
    room: int = 8,
    gain: float = 0.01,
) -> np.ndarray:
    """One layer's placement after at most ``most`` swaps of two experts on different ranks, for a sample of its ``tokens``
    (``[n, topk]``, the experts of each). A token costs a row on the link to every rank that has one of its experts, so
    experts that tokens use together belong on one rank.

    Each swap is the one that lowers the cost most: the part of the tokens that the busiest rank gets, ``_SUM`` of the sum
    over the ranks, and ``_ROWS`` of the busiest rank's rows over the mean. Swaps that lower it by less than ``gain`` together are
    not worth their copies: the placement stays. Experts that are not swapped keep their slots, and at most ``room`` slots of a
    rank change.
    """
    n, experts = len(tokens), slots.size
    per = experts // ranks
    old, slots = slots, slots.copy()
    uses = np.zeros((n, experts), np.float32)
    uses[np.arange(n)[:, None], tokens] = 1
    rows = uses.sum(0)
    rank = slot_of(slots) // per
    # [n, ranks]: how many of a token's experts each rank has
    held = np.stack([uses[:, rank == r].sum(1) for r in range(ranks)], 1)
    a, b = np.triu_indices(experts, 1)
    at = np.arange(a.size)

    def cost(tokens_by_rank, rows_by_rank):
        t, w = tokens_by_rank / n, rows_by_rank * (ranks / rows.sum())
        return t.max(-1) + _SUM * t.sum(-1) + _ROWS * w.max(-1)

    start = now = None
    for _ in range(most):
        t = (held > 0).sum(0).astype(np.float64)
        w = np.bincount(rank, rows, ranks)
        # the tokens for which an expert is the only one on its rank, and those that a rank gets new with it
        alone = uses * (held[:, rank] == 1)
        leave, enter = alone.sum(0), uses.T @ (held == 0).astype(np.float32)
        both = alone.T @ uses
        p, q = rank[a], rank[b]
        t2, w2 = np.tile(t, (a.size, 1)), np.tile(w, (a.size, 1))
        t2[at, p] += enter[b, p] - leave[a] + both[a, b]
        t2[at, q] += enter[a, q] - leave[b] + both[b, a]
        w2[at, p] += rows[b] - rows[a]
        w2[at, q] += rows[a] - rows[b]
        # a full rank can still swap an expert that has moved already
        moved = np.empty(experts, bool)
        moved[slots] = slots != old
        fixed = ~moved & (np.bincount(rank, moved, ranks) >= room)[rank]
        c = np.where((p == q) | fixed[a] | fixed[b], np.inf, cost(t2, w2))
        k, now = int(c.argmin()), float(cost(t, w))
        start = now if start is None else start
        if not c[k] <= now - _STEP:
            break
        now = float(c[k])
        x, y = int(a[k]), int(b[k])
        i, j = np.flatnonzero(slots == x)[0], np.flatnonzero(slots == y)[0]
        slots[i], slots[j] = y, x
        d = uses[:, y] - uses[:, x]
        held[:, rank[x]] += d
        held[:, rank[y]] -= d
        rank[x], rank[y] = rank[y], rank[x]
    return slots if start is not None and start - now >= gain else old


class Move(NamedTuple):
    """An expert that changes its slot."""

    src: int  # the slot that holds it
    dst: int  # the slot it goes to


def moves(old: np.ndarray, new: np.ndarray) -> list[Move]:
    """The moves that turn one layer's placement ``old`` into ``new``, by destination slot."""
    where = np.empty_like(old)
    where[old] = np.arange(old.size, dtype=old.dtype)
    return [Move(int(where[new[d]]), int(d)) for d in np.flatnonzero(old != new)]


def slot_of(slots: np.ndarray) -> np.ndarray:
    """The inverse, ``[.., experts]``: the slot of each expert."""
    return np.argsort(slots, axis=-1).astype(np.int32)


__all__ = [
    "Move",
    "identity",
    "moves",
    "slot_of",
    "swap_experts",
    "visits",
]
