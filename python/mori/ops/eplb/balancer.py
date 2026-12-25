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
"""Expert-parallel load balancing (EPLB) while a model runs: :class:`ExpertBalancer`."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

from .mover import ExpertMover
from .placement import Move, identity, moves, slot_of, swap_experts, visits
from .router import ExpertRouter


# fewer sampled tokens say nothing about a layer
_LEAST = 256


@dataclass(frozen=True)
class BalancerConfig:
    """``first``: the steps before the first plan, and between plans as long as they still gain much; ``every``: the steps
    between plans from then on; ``rounds``: plans to make, 0: no end. ``most_swaps``: swaps a layer in a plan; ``room``: slots of a
    rank that a plan changes in a layer, for which the receive buffer has space; ``gain``: the least a plan must lower a layer's
    cost (see :func:`~mori.ops.eplb.placement.swap_experts`), else the layer stays as it is; ``tokens``: tokens a layer that a
    rank samples for a plan.
    """

    first: int = 64
    every: int = 1024
    rounds: int = 0
    most_swaps: int = 16
    room: int = 8
    gain: float = 0.01
    tokens: int = 1024


@dataclass
class _Change:
    """A layer's next placement."""

    layer: int
    slots: np.ndarray
    plan: list[Move]


class ExpertBalancer:
    """Keeps the experts that tokens use together on one rank, and the rows even over the ranks, in every MoE layer.

    The model routes with :meth:`route` (expert ids to slots, some tokens sampled) and gives the slots to its MoE op, whose
    weights are ``layers``. It calls :meth:`step` behind every forward, on every rank. From time to time the balancer plans swaps
    of experts between ranks from the tokens sampled since the last plan, moves their weights in the background with
    ``mori.io``, and puts one layer a step into use, in the same step on every rank. Slots, weights and tables keep their
    addresses, so captured CUDA graphs follow.

    ``experts``, ``topk``: of every layer. ``layers``: by layer, the rank's weight tensors (``w1, w1_scale, w2, w2_scale`` of :class:`mori.ops.mega_moe.MegaMoeWeights`),
    contiguous, one expert behind the other: at the start expert ``e`` is in slot ``e``. ``group``: the ranks of one node, in
    slot order (default: all). Collective, over all processes of the job."""

    def __init__(
        self,
        layers,
        experts: int,
        topk: int,
        group: dist.ProcessGroup | None = None,
        config: BalancerConfig | None = None,
    ):
        self.config = config or BalancerConfig()
        ranks = (
            dist.get_process_group_ranks(group)
            if group is not None
            else list(range(dist.get_world_size()))
        )
        # the main thread's votes and the worker's collectives must not mix
        self._votes = dist.new_group(ranks, backend="gloo")
        self._work = dist.new_group(ranks, backend="gloo", timeout=timedelta(minutes=5))
        self.ranks = len(ranks)
        device = torch.device("cuda", torch.cuda.current_device())
        layers = [list(w[:4]) for w in layers]
        if experts % self.ranks:
            raise ValueError(f"{experts} experts do not divide over {self.ranks} ranks")
        #: ``[layers, experts]``: the expert in each slot
        self.slots = identity(len(layers), experts)
        self.router = ExpertRouter(
            slot_of(self.slots), topk, device, keep=self.config.tokens
        )
        self.mover = ExpertMover(
            layers,
            self._work,
            per_rank=experts // self.ranks,
            room=self.config.room,
            device=device,
        )
        #: of the last plan: (the part of the sampled tokens that the busiest rank gets before, after) by layer
        self.busiest: list[tuple[float, float]] = []
        self.steps = self.plans = 0
        self._next = self.config.first
        # the worker's state: the plan's changes, how many of them are in every buffer they need, how many are in use
        self._changes: list[_Change] | None = None
        self._ready = self._used = 0
        self._running = False
        self._error: BaseException | None = None
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._free: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._worker, args=(device,), name="mori-eplb", daemon=True
        )
        self._thread.start()

    # --- the model's side ---------------------------------------------------------------------------

    def route(
        self, layer: int, ids: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The slots of the experts ``ids`` (int32 ``[tokens, topk]``) of ``layer``."""
        return self.router(layer, ids, out)

    def step(self) -> bool:
        """Behind a forward, on every rank and on the model's stream. Whether a layer's placement changed."""
        self.steps += 1
        if self._running:
            return self._take_over()
        if self.steps >= self._next and (
            not self.config.rounds or self.plans < self.config.rounds
        ):
            self.plans += 1
            self._running, self._changes, self._ready, self._used = True, None, 0, 0
            self._jobs.put(self.router.take())
        return False

    def _take_over(self) -> bool:
        """The next layer that every rank has, if there is one."""
        changes = self._changes
        done = changes is not None and self._used == len(changes)
        vote = torch.tensor([-1 if self._error else self._ready + int(done)])
        dist.all_reduce(vote, dist.ReduceOp.MIN, group=self._votes)
        if vote.item() < 0:
            raise RuntimeError("expert balancing failed on a rank") from self._error
        if vote.item() <= self._used:
            return False
        if done:
            self._running = False
            gained = np.mean([a - b for a, b in self.busiest] or [0.0])
            soon = gained >= 2 * self.config.gain
            self._next = self.steps + (self.config.first if soon else self.config.every)
            return False
        c = changes[self._used]
        self.mover.commit(c.layer, c.plan)
        self.router.place(c.layer, slot_of(c.slots))
        self.slots[c.layer] = c.slots
        self._used += 1
        self._free.put(torch.cuda.current_stream().record_event())
        return True

    def close(self) -> None:
        """Ends the worker. A plan under way is dropped: call it at the same step on every rank."""
        self._jobs.put(None)
        self._free.put(None)
        self._thread.join()

    # --- the worker ---------------------------------------------------------------------------------

    def _worker(self, device: torch.device) -> None:
        torch.cuda.set_device(device)
        while (job := self._jobs.get()) is not None:
            try:
                self._run(*job)
            except (
                BaseException
            ) as e:  # noqa: BLE001 (the next step raises it, on every rank)
                self._error = e
                return

    def _sampled(self, sample: torch.Tensor, seen: torch.Tensor) -> list[np.ndarray]:
        """By layer, the sampled tokens of all ranks, from each rank in proportion to the tokens it routed."""
        parts = [torch.empty_like(sample) for _ in range(self.ranks)]
        counts = [torch.empty_like(seen) for _ in range(self.ranks)]
        dist.all_gather(parts, sample, group=self._work)
        dist.all_gather(counts, seen, group=self._work)
        keep, out = sample.shape[1], []
        for layer in range(sample.shape[0]):
            n = [int(c[layer]) for c in counts]
            most = max(*n, 1)
            tokens = torch.cat(
                [p[layer, : min(x, keep) * x // most] for p, x in zip(parts, n)]
            )
            out.append(tokens[(tokens >= 0).all(1)].numpy().astype(np.int64))
        return out

    def _run(self, sample: torch.Tensor, seen: torch.Tensor, sampled) -> None:
        sampled.synchronize()
        changes, busiest = [], []
        for layer, tokens in enumerate(self._sampled(sample, seen)):
            old = new = self.slots[layer]
            if len(tokens) >= _LEAST:
                new = swap_experts(
                    old,
                    tokens,
                    self.ranks,
                    most=self.config.most_swaps,
                    room=self.config.room,
                    gain=self.config.gain,
                )
                busiest.append(
                    tuple(
                        float(visits(s, tokens, self.ranks).max()) for s in (old, new)
                    )
                )
            if plan := moves(old, new):
                changes.append(_Change(layer, new, plan))
        self.busiest = busiest
        self._changes = changes
        for i, c in enumerate(changes):
            if i:
                # every rank's buffer is free again
                used = self._free.get()
                if used is None:
                    return
                used.synchronize()
            dist.barrier(group=self._work)
            self.mover.push(c.layer, c.plan)
            self._ready = i + 1
        if changes and self._free.get() is None:
            return


__all__ = ["BalancerConfig", "ExpertBalancer"]
