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
"""``Group``: the ranks that run cco ops together, and the one communicator they share."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any


class Handle:
    """An op of a :class:`Group`. ``op`` is the instance ``factory`` built."""

    def __init__(self, name: str, factory: Callable[[Any], Any]):
        self.name, self.factory = name, factory
        self.op: Any = None

    def __repr__(self) -> str:
        return f"<Handle {self.name!r}: {self.op!r}>"


class Group:
    """Ops over one set of ranks, on one communicator.

    ``exchange(obj)`` returns every rank's ``obj`` in rank order; all ranks call it together.
    :meth:`from_torch` takes it from a process group.

    The communicator is created by the first :meth:`build` (or :attr:`comm`), so a group that
    runs no cco op costs nothing. Like the ops themselves, ``build``, ``comm`` and ``close``
    are collective: every rank calls them in the same order.

    A factory that raises on one rank after its peers entered a collective leaves them waiting
    there. One that raises on some ranks only, once all have returned, raises on every rank.
    """

    _cache: dict[tuple, Group] = {}

    def __init__(
        self,
        rank: int,
        world_size: int,
        exchange: Callable[[Any], Sequence[Any]],
        *,
        per_rank_vmm: int = 0,
    ):
        if not 0 <= rank < world_size:
            raise ValueError(f"rank={rank} not in [0, {world_size})")
        self.rank, self.world_size = rank, world_size
        self._exchange = exchange
        #: Address space per rank for every op's windows; 0 is the GPU's memory size.
        self._per_rank_vmm = per_rank_vmm
        self._handles: list[Handle] = []
        self._comm = None
        self._limit: float | None = None  # what set_wait_timeout() was given
        self._heeds_faults = False  # it was called: a NIC error is a fault, on any comm
        self._key: tuple | None = None
        self._closed = False

    @classmethod
    def from_torch(cls, pg=None, *, per_rank_vmm: int = 0) -> Group:
        """The group of a ``torch.distributed`` process group (default: the world).

        Process groups over the same ranks, such as a device group and its CPU twin, share
        one ``Group`` until it is closed.
        """
        import torch
        import torch.distributed as dist

        pg = dist.group.WORLD if pg is None else pg
        ranks = tuple(dist.get_process_group_ranks(pg))

        def exchange(obj):
            out = [None] * len(ranks)
            dist.all_gather_object(out, obj, group=pg)
            return out

        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        key = (ranks, device)
        group = cls._cache.get(key)
        if group is None:
            rank = ranks.index(dist.get_rank())
            group = cls(rank, len(ranks), exchange, per_rank_vmm=per_rank_vmm)
            group._key = key
            cls._cache[key] = group
        elif per_rank_vmm not in (0, group._per_rank_vmm):
            raise ValueError(
                f"these ranks already have a group with per_rank_vmm={group._per_rank_vmm}"
            )
        else:
            group._exchange = exchange  # the earlier process group may be gone
        return group

    @property
    def comm(self):
        """The :class:`mori.cco.Communicator`; the first access creates it, collectively."""
        self._check_open()
        if self._comm is None:
            self._comm = self._make_comm()
            if self._heeds_faults:
                self._comm.set_wait_timeout(None)
        return self._comm

    def _make_comm(self):
        from mori.cco import Communicator, UniqueId

        uid = bytes(Communicator.get_unique_id()) if self.rank == 0 else None
        uid = self._exchange(uid)[0]
        return Communicator.init(
            self.world_size, self.rank, UniqueId.from_bytes(uid), self._per_rank_vmm
        )

    def build(self, name: str, factory: Callable[[Any], Any]) -> Handle:
        """Build ``factory(comm)`` on every rank and keep it under ``name``.

        Windows are paired by creation order, so the names are compared first: ranks that
        build in different orders all raise, naming who builds what.
        """
        self._check_open()
        if any(h.name == name for h in self._handles):
            raise ValueError(f"the group already has an op named {name!r}")
        handle = Handle(name, factory)
        self._build(handle)
        return handle

    def _build(self, handle: Handle) -> None:
        name = handle.name
        names = self._exchange((len(self._handles), name))
        if len(set(names)) > 1:
            raise RuntimeError(
                "ranks build ops in different orders: "
                + ", ".join(f"rank {r}: #{i} {n!r}" for r, (i, n) in enumerate(names))
            )
        error = None
        try:
            handle.op = handle.factory(self.comm)
        except Exception as e:
            error = e
        failed = self._exchange(None if error is None else f"{error!r}")
        if any(failed):
            _close(handle)
            if error is not None:
                raise error
            rank = next(r for r, e in enumerate(failed) if e)
            raise RuntimeError(
                f"building {name!r} failed on rank {rank}: {failed[rank]}"
            )
        self._handles.append(handle)

    def rebuild(
        self, rank: int, world_size: int, exchange: Callable[[Any], Sequence[Any]]
    ) -> None:
        """Move the group to other members: close the ops and the communicator, then call every
        factory again, in the same order, on a new communicator.

        Collective over the new members only, so ranks that are gone do not matter. A process
        that joins calls :meth:`build` for the same names in the same order instead. Handles
        stay valid and get a new ``op``; a factory must take the rank and the size from its
        ``comm``. The waits have no limit again, since the first calls may compile. If it fails,
        no op is built and the call may be repeated.
        """
        self._check_open()
        if not 0 <= rank < world_size:
            raise ValueError(f"rank={rank} not in [0, {world_size})")
        self._forget()
        self._drop()
        self._limit = None
        self.rank, self.world_size, self._exchange = rank, world_size, exchange
        handles, self._handles = self._handles, []
        try:
            for h in handles:
                self._build(h)
        except BaseException:
            self._drop()
            self._handles = handles
            raise

    # ── faults ──
    # All but reset() are local and act on the communicator (mori.cco.Communicator).

    def set_wait_timeout(self, seconds: float | None) -> None:
        """Limit every single wait for a peer inside this rank's kernels; None: no limit, the
        default. Set it after a first call of each op, which may include a compile."""
        self.comm.set_wait_timeout(seconds)
        self._limit, self._heeds_faults = seconds, True

    def abort(self) -> None:
        """End this rank's running and later waits. Any thread may call it."""
        comm = self._comm  # not the property, which would create one
        if comm is not None:
            comm.abort()

    @property
    def fault(self):
        """The first wait of this rank that gave up (:class:`mori.cco.CommFault`), or None.

        What the ranks computed is right only if none of them has a fault, so they have to tell
        each other (as :meth:`ElasticGroup.settle` does). A rank with a fault sends nothing
        until :meth:`reset`, so its peers give up in turn, but one that was late may still find
        what it waited for and see no fault.
        """
        return None if self._comm is None else self._comm.fault

    @property
    def reset_keeps_ops(self) -> bool:
        """Whether :meth:`reset` leaves the ops, and so their addresses, as they are."""
        return all(getattr(h.op, "reset_clears_faults", False) for h in self._handles)

    def reset(self) -> None:
        """Make the same ranks work again after a fault, on all of them. Collective.

        If every op says its ``reset()`` is enough (``reset_clears_faults``), they are reset;
        else the group is built again, as by :meth:`rebuild`, and the handles have new ops. The
        limit on the waits stays.
        """
        self._check_open()
        self._synchronize()
        self._exchange(None)  # no peer still writes into the state cleared below
        if self.reset_keeps_ops:
            self._reset_ops()
        else:
            limit = self._limit
            self.rebuild(self.rank, self.world_size, self._exchange)
            if limit is not None:
                self.set_wait_timeout(limit)  # the same ops: their kernels are compiled

    @property
    def can_skip(self) -> bool:
        """Whether every op can go on without some ranks (``op.can_skip_ranks``). Not a group
        without ops: it has no communicator to keep."""
        return bool(self._handles) and all(
            getattr(h.op, "can_skip_ranks", False) for h in self._handles
        )

    def skip(
        self, ranks: Iterable[int], exchange: Callable[[Any], Sequence[Any]]
    ) -> None:
        """Go on without ``ranks``, which are gone, on the ops as they are: nobody sends to them
        or waits for them, and the others keep their rank. Replaces an earlier set. Collective
        over the ranks that are left; ``exchange`` is theirs. Clears a fault.

        What was meant for a rank that is gone is dropped, such as an EP token for one of its
        experts: route around them. Routing handles from before are refused. To take a rank back,
        :meth:`rebuild`. A process that only
        hung must be ended first, since the others keep the memory it can write to.
        """
        import torch

        self._check_open()
        if not self.can_skip:
            raise RuntimeError("an op of this group cannot go on without some ranks")
        torch.cuda.synchronize()
        self._exchange = exchange
        self._exchange(None)
        self.comm.skip_ranks(ranks)
        self._reset_ops()

    def _reset_ops(self) -> None:
        for h in self._handles:
            h.op.reset(barrier=lambda: self._exchange(None))
        self._synchronize()
        if self._comm is not None:
            self._comm.clear_fault()
        self._exchange(None)

    def _synchronize(self) -> None:
        """Wait for the GPU work of this rank's ops. A group without ops, such as one that
        only follows its members, has none and may run without a GPU."""
        if self._handles or self._comm is not None:
            import torch

            torch.cuda.synchronize()

    def close(self) -> None:
        """Close the ops, newest first, then the communicator. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._forget()
        self._drop()
        self._handles.clear()

    def _forget(self) -> None:
        """No later from_torch() returns this group."""
        if self._key is not None and self._cache.get(self._key) is self:
            del self._cache[self._key]
        self._key = None

    def _drop(self) -> None:
        """Close every op and the communicator; the handles stay. Local."""
        # The process goes on: without this, stale L2 lines of the freed windows can later be
        # written over whatever reuses their memory (MORI-CCO-GUIDE.md §9). 0 turns it off.
        os.environ.setdefault("MORI_FLUSH_L2_ON_UNCACHED_FREE", "1")
        if any(h.op is not None for h in self._handles):
            import torch

            torch.cuda.synchronize()  # the ops free memory their last calls address
        for h in reversed(self._handles):
            _close(h)
        comm, self._comm = self._comm, None
        if comm is not None:
            comm.destroy()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the group is closed")

    def __enter__(self) -> Group:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        ops = ", ".join(h.name for h in self._handles)
        return f"<Group rank={self.rank}/{self.world_size} ops=[{ops}]>"


def _close(handle: Handle) -> None:
    op, handle.op = handle.op, None
    if op is not None:
        op.close()
