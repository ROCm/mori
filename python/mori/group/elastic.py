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
"""A group whose members can leave and join while it runs.

Every process has a seat, a number that outlives the process: a restarted one takes the same
seat. One :class:`Coordinator` decides which seats are in the group; all talk through a
``torch.distributed`` store. A decision is a :class:`View`. Between two steps every member of
an :class:`ElasticGroup` moves to the newest view, for which it builds its ops again.
"""

from __future__ import annotations

import json
import logging
import pickle
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .group import Group, Handle

logger = logging.getLogger(__name__)

_CLOSED = 1 << 40  # taken from a step counter to stop it from completing further steps


@dataclass(frozen=True)
class View:
    """One decision of the coordinator."""

    epoch: int  # counts decisions
    gen: int  # counts those that need new ops
    members: tuple[
        tuple[int, int], ...
    ]  # (seat, which process on it), by seat = by rank
    done: int = 0  # how many steps of the epoch before count on every member
    abort: bool = True  # whether the step in flight then was given up

    @property
    def seats(self) -> tuple[int, ...]:
        return tuple(seat for seat, _ in self.members)

    def dumps(self) -> str:
        return json.dumps([self.epoch, self.gen, self.members, self.done, self.abort])

    @classmethod
    def loads(cls, data) -> View:
        epoch, gen, members, done, abort = json.loads(data)
        return cls(epoch, gen, tuple(map(tuple, members)), done, abort)


def whole_columns(per_node: int) -> Callable[[Sequence[int]], list[int]]:
    """``keep`` rule for ops across nodes, with seats numbered node by node.

    cco needs as many ranks on each node, and EP v2 relays through the GPU at the same position
    of the other node. So a lost GPU takes that position out on every node, unless leaving out
    its whole node keeps more seats.
    """

    def keep(alive: Sequence[int]) -> list[int]:
        nodes: dict[int, set[int]] = {}
        for seat in alive:
            nodes.setdefault(seat // per_node, set()).add(seat % per_node)
        best: list[int] = []
        fullest_first = sorted(nodes, key=lambda n: (-len(nodes[n]), n))
        for count in range(1, len(fullest_first) + 1):
            used = fullest_first[:count]
            columns = set.intersection(*(nodes[n] for n in used))
            if count * len(columns) >= len(best):
                best = sorted(n * per_node + c for n in used for c in columns)
        return best

    return keep


class Coordinator:
    """Decides the members of the groups on ``store``. Exactly one process runs one.

    It waits for the first ``founders`` seats once (default: all ``seats``), then keeps the
    group to the seats that are alive:

    - A member whose process has not beaten for ``dead_after`` seconds is lost. The others give
      up the step in flight and run it again without the lost one.
    - A member that reports a fault while all are alive (one was only late) makes all of them
      run that step again.
    - A process that takes a free seat joins after the next whole step; no step is run twice.

    A loss that the group's ops can skip (:class:`ElasticGroup`, ``skip_lost``) keeps the
    generation; every other change of members starts a new one, and so does a member that goes
    though its process still beats: that one can still write into the others' memory.

    ``keep`` maps the live seats to those that form the group (default: all of them; across
    nodes: :func:`whole_columns`). A live seat it leaves out waits until it fits again.

    A process that a member asked to be left out (:meth:`ElasticGroup.leave_out`) counts as
    lost from then on, though it lives: the seat is free for a new one.

    ``alive`` on the store is what it sees: ``[[seat, process], ...]`` of the processes that
    beat and were not left out, members or not (:meth:`ElasticGroup.alive`).

    It does not restart anything, and does not end a process that is stuck but still beating:
    that is the launcher's or the framework's watchdog's part. If the coordinator's process or
    the store is lost, the job is.
    """

    def __init__(
        self,
        store,
        seats: int,
        *,
        dead_after: float = 10.0,
        keep: Callable[[Sequence[int]], Sequence[int]] | None = None,
        founders: int | None = None,
    ):
        self._store, self._seats, self._dead_after = store, seats, dead_after
        self._founders = seats if founders is None else founders
        if not 0 < self._founders <= seats:
            raise ValueError(f"founders={founders} not in (0, {seats}]")
        self._keep_rule = keep or (lambda alive: alive)
        self._scan_every = min(0.2, dead_after / 10)
        self._beats: dict[tuple[int, int], tuple[int, float]] = (
            {}
        )  # count, when it moved
        self._out: dict[tuple[int, int], bool] = {}  # asked to be left out
        self._outs = -1  # how many such requests the flags above are from
        self._scanned = 0.0
        self._alive: dict[int, int] = {}
        self._told: dict[int, int] | None = None  # what ``alive`` on the store says
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="mori-coord"
        )

    def start(self) -> Coordinator:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    # ── who is alive ──

    def _scan(self) -> dict[int, int]:
        """seat -> process, for every seat whose newest process beats and was not left out. Only
        the counts are compared, against this process's clock."""
        now = time.monotonic()
        if now - self._scanned < self._scan_every:
            return self._alive
        outs = self._store.add("outs", 0)
        again, self._outs = outs != self._outs, outs
        alive = {}
        for seat in range(self._seats):
            process = self._store.add(f"process/{seat}", 0)
            if process == 0:
                continue
            count = self._store.add(f"beat/{seat}/{process}", 0)
            old = self._beats.get((seat, process))
            if old is None or old[0] != count:
                old = self._beats[seat, process] = (count, now)
            if again or (seat, process) not in self._out:
                left_out = self._store.add(f"out/{seat}/{process}", 0) > 0
                self._out[seat, process] = left_out
            if count > 0 and now - old[1] < self._dead_after:
                if not self._out[seat, process]:
                    alive[seat] = process
        if alive != self._told:
            self._store.set("alive", json.dumps(sorted(alive.items())))
            self._told = alive
        self._scanned, self._alive = now, alive
        return alive

    def _lost(self, view: View) -> list[int]:
        alive = self._scan()
        return [seat for seat, process in view.members if alive.get(seat) != process]

    def _chosen(self) -> tuple[tuple[int, int], ...]:
        alive = self._scan()
        return tuple(
            (seat, alive[seat]) for seat in sorted(self._keep_rule(sorted(alive)))
        )

    def _beating(self, member: tuple[int, int]) -> bool:
        """Whether this process beats, in the group or not."""
        count, moved = self._beats.get(member, (0, 0.0))
        return count > 0 and time.monotonic() - moved < self._dead_after

    # ── decisions ──

    def _run(self) -> None:
        try:
            view = None
            while not self._stop.wait(0.01):
                if view is None:
                    if all(seat in self._scan() for seat in range(self._founders)):
                        view = self._publish(View(0, 0, ()), 0, abort=False)
                elif self._lost(view) or self._store.add(f"fault/{view.epoch}", 0):
                    view = self._after_fault(view)
                elif self._chosen() != view.members:
                    view = self._after_step(view)
        except Exception:
            logger.exception("the coordinator stopped: the group can no longer change")

    def _after_fault(self, view: View) -> View | None:
        """The step in flight does not count, unless every member finished it already."""
        # A fault can come before the silence of a dead member is long enough: go on once each
        # member has either beaten again or is lost.
        self._scanned = 0.0
        self._scan()
        before = {m: self._beats.get(m, (0,))[0] for m in view.members}
        while not self._stop.is_set():
            lost = self._lost(view)
            if all(
                m[0] in lost or self._beats[m][0] != before[m] for m in view.members
            ):
                break
            time.sleep(0.01)
        return self._publish(view, self._close(view), abort=True)

    def _after_step(self, view: View) -> View | None:
        """The step that is running or comes next counts; the new view starts after it."""
        n = len(view.members)
        after = (self._close(view) + 1) * n
        while not self._stop.wait(0.002):
            if self._lost(view) or self._store.add(f"fault/{view.epoch}", 0):
                return self._after_fault(view)
            if self._store.add(f"steps/{view.epoch}", 0) + _CLOSED >= after:
                return self._publish(view, after // n, abort=False)
        return view

    def _close(self, view: View) -> int:
        """Let no further step of the epoch complete, and return how many have."""
        key = f"steps/{view.epoch}"
        count = self._store.add(key, 0)
        if count >= 0:
            count = self._store.add(key, -_CLOSED)
            # For the members that find the counter closed: a step that was complete by then
            # counts, and the members that saw it complete have gone on to the next one.
            complete = (count + _CLOSED) // len(view.members)
            self._store.set(f"closed/{view.epoch}", str(complete))
        return (count + _CLOSED if count < 0 else count) // len(view.members)

    def _publish(self, old: View, done: int, *, abort: bool) -> View:
        members = self._chosen()
        while not members and not self._stop.wait(0.05):
            members = self._chosen()
        rebuild = self._store.add(f"rebuild/{old.epoch}", 0) > 0
        if members != old.members:
            gone = set(old.members) - set(members)
            rebuild |= (
                not set(members) < set(old.members)
                or any(self._beating(m) for m in gone)
                or self._store.add(f"can-skip/{old.gen}", 0) == 0
            )
        gen = old.gen + rebuild
        view = View(old.epoch + 1, gen, members, done, abort)
        logger.info("%s (was seats %s)", view, old.seats)
        self._store.set(f"view/{view.epoch}", view.dumps())
        self._store.set("newest", str(view.epoch))
        return view


class Evicted(RuntimeError):
    """A newer process has taken this one's seat."""


class _ViewChanged(Exception):
    """The view being entered is already out of date."""


class ElasticGroup(Group):
    """A :class:`Group` over the seats that are alive.

    ::

        if seat == 0:
            Coordinator(store, seats=8).start()
        group = ElasticGroup(store, seat)
        ep = group.build("ep", make_ep)       # make_ep(comm); join() calls it
        group.join(hand_over)                 # the first time: waits for all seats
        while step < last:
            run(step, ep.op)
            if group.settle():                # it counts, on every member
                step += 1
            if group.changed:                 # members left or joined, or a fault to clear
                group.join(hand_over)

    Every member calls :meth:`settle` after every step and gets the same answer, so all of them
    run the same step next. A new process on a free seat runs the same code.

    ``hand_over(group)`` runs on every member each time the ops have been built. It is where a
    framework gives a new member what it needs to go on, such as the step or the weights: the
    ops work, and ``group.exchange(obj)`` returns every member's ``obj``.

    ``wait_timeout`` limits each wait inside the kernels (Group.set_wait_timeout), from the
    second step of a generation on: the first may compile. When a member is lost the waits end
    sooner, as soon as the coordinator has noticed it.

    ``skip_lost``: after a loss go on with the same ops without the lost ranks, if every op can
    (Group.skip). The others keep their rank and recorded graphs stay valid, but the caller has
    to route around :attr:`skipped`, and ``hand_over`` does not run. A process that takes the
    seat again starts a new generation.

    A member can leave without dying: :meth:`leave_out`.
    """

    from_torch = None  # the members come from the store

    def __init__(
        self,
        store,
        seat: int,
        *,
        wait_timeout: float | None = 10.0,
        beat: float = 1.0,
        skip_lost: bool = False,
        per_rank_vmm: int = 0,
    ):
        super().__init__(0, 1, self._swap, per_rank_vmm=per_rank_vmm)
        self._heeds_faults = True  # from the first step on, which has no limit yet
        self.seat, self.view = seat, None
        self._store, self._wait_timeout, self._skip_lost = (
            store,
            wait_timeout,
            skip_lost,
        )
        self._process = store.add(f"process/{seat}", 1)
        self._step = self._swaps = 0
        self._limited = False  # the kernels' waits of this generation have their limit
        self._whole = False  # every op is built, for this view's generation
        self._born: tuple = ()  # the members it was built for, by rank
        self._ahead: View | None = None  # the view settle() found, which join() enters
        self._lock = (
            threading.Lock()
        )  # abort() against entering a view or losing the comm
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._watch, args=(beat,), daemon=True, name="mori-group"
        )
        self._thread.start()

    # ── the caller's side ──

    def build(self, name: str, factory: Callable[[Any], Any]) -> Handle:
        """Register an op: every new generation calls ``factory(comm)``. Every seat registers
        the same names in the same order.

        Before the first :meth:`join` nothing is built yet. After it the op is built at once,
        by all members together as in :meth:`Group.build`, between two steps; a process that
        joins later registers it before its first ``join()``. Not with ``skip_lost``: there
        every op is registered before the first ``join()``.
        """
        self._check_open()
        if any(h.name == name for h in self._handles):
            raise ValueError(f"the group already has an op named {name!r}")
        handle = Handle(name, factory)
        if self.view is None:
            self._handles.append(handle)
            return handle
        if self._skip_lost:
            raise RuntimeError(
                "with skip_lost, register every op before the first join()"
            )
        if not self._whole or self._ahead is not None:
            raise RuntimeError("join() before building an op")
        try:
            self._build(handle)
        except _ViewChanged:
            raise RuntimeError(
                f"the members changed while {name!r} was built: settle(), join(), "
                "then build it again"
            ) from None
        if self._comm is not None:
            self.set_wait_timeout(None)  # the op's first call may compile
        self._limited = False
        return handle

    def join(
        self,
        hand_over: Callable[[ElasticGroup], None] | None = None,
        *,
        timeout: float | None = None,
    ) -> View:
        """Be a member of the newest view: wait until it has this seat, then build the ops for
        its members, or only clear a fault if they are the same. Collective.

        A member that :func:`whole_columns` or another ``keep`` rule leaves out waits here, for
        ``timeout`` seconds at most (default: no limit); then it raises TimeoutError and is
        still no member, and ``join()`` may be called again.
        """
        self._check_open()
        end = None if timeout is None else time.monotonic() + timeout
        view, self._ahead = self._ahead, None
        if view is None:
            if self._whole:
                return self.view
            view = self._newest(end)
        while not self._enter(view, hand_over):
            view = self._next(self.view, end)
        return self.view

    def settle(self) -> bool:
        """End a step: finish what is queued, and agree on whether it counts.

        True: it is complete and right on every member. False: it is void on every member; run
        it again after :meth:`join`.
        """
        self._check_open()
        if not self._whole or self._ahead is not None:
            raise RuntimeError("join() before the next step")
        self._synchronize()
        self._step += 1
        step, view, fault = self._step, self.view, self.fault
        if fault is None and self._all_finished(step):
            if not self._limited and self._comm is not None:
                self.set_wait_timeout(self._wait_timeout)
                self._limited = True
            return True
        if fault is not None:
            logger.warning("seat %d, step %d of %s: %s", self.seat, step, view, fault)
            if not self.reset_keeps_ops:
                self._store.add(f"rebuild/{view.epoch}", 1)
            self._store.add(f"fault/{view.epoch}", 1)
        self._ahead = self._next(view)
        return step <= self._ahead.done

    @property
    def skipped(self) -> tuple[int, ...]:
        """The ranks of this generation that are gone. Without ``skip_lost`` always empty."""
        here = set(self.view.members)
        return tuple(r for r, member in enumerate(self._born) if member not in here)

    @property
    def changed(self) -> bool:
        """Whether :meth:`join` has to run before the next step. The same on every member."""
        return self._ahead is not None

    def exchange(self, obj: Any) -> list[Any]:
        """Every member's ``obj``, in rank order. For ``hand_over``: elsewhere a member that is
        lost meanwhile makes it raise."""
        return self._swap(obj)

    def leave_out(self, seats: Iterable[int]) -> None:
        """Ask the coordinator to go on without the processes that are on ``seats`` now, this
        one's own included. They stay alive but are lost to the group at once: a step in flight
        does not count, as after a death. A new process can take such a seat; the old one comes
        back only as a new ElasticGroup. Any member may ask, and asking twice does no harm.
        """
        asked = False
        for seat in seats:
            process = self._store.add(f"process/{seat}", 0)
            if process:
                self._store.add(f"out/{seat}/{process}", 1)
                asked = True
        if asked:
            self._store.add("outs", 1)

    def alive(self) -> dict[int, int]:
        """seat -> process of everyone the coordinator sees alive now, members or not: a
        process that took a free seat shows here before a view has it."""
        if not self._store.check(["alive"]):
            return {}
        return dict(json.loads(self._store.get("alive")))

    def abort(self) -> None:
        with self._lock:
            if self._comm is not None:
                self._comm.abort()

    def close(self) -> None:
        """Leave the group, close the ops and the communicator. The others go on without."""
        if self._closed:
            return
        self._stop.set()
        self._thread.join()
        self._synchronize()  # once it is lost, the others may go on in the same windows
        self._store.add(self._beat_key, -_CLOSED)  # lost at once, not after dead_after
        super().close()

    # ── entering a view ──

    def _enter(self, view: View, hand_over) -> bool:
        """Move to ``view``, or to a later one if that replaces it meanwhile. False: not in it."""
        failures = 0
        while True:
            holder = dict(view.members).get(self.seat)
            with self._lock:
                same = self._whole and view.gen == self.view.gen
                self.view, self._step, self._swaps = view, 0, 0
            if holder != self._process:
                self._whole = False
                self._drop()
                if holder is not None and holder > self._process:
                    raise Evicted(f"a newer process holds seat {self.seat}")
                return False
            try:
                if same and self.can_skip:
                    self.skip(self.skipped, self._swap)
                elif same:
                    self.reset()
                else:
                    self._whole, self._born = False, view.members
                    self._limited = False
                    rank = view.seats.index(self.seat)
                    self.rebuild(rank, len(view.members), self._swap)
                    if hand_over is not None:
                        hand_over(self)
                    self._whole = True
                    if self._skip_lost and self.can_skip:
                        self._store.add(f"can-skip/{view.gen}", 1)
                return True
            except _ViewChanged:
                pass
            except Exception:
                failures += 1
                if failures == 3:
                    raise
                logger.exception("seat %d could not enter %s", self.seat, view)
                self._store.add(f"rebuild/{view.epoch}", 1)
                self._store.add(f"fault/{view.epoch}", 1)
            view = self._next(view)

    def _swap(self, obj: Any) -> list[Any]:
        """The ``obj`` of every member of the view, in rank order, over the store."""
        self._swaps += 1
        key = f"swap/{self.view.epoch}/{self._swaps}/"
        self._store.set(key + str(self.rank), pickle.dumps(obj))
        out, gone = [], set(self.skipped)
        for rank in range(len(self._born)):
            if rank in gone:
                continue
            while not self._store.check([key + str(rank)]):
                if self._store.check([f"view/{self.view.epoch + 1}"]):
                    raise _ViewChanged
                self._pause(0.001, None, "an exchange")
            out.append(pickle.loads(self._store.get(key + str(rank))))
        if self._swaps > 1:  # every member is past the one before
            before = f"swap/{self.view.epoch}/{self._swaps - 1}/"
            self._store.delete_key(before + str(self.rank))
        return out

    def _drop(self) -> None:
        with (
            self._lock
        ):  # abort() must not reach a communicator that is being destroyed
            comm, self._comm = self._comm, None
        try:
            super()._drop()
        finally:
            if comm is not None:
                comm.destroy()

    # ── the store ──

    @property
    def _beat_key(self) -> str:
        return f"beat/{self.seat}/{self._process}"

    def _all_finished(self, step: int) -> bool:
        """Count this member's step in. False: the coordinator closed the epoch before all did.

        Every member gets the same answer, whether it reads the counter before it is closed or
        after: a step that became complete at the moment of the closing is complete for all,
        and all of them run the next one.
        """
        epoch, wanted = self.view.epoch, step * len(self.view.members)
        key = f"steps/{epoch}"
        count, start = self._store.add(key, 1), time.monotonic()
        while 0 <= count < wanted:
            if time.monotonic() - start > 0.005:
                self._pause(0.001, None, "the end of a step")
            count = self._store.add(key, 0)
        if count >= 0:
            return True
        while not self._store.check([f"closed/{epoch}"]):
            self._pause(0.001, None, "the end of a step")
        return step <= int(self._store.get(f"closed/{epoch}"))

    def _pause(self, seconds: float, end: float | None, what: str) -> None:
        """Between two looks at the store: past ``end``, or closed by another thread?"""
        if self._stop.is_set():
            raise RuntimeError(f"seat {self.seat}: closed while it waited for {what}")
        if end is not None and time.monotonic() > end:
            raise TimeoutError(f"seat {self.seat}: waited in vain for {what}")
        time.sleep(seconds)

    def _newest(self, end: float | None = None) -> View:
        while not self._store.check(["newest"]):
            self._pause(0.01, end, "the group's first view")
        return View.loads(self._store.get(f"view/{int(self._store.get('newest'))}"))

    def _next(self, view: View, end: float | None = None) -> View:
        key = f"view/{view.epoch + 1}"
        while not self._store.check([key]):
            self._pause(0.002, end, f"a view after {view}")
        return View.loads(self._store.get(key))

    def _watch(self, beat: float) -> None:
        """Beat, and end this rank's waits when the coordinator has given up the step."""
        beaten = 0.0
        try:
            while not self._stop.wait(beat / 10):
                now = time.monotonic()
                if now - beaten >= beat:
                    self._store.add(self._beat_key, 1)
                    beaten = now
                view = self.view
                if view is None or not self._store.check([f"view/{view.epoch + 1}"]):
                    continue
                if self._next(view).abort:
                    with self._lock:
                        if self.view is view and self._comm is not None:
                            self._comm.abort()
        except Exception as e:  # the store is gone, as when its host has exited
            if not self._stop.is_set():
                logger.warning(
                    "seat %d stopped beating and counts as lost: %r", self.seat, e
                )
