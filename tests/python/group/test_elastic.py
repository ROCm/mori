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
"""ElasticGroup and Coordinator over threads: a fake communicator whose op waits for every
member as an EP op does, and gives up on a limit or an abort. No GPU."""

import itertools
import random
import threading
import time
from types import SimpleNamespace

import pytest

from mori.group import Coordinator, ElasticGroup, Evicted, whole_columns

DEAD_AFTER, BEAT, LIMIT = 0.5, 0.05, 1.0


class Fabric:
    """What the members of one communicator share."""

    def __init__(self):
        self.lock, self.comms = threading.Lock(), {}

    def words(self, key):
        with self.lock:
            return self.comms.setdefault(key, {})


class Comm:
    def __init__(self, fabric, group):
        self.rank, self.nranks = group.rank, group.world_size
        group._exchange("create")
        self.words = fabric.words((group.view.gen, group.view.epoch))
        self.fault, self.aborted, self.limit, self.dead = None, False, None, False
        self.skipped = frozenset()

    def skip_ranks(self, ranks):
        assert self.rank not in ranks
        self.skipped = frozenset(ranks)

    def set_wait_timeout(self, seconds):
        self.limit = seconds

    def abort(self):
        assert not self.dead, "abort() on a destroyed communicator"
        self.aborted = True

    def clear_fault(self):
        self.fault, self.aborted = None, False

    def destroy(self):
        self.dead = True

    def wait(self, ready, peer):
        start = time.monotonic()
        while not ready():
            if self.fault or self.aborted or self.dead:
                self.fault = self.fault or ("aborted", peer)
                return False
            if self.limit and time.monotonic() - start > self.limit:
                self.fault = ("timeout", peer)
                return False
            time.sleep(0.0005)
        return True


class Op:
    """Every member's value of a call, by rank. A rank that gave up sends nothing more."""

    reset_clears_faults = can_skip_ranks = True

    def __init__(self, comm, name):
        self.comm, self.name, self.calls, self.round = comm, name, 0, 0

    def __call__(self, value):
        c = self.comm
        self.calls += 1
        key = (self.name, self.round, self.calls)
        if c.fault is None:
            c.words[key, c.rank] = value
        got = []
        for r in range(c.nranks):
            if r in c.skipped:
                continue
            if not c.wait(lambda: (key, r) in c.words, r):
                return None
            got.append(c.words[key, r])
        return got

    def reset(self, barrier):
        self.calls, self.round = 0, self.round + 1
        barrier()

    def close(self):
        pass


class Killed(BaseException):
    pass


class Job:
    """Seats as threads. A thread that raises Killed stops beating at once, as a killed
    process does. A row of a seat's log is (step, counts, seats that took part, generation).
    """

    def __init__(self, seats, *, skip_lost=False, store=None, **coordinator):
        import torch.distributed as dist

        self.group_args = {"wait_timeout": LIMIT, "beat": BEAT, "skip_lost": skip_lost}

        self.store, self.fabric = store or dist.HashStore(), Fabric()
        self.threads, self.logs = [], []
        self.coordinator = Coordinator(
            self.store, seats, **{"dead_after": DEAD_AFTER, **coordinator}
        ).start()

    def spawn(self, seat, last, *, before=None, factory=Op, body=None):
        """Run steps up to ``last`` on a seat. ``before(group, step)`` runs before each."""
        log = SimpleNamespace(seat=seat, rows=[], error=None, step=0)
        self.logs.append(log)

        def run():
            group = ElasticGroup(self.store, seat, **self.group_args)
            group._make_comm = lambda: Comm(self.fabric, group)
            for name in ("a", "b"):
                group.build(name, lambda c, name=name: factory(c, name))
            try:
                (body or run_steps)(group, log, last, before)
                group.close()
            except Killed:
                group._stop.set()
            except Exception as e:
                log.error = e
                group.close()

        t = threading.Thread(target=run, daemon=True)
        self.threads.append(t)
        t.start()
        return log

    def finish(self, timeout=60):
        end = time.monotonic() + timeout
        for t in self.threads:
            t.join(max(0, end - time.monotonic()))
        stuck = [log.seat for t, log in zip(self.threads, self.logs) if t.is_alive()]
        self.coordinator.stop()
        assert not stuck, f"seats {stuck} hang"
        for log in self.logs:
            if log.error is not None:
                raise log.error


def run_steps(group, log, last, before=None):
    def hand_over(g):  # a new member goes on at the step of the others
        log.step = max(g.exchange(log.step))

    group.join(hand_over)
    while last is None or log.step < last:
        if before is not None:
            before(group, log.step)
        got = [h.op((log.step, group.seat)) for h in group._handles * 3]
        gen, seats = group.view.gen, group.view.seats
        counts = group.settle()
        log.rows.append((log.step, counts, seats, gen))
        if counts:
            assert got == [[(log.step, s) for s in seats]] * len(got)
            log.step += 1
        if group.changed:
            group.join(hand_over)


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)


def counted(log):
    return [r[0] for r in log.rows if r[1]]


def void(log):
    return [r[0] for r in log.rows if not r[1]]


def kill(seat, step):
    """The first process on ``seat`` is killed before ``step``."""

    def before(group, now):
        if (group.seat, group._process, now) == (seat, 1, step):
            raise Killed

    return before


def wait_for(ready, timeout=20):
    end = time.monotonic() + timeout
    while not ready():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.002)


def test_every_step_counts_without_faults():
    job = Job(4)
    logs = [job.spawn(s, 20) for s in range(4)]
    job.finish()
    for log in logs:
        assert log.rows == [(i, True, (0, 1, 2, 3), 1) for i in range(20)]


@pytest.mark.parametrize("victim", [0, 2])
def test_a_lost_member_costs_one_step(victim):
    job = Job(4)
    logs = [job.spawn(s, 10, before=kill(victim, 5)) for s in range(4)]
    job.finish()
    rest = tuple(s for s in range(4) if s != victim)
    for log in logs:
        if log.seat != victim:
            assert void(log) == [5]
            assert counted(log) == list(range(10))
            assert {r[2:] for r in log.rows if r[1] and r[0] >= 5} == {(rest, 2)}


def test_a_late_member_stays_and_the_step_runs_again():
    slept = []

    def before(group, step):
        if group.seat == 1 and step == 3 and not slept:
            slept.append(1)
            time.sleep(2 * LIMIT)

    job = Job(4)
    logs = [job.spawn(s, 6, before=before) for s in range(4)]
    job.finish()
    for log in logs:
        assert void(log) == [3]
        assert counted(log) == list(range(6))
        assert {r[3] for r in log.rows} == {1}  # nothing was built again


def test_ops_that_cannot_be_reset_are_built_again():
    class Queued(Op):
        reset_clears_faults = can_skip_ranks = False

        def reset(self, barrier):
            raise AssertionError("reset() on an op that has to be built again")

    slept = []

    def before(group, step):
        if group.seat == 1 and step == 3 and not slept:
            slept.append(1)
            time.sleep(2 * LIMIT)

    job = Job(3)
    logs = [job.spawn(s, 6, before=before, factory=Queued) for s in range(3)]
    job.finish()
    for log in logs:
        assert void(log) == [3]
        assert counted(log) == list(range(6))
        assert [r[3] for r in log.rows if r[1]] == [1, 1, 1, 2, 2, 2]


def test_a_new_process_joins_without_a_step_run_twice():
    job = Job(4)
    logs = [job.spawn(s, 400, before=kill(3, 4)) for s in range(4)]
    wait_for(lambda: logs[0].step > 20)
    new = job.spawn(3, 400)
    job.finish()
    for log in logs[:3]:
        assert void(log) == [4]  # the loss
        assert counted(log) == list(range(400))
    first = new.rows[0][0]
    assert first > 20 and new.rows == [
        (i, True, (0, 1, 2, 3), 3) for i in range(first, 400)
    ]
    for log in logs[:3]:
        assert log.rows[-len(new.rows) :] == new.rows


class ClosedAtAStepsEnd:
    """A store on which the coordinator's next closing of a step counter, once ``armed``, lands
    exactly when a step has become complete on it: the member whose count completed the step
    has its answer, the others read the counter only after it is closed."""

    def __init__(self, members, patience=20.0):
        import torch.distributed as dist

        self._store, self._members, self._patience = dist.HashStore(), members, patience
        self._turn = threading.Condition()
        self.armed = self._closing = self._complete = False
        self.closed_at = None  # the counter when it was closed

    def __getattr__(self, name):
        return getattr(self._store, name)

    def add(self, key, amount):
        if not key.startswith("steps/"):
            return self._store.add(key, amount)
        coordinator = threading.current_thread().name == "mori-coord"
        with self._turn:
            if coordinator and amount < 0 and self.armed:
                self._closing = True
                self._turn.wait_for(lambda: self._complete, timeout=self._patience)
                count = self._store.add(key, amount)
                self.closed_at = count - amount
                self.armed = self._closing = self._complete = False
                self._turn.notify_all()
                return count
            if not coordinator and amount == 0:
                self._turn.wait_for(lambda: not self._complete)
            count = self._store.add(key, amount)
            if self._closing and amount == 1 and count % self._members == 0:
                self._complete = True
                self._turn.notify_all()
            return count


def test_a_join_decided_at_the_end_of_a_step():
    """The members that find the counter closed run the next step too, as the one that saw the
    step complete does: no one waits for the other until a limit ends the wait."""
    store = ClosedAtAStepsEnd(members=3)
    job = Job(4, store=store)
    logs = [job.spawn(s, 400, before=kill(3, 4)) for s in range(4)]
    wait_for(lambda: logs[0].step > 20)
    store.armed = True
    new = job.spawn(3, 400)
    job.finish()
    assert store.closed_at is not None and store.closed_at % 3 == 0
    for log in logs[:3]:
        assert void(log) == [4]  # the loss
        assert counted(log) == list(range(400))
    first = new.rows[0][0]
    assert new.rows == [(i, True, (0, 1, 2, 3), 3) for i in range(first, 400)]
    for log in logs[:3]:
        assert log.rows[-len(new.rows) :] == new.rows


def test_a_loss_is_skipped_on_the_same_ops():
    """With skip_lost the ops stay, one loss after the other, until a new process joins."""
    seen = []

    def before(group, step):
        for seat, at in ((1, 4), (3, 8)):
            kill(seat, at)(group, step)
        if group.seat == 0:
            ops = [id(h.op) for h in group._handles]
            seen.append((group.view.gen, group.rank, group.skipped, ops))

    job = Job(4, skip_lost=True)
    logs = [job.spawn(s, 400, before=before) for s in range(4)]
    wait_for(lambda: logs[0].step > 20)
    new = job.spawn(3, 400)
    job.finish()
    for log in (logs[0], logs[2]):
        assert void(log) == [4, 8]
        assert counted(log) == list(range(400))
        assert [k for k, _ in itertools.groupby(r[2:] for r in log.rows if r[1])] == [
            ((0, 1, 2, 3), 1),
            ((0, 2, 3), 1),
            ((0, 2), 1),
            ((0, 2, 3), 2),
        ]
    states = [k for k, _ in itertools.groupby(seen, key=lambda x: x[:3])]
    assert states == [(1, 0, ()), (1, 0, (1,)), (1, 0, (1, 3)), (2, 0, ())]
    assert len({tuple(x[3]) for x in seen if x[0] == 1}) == 1
    assert logs[0].rows[-len(new.rows) :] == new.rows


def test_a_loss_while_ops_are_built_again():
    """Seat 2 is lost in a step, and seat 3 in the factory of the next generation."""
    built = []

    def factory(comm, name):
        if name == "b" and (comm.nranks, comm.rank) == (3, 2):
            built.append(1)
            raise Killed
        return Op(comm, name)

    job = Job(4)
    logs = [job.spawn(s, 5, before=kill(2, 2), factory=factory) for s in range(4)]
    job.finish()
    assert built == [1]
    for log in logs[:2]:
        assert counted(log) == list(range(5))
        assert log.rows[-1][2] == (0, 1)


def test_a_factory_that_fails_is_tried_again_by_all():
    failed = []

    def factory(comm, name):
        if name == "b" and comm.rank == 1 and not failed:
            failed.append(1)
            raise ValueError("no memory")
        return Op(comm, name)

    job = Job(3)
    logs = [job.spawn(s, 3, factory=factory) for s in range(3)]
    job.finish()
    for log in logs:
        assert log.rows == [(i, True, (0, 1, 2), 2) for i in range(3)]


def test_a_factory_that_keeps_failing_raises():
    def factory(comm, name):
        raise ValueError("no memory")

    job = Job(2)
    logs = [job.spawn(s, 3, factory=factory) for s in range(2)]
    with pytest.raises((ValueError, RuntimeError), match="no memory"):
        job.finish()
    assert all(log.error is not None for log in logs)


def test_a_seat_left_out_waits_and_comes_back():
    """Two nodes of two GPUs: with seat 1 lost, seat 3 is alive but out until 1 is back."""
    job = Job(4, keep=whole_columns(2))
    logs = [job.spawn(s, 400, before=kill(1, 3)) for s in range(4)]
    wait_for(lambda: logs[0].step > 20)
    assert logs[0].rows[-1][2] == (0, 2) and logs[3].step == 3
    new = job.spawn(1, 400)
    job.finish()
    everyone = (0, 1, 2, 3)
    assert {r[2] for r in logs[0].rows} == {everyone, (0, 2)}
    assert void(logs[0]) == [3]
    assert counted(logs[0]) == counted(logs[2]) == list(range(400))
    for log in (logs[0], logs[2], logs[3]):
        assert log.rows[-len(new.rows) :] == new.rows


def test_whole_columns():
    keep = whole_columns(8)
    everyone = list(range(16))
    assert keep(everyone) == everyone
    assert keep([s for s in everyone if s != 11]) == [s for s in everyone if s % 8 != 3]
    assert keep(list(range(8))) == list(range(8))  # a node lost
    # One GPU left on the second node: the first node alone is more.
    assert keep([*range(8), 9]) == list(range(8))
    assert keep([]) == []


def test_a_replaced_process_is_evicted():
    job = Job(2)
    wake = threading.Event()

    def hang(group, log, last, before):
        run_steps(group, log, 1)
        group._stop.set()  # a process that hangs: no beat, no step
        wake.wait()
        with pytest.raises(Evicted):
            run_steps(group, log, last)

    first = job.spawn(0, 400)
    old = job.spawn(1, 400, body=hang)
    wait_for(lambda: first.step > 20)
    new = job.spawn(1, 400)
    wait_for(lambda: new.step > 0)
    wake.set()
    job.finish()
    assert old.step == 1
    assert counted(first) == list(range(400))


def test_the_founders_start_and_the_other_seats_join_later():
    job = Job(4, founders=2)
    logs = [job.spawn(s, 400) for s in range(2)]
    wait_for(lambda: logs[0].step > 20)
    assert logs[0].rows[-1][2] == (0, 1)
    new = [job.spawn(s, 400) for s in (2, 3)]
    job.finish()
    for log in logs:
        assert void(log) == [] and counted(log) == list(range(400))
        assert log.rows[-1][2] == (0, 1, 2, 3)
    for log in new:
        assert logs[0].rows[-len(log.rows) :] == log.rows
    with pytest.raises(ValueError, match="founders"):
        Coordinator(job.store, 4, founders=5)


@pytest.mark.parametrize("skip_lost", [False, True])
def test_a_seat_that_is_left_out_is_free_though_its_process_lives(skip_lost):
    """Seat 0 asks to go on without seat 2. Its process beats on, but only a new one gets back
    in, and then the old one is evicted. The ops are built again even with skip_lost: a live
    process may still write into the windows of the others."""
    alive = set()

    def before(group, step):
        if group.seat == 0:
            alive.add(tuple(sorted(group.alive())))
            if step == 5 and group._process == 1 and len(group.view.seats) == 3:
                group.leave_out([2])

    def left_out(group, log, last, before):
        with pytest.raises(Evicted):
            run_steps(group, log, last, before)

    job = Job(3, skip_lost=skip_lost)
    logs = [job.spawn(s, 400, before=before) for s in range(2)]
    old = job.spawn(2, 400, body=left_out)
    wait_for(lambda: logs[0].step > 20 and logs[0].rows[-1][2] == (0, 1))
    assert logs[0].rows[-1][3] == 2
    assert (0, 1) in alive
    new = job.spawn(2, 400)
    job.finish()
    for log in logs:
        assert void(log) == [old.step] and old.step >= 5  # the step in flight
        assert counted(log) == list(range(400))
        assert log.rows[-len(new.rows) :] == new.rows
    assert new.rows[-1][2] == (0, 1, 2)


def test_an_op_built_after_the_first_join():
    """All members build it together between two steps, and again in every generation."""
    built = []

    def factory(comm):
        built.append((comm.nranks, comm.rank))
        return Op(comm, "c")

    def body(group, log, last, before):
        run_steps(group, log, 3)
        group.build("c", factory)
        run_steps(group, log, last, before)

    job = Job(3)
    logs = [job.spawn(s, 10, before=kill(2, 6), body=body) for s in range(3)]
    job.finish()
    for log in logs[:2]:
        assert void(log) == [6]
        assert counted(log) == list(range(10))
    assert sorted(built) == [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)]


def test_an_op_built_after_the_first_join_may_compile_in_its_first_call():
    """The limit on the waits is off for that step, and back on for the next."""
    limits, slow = [], []

    class Compiles(Op):
        def __call__(self, value):
            if self.comm.rank == 1 and not slow:
                slow.append(1)
                time.sleep(2 * LIMIT)
            return super().__call__(value)

    def before(group, step):
        if group.seat == 0:
            limits.append(group._comm.limit)

    def body(group, log, last, before):
        run_steps(group, log, 3, before)
        group.build("c", lambda c: Compiles(c, "c"))
        run_steps(group, log, last, before)

    job = Job(3)
    logs = [job.spawn(s, 6, before=before, body=body) for s in range(3)]
    job.finish()
    for log in logs:
        assert void(log) == []
    assert limits == [None, LIMIT, LIMIT, None, LIMIT, LIMIT]


def test_close_ends_a_settle_of_another_thread():
    """Seat 1 never finishes its step, so seat 0 waits in settle() until it is closed."""
    go = threading.Event()

    def body(group, log, last, before):
        group.join()
        if group.seat == 1:
            go.wait(20)
            return
        threading.Timer(0.3, group.close).start()
        with pytest.raises(RuntimeError, match="closed while it waited"):
            group.settle()
        go.set()

    job = Job(2)
    for seat in range(2):
        job.spawn(seat, 1, body=body)
    job.finish(timeout=20)
    assert go.is_set()


def test_join_waits_no_longer_than_its_timeout():
    import torch.distributed as dist

    store = dist.HashStore()
    group = ElasticGroup(store, 0, beat=BEAT)
    with pytest.raises(TimeoutError):
        group.join(timeout=0.1)  # no coordinator, so no view
    coordinator = Coordinator(store, 1, dead_after=DEAD_AFTER).start()
    assert group.join(timeout=20).seats == (0,)
    group.close()
    coordinator.stop()


def test_with_skip_lost_every_op_is_registered_before_the_first_join():
    import torch.distributed as dist

    store = dist.HashStore()
    coordinator = Coordinator(store, 1, dead_after=DEAD_AFTER).start()
    group = ElasticGroup(store, 0, beat=BEAT, skip_lost=True)
    group.join(timeout=20)
    with pytest.raises(RuntimeError, match="skip_lost"):
        group.build("a", Op)
    group.close()
    coordinator.stop()


def test_misuse_raises():
    import torch.distributed as dist

    store = dist.HashStore()
    group = ElasticGroup(store, 0, beat=BEAT)
    group.build("a", Op)
    with pytest.raises(ValueError, match="already"):
        group.build("a", Op)
    with pytest.raises(RuntimeError, match="join"):
        group.settle()
    group.close()
    group.close()
    with pytest.raises(RuntimeError, match="closed"):
        group.join()


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("skip_lost", [False, True])
def test_random_losses_delays_and_joins(seed, skip_lost):
    """Whatever happens, all members agree on every step, and every step counts once."""
    rng, seats, last = random.Random(seed), 4, 1500
    chance = [random.Random(100 * seed + s) for s in range(seats)]
    stop = threading.Event()

    def before(group, step):
        r = chance[group.seat].random()
        if stop.is_set() or step > last - 200:
            return
        if r < 0.003:
            raise Killed
        if r < 0.004:
            time.sleep(1.5 * LIMIT)
        elif r < 0.05:
            time.sleep(r / 10)

    job = Job(seats, skip_lost=skip_lost)
    now = [job.spawn(s, last, before=before) for s in range(seats)]
    end = time.monotonic() + 100
    while any(t.is_alive() for t in job.threads) and time.monotonic() < end:
        for s in range(seats):
            t = job.threads[job.logs.index(now[s])]
            behind = max(log.step for log in now) < last - 200
            if not t.is_alive() and behind and rng.random() < 0.05:
                now[s] = job.spawn(s, last, before=before)
        time.sleep(0.02)
    stop.set()
    job.finish()
    took_part = {}
    for log in job.logs:
        assert len(set(counted(log))) == len(counted(log))
        for step, counts, members, gen in log.rows:
            if counts:
                assert took_part.setdefault(step, (members, gen)) == (members, gen)
    assert sorted(took_part) == list(range(last))
    assert len(job.logs) > seats, "no process was ever replaced"
