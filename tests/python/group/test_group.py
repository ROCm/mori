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
"""``mori.group`` without a GPU: ranks are threads and the communicator is a stand-in."""

import threading

import pytest

from mori.group import Group

WORLD = 4


class Comm:
    def __init__(self, log):
        self.log, self.limits, self.fault = log, [], None

    def set_wait_timeout(self, seconds):
        self.limits.append(seconds)

    def destroy(self):
        self.log.append("comm")


class Op:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def close(self):
        self.log.append(self.name)


class Fabric:
    """An all-gather among threads; a rank that never arrives breaks it after 10 s."""

    def __init__(self, world):
        self.slots = [None] * world
        self.barrier = threading.Barrier(world, timeout=10)

    def exchange(self, rank):
        def run(obj):
            self.slots[rank] = obj
            self.barrier.wait()
            out = list(self.slots)
            self.barrier.wait()
            return out

        return run


def run_ranks(fn, world=WORLD):
    """``fn(group, log)`` on every rank; returns each rank's result or exception."""
    fabric, out = Fabric(world), [None] * world

    def body(rank):
        log = []
        group = Group(rank, world, fabric.exchange(rank))
        made = []
        group._make_comm = lambda: made.append(1) or Comm(log)
        group.made = made
        try:
            out[rank] = fn(group, log)
        except Exception as e:
            out[rank] = e

    threads = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads)
    return out


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)


def test_one_comm_for_all_ops_and_none_before_the_first():
    def body(g, log):
        assert not g.made
        handles = [g.build(n, lambda c, n=n: Op(n, log)) for n in ("a", "b", "c")]
        assert [h.op.name for h in handles] == ["a", "b", "c"]
        return len(g.made)

    assert run_ranks(body) == [1] * WORLD


def test_close_is_newest_first_then_the_comm_and_repeats():
    def body(g, log):
        for n in ("a", "b"):
            g.build(n, lambda c, n=n: Op(n, log))
        g.close()
        g.close()
        with pytest.raises(RuntimeError, match="closed"):
            g.build("c", lambda c: Op("c", log))
        return log

    assert run_ranks(body) == [["b", "a", "comm"]] * WORLD


def test_different_orders_raise_on_every_rank():
    def body(g, log):
        order = ("b", "a") if g.rank == 2 else ("a", "b")
        for n in order:
            g.build(n, lambda c, n=n: Op(n, log))

    for e in run_ranks(body):
        assert isinstance(e, RuntimeError)
        assert "different orders" in str(e) and "rank 2: #0 'b'" in str(e)


def test_a_failure_on_one_rank_raises_on_every_rank_and_leaves_the_group_usable():
    def body(g, log):
        def bad(c):
            if g.rank == 1:
                raise ValueError("no memory")
            return Op("x", log)

        with pytest.raises((ValueError, RuntimeError), match="no memory") as info:
            g.build("x", bad)
        kept = list(log)
        g.build("x", lambda c: Op("x", log))
        return type(info.value).__name__, kept

    out = run_ranks(body)
    assert out[1] == ("ValueError", [])
    assert out[0] == out[2] == out[3] == ("RuntimeError", ["x"])


def test_a_name_is_used_once():
    def body(g, log):
        g.build("a", lambda c: Op("a", log))
        with pytest.raises(ValueError, match="already"):
            g.build("a", lambda c: Op("a", log))

    assert run_ranks(body) == [None] * WORLD


def test_reset_keeps_the_limit_on_a_new_communicator():
    """These ops cannot be reset, so the group is built again, on a new communicator."""

    def body(g, log):
        g.build("a", lambda c: Op("a", log))
        plain = list(g.comm.limits)
        g.set_wait_timeout(7)
        old = g.comm
        g.reset()
        after_reset = list(g.comm.limits)
        g.rebuild(g.rank, WORLD, g._exchange)
        return g.comm is not old, plain, after_reset, list(g.comm.limits)

    # None first: NIC errors are faults there too. Other members mean new kernels, so no limit.
    assert run_ranks(body) == [(True, [], [None, 7], [None])] * WORLD


def test_abort_creates_no_communicator():
    def body(g, log):
        g.abort()
        return g.made

    assert run_ranks(body) == [[]] * WORLD
