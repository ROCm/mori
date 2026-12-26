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
"""Host scheduling for a bounded ring of device miss queues.

The planner owns selection, layout and kernel launches. Each workspace
exposes history/tail pairs, their device counts, a table and a release event.
No polling, device reads or synchronization of the host in this class.
"""


class RefillRing:
    def __init__(self, workspaces, main, tail, *, destination, versions, fault):
        if not workspaces or not main or len(main) != len(tail):
            raise ValueError("missing refill workspace or mismatched providers")
        if len({id(w) for w in workspaces}) != len(workspaces):
            raise ValueError("aliased workspace")
        self.work = tuple(workspaces)
        self.main, self.tail = tuple(main), tuple(tail)
        self.destination, self.versions, self.fault = destination, versions, fault
        self.index = 0
        self.pending = {}
        self.broken = False

    def reset(self):
        """Call after the device arena drains, outside graph capture."""
        if self.broken or self.pending or any(w.used for w in self.work):
            raise RuntimeError("undrained or failed refill ring")
        self.index = 0
        for w in self.work:
            w.recorded = False

    def issue(self, layer, size, stream, ready, plan, plan_ready=None):
        if self.broken or layer in self.pending or not 0 <= layer < len(self.main):
            raise RuntimeError("invalid history issue")
        w = self.work[self.index]
        if w.used:
            raise RuntimeError("lookahead exceeds workspace depth")
        self.broken = True
        if ready is not None:
            stream.wait_event(ready)
        if w.recorded:
            stream.wait_event(w.released)
        self.index = (self.index + 1) % len(self.work)
        w.used = True
        plan(w)
        if plan_ready is not None:
            plan_ready(layer, stream)
        ticket = self.main[layer].issue(
            self.destination, w.pairs[0], w.count[:1], self.fault, self.versions
        )
        if ticket is None:
            raise RuntimeError("missing provider ticket")
        self.pending[layer] = w, ticket, size
        self.broken = False

    def finish(self, layer):
        if self.broken or layer not in self.pending:
            raise RuntimeError("missing or failed history issue")
        w, ticket, size = self.pending[layer]
        if ticket is None:
            raise RuntimeError("duplicate finish")
        self.broken = True
        self.main[layer].finish(ticket)
        tail = self.tail[layer]
        ticket = tail.issue(
            self.destination, w.pairs[1], w.count[1:], self.fault, self.versions
        )
        tail.finish(ticket)
        self.pending[layer] = w, None, size
        self.broken = False
        return w.table[:size]

    def release(self, layer, stream):
        if self.broken or layer not in self.pending:
            raise RuntimeError("missing or failed consumer")
        w, ticket, _ = self.pending[layer]
        if ticket is not None:
            raise RuntimeError("release before finish")
        self.broken = True
        w.released.record(stream)
        w.used, w.recorded = False, True
        del self.pending[layer]
        self.broken = False

    def abort(self, synchronize):
        """Terminal cleanup only. The owner must destroy replay graphs first.

        A failed drain retains all tickets. After a successful drain mapped
        tickets require only a host-side finish. SSD tickets are discarded
        without scheduling an acquire or publishing a sealed generation.
        """
        from contextlib import ExitStack

        self.broken = True
        synchronize()
        with ExitStack() as cleanup:
            for provider in (*self.main, *self.tail):
                cleanup.callback(provider.close)
                discard = getattr(provider, "discard_after_drain", None)
                if discard is not None:
                    discard()
                elif provider.pending is not None:
                    provider.finish(provider.pending)
        self.pending.clear()
