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

"""Single-host CCO SDMA collectives: graph-capturable inbox ops and an eager one-hop gather."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .collectives import CcoSdmaAllGather, CcoSdmaInbox, CcoSdmaReduceScatter
from .layout import (
    API_VERSION,
    MAX_SHARD_BYTES,
    MAX_WORLD,
    ONEHOP_CTRL_BYTES,
    RS_DTYPES,
    check_ops,
    per_rank_vmm,
)
from .onehop import CcoSdmaOneHopAllGather

logger = logging.getLogger(__name__)

__all__ = [
    "API_VERSION",
    "MAX_WORLD",
    "MAX_SHARD_BYTES",
    "ONEHOP_CTRL_BYTES",
    "RS_DTYPES",
    "CcoSdmaInbox",
    "CcoSdmaReduceScatter",
    "CcoSdmaAllGather",
    "CcoSdmaOneHopAllGather",
    "CcoSdmaCollectives",
    "create_collectives",
    "per_rank_vmm",
]


@dataclass
class CcoSdmaCollectives:
    """The collectives created on one communicator; an unavailable one is ``None``.

    ``rs`` and ``ag`` share ``inbox``, and so one stream, epoch, and credit timeline.
    """

    rs: CcoSdmaReduceScatter | None = None
    ag: CcoSdmaAllGather | None = None
    ag_1hop: CcoSdmaOneHopAllGather | None = None
    inbox: CcoSdmaInbox | None = None

    def close(self):
        """Free every member, never the communicator. Call after all ranks drain."""
        # Raises, before freeing anything, if a one-hop view is still borrowed.
        if (
            self.ag_1hop is not None
            and self.ag_1hop._pending
            and not self.ag_1hop._failed
        ):
            raise RuntimeError("unreleased one-hop CCO SDMA gather")
        first_error = None
        for name in ("ag_1hop", "rs", "ag", "inbox"):
            member = getattr(self, name)
            if member is not None:
                setattr(self, name, None)
                try:
                    member.close()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error


def create_collectives(
    comm,
    *,
    max_shard_bytes,
    stream,
    agree,
    ops=("rs", "ag", "ag_1hop"),
    sdma_queue_count=2,
    record_streams=False,
) -> CcoSdmaCollectives:
    """Collectively create ``ops`` on ``comm``, all enqueueing on ``stream``.

    Call outside capture with the same arguments on every rank, after reserving
    ``per_rank_vmm(max_shard_bytes, comm.nranks, ops)`` for them. ``agree`` is
    the CPU vote described by ``CcoSdmaInbox``; it is required here because it
    is what makes a setup failure, and so each ``None``, identical on all ranks.
    A member that fails setup has released what it allocated.
    """
    ops = check_ops(ops)
    if not callable(agree):
        raise TypeError("create_collectives needs a collective agree(local_ok) vote")
    if type(record_streams) is not bool:
        raise TypeError("record_streams must be a bool")
    result = CcoSdmaCollectives()
    if "rs" in ops or "ag" in ops:
        try:
            result.inbox = CcoSdmaInbox(
                comm,
                max_shard_bytes,
                sdma_queue_count=sdma_queue_count,
                agree=agree,
                stream=stream,
            )

            def make_inbox_ops():
                shared = dict(inbox=result.inbox, record_streams=record_streams)
                rs = CcoSdmaReduceScatter(comm, **shared) if "rs" in ops else None
                ag = CcoSdmaAllGather(comm, **shared) if "ag" in ops else None
                return rs, ag

            result.rs, result.ag = CcoSdmaInbox._step(make_inbox_ops, agree)
        except Exception as exc:
            try:
                result.close()
            except Exception:
                logger.exception("Failed to close CCO SDMA inbox collectives")
            logger.warning("CCO SDMA inbox collectives unavailable: %s", exc)
    if "ag_1hop" in ops:
        try:
            result.ag_1hop = CcoSdmaOneHopAllGather(
                comm,
                max_shard_bytes,
                stream=stream,
                sdma_queue_count=sdma_queue_count,
                agree=agree,
                record_streams=record_streams,
            )
        except Exception as exc:
            logger.warning("One-hop CCO SDMA all-gather unavailable: %s", exc)
    return result
