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
"""The layout of include/mori/metrics/call_record.hpp for the FlyDSL kernels, and the records of
an op as numpy columns."""
import numpy as np

SEQ, START, OP, CALLS, TICKS, MIRROR, RING, MASK, RECW, GAP, OPEN, BEGAN, OVER = (
    0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14)  # fmt: skip
HEADER_WORDS = 15
HANDLES, END_SLOTS, REC_COUNTS = 128, 128, 8
BACK = 64
EARLY = 1000


def row(n):
    return (2 * n + 63) // 64 * 64


def total_at(op, n):
    return 64 + (1 + op) * row(n)


def waited_at(op, n):
    return 64 + 3 * row(n) + op * n


def open_at(handle, n):
    return 64 + (4 + handle) * row(n)


def end_at(op, n):
    return open_at(HANDLES, n) + op * END_SLOTS


def seen_at(op, n):  # in 4-byte words
    return 2 * end_at(2, n) + op * row(n)


def columns(raw, n, topk, samples, ticks_per_second):
    """``raw``: EpTrafficStats.records(), a row a call. Times in us; the arrivals count from the
    start of the call, NaN where the kernel does not note them."""
    raw = raw.astype(np.uint32, copy=False)
    us = 1e6 / ticks_per_second if ticks_per_second > 0 else float("nan")
    start = raw[:, 4].astype(np.uint64) | (raw[:, 5].astype(np.uint64) << np.uint64(32))
    end = raw[:, 6].astype(np.uint64) | (raw[:, 7].astype(np.uint64) << np.uint64(32))
    took = (end - start).astype(np.int64)
    c, a = REC_COUNTS, REC_COUNTS + 2 * n
    # A block may see a signal a moment before the one that reports the call has started.
    at = (raw[:, a : a + n + 1] - raw[:, 4:5]).astype(np.int32).astype(np.float64)
    at = np.maximum(at, 0)
    at[raw[:, a : a + n + 1] == 0] = np.nan
    out = {
        "seq": raw[:, 0].astype(np.int64),
        "op": raw[:, 1].astype(np.int64),
        "layer": raw[:, 3].astype(np.int32).astype(np.int64),
        "tokens": raw[:, 2].astype(np.int64),
        "start_us": start * us,
        "us": took * us,
        "sent": raw[:, c : c + n].astype(np.int64),
        "recv": raw[:, c + n : a].astype(np.int64),
        "arrive_us": at[:, :n] * us,
        "ready_us": at[:, n] * us,
    }
    if samples > 0:
        ids = raw[:, a + n + 1 :].copy().view(np.uint16)[:, : samples * topk]
        out["experts"] = ids.reshape(-1, samples, topk).astype(np.int32)
        out["experts"][out["experts"] == 0xFFFF] = -1
        out["experts"][out["op"] != 0] = -1
    return out


def layer_columns(raw, experts, topk, samples, ticks_per_second):
    """The same for an op that runs a whole MoE layer (MegaMoeOp): ``rows``, what each of this
    rank's ``experts`` experts computed, in place of the counts by peer."""
    all_ = columns(raw, (experts + 1) // 2, topk, samples, ticks_per_second)
    out = {k: all_[k] for k in ("seq", "layer", "tokens", "start_us", "us")}
    out["rows"] = np.concatenate([all_["sent"], all_["recv"]], 1)[:, :experts]
    if samples > 0:
        out["experts"] = all_["experts"]
    return out
