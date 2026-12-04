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

"""Host layout of the symmetric ping-pong inbox (see ops/cco_sdma/inbox.hpp)."""

import torch

API_VERSION = 1
MAX_WORLD = 8
MAX_SHARD_BYTES = 0x3FFFFFE0
RS_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
STATE_BYTES = 256
PACK_BYTES = 16
ONEHOP_CTRL_BYTES = 4096  # onehop.hpp: one page holds OneHopState
OPS = ("rs", "ag", "ag_1hop")


def window_bytes(world_size: int, capacity: int) -> int:
    """Bytes for control state and two slots, each with one shard per rank."""
    if type(world_size) is not int or not 2 <= world_size <= MAX_WORLD:
        raise ValueError(f"world_size must be between 2 and {MAX_WORLD}")
    if (
        type(capacity) is not int
        or not 0 < capacity <= MAX_SHARD_BYTES
        or capacity % PACK_BYTES
    ):
        raise ValueError(
            "max_shard_bytes must be positive, 16-byte aligned, and fit one SDMA packet"
        )
    return STATE_BYTES + 2 * world_size * capacity


def check_ops(ops) -> tuple:
    """Validate a selection of collectives; every rank must pass the same one."""
    if isinstance(ops, str):
        raise ValueError(f"ops must be a sequence drawn from {OPS}")
    ops = tuple(ops)
    if not ops or len(set(ops)) != len(ops) or not set(ops) <= set(OPS):
        raise ValueError(f"ops must be a nonempty, distinct selection of {OPS}")
    return ops


def onehop_data_bytes(world_size: int, capacity: int) -> int:
    """Bytes for the one-hop data window: two dense slots of one shard per rank."""
    return window_bytes(world_size, capacity) - STATE_BYTES


def inbox_per_rank_vmm(max_shard_bytes: int, world_size: int) -> int:
    """VMM reservation for just the shared inbox."""
    return per_rank_vmm(max_shard_bytes, world_size, ("rs",))


def per_rank_vmm(max_shard_bytes: int, world_size: int, ops=OPS) -> int:
    """VMM reservation for ``ops``; add space for other communicator users.

    ``rs`` and ``ag`` share one inbox. ``ag_1hop`` adds its control and data windows.
    """
    ops = check_ops(ops)
    need = 0
    if "rs" in ops or "ag" in ops:
        need += window_bytes(world_size, max_shard_bytes)
    if "ag_1hop" in ops:
        need += ONEHOP_CTRL_BYTES + onehop_data_bytes(world_size, max_shard_bytes)
    # Allow for CCO overhead and align to the flat-VA rank stride.
    need += 64 << 20
    stride = 4 << 30
    return -(-need // stride) * stride
