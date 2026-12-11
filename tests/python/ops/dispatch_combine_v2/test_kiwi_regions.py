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
"""The kiwi arena: the internode regions plus kiwi's five, sized as the kernel
indexes them (KiwiLayout in ep_kiwi_kernel.hpp). Pure function of the config."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mori.ops.dispatch_combine_v2 import hip_tuning_configs as tuning
from mori.ops.dispatch_combine_v2.internode_regions import (
    KIWI_FLAG_STRIDE,
    internode_regions,
    kiwi_comb_slot_bytes,
    kiwi_regions,
    xfer_bytes_per_token,
)


def _cfg(**over):
    base = dict(
        world_size=16,
        gpu_per_node=8,
        hidden_dim=7168,
        max_num_inp_token_per_rank=128,
        num_experts_per_rank=16,
        num_experts_per_token=8,
        max_token_type_size=2,
        scale_dim=0,
        scale_type_size=0,
        num_qp_per_pe=1,
        max_total_recv_tokens=0,
    )
    base.update(over)
    return SimpleNamespace(**base)


_CASES = {
    "base": _cfg(),
    "scales": _cfg(scale_dim=56, scale_type_size=4),
    "topk16_ep64": _cfg(
        world_size=64, num_experts_per_token=16, num_experts_per_rank=4
    ),
    "one_token": _cfg(max_num_inp_token_per_rank=1),
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_kiwi_extends_the_internode_arena(name):
    cfg = _CASES[name]
    regions = kiwi_regions(cfg)
    base = internode_regions(cfg)
    assert regions[: len(base)] == base
    names = [n for n, _ in regions]
    assert len(names) == len(set(names))
    assert all(size > 0 for _, size in regions)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_kiwi_regions_hold_every_slot_the_kernel_indexes(name):
    cfg = _CASES[name]
    sizes = dict(kiwi_regions(cfg))
    w, m, k = cfg.world_size, cfg.max_num_inp_token_per_rank, cfg.num_experts_per_token
    hidden = cfg.hidden_dim * cfg.max_token_type_size
    scale = cfg.scale_dim * cfg.scale_type_size
    # hidden | indices | weights | scales | srcTokId, padded to 16.
    slot = (hidden + k * 4 + k * 4 + scale + 4 + 15) // 16 * 16
    assert slot == xfer_bytes_per_token(cfg)
    assert sizes["kiwi_send"] == m * slot
    assert sizes["kiwi_recv"] == w * m * slot
    assert sizes["kiwi_comb_recv"] == w * m * kiwi_comb_slot_bytes(cfg)
    assert kiwi_comb_slot_bytes(cfg) >= hidden
    # Dispatch flags, then combine flags, one per row of each.
    assert sizes["kiwi_flags"] == 2 * w * m * KIWI_FLAG_STRIDE
    # (count, epoch) at 16 B, then the barrier and probe words at 8 B, per source.
    assert sizes["kiwi_cells"] == 16 * w + 8 * w + 8 * w
    # The packed output row r < W * M lands in the internode output regions.
    assert sizes["inter_dispatch_out"] >= w * m * hidden
    assert sizes["disp_tok_id_to_src_tok_id"] >= w * m * 4


def test_kiwi_schedule_caps_to_the_usable_cus():
    full = tuning.kiwi_schedule(cu_count=256)
    assert [row.max_tokens for row in full] == [1, 2, 32, 64, None]
    assert [row.dispatch.block_num for row in full] == [12, 20, 32, 64, 256]
    assert all(row.dispatch == row.combine for row in full)
    assert all(row.dispatch.warp_per_block == 16 for row in full)
    capped = tuning.kiwi_schedule(cu_count=32)
    assert [(row.max_tokens, row.dispatch.block_num) for row in capped] == [
        (1, 12),
        (2, 20),
        (None, 32),
    ]
