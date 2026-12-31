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
"""A gfx1250 shape no tuning table lists runs its world size's row, not the default."""

import types

import pytest
import torch

from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig
from mori.ops.dispatch_combine_v2 import hip_tuning_configs as tc

QUANTS = ("none", "fp4_blockwise_1x32", "fp8_blockwise_1x32")
# (hidden, topk) of no table row.
UNLISTED = [
    (1536, 5),
    (2048, 6),
    (2560, 9),
    (3072, 3),
    (3584, 7),
    (4096, 4),
    (5120, 7),
    (6144, 8),
    (7168, 5),
    (8192, 16),
]


def tables():
    yield tc._DISPATCH_TABLE
    yield tc._COMBINE_TABLE
    yield from tc._COMBINE_PUSH_TABLE.values()
    yield tc._BF16_PUSH_TABLE
    yield from tc._LL128_TABLE.values()


@pytest.fixture(params=[0, 96], ids=["card", "half_card"])
def gfx1250(monkeypatch, request):
    monkeypatch.delenv("MORI_EP_TUNING_PROFILE", raising=False)
    monkeypatch.setattr(tc, "_device_key", lambda: "gfx1250")
    monkeypatch.setattr(tc._gpu, "asic_revision", lambda: 1)
    monkeypatch.setattr(tc._gpu, "cu_count", lambda: request.param)


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.delenv("MORI_EP_TUNING_PROFILE", raising=False)
    monkeypatch.setattr(tc, "_device_key", lambda: "gfx1250")
    monkeypatch.setattr(tc._gpu, "asic_revision", lambda: 0)
    monkeypatch.setattr(tc._gpu, "cu_count", lambda: 0)


def test_the_shapes_here_are_in_no_table():
    listed = {
        key[1:3]
        for table in tables()
        for dev in ("gfx1250", "gfx1250/96cu")
        for key in table.get(dev, {})
    }
    assert not listed & set(UNLISTED)


@pytest.mark.parametrize("hidden, topk", UNLISTED)
@pytest.mark.parametrize("quant", QUANTS)
@pytest.mark.parametrize("world", [4, 8, 16])
def test_an_unlisted_shape_has_a_schedule(gfx1250, world, quant, hidden, topk):
    for dtype in ("bf16", "fp8", "fp4"):
        kw = dict(dtype=dtype, quant_type=quant)
        for profile in tc.PROFILES:
            rows = tc.lookup(world, hidden, topk, profile=profile, **kw)["schedule"]
            assert rows and rows[-1][0] is None
        assert all(max(row[1], row[3]) <= tc._CAPPED_BLOCKS for row in rows)


@pytest.mark.parametrize("quant", (*QUANTS, "fp4_blockwise_1x128"))
@pytest.mark.parametrize("world", [4, 8])
def test_the_grid_reads_no_topk(gfx1250, world, quant):
    # A row for one topk leaves the ones next to it behind: a whole card has none.
    if world == 8 and tc.split_card():
        pytest.skip("a 96 CU part has EP8 rows of its own")
    for hidden in range(1024, 8193, 256):
        for dtype in ("bf16", "fp8", "fp4"):
            for profile in tc.PROFILES:
                kw = dict(dtype=dtype, quant_type=quant, profile=profile)
                want = tc.lookup(world, hidden, 1, **kw)
                for topk in range(2, 17):
                    for epr in (None, 32, 64, 96):
                        got = tc.lookup(world, hidden, topk, experts_per_rank=epr, **kw)
                        assert got == want, (hidden, topk, epr, dtype, profile)


@pytest.mark.parametrize("hidden, topk", UNLISTED)
@pytest.mark.parametrize("world", [4, 8, 16])
def test_an_unlisted_shape_has_ll128_and_bf16_push(gfx1250, world, hidden, topk):
    assert tc.bf16_push(world, hidden, topk)
    for quant, dtype in (
        ("none", "bf16"),
        ("none", "fp8"),
        ("fp4_blockwise_1x32", "bf16"),
        ("fp4_blockwise_1x32", "fp4"),
        ("fp8_blockwise_1x32", "fp8"),
    ):
        if quant.startswith("fp8") and world == 16 and topk > 8:
            continue  # test_no_ll128_where_the_ring_does_not_hold_a_token
        plan = tc.ll128(world, hidden, topk, dtype, 4096, quant_type=quant)
        assert 1 <= plan["max_tok"] <= 256
        assert max(plan["dispatch"][0], plan["combine"][0]) <= tc._CAPPED_BLOCKS


@pytest.mark.parametrize("hidden, topk", UNLISTED)
@pytest.mark.parametrize("world", [4, 8])
def test_the_ll128_limit_leaves_room_for_the_tdm_send(gfx1250, world, hidden, topk):
    # kTdmSend in ep_intranode_1250x.hpp is off for a plan of 64 tokens or fewer.
    for dtype in ("bf16", "fp8"):
        assert tc.ll128(world, hidden, topk, dtype, 4096)["max_tok"] > 64


def test_a_listed_shape_keeps_its_own_row(gfx1250):
    for table in tables():
        for dev in tc._device_keys():
            for key, rows in table.get(dev, {}).items():
                if key[2] is None or dev != tc._device_keys()[0]:
                    continue
                assert tc._first_bucket(table, tc._device_keys(), *key) == rows


@pytest.mark.parametrize(
    "hidden, topk, dtype, quant",
    [
        (4096, 17, "bf16", "none"),  # the send lists hold 16 destinations
        (512, 8, "bf16", "none"),  # shorter than the rows of every shape serve
        (9216, 8, "bf16", "none"),  # longer
        (2056, 8, "fp8", "none"),  # rows are sent in 16-byte pieces
        (3000, 8, "fp4", "fp4_blockwise_1x32"),  # a lane quantizes 8 elements
    ],
)
def test_no_ll128_where_its_kernels_do_not_build(gfx1250, hidden, topk, dtype, quant):
    assert tc.ll128(8, hidden, topk, dtype, 64, quant_type=quant) is None


def test_no_ll128_where_the_ring_does_not_hold_a_token(gfx1250):
    fp8 = "fp8_blockwise_1x32"
    assert tc.ll128(8, 7168, 16, "fp8", 64, quant_type=fp8)
    assert tc.ll128(16, 7168, 8, "fp8", 64, quant_type=fp8)
    assert tc.ll128(16, 7168, 12, "fp8", 64, quant_type=fp8) is None


def test_no_bf16_push_off_whole_vectors(gfx1250):
    # A lane moves and sums whole 16-byte vectors: 256 elements a wavefront.
    assert tc.bf16_push(8, 2880, 8) is None


@pytest.mark.parametrize("quant", ["fp4_blockwise_1x32", "fp8_blockwise_1x32"])
def test_a_hidden_size_s_row_comes_before_every_shape_s(gfx1250, quant):
    # 16 warps do not hold a row this long at four ranks.
    kw = dict(dtype="bf16", quant_type=quant, profile="capped")
    rows = tc.lookup(4, 8192, 8, **kw)["schedule"]
    assert 16 not in {row[4] for row in rows}


# The fastest warp count measured on 64 blocks at EP4, topk 8.
@pytest.mark.parametrize(
    "hidden, tokens, warps",
    [
        (1536, 200, 8),
        (1536, 8192, 16),
        (2048, 1500, 16),
        (2560, 2048, 16),
        (3072, 3000, 24),
        (4096, 1300, 16),
        (4096, 1500, 24),
        (5120, 500, 16),
        (5120, 1500, 24),
        (6144, 900, 24),
        (7168, 384, 16),
        (7168, 1000, 24),
        (8192, 384, 8),
        (8192, 768, 24),
    ],
)
@pytest.mark.parametrize("quant", ["fp4_blockwise_1x32", "fp8_blockwise_1x32"])
def test_the_push_combine_s_warps_follow_the_row_length(
    gfx1250, quant, hidden, tokens, warps
):
    kw = dict(dtype="bf16", quant_type=quant, profile="capped")
    rows = tc.lookup(4, hidden, 8, **kw)["schedule"]
    assert tc.pick_bucket(rows, tokens)[4] == warps


def test_a_range_of_hidden_sizes_serves_every_one_in_it(gfx1250):
    for hidden in range(1024, 8193, 256):
        push = tc._COMBINE_PUSH_TABLE["fp4_blockwise_1x32"]
        for table in push, tc._DISPATCH_TABLE, tc._COMBINE_TABLE:
            assert tc._any_shape(table, ["gfx1250"], 4, hidden) is not None
    own, span, every = ((4, h, None, None) for h in (2048, range(1024, 4097), None))
    table = {"gfx1250": {every: 3, span: 2, own: 1}}
    got = [tc._any_shape(table, ["gfx1250"], 4, h) for h in (2048, 4096, 5120)]
    assert got == [1, 2, 3]


@pytest.mark.parametrize(
    "hidden, tokens, warps",
    [
        (2048, 384, 16),
        (2048, 4096, 8),
        (4096, 4096, 16),
        (6144, 1024, 8),
        (7680, 1024, 8),
        (8192, 384, 8),
        (8192, 1024, 16),
        (8192, 1536, 8),
        (8192, 4096, 16),
    ],
)
def test_the_gather_combine_s_warps_follow_the_row_length(
    gfx1250, hidden, tokens, warps
):
    row = tc._any_shape(tc._COMBINE_TABLE, ["gfx1250"], 4, hidden)
    assert next(r[1:] for r in row if r[0] is None or tokens <= r[0]) == (64, warps)


@pytest.mark.parametrize("hidden", [512, 9216, 12288])
def test_a_hidden_size_out_of_range_keeps_the_default(gfx1250, hidden):
    for quant in QUANTS:
        assert tc.lookup(4, hidden, 8, quant_type=quant)["schedule"] is None
    assert tc.bf16_push(4, hidden, 8) is None


@pytest.mark.parametrize("world", [2, 6, 12])
def test_a_world_size_without_a_row_keeps_the_default(gfx1250, world):
    assert tc.lookup(world, 4096, 8)["schedule"] is None
    assert tc.ll128(world, 4096, 8, "bf16", 64) is None
    assert tc.bf16_push(world, 4096, 8) is None


def test_strict_parts_do_not_borrow_the_row(strict):
    assert tc.lookup(4, 4096, 8)["schedule"] is None
    assert tc.ll128(4, 4096, 8, "bf16", 64) is None
    assert tc.bf16_push(4, 4096, 8) is None
    for table in tables():
        assert all(key[2] is not None for key in table.get("gfx1250-strict", {}))


@pytest.mark.parametrize("quant", ["none", "fp4_blockwise_1x32"])
@pytest.mark.parametrize("world", [4, 8, 16])
def test_where_the_dispatch_waits_for_the_peers(gfx1250, world, quant):
    # Whole cards: past the 4 ranks of a tray. Half cards: always. Past 8 ranks only for a combine
    # that can pull.
    hb = pytest.importorskip("mori.ops.dispatch_combine_v2.hip_backend")
    cfg = EpDispatchCombineConfig(
        rank=0,
        world_size=world,
        hidden_dim=7168,
        max_num_inp_token_per_rank=4096,
        num_experts_per_rank=32,
        num_experts_per_token=6,
        data_type=torch.bfloat16,
        quant_type=quant,
    )
    op = types.SimpleNamespace(
        _is1250=True, _card=None, _ll128_geom=None, _scale_i32=lambda cfg: 0
    )
    disp, comb = hb.EpDispatchCombineOpHip._plan_requests(op, cfg)
    waits = (world > 4 or tc.split_card()) and (world <= 8 or quant == "none")
    assert disp.get("wait_peers_out", False) == waits
    assert "wait_peers_out" not in comb
