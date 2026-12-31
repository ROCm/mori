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
"""Tuning profiles: "peak" is the tuned tables, "capped" keeps every grid within 64 blocks."""

import pytest
import torch

from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig
from mori.ops.dispatch_combine_v2 import dispatch_combine_op as op
from mori.ops.dispatch_combine_v2 import hip_tuning_configs as tc

DTYPES = ("bf16", "fp8", "fp4")
QUANTS = ("none", *tc._COMBINE_PUSH_TABLE)


@pytest.fixture
def gfx1250(monkeypatch):
    monkeypatch.delenv("MORI_EP_TUNING_PROFILE", raising=False)
    monkeypatch.setattr(tc, "_device_key", lambda: "gfx1250")
    monkeypatch.setattr(tc._gpu, "asic_revision", lambda: 1)
    monkeypatch.setattr(tc._gpu, "cu_count", lambda: 0)  # 0: no CU clamp


def shapes():
    found = set()
    for table in (
        tc._DISPATCH_TABLE,
        tc._COMBINE_TABLE,
        *tc._COMBINE_PUSH_TABLE.values(),
    ):
        for dev in ("gfx1250", "gfx1250-strict"):
            found |= set(table.get(dev, {}))

    # A row for many shapes is read through a shape no table lists.
    def hidden(h):
        return h[-1] // 256 * 256 if isinstance(h, range) else h or 6144

    return sorted({(w, hidden(h), k or 5, epr) for (w, h, k, epr) in found}, key=str)


def every_lookup(**kw):
    for world, hidden, topk, epr in shapes():
        for dtype in DTYPES:
            for quant in QUANTS:
                key = (world, hidden, topk, epr, dtype, quant)
                args = dict(dtype=dtype, experts_per_rank=epr, quant_type=quant)
                yield key, tc.lookup(world, hidden, topk, **args, **kw)


def widest(t):
    blocks = [t["dispatch_block_num"], t["combine_block_num"]]
    return max(blocks + [max(b[1], b[3]) for b in t["schedule"] or ()])


@pytest.mark.parametrize("rev", [1, 0])
def test_capped_keeps_every_grid_within_64_blocks(gfx1250, monkeypatch, rev):
    monkeypatch.setattr(tc._gpu, "asic_revision", lambda: rev)
    for key, t in every_lookup(profile="capped"):
        assert widest(t) <= tc._CAPPED_BLOCKS, key


def test_ll128_and_bf16_push_rows_fit_capped():
    for per_dev in tc._LL128_TABLE.values():
        for per_shape in per_dev.values():
            for plans in per_shape.values():
                for plan in plans.values():
                    assert plan["dispatch"][0] <= tc._CAPPED_BLOCKS
                    assert plan["combine"][0] <= tc._CAPPED_BLOCKS
    for per_shape in tc._BF16_PUSH_TABLE.values():
        for rows in per_shape.values():
            assert all(row[1] <= tc._CAPPED_BLOCKS for row in rows)


def test_peak_is_the_default(gfx1250):
    peak = dict(every_lookup(profile="peak"))
    assert dict(every_lookup()) == peak


def test_capped_reuses_peak_rows_that_fit(gfx1250):
    peak = dict(every_lookup(profile="peak"))
    for key, t in every_lookup(profile="capped"):
        if widest(peak[key]) <= tc._CAPPED_BLOCKS:
            assert t == peak[key], key


def test_capped_runs_the_general_rows_for_a_wide_row(gfx1250, monkeypatch, caplog):
    tc._warn_no_capped_rows.cache_clear()
    own = (4, 7168, 6, None)
    monkeypatch.setitem(
        tc._DISPATCH_TABLE["gfx1250"], own, {None: ((512, 64, 8), (None, 256, 16))}
    )
    monkeypatch.setitem(
        tc._COMBINE_TABLE["gfx1250"], own, ((512, 64, 8), (None, 192, 8))
    )
    for dtype in DTYPES:
        assert widest(tc.lookup(4, 7168, 6, dtype=dtype)) == 256
        # Topk 7 has no row of its own.
        general = tc.lookup(4, 7168, 7, dtype=dtype, profile="capped")
        assert tc.lookup(4, 7168, 6, dtype=dtype, profile="capped") == general
    assert "no capped" not in caplog.text


@pytest.mark.parametrize("cus, wide", [(0, True), (256, True), (96, False)])
@pytest.mark.parametrize("world", [4, 8])
def test_peak_has_wide_general_rows_on_a_whole_card(
    gfx1250, monkeypatch, world, cus, wide
):
    monkeypatch.setattr(tc._gpu, "cu_count", lambda: cus)
    for hidden in (1024, 3584, 7168, 8192):
        for dtype in DTYPES:
            for quant in QUANTS:
                t = tc.lookup(world, hidden, 7, dtype=dtype, quant_type=quant)
                _, disp, _, comb, _ = tc.pick_bucket(t["schedule"], 4096)
                # EP8 keeps bf16 on 64 blocks, both ways.
                wide_disp = wide and (world, dtype) != (8, "bf16")
                wide_comb = wide and (world, quant) != (8, "none")
                assert (disp > tc._CAPPED_BLOCKS) is wide_disp, (hidden, dtype, quant)
                assert (comb > tc._CAPPED_BLOCKS) is wide_comb, (hidden, dtype, quant)


def test_capped_without_rows_keeps_the_buckets_that_fit_and_warns(gfx1250, caplog):
    tc._warn_no_capped_rows.cache_clear()
    peak = tc.lookup(16, 7168, 6, dtype="fp4", profile="peak")
    capped = tc.lookup(16, 7168, 6, dtype="fp4", profile="capped")

    def dispatch_at(t, ct):
        return tc.pick_bucket(t["schedule"], ct)[1:3]

    assert dispatch_at(peak, 512) == dispatch_at(capped, 512) == (64, 16)
    assert dispatch_at(peak, 8192)[0] > tc._CAPPED_BLOCKS
    assert dispatch_at(capped, 8192) == (64, 16)
    assert "no capped dispatch rows for EP16 hidden 7168 topk 6" in caplog.text


def test_capped_keeps_a_fitting_bucket_after_a_wide_one(gfx1250, monkeypatch):
    shape = (4, 4096, 8, None)
    peak = ((512, 64, 8), (4096, 256, 8), (8192, 64, 16), (None, 192, 32))
    monkeypatch.setitem(tc._DISPATCH_TABLE, "gfx1250", {shape: {None: peak}})
    t = tc.lookup(4, 4096, 8, profile="capped")
    # The combine brings bucket edges of its own, so read the dispatch at token counts.
    for tok, want in ((1, 8), (512, 8), (513, 16), (8192, 16), (8193, 32)):
        assert tc.pick_bucket(t["schedule"], tok)[1:3] == (64, want), tok


def test_capped_push_buckets_keep_their_warps(gfx1250, monkeypatch):
    kw = dict(dtype="fp4", quant_type="fp4_blockwise")
    shape = (4, 7168, 6, None)
    rows = ((256, 64, 8), (2048, 64, 24), (16384, 128, 24), (None, 64, 16))
    monkeypatch.setitem(
        tc._COMBINE_PUSH_TABLE, "fp4_blockwise_1x32", {"gfx1250": {shape: rows}}
    )
    peak = tc.lookup(4, 7168, 6, profile="peak", **kw)["schedule"]
    capped = tc.lookup(4, 7168, 6, profile="capped", **kw)["schedule"]
    wide = [(row[0], row[4]) for row in peak if row[3] > tc._CAPPED_BLOCKS]
    assert wide
    for ct, warps in wide:
        assert tc.pick_bucket(capped, ct)[3:] == (tc._CAPPED_BLOCKS, warps)


def test_profile_precedence(monkeypatch):
    monkeypatch.delenv("MORI_EP_TUNING_PROFILE", raising=False)
    assert tc.tuning_profile() == "peak"
    assert tc.tuning_profile(default="capped") == "capped"
    monkeypatch.setenv("MORI_EP_TUNING_PROFILE", "capped")
    assert tc.tuning_profile() == "capped"
    assert tc.tuning_profile("peak", default="capped") == "peak"
    for bad in ("Capped", "max"):
        with pytest.raises(ValueError, match="tuning profile"):
            tc.tuning_profile(bad)
    monkeypatch.setenv("MORI_EP_TUNING_PROFILE", "fast")
    with pytest.raises(ValueError, match="tuning profile"):
        tc.tuning_profile()


@pytest.mark.parametrize(
    "key, rev, want",
    [("gfx1250", 1, "capped"), ("gfx1250", 0, "capped"), ("mi355x", None, "peak")],
)
def test_default_profile(monkeypatch, key, rev, want):
    monkeypatch.setattr(tc, "_device_key", lambda: key)
    monkeypatch.setattr(tc._gpu, "asic_revision", lambda: rev)
    assert tc.default_profile() == want


def config(**kwargs):
    values = dict(
        rank=0,
        world_size=4,
        hidden_dim=5120,
        max_num_inp_token_per_rank=8192,
        num_experts_per_rank=96,
        num_experts_per_token=6,
        kernel_backend="hip",
    )
    values.update(kwargs)
    return EpDispatchCombineConfig(**values)


def test_op_is_capped_on_gfx1250_unless_told(gfx1250, monkeypatch):
    capped = tc.lookup(4, 5120, 6, experts_per_rank=96, profile="capped")["schedule"]
    peak = tc.lookup(4, 5120, 6, experts_per_rank=96, profile="peak")["schedule"]
    assert capped != peak
    cfg = config()
    assert (cfg.tuning_profile, cfg.schedule) == ("capped", capped)
    cfg = config(tuning_profile="peak")
    assert (cfg.tuning_profile, cfg.schedule) == ("peak", peak)
    monkeypatch.setenv("MORI_EP_TUNING_PROFILE", "peak")
    assert config().schedule == peak
    assert config(tuning_profile="capped").schedule == capped


def test_asyncll_stays_outside_the_profiles(gfx1250, caplog):
    tc._warn_no_capped_rows.cache_clear()
    cfg = config(
        hidden_dim=7168, num_experts_per_rank=64, num_experts_per_token=8, async_ll=True
    )
    assert cfg.tuning_profile is None
    assert "no capped" not in caplog.text


def test_a_bad_profile_is_refused_even_with_pinned_geometry(gfx1250):
    with pytest.raises(ValueError, match="tuning_profile"):
        config(tuning_profile="lean", dispatch_block_num=64)


@pytest.mark.parametrize(
    "hidden, dtype, want",
    [
        (7168, torch.bfloat16, 16),
        (7168, torch.float32, 8),
        (10240, torch.bfloat16, 8),
        (10240, torch.float32, 4),
    ],
)
def test_gfx125x_dispatch_warps_fit_the_slabs(
    gfx1250, monkeypatch, hidden, dtype, want
):
    # The bound is the row's slab, not the dtype (ROCm/mori#951): bf16 hits it too.
    monkeypatch.setattr(op, "_gfx125x", lambda: True)
    assert op._dispatch_warp_cap(hidden * dtype.itemsize) == want
    # The single-shot default, and a tuned row: neither goes past the bound.
    assert config(
        hidden_dim=hidden, data_type=dtype, dispatch_block_num=64
    ).warp_num_per_block == min(16, want)
    cfg = config(hidden_dim=hidden, data_type=dtype)
    assert cfg.warp_num_per_block <= want
    assert all(bucket[2] <= want for bucket in cfg.schedule or ())


def test_gfx125x_dispatch_warps_pinned_by_the_caller_are_left_alone(
    gfx1250, monkeypatch
):
    monkeypatch.setattr(op, "_gfx125x", lambda: True)
    cfg = config(
        hidden_dim=10240,
        data_type=torch.float32,
        dispatch_block_num=64,
        warp_num_per_block=16,
    )
    assert cfg.warp_num_per_block == 16
