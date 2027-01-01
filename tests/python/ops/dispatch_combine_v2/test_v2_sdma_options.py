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
"""v2_sdma host checks: imports Torch/native bindings, but uses no GPU."""

import collections
import contextlib
import dataclasses
import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig
from mori.ops.dispatch_combine_v2 import dispatch_combine_op as dcop
from mori.ops.dispatch_combine_v2 import hip_backend
from mori.ops.dispatch_combine_v2.dispatch_combine_op import KernelSet, _backend_for
from mori.ops.dispatch_combine_v2.ep_plans import V2SDMA_PASSES
from mori.ops.dispatch_combine_v2.hip_backend import EpDispatchCombineOpHip
from mori.ops.dispatch_combine_v2.v2_sdma_regions import (
    v2sdma_per_rank_vmm,
    v2sdma_regions,
    v2sdma_staging_layout,
    v2sdma_words,
)

_ENV = {"MORI_ENABLE_SDMA": "1"}
_NEED = "v2_sdma needs"
_STREAM = 0x5EED
# Above any user-space address, so no CPU tensor overlaps the fake arena.
_ARENA_BASE = 1 << 60
# The default receive schedule's grids on 256 CUs (cap 128), world_size 8.
_DEFAULT_BUCKETS = [(8, 8), (16, 16), (32, 32), (64, 64), (None, 128)]
_PAIR = [("combine_send", 0), ("combine_recv", 8)]
_STREAM64 = [("combine_stream", 64)]


def _base(**overrides):
    base = dict(
        rank=0,
        world_size=8,
        hidden_dim=7168,
        max_num_inp_token_per_rank=128,
        num_experts_per_rank=32,
        num_experts_per_token=8,
    )
    return EpDispatchCombineConfig(**{**base, **overrides})


def _cfg(**overrides):
    return _base(**{"v2_sdma": True, **overrides})


def _op(arch="gfx950", mp=256, device=0):
    op = object.__new__(EpDispatchCombineOpHip)
    op._arch = arch
    op._v2sdma = True
    op._multi_processor_count = mp
    op._device_index = device
    return op


def _align(x):
    return -(-x // 256) * 256


_PLAN_TYPES = {}


def _plan_type(name):
    # cb.v2sdma_plan's contract: one Plan class per pass, KeyError otherwise.
    if name not in V2SDMA_PASSES:
        raise KeyError(name)
    if name not in _PLAN_TYPES:

        class Plan:
            pass_name = name

            def __init__(self, **request):
                self.request = request
                self.bound = {}

            def bind(self, **args):
                self.bound.update(args)

        _PLAN_TYPES[name] = Plan
    return _PLAN_TYPES[name]


class _Group:
    """plan_api.make_launch_group stand-in that records its launches."""

    def __init__(self, plans, log):
        self.plans = tuple(plans)
        self.log = log

    @property
    def name(self):
        plan = self.plans[0]
        return plan.pass_name + ("/replay" if plan.bound.get("replayMode") else "")

    @property
    def grid(self):
        return self.plans[0].request["blockNum"]

    def launch(self, stream, **args):
        self.log.append((self.name, self.grid, stream, args))


class _Arena:
    """SymmArena's lookups over (pointer, bytes) spans."""

    handle = 0xA7E4A

    def __init__(self, spans, base=0):
        self.spans = dict(spans)
        self.base = base
        self.zeroes = 0

    def has(self, name):
        return name in self.spans

    def local_ptr(self, name):
        return self.spans[name][0]

    def size(self, name):
        return self.spans[name][1]

    def offset(self, name):
        return self.spans[name][0] - self.base

    def zero(self):
        self.zeroes += 1


def _packed_arena(cfg):
    # Laid out as SymmArena packs it.
    spans, off = {}, 0
    for name, nbytes in v2sdma_regions(cfg):
        off = _align(off)
        spans[name] = (_ARENA_BASE + off, nbytes)
        off += nbytes
    arena = _Arena(spans, _ARENA_BASE)
    arena.total = max(_align(off), 256)
    return arena


def _zeros_at(ptr, shape, dtype):
    return torch.zeros(shape, dtype=dtype)


@contextlib.contextmanager
def _no_gpu():
    with (
        patch.object(hip_backend, "_raw_stream", lambda device: _STREAM),
        patch.object(hip_backend, "from_gpu_ptr", _zeros_at),
        patch.object(dcop, "from_gpu_ptr", _zeros_at),
        patch.object(torch.cuda, "synchronize", lambda *a, **k: None),
    ):
        yield


def _build(env=None, mp=256, arch="gfx950", **overrides):
    """_v2sdma_build_kernels with fake plans and launch groups."""
    from mori.jit.v2 import plan_api

    op = _op(arch=arch, mp=mp)
    op.cfg = _cfg(**overrides)
    op._plans = []
    op._dispatch_specs, op._combine_specs = ("d",), ("c",)
    log = []
    with (
        patch.dict(os.environ, dict(env or {}), clear=True),
        patch.object(hip_backend.cb, "v2sdma_plan", _plan_type),
        patch.object(plan_api, "make_launch_group", lambda p: _Group(p, log)),
    ):
        kernels = op._v2sdma_build_kernels(op.cfg)
    return op, kernels, log


@contextlib.contextmanager
def _dist(peers, seen=None):
    """Fake 8-rank torch.distributed as rank 0; ranks 1-7 send `peers` (None: mine)."""
    import torch.distributed as dist

    def gather(out, mine):
        if seen is not None:
            seen.append(mine)
        out[:] = [mine] + [mine if p is None else p for p in peers]

    with patch.multiple(
        dist,
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda: 8,
        get_rank=lambda: 0,
        all_gather_object=gather,
    ):
        yield


def _ready(env=None, queue_offset=0, **overrides):
    """A built op with its buffers on the CPU, ready for the base's calls."""
    op, kernels, log = _build(env, **overrides)
    op.dev = torch.device("cpu")
    op.arena = _packed_arena(op.cfg)
    op._dev_comm = SimpleNamespace(_dev_comm=SimpleNamespace(host_ptr=0xDC))
    op._sdma_queue_offset = queue_offset
    with _no_gpu():
        op._v2sdma_alloc_buffers(op.cfg)
    op._kernels = kernels
    op._views = {}
    op._seg_stride = 0
    op._ll_last = False
    op._recv_cap = op.cfg.effective_max_recv
    op._pick = lambda n, snapshot=False, max_tokens=None: ("d", "c")
    return op, kernels, log


def _names(log):
    return [(name, grid) for name, grid, _, _ in log]


def _passes(op):
    return dict(collections.Counter(p.pass_name for p in op._plans))


def _buckets(op, key="recv"):
    return [(bound, group.grid) for bound, group in op._v2sdma_recv_buckets[key]]


class V2SdmaConfigTest(unittest.TestCase):
    def test_default_family_is_v2(self):
        cfg = _base()
        self.assertIs(cfg.v2_sdma, False)
        self.assertIs(cfg.v2_sdma_own_queue, False)
        self.assertIsNone(cfg.v2_sdma_queue_count)
        self.assertFalse(hasattr(cfg, "intranode_kernel"))
        for name in ("v2_sdma", "v2_sdma_own_queue"):
            for bad in ("v2_sdma", 1, None):
                with (
                    self.subTest(name=name, bad=bad),
                    self.assertRaisesRegex(ValueError, f"{name} must be True or False"),
                ):
                    _base(**{name: bad})

    def test_refusals_name_the_switch(self):
        for overrides, needle in (
            (dict(async_ll=True), "async_ll=False"),
            (dict(async_ll_own_sdma_queue=True), "async_ll_own_sdma_queue=False"),
            (dict(async_ll_transport="lsa"), "async_ll_transport left at its default"),
            (dict(kernel_backend="flydsl"), "kernel_backend='hip' or unset"),
            (dict(quant_type="fp8_blockwise_1x128"), "quant_type='none'"),
            (dict(combine_mode="scatter"), "combine_mode='gather'"),
            (dict(enable_std_moe=True), "enable_std_moe=False"),
            (dict(low_latency=True), "low_latency unset or False"),
            (dict(world_size=16, gpu_per_node=8), "one node"),
        ):
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(
                    ValueError, re.escape(_NEED) + ".*" + re.escape(needle)
                ),
            ):
                _cfg(**overrides)
        # Every refused switch in one message.
        with self.assertRaises(ValueError) as cm:
            _cfg(async_ll=True, combine_mode="scatter")
        self.assertIn("async_ll=False", str(cm.exception))
        self.assertIn("combine_mode='gather'", str(cm.exception))
        self.assertEqual(_cfg(kernel_backend="hip").kernel_backend, "hip")
        self.assertIs(_cfg(low_latency=False).low_latency, False)

    def test_own_queue_needs_v2_sdma(self):
        self.assertIs(_cfg(v2_sdma_own_queue=True).v2_sdma_own_queue, True)
        self.assertEqual(_cfg(v2_sdma_queue_count=6).v2_sdma_queue_count, 6)
        need = "v2_sdma_own_queue and v2_sdma_queue_count need v2_sdma=True"
        for overrides in (dict(v2_sdma_own_queue=True), dict(v2_sdma_queue_count=2)):
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, re.escape(need)),
            ):
                _base(**overrides)
        for bad in (0, 9, -1, 2.0, "2", True):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, r"v2_sdma_queue_count must be"),
            ):
                _cfg(v2_sdma_queue_count=bad)

    def test_not_an_async_ll_op(self):
        cfg = _cfg()
        self.assertIs(cfg.async_ll, False)
        self.assertEqual(cfg.async_ll_recv_layout, "compact")
        self.assertEqual(
            _cfg(async_ll_recv_layout="auto").async_ll_recv_layout, "compact"
        )
        with self.assertRaisesRegex(ValueError, "needs async_ll=True"):
            _cfg(async_ll_recv_layout="segmented")

    def test_geometry_is_fixed(self):
        for world in (2, 4, 8):
            with self.subTest(world=world):
                cfg = _cfg(world_size=world)
                self.assertEqual(
                    (cfg.dispatch_block_num, cfg.combine_block_num), (world, world)
                )
                self.assertEqual(cfg.warp_num_per_block, 4)
                self.assertEqual(cfg.combine_warp_num_per_block, 16)
                self.assertIsNone(cfg.schedule)
                # A built config's own values are accepted, so replace() works.
                again = dataclasses.replace(cfg, hidden_dim=4096)
                self.assertEqual(again.dispatch_block_num, world)
        # The receive width is the caller's; equal pins are accepted.
        pinned = _cfg(
            dispatch_block_num=8,
            combine_block_num=8,
            warp_num_per_block=4,
            combine_warp_num_per_block=8,
        )
        self.assertEqual((pinned.dispatch_block_num, pinned.combine_block_num), (8, 8))
        self.assertEqual(pinned.combine_warp_num_per_block, 8)
        for overrides, needle in (
            (dict(dispatch_block_num=3), "dispatch_block_num=3 (it runs 8)"),
            (dict(combine_block_num=5), "combine_block_num=5 (it runs 8)"),
            (dict(warp_num_per_block=2), "warp_num_per_block=2 (it runs 4)"),
            (dict(schedule=((None, 8, 4, 8, 16),)), "schedule (it has one geometry)"),
        ):
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(
                    ValueError,
                    re.escape("v2_sdma fixes its launch geometry")
                    + ".*"
                    + re.escape(needle),
                ),
            ):
                _cfg(**overrides)

    def test_backend_is_hip(self):
        cfg, v2 = _cfg(), _base()
        with patch.dict(os.environ, {"MORI_V2_KERNEL_BACKEND": "flydsl"}, clear=True):
            self.assertEqual(_backend_for(cfg), "hip")
            self.assertEqual(_backend_for(_cfg(kernel_backend="hip")), "hip")
            self.assertEqual(_backend_for(v2), "flydsl")


class V2SdmaGateTest(unittest.TestCase):
    def refusals(self, env=None, cfg=None, arch="gfx950"):
        env = dict(_ENV) if env is None else env
        with patch.dict(os.environ, env, clear=True):
            return _op(arch)._v2sdma_unsupported(cfg or _cfg())

    def assert_refused(self, bad, needle):
        self.assertTrue(any(b.startswith(_NEED) and needle in b for b in bad), bad)

    def test_served(self):
        for arch in ("gfx942", "gfx950"):
            self.assertEqual(self.refusals(arch=arch), ())
        for overrides in (
            dict(max_num_inp_token_per_rank=65534),
            dict(max_num_inp_token_per_rank=4096, max_total_recv_tokens=8 * 1024),
            dict(
                dispatch_data_type=torch.float8_e4m3fn,
                combine_data_type=torch.bfloat16,
            ),
            dict(
                dispatch_data_type=torch.float8_e4m3fnuz,
                combine_data_type=torch.bfloat16,
            ),
            dict(data_type=torch.float32),
            dict(scale_dim=56, scale_type_size=4),
            dict(scale_dim=4, scale_type_size=1),
            dict(v2_sdma_own_queue=True),
        ):
            with self.subTest(overrides=overrides):
                self.assertEqual(self.refusals(cfg=_cfg(**overrides)), ())
        # As C++ env::IsEnvVarEnabled reads it.
        for value in ("1", "true", "True", "on", "YES", "2"):
            self.assertEqual(self.refusals({"MORI_ENABLE_SDMA": value}), ())

    def test_settings_are_checked_at_build(self):
        # A rank refused here leaves the others in the build's collectives.
        env = dict(
            _ENV,
            MORI_V2_SDMA_COMBINE="on",
            MORI_V2_SDMA_STREAM_MIN="-1",
            MORI_V2_SDMA_DUAL_MIN="2k",
            MORI_V2_SDMA_SMALL_MAX="",
            MORI_V2_SDMA_STREAM_BLOCKS="x",
            MORI_V2_SDMA_RECV_BLOCKS="bad",
            MORI_JIT_EXTRA_FLAGS="-DMORI_V2SDMA_DUAL=0",
        )
        self.assertEqual(self.refusals(env), ())

    def test_asyncll_variables_do_not_reach_it(self):
        env = dict(
            _ENV,
            MORI_ASYNCLL_EARLY_NOTIFY="x",
            MORI_ASYNCLL_FUSED_RECV="2",
            MORI_ASYNCLL_DIRECT="maybe",
            MORI_ASYNCLL_COMPACT_RESERVE="x",
            MORI_ASYNCLL_RECV_BLOCKS_SCHEDULE="bad",
        )
        self.assertEqual(self.refusals(env), ())

    def test_refusals_name_the_switch(self):
        fp4 = dict(
            dispatch_data_type=torch.float4_e2m1fn_x2, combine_data_type=torch.bfloat16
        )
        for env, overrides, arch, needle in (
            (_ENV, {}, "gfx1250", "gfx942/gfx950, not gfx1250"),
            (_ENV, {}, "gfx90a", "gfx942/gfx950, not gfx90a"),
            (_ENV, {}, "", "gfx942/gfx950, not this GPU"),
            (_ENV, fp4, "gfx950", "a dispatch dtype in (bf16, f32, fp8_fnuz, fp8_ocp)"),
            (_ENV, dict(max_num_inp_token_per_rank=65535), "gfx950", "at most 65534"),
            (_ENV, dict(scale_dim=3, scale_type_size=1), "gfx950", "whole dwords"),
            ({}, {}, "gfx950", "MORI_ENABLE_SDMA=1"),
            ({"MORI_ENABLE_SDMA": ""}, {}, "gfx950", "MORI_ENABLE_SDMA=1"),
            ({"MORI_ENABLE_SDMA": "0"}, {}, "gfx950", "MORI_ENABLE_SDMA=1"),
            ({"MORI_ENABLE_SDMA": "Off"}, {}, "gfx950", "MORI_ENABLE_SDMA=1"),
            ({"MORI_ENABLE_SDMA": "no"}, {}, "gfx950", "MORI_ENABLE_SDMA=1"),
            ({"MORI_ENABLE_SDMA": "FALSE"}, {}, "gfx950", "MORI_ENABLE_SDMA=1"),
        ):
            with self.subTest(env=env, overrides=overrides, arch=arch):
                bad = self.refusals(env, _cfg(**overrides), arch)
                self.assertEqual(len(bad), 1, bad)
                self.assert_refused(bad, needle)
        # Everything at once: each named.
        worst = _cfg(
            max_num_inp_token_per_rank=65535, scale_dim=3, scale_type_size=1, **fp4
        )
        bad = self.refusals({}, worst, "gfx1250")
        self.assertEqual(len(bad), 5, bad)
        self.assertTrue(all(b.startswith(_NEED) for b in bad), bad)

    def test_unsupported_is_the_v2_sdma_gate(self):
        op, cfg = _op("gfx1250"), _cfg()
        with patch.dict(os.environ, {}, clear=True):
            bad = op._unsupported(cfg)
            self.assertEqual(bad, op._v2sdma_unsupported(cfg))
        self.assertEqual(len(bad), 2, bad)

    def test_other_families_ignore_the_v2_sdma_variables(self):
        op = _op()
        op._v2sdma = False
        cfg = _base(kernel_backend="hip", async_ll=True)
        env = dict(
            _ENV,
            MORI_V2_SDMA_COMBINE="x",
            MORI_V2_SDMA_STREAM_MIN="-1",
            MORI_V2_SDMA_DUAL_MIN="x",
            MORI_V2_SDMA_RECV_BLOCKS="bad",
        )
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(op._unsupported(cfg), ())


class V2SdmaOptionsTest(unittest.TestCase):
    def schedule(self, value=None):
        env = {} if value is None else {"MORI_V2_SDMA_RECV_BLOCKS": value}
        with patch.dict(os.environ, env, clear=True):
            return EpDispatchCombineOpHip._v2sdma_recv_schedule()

    def options(self, env):
        with patch.dict(os.environ, env, clear=True):
            return EpDispatchCombineOpHip._v2sdma_options()

    def test_default_schedule(self):
        self.assertEqual(
            self.schedule(), ((8, 8), (16, 16), (32, 32), (64, 64), (0, 0))
        )

    def test_parse_and_order(self):
        for value, want in (
            ("128:64,1024:128,0:0", ((128, 64), (1024, 128), (0, 0))),
            (" 0:32, 1024:8 ", ((1024, 8), (0, 32))),
            # Ascending, and a catch-all (0, 0) when none is given.
            ("1024:8,16:4", ((16, 4), (1024, 8), (0, 0))),
            ("64:0", ((64, 0), (0, 0))),
            ("0:16", ((0, 16),)),
            # Set but empty: every T takes the receive cap.
            ("", ((0, 0),)),
            (" , ", ((0, 0),)),
        ):
            with self.subTest(value=value):
                self.assertEqual(self.schedule(value), want)

    def test_refused(self):
        for value in ("8:16,8:32", "0:8,0:16", "16:1, 16:1"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "token bound .* twice"),
            ):
                self.schedule(value)
        for value in ("128", "a:8", "-1:8", "8:-1", "1:2:3", "128:"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "MORI_V2_SDMA_RECV_BLOCKS takes"),
            ):
                self.schedule(value)

    def test_options(self):
        default = ((8, 8), (16, 16), (32, 32), (64, 64), (0, 0))
        self.assertEqual(self.options({}), ("auto", 64, default))
        env = {
            "MORI_V2_SDMA_COMBINE": "pair",
            "MORI_V2_SDMA_STREAM_BLOCKS": " 12 ",
            "MORI_V2_SDMA_RECV_BLOCKS": "0:8",
        }
        self.assertEqual(self.options(env), ("pair", 12, ((0, 8),)))
        for combine in ("pair", "stream", "auto"):
            env = {"MORI_V2_SDMA_COMBINE": combine}
            self.assertEqual(self.options(env)[0], combine)
        with self.assertRaisesRegex(
            ValueError, "MORI_V2_SDMA_STREAM_BLOCKS must be a non-negative"
        ):
            self.options({"MORI_V2_SDMA_STREAM_BLOCKS": "-3"})

    def rules(self, env, arch="gfx950", **overrides):
        with patch.dict(os.environ, env, clear=True):
            return EpDispatchCombineOpHip._v2sdma_rules(_cfg(**overrides), arch)

    def test_rules(self):
        rules = self.rules({})
        self.assertIsInstance(rules, tuple)
        self.assertEqual(
            rules._asdict(), dict(dual_min=1536, stream_min=1371, small_max=16)
        )
        # The streamed combine from about 13 MB of replies per link at 8 ranks.
        for shape, want in (
            (
                dict(hidden_dim=7168, num_experts_per_rank=48, num_experts_per_token=6),
                1638,
            ),
            (
                dict(
                    hidden_dim=3584, num_experts_per_rank=112, num_experts_per_token=16
                ),
                2052,
            ),
            (dict(hidden_dim=4096, num_experts_per_rank=16), 2378),
            (
                dict(hidden_dim=6144, num_experts_per_rank=16, num_experts_per_token=4),
                2533,
            ),
            # 4 ranks: each link carries sqrt(7 / 3) times more.
            (dict(world_size=4, hidden_dim=6144, num_experts_per_token=4), 2347),
            # An fp32 combine sends twice the bytes.
            (
                dict(
                    dispatch_data_type=torch.bfloat16,
                    combine_data_type=torch.float32,
                ),
                686,
            ),
            # Every token hits every peer.
            (dict(world_size=2, num_experts_per_rank=1, num_experts_per_token=2), 2400),
        ):
            with self.subTest(**{k: str(v) for k, v in shape.items()}):
                self.assertEqual(self.rules({}, **shape).stream_min, want)
        # MI300X: about 9 MB per link at 8 ranks.
        for shape, want in (
            ({}, 949),
            (
                dict(
                    num_experts_per_rank=112, num_experts_per_token=16, hidden_dim=3584
                ),
                1421,
            ),
            (dict(world_size=4, hidden_dim=6144, num_experts_per_token=4), 1625),
        ):
            with self.subTest(arch="gfx942", **{k: str(v) for k, v in shape.items()}):
                self.assertEqual(self.rules({}, "gfx942", **shape).stream_min, want)
        self.assertEqual(self.rules({}, "gfx942").dual_min, 1536)
        # The defaults do not follow the capacity.
        self.assertEqual(self.rules({}, max_num_inp_token_per_rank=65534), rules)
        env = {
            "MORI_V2_SDMA_DUAL_MIN": " 0 ",
            "MORI_V2_SDMA_STREAM_MIN": "100",
            "MORI_V2_SDMA_SMALL_MAX": "0",
        }
        self.assertEqual(tuple(self.rules(env)), (0, 100, 0))
        for name in (
            "MORI_V2_SDMA_DUAL_MIN",
            "MORI_V2_SDMA_STREAM_MIN",
            "MORI_V2_SDMA_SMALL_MAX",
        ):
            for bad in ("-3", "abc", ""):
                with (
                    self.subTest(name=name, bad=bad),
                    self.assertRaisesRegex(
                        ValueError, f"{name} must be a non-negative"
                    ),
                ):
                    self.rules({name: bad})

    def test_receive_cap_is_half_the_usable_cus(self):
        for mp, device, mask, want in (
            (256, 0, None, 128),
            (80, 0, None, 40),
            (1, 0, None, 1),
            (256, 0, "0:0-63", 32),
            (256, 3, "0-7:0-63", 32),
            (256, 1, "0:0-63", 128),
            (256, 0, "0:0-255", 128),
            (256, 0, "0:0-511", 128),
            (256, 0, "0:0", 1),
            (256, 0, "bad", 128),
        ):
            env = {} if mask is None else {"HSA_CU_MASK": mask}
            with (
                self.subTest(mp=mp, device=device, mask=mask),
                patch.dict(os.environ, env, clear=True),
            ):
                self.assertEqual(_op(mp=mp, device=device)._v2sdma_recv_cap(), want)


class V2SdmaBuildTest(unittest.TestCase):
    def test_pair_builds_send_and_recv(self):
        op, _, _ = _build({"MORI_V2_SDMA_COMBINE": "pair"})
        self.assertEqual(
            set(op._v2sdma_groups),
            {"dispatch", "dispatch_small", "replay", "send", "send_fold"},
        )
        self.assertEqual(set(op._v2sdma_recv_buckets), {"recv", "recv_fold"})
        self.assertEqual(
            _passes(op),
            {
                "dispatch": 2,
                "dispatch_small": 1,
                "combine_send": 1,
                "combine_send_fold": 1,
                "combine_recv": 5,
                "combine_recv_fold": 5,
            },
        )
        self.assertEqual(
            op._v2sdma_groups["send_fold"].plans[0].pass_name, "combine_send_fold"
        )

    def test_stream_builds_stream(self):
        op, _, _ = _build({"MORI_V2_SDMA_COMBINE": "stream"})
        self.assertEqual(
            set(op._v2sdma_groups),
            {"dispatch", "dispatch_small", "replay", "stream", "stream_fold"},
        )
        self.assertEqual(op._v2sdma_recv_buckets, {})
        self.assertEqual(
            _passes(op),
            {
                "dispatch": 2,
                "dispatch_small": 1,
                "combine_stream": 1,
                "combine_stream_fold": 1,
            },
        )
        self.assertEqual(op._v2sdma_groups["stream"].grid, 64)

    def test_auto_builds_both(self):
        op, _, _ = _build({"MORI_V2_SDMA_DUAL_MIN": "64"})
        self.assertEqual(
            set(op._v2sdma_groups),
            {
                "dispatch",
                "dispatch_small",
                "dispatch_dual",
                "replay",
                "replay_dual",
                "send",
                "send_fold",
                "stream",
                "stream_fold",
            },
        )
        self.assertEqual(set(_passes(op)), set(V2SDMA_PASSES))
        self.assertEqual(_passes(op)["combine_recv"], 5)
        self.assertEqual(
            (op._v2sdma_combine, op._v2sdma_thresholds.stream_min), ("auto", 1371)
        )
        op, _, _ = _build({"MORI_V2_SDMA_STREAM_MIN": "100"})
        self.assertEqual(op._v2sdma_thresholds.stream_min, 100)
        op, _, _ = _build(arch="gfx942")
        self.assertEqual(op._v2sdma_thresholds.stream_min, 949)

    def test_two_queue_plans_on_gfx950_from_the_threshold(self):
        one = {"dispatch": 2, "dispatch_small": 1}
        two = {"dispatch": 2, "dispatch_small": 1, "dispatch_dual": 2}
        for arch, env, m, want in (
            # The hint is at most the capacity: no round reaches 1536 here.
            ("gfx950", {}, 128, one),
            ("gfx950", {}, 1535, one),
            ("gfx950", {}, 1536, two),
            ("gfx950", {"MORI_V2_SDMA_DUAL_MIN": "128"}, 128, two),
            ("gfx950", {"MORI_V2_SDMA_DUAL_MIN": "129"}, 128, one),
            # From hint 0 the two-queue plan takes every round.
            (
                "gfx950",
                {"MORI_V2_SDMA_DUAL_MIN": "0"},
                128,
                {"dispatch": 2, "dispatch_dual": 2},
            ),
            # gfx942 has one engine per link: never.
            ("gfx942", {}, 4096, one),
            ("gfx942", {"MORI_V2_SDMA_DUAL_MIN": "0"}, 128, one),
        ):
            with self.subTest(arch=arch, env=env, m=m):
                op, _, _ = _build(env, arch=arch, max_num_inp_token_per_rank=m)
                passes = {
                    k: v for k, v in _passes(op).items() if k.startswith("dispatch")
                }
                self.assertEqual(passes, want)
                dual = "dispatch_dual" in want
                self.assertEqual("dispatch_dual" in op._v2sdma_groups, dual)
                self.assertEqual("replay_dual" in op._v2sdma_groups, dual)
                if dual:
                    replay = op._v2sdma_groups["replay_dual"].plans[0]
                    self.assertEqual(replay.pass_name, "dispatch_dual")
                    self.assertEqual(replay.bound["replayMode"], 1)
                    fresh = op._v2sdma_groups["dispatch_dual"].plans[0]
                    self.assertEqual(fresh.bound["replayMode"], 0)

    def test_receive_buckets(self):
        op, _, _ = _build()
        for key, name in (("recv", "combine_recv"), ("recv_fold", "combine_recv_fold")):
            with self.subTest(key=key):
                self.assertEqual(_buckets(op, key), _DEFAULT_BUCKETS)
                names = {g.plans[0].pass_name for _, g in op._v2sdma_recv_buckets[key]}
                self.assertEqual(names, {name})
        # Buckets that resolve to one grid share its plan.
        op, _, _ = _build({"MORI_V2_SDMA_RECV_BLOCKS": "16:32,64:32,0:0"})
        buckets = op._v2sdma_recv_buckets["recv"]
        self.assertEqual(_buckets(op), [(16, 32), (64, 32), (None, 128)])
        self.assertIs(buckets[0][1], buckets[1][1])
        self.assertEqual(_passes(op)["combine_recv"], 2)
        # Blocks 0 in the middle is the cap too.
        op, _, _ = _build({"MORI_V2_SDMA_RECV_BLOCKS": "128:16,1024:0,0:32"})
        self.assertEqual(_buckets(op), [(128, 16), (1024, 128), (None, 32)])

    def test_grids_are_aligned_and_capped(self):
        mask = "HSA_CU_MASK"
        for env, overrides, mp, recv, stream in (
            ({}, dict(world_size=6), 256, [6, 12, 30, 60, 126], 60),
            (
                {"MORI_V2_SDMA_RECV_BLOCKS": "1:1,2:12,3:500,0:0"},
                {},
                256,
                [8, 8, 128, 128],
                64,
            ),
            ({}, {}, 100, [8, 16, 32, 48, 48], 48),
            ({"MORI_V2_SDMA_STREAM_BLOCKS": "0"}, {}, 256, [8, 16, 32, 64, 128], 24),
            ({"MORI_V2_SDMA_STREAM_BLOCKS": "100"}, {}, 256, [8, 16, 32, 64, 128], 96),
            (
                {"MORI_V2_SDMA_STREAM_BLOCKS": "1000"},
                {},
                256,
                [8, 16, 32, 64, 128],
                128,
            ),
            ({mask: "0:0-63"}, {}, 256, [8, 16, 32, 32, 32], 32),
            ({mask: "1:0-63"}, {}, 256, [8, 16, 32, 64, 128], 64),
        ):
            with self.subTest(env=env, overrides=overrides, mp=mp):
                op, _, _ = _build(env, mp=mp, **overrides)
                w = op.cfg.world_size
                for key in ("recv", "recv_fold"):
                    grids = [grid for _, grid in _buckets(op, key)]
                    self.assertEqual(grids, recv)
                    self.assertTrue(all(g % w == 0 for g in grids), grids)
                for key in ("stream", "stream_fold"):
                    self.assertEqual(op._v2sdma_groups[key].grid, stream)

    def test_plan_requests(self):
        op, _, _ = _build(
            dispatch_data_type=torch.float8_e4m3fn,
            combine_data_type=torch.bfloat16,
            combine_warp_num_per_block=8,
            scale_dim=56,
            scale_type_size=4,
        )
        common = dict(
            worldSize=8,
            hiddenDim=7168,
            scaleDim=56,
            scaleTypeSize=4,
            maxTokenTypeSize=2,
            maxNumInpTokenPerRank=128,
            numExpertPerRank=32,
            numExpertPerToken=8,
            maxTotalRecvTokens=0,
            gpuPerNode=8,
            numQpPerPe=1,
            numQpToDrain=0,
            quantType="none",
            mpCount=256,
        )
        for plan in op._plans:
            name, req = plan.pass_name, plan.request
            with self.subTest(name=name, grid=req["blockNum"]):
                self.assertEqual({k: req[k] for k in common}, common)
                self.assertEqual(
                    req["dtype"], "fp8_ocp" if name.startswith("dispatch") else "bf16"
                )
                if name.startswith("combine_recv"):
                    # The pinned width; the grid the schedule picked.
                    self.assertEqual(req["warpPerBlock"], 8)
                    self.assertIn(req["blockNum"], (8, 16, 32, 64, 128))
                elif name.startswith("combine_stream"):
                    self.assertEqual((req["blockNum"], req["warpPerBlock"]), (64, 0))
                else:
                    self.assertEqual((req["blockNum"], req["warpPerBlock"]), (0, 0))
        op, _, _ = _build()
        recv = op._v2sdma_recv_buckets["recv"][0][1].plans[0]
        self.assertEqual(recv.request["warpPerBlock"], 16)

    def test_replay_plan_binds_replay_mode(self):
        op, _, _ = _build()
        replay = op._v2sdma_groups["replay"].plans[0]
        self.assertEqual(replay.pass_name, "dispatch")
        self.assertEqual(replay.bound, {"rdmaBlockNum": 0, "replayMode": 1})
        self.assertEqual(op._v2sdma_groups["dispatch"].plans[0].pass_name, "dispatch")
        for plan in op._plans:
            if plan is not replay:
                self.assertEqual(plan.bound, {"rdmaBlockNum": 0, "replayMode": 0})

    def test_kernel_set(self):
        op, ks, _ = _build()
        self.assertIsInstance(ks, KernelSet)
        self.assertIs(ks.paired_rounds, True)
        self.assertIs(ks.stages_in_kernel, True)
        caps = frozenset({"v2_sdma", "gather", "scales", "replay", "recv_cap"})
        self.assertEqual(ks.capabilities, caps)
        self.assertEqual(ks.unsupported, ())
        for split in ("dispatch_send", "dispatch_recv", "combine_send", "combine_recv"):
            self.assertIsNone(getattr(ks, split), split)
        for local in (ks.local_expert_count, ks.convert_dispatch, ks.convert_combine):
            self.assertIsNone(local)
        self.assertEqual(set(ks.dispatch), {"d"})
        self.assertEqual(set(ks.combine), {"c"})
        self.assertIsNotNone(ks.dispatch_replay)
        self.assertEqual(set(ks.dispatch_replay), {"d"})
        self.assertIsNot(ks.dispatch["d"], ks.dispatch_replay["d"])
        op._kernels = ks
        self.assertEqual(op.capabilities, caps)

    def test_rank0_logs_and_ignores_asyncll_variables(self):
        env = {
            "MORI_ASYNCLL_RECV_BLOCKS": "64",
            "MORI_ASYNCLL_RECV_BLOCKS_SCHEDULE": "128:64,0:128",
            "MORI_ASYNCLL_DIRECT": "1",
        }
        with self.assertLogs(hip_backend.logger, level="INFO") as cm:
            op, _, _ = _build(env)
        text = "\n".join(cm.output)
        self.assertIn(
            "v2_sdma: dispatch small to hint 16, two queues never; combine=auto "
            "(streamed from hint 1371), receive grid T<=8:8, T<=16:16, T<=32:32, "
            "T<=64:64, T<=any:128, stream grid 64",
            text,
        )
        self.assertIn(
            "v2_sdma ignores the AsyncLL variables MORI_ASYNCLL_DIRECT, "
            "MORI_ASYNCLL_RECV_BLOCKS, MORI_ASYNCLL_RECV_BLOCKS_SCHEDULE",
            text,
        )
        # They change nothing.
        self.assertEqual(_buckets(op), _DEFAULT_BUCKETS)
        self.assertEqual(op._v2sdma_groups["stream"].grid, 64)
        env = {"MORI_V2_SDMA_DUAL_MIN": "64", "MORI_V2_SDMA_SMALL_MAX": "0"}
        with self.assertLogs(hip_backend.logger, level="INFO") as cm:
            _build(env)
        self.assertIn(
            "v2_sdma: dispatch small to hint none, two queues from hint 64;",
            "\n".join(cm.output),
        )

    def test_ranks_compare_the_thresholds_and_extra_flags(self):
        seen = []

        def agree(cfg, remedy, **settings):
            seen.append((remedy, settings))

        env = {
            "MORI_V2_SDMA_DUAL_MIN": "1024",
            "MORI_JIT_EXTRA_FLAGS": "  -DFOO=1 \t -O3 ",
        }
        with patch.object(hip_backend, "_check_ranks_agree", agree):
            _build(env)
        [(remedy, settings)] = seen
        self.assertEqual(
            settings,
            dict(
                MORI_V2_SDMA_COMBINE="auto",
                MORI_V2_SDMA_DUAL_MIN=1024,
                MORI_V2_SDMA_STREAM_MIN=1371,
                MORI_V2_SDMA_SMALL_MAX=16,
                MORI_JIT_EXTRA_FLAGS="-DFOO=1 -O3",
                refused=(),
            ),
        )
        for name in settings:
            if name != "refused":
                self.assertIn(name, remedy)

    def test_zero_settings_build(self):
        zeros = dict(
            MORI_V2_SDMA_STREAM_MIN="0",
            MORI_V2_SDMA_DUAL_MIN="0",
            MORI_V2_SDMA_SMALL_MAX="0",
            MORI_V2_SDMA_STREAM_BLOCKS="0",
            MORI_V2_SDMA_RECV_BLOCKS="0:0",
        )
        op, ks, _ = _build(zeros)
        self.assertEqual(ks.unsupported, ())
        self.assertEqual(tuple(op._v2sdma_thresholds), (0, 0, 0))
        for combine in ("pair", "stream", "auto"):
            op, _, _ = _build({"MORI_V2_SDMA_COMBINE": combine})
            self.assertEqual(op._v2sdma_combine, combine)

    def test_bad_variables_are_refused_after_the_ranks_compare_them(self):
        cases = [("MORI_V2_SDMA_COMBINE", v) for v in ("on", "Stream", "1", "")]
        cases += [
            (name, v)
            for name in (
                "MORI_V2_SDMA_STREAM_MIN",
                "MORI_V2_SDMA_STREAM_BLOCKS",
                "MORI_V2_SDMA_DUAL_MIN",
                "MORI_V2_SDMA_SMALL_MAX",
            )
            for v in ("-1", "abc", "1.5", "")
        ]
        cases += [
            ("MORI_V2_SDMA_RECV_BLOCKS", v)
            for v in ("128", "a:8", "-1:8", "8:-1", "1:2:3", "128:", "8:16,8:32")
        ]
        for name, value in cases:
            seen = []
            with (
                self.subTest(name=name, value=value),
                patch.object(
                    hip_backend, "_check_ranks_agree", lambda *a, **k: seen.append(k)
                ),
                self.assertRaisesRegex(
                    ValueError, f"^v2_sdma needs valid settings: {name} "
                ),
            ):
                _build({name: value})
            [settings] = seen
            [reason] = settings["refused"]
            self.assertTrue(reason.startswith(name), reason)

    def test_a_bad_setting_on_one_rank_refuses_on_every_rank(self):
        def gathered(env):
            seen = []
            with _dist([None] * 7, seen), contextlib.suppress(ValueError):
                _build(env)
            [mine] = seen
            return mine

        good = gathered({})
        for env in (
            {"MORI_V2_SDMA_DUAL_MIN": "2k"},
            {"MORI_V2_SDMA_SMALL_MAX": "-1"},
            {"MORI_V2_SDMA_COMBINE": "on"},
            {"MORI_V2_SDMA_STREAM_BLOCKS": "x"},
            {"MORI_V2_SDMA_RECV_BLOCKS": "bad"},
            {"MORI_JIT_EXTRA_FLAGS": "-DMORI_V2SDMA_DUAL=0"},
        ):
            bad = gathered(env)
            self.assertNotEqual(bad, good)
            # The good ranks see the bad one and it sees them: all refuse.
            for mine, peer in (({}, bad), (env, good)):
                with (
                    self.subTest(env=env, mine=mine),
                    _dist([good] * 6 + [peer]),
                    self.assertRaisesRegex(ValueError, "ranks disagree"),
                ):
                    _build(mine)
            # Every rank alike: each refuses the value.
            with (
                self.subTest(env=env, every_rank=True),
                _dist([None] * 7),
                self.assertRaisesRegex(ValueError, "needs valid settings"),
            ):
                _build(env)
        # The receive grids may differ; thresholds compare by value.
        for env in (
            {"MORI_V2_SDMA_STREAM_BLOCKS": "32"},
            {"MORI_V2_SDMA_RECV_BLOCKS": "0:16"},
            {"MORI_V2_SDMA_DUAL_MIN": " 1536 "},
            {"MORI_V2_SDMA_COMBINE": "auto"},
        ):
            with self.subTest(env=env):
                self.assertEqual(gathered(env), good)
                with _dist([good] * 7):
                    _build(env)

    def test_extra_flags_may_not_set_the_queue_knobs(self):
        owned = (
            "MORI_V2SDMA_DUAL",
            "MORI_V2SDMA_FIELDQ",
            "MORI_V2SDMA_DUAL_MIN",
            "MORI_V2SDMA_FIELDQ_MIN",
            "MORI_V2SDMA_CDUAL",
            "MORI_V2SDMA_CDUAL_MIN",
        )
        for flags, named in (
            *((f"-D{m}=0", m) for m in owned),
            ("-DMORI_V2SDMA_DUAL", "MORI_V2SDMA_DUAL"),
            ("-O3 -D MORI_V2SDMA_FIELDQ_MIN=4096", "MORI_V2SDMA_FIELDQ_MIN"),
            ("-UMORI_V2SDMA_CDUAL", "MORI_V2SDMA_CDUAL"),
            ("--define-macro=MORI_V2SDMA_DUAL_MIN=1", "MORI_V2SDMA_DUAL_MIN"),
            (
                "-DMORI_V2SDMA_DUAL=0 -DMORI_V2SDMA_FIELDQ=0",
                "MORI_V2SDMA_DUAL, MORI_V2SDMA_FIELDQ",
            ),
        ):
            seen = []
            with (
                self.subTest(flags=flags),
                patch.object(
                    hip_backend, "_check_ranks_agree", lambda *a, **k: seen.append(k)
                ),
                self.assertRaisesRegex(
                    ValueError,
                    re.escape(f"MORI_JIT_EXTRA_FLAGS sets {named}, which the op sets"),
                ),
            ):
                _build({"MORI_JIT_EXTRA_FLAGS": flags})
            # Refused after the ranks compare it, so every rank refuses.
            [settings] = seen
            self.assertIn(named, settings["refused"][0])
        # Other knobs and names that only start alike are the user's.
        for flags in (
            "-DMORI_V2SDMA_DUAL_B=0",
            "-DMORI_V2SDMA_LMIN=64",
            "-DMORI_V2SDMA_NO_GATE=1",
            "-DXMORI_V2SDMA_DUAL=0",
            "-DMORI_V2SDMA_COOP_MIN=8",
        ):
            with self.subTest(flags=flags):
                _build({"MORI_JIT_EXTRA_FLAGS": flags})


class V2SdmaAllocTest(unittest.TestCase):
    def test_static_args_and_state(self):
        for overrides, scales in (
            ({}, False),
            (dict(scale_dim=56, scale_type_size=4), True),
        ):
            with self.subTest(scales=scales):
                op, _, _ = _ready(queue_offset=2, **overrides)
                cfg, arena = op.cfg, op.arena
                w, m = cfg.world_size, cfg.max_num_inp_token_per_rank
                topk = cfg.num_experts_per_token
                offsets = dict(
                    offCombineInp="inter_combine_inp",
                    offStaging="inter_staging",
                    offDispatchOut="inter_dispatch_out",
                    offCombineOut="inter_combine_out",
                    offDispatchOutWeights="dispatch_out_weights",
                    offCombineOutWeights="combine_out_weights",
                    offOutIndices="out_indices",
                    offRecvTokenNum="recv_token_num",
                    offDispTokIdToSrcTokId="disp_tok_id_to_src_tok_id",
                    offCrossDeviceBarrier="cross_device_barrier",
                    offSendCount="send_count",
                )
                want = {k: arena.offset(v) for k, v in offsets.items()}
                want.update(
                    window=arena.handle,
                    # combine_in_view() is a local tensor, not a region.
                    offDispatchStaging=0,
                    offOutScales=arena.offset("out_scales") if scales else 0,
                    rank=0,
                    lsaBase=0,
                    sdmaQueueOffset=2,
                    destPeTokenCounter=op.dest_pe_counter.data_ptr(),
                    totalRecvTokenNum=op.total_recv.data_ptr(),
                    dispatchGridBarrier=op.dispatch_barrier.data_ptr(),
                    crossDeviceBarrierFlag=op.cross_device_flag.data_ptr(),
                    devComm=0xDC,
                )
                for plan in op._plans:
                    self.assertEqual({k: plan.bound[k] for k in want}, want)
                # The static bind leaves the replay flag alone.
                replay = op._v2sdma_groups["replay"].plans[0]
                self.assertEqual(replay.bound["replayMode"], 1)
                # Capacity as the hint until a dispatch says otherwise; nothing to replay.
                self.assertEqual(op._v2sdma_hint, m)
                self.assertEqual(op._v2sdma_round, 0)
                self.assertIs(op._v2sdma_has_weights, False)
                self.assertEqual(op._null_flat, w * m)
                self.assertEqual(tuple(op.token_dest_map.shape), (m * topk,))
                self.assertTrue(bool((op.routing_dest_map == w * m).all()))
                self.assertEqual(tuple(op.dest_pe_counter.shape), (w,))
                self.assertEqual(op.dispatch_barrier.dtype, torch.uint32)
                self.assertEqual(tuple(op.dispatch_barrier.shape), (w,))
                self.assertEqual(op.cross_device_flag.dtype, torch.int64)
                self.assertEqual(op.combine_out.dtype, cfg.combine_dtype)
                self.assertEqual(op.combine_out.numel(), m * cfg.hidden_dim)
                self.assertEqual(op.combine_out_weights.numel(), m * topk)
                self.assertIs(op._recv, op.total_recv)
                self.assertIsNone(op._ll_recv)


class V2SdmaLaunchTest(unittest.TestCase):
    def dispatch(self, op, ks, replay=False, n=4, **kwargs):
        x = torch.zeros(n, op.cfg.hidden_dim, dtype=torch.bfloat16)
        kwargs.setdefault("indices", torch.zeros(n, 8, dtype=torch.int32))
        table = ks.dispatch_replay if replay else ks.dispatch
        with _no_gpu():
            table["d"](input=x, num_tokens=n, dest_map=op.routing_dest_map, **kwargs)
        return x

    def combine(self, op, ks, n=4, want_weights=False):
        inp = torch.zeros(16, op.cfg.hidden_dim, dtype=torch.bfloat16)
        with _no_gpu():
            ks.combine["c"](
                input=inp,
                num_tokens=n,
                dest_map=op.routing_dest_map,
                total_recv=op.total_recv,
                want_weights=want_weights,
            )
        return inp

    def test_dispatch_carries_the_round_hint(self):
        op, ks, log = _ready()
        idx = torch.zeros(4, 8, dtype=torch.int32)
        for stride, peak, hint in (
            (None, 96, 96),
            (None, None, 128),
            (0, 7, 7),
            (None, 4, 4),
        ):
            with self.subTest(stride=stride, peak=peak):
                log.clear()
                op._set_segment_stride(stride, 4, peak)
                self.assertEqual(op._v2sdma_hint, hint)
                x = self.dispatch(op, ks, indices=idx)
                [(name, grid, stream, args)] = log
                # Up to MORI_V2_SDMA_SMALL_MAX (16) the small dispatch takes the round.
                want = "dispatch_small" if hint <= 16 else "dispatch"
                self.assertEqual((name, grid, stream), (want, 0, _STREAM))
                self.assertEqual(
                    args,
                    dict(
                        curRankNumToken=4,
                        dispDestTokIdMap=op.routing_dest_map.data_ptr(),
                        tokenIndices=idx.data_ptr(),
                        inpTokenBuf=x.data_ptr(),
                        weightsBuf=0,
                        scalesBuf=0,
                        segStride=hint,
                        callTag=0,
                        callHandle=0,
                    ),
                )
        # No segmented rounds; a refused stride leaves the hint.
        with self.assertRaisesRegex(NotImplementedError, "no segmented dispatch"):
            op._set_segment_stride(8, 4, 96)
        self.assertEqual(op._v2sdma_hint, 4)

    def test_dispatch_fields(self):
        op, ks, log = _ready()
        w, s = torch.ones(4, 8), torch.ones(4, 56, dtype=torch.int32)
        idx = torch.zeros(4, 8, dtype=torch.int32)
        self.dispatch(op, ks, weights=w, scales=s, indices=idx)
        args = log[-1][3]
        self.assertEqual(
            (args["weightsBuf"], args["scalesBuf"]), (w.data_ptr(), s.data_ptr())
        )
        self.assertIs(op._v2sdma_has_weights, True)
        # Weights without tokens still make the round a weighted one.
        recv = torch.ones(op.cfg.effective_max_recv, 8)
        op.recv_weights = lambda: recv
        self.dispatch(op, ks, n=0, weights=SimpleNamespace(data_ptr=lambda: 0))
        self.assertEqual(log[-1][3]["weightsBuf"], recv.data_ptr())
        self.assertIs(op._v2sdma_has_weights, True)
        self.dispatch(op, ks)
        self.assertIs(op._v2sdma_has_weights, False)
        # No tokens: nothing of this rank's to fold, so no weights is fine too.
        self.dispatch(op, ks, n=0)
        self.assertIs(op._v2sdma_has_weights, True)

    def test_indices_are_required(self):
        op, ks, log = _ready()
        n = len(log)
        # Refused with or without tokens, so every rank refuses alike.
        for tokens in (0, 4):
            with self.assertRaisesRegex(ValueError, "needs indices"):
                self.dispatch(op, ks, n=tokens, indices=None)
        self.assertEqual(len(log), n)
        self.dispatch(op, ks, n=0)  # an empty [0, topk] tensor
        self.assertEqual(len(log), n + 1)

    def test_missing_hint_warns_once_on_rank0(self):
        op, _, _ = _ready()
        with self.assertLogs(hip_backend.logger, level="WARNING") as cm:
            op._set_segment_stride(None, 4, None)
            op._set_segment_stride(None, 4, None)
        self.assertEqual(len(cm.output), 1, cm.output)
        self.assertIn("without max_num_inp_token_across_ranks", cm.output[0])
        self.assertEqual(op._v2sdma_hint, 128)
        op, _, _ = _ready(rank=1)
        with self.assertNoLogs(hip_backend.logger, level="WARNING"):
            op._set_segment_stride(None, 4, None)

    def test_small_dispatch_takes_rounds_up_to_its_hint(self):
        for env, small_max in (({}, 16), ({"MORI_V2_SDMA_SMALL_MAX": "64"}, 64)):
            with self.subTest(env=env):
                op, ks, log = _ready(env)
                self.assertEqual(op._v2sdma_thresholds.small_max, small_max)
                for hint, want in (
                    (1, "dispatch_small"),
                    (small_max, "dispatch_small"),
                    (small_max + 1, "dispatch"),
                ):
                    log.clear()
                    op._v2sdma_hint = hint
                    self.dispatch(op, ks)
                    self.assertEqual(_names(log), [(want, 0)])
                # A replay keeps the full dispatch: its rounds never go as one post.
                op._v2sdma_hint = 1
                log.clear()
                self.dispatch(op, ks, replay=True)
                self.assertEqual(_names(log), [("dispatch/replay", 0)])
        op, ks, log = _ready({"MORI_V2_SDMA_SMALL_MAX": "0"})
        self.assertNotIn("dispatch_small", op._v2sdma_groups)
        self.assertNotIn("dispatch_small", _passes(op))
        op._v2sdma_hint = 1
        self.dispatch(op, ks)
        self.assertEqual(_names(log), [("dispatch", 0)])
        with self.assertRaisesRegex(ValueError, "MORI_V2_SDMA_SMALL_MAX"):
            _build({"MORI_V2_SDMA_SMALL_MAX": "-1"})

    def test_two_queue_dispatch_takes_rounds_from_its_hint(self):
        op, ks, log = _ready(max_num_inp_token_per_rank=4096, hidden_dim=256)
        self.assertEqual(op._v2sdma_thresholds.dual_min, 1536)
        # Up across the threshold and back down.
        for hint, want in (
            (16, "dispatch_small"),
            (1535, "dispatch"),
            (1536, "dispatch_dual"),
            (4096, "dispatch_dual"),
            (1535, "dispatch"),
            (1536, "dispatch_dual"),
            (1, "dispatch_small"),
        ):
            with self.subTest(hint=hint):
                log.clear()
                op._set_segment_stride(None, 4, hint)
                self.dispatch(op, ks)
                self.assertEqual(_names(log), [(want, 0)])
                self.assertEqual(log[0][3]["segStride"], hint)
        # A replay picks by its own hint, not its fresh round's.
        for fresh, again, want in (
            (1536, 1535, "dispatch/replay"),
            (1535, 1536, "dispatch_dual/replay"),
            (4096, 1, "dispatch/replay"),
            (16, 4096, "dispatch_dual/replay"),
        ):
            with self.subTest(fresh=fresh, again=again):
                op._set_segment_stride(None, 4, fresh)
                self.dispatch(op, ks)
                log.clear()
                op._set_segment_stride(None, 4, again)
                self.dispatch(op, ks, replay=True)
                self.assertEqual(_names(log), [(want, 0)])
                self.assertEqual(log[0][3]["segStride"], again)
        # The env moves the threshold; from 0 every round takes two queues.
        op, ks, log = _ready({"MORI_V2_SDMA_DUAL_MIN": "0"})
        for hint in (0, 1, 16, 128):
            log.clear()
            op._v2sdma_hint = hint
            self.dispatch(op, ks)
            self.dispatch(op, ks, replay=True)
            self.assertEqual(
                _names(log), [("dispatch_dual", 0), ("dispatch_dual/replay", 0)]
            )
        # Where both are built, the two-queue dispatch wins over the small one.
        op, ks, log = _ready(
            {"MORI_V2_SDMA_DUAL_MIN": "8", "MORI_V2_SDMA_SMALL_MAX": "16"}
        )
        for hint, want in (
            (7, "dispatch_small"),
            (8, "dispatch_dual"),
            (16, "dispatch_dual"),
            (17, "dispatch_dual"),
        ):
            with self.subTest(dual_min=8, hint=hint):
                log.clear()
                op._v2sdma_hint = hint
                self.dispatch(op, ks)
                self.assertEqual(_names(log), [(want, 0)])
        # gfx942 keeps one queue at any hint.
        op, ks, log = _ready(
            {"MORI_V2_SDMA_DUAL_MIN": "0"},
            arch="gfx942",
            max_num_inp_token_per_rank=4096,
        )
        for hint in (1, 1536, 4096):
            log.clear()
            op._v2sdma_hint = hint
            self.dispatch(op, ks)
            self.assertEqual(
                _names(log), [("dispatch_small" if hint <= 16 else "dispatch", 0)]
            )

    def test_replay_takes_only_the_last_fresh_routing(self):
        op, ks, _ = _ready()
        refused = "replays only the routing of the last"

        def handle():
            h = SimpleNamespace(disp_dest_tok_id_map=op.routing_dest_map)
            op._tag_routing_handle(h)
            return h

        # A from_tensors handle carries no tag.
        untagged = SimpleNamespace(disp_dest_tok_id_map=op.routing_dest_map)
        with self.assertRaisesRegex(ValueError, refused):
            op._check_replay_handle(untagged)
        self.dispatch(op, ks)
        first = handle()
        op._check_replay_handle(first)
        # A replay keeps the fresh routing.
        self.dispatch(op, ks, replay=True)
        op._check_replay_handle(first)
        # A fresh dispatch, with or without a handle, retires the older ones.
        self.dispatch(op, ks)
        with self.assertRaisesRegex(ValueError, refused):
            op._check_replay_handle(first)
        last = handle()
        op._check_replay_handle(last)
        # A copy pointed at another dest map.
        moved = SimpleNamespace(**vars(last))
        moved.disp_dest_tok_id_map = op.routing_dest_map.clone()
        with self.assertRaisesRegex(ValueError, refused):
            op._check_replay_handle(moved)
        # Another op's handle of the same round.
        other, other_ks, _ = _ready()
        self.dispatch(other, other_ks)
        self.dispatch(other, other_ks)
        h = SimpleNamespace(disp_dest_tok_id_map=op.routing_dest_map)
        other._tag_routing_handle(h)
        self.assertEqual(h._v2sdma_round[1], op._v2sdma_round)
        with self.assertRaisesRegex(ValueError, refused):
            op._check_replay_handle(h)

    def test_reset_retires_the_handles(self):
        op, ks, _ = _ready()
        self.dispatch(op, ks)
        h = SimpleNamespace(disp_dest_tok_id_map=op.routing_dest_map)
        op._tag_routing_handle(h)
        op._check_replay_handle(h)
        op._asyncll_state = "dispatched"
        with _no_gpu():
            op.reset()
        self.assertEqual(op._asyncll_state, "idle")
        self.assertEqual(op.arena.zeroes, 1)
        with self.assertRaisesRegex(ValueError, "replays only the routing"):
            op._check_replay_handle(h)

    def test_peak_below_tokens_is_allowed(self):
        op, _, _ = _ready()
        self.assertIs(op._peak_picks_paths_only(), True)

    def test_combine_args(self):
        op, ks, log = _ready({"MORI_V2_SDMA_COMBINE": "pair"})
        idx = torch.zeros(4, 8, dtype=torch.int32)
        op._set_segment_stride(None, 4, 96)
        self.dispatch(op, ks, indices=idx)
        log.clear()
        inp = self.combine(op, ks)
        self.assertEqual(_names(log), _PAIR)
        want = dict(
            curRankNumToken=4,
            dispDestTokIdMap=op.routing_dest_map.data_ptr(),
            tokenIndices=0,  # no combine kernel reads it
            inpTokenBuf=inp.data_ptr(),
            weightsBuf=0,
            scalesBuf=0,
            segStride=96,
            callTag=0,
            callHandle=0,
        )
        for _, _, stream, args in log:
            self.assertEqual(stream, _STREAM)
            self.assertEqual(args, want)

    def test_pair_receive_bucket_by_tokens(self):
        env = {"MORI_V2_SDMA_COMBINE": "pair", "MORI_V2_SDMA_STREAM_MIN": "1"}
        op, ks, log = _ready(env, max_num_inp_token_per_rank=256, hidden_dim=256)
        for n, grid in (
            (0, 8),
            (1, 8),
            (8, 8),
            (9, 16),
            (16, 16),
            (17, 32),
            (32, 32),
            (33, 64),
            (64, 64),
            (65, 128),
            (256, 128),
        ):
            with self.subTest(n=n):
                log.clear()
                self.combine(op, ks, n=n)
                self.assertEqual(
                    _names(log), [("combine_send", 0), ("combine_recv", grid)]
                )

    def test_stream_ignores_the_hint(self):
        op, ks, log = _ready({"MORI_V2_SDMA_COMBINE": "stream"})
        for peak in (1, 128):
            with self.subTest(peak=peak):
                log.clear()
                op._set_segment_stride(None, 1, peak)
                self.combine(op, ks, n=1)
                self.assertEqual(_names(log), _STREAM64)
                self.assertEqual(log[0][3]["segStride"], peak)

    def test_auto_picks_the_combine_by_hint(self):
        op, ks, log = _ready({"MORI_V2_SDMA_STREAM_MIN": "64"})
        cases = (
            (1, _PAIR),
            (63, _PAIR),
            (64, _STREAM64),
            (128, _STREAM64),
            (None, _STREAM64),
        )
        for peak, want in cases:
            with self.subTest(peak=peak):
                log.clear()
                op._set_segment_stride(None, 1, peak)
                self.combine(op, ks, n=1)
                self.assertEqual(_names(log), want)
        # Hidden 256: threshold above capacity, so any hint, or none, takes the pair.
        op, ks, log = _ready(max_num_inp_token_per_rank=4096, hidden_dim=256)
        self.assertEqual(op._v2sdma_thresholds.stream_min, 38365)
        for peak, want in ((2048, _PAIR), (4096, _PAIR), (None, _PAIR)):
            with self.subTest(peak=peak):
                log.clear()
                op._set_segment_stride(None, 1, peak)
                self.combine(op, ks, n=1)
                self.assertEqual(_names(log), want)

    def test_weight_fold_runs_the_fold_plans(self):
        for combine, want in (
            ("pair", [("combine_send_fold", 0), ("combine_recv_fold", 8)]),
            ("stream", [("combine_stream_fold", 64)]),
            ("auto", [("combine_send_fold", 0), ("combine_recv_fold", 8)]),
        ):
            with self.subTest(combine=combine):
                op, ks, log = _ready({"MORI_V2_SDMA_COMBINE": combine})
                rows = op.cfg.effective_max_recv
                recv = torch.arange(rows * 8, dtype=torch.float32).view(rows, 8)
                op.recv_weights = lambda recv=recv: recv
                self.dispatch(op, ks, weights=torch.ones(4, 8))
                log.clear()
                self.combine(op, ks, want_weights=True)
                self.assertEqual(_names(log), want)
                # The fold reads a copy of the delivered weights.
                staged = op._v2sdma_fold_weights
                self.assertTrue(torch.equal(staged, recv))
                self.assertNotEqual(staged.data_ptr(), recv.data_ptr())
                for *_, args in log:
                    self.assertEqual(args["weightsBuf"], staged.data_ptr())

    def test_weight_fold_without_dispatched_weights(self):
        op, ks, log = _ready()
        rows = op.cfg.effective_max_recv
        op.recv_weights = lambda: torch.zeros(rows, 8)
        self.dispatch(op, ks)
        log.clear()
        # Launched, so the peers get this rank's replies; refused after it.
        self.combine(op, ks, want_weights=True)
        self.assertEqual(
            _names(log), [("combine_send_fold", 0), ("combine_recv_fold", 8)]
        )
        with self.assertRaisesRegex(ValueError, "carried no weights"):
            op._raise_after_launch()
        op._raise_after_launch()
        # A rank without tokens has nothing to fold.
        self.dispatch(op, ks, n=0)
        self.combine(op, ks, n=0, want_weights=True)
        self.assertIsNone(op._error_after_launch)


class StageOffPeerWrittenTest(unittest.TestCase):
    """A combine input peers may overwrite moves to combine_in_view() first (v2_sdma and
    compact reserve share the helper)."""

    @staticmethod
    def op(name, region):
        op = _op()
        op.cfg = _cfg(hidden_dim=64)
        nbytes = region.numel() * region.element_size()
        op.arena = _Arena({name: (region.data_ptr(), nbytes)})
        staging = torch.zeros(16, 64, dtype=torch.bfloat16)
        op.combine_in_view = lambda: staging
        return op, staging

    @staticmethod
    def buffer():
        return torch.arange(64 * 64, dtype=torch.float32).view(64, 64).bfloat16()

    def test_inputs_peers_write_move_out(self):
        buf = self.buffer()
        for name in EpDispatchCombineOpHip._PEER_WRITTEN_VIEWS:
            op, staging = self.op(name, buf[16:32])
            for rows in (slice(18, 21), slice(10, 17), slice(31, 40), slice(16, 32)):
                with self.subTest(region=name, rows=rows):
                    src = buf[rows]
                    got = op._stage_off_peer_written(src)
                    self.assertEqual(got.data_ptr(), staging.data_ptr())
                    self.assertEqual(tuple(got.shape), tuple(src.shape))
                    self.assertTrue(torch.equal(got, src))

    def test_no_copy_returns_the_view(self):
        buf = self.buffer()
        op, staging = self.op("inter_dispatch_out", buf[16:32])
        got = op._stage_off_peer_written(buf[18:21], copy=False)
        self.assertEqual(got.data_ptr(), staging.data_ptr())
        self.assertEqual(tuple(got.shape), (3, 64))
        self.assertEqual(int(torch.count_nonzero(staging)), 0)

    def test_other_inputs_stay_in_place(self):
        buf = self.buffer()
        op, _ = self.op("inter_dispatch_out", buf[16:32])
        # Touching the region's edges, empty, or elsewhere in memory.
        for src in (buf[0:16], buf[32:40], buf[20:20], torch.zeros(4, 64)):
            with self.subTest(shape=tuple(src.shape)):
                self.assertIs(op._stage_off_peer_written(src), src)
        # A region peers do not write.
        op, _ = self.op("inter_combine_out", buf[16:32])
        src = buf[18:21]
        self.assertIs(op._stage_off_peer_written(src), src)

    def test_combine_in_view_is_local(self):
        op, _, _ = _ready()
        with _no_gpu():
            view = op.combine_in_view()
        self.assertEqual(
            tuple(view.shape), (op.cfg.effective_max_recv, op.cfg.hidden_dim)
        )
        self.assertEqual(view.dtype, op.cfg.combine_dtype)
        self.assertEqual(view.device, op.dev)
        self.assertIs(op.combine_in_view(), view)
        self.assertEqual(op._combine_inp_ptr(), view.data_ptr())


class V2SdmaRoundTripTest(unittest.TestCase):
    """The base's dispatch()/combine() over the v2_sdma kernels, fake plans."""

    def test_round_trip(self):
        op, _, log = _ready({"MORI_V2_SDMA_COMBINE": "pair"})
        hidden = op.cfg.hidden_dim
        x = torch.zeros(4, hidden, dtype=torch.bfloat16)
        w = torch.ones(4, 8)
        idx = torch.zeros(4, 8, dtype=torch.int32)
        y = torch.zeros(16, hidden, dtype=torch.bfloat16)
        not_now = "is not valid here"
        with _no_gpu():
            *views, handle = op.dispatch(
                x, w, None, idx, return_routing=True, max_num_inp_token_across_ranks=96
            )
            self.assertEqual(_names(log), [("dispatch", 0)])
            self.assertEqual(log[-1][3]["segStride"], 96)
            self.assertIs(handle.disp_dest_tok_id_map, op.routing_dest_map)
            self.assertEqual(handle.max_num_inp_token_across_ranks, 96)
            self.assertEqual(tuple(views[0].shape), (op.cfg.effective_max_recv, hidden))
            self.assertIsNone(views[2])
            self.assertEqual(op._asyncll_state, "dispatched")
            # Each dispatch pairs with the next combine.
            with self.assertRaisesRegex(RuntimeError, not_now):
                op.dispatch(x, w, None, idx)
            self.assertEqual(len(log), 1)
            out, outw = op.combine(y, routing=handle)
            self.assertEqual(_names(log)[1:], _PAIR)
            self.assertEqual(log[-1][3]["segStride"], 96)
            self.assertEqual(log[-1][3]["tokenIndices"], 0)
            self.assertEqual(tuple(out.shape), (4, hidden))
            self.assertIsNone(outw)
            self.assertEqual(op._asyncll_state, "idle")
            with self.assertRaisesRegex(RuntimeError, not_now):
                op.combine(y, routing=handle)
            # A replay without a peak hints the capacity.
            op.dispatch(x, w, None, idx, routing=handle)
            self.assertEqual(log[-1][0], "dispatch/replay")
            self.assertEqual(log[-1][3]["segStride"], 128)
            op.combine(y, routing=handle)
            self.assertEqual(log[-1][3]["segStride"], 128)
            # After reset() the handle has nothing to replay.
            op.reset()
            n = len(log)
            with self.assertRaisesRegex(ValueError, "v2_sdma replays only the routing"):
                op.dispatch(x, w, None, idx, routing=handle)
            # Refused before the launch: the state and the hint stay.
            with self.assertRaisesRegex(NotImplementedError, "no segmented dispatch"):
                op.dispatch(x, w, None, idx, segment_stride=8)
            with self.assertRaisesRegex(ValueError, "snapshot=True does not apply"):
                op.dispatch(x, w, None, idx, return_routing=True, snapshot=True)
            self.assertEqual(op._asyncll_state, "idle")
            self.assertEqual(op._v2sdma_hint, 128)
            self.assertEqual(len(log), n)

    def test_split_api_is_refused(self):
        op, _, log = _ready()
        x = object()
        calls = (
            ("dispatch_send", (x, None, None, x), {}),
            ("dispatch_recv", (), {}),
            ("combine_send", (x,), {"routing": None}),
            ("combine_recv", (), {}),
        )
        for state in ("idle", "dispatched"):
            for name, args, kwargs in calls:
                op._asyncll_state = state
                with (
                    self.subTest(state=state, call=name),
                    self.assertRaises((NotImplementedError, RuntimeError)),
                ):
                    getattr(op, name)(*args, **kwargs)
                self.assertEqual(op._asyncll_state, state)
        self.assertEqual(log, [])


class PairedRoundsGuardTest(unittest.TestCase):
    """The base's call-order guard follows KernelSet.paired_rounds."""

    @staticmethod
    def op(paired):
        op, _, _ = _ready()
        op._kernels = KernelSet(dispatch={}, combine={}, paired_rounds=paired)
        op.calls = []
        op._dispatch_impl = lambda *a, **k: op.calls.append("dispatch")
        op._combine_impl = lambda *a, **k: op.calls.append("combine")
        return op

    def test_armed_by_paired_rounds(self):
        op, x = self.op(True), object()
        op.dispatch(x, None, None, x)
        with self.assertRaisesRegex(
            RuntimeError,
            re.escape("dispatch() is not valid here: this op is 'dispatched'"),
        ):
            op.dispatch(x, None, None, x)
        op.combine(x, routing=None)
        with self.assertRaisesRegex(RuntimeError, re.escape("combine() is not valid")):
            op.combine(x, routing=None)
        op.dispatch(x, None, None, x)
        # reset() is the way out.
        with _no_gpu():
            op.reset()
        self.assertEqual(op._asyncll_state, "idle")
        op.dispatch(x, None, None, x)
        self.assertEqual(op.calls, ["dispatch", "combine", "dispatch", "dispatch"])

    def test_not_armed_otherwise(self):
        op, x = self.op(False), object()
        for _ in range(2):
            op.dispatch(x, None, None, x)
        for _ in range(2):
            op.combine(x, routing=None)
        self.assertEqual(op.calls, ["dispatch", "dispatch", "combine", "combine"])

    def test_snapshot_refused(self):
        op, _, _ = _ready()
        op._kernels = KernelSet(dispatch={}, combine={}, paired_rounds=True)
        x = object()
        with self.assertRaisesRegex(
            ValueError,
            re.escape("snapshot=True does not apply to async_ll or v2_sdma"),
        ):
            op.dispatch(x, None, None, x, return_routing=True, snapshot=True)
        self.assertEqual(op._asyncll_state, "idle")


class V2SdmaArenaTest(unittest.TestCase):
    _NAMES = [
        "inter_combine_inp",
        "inter_staging",
        "inter_dispatch_out",
        "inter_combine_out",
        "dispatch_out_weights",
        "combine_out_weights",
        "out_indices",
        "recv_token_num",
        "disp_tok_id_to_src_tok_id",
        "cross_device_barrier",
    ]

    def test_region_names(self):
        plain = [name for name, _ in v2sdma_regions(_cfg())]
        self.assertEqual(plain, self._NAMES + ["send_count"])
        scaled = [
            name for name, _ in v2sdma_regions(_cfg(scale_dim=56, scale_type_size=4))
        ]
        self.assertEqual(scaled, self._NAMES + ["out_scales", "send_count"])
        # No AsyncLL landing (peers write packed regions); combine_in_view() is local.
        for gone in (
            "inter_dispatch_inp",
            "inp_weights",
            "inter_combine_staging",
            "inter_dispatch_staging",
        ):
            self.assertNotIn(gone, scaled)

    def test_region_sizes(self):
        cfg = _cfg(
            dispatch_data_type=torch.float8_e4m3fn,
            combine_data_type=torch.bfloat16,
            scale_dim=56,
            scale_type_size=4,
            max_total_recv_tokens=100,
        )
        w, m, topk, hidden = 8, 128, 8, 7168
        slots, recv = w * m, cfg.effective_max_recv
        self.assertEqual(recv, 104)
        size = dict(v2sdma_regions(cfg))
        # SyncWeightLanding: the fold's rows after slots replies at the hidden stride.
        landing = slots * hidden * cfg.max_token_type_size
        self.assertEqual(size["inter_combine_inp"], landing + slots * topk * 4)
        self.assertGreaterEqual(
            size["inter_staging"], v2sdma_staging_layout(cfg)["bytes"]
        )
        self.assertEqual(size["inter_dispatch_out"], recv * cfg.token_nbytes)
        self.assertEqual(size["out_scales"], recv * 56 * 4)
        self.assertEqual(
            size["inter_combine_out"], m * hidden * cfg.max_token_type_size
        )
        self.assertEqual(size["combine_out_weights"], m * topk * 4)
        self.assertEqual(size["send_count"], v2sdma_words(w)["words"] * 8)
        # Epochs at u64 [0, W); [W, 2W) and [4W] reserved.
        self.assertGreaterEqual(size["cross_device_barrier"], (4 * w + 1) * 8)
        # RecvCountSlot: one u64 per source.
        self.assertEqual(size["recv_token_num"], w * 8)
        self.assertGreaterEqual(size["disp_tok_id_to_src_tok_id"], recv * 4)

    def test_views_fit_their_regions(self):
        for overrides in (
            {},
            dict(data_type=torch.float32),
            dict(
                dispatch_data_type=torch.float8_e4m3fn,
                combine_data_type=torch.bfloat16,
                scale_dim=56,
                scale_type_size=4,
            ),
            dict(max_total_recv_tokens=100, scale_dim=4, scale_type_size=1),
        ):
            with self.subTest(overrides=overrides):
                op = _op()
                op.cfg = cfg = _cfg(**overrides)
                size = dict(op._regions(cfg))
                recv, topk = cfg.effective_max_recv, cfg.num_experts_per_token
                need = {
                    "disp_out": recv * cfg.token_nbytes,
                    "out_wts": recv * topk * 4,
                    "out_idx": recv * topk * 4,
                    "recv_to_src_token": recv * 4,
                }
                if cfg.scale_dim:
                    row = cfg.scale_dim * cfg.scale_type_size
                    self.assertEqual(op.scale_stride_bytes(), row)
                    need["out_scales"] = recv * row
                else:
                    self.assertEqual(op.scale_stride_bytes(), 0)
                for view, nbytes in need.items():
                    self.assertGreaterEqual(size[op._region(view)], nbytes, view)
                self.assertEqual(op._describe(cfg), ((), ()))

    def test_words_mirror_the_kernel_slots(self):
        self.assertEqual(
            v2sdma_words(8),
            {
                "rows": 0,
                "errors": 8,
                "base": 10,
                "place": 18,
                "tag": 26,
                "counter": 64,
                "progress": 96,
                "trigger2": 100,
                "reserved": 104,
                "mark": 108,
                "marktag": 112,
                "words": 113,
            },
        )
        for w in (1, 2, 3, 4, 7, 8, 16, 64):
            with self.subTest(w=w):
                words = v2sdma_words(w)
                half = (w + 1) // 2
                # RowsSlot, ErrSlot, ReserveBaseSlot, ReservePlaceSlot, ReserveTagSlot.
                self.assertEqual(
                    [words[k] for k in ("rows", "errors", "base", "place", "tag")],
                    [0, w, w + 2, 2 * w + 2, 3 * w + 2],
                )
                # ReserveCounterSlot: past the tags, alone on a 256 B line.
                counter = (4 * w + 2 + 31) // 32 * 32 * 8
                self.assertEqual(words["counter"] * 8, counter)
                self.assertEqual(counter % 256, 0)
                self.assertGreaterEqual(counter, (4 * w + 2) * 8)
                # SyncWordsSlot(which, src): counter + 256 B + which * half u64 + src u32.
                names = ("progress", "trigger2", "reserved", "mark")
                for which, name in enumerate(names):
                    start = counter + 256 + which * half * 8
                    self.assertEqual(words[name] * 8, start)
                    self.assertLessEqual(start + 4 * w, (words[name] + half) * 8)
                # MarkTagSlot: SyncWordsSlot(4, 0).
                self.assertEqual(words["marktag"] * 8, counter + 256 + 4 * half * 8)
                self.assertEqual(words["words"], words["marktag"] + 1)

    def test_staging_layout_mirrors_the_kernel(self):
        for overrides in (
            {},
            dict(scale_dim=56, scale_type_size=4),
            dict(
                num_experts_per_token=5,
                max_num_inp_token_per_rank=100,
                scale_dim=7,
                scale_type_size=4,
            ),
            dict(world_size=6),
        ):
            with self.subTest(overrides=overrides):
                cfg = _cfg(**overrides)
                rows = cfg.world_size * cfg.max_num_inp_token_per_rank
                topk = cfg.num_experts_per_token
                # StagingLayoutOf: index, weight, scale, source-token blocks.
                weight = _align(rows * topk * 4)
                scale = _align(weight + rows * topk * 4)
                src_tok = _align(scale + rows * cfg.scale_dim * cfg.scale_type_size)
                lay = v2sdma_staging_layout(cfg)
                self.assertEqual(
                    lay,
                    {
                        "index": 0,
                        "weight": weight,
                        "scale": scale,
                        "src_tok": src_tok,
                        "bytes": src_tok + rows * 4,
                    },
                )
                for key in ("index", "weight", "scale", "src_tok"):
                    self.assertEqual(lay[key] % 256, 0, key)
                size = dict(v2sdma_regions(cfg))["inter_staging"]
                self.assertGreaterEqual(size, lay["bytes"])
        lay = v2sdma_staging_layout(_cfg())
        self.assertEqual(
            (lay["weight"], lay["scale"], lay["bytes"]), (32768, 65536, 69632)
        )

    def test_per_rank_vmm(self):
        cfg = _cfg()
        one = v2sdma_per_rank_vmm(cfg)
        self.assertEqual(one % (2 << 20), 0)
        # The packed arena plus the device communicator's window.
        self.assertGreaterEqual(one - (256 << 20), _packed_arena(cfg).total)
        self.assertEqual(
            [v2sdma_per_rank_vmm(cfg, n) for n in (1, 2, 3)], [one, 2 * one, 3 * one]
        )
        bigger = v2sdma_per_rank_vmm(_cfg(max_num_inp_token_per_rank=1024))
        self.assertGreater(bigger, one)
        # The op-level entry point, on the backend the constructor picks (hip).
        with patch.dict(os.environ, {"MORI_V2_KERNEL_BACKEND": "flydsl"}):
            self.assertEqual(dcop.EpDispatchCombineOp.per_rank_vmm(cfg, 2), 2 * one)


class V2SdmaWordViewTest(unittest.TestCase):
    def test_views_address_the_words(self):
        op = _op()
        op.cfg = _cfg()
        op.arena = _packed_arena(op.cfg)
        op._views = {}
        words, base = v2sdma_words(8), op.arena.local_ptr("send_count")
        seen = []

        def fake(ptr, shape, dtype):
            seen.append((ptr, tuple(shape), dtype))
            return torch.full(shape, 3, dtype=dtype)

        with patch.object(hip_backend, "from_gpu_ptr", fake):
            self.assertEqual(op.hint_mismatches(), 3)
            self.assertEqual(seen, [(base + words["errors"] * 8, (2,), torch.int64)])
            op._v2sdma_word_view("errors")
            self.assertEqual(len(seen), 1)  # cached
            for name, n, dtype in (
                ("rows", 8, torch.int64),
                ("base", 8, torch.int64),
                ("place", 8, torch.int64),
                ("tag", 8, torch.int64),
                ("counter", 1, torch.int64),
                ("progress", 8, torch.int32),
                ("trigger2", 8, torch.int32),
                ("mark", 8, torch.int32),
            ):
                with self.subTest(name=name):
                    op._v2sdma_word_view(name)
                    ptr, shape, got = seen[-1]
                    self.assertEqual(
                        (ptr, shape, got), (base + words[name] * 8, (n,), dtype)
                    )
                    end = ptr - base + n * dtype.itemsize
                    self.assertLessEqual(end, op.arena.size("send_count"))

    def test_other_ops_have_none(self):
        op = object.__new__(EpDispatchCombineOpHip)
        self.assertEqual(op.hint_mismatches(), 0)
        op._v2sdma = False
        with self.assertRaisesRegex(ValueError, "needs v2_sdma=True"):
            op._v2sdma_word_view("errors")


class V2SdmaQueueOffsetTest(unittest.TestCase):
    _DEV = 7300

    def tearDown(self):
        for dev in range(self._DEV, self._DEV + 10):
            hip_backend._ASYNCLL_QUEUE_OFFSET_USERS.pop(dev, None)

    def users(self, dev):
        return dict(hip_backend._ASYNCLL_QUEUE_OFFSET_USERS[dev])

    def test_step(self):
        take = hip_backend._take_sdma_queue_offset
        give = hip_backend._give_back_sdma_queue_offset
        pair = (-1, 0, 1)
        for i, (queues, step, span, want) in enumerate(
            (
                # Each op's pair is apart from every earlier one's while there are any.
                (8, 2, pair, [0, 4, 2, 6, 0]),
                (6, 2, pair, [0, 2, 4, 0]),
                (4, 2, pair, [0, 2, 0]),
                (8, 1, (0,), [0, 1, 2, 3, 4]),
                (2, 1, (0,), [0, 1, 0]),
            )
        ):
            with self.subTest(queues=queues, step=step):
                dev = self._DEV + i
                got = [take(dev, queues, step=step, span=span) for _ in want]
                self.assertEqual([o for o, _ in got], want)
                for o, held in got:
                    self.assertEqual(
                        held, tuple(sorted({(o + d) % queues for d in span}))
                    )
                    give(dev, held)
                self.assertEqual(self.users(dev), {})
        # AsyncLL alone, at the default step and span: round-robin offsets.
        dev = self._DEV + 9
        self.assertEqual([take(dev, 4)[0] for _ in range(5)], [0, 1, 2, 3, 0])

    def test_asyncll_keeps_off_a_v2_sdma_pair(self):
        def queue(n, dest, offset, paired):
            q = (dest + offset) % n
            return q & ~1 if paired else q

        take = hip_backend._take_sdma_queue_offset
        dev = self._DEV + 8
        v2sdma, _ = take(dev, 8, step=2, span=(-1, 0, 1))
        asyncll = [take(dev, 8)[0] for _ in range(5)]
        self.assertEqual((v2sdma, asyncll), (0, [2, 3, 4, 5, 6]))
        for dest in range(8):
            pair = {queue(8, dest, v2sdma, True), queue(8, dest, v2sdma, True) + 1}
            for o in asyncll:
                self.assertNotIn(queue(8, dest, o, False), pair, (dest, o))

    def test_queue_count_is_what_the_kernels_use(self):
        count = hip_backend._v2sdma_sdma_queues
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(count(None, False), 2)  # q and q ^ 1
            self.assertEqual(count(None, True), 4)  # a pair per own-queue op
            self.assertEqual(count("mi308x", True), 3)  # the part's cap
        for env, want in (("6", 6), ("12", 8), ("0", 2), ("x", 2)):
            with patch.dict(os.environ, {"MORI_SDMA_NUM_CHANNELS": env}, clear=True):
                self.assertEqual(count(None, False), want, env)
                # The config's count wins over the env and the part's cap.
                self.assertEqual(count("mi308x", True, 5), 5, env)

    def test_even_offsets_keep_pairs_apart(self):
        def queue(n, dest, offset):
            # QueueForPe: the even channel of (dest + offset) % n, n even.
            q = (dest + offset) % n
            return q & ~1 if n % 2 == 0 else q

        take = hip_backend._take_sdma_queue_offset
        offsets = [take(self._DEV, 8, step=2, span=(-1, 0, 1))[0] for _ in range(4)]
        for dest in range(8):
            self.assertEqual(len({queue(8, dest, o) for o in offsets}), 4, dest)
        # Odd offsets would put two ops on one pair.
        self.assertLess(len({queue(8, 0, o) for o in range(4)}), 4)

    def test_own_queue_takes_an_offset(self):
        def make(own, queues, dev):
            op = _op(device=dev)
            op._dev_comm = SimpleNamespace(sdma_num_queue=queues, close=lambda: None)
            op._plans = []
            op._v2sdma_take_queue_offset(_cfg(v2_sdma_own_queue=own))
            return op

        for i, (own, queues, want, holds) in enumerate(
            (
                (False, 8, [0, 0], False),
                (True, 1, [0, 0], False),
                (True, 2, [0, 0, 0], True),
                (True, 3, [0, 1, 2], True),
                (True, 6, [0, 2, 4, 0], True),
                (True, 8, [0, 4, 2, 6], True),
            )
        ):
            with self.subTest(own=own, queues=queues):
                dev = self._DEV + i
                ops = [make(own, queues, dev) for _ in want]
                self.assertEqual([op._sdma_queue_offset for op in ops], want)
                self.assertEqual({op._holds_sdma_queue_offset for op in ops}, {holds})
                # close() gives the offsets back.
                for op in ops:
                    op._close_backend()
                self.assertEqual(self.users(dev), {})


if __name__ == "__main__":
    unittest.main()
