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
"""The SGLang plugin ``mori.integrations.sglang.minimax_h3``.

- On the CPU: the qkv weight's regrouping, which calls take which path, that the
  plugin registers nothing unless ``MORI_H3_FUSED=1``, and the packed-sequence
  alignment.
- With SGLang installed (the CI image has none, so these skip there): the names and
  the code the plugin relies on, and SGLang's own plugin loader picking it up.
- On 8 GPUs: the fused path, through the plugin's dispatch, against a torch reference
  of SGLang's Ulysses attention, with stand-ins for SGLang's pieces
  (``sglang_minimax_h3_worker.py``).
"""

from __future__ import annotations

import collections
import importlib
import importlib.metadata as md
import inspect
import json
import os
import pathlib
import sys
import time
import types
from types import SimpleNamespace

import pytest

from ..cco import kfd_settle

torch = pytest.importorskip("torch")

from mori.integrations.sglang import minimax_h3 as h3  # noqa: E402

GROUP = "sglang.multimodal_gen.plugins"
PLUGINS_MODULE = "sglang.multimodal_gen.runtime.platforms.plugins"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("sglang_minimax_h3_worker.py")
WORLD = 8


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """Every test starts with the plugin off and nothing counted."""
    for name in (
        "MORI_H3_FUSED",
        "MORI_H3_ALIGN",
        "MORI_H3_ALLOW_UNVALIDATED",
        "MORI_H3_M_MAX",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(h3, "_COUNTS", {"fused": 0, "fallback": 0})
    monkeypatch.setattr(h3, "_FALLBACK_REASONS", {})
    monkeypatch.setattr(h3, "_SOURCE_CHECKS", {})


# ---- the qkv weight -------------------------------------------------------------


def test_qkv_weight_puts_each_ranks_q_k_v_in_its_column_shard():
    ws, heads, hd, hidden = 4, 8, 2, 3
    inner = heads * hd
    shard = inner // ws  # rows of q (and of k, v) per rank
    w = torch.arange(3 * inner * hidden, dtype=torch.float32).view(3 * inner, hidden)
    attn = SimpleNamespace(qkv_proj=SimpleNamespace(weight=w))
    perm = h3._qkv_weight(attn, ws)
    for r in range(ws):
        block = perm[r * 3 * shard : (r + 1) * 3 * shard]
        for j in range(3):  # q, k, v
            want = w[j * inner + r * shard : j * inner + (r + 1) * shard]
            assert torch.equal(block[j * shard : (j + 1) * shard], want), (r, j)
    assert h3._qkv_weight(attn, ws) is perm
    with torch.no_grad():
        w.add_(1)  # in place: the same storage, a new version
    assert torch.equal(h3._qkv_weight(attn, ws), perm + 1)


def test_qkv_weight_made_under_inference_mode():
    """An inference tensor has no version counter; the weight is cached by its
    storage alone."""
    with torch.inference_mode():
        w = torch.arange(48, dtype=torch.float32).view(48, 1)
    attn = SimpleNamespace(qkv_proj=SimpleNamespace(weight=w))
    perm = h3._qkv_weight(attn, 4)
    assert h3._qkv_weight(attn, 4) is perm
    assert torch.equal(perm[:4].flatten(), torch.tensor([0.0, 1, 2, 3]))


# ---- which path a call takes ----------------------------------------------------


def _attn(**over):
    def lin(n, k, dtype=torch.bfloat16):
        return SimpleNamespace(weight=torch.zeros(n, k, dtype=dtype), bias=None)

    attn = SimpleNamespace(
        qkv_proj=lin(3 * 256, 128),
        out_proj=lin(128, 256),
        num_heads=2,
        head_dim=128,
        hybrid=None,
        tp_size=1,
        bcg_breakpoint=False,
        prefix="blocks.0.attn",
        _attention_backend_enum=SimpleNamespace(name="AITER"),
    )
    for k, v in over.items():
        setattr(attn, k, v)
    return attn


def _stand_in_module():
    mod = types.ModuleType("h3_stand_in")
    mod._minimax_h3_bind_attention_backend = lambda attn, dtype: None
    mod.is_in_breakable_cuda_graph = lambda: False
    return mod


KW = dict(rope_cache=("cos_sin", "positions"), cu_seqlens="cu", max_seqlen=8)
ULYSSES = dict(KW, ulysses_active=True)
X = torch.zeros(256, 128, dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "env, attn_over, kw, x, why",
    [
        ({}, {}, ULYSSES, X, "disabled"),
        ({"MORI_H3_FUSED": "0"}, {}, ULYSSES, X, "disabled"),
        ({"MORI_H3_FUSED": "1"}, {}, KW, X, "not ulysses-only"),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            dict(ULYSSES, ring_active=True),
            X,
            "not ulysses-only",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            dict(ULYSSES, extra=1),
            X,
            "unexpected arguments ['extra']",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            dict(ULYSSES, x_prequant=("q", "s")),
            X,
            "prequantized input",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            dict(ULYSSES, rope_cache=None),
            X,
            "no rope cache",
        ),
        ({"MORI_H3_FUSED": "1"}, {"hybrid": object()}, ULYSSES, X, "hybrid attention"),
        ({"MORI_H3_FUSED": "1"}, {"tp_size": 2}, ULYSSES, X, "tp > 1"),
        (
            {"MORI_H3_FUSED": "1"},
            {"out_proj": SimpleNamespace(weight=torch.zeros(128, 256), bias=None)},
            ULYSSES,
            X,
            "weights not plain bf16",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {
                "qkv_proj": SimpleNamespace(
                    weight=torch.zeros(768, 128, dtype=torch.bfloat16),
                    quant_method=type("Fp8LinearMethod", (), {})(),
                )
            },
            ULYSSES,
            X,
            "quantized (Fp8LinearMethod)",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            ULYSSES,
            X.float(),
            "input not contiguous bf16 [M, hidden]",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            ULYSSES,
            X[:200],
            "M=200 not whole 128-row granules",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {"_attention_backend_enum": SimpleNamespace(name="VIDEO_SPARSE_ATTN_H3")},
            ULYSSES,
            X,
            "backend VIDEO_SPARSE_ATTN_H3",
        ),
        (
            {"MORI_H3_FUSED": "1"},
            {},
            ULYSSES,
            X,
            "not the validated source: " + ", ".join(h3.VALIDATED_SOURCES),
        ),
        (
            {"MORI_H3_FUSED": "1", "MORI_H3_ALLOW_UNVALIDATED": "1"},
            {},
            ULYSSES,
            X,
            None,
        ),
    ],
    ids=[
        "unset",
        "off",
        "no-ulysses",
        "ring",
        "extra-argument",
        "prequantized",
        "no-rope",
        "hybrid",
        "tp2",
        "fp32-weight",
        "fp8-linear",
        "fp32-input",
        "partial-granule",
        "sparse-backend",
        "unvalidated-source",
        "fused",
    ],
)
def test_why_not(monkeypatch, env, attn_over, kw, x, why):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert h3._why_not(_attn(**attn_over), _stand_in_module(), x, kw) == why


def test_m_max_covers_h3s_longest_request(monkeypatch):
    """The first fused call sizes the ops for H3's longest request over the Ulysses
    ranks, or for MORI_H3_M_MAX, or for its own M, whichever is largest. Once they
    are built, a larger M takes SGLang's path."""
    assert h3._m_max(4736, 8) == 14080
    assert h3._m_max(4736, 4) == 28160
    assert h3._m_max(20000, 8) == 20096
    monkeypatch.setenv("MORI_H3_M_MAX", "4000")
    assert h3._m_max(256, 8) == 4096
    for k in ("MORI_H3_FUSED", "MORI_H3_ALLOW_UNVALIDATED"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(h3, "_STATE", SimpleNamespace(m_max=128))
    why = h3._why_not(_attn(), _stand_in_module(), X, ULYSSES)
    assert why == "M=256 above the ops' m_max"


def test_sglangs_path_gets_the_call_as_it_came(monkeypatch):
    calls = []

    def orig(attn, x, *args, **kwargs):
        calls.append((x, args, kwargs))
        return "sglang"

    attn, mod = _attn(), _stand_in_module()
    assert h3._dispatch(mod, orig, attn, X, **ULYSSES) == "sglang"
    monkeypatch.setenv("MORI_H3_FUSED", "1")
    assert h3._dispatch(mod, orig, attn, X, "pos", **ULYSSES) == "sglang"
    assert [(c[0] is X, c[1], c[2]) for c in calls] == [
        (True, (), ULYSSES),
        (True, ("pos",), ULYSSES),
    ]
    assert h3.counts()["fallback"] == 2
    assert h3.counts()["fallback_reasons"] == {
        "disabled": 1,
        "positional arguments": 1,
    }


# ---- registration and the packed-sequence alignment -----------------------------


class _Registry:
    def __init__(self):
        self.hooks = []

    def register(self, target, fn, type):
        self.hooks.append((target, fn, type))


def _stand_in_plugins(monkeypatch):
    reg = _Registry()
    mod = types.ModuleType(PLUGINS_MODULE)
    mod.HookRegistry = reg
    mod.HookType = SimpleNamespace(AROUND="around")
    monkeypatch.setitem(sys.modules, PLUGINS_MODULE, mod)
    return reg


@pytest.mark.parametrize("value", [None, "0", "off"])
def test_plugin_registers_nothing_unless_enabled(monkeypatch, value):
    reg = _stand_in_plugins(monkeypatch)
    if value is not None:
        monkeypatch.setenv("MORI_H3_FUSED", value)
    h3.sglang_plugin()
    assert reg.hooks == []


def test_plugin_hooks_the_forward_and_the_packers_when_enabled(monkeypatch):
    reg = _stand_in_plugins(monkeypatch)
    monkeypatch.setenv("MORI_H3_FUSED", "1")
    h3.sglang_plugin()
    assert reg.hooks == [
        (h3.FORWARD_TARGET, h3._around_forward, "around"),
        *[(t, h3._around_packer, "around") for t in h3.PACKER_TARGETS],
    ]


def test_packer_hook_sets_the_alignment_its_module_reads(monkeypatch):
    mod = types.ModuleType("h3_packed_sequence_stand_in")
    exec(  # a builder that reads the module constant at call time, as H3's do
        f"def build(used):\n"
        f"    return -(-used // {h3.ALIGN_NAME}) * {h3.ALIGN_NAME}\n",
        mod.__dict__,
    )
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    # H3 pads to 64; 28735 used rows are 28736 at 64, 29696 at 1024, 30720 at 2048.
    for env, align, rows in (
        (None, 1024, 29696),
        ("2048", 2048, 30720),
        ("0", 64, 28736),
    ):
        setattr(mod, h3.ALIGN_NAME, 64)
        if env is not None:
            monkeypatch.setenv("MORI_H3_ALIGN", env)
        assert h3._around_packer(mod.build, 28735) == rows, env
        assert getattr(mod, h3.ALIGN_NAME) == align, env


def test_the_wheel_declares_the_entry_point():
    try:
        dist = md.distribution("amd_mori")
    except md.PackageNotFoundError:
        pytest.skip("mori is not installed as a distribution")
    eps = [ep for ep in dist.entry_points if ep.group == GROUP]
    assert [(ep.name, ep.value) for ep in eps] == [
        ("mori_h3", "mori.integrations.sglang.minimax_h3:sglang_plugin")
    ]
    assert eps[0].load() is h3.sglang_plugin


# ---- what the plugin relies on in SGLang ----------------------------------------


@pytest.fixture(scope="module")
def sgl_h3():
    pytest.importorskip("sglang.multimodal_gen")
    return importlib.import_module(h3.H3_MODULE)


def _resolve(target):
    mod, name = target.rsplit(".", 1)
    return inspect.unwrap(getattr(importlib.import_module(mod), name))


def _global_names(code):
    names = set(code.co_names)
    for c in code.co_consts:
        if inspect.iscode(c):
            names |= _global_names(c)
    return names


def test_sglang_forward_takes_the_arguments_the_hook_knows(sgl_h3):
    params = list(
        inspect.signature(
            inspect.unwrap(sgl_h3.MiniMaxH3Attention.forward)
        ).parameters.values()
    )
    assert [p.name for p in params[:2]] == ["self", "x"]
    assert all(p.kind is p.KEYWORD_ONLY for p in params[2:])
    assert {p.name for p in params[2:]} == h3.FORWARD_KWARGS


def test_sglang_h3_attention_is_the_validated_code(sgl_h3):
    def digest(path):
        obj = sgl_h3
        for name in path.split("."):
            obj = getattr(obj, name, None)
        return obj and h3._digest_or_none(obj)

    now = {path: digest(path) for path in h3.VALIDATED_SOURCES}
    assert now == h3.VALIDATED_SOURCES, (
        "SGLang's H3 attention changed: compare the fused path with it "
        "(MORI_H3_CHECK) and then update VALIDATED_SOURCES"
    )
    assert h3.unvalidated_sources(sgl_h3) == []


def test_sglang_aiter_call_is_the_one_repeated_in_place(sgl_h3):
    backend = pytest.importorskip(
        "sglang.multimodal_gen.runtime.layers.attention.backends.aiter"
    )
    impl = backend.AITerImpl
    assert h3.source_digest(impl.forward_varlen) == h3.AITER_FORWARD_VARLEN_SOURCE
    assert isinstance(backend.AITER_BF16_CVT_MODE, int)


def test_sglang_names_the_plugin_reads(sgl_h3):
    for name in (
        "_apply_qk_norm_rope",
        "_minimax_h3_bind_attention_backend",
        "is_in_breakable_cuda_graph",
    ):
        assert callable(getattr(sgl_h3, name)), name
    assert list(inspect.signature(sgl_h3._apply_qk_norm_rope).parameters) == [
        "q",
        "k",
        "q_norm",
        "k_norm",
        "head_dim",
        "cos_sin_cache",
        "positions",
    ]
    from sglang.multimodal_gen.runtime.distributed import parallel_state

    assert callable(parallel_state.get_sp_group)
    plugins = importlib.import_module(PLUGINS_MODULE)
    assert callable(plugins.HookRegistry.register)
    assert plugins.HookType.AROUND


def test_sglang_packers_read_the_alignment_at_call_time(sgl_h3):
    for target in h3.PACKER_TARGETS:
        fn = _resolve(target)
        assert isinstance(getattr(sys.modules[fn.__module__], h3.ALIGN_NAME), int)
        assert h3.ALIGN_NAME in _global_names(fn.__code__), target


def test_longest_sequence_is_h3s_longest_request(monkeypatch, sgl_h3):
    """LONGEST_SEQUENCE, which sizes the ops by default, is what H3's own packer
    builds for its longest request at 1344x768: the longest duration, both
    keyframes, and up to 1562 text tokens, at the plugin's alignment."""
    stages = h3.PACKER_TARGETS[0].rsplit(".", 2)[0]
    ps = importlib.import_module(f"{stages}.packed_sequence")
    tr = importlib.import_module(f"{stages}.time_request")
    const = importlib.import_module(f"{stages}.constants")
    monkeypatch.setattr(ps, h3.ALIGN_NAME, h3.DEFAULT_ALIGN)
    fps = const.MINIMAX_H3_SUPPORTED_FPS
    frames = tr.minimax_h3_align_frame_count(
        round(const.MINIMAX_H3_MAX_DURATION_SECONDS * fps)
    )

    def seq_len(text_len):
        return ps.minimax_h3_packed_sequence(
            text_len=text_len,
            latent_t=tr.minimax_h3_video_latent_t(frames),
            latent_h=768 // 16,
            latent_w=1344 // 16,
            audio_t=tr.minimax_h3_audio_latent_t(frames / fps),
            include_keyframe_cond=True,
            keyframe_frame_indices=list(
                max(ps.MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES, key=len)
            ),
            frame_count=frames,
        )["seq_len"]

    assert seq_len(1562) == h3.LONGEST_SEQUENCE < seq_len(1563)


def test_sglangs_loader_registers_the_plugin_only_when_enabled(monkeypatch, sgl_h3):
    try:
        md.distribution("amd_mori")
    except md.PackageNotFoundError:
        pytest.skip("mori is not installed as a distribution")
    plugins = importlib.import_module(PLUGINS_MODULE)
    reset = getattr(plugins, "_reset_lifecycle_for_tests", None)
    if reset is None:
        pytest.skip("this SGLang has no _reset_lifecycle_for_tests")
    monkeypatch.setenv("SGLANG_PLUGINS", "mori_h3")
    monkeypatch.setattr(plugins.HookRegistry, "_hooks", collections.defaultdict(list))
    try:
        for on, want in (
            (False, set()),
            (True, {h3.FORWARD_TARGET, *h3.PACKER_TARGETS}),
        ):
            if on:
                monkeypatch.setenv("MORI_H3_FUSED", "1")
            reset()
            plugins.HookRegistry._hooks.clear()
            plugins.load_plugins()
            assert set(plugins.HookRegistry._hooks) == want, on
    finally:
        reset()


# ---- the fused path on 8 GPUs ---------------------------------------------------

#: SDMA queues of the previous 8-rank launch are not always back at once
#: (anvil.cpp); as in tests/python/cco, the one failure worth a retry.
_QUEUE_EXHAUSTED = "anvil.cpp"


def _launch(last: bool):
    env = dict(os.environ)
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={WORLD}",
            str(WORKER),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    output = result.stdout + result.stderr
    if result.returncode != 0:
        if _QUEUE_EXHAUSTED in output and not last:
            return None
        raise AssertionError(output[-4000:])
    lines = [ln for ln in output.splitlines() if ln.startswith("RESULT_JSON ")]
    assert len(lines) == 1, output[-4000:]
    return json.loads(lines[0].removeprefix("RESULT_JSON "))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)
def test_fused_path_matches_sglangs_ulysses_attention():
    """At two M, each with its own rope cache and packed segments: the fused output
    against the reference to bf16 GEMM rounding, the same bytes on a second call,
    and a call SGLang's path keeps (ring on) returned untouched. The control, the
    reference with each rank's RoPE rows reversed, must land far away."""
    pytest.importorskip("flydsl")
    rec = _launch(last=False)
    if rec is None:
        time.sleep(60)
        rec = _launch(last=True)
    bad = [(i, r) for i, r in enumerate(rec["ranks"]) if not r["ok"]]
    assert not bad, bad
