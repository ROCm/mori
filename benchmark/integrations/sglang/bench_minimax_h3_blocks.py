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
"""MiniMax-H3's DiT blocks as SGLang runs them (its own ``MiniMaxH3DiTBlock``), Ulysses
over the 8 GPUs of one node, random bf16 weights: SGLang's ROCm path against the same
blocks on the ``mori_h3`` plugin's fused qkv (``GemmA2AOp``) and o-projection
(``A2aGemmOp``). Needs SGLang with MiniMax-H3 and aiter.

    MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo torchrun --standalone --nproc_per_node=8 \\
        bench_minimax_h3_blocks.py --rows 4736 9216 13696 --blocks 50 --out r.jsonl

``--rows`` is this rank's row shard R, the packed sequence 8 * R rows, the last
``--pad`` of them trailing padding (cu_seqlens ``[0, used, S]``, as H3 packs it).
4736 / 9216 / 13696 rows are a 1344x768 t2va request of 5 / 10 / 15 s (H3's
longest) at Ulysses 8, with a prompt of a few hundred tokens. ``--blocks`` blocks
run back to back, as one DiT forward runs its 50; the same weights on every rank
(one seed per block), per-rank activations.

Per M:
  * check: one block on both paths from the same input; the attention output and
    the block output, relL2 against SGLang's path, max over ranks.
  * time: the stack, ``--iters`` times per path, paths interleaved, the ranks on a
    barrier before each; CUDA events around the stack on the compute stream; median
    per rank, max over ranks. Then the stack's output on both paths, relL2.
  * ``--noise-floor``: SGLang's path alone, from the input and from the input with
    a ``--noise-frac`` share of its elements moved one bf16 ulp: how much the stack
    amplifies a perturbation, to read the two paths' stack relL2 against.

``--install plugin`` loads ``mori_h3`` the way ``sglang generate``'s workers do:
SGLang's plugin loader finds the entry point mori's wheel installs, and applies its
hooks. The bench checks that every hook applied and builds one packed sequence with
H3's own builder to show the alignment hook at work. ``patch`` (default) calls
``minimax_h3.install``. Either way the paths are switched with ``MORI_H3_FUSED``.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from mori.integrations.sglang import minimax_h3 as mori_h3

BF16 = torch.bfloat16


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _init_block(block, seed: int) -> None:
    """The same weights on every rank: one generator per block, the parameters in
    name order. Linears ~ N(0, 1/fan_in); the AdaLN projection small, so that
    scale, shift and gate stay near 0.1; norms 1."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(block.named_parameters()):
            if (
                name.endswith("norm1.weight")
                or name.endswith("norm2.weight")
                or (name.endswith("q_norm.weight") or name.endswith("k_norm.weight"))
            ):
                p.fill_(1.0)
            elif name.endswith(".bias"):
                p.zero_()
            elif "adaln_proj" in name:
                p.copy_(
                    torch.randn(p.shape, generator=g, device="cuda")
                    * (0.1 / p.shape[-1] ** 0.5)
                )
            else:
                p.copy_(
                    torch.randn(p.shape, generator=g, device="cuda")
                    / p.shape[-1] ** 0.5
                )


def _inputs(
    mod, arch, rows: int, pad: int, ws: int, rank: int, used: int | None = None
):
    """This rank's hidden rows, AdaLN input and indices, rope cache, cu_seqlens.
    ``used`` fixes the real rows (the rest is the padding segment); else ``pad``."""
    s = ws * rows
    used = s - pad if used is None else used
    if not 0 < used <= s:
        raise ValueError(f"used={used} does not fit {ws} x {rows} rows")
    g = torch.Generator(device="cuda").manual_seed(77 + rank)
    x = torch.randn(rows, arch.hidden_size, generator=g, device="cuda").to(BF16)
    ga = torch.Generator(device="cuda").manual_seed(99)  # the same on every rank
    adaln_input = torch.randn(1, arch.time_embed_dim, generator=ga, device="cuda").to(
        BF16
    )
    # Token tags: text, then audio, then video, as H3 packs them (modality 0/1/2).
    i = torch.arange(rank * rows, (rank + 1) * rows, device="cuda")
    combined = torch.where(i < 256, 0, torch.where(i < 256 + 1024, 1, 2)).long()
    # A 3D (t, h, w) position per row: 24 x 38 patches a frame, as at 1344x768.
    gi = torch.arange(s, device="cuda", dtype=torch.float64)
    ids = torch.stack((gi // 912, (gi % 912) // 38, gi % 38), dim=-1)[None]
    rope = mod.MiniMaxH3Rope(arch.rope_inv_freq_len).cuda()
    rope.inv_freq.copy_(
        10000.0 ** (-torch.arange(0, 32, 2, device="cuda", dtype=torch.float32) / 32)
    )
    freqs = rope(ids[:, rank * rows : (rank + 1) * rows])
    rope_cache = (
        mod._rope_cos_sin_cache(freqs, dtype=BF16),
        torch.arange(rows, device="cuda", dtype=torch.long),
    )
    cu = torch.tensor([0, used, s], device="cuda", dtype=torch.int32)
    return dict(
        x=x,
        adaln_input=adaln_input,
        combined_indices=combined,
        rope_cache=rope_cache,
        cu_seqlens=cu,
        cu_seqlens_host=(0, used, s),
        max_seqlen=used,
    )


def _block_kwargs(inp):
    return dict(
        adaln_input=inp["adaln_input"],
        combined_indices=inp["combined_indices"],
        rope_cache=inp["rope_cache"],
        cu_seqlens=inp["cu_seqlens"],
        cu_seqlens_host=inp["cu_seqlens_host"],
        max_seqlen=inp["max_seqlen"],
        ulysses_active=True,
        ring_active=False,
    )


def _stack(blocks, inp, adaln):
    h = inp["x"].clone()
    kw = _block_kwargs(inp)
    for block, params in zip(blocks, adaln):
        h = block(h, adaln_params=params, **kw)
    return h


def _set_fused(on: bool) -> None:
    os.environ["MORI_H3_FUSED"] = "1" if on else "0"


def _nudge(x: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    """``x`` with a ``frac`` share of its elements one bf16 ulp larger in magnitude."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    mask = torch.rand(x.shape, generator=g, device="cuda") < frac
    return (x.view(torch.int16) + mask.to(torch.int16)).view(BF16)


def _install_plugin(mod) -> dict:
    """Load mori_h3 through SGLang's plugin path, as worker_bootstrap does; return
    where it came from and what the alignment hook did to one packed sequence."""
    os.environ.setdefault("SGLANG_PLUGINS", "mori_h3")
    os.environ["MORI_H3_FUSED"] = "1"  # the plugin registers nothing without it
    (ep,) = md.entry_points(group="sglang.multimodal_gen.plugins", name="mori_h3")
    from sglang.multimodal_gen.runtime.platforms import initialize_current_platform
    from sglang.multimodal_gen.runtime.platforms.plugins import (
        HookRegistry,
        apply_plugin_hooks,
        load_plugins,
    )

    initialize_current_platform()
    load_plugins()
    apply_plugin_hooks()
    targets = (mori_h3.FORWARD_TARGET, *mori_h3.PACKER_TARGETS)
    missing = [t for t in targets if t not in HookRegistry._patched]
    if missing:
        raise RuntimeError(f"mori_h3 plugin hooks not applied: {missing}")
    if getattr(mod.MiniMaxH3Attention.forward, "_mori_h3", False):
        raise RuntimeError("the class is patched directly too")
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        packed_sequence as ps,
    )

    before = getattr(ps, mori_h3.ALIGN_NAME)
    packed = ps.minimax_h3_packed_sequence(
        text_len=211,
        latent_t=31,
        latent_h=48,
        latent_w=76,
        audio_t=126,
        include_keyframe_cond=False,
    )
    used = int(packed["cu_seqlens"][1])
    return {
        "entry_point": f"{ep.value} ({ep.dist.name} {ep.dist.version})",
        "hooks": len(targets),
        "align_before": before,
        "align_after": getattr(ps, mori_h3.ALIGN_NAME),
        "example_used": used,
        "example_seq_len": int(packed["seq_len"]),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=[4736, 9216, 13696])
    p.add_argument("--blocks", type=int, default=50)
    p.add_argument("--pad", type=int, default=40)
    p.add_argument(
        "--used",
        type=int,
        default=None,
        help="real rows of the packed sequence at every --rows (overrides --pad)",
    )
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--out", default="")
    p.add_argument(
        "--attention-backend",
        default="aiter",
        help="SGLang's --attention-backend (H3 on ROCm runs aiter)",
    )
    p.add_argument("--install", choices=("patch", "plugin"), default="patch")
    p.add_argument("--noise-floor", action="store_true")
    p.add_argument("--noise-frac", type=float, default=3e-5)
    args = p.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_sp_group,
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as mod
    from sglang.multimodal_gen.runtime.server_args import set_global_server_args

    # The fields SGLang's attention selection reads, as its own unit tests set them
    # (test_moss_image_parallel.py): a full ServerArgs wants a model path.
    set_global_server_args(
        SimpleNamespace(
            attention_backend=args.attention_backend,
            attention_backend_config={},
            kv_gather_degree=1,
            sp_split_auto=False,
            enable_attention_backend_autotune=False,
            enable_cfg_parallel=False,
        )
    )
    ws = int(os.environ["WORLD_SIZE"])
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1, sp_size=ws, ulysses_degree=ws, ring_degree=1
    )
    sp = get_sp_group()
    rank = sp.ulysses_rank
    cpu = sp.cpu_group
    if args.install == "plugin":
        plugin = _install_plugin(mod)
        if rank == 0:
            print(f"plugin: {plugin}", flush=True)
    else:
        plugin = None
        mori_h3.install(mod)

    arch = MiniMaxH3DiTArchConfig()
    t0 = time.time()
    with torch.device("cuda"):
        blocks = [
            mod.MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{i}")
            for i in range(args.blocks)
        ]
    for i, b in enumerate(blocks):
        b.to(device="cuda")
        _init_block(b, 1000 + i)
        b.eval()
    torch.cuda.synchronize()
    if rank == 0:
        print(
            f"built {args.blocks} blocks in {time.time() - t0:.1f}s, "
            f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB",
            flush=True,
        )

    def maxr(v: float) -> float:
        t = torch.tensor([v], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=cpu)
        return t.item()

    out = []
    for rows in args.rows:
        inp = _inputs(mod, arch, rows, args.pad, ws, rank, args.used)
        with torch.no_grad():
            adaln = [b.adaln_proj(inp["adaln_input"]) for b in blocks]
            attn = blocks[0].attn
            kw = _block_kwargs(inp)
            # One block's attention and output on both paths, from the same input.
            h0 = mod._modulate_rmsnorm_scale_shift(
                inp["x"],
                blocks[0].norm1,
                adaln[0][0],
                adaln[0][1],
                inp["combined_indices"],
                dtype=BF16,
            )
            akw = {
                k: kw[k]
                for k in (
                    "rope_cache",
                    "cu_seqlens",
                    "cu_seqlens_host",
                    "max_seqlen",
                    "ulysses_active",
                    "ring_active",
                )
            }
            _set_fused(False)
            a_ref = attn(h0, **akw).clone()
            b_ref = blocks[0](inp["x"].clone(), adaln_params=adaln[0], **kw).clone()
            _set_fused(True)
            a_mori = attn(h0, **akw).clone()
            b_mori = blocks[0](inp["x"].clone(), adaln_params=adaln[0], **kw).clone()
            torch.cuda.synchronize()
            backend = attn._attention_backend_enum.name
            # The fused attention's in-place output against the copy into send.
            os.environ["MORI_H3_ATTN_OUT"] = "copy"
            a_copy = attn(h0, **akw).clone()
            os.environ.pop("MORI_H3_ATTN_OUT")
            torch.cuda.synchronize()
            check = {
                "attn_rel": maxr(_rel(a_mori, a_ref)),
                "block_rel": maxr(_rel(b_mori, b_ref)),
                "attn_inplace_vs_copy_equal": maxr(
                    0.0 if torch.equal(a_mori, a_copy) else 1.0
                )
                == 0.0,
            }
            del h0, a_ref, b_ref, a_mori, b_mori, a_copy

            # The stack, both paths interleaved.
            times = {"sglang": [], "mori": []}
            outs = {}
            for it in range(args.warmup + args.iters):
                for path in ("sglang", "mori"):
                    _set_fused(path == "mori")
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    h = _stack(blocks, inp, adaln)
                    e1.record()
                    torch.cuda.synchronize()
                    if it >= args.warmup:
                        times[path].append(e0.elapsed_time(e1))
                    if it == args.warmup + args.iters - 1:
                        outs[path] = h
            med = {k: maxr(statistics.median(v)) for k, v in times.items()}
            spread = {
                k: maxr((max(v) - min(v)) / statistics.median(v))
                for k, v in times.items()
            }
            stack_rel = maxr(_rel(outs["mori"], outs["sglang"]))
            del outs
            noise = None
            if args.noise_floor:
                _set_fused(False)
                x2 = _nudge(inp["x"], args.noise_frac, 5000 + rank)
                h1 = _stack(blocks, inp, adaln)
                h2 = _stack(blocks, {**inp, "x": x2}, adaln)
                torch.cuda.synchronize()
                eps_in = maxr(_rel(x2, inp["x"]))
                div = maxr(_rel(h2, h1))
                noise = {
                    "frac": args.noise_frac,
                    "input_rel": eps_in,
                    "stack_rel": div,
                    "gain": div / eps_in if eps_in else None,
                }
                del x2, h1, h2
        rec = {
            "rows": rows,
            "seq": ws * rows,
            "used": inp["max_seqlen"],
            "blocks": args.blocks,
            "backend": backend,
            "sglang_ms": med["sglang"],
            "mori_ms": med["mori"],
            "delta": med["mori"] / med["sglang"] - 1,
            "per_block_saved_ms": (med["sglang"] - med["mori"]) / args.blocks,
            "spread": spread,
            "stack_rel": stack_rel,
            **check,
            "stack_gain": (
                stack_rel / check["block_rel"] if check["block_rel"] else None
            ),
            "noise_floor": noise,
            "install": args.install,
            "plugin": plugin,
            "counts": mori_h3.counts(),
        }
        out.append(rec)
        if rank == 0:
            print("RESULT " + json.dumps(rec), flush=True)
        del inp, adaln
        torch.cuda.empty_cache()
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
    dist.barrier(group=cpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
