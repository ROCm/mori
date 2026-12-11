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
"""Expert-parallel Mixture-of-Experts (MoE) block in JAX using MORI dispatch/combine.

This is a self-contained, runnable example showing how to build the
expert-parallel token exchange of a MoE layer on top of MORI's
``EpDispatchCombineOp``. It is the JAX analogue of the MORI-EP inference path
that MaxText uses (``RoutedMoE._mori_ep_matmul``).

The data flow on every rank is:

  1. Each rank owns a contiguous block of experts (``num_experts_per_rank``).
     Global expert ``e`` lives on rank ``e // num_experts_per_rank``.
  2. Top-k gate routing per token  ->  ``indices [T, topk]`` (int32) and
     ``weights [T, topk]`` (float32).
  3. ``op.dispatch`` scatters each local token to the rank(s) that own its
     selected experts, returning the received tokens padded to ``max_recv``.
  4. The per-expert SwiGLU MLP runs *locally* on the received tokens (only this
     rank's experts), masked off beyond ``num_recv`` real tokens.
  5. ``op.combine`` sums the per-rank partial results back into the original
     source-token order on the originating rank.
  6. We check the round-trip against a plain-JAX reference MoE. To keep that
     reference purely local (no collectives), every rank holds a *replicated*
     copy of all expert weights. A real model would instead shard the experts
     across ranks and keep only its own block -- dispatch/combine is exactly
     what moves the tokens to where their experts live.
  7. We also check the *gradients* (wrt the input tokens, the routing weights
     and this rank's expert weights) against the same reference, so the block
     can be used for training and not just inference. Because expert weights are
     replicated, the gradient of the global loss wrt expert ``e``'s weights is
     the sum, over all ranks, of each rank's local reference gradient -- which
     is exactly what accumulates on ``e``'s owner in the EP path -- so the check
     all-reduces the reference expert-weight grads before comparing.

For the backward pass, ``dispatch`` and ``combine`` are communication adjoints
(``VJP(dispatch) == combine`` and vice versa), so a backward dispatch of the
output cotangents yields the received-token cotangents. The catch: the dispatch
kernel assigns recv slots with atomic counters, so the slot order is *not*
reproducible across calls -- a naive backward dispatch would land each cotangent
in a different slot than the forward used and corrupt the weight gradients. The
forward therefore captures its routing as *data* (``return_routing=True`` -> the
dest-slot map, the recv-slot source map, and the recv count), and the backward
replays it (``routing=``/``src_map=``/``total_recv=``) to reproduce the exact
slots. Passing the routing back as data also makes the backward depend on a
forward output, so XLA runs the forward first.

The v1 IntraNode kernel's per-handle buffers are meant for one
dispatch->combine pair at a time. Stream-ordered MORI SHMEM barriers separate
the forward and backward pairs across all ranks, allowing both to safely reuse
one handle. JAX differentiates the per-expert SwiGLU and ``num_recv`` masking
in between via ``jax.vjp``.

MORI bakes the rank into the FFI config as a static attribute, so it needs one
GPU per process and ``jax.distributed`` + ``mori.jax.shmem_init_attr``. This
script therefore spawns one worker process per GPU; just run it directly::

    MORI_NUM_PROCS=8 MORI_TOTAL_GPUS=8 python examples/ops/dispatch_combine/moe_block_jax.py

Useful environment variables / flags (see ``--help``):
    MORI_NUM_PROCS       number of JAX worker processes  (one GPU each)
    MORI_TOTAL_GPUS      total GPUs available on the node
    MORI_SHMEM_HEAP_SIZE MORI symmetric-memory heap size (default 16G)
"""
import argparse
import multiprocessing
import os
import socket
import traceback
from functools import partial

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
# Keep the example deterministic and avoid autotune / command-buffer noise.
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_autotune_level=0 "
    "--xla_gpu_enable_command_buffer= "
    "--xla_gpu_enable_triton_gemm=false",
)


# ---------------------------------------------------------------------------
# The MoE block (runs inside each spawned per-GPU worker process)
# ---------------------------------------------------------------------------
def run_moe_block(
    rank,
    world_size,
    hidden_dim,
    inter_dim,
    num_experts_per_rank,
    num_experts_per_token,
    num_tokens,
    total_gpus,
    kernel_type="IntraNode",
    gpu_per_node=None,
):
    """Build a MoE layer, run it through both a local reference and the MORI EP
    dispatch/combine path, and check that the two agree within bf16 tolerance.

    ``kernel_type`` selects the EP kernel by name (``"IntraNode"`` or
    ``"InterNodeV1"``). For ``"InterNodeV1"`` pass ``gpu_per_node < world_size``
    to force the single-host multi-node (RDMA) path."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import mori

    dtype = jnp.bfloat16
    total_experts = num_experts_per_rank * world_size
    assert num_experts_per_token <= total_experts, (
        f"num_experts_per_token ({num_experts_per_token}) must be <= total "
        f"experts ({total_experts})"
    )

    # -- 1. MORI op config -------------------------------------------------
    # Inference flavor: no quantization and no per-token scales
    # (scale_dim=0, quant_type=None_). IntraNode uses one logical node;
    # InterNodeV1 needs gpu_per_node < world_size (multi-node RDMA path) and a
    # larger launch geometry (mirrors the AUTO table in docs/MORI-EP-GUIDE.md).
    kt = getattr(mori.cpp.EpDispatchCombineKernelType, kernel_type)
    is_inter = kernel_type == "InterNodeV1"
    gpu_per_node = gpu_per_node or total_gpus
    block_num, rdma_block_num = (96, 64) if is_inter else (80, 16)
    config_kwargs = dict(
        rank=rank,
        world_size=world_size,
        hidden_dim=hidden_dim,
        scale_dim=0,
        scale_type_size=jnp.dtype(jnp.float8_e4m3fnuz).itemsize,
        max_token_type_size=jnp.dtype(jnp.float32).itemsize,
        max_num_inp_token_per_rank=num_tokens,
        num_experts_per_rank=num_experts_per_rank,
        num_experts_per_token=num_experts_per_token,
        warp_num_per_block=8,
        block_num=block_num,
        use_external_inp_buf=True,
        kernel_type=kt,
        gpu_per_node=gpu_per_node,
        rdma_block_num=rdma_block_num,
        num_qp_per_pe=1,
        quant_type=mori.cpp.EpDispatchCombineQuantType.None_,
    )
    config = mori.cpp.EpDispatchCombineConfig(**config_kwargs)
    op = mori.jax.EpDispatchCombineOp(config)

    # Upper bound on tokens this rank can receive after dispatch. Dispatch
    # outputs are always padded to this fixed size (shape-stable under jit);
    # the real count is returned separately as ``num_recv``.
    max_recv = config.max_num_tokens_to_recv()

    # -- 2a. Expert weights: REPLICATED across ranks -----------------------
    # A fixed (rank-independent) seed makes every rank generate identical expert
    # weights, so each rank holds a full copy of all experts. This is purely so
    # the reference MoE below can be computed locally without any collectives.
    # In a real model you would shard the experts and keep only your own block.
    wkey = jax.random.PRNGKey(2024)
    k0, k1, k2 = jax.random.split(wkey, 3)
    in_scale = 1.0 / np.sqrt(hidden_dim)
    out_scale = 1.0 / np.sqrt(inter_dim)
    w_gate = (
        jax.random.normal(k0, (total_experts, hidden_dim, inter_dim), jnp.float32)
        * in_scale
    ).astype(dtype)
    w_up = (
        jax.random.normal(k1, (total_experts, hidden_dim, inter_dim), jnp.float32)
        * in_scale
    ).astype(dtype)
    w_down = (
        jax.random.normal(k2, (total_experts, inter_dim, hidden_dim), jnp.float32)
        * out_scale
    ).astype(dtype)

    # -- 2b. Per-rank tokens + router logits (rank dependent) --------------
    tkey = jax.random.PRNGKey(777 + rank)
    kx, kg = jax.random.split(tkey, 2)
    x = jax.random.normal(kx, (num_tokens, hidden_dim), jnp.float32).astype(dtype)
    gate_logits = jax.random.normal(kg, (num_tokens, total_experts), jnp.float32)

    # Top-k routing: indices [T, topk] (int32), weights = softmax over the
    # selected logits [T, topk] (float32).
    topk_vals, topk_idx = jax.lax.top_k(gate_logits, num_experts_per_token)
    topk_idx = topk_idx.astype(jnp.int32)
    topk_w = jax.nn.softmax(topk_vals, axis=-1).astype(jnp.float32)

    # -- Shared per-expert MLP (SwiGLU) ------------------------------------
    # Expert weights are passed in explicitly (not closed over) so that
    # ``jax.grad`` can differentiate the block with respect to them.
    def expert_fn(e, h, w_gate, w_up, w_down):
        """Apply global expert ``e``'s SwiGLU MLP to rows ``h`` [N, hidden]."""
        g = h @ w_gate[e]
        u = h @ w_up[e]
        act = jax.nn.silu(g.astype(jnp.float32)).astype(dtype) * u
        return act @ w_down[e]

    # -- Reference MoE (fully local; every expert available on every rank) --
    @jax.jit
    def reference_moe(x, topk_idx, topk_w, w_gate, w_up, w_down):
        out = jnp.zeros((num_tokens, hidden_dim), jnp.float32)
        for e in range(total_experts):
            sel = topk_idx == e  # [T, topk]
            w_e = jnp.sum(topk_w * sel, axis=-1)  # [T]
            out = out + w_e[:, None] * expert_fn(e, x, w_gate, w_up, w_down).astype(
                jnp.float32
            )
        return out

    # -- The local (per-rank) expert stage --------------------------------
    # Runs only THIS rank's experts over the received tokens, weighting each by
    # the routing weight of the expert that selected it, and zeroing the padded
    # rows beyond ``num_recv``. This is ordinary JAX, so ``jax.vjp`` differentiates
    # it; ``disp_idx`` / ``num_recv`` are integer routing and carry no gradient.
    def _expert_stage(disp_out, disp_w, disp_idx, num_recv, w_gate, w_up, w_down):
        valid = (jnp.arange(max_recv) < num_recv)[:, None]  # [max_recv, 1]
        y = jnp.zeros((max_recv, hidden_dim), jnp.float32)
        for le in range(num_experts_per_rank):
            e = rank * num_experts_per_rank + le  # local -> global expert id
            sel = disp_idx == e  # [max_recv, topk]
            w_e = jnp.sum(disp_w * sel, axis=-1)  # [max_recv]
            y = y + w_e[:, None] * expert_fn(e, disp_out, w_gate, w_up, w_down).astype(
                jnp.float32
            )
        return (y * valid).astype(dtype)  # zero out the padded rows

    # -- Differentiable EP MoE (dispatch -> experts -> combine) -----------
    # ``dispatch`` and ``combine`` are the only non-JAX pieces and are communication
    # adjoints (VJP(dispatch) == combine, VJP(combine) == dispatch). We wrap the block
    # in one ``custom_vjp`` supplying those adjoints by hand, with ``jax.vjp``
    # differentiating the local expert stage in between. The backward replays the
    # forward routing so recv slots stay aligned -- see the module docstring for why.
    # ``indices`` is integer routing (no gradient); it is closed over.

    @jax.custom_vjp
    def mori_moe_ep(x, topk_w, w_gate, w_up, w_down):
        entry = op.barrier(x)
        disp_out, disp_idx, num_recv, disp_w, _ = op.dispatch(
            x,
            topk_w,
            None,
            topk_idx,
            has_side_effect=True,
            dependency=entry,
        )
        y = _expert_stage(disp_out, disp_w, disp_idx, num_recv, w_gate, w_up, w_down)
        out, _ = op.combine(y, None, topk_idx, has_side_effect=True)
        return out

    def _mori_moe_ep_fwd(x, topk_w, w_gate, w_up, w_down):
        # Forward dispatch -> experts -> combine on ``op``, capturing the dispatch
        # routing (dest map + src map + recv count) for the backward to replay.
        entry = op.barrier(x)
        disp_out, disp_idx, num_recv, disp_w, _, routing = op.dispatch(
            x,
            topk_w,
            None,
            topk_idx,
            has_side_effect=True,
            return_routing=True,
            dependency=entry,
        )
        # routing is (dest, src) for IntraNode, (dest, src, inter_dest, inter_send)
        # for InterNodeV1. The trailing inter-node maps (if any) are replayed as-is.
        dest_map, src_map, *inter_maps = routing

        # Linearize the expert stage wrt its differentiable inputs (disp_idx/num_recv
        # are integer routing constants).
        def experts(do, dw, wg, wu, wd):
            return _expert_stage(do, dw, disp_idx, num_recv, wg, wu, wd)

        y, experts_vjp = jax.vjp(experts, disp_out, disp_w, w_gate, w_up, w_down)
        out, _ = op.combine(y, None, topk_idx, has_side_effect=True)
        backward_ready = op.barrier(out)
        return out, (
            experts_vjp,
            dest_map,
            src_map,
            num_recv,
            backward_ready,
            tuple(inter_maps),
        )

    def _mori_moe_ep_bwd(res, g_out):
        experts_vjp, dest_map, src_map, num_recv, backward_ready, inter_maps = res
        # For InterNodeV1 the two inter-node routing maps are replayed alongside the
        # dest/src maps; IntraNode leaves these kwargs absent.
        inter_kwargs = {}
        if inter_maps:
            inter_kwargs = dict(
                inter_node_dest_map=inter_maps[0],
                inter_node_send_map=inter_maps[1],
            )
        # The InterNodeV1 dispatch kernel dereferences the weights buffer
        # unconditionally (unlike IntraNode, which guards it), so hand it a dummy
        # zeros buffer; the resulting weight grad is discarded below.
        bwd_weights = jnp.zeros(topk_idx.shape, dtype=jnp.float32) if is_inter else None
        # Reuse the forward handle after every rank has completed forward combine.
        # VJP(combine) == dispatch, replaying the forward dest-slot map.
        g_y, _gi, _gn, _gw, _gs = op.dispatch(
            g_out,
            bwd_weights,
            None,
            topk_idx,
            has_side_effect=True,
            routing=dest_map,
            total_recv=num_recv,
            dependency=backward_ready,
            **inter_kwargs,
        )
        g_disp_out, g_disp_w, g_w_gate, g_w_up, g_w_down = experts_vjp(g_y)
        # VJP(dispatch) == combine (hidden -> g_x, weight -> g_topk_w), in routing mode.
        g_x, g_topk_w = op.combine(
            g_disp_out,
            g_disp_w,
            topk_idx,
            has_side_effect=True,
            routing=dest_map,
            total_recv=num_recv,
            src_map=src_map,
            **inter_kwargs,
        )
        return (g_x, g_topk_w, g_w_gate, g_w_up, g_w_down)

    mori_moe_ep.defvjp(_mori_moe_ep_fwd, _mori_moe_ep_bwd)

    # -- 3-5. Forward-only variant that also returns num_recv (for reporting) --
    def _mori_moe_impl(x, topk_idx, topk_w, w_gate, w_up, w_down):
        entry = op.barrier(x)
        disp_out, disp_idx, num_recv, disp_w, _ = op.dispatch(
            x,
            topk_w,
            None,
            topk_idx,
            has_side_effect=True,
            dependency=entry,
        )
        y = _expert_stage(disp_out, disp_w, disp_idx, num_recv, w_gate, w_up, w_down)
        combine_out, _ = op.combine(y, None, topk_idx, has_side_effect=True)
        return combine_out, num_recv

    @jax.jit
    def mori_moe(x, topk_idx, topk_w, w_gate, w_up, w_down):
        # Differentiable entry point (single array output) used by the gradient
        # check below. ``topk_idx`` is accepted for a uniform signature with the
        # reference but is the same integer routing closed over by ``mori_moe_ep``.
        return mori_moe_ep(x, topk_w, w_gate, w_up, w_down)

    ref = np.asarray(reference_moe(x, topk_idx, topk_w, w_gate, w_up, w_down))
    mori_out, num_recv = jax.jit(_mori_moe_impl)(
        x, topk_idx, topk_w, w_gate, w_up, w_down
    )
    mori_out = np.asarray(mori_out).astype(np.float32)[:num_tokens]

    print(
        f"rank {rank}: tokens={num_tokens} experts={total_experts} "
        f"(local {num_experts_per_rank}) top_k={num_experts_per_token} "
        f"received={int(num_recv)}",
        flush=True,
    )

    # -- 6. Parity check ---------------------------------------------------
    diff = np.abs(mori_out - ref)
    tol = 2e-2 + 2e-2 * np.abs(ref)
    n_bad = int(
        np.sum(
            ~np.isfinite(mori_out)
            | ~np.isfinite(ref)
            | ~np.isfinite(diff)
            | (diff > tol)
        )
    )
    max_abs = float(diff.max())
    print(
        f"rank {rank}: max_abs_diff={max_abs:.4e} mismatched_elems={n_bad}"
        f" / {ref.size}",
        flush=True,
    )
    assert n_bad == 0, (
        f"rank {rank}: MORI EP MoE output differs from reference "
        f"(max_abs_diff={max_abs:.4e}, {n_bad} mismatched elements)"
    )
    print(f"rank {rank}: MoE output matches reference OK", flush=True)

    # -- 7. Gradient parity check (backward pass) --------------------------
    # Contract the output against a fixed random cotangent to get a scalar
    # loss; its gradients are a plain VJP of the whole block. We differentiate
    # wrt the input tokens, the routing weights and the expert weights, and
    # compare the MORI EP gradients against the fully-local reference.
    cot = jax.random.normal(
        jax.random.PRNGKey(99 + rank), (num_tokens, hidden_dim), jnp.float32
    )

    def _loss(moe_fn, x, topk_w, w_gate, w_up, w_down):
        out = moe_fn(x, topk_idx, topk_w, w_gate, w_up, w_down).astype(jnp.float32)
        return jnp.sum(out * cot)

    # argnums: 0=x, 1=topk_w, 2=w_gate, 3=w_up, 4=w_down (topk_idx is integer).
    grad_argnums = (0, 1, 2, 3, 4)
    ref_grads = jax.jit(jax.grad(partial(_loss, reference_moe), argnums=grad_argnums))(
        x, topk_w, w_gate, w_up, w_down
    )
    mori_grad_fn = jax.jit(jax.grad(partial(_loss, mori_moe), argnums=grad_argnums))
    mori_grads = mori_grad_fn(x, topk_w, w_gate, w_up, w_down)
    # A second invocation catches stale receive counts and missing pair boundaries.
    mori_grads_repeat = mori_grad_fn(x, topk_w, w_gate, w_up, w_down)

    # ``x`` and ``topk_w`` are this rank's own tensors and this rank's loss only
    # depends on this rank's output tokens, so their gradients match the local
    # reference in full -- check them here, with no cross-rank communication.
    # bf16 backward accumulates more rounding error than the forward, so the
    # gradient check uses a looser absolute floor than the forward parity check.
    grad_failures = []
    for name, ref_g, mori_g, repeat_g in (
        ("grad_x", ref_grads[0], mori_grads[0], mori_grads_repeat[0]),
        ("grad_topk_w", ref_grads[1], mori_grads[1], mori_grads_repeat[1]),
    ):
        ref_g = np.asarray(ref_g).astype(np.float32)
        mori_g = np.asarray(mori_g).astype(np.float32)
        repeat_g = np.asarray(repeat_g).astype(np.float32)
        g_diff = np.abs(mori_g - ref_g)
        g_tol = 2e-1 + 3e-2 * np.abs(ref_g)
        repeat_diff = np.abs(repeat_g - mori_g)
        g_bad = int(
            np.sum(
                ~np.isfinite(ref_g)
                | ~np.isfinite(mori_g)
                | ~np.isfinite(repeat_g)
                | ~np.isfinite(g_diff)
                | (g_diff > g_tol)
                | (repeat_diff > g_tol)
            )
        )
        g_max = float(g_diff.max()) if g_diff.size else 0.0
        print(
            f"rank {rank}: {name:<12} max_abs_diff={g_max:.4e} "
            f"mismatched_elems={g_bad} / {ref_g.size}",
            flush=True,
        )
        if g_bad != 0:
            grad_failures.append((name, g_max, g_bad))

    assert (
        not grad_failures
    ), f"rank {rank}: MORI EP MoE gradients differ from reference: " + ", ".join(
        f"{n} (max_abs_diff={m:.4e}, {b} bad)" for n, m, b in grad_failures
    )

    # Expert weights are REPLICATED, so expert e's global grad is the sum over ranks
    # of each rank's local grad -- exactly what accumulates on e's owner in the EP path.
    # Instead of a GPU all-reduce, we contract each expert-weight grad with a FIXED
    # shared random vector (a random projection: tiny to move, and a faithful proxy
    # since tensors are equal iff they agree under it). The driver sums these across
    # ranks on the host (see ``main``) and compares the owner-rank slice there.
    pk = jax.random.PRNGKey(12345)  # identical on every rank
    r_inter = jax.random.normal(pk, (inter_dim,), jnp.float32)
    r_hidden = jax.random.normal(jax.random.fold_in(pk, 1), (hidden_dim,), jnp.float32)

    def _proj(grads):
        # w_gate/w_up grads are [E, H, I]; w_down grad is [E, I, H].
        return (
            np.asarray(grads[2] @ r_inter),  # [E, H]
            np.asarray(grads[3] @ r_inter),  # [E, H]
            np.asarray(grads[4] @ r_hidden),  # [E, I]
        )

    lo = rank * num_experts_per_rank
    hi = lo + num_experts_per_rank
    ref_proj = _proj(ref_grads)
    mori_proj = tuple(p[lo:hi] for p in _proj(mori_grads))

    print(
        f"rank {rank}: grad_x / grad_topk_w match reference OK "
        f"(expert-weight grads checked on the driver)",
        flush=True,
    )
    return {
        "rank": rank,
        "lo": lo,
        "hi": hi,
        "ref_proj": ref_proj,
        "mori_proj": mori_proj,
    }


# ---------------------------------------------------------------------------
# Multi-process harness: one JAX worker process per GPU
# ---------------------------------------------------------------------------
def _get_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _worker(rank, world_size, coordinator_port, total_gpus, moe_kwargs, result_queue):
    """One GPU per process: init distributed + MORI shmem, run the MoE block."""
    gpus_per_proc = total_gpus // world_size
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(
        str(rank * gpus_per_proc + i) for i in range(gpus_per_proc)
    )

    try:
        import jax

        jax.distributed.initialize(
            coordinator_address=f"localhost:{coordinator_port}",
            num_processes=world_size,
            process_id=rank,
        )

        import mori

        mori.jax.shmem_init_attr(rank, world_size)
        payload = run_moe_block(rank, world_size, total_gpus=total_gpus, **moe_kwargs)
        result_queue.put((rank, None, payload))
    except Exception:  # pylint: disable=broad-exception-caught
        result_queue.put((rank, traceback.format_exc(), None))
    finally:
        try:
            import mori

            mori.jax.shmem_finalize()
        except Exception:  # pylint: disable=broad-exception-caught
            pass


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--world_size",
        type=int,
        default=int(os.environ.get("MORI_NUM_PROCS", "8")),
        help="Number of worker processes (one GPU each).",
    )
    parser.add_argument(
        "--total_gpus",
        type=int,
        default=int(os.environ.get("MORI_TOTAL_GPUS", "8")),
        help="Total GPUs available on the node.",
    )
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--inter_dim", type=int, default=2048)
    parser.add_argument("--num_experts_per_rank", type=int, default=2)
    parser.add_argument("--num_experts_per_token", type=int, default=4)
    parser.add_argument("--num_tokens", type=int, default=256)
    parser.add_argument(
        "--kernel_type",
        choices=["IntraNode", "InterNodeV1"],
        default=os.environ.get("MORI_KERNEL_TYPE", "IntraNode"),
        help="EP kernel. InterNodeV1 forces the single-host multi-node RDMA path.",
    )
    parser.add_argument(
        "--gpu_per_node",
        type=int,
        default=int(os.environ.get("MORI_GPU_PER_NODE", "0")) or None,
        help="GPUs per logical node; < world_size exercises the inter-node path "
        "(defaults to total_gpus, i.e. one node).",
    )
    parser.add_argument(
        "--timeout", type=int, default=int(os.environ.get("MORI_TEST_TIMEOUT", "300"))
    )
    args = parser.parse_args()

    moe_kwargs = dict(
        hidden_dim=args.hidden_dim,
        inter_dim=args.inter_dim,
        num_experts_per_rank=args.num_experts_per_rank,
        num_experts_per_token=args.num_experts_per_token,
        num_tokens=args.num_tokens,
        kernel_type=args.kernel_type,
        gpu_per_node=args.gpu_per_node,
    )

    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    port = _get_free_port()
    procs = [
        ctx.Process(
            target=_worker,
            args=(
                rank,
                args.world_size,
                port,
                args.total_gpus,
                moe_kwargs,
                result_queue,
            ),
        )
        for rank in range(args.world_size)
    ]
    for p in procs:
        p.start()

    failures = []
    payloads = []
    for _ in range(args.world_size):
        rank, tb, payload = result_queue.get(timeout=args.timeout)
        if tb is not None:
            failures.append((rank, tb))
        else:
            payloads.append(payload)
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()

    for r, tb in failures:
        print(f"\n=== Rank {r} FAILED ===\n{tb}")
    if failures:
        raise SystemExit(
            f"{len(failures)} rank(s) failed: " + ", ".join(str(r) for r, _ in failures)
        )

    # Cross-rank check of the expert-weight gradients (random projections). The
    # global grad for expert e is the sum over ranks of each rank's local grad;
    # MORI accumulates exactly that sum on e's owner. Sum the projections here
    # and compare each owner's slice against its locally-computed MORI grad.
    names = ("grad_w_gate", "grad_w_up", "grad_w_down")
    global_ref = [sum(pl["ref_proj"][k] for pl in payloads) for k in range(3)]
    wgrad_failures = []
    for pl in sorted(payloads, key=lambda p: p["rank"]):
        lo, hi = pl["lo"], pl["hi"]
        for k, name in enumerate(names):
            ref_s = np.asarray(global_ref[k][lo:hi], np.float32)
            mori_s = np.asarray(pl["mori_proj"][k], np.float32)
            rel = float(np.linalg.norm(mori_s - ref_s) / (np.linalg.norm(ref_s) + 1e-6))
            ok = rel < 5e-2
            print(
                f"rank {pl['rank']}: {name:<12} rel_l2_err={rel:.4e} "
                f"{'OK' if ok else 'FAIL'}",
                flush=True,
            )
            if not ok:
                wgrad_failures.append((pl["rank"], name, rel))

    if wgrad_failures:
        raise SystemExit(
            "expert-weight gradient mismatch: "
            + ", ".join(f"rank {r} {n} (rel={e:.3e})" for r, n, e in wgrad_failures)
        )
    print(
        "All ranks: MORI EP MoE block forward + backward match reference OK",
        flush=True,
    )


if __name__ == "__main__":
    main()
