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
     can be used for training and not just inference.

The backward pass is what makes training possible. ``dispatch`` and ``combine``
are communication adjoints of each other: ``dispatch`` scatters a copy of each
token to the ranks owning its selected experts, and ``combine`` sums those
copies back to the source token. The transpose of a scatter is a sum-back and
vice versa, for both the hidden channel (grad wrt tokens) and the weight
channel (grad wrt routing weights), so

    VJP(dispatch) == combine      and      VJP(combine) == dispatch.

We expose each op to JAX with ``jax.custom_vjp`` using exactly that rule; JAX
then differentiates the rest of the block (the per-expert SwiGLU and the
``num_recv`` masking) automatically.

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
):
    """Build a MoE layer, run it through both a local reference and the MORI EP
    dispatch/combine path, and check that the two agree within bf16 tolerance."""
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
    # (scale_dim=0, quant_type=None_), intra-node kernels.
    config = mori.cpp.EpDispatchCombineConfig(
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
        block_num=80,
        use_external_inp_buf=True,
        kernel_type=mori.cpp.EpDispatchCombineKernelType.IntraNode,
        gpu_per_node=total_gpus,
        rdma_block_num=16,
        num_qp_per_pe=1,
        quant_type=mori.cpp.EpDispatchCombineQuantType.None_,
    )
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

    # -- Differentiable dispatch / combine --------------------------------
    # MORI's dispatch (scatter a copy of each token to the ranks owning its
    # selected experts) and combine (sum those copies back to the source
    # token) are communication adjoints of each other, for both the hidden
    # channel and the routing-weight channel. We expose that to JAX with
    # ``custom_vjp`` so the EP MoE block is differentiable end to end:
    #     VJP(dispatch) == combine      and      VJP(combine) == dispatch.
    # ``indices`` is integer routing (non-differentiable), passed through
    # ``nondiff_argnums`` so it is available verbatim in the backward rule;
    # the same routing is reused by the adjoint op, so the shared FFI handle
    # replays the identical token mapping that the forward pass established.

    @partial(jax.custom_vjp, nondiff_argnums=(2,))
    def mori_dispatch(x, weights, indices):
        disp_out, disp_idx, num_recv, disp_w, _ = op.dispatch(x, weights, None, indices)
        return disp_out, disp_idx, num_recv, disp_w

    def _mori_dispatch_fwd(x, weights, indices):
        return mori_dispatch(x, weights, indices), ()

    def _mori_dispatch_bwd(indices, _res, cts):
        # cts = (g_disp_out, g_disp_idx, g_num_recv, g_disp_w); the int outputs
        # carry no gradient. Summing the received cotangents back to the source
        # token (hidden + weight channels) is exactly ``combine``.
        g_disp_out, _g_idx, _g_num, g_disp_w = cts
        g_x, g_weights = op.combine(g_disp_out, g_disp_w, indices)
        return (g_x, g_weights)

    mori_dispatch.defvjp(_mori_dispatch_fwd, _mori_dispatch_bwd)

    @partial(jax.custom_vjp, nondiff_argnums=(1,))
    def mori_combine(y, indices):
        out, _ = op.combine(y, None, indices)
        return out

    def _mori_combine_fwd(y, indices):
        return mori_combine(y, indices), ()

    def _mori_combine_bwd(indices, _res, g_out):
        # Transpose of the sum-back is the scatter = ``dispatch``: replicate
        # each source-token cotangent to the received-token positions.
        g_y, _g_idx, _g_num, _g_w, _g_s = op.dispatch(g_out, None, None, indices)
        return (g_y,)

    mori_combine.defvjp(_mori_combine_fwd, _mori_combine_bwd)

    # -- 3-5. MORI EP path: dispatch -> local experts -> combine -----------
    def _mori_moe_impl(x, topk_idx, topk_w, w_gate, w_up, w_down):
        # 3. Scatter each token to the rank(s) owning its selected experts.
        #    disp_out  [max_recv, hidden]  received tokens (padded)
        #    disp_idx  [max_recv, topk]    their selected global expert ids
        #    num_recv  scalar              real received-token count
        #    disp_w    [max_recv, topk]    their routing weights
        disp_out, disp_idx, num_recv, disp_w = mori_dispatch(x, topk_w, topk_idx)
        valid = (jnp.arange(max_recv) < num_recv)[:, None]  # [max_recv, 1]

        # 4. Run only THIS rank's experts over the received tokens, weighting
        #    each token by the routing weight of the expert that selected it.
        y = jnp.zeros((max_recv, hidden_dim), jnp.float32)
        for le in range(num_experts_per_rank):
            e = rank * num_experts_per_rank + le  # local -> global expert id
            sel = disp_idx == e  # [max_recv, topk]
            w_e = jnp.sum(disp_w * sel, axis=-1)  # [max_recv]
            y = y + w_e[:, None] * expert_fn(e, disp_out, w_gate, w_up, w_down).astype(
                jnp.float32
            )
        y = (y * valid).astype(dtype)  # zero out the padded rows

        # 5. Sum partial results back to the source-token order. We feed the
        #    original routing (``topk_idx``), the same tensor dispatch saw.
        combine_out = mori_combine(y, topk_idx)
        return combine_out, num_recv

    @jax.jit
    def mori_moe(x, topk_idx, topk_w, w_gate, w_up, w_down):
        # Differentiable entry point (single array output) used by the forward
        # parity check and by ``jax.grad`` below; ``num_recv`` is dropped.
        return _mori_moe_impl(x, topk_idx, topk_w, w_gate, w_up, w_down)[0]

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
    n_bad = int(np.sum(diff > tol))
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
    mori_grads = jax.jit(jax.grad(partial(_loss, mori_moe), argnums=grad_argnums))(
        x, topk_w, w_gate, w_up, w_down
    )

    # ``x`` and ``topk_w`` are this rank's own tensors and this rank's loss
    # only depends on this rank's output tokens, so their gradients match in
    # full. Expert-weight gradients are compared only on the slice of experts
    # this rank owns: the MORI path runs just those locally (other experts'
    # gradients live on the ranks that own them and are zero here), whereas
    # the replicated reference fills in every expert.
    lo = rank * num_experts_per_rank
    hi = lo + num_experts_per_rank
    checks = [
        ("grad_x", ref_grads[0], mori_grads[0]),
        ("grad_topk_w", ref_grads[1], mori_grads[1]),
        ("grad_w_gate", ref_grads[2][lo:hi], mori_grads[2][lo:hi]),
        ("grad_w_up", ref_grads[3][lo:hi], mori_grads[3][lo:hi]),
        ("grad_w_down", ref_grads[4][lo:hi], mori_grads[4][lo:hi]),
    ]

    grad_failures = []
    for name, ref_g, mori_g in checks:
        ref_g = np.asarray(ref_g).astype(np.float32)
        mori_g = np.asarray(mori_g).astype(np.float32)
        g_diff = np.abs(mori_g - ref_g)
        g_tol = 2e-2 + 2e-2 * np.abs(ref_g)
        g_bad = int(np.sum(g_diff > g_tol))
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
    print(f"rank {rank}: MoE gradients match reference OK", flush=True)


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
        run_moe_block(rank, world_size, total_gpus=total_gpus, **moe_kwargs)
        result_queue.put((rank, None))
    except Exception:  # pylint: disable=broad-exception-caught
        result_queue.put((rank, traceback.format_exc()))
    finally:
        try:
            import mori

            mori.jax.shmem_finalize()
        except Exception:  # pylint: disable=broad-exception-caught
            pass


def main():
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
        "--timeout", type=int, default=int(os.environ.get("MORI_TEST_TIMEOUT", "300"))
    )
    args = parser.parse_args()

    moe_kwargs = dict(
        hidden_dim=args.hidden_dim,
        inter_dim=args.inter_dim,
        num_experts_per_rank=args.num_experts_per_rank,
        num_experts_per_token=args.num_experts_per_token,
        num_tokens=args.num_tokens,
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
    for _ in range(args.world_size):
        rank, tb = result_queue.get(timeout=args.timeout)
        if tb is not None:
            failures.append((rank, tb))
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
    print(
        "All ranks: MORI EP MoE block forward + backward match reference OK",
        flush=True,
    )


if __name__ == "__main__":
    main()
