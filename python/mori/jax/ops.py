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
import gc
from mori import shmem
from mori import cpp
import jax
import jax.numpy as jnp

from jax._src.lib import _jax
import numpy as np


def get_distributed_client():  # -> _jax.DistributedRuntimeClient:
    from jax._src.distributed import global_state

    assert isinstance(global_state.client, _jax.DistributedRuntimeClient)
    return global_state.client


def shmem_init_attr(rank, world_size, sync_name="mori/unique_id", timeout_ms=5_000):

    client = get_distributed_client()
    if rank == 0:
        unique_id = shmem.shmem_get_unique_id()
        client.key_value_set_bytes(sync_name, unique_id)
    else:
        unique_id = client.blocking_key_value_get_bytes(sync_name, timeout_ms)

    shmem.shmem_init_attr(
        shmem.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, world_size, unique_id
    )
    # print(f"{rank} unique ID initattr OK", flush=True)
    cpp.preload_kernels()


def shmem_finalize():
    jax.clear_caches()
    cpp.clear_ep_handle_cache()
    gc.collect()
    shmem.shmem_finalize()


class EpDispatchCombineOp:
    def __init__(self, config: cpp.EpDispatchCombineConfig):
        self.config = config

    def _require_routing_supported(self):
        if self.config.kernel_type.value not in (
            cpp.EpDispatchCombineKernelType.IntraNode.value,
            cpp.EpDispatchCombineKernelType.InterNodeV1.value,
        ):
            raise NotImplementedError(
                "JAX routing snapshot/replay currently supports only IntraNode "
                "and InterNodeV1; the other kernels require additional routing state"
            )

    def _is_internode_v1(self):
        return (
            self.config.kernel_type.value
            == cpp.EpDispatchCombineKernelType.InterNodeV1.value
        )

    def _inter_node_map_lens(self):
        """Element counts of the two InterNodeV1 routing snapshots (see the C++ handle
        allocation in dispatch_combine.cpp): the inter-node dest map has one entry per
        (send slot, top-k), the inter-node send map one per send slot."""
        n_nodes = max(1, self.config.world_size // self.config.gpu_per_node)
        m_send = self.config.max_num_tokens_to_send_per_rank()
        inter_dest_len = n_nodes * m_send * self.config.num_experts_per_token
        inter_send_len = n_nodes * m_send
        return inter_dest_len, inter_send_len

    def barrier(self, dependency):
        """Run an all-PE MORI SHMEM barrier after ``dependency`` is ready."""
        return jax.ffi.ffi_call(
            "mori_ep",
            jax.ShapeDtypeStruct((), jnp.int32),
            has_side_effect=True,
        )(
            dependency,
            ep_config=np.asarray(self.config.to_packed_array(), dtype=np.int32),
            barrier_op=True,
        )

    # output tuple (weights and scales could be None):
    # (out, out_indices, total_recv_token_num, out_weights (optional), out_scales (optional))
    # has_side_effect: set to True to prevent DCE optimization of the op.
    def dispatch(
        self,
        input,
        weights,
        scales,
        indices,
        *,
        has_side_effect: bool = False,
        return_routing: bool = False,
        routing=None,
        total_recv=None,
        inter_node_dest_map=None,
        inter_node_send_map=None,
        dependency=None,
    ):
        if routing is not None and return_routing:
            raise ValueError(
                "pass either `routing=` (replay) or `return_routing=True` "
                "(new layout), not both"
            )
        if routing is not None or return_routing:
            self._require_routing_supported()
        if routing is not None and total_recv is None:
            raise ValueError("replay dispatch requires the matching `total_recv`")
        if routing is None and total_recv is not None:
            raise ValueError("`total_recv` is valid only with replay `routing`")

        n_tokens = self.config.max_num_tokens_to_recv()
        has_scales = scales is not None and self.config.scale_dim > 0
        has_weights = weights is not None
        has_routing = routing is not None
        has_dependency = dependency is not None
        # InterNodeV1 carries two extra routing maps through capture and replay.
        is_inter = self._is_internode_v1()
        if (
            has_routing
            and is_inter
            and (inter_node_dest_map is None or inter_node_send_map is None)
        ):
            raise ValueError(
                "InterNodeV1 replay dispatch requires `inter_node_dest_map` and "
                "`inter_node_send_map` (from the forward `return_routing` snapshot)"
            )
        # Routing snapshot lengths (see the C++ FFI): the dest map has one entry per
        # (src token, top-k slot); the src map spans this rank's send/recv-slot capacity.
        dest_map_len = int(input.shape[0]) * self.config.num_experts_per_token
        src_map_len = (
            self.config.max_num_tokens_to_send() * self.config.num_experts_per_rank
        )

        outputs = [
            # out
            jax.ShapeDtypeStruct((n_tokens, self.config.hidden_dim), input.dtype),
            # out_indices
            jax.ShapeDtypeStruct(
                (n_tokens, self.config.num_experts_per_token), jnp.int32
            ),
            # total_recv_token_num
            jax.ShapeDtypeStruct((), jnp.int32),
        ]
        if has_weights:
            outputs.append(
                jax.ShapeDtypeStruct(
                    (n_tokens, self.config.num_experts_per_token), jnp.float32
                ),
            )
        if has_scales:
            outputs.append(
                jax.ShapeDtypeStruct((n_tokens, self.config.scale_dim), scales.dtype),
            )
        if return_routing:
            # routing snapshots (dest map, then src map) -- always the LAST outputs.
            # InterNodeV1 appends its two inter-node maps right after (see the C++ FFI).
            outputs.append(jax.ShapeDtypeStruct((dest_map_len,), jnp.int32))
            outputs.append(jax.ShapeDtypeStruct((src_map_len,), jnp.int32))
            if is_inter:
                inter_dest_len, inter_send_len = self._inter_node_map_lens()
                outputs.append(jax.ShapeDtypeStruct((inter_dest_len,), jnp.int32))
                outputs.append(jax.ShapeDtypeStruct((inter_send_len,), jnp.int32))
        args = [input, indices]
        if has_weights:
            args.append(weights)
        if has_scales:
            args.append(scales)
        if has_routing:
            # Routing replay map and its matching receive count, then (InterNodeV1) the two
            # inter-node maps -- order must match the C++ FFI's trailing-input decode.
            args.append(routing)
            args.append(total_recv)
            if is_inter:
                args.append(inter_node_dest_map)
                args.append(inter_node_send_map)
        if has_dependency:
            # The FFI need not read this value; the operand creates the XLA edge.
            args.append(dependency)

        output = jax.ffi.ffi_call("mori_ep", outputs, has_side_effect=has_side_effect)(
            *args,
            ep_config=np.asarray(self.config.to_packed_array(), dtype=np.int32),
            dispatch_op=True,
            has_scales=np.int32(has_scales),
            has_weights=np.int32(has_weights),
            has_routing=np.int32(has_routing),
            return_routing=np.int32(return_routing),
        )
        # Peel the optional routing snapshots off the end first: (dest, src) for IntraNode,
        # plus (inter_dest, inter_send) for InterNodeV1.
        routing_out = None
        if return_routing:
            if is_inter:
                *output, dest_map_out, src_map_out, inter_dest_out, inter_send_out = (
                    output
                )
                routing_out = (
                    dest_map_out,
                    src_map_out,
                    inter_dest_out,
                    inter_send_out,
                )
            else:
                *output, dest_map_out, src_map_out = output
                routing_out = (dest_map_out, src_map_out)

        # Normalize the core outputs to:
        # [out, out_indices, total_recv_token_num, out_weights, out_scales]
        if has_weights and has_scales:
            core = tuple(output)
        elif has_weights:
            core = (*output, None)
        elif has_scales:
            out, out_indices, total, out_scales = output
            core = (out, out_indices, total, None, out_scales)
        else:
            core = (*output, None, None)

        if return_routing:
            return (*core, routing_out)
        return core

    # output order:
    # out, out_weights (optional)
    # has_side_effect: set to True to prevent DCE optimization of the op.
    def combine(
        self,
        input,
        weights,
        indices,
        *,
        call_reset: bool = False,
        has_side_effect: bool = False,
        routing=None,
        total_recv=None,
        src_map=None,
        inter_node_dest_map=None,
        inter_node_send_map=None,
    ):
        n_tokens = self.config.max_num_inp_token_per_rank
        has_weights = weights is not None
        # Routing mode gathers from the caller-owned maps/count rather than handle
        # state; LaunchCombine then zeroes the handle's receive count.
        has_routing = routing is not None
        is_inter = self._is_internode_v1()
        if has_routing:
            self._require_routing_supported()
            if total_recv is None or src_map is None:
                raise ValueError(
                    "combine routing mode requires `total_recv` and `src_map`"
                )
            if is_inter and (
                inter_node_dest_map is None or inter_node_send_map is None
            ):
                raise ValueError(
                    "InterNodeV1 combine routing mode requires `inter_node_dest_map` "
                    "and `inter_node_send_map`"
                )
        elif total_recv is not None or src_map is not None:
            raise ValueError(
                "`total_recv` and `src_map` are valid only with combine `routing`"
            )
        if indices is not None and indices.shape[0] > n_tokens:
            raise ValueError(
                f"combine indices rows ({indices.shape[0]}) exceed "
                f"max_num_inp_token_per_rank ({n_tokens}); pass this rank's own "
                "token indices, not the received dispatch indices"
            )
        outputs = [
            jax.ShapeDtypeStruct((n_tokens, self.config.hidden_dim), input.dtype)
        ]
        if has_weights:
            outputs.append(
                jax.ShapeDtypeStruct(
                    (n_tokens, self.config.num_experts_per_token), jnp.float32
                )
            )

        args = [input, indices]
        if has_weights:
            args.append(weights)
        if has_routing:
            # routing dest map, matching total-recv scalar, src map, then (InterNodeV1) the two
            # inter-node maps -- order must match the C++ FFI's trailing-input decode.
            args.append(routing)
            args.append(total_recv)
            args.append(src_map)
            if is_inter:
                args.append(inter_node_dest_map)
                args.append(inter_node_send_map)

        output = jax.ffi.ffi_call("mori_ep", outputs, has_side_effect=has_side_effect)(
            *args,
            ep_config=np.asarray(self.config.to_packed_array(), dtype=np.int32),
            combine_op=True,
            has_weights=np.int32(has_weights),
            has_routing=np.int32(has_routing),
        )
        if call_reset:
            jax.ffi.ffi_call("mori_ep", (), has_side_effect=True)(
                ep_config=np.asarray(self.config.to_packed_array(), dtype=np.int32),
                reset_op=True,
            )
        return output if has_weights else (*output, None)

    def get_dispatch_src_token_pos(self, total_recv_token_num):
        if self.config.kernel_type.value in (
            cpp.EpDispatchCombineKernelType.IntraNode.value,
            cpp.EpDispatchCombineKernelType.InterNodeV1.value,
            cpp.EpDispatchCombineKernelType.InterNodeV1LL.value,
            cpp.EpDispatchCombineKernelType.AsyncLL.value,
        ):
            n_tokens = self.config.max_num_tokens_to_recv()
            return jax.ffi.ffi_call(
                "mori_ep",
                (jax.ShapeDtypeStruct((n_tokens,), jnp.int32)),
            )(
                total_recv_token_num,
                ep_config=np.asarray(self.config.to_packed_array(), dtype=np.int32),
                get_src_token_id=True,
            )

        raise NotImplementedError
