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
"""MORI SDMA all-gather backend for PyTorch FSDP2.

Install one adapter per FSDP module through the public comm hook::

    from mori.ccl.torch_fsdp import MoriSdmaAllGather, MoriSdmaAllGatherPool

    pool = MoriSdmaAllGatherPool([layer_bytes, layer_bytes, root_bytes], device=device)
    for i, layer in enumerate(model.layers):
        layer.set_custom_all_gather(
            MoriSdmaAllGather(output_pool=pool, buffer_index=i % 2)
        )
    model.set_custom_all_gather(MoriSdmaAllGather(output_pool=pool, buffer_index=2))

With ``zero_copy_output=True`` the adapter sets
``AllGather.supports_parameter_major_output``: for groups FSDP finds eligible,
SDMA writes ``[p0 r0 r1 ...][p1 r0 r1 ...]`` straight into registered memory
that the unsharded parameters view, so FSDP skips its copy-out. Other groups
(and every group with ``zero_copy_output=False``) take the rank-major call,
which gathers through MORI's transit buffer.

Without a pool every parameter-major group keeps a registered output of its own
for the whole run. A pool bounds that memory to its slots; groups whose holds
can overlap (adjacent layers under prefetch, a root that does not reshard after
forward) must use different slots. Requires a PyTorch build whose ``AllGather``
has ``supports_parameter_major_output``. CUDA graph capture is not supported.
"""

import importlib
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather

__all__ = ["MoriSdmaAllGather", "MoriSdmaAllGatherPool"]

_DEFAULT_TRANSIT_BYTES = 512 * 1024 * 1024


@dataclass
class _GroupState:
    collective: object
    ready_in: torch.Tensor
    ready_out: torch.Tensor
    ready_pool: object
    transit_bytes: int
    last_write: torch.Event | None = None


# One MORI handle per process group: handles own symmetric flags and transit
# memory, and their calls must be issued in the same order on every rank.
_GROUP_STATES: WeakKeyDictionary[dist.ProcessGroup, _GroupState] = WeakKeyDictionary()


@dataclass
class _Output:
    buffer: torch.Tensor
    mem_pool: object | None = None
    owner: object | None = None
    last_use: torch.Event | None = None


class MoriSdmaAllGatherPool:
    """Registered output slots shared by FSDP groups whose holds never overlap.

    Every rank must build the pool with the same ``buffer_sizes`` (bytes) and
    bind adapters to slots in the same way.
    """

    def __init__(self, buffer_sizes: Sequence[int], *, device: torch.device) -> None:
        if not buffer_sizes or any(size <= 0 for size in buffer_sizes):
            raise ValueError("pool buffer sizes must be positive")
        device = _resolve_device(device)
        aligned = [(size + 255) // 256 * 256 for size in buffer_sizes]
        self._mem_pool, self._arena = _allocate_registered(
            (sum(aligned),), torch.uint8, device
        )
        self._slots = []
        offset = 0
        for size, capacity in zip(buffer_sizes, aligned):
            self._slots.append(_Output(self._arena.narrow(0, offset, size)))
            offset += capacity

    @property
    def allocated_bytes(self) -> int:
        return self._arena.numel()


class MoriSdmaAllGather(AllGather):
    """FSDP2 all-gather comm backed by MORI SDMA (ROCm, single node).

    Args:
        zero_copy_output: Let eligible groups view a parameter-major SDMA output
            instead of copying out of a rank-major buffer.
        output_pool: Optional shared registered storage for parameter-major
            outputs.
        buffer_index: This adapter's slot in ``output_pool``.
        transit_bytes: Size of MORI's per-process-group transit buffer, used by
            rank-major calls. Larger rank-major gathers use the process group.
    """

    def __init__(
        self,
        zero_copy_output: bool = True,
        *,
        output_pool: MoriSdmaAllGatherPool | None = None,
        buffer_index: int = 0,
        transit_bytes: int = _DEFAULT_TRANSIT_BYTES,
    ) -> None:
        if output_pool is not None and not 0 <= buffer_index < len(output_pool._slots):
            raise ValueError("buffer_index is outside the MORI output pool")
        self.supports_parameter_major_output = zero_copy_output
        self._pool = output_pool
        self._buffer_index = buffer_index
        self._transit_bytes = transit_bytes
        # data_ptr -> output; FSDP calls allocate(parameter_major=True) once per group
        self._outputs: dict[int, _Output] = {}
        self._split_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor] | None] = {}
        self._warned: set[str] = set()

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
        parameter_major: bool = False,
    ) -> torch.Tensor:
        device = _resolve_device(device)
        if not parameter_major:
            return torch.empty(size, dtype=dtype, device=device)
        nbytes = _numel(size) * _element_size(dtype)
        if self._pool is not None:
            slot = self._pool._slots[self._buffer_index]
            if nbytes > slot.buffer.numel():
                raise ValueError(
                    f"MORI output needs {nbytes} bytes but pool slot "
                    f"{self._buffer_index} has {slot.buffer.numel()}"
                )
            if slot.buffer.device != device:
                raise ValueError("MORI output pool and parameter devices must match")
            output = slot.buffer.narrow(0, 0, nbytes).view(dtype).view(size)
            self._outputs[output.data_ptr()] = slot
            return output
        mem_pool, output = _allocate_registered(size, dtype, device)
        self._outputs[output.data_ptr()] = _Output(output, mem_pool)
        return output

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
        input_split_sizes: list[int] | None = None,
    ) -> dist.Work | None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MORI FSDP all-gather does not support graph capture")
        if input_tensor.dtype != output_tensor.dtype:
            raise RuntimeError(
                "MORI FSDP all-gather needs matching input/output dtypes"
            )
        if output_tensor.numel() != input_tensor.numel() * group.size():
            raise RuntimeError(
                f"MORI FSDP all-gather expected output numel "
                f"{input_tensor.numel() * group.size()}, got {output_tensor.numel()}"
            )
        if input_split_sizes is None:
            return self._rank_major(output_tensor, input_tensor, group, async_op)
        return self._parameter_major(
            output_tensor, input_tensor, group, async_op, input_split_sizes
        )

    def release_output(self, output_tensor: torch.Tensor) -> None:
        out = self._outputs.get(output_tensor.data_ptr())
        if out is None or out.owner is not self:
            return
        out.last_use = torch.cuda.current_stream(output_tensor.device).record_event()
        out.owner = None

    def _rank_major(self, output, input, group, async_op):
        nbytes = _nbytes(input)
        state = _group_state(group, self._transit_bytes)
        if nbytes % 4 or nbytes * group.size() > state.transit_bytes:
            self._warn_once(
                "rank-major",
                "MORI rank-major all-gather needs a 4-byte-aligned input that fits "
                "the transit buffer; using the process group instead",
            )
            return dist.all_gather_into_tensor(
                output, input, group=group, async_op=async_op
            )
        stream = torch.cuda.current_stream(input.device)
        _begin_write(state, stream)
        # The output is not registered, so MORI gathers into its transit buffer
        # and copies out on this stream.
        state.collective(input, output, input.numel(), stream=stream, capturing=True)
        return _end_write(state, stream, input, output, async_op)

    def _parameter_major(self, output, input, group, async_op, split_sizes):
        out = self._outputs.get(output.data_ptr())
        if out is None:
            raise RuntimeError(
                "parameter-major output was not allocated by this adapter"
            )
        if out.owner is not None and out.owner is not self:
            raise RuntimeError(
                f"MORI pool slot {self._buffer_index} is still held by another group; "
                "assign groups that can be unsharded together to different slots"
            )
        stream = torch.cuda.current_stream(input.device)
        if out.last_use is not None:
            stream.wait_event(out.last_use)
        out.owner = self
        splits = self._splits(split_sizes, input)
        if splits is None:
            self._warn_once(
                "unaligned",
                "MORI parameter-major all-gather needs 4-byte-aligned splits; "
                "gathering through the process group and reordering",
            )
            return _gather_and_reorder(output, input, group, split_sizes, async_op)
        state = _group_state(group, self._transit_bytes)
        # Register whole allocations: MORI maps a peer's buffer from its
        # allocation base, so a registered view at an offset would be written
        # at the wrong peer address.
        storage = self._pool._arena if self._pool is not None else out.buffer
        if not state.collective.is_output_registered(storage):
            state.collective.register_output_buffer(storage)
        _begin_write(state, stream)
        sizes_u32, offsets_u32 = splits
        state.collective.enqueue_param_contiguous(
            input,
            output,
            input.numel(),
            sizes_u32,
            offsets_u32,
            stream=stream,
            capturing=True,
        )
        sizes_u32.record_stream(stream)
        offsets_u32.record_stream(stream)
        return _end_write(state, stream, input, output, async_op)

    def _splits(self, split_sizes, input):
        key = (tuple(split_sizes), input.dtype, input.device)
        if key not in self._split_cache:
            esize = input.element_size()
            if any(s * esize % 4 for s in split_sizes):
                self._split_cache[key] = None
            else:
                sizes = [s * esize // 4 for s in split_sizes]
                offsets, total = [], 0
                for s in sizes:
                    offsets.append(total)
                    total += s
                self._split_cache[key] = (
                    torch.tensor(sizes, dtype=torch.int64, device=input.device),
                    torch.tensor(offsets, dtype=torch.int64, device=input.device),
                )
        return self._split_cache[key]

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, stacklevel=3)


class _MoriWork(dist.Work):
    def __init__(self, event: torch.Event, device: torch.device) -> None:
        super().__init__()
        self._event = event
        self._device = device

    def wait(self, timeout: object | None = None) -> bool:
        torch.cuda.current_stream(self._device).wait_event(self._event)
        return True


def _group_state(group: dist.ProcessGroup, transit_bytes: int) -> _GroupState:
    state = _GROUP_STATES.get(group)
    if state is not None:
        return state
    try:
        shmem = importlib.import_module("mori.shmem")
        AllgatherSdma = importlib.import_module("mori.ccl").AllgatherSdma
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MoriSdmaAllGather needs the MORI Python package (mori.shmem, mori.ccl)"
        ) from exc
    if shmem.shmem_mype() != group.rank() or shmem.shmem_npes() != group.size():
        raise RuntimeError(
            "MORI FSDP all-gather needs the FSDP process group to match the SHMEM PEs, "
            f"got rank/size {group.rank()}/{group.size()} and PE/npes "
            f"{shmem.shmem_mype()}/{shmem.shmem_npes()}"
        )
    collective = AllgatherSdma(
        group.rank(),
        group.size(),
        input_buffer_size=4,
        output_buffer_size=transit_bytes,
        copy_output_to_user=True,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    ready_pool, ready = _allocate_registered((group.size() + 1,), torch.int32, device)
    ready.zero_()
    collective.register_output_buffer(ready)
    state = _GroupState(collective, ready[:1], ready[1:], ready_pool, transit_bytes)
    _GROUP_STATES[group] = state
    return state


def _begin_write(state: _GroupState, stream: torch.Stream) -> None:
    if state.last_write is not None:
        stream.wait_event(state.last_write)
    # A peer may write into this rank's memory as soon as it starts; this tiny
    # gather completes only once every rank has reached the same point, after
    # its own reads of the memory being overwritten.
    state.collective(state.ready_in, state.ready_out, 1, stream=stream, capturing=True)


def _end_write(state, stream, input, output, async_op):
    # MORI uses raw pointers, which the caching allocator cannot track.
    input.record_stream(stream)
    output.record_stream(stream)
    state.last_write = stream.record_event()
    return _MoriWork(state.last_write, input.device) if async_op else None


def _gather_and_reorder(output, input, group, split_sizes, async_op):
    world_size = group.size()
    staging = torch.empty_like(output)
    dist.all_gather_into_tensor(staging, input, group=group)
    rank_major = staging.view(world_size, -1)
    offset = 0
    for dst, size in zip(
        torch.split(output, [s * world_size for s in split_sizes]), split_sizes
    ):
        dst.view(world_size, size).copy_(rank_major[:, offset : offset + size])
        offset += size
    if not async_op:
        return None
    return _MoriWork(
        torch.cuda.current_stream(input.device).record_event(), input.device
    )


def _allocate_registered(size, dtype, device):
    # MORI registers IPC allocation bases, so each output needs an allocation of
    # its own rather than a suballocation from the caching allocator.
    with torch.cuda.device(device):
        mem_pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(mem_pool, device=device):
            buffer = torch.empty(size, dtype=dtype, device=device)
    return mem_pool, buffer


def _resolve_device(device) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _element_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _numel(size: Sequence[int | torch.SymInt]) -> int:
    numel = 1
    for dim in size:
        numel *= int(dim)
    return numel
