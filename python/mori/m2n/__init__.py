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
"""MORI M2N: mesh-to-mesh tensor resharding over MORI-CCO (RFC #952, experimental).

A reshard moves one tensor between two disjoint rank meshes of one CCO communicator,
for example from trainer ranks [0, 4) to rollout ranks [4, 8). Every rank of the
communicator calls it in the same order with both descriptions, including ranks in
neither mesh; a rank passes None for a side it does not hold, and then gives that
side's local shape (and the dtype, if it holds neither side).

    import torch
    from mori.cco import Communicator
    import mori.m2n as m2n

    comm = Communicator.init(world, rank, uid)
    with m2n.attach(comm) as m:
        m.reshard(src, dst,
                  src_mesh=m2n.Mesh([4], 0), src_placements=[m2n.Shard(0)],
                  dst_mesh=m2n.Mesh([2, 2], 4),
                  dst_placements=[m2n.Replicate(), m2n.Shard(1)],
                  src_local_shape=(1024, 4096), dst_local_shape=(4096, 2048))
        torch.cuda.current_stream().synchronize()
        m.check()

Calls are stream-ordered: they return once the work is enqueued, and the tensors
must stay alive until the stream has passed it. Calls inside ``with m2n.group():``
are planned and launched as one set when the block ends. This version moves bytes
between ranks of one node only.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import math
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union


def _load_native():
    lib_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(lib_dir, "libmori_m2n_pybinds.so")
    if not os.path.exists(path):
        raise ImportError(
            "mori was built without M2N; rebuild it with BUILD_M2N=ON to use mori.m2n"
        )
    spec = importlib.util.spec_from_file_location("libmori_m2n_pybinds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_C = _load_native()
TensorLayout = _C.TensorLayout
MAX_TENSOR_DIMS: int = _C.MAX_TENSOR_DIMS
MAX_MESH_DIMS: int = _C.MAX_MESH_DIMS

__all__ = [
    "Mesh",
    "Shard",
    "Replicate",
    "Config",
    "Communicator",
    "TensorLayout",
    "attach",
    "layout",
    "check_layout",
    "group",
    "group_start",
    "group_end",
    "group_abort",
]


@dataclass(frozen=True)
class Shard:
    """A mesh axis that splits tensor dimension ``dim`` into equal, contiguous tiles."""

    dim: int


@dataclass(frozen=True)
class Replicate:
    """A mesh axis whose ranks all hold the same tile."""


Placement = Union[Shard, Replicate]


@dataclass(frozen=True)
class Mesh:
    """Communicator ranks [start_rank, start_rank + prod(dims)), row-major over dims."""

    dims: Tuple[int, ...]
    start_rank: int = 0

    def __init__(self, dims: Sequence[int], start_rank: int = 0):
        object.__setattr__(self, "dims", tuple(int(d) for d in dims))
        object.__setattr__(self, "start_rank", int(start_rank))
        # Not a field: kept out of equality and hashing, computed once for __contains__.
        object.__setattr__(self, "_end", self.start_rank + math.prod(self.dims))

    @property
    def size(self) -> int:
        return math.prod(self.dims)

    def __contains__(self, rank: int) -> bool:
        return self.start_rank <= rank < self._end


@dataclass
class Config:
    """Staging per (peer, direction): ``channels`` chunk streams of ``slots`` slots of
    ``chunk_bytes`` each. Every rank attaches with the same values.

    ``transport`` picks the path to same-node peers: "lsa" (the GPU's cores store into
    the peer's memory) or "sdma" (they pack locally and an SDMA engine copies; needs
    MORI_ENABLE_SDMA=1 when the communicator is created, one SDMA queue per channel and at
    most 4 channels, and suits larger chunks, e.g.
    ``Config(chunk_bytes=2 << 20, channels=2, transport="sdma")``). Peers on other nodes
    always go through the NIC (GDA); "gda" sends to every peer that way, a check of that
    path on one node."""

    chunk_bytes: int = 1 << 20
    slots: int = 2
    channels: int = 8
    timeout_ms: int = 30000
    transport: str = "lsa"

    def _native(self) -> Any:
        c = _C.Config()
        c.chunk_bytes = self.chunk_bytes
        c.slots = self.slots
        c.channels = self.channels
        c.timeout_ms = self.timeout_ms
        transports = {
            "lsa": _C.Transport.LSA,
            "sdma": _C.Transport.SDMA,
            "gda": _C.Transport.GDA,
        }
        if self.transport not in transports:
            raise ValueError(
                f"transport is 'lsa', 'sdma' or 'gda', not {self.transport!r}"
            )
        c.transport = transports[self.transport]
        return c


def _placement_codes(placements: Sequence[Placement]) -> list:
    codes = []
    for p in placements:
        if isinstance(p, Shard):
            codes.append(int(p.dim))
        elif isinstance(p, Replicate):
            codes.append(_C.REPLICATE)
        else:
            raise TypeError(f"a placement is Shard(d) or Replicate(), not {p!r}")
    return codes


def layout(
    local_shape: Sequence[int],
    element_bytes: int,
    mesh: Mesh,
    placements: Sequence[Placement],
) -> TensorLayout:
    """One side of a reshard, as the planner and the executor take it."""
    if len(placements) != len(mesh.dims):
        raise ValueError(
            f"{len(placements)} placements for a mesh of {len(mesh.dims)} axes"
        )
    return TensorLayout(
        local_shape=[int(x) for x in local_shape],
        element_bytes=int(element_bytes),
        mesh_dims=list(mesh.dims),
        start_rank=mesh.start_rank,
        placements=_placement_codes(placements),
    )


@functools.lru_cache(maxsize=4096)
def _layout_of(
    local_shape: Tuple[int, ...],
    element_bytes: int,
    mesh: Mesh,
    placements: Tuple[Placement, ...],
) -> TensorLayout:
    # reshard() builds the same few layouts call after call; the native side only reads them.
    return layout(local_shape, element_bytes, mesh, placements)


def check_layout(src: TensorLayout, dst: TensorLayout, comm_size: int) -> dict:
    """Validates one reshard on this rank alone (geometry and limits; it cannot see what
    other ranks pass). Returns fragments, bytes, send_bytes and recv_bytes per rank and
    the canonical global_shape; raises ValueError or NotImplementedError."""
    return _C.check_layout(src, dst, int(comm_size))


def group_start() -> None:
    _C.group_start()


def group_end() -> None:
    _C.group_end()


def group_abort() -> None:
    _C.group_abort()


@contextlib.contextmanager
def group():
    """Plans and launches the reshards issued inside as one set (per communicator)."""
    group_start()
    try:
        yield
    except BaseException:
        group_abort()
        raise
    group_end()


def local_shape(
    global_shape: Sequence[int], mesh: Mesh, placements: Sequence[Placement]
) -> Tuple[int, ...]:
    """The tile shape every rank of ``mesh`` holds of a tensor of ``global_shape``."""
    shape = [int(x) for x in global_shape]
    for axis, p in zip(mesh.dims, placements):
        if isinstance(p, Shard):
            if shape[p.dim] % axis:
                raise ValueError(
                    f"dimension {p.dim} ({shape[p.dim]}) does not split over {axis}"
                )
            shape[p.dim] //= axis
    return tuple(shape)


class Communicator:
    """An M2N communicator attached to a CCO communicator. Use ``attach`` to make one."""

    def __init__(self, native: Any, device: Optional[int]):
        self._native = native
        self._device = device

    @property
    def rank(self) -> int:
        return self._native.rank

    @property
    def world_size(self) -> int:
        return self._native.world_size

    @property
    def window_bytes(self) -> int:
        return self._native.window_bytes

    def reshard_raw(
        self,
        src: TensorLayout,
        src_ptr: int,
        dst: TensorLayout,
        dst_ptr: int,
        stream: int,
    ) -> None:
        """The torch-free form: layouts, device pointers (0 for a side not held) and a
        hipStream_t value."""
        self._native.reshard(src, int(src_ptr), dst, int(dst_ptr), int(stream))

    def reshard(
        self,
        src,
        dst,
        stream=None,
        *,
        src_mesh: Mesh,
        src_placements: Sequence[Placement],
        dst_mesh: Mesh,
        dst_placements: Sequence[Placement],
        src_local_shape: Optional[Sequence[int]] = None,
        dst_local_shape: Optional[Sequence[int]] = None,
        dtype=None,
    ) -> None:
        """Reshards one tensor between torch tiles. ``src`` and ``dst`` are this rank's
        contiguous tiles on the communicator's GPU, or None for a side it does not hold.
        A side's local shape comes from its tensor, or from ``*_local_shape`` on a rank
        without it; the dtype from the tensors, or from ``dtype`` on a rank with neither.
        Bytes are moved as they are: both sides must use the same dtype."""
        import torch

        rank = self.rank
        dt = dtype
        for name, t in (("src", src), ("dst", dst)):
            if t is None:
                continue
            if dt is None:
                dt = t.dtype
            elif t.dtype != dt:
                raise ValueError(f"{name} is {t.dtype}, but the reshard moves {dt}")
        if dt is None:
            raise ValueError(f"rank {rank} holds neither side: pass dtype=")
        element_bytes = dt.itemsize

        def side(name, t, shape, mesh, placements):
            if (rank in mesh) != (t is not None):
                raise ValueError(
                    f"rank {rank} is {'' if rank in mesh else 'not '}in the {name} mesh "
                    f"{mesh}, but passed {'no' if t is None else 'a'} {name} tensor"
                )
            if t is None:
                if shape is None:
                    raise ValueError(
                        f"rank {rank} holds no {name}: pass {name}_local_shape="
                    )
                return (
                    _layout_of(
                        tuple(int(x) for x in shape),
                        element_bytes,
                        mesh,
                        tuple(placements),
                    ),
                    0,
                )
            if not t.is_cuda:
                raise ValueError(f"{name} must be a GPU tensor")
            if self._device is not None and t.get_device() != self._device:
                raise ValueError(
                    f"{name} is on cuda:{t.get_device()}, the communicator on cuda:{self._device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            if shape is not None and tuple(int(x) for x in shape) != tuple(t.shape):
                raise ValueError(
                    f"{name}_local_shape {tuple(shape)} != {name}.shape {tuple(t.shape)}"
                )
            return (
                _layout_of(tuple(t.shape), element_bytes, mesh, tuple(placements)),
                t.data_ptr(),
            )

        src_layout, src_ptr = side(
            "src", src, src_local_shape, src_mesh, src_placements
        )
        dst_layout, dst_ptr = side(
            "dst", dst, dst_local_shape, dst_mesh, dst_placements
        )
        if stream is None:
            handle = torch.cuda.current_stream().cuda_stream
        else:
            handle = (
                stream.cuda_stream if hasattr(stream, "cuda_stream") else int(stream)
            )
        self._native.reshard(src_layout, src_ptr, dst_layout, dst_ptr, handle)
        # The caching allocator must not hand these blocks out while another stream uses them.
        if (
            stream is not None
            and hasattr(stream, "cuda_stream")
            and stream != torch.cuda.current_stream()
        ):
            for t in (src, dst):
                if t is not None:
                    t.record_stream(stream)

    def check(self) -> None:
        """After the streams synchronized: raises RuntimeError if a transfer failed
        (a timeout or a bad chunk); the communicator is then unusable."""
        self._native.check()

    def detach(self) -> None:
        """Collective: releases the staging window and the device communicator."""
        self._native.detach()

    def __enter__(self) -> "Communicator":
        return self

    def __exit__(self, *exc) -> None:
        self.detach()


def attach(
    comm,
    config: Optional[Config] = None,
    *,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
) -> Communicator:
    """Collective, every rank in the same order, one thread per GPU: attaches M2N to a
    CCO communicator, a ``mori.cco.Communicator`` or a raw ``ccoComm*`` (then pass rank
    and world_size). The current device becomes the communicator's device."""
    if isinstance(comm, int):
        if rank is None or world_size is None:
            raise ValueError("a raw ccoComm* needs rank= and world_size=")
        ptr = comm
    else:
        ptr = comm.ptr
        rank = comm.rank if rank is None else rank
        world_size = comm.nranks if world_size is None else world_size
    device = None
    try:
        import torch

        device = torch.cuda.current_device()
    except Exception:
        pass
    native = _C.Communicator.attach(
        int(ptr), int(rank), int(world_size), (config or Config())._native()
    )
    return Communicator(native, device)
