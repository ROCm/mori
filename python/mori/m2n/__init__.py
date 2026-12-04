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
are planned and launched as one set when the block ends. Pairs within a node move over
xGMI (or SDMA), pairs across nodes through the NIC (GDA).

A set moved again and again between the same tensors (weights at every update) can be
prepared once from its layouts, bound once to its tensors, and then executed: each
execution is one launch, whatever the number of tensors.

    plan = m.prepare([m2n.Entry((4096, 4096), torch.bfloat16,
                                src_mesh=m2n.Mesh([4], 0), src_placements=[m2n.Shard(0)],
                                dst_mesh=m2n.Mesh([4], 4), dst_placements=[m2n.Shard(1)])])
    with plan.bind([src], [dst]) as b:  # None for a side this rank does not hold
        for step in range(steps):
            b.execute()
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
    "Entry",
    "Plan",
    "Binding",
    "attach",
    "layout",
    "local_shape",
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


@dataclass(frozen=True)
class Entry:
    """One tensor of a prepared set, described without the tensor: its global shape, its
    dtype (a torch dtype, or the element width in bytes), and both sides' meshes and
    placements. Each side's tile shape follows (``local_shape``)."""

    global_shape: Tuple[int, ...]
    dtype: Any
    src_mesh: Mesh
    src_placements: Tuple[Placement, ...]
    dst_mesh: Mesh
    dst_placements: Tuple[Placement, ...]

    def __post_init__(self):
        object.__setattr__(
            self, "global_shape", tuple(int(x) for x in self.global_shape)
        )
        object.__setattr__(self, "src_placements", tuple(self.src_placements))
        object.__setattr__(self, "dst_placements", tuple(self.dst_placements))

    @property
    def element_bytes(self) -> int:
        return self.dtype if isinstance(self.dtype, int) else self.dtype.itemsize

    def layouts(self) -> Tuple[TensorLayout, TensorLayout]:
        """The (src, dst) layouts the planner takes."""
        eb = self.element_bytes
        return (
            _layout_of(
                local_shape(self.global_shape, self.src_mesh, self.src_placements),
                eb,
                self.src_mesh,
                self.src_placements,
            ),
            _layout_of(
                local_shape(self.global_shape, self.dst_mesh, self.dst_placements),
                eb,
                self.dst_mesh,
                self.dst_placements,
            ),
        )


def _in_layout_mesh(t: TensorLayout, rank: int) -> bool:
    return t.start_rank <= rank < t.start_rank + math.prod(t.mesh_dims)


class Plan:
    """A set of reshards prepared once from its layouts (``Communicator.prepare``): the
    owner of every fragment and this rank's streams, without addresses. Bind it to this
    rank's tiles, then execute the binding as often as needed."""

    def __init__(self, comm: "Communicator", native: Any, layouts: list, dtypes: list):
        self._comm = comm
        self._native = native
        self._layouts = layouts  # (src, dst) TensorLayouts per entry
        self._dtypes = dtypes  # per entry: a torch dtype, or None when given in bytes

    def __len__(self) -> int:
        return len(self._layouts)

    @property
    def send_bytes(self) -> int:
        """Bytes this rank sends per execution."""
        return self._native.send_bytes

    @property
    def recv_bytes(self) -> int:
        """Bytes this rank receives per execution."""
        return self._native.recv_bytes

    def bind_raw(self, src_ptrs: Sequence[int], dst_ptrs: Sequence[int]) -> "Binding":
        """The torch-free form: one device pointer per entry and side, 0 where this rank
        holds no tile. The tiles must stay allocated until the binding is closed."""
        handle = self._comm._native.bind(
            self._native, [int(p) for p in src_ptrs], [int(p) for p in dst_ptrs]
        )
        return Binding(self._comm, handle, ())

    def bind(self, srcs: Sequence[Any], dsts: Sequence[Any]) -> "Binding":
        """Binds this rank's tile of every entry, in the plan's order: contiguous tensors
        on the communicator's GPU with the entry's tile shape, or None for a side this
        rank does not hold. The binding keeps the tensors alive until it is closed."""
        n = len(self._layouts)
        if len(srcs) != n or len(dsts) != n:
            raise ValueError(
                f"{len(srcs)} sources and {len(dsts)} destinations for a plan of {n} entries"
            )
        rank = self._comm.rank
        device = self._comm._device
        ptrs = ([], [])
        kept = []
        for i, ((src_l, dst_l), dt) in enumerate(zip(self._layouts, self._dtypes)):
            for side, (name, t, lay) in enumerate(
                (("src", srcs[i], src_l), ("dst", dsts[i], dst_l))
            ):
                held = _in_layout_mesh(lay, rank)
                if held != (t is not None):
                    raise ValueError(
                        f"entry {i}: rank {rank} is {'' if held else 'not '}in the {name} "
                        f"mesh, but passed {'no' if t is None else 'a'} {name} tensor"
                    )
                if t is None:
                    ptrs[side].append(0)
                    continue
                if not t.is_cuda:
                    raise ValueError(f"entry {i}: {name} must be a GPU tensor")
                if device is not None and t.get_device() != device:
                    raise ValueError(
                        f"entry {i}: {name} is on cuda:{t.get_device()}, "
                        f"the communicator on cuda:{device}"
                    )
                if not t.is_contiguous():
                    raise ValueError(f"entry {i}: {name} must be contiguous")
                if tuple(t.shape) != tuple(lay.local_shape):
                    raise ValueError(
                        f"entry {i}: {name} has shape {tuple(t.shape)}, "
                        f"the plan's tile is {tuple(lay.local_shape)}"
                    )
                if dt is not None and t.dtype != dt:
                    raise ValueError(f"entry {i}: {name} is {t.dtype}, the plan's {dt}")
                if t.element_size() != lay.element_bytes:
                    raise ValueError(
                        f"entry {i}: {name} has {t.element_size()}-byte elements, "
                        f"the plan {lay.element_bytes}"
                    )
                ptrs[side].append(t.data_ptr())
                kept.append(t)
        handle = self._comm._native.bind(self._native, ptrs[0], ptrs[1])
        return Binding(self._comm, handle, tuple(kept))


class Binding:
    """A plan bound to fixed tiles (``Plan.bind``): its tables are built and uploaded
    once, so each ``execute`` is a single launch."""

    def __init__(self, comm: "Communicator", handle: int, tensors: tuple):
        self._comm = comm
        self._handle = handle
        self._tensors = tensors

    def execute(self, stream=None) -> None:
        """Stream-ordered, like ``reshard``: every rank executes its bindings of the same
        plans in the same order, interleaved alike with its other calls, and outside
        groups. ``stream``: a torch stream or a hipStream_t value; the current stream
        when None."""
        if self._handle is None:
            raise RuntimeError("the binding is closed")
        if stream is None:
            import torch

            handle = torch.cuda.current_stream().cuda_stream
        else:
            handle = (
                stream.cuda_stream if hasattr(stream, "cuda_stream") else int(stream)
            )
        self._comm._native.execute(self._handle, handle)

    def close(self) -> None:
        """Waits until the binding's executions have passed, then releases its tables and
        the tensors it kept alive."""
        if self._handle is not None:
            handle, self._handle = self._handle, None
            self._comm._native.unbind(handle)
        self._tensors = ()

    def __enter__(self) -> "Binding":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except (
            Exception
        ):  # noqa: BLE001 - interpreter teardown, or a failed communicator
            pass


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

    def prepare(self, entries: Sequence[Any]) -> Plan:
        """Plans a set of reshards once, from its layouts alone: ``Entry`` values, or
        (src, dst) ``TensorLayout`` pairs. Local, no traffic; every rank prepares the same
        set (the same entries in the same order), including ranks in neither mesh.
        Owners are chosen within the set, as for a group."""
        layouts, dtypes = [], []
        for e in entries:
            if isinstance(e, Entry):
                layouts.append(e.layouts())
                dtypes.append(None if isinstance(e.dtype, int) else e.dtype)
            else:
                src, dst = e
                layouts.append((src, dst))
                dtypes.append(None)
        return Plan(self, self._native.prepare(layouts), layouts, dtypes)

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
