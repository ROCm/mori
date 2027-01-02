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
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License

"""CCO high-level Communicator and resource classes."""

from __future__ import annotations

import pickle
import struct
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import mori.cco.cco as _cco


__all__ = [
    "UniqueId",
    "get_unique_id",
    "CCODevCommRequirements",
    "CCOResource",
    "AllocatedMemory",
    "RegisteredWindow",
    "ImportedWindow",
    "DevCommHandle",
    "Communicator",
    "communicator_of_window",
]


# Window handle -> the communicator it was registered on, for as long as the window
# is registered. Lets a library that is handed only a window (an arena's handle)
# allocate symmetric memory of its own on the same communicator.
_WINDOW_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def communicator_of_window(handle: int) -> Communicator | None:
    """The communicator `handle` was registered on, or None if no live window has it."""
    return _WINDOW_OWNERS.get(int(handle))


# ── UniqueId (pure-Python wrapper with pickle support) ───────────────────────


class UniqueId:
    """CCO unique identifier for communicator initialization.

    Wraps the Cython-level ``cco.UniqueId`` with pickle support so that
    ``mpi4py.MPI.Comm.bcast`` (lowercase ``b``, pickle-based) works
    out of the box.
    """

    def __init__(self, _internal: _cco.UniqueId | None = None) -> None:
        if _internal is None:
            _internal = _cco.UniqueId()
        self._internal: _cco.UniqueId = _internal

    def __bytes__(self) -> bytes:
        return self._internal.tobytes()

    def __getstate__(self) -> bytes:
        return bytes(self)

    def __setstate__(self, state: bytes) -> None:
        self._internal = _cco.UniqueId.frombytes(state)

    @staticmethod
    def from_bytes(b: bytes | bytearray | memoryview) -> UniqueId:
        return UniqueId(_cco.UniqueId.frombytes(bytes(b)))

    @property
    def ptr(self) -> _cco.UniqueId:
        return self._internal

    def __repr__(self) -> str:
        return f"<UniqueId: {bytes(self)[:8].hex()}...>"


def get_unique_id() -> UniqueId:
    """Generate a CCO rendezvous token (call on rank 0, then broadcast)."""
    return UniqueId(_cco.UniqueId.create())


class CCODevCommRequirements(_cco.DevCommRequirements):
    """CCO device communicator requirements.

    Initialised to safe defaults matching
    ``CCO_DEV_COMM_REQUIREMENTS_INITIALIZER``.  Override fields before
    passing to :py:meth:`Communicator.create_dev_comm`.
    """


# ── Resource base ─────────────────────────────────────────────────────────────


class CCOResource(ABC):
    """Abstract base for CCO communicator-owned resources."""

    def __init__(self, comm: Communicator) -> None:
        self._comm = comm
        self._closed = False

    @abstractmethod
    def _deallocate(self) -> None: ...

    def close(self) -> None:
        """Release the resource.  Safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        self._deallocate()
        try:  # untrack so a long-lived comm's resource list doesn't grow
            self._comm._resources.remove(self)
        except (ValueError, AttributeError):
            pass

    def _check_valid(self) -> None:
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} has already been closed")

    @property
    def is_valid(self) -> bool:
        return not self._closed


# ── AllocatedMemory ───────────────────────────────────────────────────────────


class AllocatedMemory(CCOResource):
    """Symmetric GPU memory allocated by CCO."""

    def __init__(
        self, comm: Communicator, size: int, cached: bool | None = None
    ) -> None:
        if cached is not None and not isinstance(cached, bool):
            raise TypeError(f"cached must be bool or None, got {type(cached).__name__}")
        super().__init__(comm)
        self._size = size
        if cached is None:
            self._ptr = _cco.mem_alloc(comm._raw, size)
        else:
            mem_type = _cco.MEM_CACHED if cached else _cco.MEM_UNCACHED
            self._ptr = _cco.mem_alloc_ex(comm._raw, size, mem_type)

    def _deallocate(self) -> None:
        if self._ptr:
            _cco.mem_free(self._comm._raw, self._ptr)
            self._ptr = 0

    @property
    def ptr(self) -> int:
        self._check_valid()
        return self._ptr

    @property
    def size(self) -> int:
        return self._size

    @property
    def uncached(self) -> bool:
        """True if this allocation is uncached, False if cached (or size == 0)."""
        self._check_valid()
        if not self._ptr:
            return False
        return _cco.mem_is_uncached(self._comm._raw, self._ptr)

    def __repr__(self) -> str:
        if not self.is_valid:
            return "<AllocatedMemory: closed>"
        return f"<AllocatedMemory: ptr={self._ptr:#x}, size={self._size}>"


# ── RegisteredWindow ──────────────────────────────────────────────────────────


class RegisteredWindow(CCOResource):
    """Window registered from a pointer allocated or imported by CCO."""

    def __init__(self, comm: Communicator, ptr: int, size: int) -> None:
        super().__init__(comm)
        self._ptr = ptr
        self._size = size
        self._handle = _cco.window_register_ptr(comm._raw, ptr, size)
        _WINDOW_OWNERS[self._handle] = comm

    def _deallocate(self) -> None:
        if self._handle:
            _WINDOW_OWNERS.pop(self._handle, None)
            _cco.window_deregister(self._comm._raw, self._handle)
            self._handle = 0

    @property
    def handle(self) -> int:
        self._check_valid()
        return self._handle

    @property
    def local_ptr(self) -> int:
        return self._ptr

    @property
    def size(self) -> int:
        return self._size

    def __repr__(self) -> str:
        if not self.is_valid:
            return "<RegisteredWindow: closed>"
        return f"<RegisteredWindow: handle={self._handle:#x}, size={self._size}>"


# ── ImportedWindow ────────────────────────────────────────────────────────────


class ImportedWindow(CCOResource):
    """Window backed by an EXTERNAL HIP VMM allocation (e.g. a torch.symm_mem
    tensor buffer) mapped into cco's flat LSA VA via ``ccoMemImport``.

    ``ext_ptr`` must point into a HIP VMM allocation exportable to the comm's
    handle type, at the same offset from the allocation base on every rank (torch
    >= 2.14 puts its signal pad before the data). ``local_ptr`` is the cco flat-VA
    alias of ``ext_ptr`` and window offset 0 is that byte; peers can
    address it through the LSA window just like a ``ccoMemAlloc`` buffer. Cleanup
    deregisters the window and frees the imported alias (unmap + drop the retained
    handle refcount); the external owner keeps its own mapping.
    """

    def __init__(self, comm: Communicator, ext_ptr: int, size: int) -> None:
        super().__init__(comm)
        self._ext_ptr = ext_ptr
        self._size = size
        # One call (ccoWindowRegister overload C): import the external buffer into
        # the flat LSA space and register the window; returns (handle, flat-VA ptr).
        self._handle, self._local_ptr = _cco.window_register_external(
            comm._raw, ext_ptr, size
        )
        _WINDOW_OWNERS[self._handle] = comm

    def _deallocate(self) -> None:
        if self._handle:
            _WINDOW_OWNERS.pop(self._handle, None)
            _cco.window_deregister(self._comm._raw, self._handle)
            self._handle = 0
        if self._local_ptr:
            _cco.mem_free(self._comm._raw, self._local_ptr)
            self._local_ptr = 0

    @property
    def handle(self) -> int:
        self._check_valid()
        return self._handle

    @property
    def local_ptr(self) -> int:
        """cco flat-VA alias of the external buffer (dereferenceable locally)."""
        return self._local_ptr

    @property
    def ext_ptr(self) -> int:
        return self._ext_ptr

    @property
    def size(self) -> int:
        return self._size

    def __repr__(self) -> str:
        if not self.is_valid:
            return "<ImportedWindow: closed>"
        return (
            f"<ImportedWindow: handle={self._handle:#x}, "
            f"local_ptr={self._local_ptr:#x}, ext_ptr={self._ext_ptr:#x}, "
            f"size={self._size}>"
        )


# ── DevCommHandle ─────────────────────────────────────────────────────────────


class DevCommHandle(CCOResource):
    """Device communicator resource wrapping ``ccoDevComm``."""

    def __init__(
        self,
        comm: Communicator,
        requirements: _cco.DevCommRequirements | None = None,
    ) -> None:
        super().__init__(comm)
        if requirements is None:
            requirements = _cco.DevCommRequirements()
        self._dev_comm = _cco.dev_comm_create(comm._raw, requirements)

    def _deallocate(self) -> None:
        if self._dev_comm is not None:
            _cco.dev_comm_destroy(self._comm._raw, self._dev_comm)
            self._dev_comm = None

    @property
    def ptr(self) -> int:
        self._check_valid()
        return self._dev_comm.ptr

    @property
    def rank(self) -> int:
        self._check_valid()
        return self._dev_comm.rank

    @property
    def world_size(self) -> int:
        self._check_valid()
        return self._dev_comm.world_size

    @property
    def lsa_size(self) -> int:
        self._check_valid()
        return self._dev_comm.lsa_size

    @property
    def lsa_rank(self) -> int:
        self._check_valid()
        return self._dev_comm.lsa_rank

    @property
    def flat_base(self) -> int:
        self._check_valid()
        return self._dev_comm.flat_base

    @property
    def per_rank_size(self) -> int:
        self._check_valid()
        return self._dev_comm.per_rank_size

    @property
    def sdma_num_queue(self) -> int:
        """SDMA queues per peer this communicator actually connected.

        Not the requested count: queues belong to the communicator, which keeps
        the largest count asked for when this device communicator was created.
        It is 0 when no device communicator on the communicator has asked
        (``sdma_queue_count`` 0), and also -- with a logged error but no
        failure -- when the library was built BUILD_CCO_SDMA=OFF,
        MORI_ENABLE_SDMA is unset, the ranks ask for different counts, or any
        rank lacks a queue for one of its LSA peers. Every ccoSdma put on such a
        communicator moves no bytes.
        """
        self._check_valid()
        return self._dev_comm.sdma_num_queue

    @property
    def sdma_paired_engines(self) -> bool:
        """True when, on every rank, each peer's SDMA queues q and q ^ 1 (q even)
        sit on different engines."""
        self._check_valid()
        return self._dev_comm.sdma_paired_engines

    def __repr__(self) -> str:
        if not self.is_valid:
            return "<DevCommHandle: closed>"
        return (
            f"<DevCommHandle: ptr={self.ptr:#x}, rank={self.rank}, "
            f"world_size={self.world_size}, lsa_size={self.lsa_size}>"
        )


_FAULTS = {
    _cco.COMM_TIMEOUT: "timeout",
    _cco.COMM_ABORTED: "aborted",
    _cco.COMM_NETWORK: "network",
}


@dataclass(frozen=True)
class CommFault:
    """Why a rank's kernels stopped waiting: its first wait that gave up."""

    kind: str  # "timeout", "aborted", or "network": the NIC reported a failed operation
    peer: int | None  # the rank it waited for; None: not one rank
    where: str  # which wait, up to 8 characters named by the op

    def __str__(self) -> str:
        peer = "" if self.peer is None else f" for rank {self.peer}"
        return f"wait {self.where!r}{peer} ended by {self.kind}"


# ── Communicator ──────────────────────────────────────────────────────────────


class Communicator:
    """CCO communicator for intra- and inter-node symmetric memory operations."""

    DEFAULT_PER_RANK_VMM: int = 4 * 1024 * 1024 * 1024

    def __init__(self) -> None:
        self._raw: _cco.Comm | None = None
        self._resources: list[CCOResource] = []
        self._rank: int | None = None
        self._nranks: int | None = None
        # The same bytes on every rank of this communicator, and on no other live one.
        self._uid: bytes = b""
        #: How many times skip_ranks() was called. Ops refuse routing from before.
        self.skip_epoch = 0

    @staticmethod
    def get_unique_id() -> UniqueId:
        """Generate a rendezvous token on rank 0."""
        return get_unique_id()

    @classmethod
    def init(
        cls,
        nranks: int,
        rank: int,
        unique_id: UniqueId,
        per_rank_vmm: int = DEFAULT_PER_RANK_VMM,
    ) -> Communicator:
        """Collective: create a CCO communicator."""
        comm = cls()
        uid = unique_id.ptr if isinstance(unique_id, UniqueId) else unique_id
        comm._raw = _cco.comm_create(uid, nranks, rank, per_rank_vmm)
        comm._uid = uid.tobytes()
        comm._rank = rank
        comm._nranks = nranks
        return comm

    def destroy(self) -> None:
        """Destroy the communicator and free all owned resources."""
        self.close_all_resources()
        if self._raw is not None:
            _cco.comm_destroy(self._raw)
            self._raw = None

    def close_all_resources(self) -> None:
        """Close all tracked resources (best-effort; errors are suppressed)."""
        for r in reversed(list(self._resources)):  # snapshot: close() untracks
            try:
                r.close()
            except Exception:
                pass
        self._resources.clear()

    @property
    def is_valid(self) -> bool:
        return self._raw is not None

    @property
    def rank(self) -> int:
        self._check_valid("get rank")
        return self._rank  # type: ignore[return-value]

    @property
    def nranks(self) -> int:
        self._check_valid("get nranks")
        return self._nranks  # type: ignore[return-value]

    @property
    def lsa_size(self) -> int:
        """Ranks whose windows this rank reaches through the flat VA (its LSA team):
        the ranks on its host, or its UALink vPOD when that spans hosts."""
        self._check_valid("get lsa_size")
        return _cco.comm_lsa_size(self._raw)

    @property
    def ptr(self) -> int:
        self._check_valid("get ptr")
        return self._raw.ptr  # type: ignore[union-attr]

    def _check_valid(self, op: str = "use") -> None:
        if not self.is_valid:
            raise RuntimeError(f"Cannot {op}: Communicator has been destroyed")

    def alloc_mem(self, size: int, cached: bool | None = None) -> AllocatedMemory:
        """Allocate symmetric GPU memory, using the CCO default if cached is None.

        True forces cached memory; False requests uncached memory (falling back
        to cached on ROCm < 7.14 or if HIP rejects the type — check `.uncached`
        for the actual result). Non-bool values raise TypeError. Use the same
        setting across ranks for symmetric memory.
        """
        self._check_valid("alloc_mem")
        r = AllocatedMemory(self, size, cached=cached)
        self._resources.append(r)
        return r

    def register_window(self, ptr: int, size: int) -> RegisteredWindow:
        self._check_valid("register_window")
        r = RegisteredWindow(self, ptr, size)
        self._resources.append(r)
        return r

    def register_external_window(self, ext_ptr: int, size: int) -> ImportedWindow:
        """Register an EXTERNAL HIP VMM allocation (e.g. a torch.symm_mem tensor
        buffer) into the flat LSA space without copying: imports its physical
        handle into a flat-VA slot, then registers it as a P2P/LSA window.
        Collective — all ranks call in the same order with the same size, and
        ``ext_ptr`` must sit at the same offset in its allocation on every rank.
        """
        self._check_valid("register_external_window")
        r = ImportedWindow(self, ext_ptr, size)
        self._resources.append(r)
        return r

    def create_dev_comm(
        self,
        requirements: CCODevCommRequirements | None = None,
    ) -> DevCommHandle:
        self._check_valid("create_dev_comm")
        reqs = requirements if requirements is not None else CCODevCommRequirements()
        r = DevCommHandle(self, reqs)
        self._resources.append(r)
        return r

    def barrier(self) -> None:
        self._check_valid("barrier")
        _cco.barrier_all(self._raw)

    def exchange(self, obj: Any) -> list[Any]:
        """Every rank's ``obj``, in rank order. Collective, on the host."""
        self._check_valid("exchange")
        data, n = pickle.dumps(obj), self.nranks
        sizes = struct.unpack(
            f"{n}q", _cco.all_gather(self._raw, struct.pack("q", len(data)), n)
        )
        width = max(sizes)
        rows = _cco.all_gather(self._raw, data.ljust(width, b"\0"), n)
        return [pickle.loads(rows[r * width :][: sizes[r]]) for r in range(n)]

    # ── bounded waits (MORI-CCO-GUIDE.md §5); all local to this rank ──

    def set_wait_timeout(self, seconds: float | None) -> None:
        """Limit every single wait for a peer in this rank's kernels; None or 0: no limit,
        the default. Kernels already queued follow it too."""
        self._check_valid("set_wait_timeout")
        _cco.comm_set_wait_timeout(self._raw, seconds or 0)

    def abort(self) -> None:
        """End the running and later waits of this rank, until :meth:`clear_fault`. Makes no HIP
        call, so any thread may call it while a kernel hangs."""
        self._check_valid("abort")
        _cco.comm_abort(self._raw)

    @property
    def fault(self) -> CommFault | None:
        """The first wait of this rank that gave up, or None. Read it after the kernels in
        question have finished. No HIP call."""
        self._check_valid("get fault")
        found = _cco.comm_get_fault(self._raw)
        if found is None:
            return None
        code, peer, where = found
        return CommFault(_FAULTS[code], None if peer < 0 else peer, where)

    def skip_ranks(self, ranks) -> None:
        """Let ops that support it (``op.can_skip_ranks``) go on without ``ranks``, which are
        gone: nothing is sent to them or awaited from them. Every other rank makes the same call
        with its kernels finished, then resets its ops. ``()`` takes everyone back."""
        self._check_valid("skip_ranks")
        _cco.comm_skip_ranks(self._raw, ranks)
        self.skip_epoch += 1

    def clear_fault(self) -> None:
        """Forget a fault or an abort, once this rank's kernels have finished and the ops have
        reset their state."""
        self._check_valid("clear_fault")
        _cco.comm_clear_fault(self._raw)

    def __repr__(self) -> str:
        if not self.is_valid:
            return "<Communicator: destroyed>"
        return (
            f"<Communicator: rank={self._rank}/{self._nranks}, "
            f"ptr={self._raw.ptr:#x}>"
        )  # type: ignore[union-attr]

    def __enter__(self) -> Communicator:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
