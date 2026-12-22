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
import pytest
import mori.shmem as shmem
from tests.python.utils import TorchDistContext, get_free_port
import torch


def _test_shmem_apis(rank, world_size, port):
    """Test all shmem APIs under a single torch-based init/finalize cycle."""
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        shmem.shmem_torch_process_group_init("default")

        # -- init --
        assert rank == shmem.shmem_mype()
        assert world_size == shmem.shmem_npes()

        # -- barrier --
        shmem.shmem_barrier_all()

        # -- malloc --
        size = 4096
        ptr = shmem.shmem_malloc(size)
        assert ptr != 0, "shmem_malloc returned NULL"

        aligned_ptr = shmem.shmem_malloc_align(256, size)
        assert aligned_ptr != 0, "shmem_malloc_align returned NULL"
        assert aligned_ptr % 256 == 0, f"Memory not aligned: 0x{aligned_ptr:x}"

        shmem.shmem_barrier_all()

        shmem.shmem_free(ptr)
        shmem.shmem_free(aligned_ptr)

        # -- barrier on stream --
        stream = torch.cuda.Stream()
        shmem.shmem_barrier_on_stream(stream)
        stream.synchronize()

        shmem.shmem_barrier_on_stream()
        torch.cuda.synchronize()

        shmem.shmem_barrier_all()

        # -- buffer register --
        tensor = torch.ones(1024, device="cuda", dtype=torch.float32)
        tensor_ptr = tensor.data_ptr()
        tensor_size = tensor.element_size() * tensor.numel()

        ret = shmem.shmem_buffer_register(tensor_ptr, tensor_size)
        assert ret == 0, f"shmem_buffer_register failed with code {ret}"

        shmem.shmem_barrier_all()

        ret = shmem.shmem_buffer_deregister(tensor_ptr, tensor_size)
        assert ret == 0, f"shmem_buffer_deregister failed with code {ret}"

        shmem.shmem_finalize()


def _test_uniqueid_init(rank, world_size, port):
    """Test UniqueID-based initialization"""
    import os
    import time
    import shutil

    # For single-node testing, use loopback interface
    os.environ["MORI_SOCKET_IFNAME"] = "lo"

    uid_dir = f"/tmp/mori_shmem_test_{port}"
    uid_file = os.path.join(uid_dir, "uniqueid")
    ready_file = os.path.join(uid_dir, f"ready_{rank}")

    try:
        # Create directory (rank 0 only)
        if rank == 0:
            os.makedirs(uid_dir, exist_ok=True)

            # Rank 0 generates unique ID
            unique_id = shmem.shmem_get_unique_id()
            assert (
                len(unique_id) == 128
            ), f"Unique ID should be 128 bytes, got {len(unique_id)}"

            # Write to file for other ranks
            with open(uid_file, "wb") as f:
                f.write(unique_id)

            # Signal that file is ready
            with open(ready_file, "w") as f:
                f.write("ready")
        else:
            # Other ranks wait for directory
            max_wait = 30
            for i in range(max_wait * 10):
                if os.path.exists(uid_dir):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(f"Rank {rank}: Timeout waiting for directory")

            # Wait for rank 0's ready signal
            rank0_ready = os.path.join(uid_dir, "ready_0")
            for i in range(max_wait * 10):
                if os.path.exists(rank0_ready) and os.path.exists(uid_file):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(f"Rank {rank}: Timeout waiting for unique ID file")

            # Read unique ID
            with open(uid_file, "rb") as f:
                unique_id = f.read()

        # Verify we have the unique_id
        assert (
            len(unique_id) == 128
        ), f"Rank {rank}: Invalid unique ID length: {len(unique_id)}"

        # Small delay to avoid thundering herd
        time.sleep(0.01 * rank)

        # Initialize with unique ID (no need to wait for other ranks)
        print(f"Rank {rank}: Starting shmem_init_attr...", flush=True)
        ret = shmem.shmem_init_attr(
            shmem.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, world_size, unique_id
        )
        print(f"Rank {rank}: shmem_init_attr returned {ret}")
        assert ret == 0, f"shmem_init_attr failed with code {ret}"

        # Verify
        my_rank = shmem.shmem_mype()
        npes = shmem.shmem_npes()
        assert my_rank == rank, f"Rank mismatch: expected {rank}, got {my_rank}"
        assert (
            npes == world_size
        ), f"World size mismatch: expected {world_size}, got {npes}"

        # Test barrier
        print(f"Rank {rank}: Calling shmem_barrier_all...")
        shmem.shmem_barrier_all()
        print(f"Rank {rank}: Barrier passed")

        # Test shmem_malloc APIs
        print(f"Rank {rank}: Testing shmem_malloc...")
        ptr1 = shmem.shmem_malloc(4096)
        assert ptr1 != 0, f"Rank {rank}: shmem_malloc returned NULL"

        ptr2 = shmem.shmem_malloc_align(256, 8192)
        assert ptr2 != 0, f"Rank {rank}: shmem_malloc_align returned NULL"
        assert ptr2 % 256 == 0, f"Rank {rank}: Memory not aligned: 0x{ptr2:x}"

        # Barrier before freeing
        shmem.shmem_barrier_all()

        # Free memory
        shmem.shmem_free(ptr1)
        shmem.shmem_free(ptr2)
        print(f"Rank {rank}: shmem_malloc tests passed")

        shmem.shmem_finalize()
        print(f"Rank {rank}: Finalized")

    finally:
        # Cleanup - rank 0 waits for all others to finish
        if rank == 0:
            # Wait for all ranks to signal ready
            time.sleep(2.0)
            # Clean up directory
            if os.path.exists(uid_dir):
                shutil.rmtree(uid_dir, ignore_errors=True)


def _mori_hip():
    """The HIP runtime mori links. A torch wheel can map a second copy with its own state; a
    symbol looked up through mori's library resolves in its dependencies."""
    import ctypes
    import os

    import mori

    return ctypes.CDLL(
        os.path.join(os.path.dirname(mori.__file__), "libmori_application.so")
    )


def _hip_last_error():
    import ctypes

    hip = _mori_hip()
    hip.hipGetErrorName.restype = ctypes.c_char_p
    return hip.hipGetErrorName(hip.hipGetLastError()).decode()


def _ipc_export_frees_memory():
    """Whether hipFree returns memory exported with hipIpcGetMemHandle to the device. Some HIP
    runtimes keep it; static heap and isolation export every allocation."""
    import ctypes

    hip = _mori_hip()
    size = 128 << 20
    ptr = ctypes.c_void_p()
    handle = ctypes.create_string_buffer(64)  # hipIpcMemHandle_t
    assert hip.hipSetDevice(torch.cuda.current_device()) == 0
    torch.cuda.synchronize()
    before = torch.cuda.mem_get_info()[0]
    assert hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(size)) == 0
    assert hip.hipIpcGetMemHandle(handle, ptr) == 0
    assert hip.hipFree(ptr) == 0
    return before - torch.cuda.mem_get_info()[0] < size // 2


def _settled_free_memory():
    """Free device memory once it stops rising: some kernels return a freed VMM chunk a few ms
    after hipMemRelease."""
    import time

    best = torch.cuda.mem_get_info()[0]
    deadline = time.monotonic() + 2.0
    quiet_until = time.monotonic() + 0.2
    while time.monotonic() < min(deadline, quiet_until):
        time.sleep(0.02)
        free = torch.cuda.mem_get_info()[0]
        if free > best:
            best, quiet_until = free, time.monotonic() + 0.2
    return best


def _checks_free_memory(rank, mode):
    if mode == "vmm_heap" or _ipc_export_frees_memory():
        return True
    print(
        f"Rank {rank}: hipFree keeps IPC-exported memory here; free memory not checked"
    )
    return False


def _test_finalize_with_live_allocations(rank, world_size, port, mode, sdma):
    """shmem_finalize with allocations still live: no error is left pending for the caller's
    next HIP call, and a second init/finalize cycle starts from the same free memory."""
    import os

    os.environ["MORI_SHMEM_MODE"] = mode
    os.environ["MORI_ENABLE_SDMA"] = "1" if sdma else "0"
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        check_free = _checks_free_memory(rank, mode)
        free = []
        for _ in range(2):
            shmem.shmem_torch_process_group_init("default")
            # Large enough that a leaked allocation shows in free memory.
            live = [shmem.shmem_malloc(128 << 20) for _ in range(4)]
            assert all(live), "shmem_malloc returned NULL"
            shmem.shmem_free(shmem.shmem_malloc(128 << 20))
            torch.cuda.synchronize()
            assert _hip_last_error() == "hipSuccess"
            shmem.shmem_finalize()
            assert (
                _hip_last_error() == "hipSuccess"
            ), "shmem_finalize left a HIP error pending"
            # The first kernel after finalize: torch checks the last error after the launch.
            assert torch.ones(1024, device="cuda").sum().item() == 1024
            torch.distributed.barrier()
            torch.cuda.synchronize()
            free.append(_settled_free_memory())
        # Every rank freed its allocations and closed its mappings of the peers' memory.
        assert not check_free or abs(free[1] - free[0]) < (
            256 << 20
        ), f"free memory {free[0]} -> {free[1]}"


def _test_register_shmem_buffer(rank, world_size, port, mode):
    """Registering a shmem_malloc'd buffer again shares its object: deregistering it leaves the
    buffer to shmem_free, and finalize releases it once. A handle destroyed after finalize, or in
    the next session, frees nothing that session owns."""
    import os

    os.environ["MORI_SHMEM_MODE"] = mode
    os.environ["MORI_ENABLE_SDMA"] = "1"
    from mori.ccl import AllgatherSdma

    n = 1 << 16
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        check_free = _checks_free_memory(rank, mode)
        free = []
        ag = None
        for _ in range(2):
            shmem.shmem_torch_process_group_init("default")
            # Registers its shmem_malloc'd transit buffers on top of their allocation. The
            # previous cycle's handle is destroyed after this one is built, likely at the same
            # addresses.
            ag = AllgatherSdma(
                rank,
                world_size,
                input_buffer_size=n * 4,
                output_buffer_size=n * 4 * world_size,
            )
            out = shmem.mori_shmem_create_tensor((n * world_size,), torch.uint32)
            ag.register_output_buffer(out)
            ag.deregister_output_buffer(out)
            inp = torch.full((n,), rank + 1, dtype=torch.uint32, device="cuda")
            assert ag(inp, out, n)
            torch.cuda.synchronize()
            want = torch.arange(1, world_size + 1, dtype=torch.int32, device="cuda")
            assert torch.equal(
                out.view(torch.int32), want.repeat_interleave(n)
            ), "allgather after deregister"
            torch.distributed.barrier()
            shmem.shmem_finalize()  # ag's buffers and out are still live
            assert (
                _hip_last_error() == "hipSuccess"
            ), "shmem_finalize left a HIP error pending"
            assert torch.ones(1024, device="cuda").sum().item() == 1024
            torch.distributed.barrier()
            torch.cuda.synchronize()
            free.append(_settled_free_memory())
        del ag
        assert _hip_last_error() == "hipSuccess"
        assert not check_free or abs(free[1] - free[0]) < (
            256 << 20
        ), f"free memory {free[0]} -> {free[1]}"


def _allgather_handles(rank, world_size, n, count):
    from mori.ccl import AllgatherSdma

    return [
        AllgatherSdma(
            rank,
            world_size,
            input_buffer_size=n * 4,
            output_buffer_size=n * 4 * world_size,
        )
        for _ in range(count)
    ]


def _gathers_into(ag, out, rank, world_size, n):
    """Whether ag gathers every rank's (rank + 1) into out."""
    out.zero_()
    torch.cuda.synchronize()
    torch.distributed.barrier()  # no peer writes into out before it is cleared
    inp = torch.full((n,), rank + 1, dtype=torch.uint32, device="cuda")
    assert ag(inp, out, n)
    torch.cuda.synchronize()
    want = torch.arange(1, world_size + 1, dtype=torch.int32, device="cuda")
    return torch.equal(out.view(torch.int32), want.repeat_interleave(n))


def _test_register_other_peers(rank, world_size, port):
    """A buffer pooled with other peers is not shared: every PE rejects the registration, and
    the pooled one keeps working."""
    import os

    os.environ["MORI_ENABLE_SDMA"] = "1"
    n = 1 << 16
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        shmem.shmem_torch_process_group_init("default")
        ag1, ag2, ag3 = _allgather_handles(rank, world_size, n, 3)
        a = torch.zeros(n * world_size, dtype=torch.uint32, device="cuda")
        b = torch.zeros_like(a)
        ag1.register_output_buffer(a)
        ag2.register_output_buffer(a)  # every PE names a: shared
        assert _gathers_into(ag2, a, rank, world_size, n), "shared registration"
        # PE 0 names a, pooled with every PE's a; the others name b.
        with pytest.raises(RuntimeError):
            ag3.register_output_buffer(a if rank == 0 else b)
        assert not ag3.is_output_registered(a if rank == 0 else b)
        assert _gathers_into(ag1, a, rank, world_size, n), "first registration"
        ag1.deregister_output_buffer(a)
        torch.distributed.barrier()
        del ag1, ag2, ag3
        shmem.shmem_finalize()
        assert _hip_last_error() == "hipSuccess"


def _test_reregister_after_free(rank, world_size, port):
    """A buffer registered twice and deregistered once leaves the pool: memory allocated later
    at its address gets its own registration, not the freed buffer's mappings."""
    import ctypes
    import os

    from mori.shmem.tensor_utils import MoriShmemBuffer

    os.environ["MORI_ENABLE_SDMA"] = "1"
    # HIP hands a freed 4 MiB buffer's address back with new memory; smaller buffers can come
    # back with the old memory, where a stale mapping still works.
    nbytes = 4 << 20
    n = nbytes // 4 // world_size
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        shmem.shmem_torch_process_group_init("default")
        hip = _mori_hip()
        assert hip.hipSetDevice(torch.cuda.current_device()) == 0

        def raw_buffer():
            ptr = ctypes.c_void_p()
            assert hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)) == 0
            buf = MoriShmemBuffer(ptr.value, nbytes, torch.uint8)
            return ptr, torch.as_tensor(buf, device="cuda").view(torch.uint32)

        ag1, ag2 = _allgather_handles(rank, world_size, n, 2)
        p, tp = raw_buffer()
        ag1.register_output_buffer(tp)
        ag2.register_output_buffer(tp)  # never deregistered before q is registered
        ag1.deregister_output_buffer(tp)
        del tp
        torch.cuda.synchronize()
        # HIP can fail to export new memory at an address a peer still maps.
        torch.distributed.barrier()
        assert hip.hipFree(p) == 0
        q, tq = raw_buffer()
        print(f"Rank {rank}: freed address reused: {q.value == p.value}")
        ag1.register_output_buffer(tq)
        assert _gathers_into(ag1, tq, rank, world_size, n), "buffer at a freed address"
        ag1.deregister_output_buffer(tq)
        torch.distributed.barrier()
        del ag1, ag2, tq
        torch.cuda.synchronize()
        assert hip.hipFree(q) == 0
        shmem.shmem_finalize()
        assert _hip_last_error() == "hipSuccess"


def _test_init_fails_on_every_pe(rank, world_size, port):
    """With rank 0 short of fds, the VMM heap cannot allocate its internal sync buffer: init
    fails on every PE, and once rank 0 closes the fds a retry succeeds with a stream barrier.
    """
    import os
    import resource

    os.environ["MORI_SHMEM_MODE"] = "vmm_heap"
    os.environ["MORI_SHMEM_HEAP_SIZE"] = str(256 << 20)
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        old = resource.getrlimit(resource.RLIMIT_NOFILE)
        held = []
        if rank == 0:
            # Above the limit init raises to, so only the fds held below decide.
            lim = min(old[1], 4096)
            resource.setrlimit(resource.RLIMIT_NOFILE, (lim, old[1]))
            # Fill the top of the table: 60 slots stay free, below the 64-fd margin VMM
            # allocation keeps, and init's own fds keep low numbers.
            null = os.open(os.devnull, os.O_RDONLY)
            used = {int(f) for f in os.listdir("/proc/self/fd")}
            free = [fd for fd in range(lim - 1, -1, -1) if fd not in used]
            held = [os.dup2(null, fd) for fd in free[: len(free) - 60]] + [null]
        ret = shmem.shmem_torch_process_group_init("default")
        for fd in held:
            os.close(fd)
        rets = [None] * world_size
        torch.distributed.all_gather_object(rets, ret)
        assert all(r != 0 for r in rets), f"init results {rets}"

        assert shmem.shmem_torch_process_group_init("default") == 0
        ptr = shmem.shmem_malloc(1 << 20)
        assert ptr != 0
        stream = torch.cuda.Stream()
        shmem.shmem_barrier_on_stream(stream)
        stream.synchronize()
        shmem.shmem_barrier_all()
        shmem.shmem_free(ptr)
        shmem.shmem_finalize()
        resource.setrlimit(resource.RLIMIT_NOFILE, old)


@pytest.mark.parametrize("world_size", (2, 4, 8))
def test_shmem_apis(world_size):
    """Test shmem APIs (init, malloc, barrier, stream barrier, buffer register)"""
    torch.multiprocessing.spawn(
        _test_shmem_apis,
        args=(world_size, get_free_port()),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("world_size", (2, 4, 8))
def test_uniqueid_init(world_size):
    """Test UniqueID-based initialization (without PyTorch distributed)"""
    torch.multiprocessing.spawn(
        _test_uniqueid_init,
        args=(world_size, get_free_port()),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("sdma", (False, True))
@pytest.mark.parametrize("mode", ("static_heap", "vmm_heap", "isolation"))
@pytest.mark.parametrize("world_size", (2, 8))
def test_finalize_with_live_allocations(world_size, mode, sdma):
    """shmem_finalize releases allocations that are still live (issue #1169)"""
    torch.multiprocessing.spawn(
        _test_finalize_with_live_allocations,
        args=(world_size, get_free_port(), mode, sdma),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("mode", ("static_heap", "vmm_heap", "isolation"))
@pytest.mark.parametrize("world_size", (2, 8))
def test_register_shmem_buffer(world_size, mode):
    """Symmetric registration of a shmem_malloc'd buffer (AllgatherSdma's own buffers)"""
    torch.multiprocessing.spawn(
        _test_register_shmem_buffer,
        args=(world_size, get_free_port(), mode),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("world_size", (2, 8))
def test_register_other_peers(world_size):
    """A registration whose pointer is pooled with other peers fails on every PE"""
    torch.multiprocessing.spawn(
        _test_register_other_peers,
        args=(world_size, get_free_port()),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("world_size", (2, 8))
def test_reregister_after_free(world_size):
    """Registering memory at a freed, deregistered buffer's address maps the new memory"""
    torch.multiprocessing.spawn(
        _test_reregister_after_free,
        args=(world_size, get_free_port()),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.parametrize("world_size", (2, 8))
def test_init_fails_on_every_pe(world_size):
    """A PE that cannot allocate the internal sync buffer fails init on every PE"""
    torch.multiprocessing.spawn(
        _test_init_fails_on_every_pe,
        args=(world_size, get_free_port()),
        nprocs=world_size,
        join=True,
    )
