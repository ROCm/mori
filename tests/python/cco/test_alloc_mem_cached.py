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

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def communicator_and_backend(monkeypatch):
    # Load the actual Python wrapper without running the native package's ROCm bootstrap.
    mori = ModuleType("mori")
    package = mori.cco = ModuleType("mori.cco")
    backend = package.cco = ModuleType("mori.cco.cco")
    backend.DevCommRequirements = object
    backend.MEM_DEFAULT = 0
    backend.MEM_CACHED = 1
    backend.MEM_UNCACHED = 2
    backend.COMM_TIMEOUT, backend.COMM_ABORTED, backend.COMM_NETWORK = 1, 2, 3
    for module in (mori, package, backend):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    path = Path(__file__).resolve().parents[3] / "python/mori/cco/communicator.py"
    spec = importlib.util.spec_from_file_location("mori.cco.communicator", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # its dataclasses look it up
    spec.loader.exec_module(module)
    return module.Communicator, backend


@pytest.mark.parametrize(
    ("kwargs", "expected_type", "expected_uncached"),
    [
        ({}, None, True),
        ({"cached": None}, None, True),
        ({"cached": True}, 1, False),
        ({"cached": False}, 2, True),
        ({"cached": False}, 2, False),
    ],
)
@pytest.mark.parametrize("explicit_close", [True, False])
def test_alloc_mem_dispatch_and_cleanup(
    communicator_and_backend, kwargs, expected_type, expected_uncached, explicit_close
):
    communicator, backend = communicator_and_backend
    backend.mem_alloc = Mock(return_value=0x2000)
    backend.mem_alloc_ex = Mock(return_value=0x2000)
    backend.mem_is_uncached = Mock(return_value=expected_uncached)
    backend.mem_free = Mock()
    backend.comm_destroy = Mock()
    comm = communicator()
    raw = comm._raw = object()
    size = 4096

    mem = comm.alloc_mem(size, **kwargs)

    if expected_type is None:
        backend.mem_alloc.assert_called_once_with(raw, size)
        backend.mem_alloc_ex.assert_not_called()
    else:
        backend.mem_alloc.assert_not_called()
        backend.mem_alloc_ex.assert_called_once_with(raw, size, expected_type)
    assert mem.ptr == 0x2000
    assert mem.size == size
    assert mem.uncached is expected_uncached
    backend.mem_is_uncached.assert_called_once_with(raw, 0x2000)
    ptr = mem.ptr

    if explicit_close:
        mem.close()
        backend.mem_free.assert_called_once_with(raw, ptr)
        with pytest.raises(RuntimeError):
            _ = mem.uncached
    comm.destroy()

    assert not mem.is_valid
    assert not comm.is_valid
    with pytest.raises(RuntimeError):
        _ = mem.uncached
    backend.mem_free.assert_called_once_with(raw, ptr)
    backend.comm_destroy.assert_called_once_with(raw)


def test_alloc_mem_zero_size_uncached(communicator_and_backend):
    communicator, backend = communicator_and_backend
    backend.mem_alloc_ex = Mock(return_value=0)
    backend.mem_is_uncached = Mock()
    backend.mem_free = Mock()
    backend.comm_destroy = Mock()
    comm = communicator()
    comm._raw = object()

    mem = comm.alloc_mem(0, cached=False)
    assert mem.ptr == 0
    assert mem.uncached is False
    backend.mem_is_uncached.assert_not_called()
    comm.destroy()


@pytest.mark.parametrize("bad_cached", [0, 1, "false"])
def test_alloc_mem_rejects_non_bool_cached(communicator_and_backend, bad_cached):
    communicator, backend = communicator_and_backend
    backend.mem_alloc_ex = Mock()
    backend.comm_destroy = Mock()
    comm = communicator()
    comm._raw = object()

    with pytest.raises(TypeError, match="cached"):
        comm.alloc_mem(4096, bad_cached)
    backend.mem_alloc_ex.assert_not_called()
    comm.destroy()


def test_alloc_mem_cached_live_bindings():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        pytest.skip("requires a GPU")

    from mori.cco import Communicator
    from mori.cco import cco as raw_cco

    torch.cuda.set_device(0)
    uid = Communicator.get_unique_id()
    with Communicator.init(1, 0, uid, per_rank_vmm=64 * 1024 * 1024) as comm:
        default_uncached = raw_cco.window_uncached()
        mem_types = (raw_cco.MEM_DEFAULT, raw_cco.MEM_CACHED, raw_cco.MEM_UNCACHED)
        assert mem_types == (0, 1, 2)

        mem_default = comm.alloc_mem(4096)
        assert mem_default.uncached is default_uncached

        mem_cached = comm.alloc_mem(4096, cached=True)
        assert mem_cached.uncached is False

        mem_uncached = comm.alloc_mem(4096, cached=False)
        assert isinstance(mem_uncached.uncached, bool)
        if default_uncached:
            assert mem_uncached.uncached is True

        raw_ptr = raw_cco.mem_alloc_ex(comm._raw, 4096, raw_cco.MEM_CACHED)
        try:
            assert raw_cco.mem_is_uncached(comm._raw, raw_ptr) is False
        finally:
            raw_cco.mem_free(comm._raw, raw_ptr)

        with pytest.raises(RuntimeError):
            raw_cco.mem_is_uncached(comm._raw, raw_ptr)

        with pytest.raises(RuntimeError):
            raw_cco.mem_alloc_ex(comm._raw, 4096, 99)


def test_failed_alloc_mem_leaves_no_hip_error():
    """A failed alloc_mem must not leave its HIP error for the next torch launch."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        pytest.skip("requires a GPU")

    from mori.cco import Communicator
    from mori.jit.hip_driver import _get_hip_lib

    torch.cuda.set_device(0)
    vram = torch.cuda.get_device_properties(0).total_memory
    x = torch.ones(1024, device="cuda")
    hip = _get_hip_lib()
    uid = Communicator.get_unique_id()
    # The slot fits twice the VRAM, so it is hipMemCreate that fails.
    with Communicator.init(1, 0, uid, per_rank_vmm=2 * vram + (4 << 30)) as comm:
        hip.hipGetLastError()
        try:
            with pytest.raises(RuntimeError, match="ccoMemAlloc failed"):
                comm.alloc_mem(2 * vram)
            assert hip.hipPeekAtLastError() == 0
            assert (x + 1).sum().item() == 2 * x.numel()
        finally:
            hip.hipGetLastError()  # a failure here must not fail the tests after it


def test_failed_alloc_mem_keeps_the_callers_hip_error():
    """An error the caller had pending is still pending after a failed alloc_mem."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        pytest.skip("requires a GPU")

    from mori.cco import Communicator
    from mori.jit.hip_driver import _get_hip_lib

    torch.cuda.set_device(0)
    hip = _get_hip_lib()
    uid = Communicator.get_unique_id()
    with Communicator.init(1, 0, uid, per_rank_vmm=1 << 32) as comm:
        hip.hipGetLastError()
        try:
            caller_error = hip.hipSetDevice(1 << 20)
            assert caller_error != 0
            # Larger than the 4 GiB slot: refused before any HIP call.
            with pytest.raises(RuntimeError, match="ccoMemAlloc failed"):
                comm.alloc_mem(2 << 32)
            assert hip.hipPeekAtLastError() == caller_error
        finally:
            hip.hipGetLastError()
