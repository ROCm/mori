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
"""CPU-only tests for the communicator's allocation dispatch and ownership."""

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
    for module in (mori, package, backend):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    path = Path(__file__).resolve().parents[3] / "python/mori/cco/communicator.py"
    spec = importlib.util.spec_from_file_location("mori.cco.communicator", path)
    module = importlib.util.module_from_spec(spec)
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
