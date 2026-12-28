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
import gc
import os
import signal
import threading
import time
import warnings
from contextlib import contextmanager
import torch
from mori.io import (
    IOEngineConfig,
    BackendType,
    IOEngine,
    EngineDesc,
    FabricBackendConfig,
    FenceResult,
    MemoryDesc,
    StatusCode,
    MemoryLocationType,
    RdmaBackendConfig,
    XgmiBackendConfig,
    fabric_alloc,
    fabric_free,
    set_log_level,
)


def create_connected_engine_pair(
    name_prefix,
    qp_per_transfer,
    post_batch_size,
    num_worker_threads,
    enable_notification=True,
):
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    initiator = IOEngine(key=f"{name_prefix}_initiator", config=config)
    target = IOEngine(key=f"{name_prefix}_target", config=config)

    config = RdmaBackendConfig(
        qp_per_transfer=qp_per_transfer,
        post_batch_size=post_batch_size,
        num_worker_threads=num_worker_threads,
        enable_notification=enable_notification,
    )
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        initiator.create_backend(BackendType.RDMA, config)
        target.create_backend(BackendType.RDMA, config)

    initiator_desc = initiator.get_engine_desc()
    target_desc = target.get_engine_desc()

    initiator.register_remote_engine(target_desc)
    target.register_remote_engine(initiator_desc)

    return initiator, target


def wait_for_gpus():
    # Transfers do not wait for torch's streams, so finish the kernels that fill buffers on
    # cuda:0 and cuda:1, the GPUs these tests use.
    for dev in range(min(2, torch.cuda.device_count())):
        torch.cuda.synchronize(dev)


@contextmanager
def temporary_env(env_name: str, value: str):
    old_value = os.environ.get(env_name)
    os.environ[env_name] = value
    try:
        yield
    finally:
        if old_value is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = old_value


@pytest.fixture(scope="module")
def pre_connected_engine_pair():
    set_log_level("info")
    initiator, target = create_connected_engine_pair(
        "normal", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    multhd_initiator, multhd_target = create_connected_engine_pair(
        "multhd", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=2
    )
    no_notif_initiator, no_notif_target = create_connected_engine_pair(
        "no_notif",
        qp_per_transfer=2,
        post_batch_size=-1,
        num_worker_threads=1,
        enable_notification=False,
    )

    engines = {
        "normal": (initiator, target),
        "multhd": (multhd_initiator, multhd_target),
        "no_notif": (no_notif_initiator, no_notif_target),
    }
    yield engines

    del initiator, target


def test_engine_desc():
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="engine", config=config)
    engine.create_backend(BackendType.RDMA)

    desc = engine.get_engine_desc()
    assert desc.node_id != ""
    assert desc.pid > 0

    packed_desc = desc.pack()
    unpacked_desc = EngineDesc.unpack(packed_desc)
    assert desc == unpacked_desc


def test_engine_desc_port_zero_auto_bind():
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="engine_port0", config=config)
    engine.create_backend(BackendType.RDMA)

    desc = engine.get_engine_desc()
    assert desc.port > 0
    assert desc.node_id != ""
    assert desc.pid > 0

    packed_desc = desc.pack()
    unpacked_desc = EngineDesc.unpack(packed_desc)
    assert desc == unpacked_desc


def test_engine_desc_node_id_env_override(monkeypatch):
    monkeypatch.setenv("MORI_NODE_ID", "node-id-test")
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="engine_node_id", config=config)
    desc = engine.get_engine_desc()
    assert desc.node_id == "node-id-test"


def test_rdma_backend_config_chunking_fields():
    default_config = RdmaBackendConfig()
    assert default_config.chunk_bytes == 65536

    config = RdmaBackendConfig(
        qp_per_transfer=4,
        post_batch_size=-1,
        num_worker_threads=2,
        enable_notification=True,
        notif_per_qp=2048,
        enable_transfer_chunking=True,
        chunk_bytes=65536,
        max_chunks_per_transfer=32,
        num_nics_per_transfer=2,
    )

    assert config.qp_per_transfer == 4
    assert config.post_batch_size == -1
    assert config.num_worker_threads == 2
    assert config.enable_notification is True
    assert config.notif_per_qp == 2048
    assert config.enable_transfer_chunking is True
    assert config.chunk_bytes == 65536
    assert config.max_chunks_per_transfer == 32
    assert config.num_nics_per_transfer == 2


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="requires GPU")
def test_rdmabackend_auto_creates_xgmi_backend_for_gpu_mem(monkeypatch):
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="auto_xgmi_engine", config=config)
    engine.create_backend(BackendType.RDMA)

    tensor = torch.ones((1024,), device=torch.device("cuda", 0), dtype=torch.float32)
    mem_desc = engine.register_torch_tensor(tensor)

    # XGMI backend registration should fill IPC handle bytes for GPU memory.
    assert any(b != 0 for b in mem_desc.ipc_handle)


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="requires GPU")
def test_rdmabackend_auto_xgmi_can_be_disabled(monkeypatch):
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "1")
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="auto_xgmi_disabled_engine", config=config)
    engine.create_backend(BackendType.RDMA)

    tensor = torch.ones((1024,), device=torch.device("cuda", 0), dtype=torch.float32)
    mem_desc = engine.register_torch_tensor(tensor)

    # Without auto-created XGMI backend, ipc_handle should keep default zero values.
    assert all(b == 0 for b in mem_desc.ipc_handle)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_intra_node_prefers_xgmi_after_rdma_creation(monkeypatch):
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="auto_xgmi_route_engine", config=config)
    engine.create_backend(BackendType.RDMA)

    src = torch.arange(0, 4096, dtype=torch.float32, device=torch.device("cuda", 0))
    dst = torch.zeros_like(src, device=torch.device("cuda", 1))
    wait_for_gpus()
    src_mem = engine.register_torch_tensor(src)
    dst_mem = engine.register_torch_tensor(dst)

    transfer_uid = engine.allocate_transfer_uid()
    status = engine.write(
        src_mem, 0, dst_mem, 0, src.numel() * src.element_size(), transfer_uid
    )
    status.Wait()

    assert status.Succeeded()
    assert torch.equal(src.cpu(), dst.cpu())


def test_mem_desc():
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    engine = IOEngine(key="engine", config=config)
    engine.create_backend(BackendType.RDMA)

    # Test cpu tensor
    tensor = torch.ones([1, 2, 34, 56])
    mem_desc = engine.register_torch_tensor(tensor)

    assert mem_desc.engine_key == "engine"
    assert mem_desc.device_id == -1
    assert mem_desc.device_bus_id == ""
    assert mem_desc.data == tensor.data_ptr()
    assert mem_desc.size == tensor.nelement() * tensor.element_size()
    assert mem_desc.loc == MemoryLocationType.CPU
    assert mem_desc.numa_node >= -1

    # Test gpu tensor
    device = torch.device("cuda", 0)
    tensor = torch.ones([56, 34, 2, 1]).to(device)
    mem_desc = engine.register_torch_tensor(tensor)

    assert mem_desc.engine_key == "engine"
    assert mem_desc.device_id == 0
    assert mem_desc.device_bus_id != ""
    assert mem_desc.data == tensor.data_ptr()
    assert mem_desc.size == tensor.nelement() * tensor.element_size()
    assert mem_desc.loc == MemoryLocationType.GPU
    assert mem_desc.numa_node == -1

    # TODO: test mem_desc pack / unpack
    packed_desc = mem_desc.pack()
    unpacked_desc = MemoryDesc.unpack(packed_desc)
    assert mem_desc == unpacked_desc


def test_fabric_mem_desc():
    default_desc = MemoryDesc()
    assert default_desc.fabric_handle == b""
    assert default_desc.vpod_id == -1
    assert default_desc.vpod_ppod_id == ""
    assert default_desc.fabric_offset == 0
    assert default_desc.fabric_alloc_size == 0
    assert default_desc.fabric_reason == ""

    if torch.cuda.device_count() < 1:
        pytest.skip("requires GPU")

    engine = IOEngine(
        key="fabric_desc_engine", config=IOEngineConfig(host="127.0.0.1", port=0)
    )
    engine.create_backend(
        BackendType.FABRIC, FabricBackendConfig(num_streams=4, num_events=4)
    )

    plain = torch.ones((1024,), device=torch.device("cuda", 0), dtype=torch.uint8)
    plain_desc = engine.register_torch_tensor(plain)
    assert plain_desc.fabric_handle == b""
    assert plain_desc.fabric_reason != ""

    unpacked_plain = MemoryDesc.unpack(plain_desc.pack())
    assert unpacked_plain.fabric_handle == plain_desc.fabric_handle
    assert unpacked_plain.vpod_id == plain_desc.vpod_id
    assert unpacked_plain.vpod_ppod_id == plain_desc.vpod_ppod_id
    assert unpacked_plain.fabric_offset == plain_desc.fabric_offset
    assert unpacked_plain.fabric_alloc_size == plain_desc.fabric_alloc_size
    assert unpacked_plain.fabric_reason == plain_desc.fabric_reason

    alloc_bytes = 1 << 21
    ptr = fabric_alloc(alloc_bytes, 0)
    if ptr:
        try:
            sub_offset = 4096
            sub_desc = engine.register_memory(
                ptr + sub_offset, sub_offset, 0, MemoryLocationType.GPU
            )
            if sub_desc.fabric_reason == "":
                assert len(sub_desc.fabric_handle) == 64
                assert bool(sub_desc.fabric_handle)
                assert sub_desc.vpod_id >= 0 or sub_desc.vpod_ppod_id != ""
                assert sub_desc.fabric_offset == sub_offset
                assert sub_desc.fabric_alloc_size >= alloc_bytes
            else:
                assert sub_desc.fabric_handle == b""
            unpacked_sub = MemoryDesc.unpack(sub_desc.pack())
            assert unpacked_sub.fabric_handle == sub_desc.fabric_handle
            assert unpacked_sub.vpod_id == sub_desc.vpod_id
            assert unpacked_sub.vpod_ppod_id == sub_desc.vpod_ppod_id
            assert unpacked_sub.fabric_offset == sub_desc.fabric_offset
            assert unpacked_sub.fabric_alloc_size == sub_desc.fabric_alloc_size
            assert unpacked_sub.fabric_reason == sub_desc.fabric_reason
        finally:
            fabric_free(ptr)


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="requires GPU")
def test_fabric_backend_raises_when_copy_kernel_fails(monkeypatch):
    import mori.io.fabric_copy_jit as fabric_copy_jit

    def _boom():
        raise RuntimeError("jit boom")

    monkeypatch.setattr(fabric_copy_jit, "ensure_fabric_copy_kernel", _boom)
    engine = IOEngine(
        key="fabric_jit_fail_engine", config=IOEngineConfig(host="127.0.0.1", port=0)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="jit boom"):
            engine.create_backend(
                BackendType.FABRIC, FabricBackendConfig(num_streams=4, num_events=4)
            )
    assert caught == []

    # The failed backend was rolled back, so registering memory sees no FABRIC backend
    # and retrying create_backend after restoring JIT succeeds.
    tensor = torch.ones((1024,), device=torch.device("cuda", 0), dtype=torch.uint8)
    assert engine.register_torch_tensor(tensor).fabric_reason == ""

    monkeypatch.undo()
    engine.create_backend(
        BackendType.FABRIC, FabricBackendConfig(num_streams=4, num_events=4)
    )
    assert engine.register_torch_tensor(tensor).fabric_reason != ""


def wait_status(status):
    while status.InProgress():
        pass


def wait_inbound_status(engine, remote_engine_key, remote_transfer_uid):
    while True:
        target_side_status = engine.pop_inbound_transfer_status(
            remote_engine_key, remote_transfer_uid
        )
        if target_side_status:
            return target_side_status


def wait_inbound_status_with_timeout(
    engine, remote_engine_key, remote_transfer_uid, timeout_s=2.0
):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        target_side_status = engine.pop_inbound_transfer_status(
            remote_engine_key, remote_transfer_uid
        )
        if target_side_status:
            return target_side_status
        time.sleep(0.001)
    return None


def alloc_and_register_mem(engine_pair, shape):
    initiator, target = engine_pair

    # register memory buffer
    device1 = torch.device("cuda", 0)
    device2 = torch.device("cuda", 1)
    tensor1 = torch.randint(1, 256, shape, dtype=torch.uint8, device=device1)
    tensor2 = torch.randint(1, 256, shape, dtype=torch.uint8, device=device2)
    wait_for_gpus()

    initiator_mem = initiator.register_torch_tensor(tensor1)
    target_mem = target.register_torch_tensor(tensor2)
    return tensor1, tensor2, initiator_mem, target_mem


def check_transfer_result(
    engine_pair,
    uid_status_list,
    initiator_tensor,
    initiator_tensor_copy,
    target_tensor,
    target_tensor_copy,
    op_type,
    enable_notification=True,
):
    initiator, target = engine_pair
    # Compare once every transfer is done: each one covers only part of the tensors.
    for transfer_uid, initiator_status in uid_status_list:
        wait_status(initiator_status)
        assert initiator_status.Succeeded()

        # Only check target inbound status when notification is enabled
        if enable_notification:
            target_status = wait_inbound_status(
                target, initiator.get_engine_desc().key, transfer_uid
            )
            assert target_status.Succeeded()
    if not enable_notification:
        time.sleep(0.001)

    # Verify data correctness
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())

    if op_type == "read":
        assert not torch.equal(initiator_tensor.cpu(), initiator_tensor_copy.cpu())
    else:
        assert not torch.equal(target_tensor.cpu(), target_tensor_copy.cpu())


@pytest.mark.parametrize("engine_type", ("normal", "multhd", "no_notif"))
@pytest.mark.parametrize(
    "enable_sess",
    (
        True,
        False,
    ),
)
@pytest.mark.parametrize(
    "enable_batch",
    (
        True,
        False,
    ),
)
@pytest.mark.parametrize(
    "op_type",
    (
        "write",
        "read",
    ),
)
@pytest.mark.parametrize(
    "batch_size",
    (
        1,
        64,
    ),
)
@pytest.mark.parametrize(
    "buffer_size",
    (
        8,
        8192,
    ),
)
def test_rdma_backend_ops(
    pre_connected_engine_pair,
    engine_type,
    enable_sess,
    enable_batch,
    op_type,
    batch_size,
    buffer_size,
):
    engine_pair = pre_connected_engine_pair[engine_type]
    initiator, target = engine_pair
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        engine_pair, [batch_size, buffer_size]
    )
    initiator_tensor_copy = initiator_tensor.clone()
    target_tensor_copy = target_tensor.clone()
    wait_for_gpus()

    sess = initiator.create_session(initiator_mem, target_mem)
    offsets = [i * buffer_size for i in range(batch_size)]
    sizes = [buffer_size for _ in range(batch_size)]
    uid_status_list = []

    if enable_batch:
        if enable_sess:
            transfer_uid = sess.allocate_transfer_uid()
            func = sess.batch_read if op_type == "read" else sess.batch_write
            transfer_status = func(offsets, offsets, sizes, transfer_uid)
        else:
            transfer_uid = initiator.allocate_transfer_uid()
            func = initiator.batch_read if op_type == "read" else initiator.batch_write
            transfer_status = func(
                [initiator_mem],
                [offsets],
                [target_mem],
                [offsets],
                [sizes],
                [transfer_uid],
            )[0]
        uid_status_list.append((transfer_uid, transfer_status))
    else:
        for i in range(batch_size):
            if enable_sess:
                transfer_uid = sess.allocate_transfer_uid()
                func = sess.read if op_type == "read" else sess.write
                transfer_status = func(offsets[i], offsets[i], sizes[i], transfer_uid)
            else:
                transfer_uid = initiator.allocate_transfer_uid()
                func = initiator.read if op_type == "read" else initiator.write
                transfer_status = func(
                    initiator_mem,
                    offsets[i],
                    target_mem,
                    offsets[i],
                    sizes[i],
                    transfer_uid,
                )
            uid_status_list.append((transfer_uid, transfer_status))

    enable_notification = engine_type != "no_notif"
    check_transfer_result(
        engine_pair,
        uid_status_list,
        initiator_tensor,
        initiator_tensor_copy,
        target_tensor,
        target_tensor_copy,
        op_type,
        enable_notification,
    )


def test_err_out_of_range(pre_connected_engine_pair):
    engine_pair = pre_connected_engine_pair["normal"]
    initiator, target = engine_pair
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        engine_pair,
        (
            2,
            32,
        ),
    )

    sess = initiator.create_session(initiator_mem, target_mem)
    offsets = (0, 32)
    sizes = (32, 34)

    transfer_uid = sess.allocate_transfer_uid()
    transfer_status = sess.batch_read(offsets, offsets, sizes, transfer_uid)

    assert transfer_status.Failed()
    assert transfer_status.Code() == StatusCode.ERR_INVALID_ARGS


def test_notification_disabled():
    """Test that when notification is disabled, pop_inbound_transfer_status doesn't work."""
    initiator, target = create_connected_engine_pair(
        "notif_test",
        qp_per_transfer=1,
        post_batch_size=-1,
        num_worker_threads=1,
        enable_notification=False,
    )

    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), [1, 64]
    )

    transfer_uid = initiator.allocate_transfer_uid()
    transfer_status = initiator.write(initiator_mem, 0, target_mem, 0, 64, transfer_uid)

    wait_status(transfer_status)
    assert transfer_status.Succeeded()

    # Verify data was transferred correctly
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())

    # pop_inbound_transfer_status should not work (returns None)
    time.sleep(0.1)
    inbound_status = target.pop_inbound_transfer_status(
        initiator.get_engine_desc().key, transfer_uid
    )
    assert inbound_status is None  # No notification received


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_multithread_batch_error_path_is_recoverable():
    """Regression for callback meta ownership on error paths.

    Repeatedly trigger failing multithread batch calls, then verify a valid
    transfer still completes end-to-end with notification.
    """

    initiator, target = create_connected_engine_pair(
        "regress_cbmeta",
        qp_per_transfer=2,
        post_batch_size=-1,
        num_worker_threads=2,
        enable_notification=True,
    )

    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (2, 64)
    )

    bad_offsets = [0, 64]
    bad_sizes = [64, 65]  # out-of-range for the second element

    # Run multiple failures to stress repeated cleanup/release behavior.
    for _ in range(20):
        transfer_uid = initiator.allocate_transfer_uid()
        status = initiator.batch_read(
            [initiator_mem],
            [bad_offsets],
            [target_mem],
            [bad_offsets],
            [bad_sizes],
            [transfer_uid],
        )[0]
        wait_status(status)
        assert status.Failed()
        assert status.Code() == StatusCode.ERR_INVALID_ARGS

    # Verify subsequent valid transfer still works.
    transfer_uid = initiator.allocate_transfer_uid()
    full_size = initiator_tensor.numel() * initiator_tensor.element_size()
    status = initiator.write(initiator_mem, 0, target_mem, 0, full_size, transfer_uid)
    wait_status(status)
    assert status.Succeeded(), status.Message()

    inbound = wait_inbound_status_with_timeout(
        target, initiator.get_engine_desc().key, transfer_uid, timeout_s=3.0
    )
    assert (
        inbound is not None
    ), "Expected inbound notification after successful transfer"
    assert inbound.Succeeded()
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


def _write_and_wait(initiator, initiator_mem, target_mem):
    status = initiator.write(
        initiator_mem, 0, target_mem, 0, 64, initiator.allocate_transfer_uid()
    )
    wait_status(status)
    return status


def _engine_pair_with_failed_qp(name):
    """An engine pair whose one QP is in the error state: a write to memory the
    target has deregistered ends with a remote access error."""
    initiator, target = create_connected_engine_pair(
        name, qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, _, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 64)
    )
    assert _write_and_wait(initiator, initiator_mem, target_mem).Succeeded()
    target.deregister_memory(target_mem)
    assert _write_and_wait(initiator, initiator_mem, target_mem).Failed()
    return initiator, target, initiator_tensor, initiator_mem, target_mem


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_new_session_replaces_failed_qp():
    initiator, target, initiator_tensor, initiator_mem, _ = _engine_pair_with_failed_qp(
        "replace_failed_qp"
    )
    target_tensor = torch.zeros_like(initiator_tensor, device=torch.device("cuda", 1))
    wait_for_gpus()
    target_mem = target.register_torch_tensor(target_tensor)

    status = _write_and_wait(initiator, initiator_mem, target_mem)
    assert status.Succeeded(), status.Message()
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_transfer_to_gone_peer_after_qp_failure_fails_without_raising():
    initiator, target, _, initiator_mem, target_mem = _engine_pair_with_failed_qp(
        "gone_peer"
    )
    del target
    gc.collect()

    # The session's QP failed, so the write tries to replace the session and cannot
    # reach the target any more.
    assert _write_and_wait(initiator, initiator_mem, target_mem).Failed()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_failed_qp_replacements_back_off():
    initiator, target, _, initiator_mem, target_mem = _engine_pair_with_failed_qp(
        "replacement_backoff"
    )

    def write_builds_qp():
        # A write on a new QP fails on the deregistered memory again; one on the
        # failed QP is flushed.
        status = _write_and_wait(initiator, initiator_mem, target_mem)
        assert status.Failed()
        return "Flushed" not in status.Message()

    assert write_builds_qp()
    # The new QP failed at once, so the next replacement waits a second.
    assert not any(write_builds_qp() for _ in range(5))
    time.sleep(1.2)
    assert write_builds_qp()


def _write_refused(initiator, initiator_mem, target_mem):
    """A fenced peer is refused with an exception where a connection would have to be
    built, and with a failed status where an old session is still cached."""
    try:
        return _write_and_wait(initiator, initiator_mem, target_mem).Failed()
    except RuntimeError:
        return True


def _seconds_until_write_lands(initiator, initiator_mem, target_mem, budget_s=20.0):
    """Retries the write as a connector would; None if it never lands within the budget."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < budget_s:
        try:
            if _write_and_wait(initiator, initiator_mem, target_mem).Succeeded():
                return time.perf_counter() - t0
        except RuntimeError:
            pass
        time.sleep(0.05)
    return None


def _write_eventually(initiator, initiator_mem, target_mem, budget_s=20.0):
    return (
        _seconds_until_write_lands(initiator, initiator_mem, target_mem, budget_s)
        is not None
    )


# QP replacement after a failure is paced at 1 s or more (#831), so recovering faster than
# this shows the fence did not leave the producer waiting that out.
FENCE_RECOVERY_BOUND_S = 1.0


def test_fence_unknown_peer_is_not_ok_but_stays_fenced():
    initiator, target = create_connected_engine_pair(
        "fence_unknown", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    assert not target.unfence_remote_engine(initiator.get_engine_desc().key)

    # A key the engine never saw is most likely a wrong one, which leaves the real peer
    # unfenced.
    result = target.fence_remote_engine("fence_nobody")
    assert isinstance(result, FenceResult)
    assert result.supported and not result.peer_known and not result.ok
    assert "fence_nobody" in result.message
    assert result.endpoints_fenced == 0 and result.endpoints_failed == 0
    # Nothing was cut, but the key is recorded: an engine connecting under it later is
    # refused until it is unfenced.
    assert target.unfence_remote_engine("fence_nobody")
    assert not target.unfence_remote_engine("fence_nobody")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_fence_reports_a_peer_it_cannot_place_as_not_cut(monkeypatch):
    # A peer on this node is cut off only if its transfers go through this engine's gate,
    # which it asks for when it registers this engine. These never do. Dropping a peer from
    # the address book does not take away the mapping it may hold either. Only a peer known
    # to sit on another node is sure to have no XGMI path into this engine.
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    config = IOEngineConfig(host="127.0.0.1", port=0)

    def engine(key, node):
        monkeypatch.setenv("MORI_NODE_ID", node)
        e = IOEngine(key=key, config=config)
        e.create_backend(BackendType.RDMA)
        return e

    receiver = engine("fence_xgmi_receiver", "node_a")
    local_peer = engine("fence_xgmi_local", "node_a")
    remote_peer = engine("fence_xgmi_remote", "node_b")
    for peer in (local_peer, remote_peer):
        receiver.register_remote_engine(peer.get_engine_desc())
    receiver.register_torch_tensor(torch.zeros(1024, device="cuda:0"))
    local_key = local_peer.get_engine_desc().key

    assert not receiver.fence_remote_engine(local_key).ok
    assert not receiver.fence_remote_engine("fence_xgmi_never_registered").ok
    receiver.deregister_remote_engine(local_peer.get_engine_desc())
    assert not receiver.fence_remote_engine(local_key).ok
    result = receiver.fence_remote_engine(remote_peer.get_engine_desc().key)
    assert result.ok, result.message


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_fence_blocks_writes_until_unfenced():
    initiator, target = create_connected_engine_pair(
        "fence_writer", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 64)
    )
    assert _write_and_wait(initiator, initiator_mem, target_mem).Succeeded()
    initiator_key = initiator.get_engine_desc().key

    result = target.fence_remote_engine(initiator_key)
    assert result.ok and result.peer_known, result.message
    assert result.endpoints_fenced >= 1

    target_tensor.zero_()
    initiator_tensor.fill_(0x5A)
    wait_for_gpus()
    assert _write_refused(initiator, initiator_mem, target_mem)
    assert not target_tensor.any(), "a write from a fenced peer must not land"

    assert target.unfence_remote_engine(initiator_key)
    assert not target.unfence_remote_engine(initiator_key)
    assert _write_eventually(initiator, initiator_mem, target_mem)
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_fencing_side_cannot_write_to_fenced_peer():
    initiator, target = create_connected_engine_pair(
        "fence_both_ways", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 64)
    )
    # The fencing side writes into the peer too, so the fence has a session of its own to drop.
    assert _write_and_wait(target, target_mem, initiator_mem).Succeeded()
    initiator_key = initiator.get_engine_desc().key
    assert target.fence_remote_engine(initiator_key).ok

    initiator_tensor.zero_()
    wait_for_gpus()
    assert _write_refused(target, target_mem, initiator_mem)
    assert not initiator_tensor.any(), "a write to a fenced peer must not land"

    assert target.unfence_remote_engine(initiator_key)
    assert _write_and_wait(target, target_mem, initiator_mem).Succeeded()
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_producer_retrying_while_fenced_gets_back_in_quickly():
    # A connector keeps retrying while it is cut off. Refusals must not push its QP
    # replacement into a backoff that it then waits out after the unfence.
    initiator, target = create_connected_engine_pair(
        "fence_retry", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    _, _, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 64)
    )
    assert _write_and_wait(initiator, initiator_mem, target_mem).Succeeded()
    initiator_key = initiator.get_engine_desc().key

    assert target.fence_remote_engine(initiator_key).ok
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0:
        assert _write_refused(initiator, initiator_mem, target_mem)
        time.sleep(0.05)

    assert target.unfence_remote_engine(initiator_key)
    secs = _seconds_until_write_lands(initiator, initiator_mem, target_mem)
    assert secs is not None and secs < FENCE_RECOVERY_BOUND_S, secs


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_repeated_fences_recover_quickly():
    # Each fence kills the producer's QPs shortly after they were replaced, which its QP
    # replacement pacing reads as a failing path: unaided, recovery doubles every cycle up
    # to 60 s. The unfence tells the producer, so every cycle recovers at once.
    initiator, target = create_connected_engine_pair(
        "fence_cycles", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 64)
    )
    initiator_key = initiator.get_engine_desc().key
    assert _write_and_wait(initiator, initiator_mem, target_mem).Succeeded()

    for cycle in range(5):
        assert target.fence_remote_engine(initiator_key).ok
        for _ in range(3):
            assert _write_refused(initiator, initiator_mem, target_mem)
        assert target.unfence_remote_engine(initiator_key)

        initiator_tensor.fill_(cycle + 1)
        wait_for_gpus()
        secs = _seconds_until_write_lands(initiator, initiator_mem, target_mem)
        assert secs is not None and secs < FENCE_RECOVERY_BOUND_S, (cycle, secs)
        assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_restarted_peer_refused_until_unfenced():
    initiator, target = create_connected_engine_pair(
        "fence_restart", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    _, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 64)
    )
    assert _write_and_wait(initiator, initiator_mem, target_mem).Succeeded()
    initiator_key = initiator.get_engine_desc().key
    assert target.fence_remote_engine(initiator_key).ok

    # The producer dies while fenced and comes back under the same key.
    del initiator, initiator_mem
    gc.collect()
    restarted = IOEngine(
        key=initiator_key, config=IOEngineConfig(host="127.0.0.1", port=0)
    )
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        restarted.create_backend(
            BackendType.RDMA,
            RdmaBackendConfig(
                qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
            ),
        )
    restarted.register_remote_engine(target.get_engine_desc())
    target.register_remote_engine(restarted.get_engine_desc())
    src_tensor = torch.full((1, 64), 0x6B, dtype=torch.uint8, device="cuda:0")
    src_mem = restarted.register_torch_tensor(src_tensor)

    target_tensor.zero_()
    wait_for_gpus()
    assert _write_refused(restarted, src_mem, target_mem)
    assert not target_tensor.any(), "a peer restarted while fenced must not write"

    assert target.unfence_remote_engine(initiator_key)
    assert _write_and_wait(restarted, src_mem, target_mem).Succeeded()
    assert torch.equal(src_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_sessions_racing_a_fence_recover_after_unfence():
    # A session built while a fence lands can be cached over the QPs the fence cut. Unless
    # the fence marks them failed, nothing replaces it: with notifications off there are no
    # receive WRs to flush, so every transfer on it fails for good, even after the unfence.
    initiator, target = create_connected_engine_pair(
        "fence_race",
        qp_per_transfer=1,
        post_batch_size=-1,
        num_worker_threads=1,
        enable_notification=False,
    )
    src_tensor = torch.full((64,), 0x2E, dtype=torch.uint8, device="cuda:1")
    wait_for_gpus()
    src_mem = target.register_torch_tensor(src_tensor)
    initiator_key = initiator.get_engine_desc().key
    regions = []

    def write_each(mems):
        for mem in mems:
            try:
                _write_and_wait(target, src_mem, mem)
            except RuntimeError:
                pass

    # Each trial checks its regions before the next fence, which would purge a stuck
    # session and hide it. A region's first write builds its session; the fence lands
    # while those are being built.
    for trial in range(100):
        batch = [torch.zeros(64, dtype=torch.uint8, device="cuda:0") for _ in range(4)]
        wait_for_gpus()
        regions.extend(batch)
        mems = [initiator.register_torch_tensor(t) for t in batch]
        writer = threading.Thread(target=write_each, args=(mems,))
        writer.start()
        time.sleep(0.0003 * (trial % 4))
        assert target.fence_remote_engine(initiator_key).ok
        target.unfence_remote_engine(initiator_key)
        writer.join()
        stuck = [
            i
            for i, mem in enumerate(mems)
            if not _write_eventually(target, src_mem, mem, budget_s=3.0)
        ]
        assert not stuck, f"trial {trial}: {len(stuck)} region(s) never recovered"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_fence_while_another_thread_waits():
    # The connector shape: one thread waits on a stream of writes while another gives up
    # on the producer and fences it.
    initiator, target = create_connected_engine_pair(
        "fence_threaded", qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    size = 32 << 20
    _, _, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, size)
    )
    statuses = [
        initiator.write(
            initiator_mem, 0, target_mem, 0, size, initiator.allocate_transfer_uid()
        )
        for _ in range(128)
    ]
    waiter = threading.Thread(target=lambda: initiator.wait_all(statuses, 60000))
    waiter.start()
    time.sleep(0.02)

    in_flight = sum(s.InProgress() for s in statuses)
    assert target.fence_remote_engine(initiator.get_engine_desc().key).ok
    waiter.join(timeout=90)
    assert not waiter.is_alive(), "a waiter must not hang once its peer is fenced"
    assert not any(s.InProgress() for s in statuses)
    if in_flight:
        assert any(s.Failed() for s in statuses)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_sessions_built_at_once_on_one_local_buffer():
    """Threads build sessions from one local buffer to several peers at once, and each
    writes. Once deregistered the buffer gets no session; registered again, it does."""
    n = 4
    config = IOEngineConfig(host="127.0.0.1", port=0)
    rdma_config = RdmaBackendConfig(
        qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    initiator = IOEngine(key="shared_local_initiator", config=config)
    targets = [IOEngine(key=f"shared_local_target{i}", config=config) for i in range(n)]
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        for eng in [initiator, *targets]:
            eng.create_backend(BackendType.RDMA, rdma_config)
    for target in targets:
        initiator.register_remote_engine(target.get_engine_desc())
        target.register_remote_engine(initiator.get_engine_desc())
    ndev = torch.cuda.device_count()
    src = torch.randint(1, 256, (4096,), dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(src.device)
    dsts = [torch.zeros_like(src, device=f"cuda:{(i + 1) % ndev}") for i in range(n)]
    dst_mems = [t.register_torch_tensor(d) for t, d in zip(targets, dsts)]

    def build_at_once_and_write(src_mem):
        barrier = threading.Barrier(n)
        sessions, errors = [None] * n, []

        def build(i):
            try:
                barrier.wait()
                sessions[i] = initiator.create_session(src_mem, dst_mems[i])
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=build, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        for sess, dst in zip(sessions, dsts):
            dst.zero_()
            torch.cuda.synchronize(dst.device)
            status = sess.write(0, 0, src.numel(), initiator.allocate_transfer_uid())
            wait_status(status)
            assert status.Succeeded(), status.Message()
            assert torch.equal(src.cpu(), dst.cpu())

    src_mem = initiator.register_torch_tensor(src)
    build_at_once_and_write(src_mem)
    initiator.deregister_memory(src_mem)
    with pytest.raises(RuntimeError, match="not registered"):
        initiator.create_session(src_mem, dst_mems[0])
    build_at_once_and_write(initiator.register_torch_tensor(src))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_memory_registered_before_the_backend_serves_transfers():
    """Memory registered before create_backend works on both ends, in a session and in
    an engine-level transfer."""
    config = IOEngineConfig(host="127.0.0.1", port=0)
    initiator = IOEngine(key="early_mem_initiator", config=config)
    target = IOEngine(key="early_mem_target", config=config)
    src = torch.randint(1, 256, (4096,), dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros_like(src, device="cuda:1")
    torch.cuda.synchronize(src.device)
    torch.cuda.synchronize(dst.device)
    src_mem = initiator.register_torch_tensor(src)
    dst_mem = target.register_torch_tensor(dst)
    rdma_config = RdmaBackendConfig(
        qp_per_transfer=1, post_batch_size=-1, num_worker_threads=1
    )
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        for eng in (initiator, target):
            eng.create_backend(BackendType.RDMA, rdma_config)
    initiator.register_remote_engine(target.get_engine_desc())
    target.register_remote_engine(initiator.get_engine_desc())

    sess = initiator.create_session(src_mem, dst_mem)
    status = sess.write(0, 0, src.numel(), sess.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert torch.equal(src.cpu(), dst.cpu())

    dst.zero_()
    torch.cuda.synchronize(dst.device)
    uid = initiator.allocate_transfer_uid()
    status = initiator.write(src_mem, 0, dst_mem, 0, src.numel(), uid)
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert torch.equal(src.cpu(), dst.cpu())


def test_deregister_remote_engine_tears_down_its_sessions():
    """A session to a deregistered engine is dead and fails at once; registering the
    engine again gives sessions on new QPs."""
    initiator, target = create_connected_engine_pair(
        "dereg_sessions", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 4096)
    )
    size = initiator_tensor.numel()
    sess = initiator.create_session(initiator_mem, target_mem)
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()

    target_desc = target.get_engine_desc()
    initiator.deregister_remote_engine(target_desc)
    assert not sess.alive()
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Failed()

    initiator.register_remote_engine(target_desc)
    target_tensor.zero_()
    wait_for_gpus()
    new_sess = initiator.create_session(initiator_mem, target_mem)
    assert new_sess.alive()
    status = new_sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_deregister_drops_the_engines_queued_peer_failures():
    """Each QP to a dead peer queues its own failure. Once the peer is deregistered they
    describe connections that are gone, and a caller that reconnects on a failure must
    not take them for failures of the new connection. Other peers' failures stay."""
    initiator, target = create_connected_engine_pair(
        "dereg_failures", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    other = IOEngine(
        key="dereg_failures_other", config=IOEngineConfig(host="127.0.0.1", port=0)
    )
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        other.create_backend(
            BackendType.RDMA,
            RdmaBackendConfig(
                qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
            ),
        )
    initiator.register_remote_engine(other.get_engine_desc())
    other.register_remote_engine(initiator.get_engine_desc())
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 4096)
    )
    other_mem = other.register_torch_tensor(torch.empty_like(target_tensor))
    sessions = [
        initiator.create_session(initiator_mem, target_mem),
        initiator.create_session(initiator_mem, other_mem),
    ]
    target_desc = target.get_engine_desc()
    del target, other
    gc.collect()

    # The failure is reported before the transfer's status turns failed.
    for sess in sessions:
        status = sess.batch_write([0, 2048], [0, 2048], [2048, 2048], 1)
        wait_status(status)
        assert status.Failed()
    initiator.deregister_remote_engine(target_desc)
    keys = []
    while (event := initiator.pop_peer_failure()) is not None:
        keys.append(event.remote_engine_key)
    assert keys, "the other peer's failures were dropped too"
    assert set(keys) == {"dereg_failures_other"}, keys


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_engine_replaced_under_the_same_key_gets_the_writes():
    """A restarted peer comes back under the same key and numbers its memory as before.
    Once the old engine is deregistered and the new one registered, writes reach the
    new engine, not the old one's cached QPs and memory region. The old engine stays
    up, so a misrouted write would succeed: only the buffers tell."""
    initiator, old_target = create_connected_engine_pair(
        "dereg_replace", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, old_tensor, initiator_mem, old_mem = alloc_and_register_mem(
        (initiator, old_target), (1, 4096)
    )
    size = initiator_tensor.numel()
    status = initiator.write(
        initiator_mem, 0, old_mem, 0, size, initiator.allocate_transfer_uid()
    )
    wait_status(status)
    assert status.Succeeded(), status.Message()

    old_desc = old_target.get_engine_desc()
    new_target = IOEngine(
        key=old_desc.key, config=IOEngineConfig(host="127.0.0.1", port=0)
    )
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        new_target.create_backend(
            BackendType.RDMA, RdmaBackendConfig(qp_per_transfer=2)
        )
    new_tensor = torch.zeros_like(old_tensor)
    new_mem = new_target.register_torch_tensor(new_tensor)
    assert new_mem.id == old_mem.id

    initiator.deregister_remote_engine(old_desc)
    initiator.register_remote_engine(new_target.get_engine_desc())
    old_tensor.zero_()
    initiator_tensor.random_(1, 256)
    wait_for_gpus()
    status = initiator.write(
        initiator_mem, 0, new_mem, 0, size, initiator.allocate_transfer_uid()
    )
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert not old_tensor.any(), "the write landed in the old engine's buffer"
    assert torch.equal(initiator_tensor.cpu(), new_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_engine_registered_over_by_its_replacement_gets_the_writes():
    """As above, but the new engine is registered without deregistering the old one first.
    It is another incarnation, so registering it resets the old engine's connections and
    memory regions, and the writes reach the new engine. A late deregistration of the old
    engine leaves the new one alone."""
    initiator, old_target = create_connected_engine_pair(
        "rereg_replace", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, old_tensor, initiator_mem, old_mem = alloc_and_register_mem(
        (initiator, old_target), (1, 4096)
    )
    size = initiator_tensor.numel()
    held = initiator.create_session(initiator_mem, old_mem)
    status = held.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()

    old_desc = old_target.get_engine_desc()
    new_target = IOEngine(
        key=old_desc.key, config=IOEngineConfig(host="127.0.0.1", port=0)
    )
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        new_target.create_backend(
            BackendType.RDMA, RdmaBackendConfig(qp_per_transfer=2)
        )
    new_tensor = torch.zeros_like(old_tensor)
    new_mem = new_target.register_torch_tensor(new_tensor)
    assert new_mem.id == old_mem.id
    assert new_target.get_engine_desc().incarnation != old_desc.incarnation

    initiator.register_remote_engine(new_target.get_engine_desc())
    assert not held.alive(), "a session to the replaced engine must be dead"
    old_tensor.zero_()
    initiator_tensor.random_(1, 256)
    wait_for_gpus()
    status = initiator.write(
        initiator_mem, 0, new_mem, 0, size, initiator.allocate_transfer_uid()
    )
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert not old_tensor.any(), "the write landed in the old engine's buffer"
    assert torch.equal(initiator_tensor.cpu(), new_tensor.cpu())

    sess = initiator.create_session(initiator_mem, new_mem)
    initiator.deregister_remote_engine(old_desc)
    assert sess.alive(), "a late deregistration of the old engine reset the new one"
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_registering_the_same_engine_again_keeps_its_connections():
    """Registering an engine again with the description it was registered with is not a
    replacement: its sessions stay alive and its writes go on."""
    initiator, target = create_connected_engine_pair(
        "rereg_same", qp_per_transfer=2, post_batch_size=-1, num_worker_threads=1
    )
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (1, 4096)
    )
    size = initiator_tensor.numel()
    sess = initiator.create_session(initiator_mem, target_mem)
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()

    initiator.register_remote_engine(target.get_engine_desc())
    assert sess.alive()
    target_tensor.zero_()
    initiator_tensor.random_(1, 256)
    wait_for_gpus()
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_successful_writes_always_have_inbound_notification_under_pressure():
    """Regression for notify all-or-none behavior.

    Under low SQ timeout and high-frequency writes, every successful write must
    still produce a corresponding inbound completion notification.
    """

    with temporary_env("MORI_IO_SQ_BACKOFF_TIMEOUT_US", "100"):
        initiator, target = create_connected_engine_pair(
            "regress_notify",
            qp_per_transfer=4,
            post_batch_size=1,
            num_worker_threads=1,
            enable_notification=True,
        )

        initiator_tensor, target_tensor, initiator_mem, target_mem = (
            alloc_and_register_mem((initiator, target), (1, 128))
        )

        initiator_key = initiator.get_engine_desc().key

        for i in range(50):
            transfer_uid = initiator.allocate_transfer_uid()
            status = initiator.write(initiator_mem, 0, target_mem, 0, 128, transfer_uid)
            wait_status(status)

            if status.Succeeded():
                inbound = wait_inbound_status_with_timeout(
                    target, initiator_key, transfer_uid, timeout_s=2.0
                )
                assert (
                    inbound is not None
                ), f"Missing inbound notification for successful transfer {i}"
                assert inbound.Succeeded()
            else:
                # Failed transfers may legitimately miss notification; they
                # should not poison future successful transfers.
                assert status.Code() in (
                    StatusCode.ERR_RDMA_OP,
                    StatusCode.ERR_BAD_STATE,
                )

        assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_batch_signals_before_the_next_batch_overflows_the_send_queue():
    """A post_batch_size that does not divide the admission limit must not
    leave a QP waiting on its own unsignaled WRs. max_send_wr=16 keeps 4 slots
    for completion markers, so 12 WRs are admitted: the second batch of 8 fits
    only after the first one completes, which needs a signaled WR."""
    config = IOEngineConfig(host="127.0.0.1", port=0)
    initiator = IOEngine(key="sq_batch_initiator", config=config)
    target = IOEngine(key="sq_batch_target", config=config)
    backend = RdmaBackendConfig(
        qp_per_transfer=1,
        post_batch_size=8,
        num_worker_threads=1,
        enable_notification=False,
    )
    backend.max_send_wr = 16
    with temporary_env("MORI_DISABLE_AUTO_XGMI", "1"):
        initiator.create_backend(BackendType.RDMA, backend)
        target.create_backend(BackendType.RDMA, backend)
    initiator.register_remote_engine(target.get_engine_desc())
    target.register_remote_engine(initiator.get_engine_desc())

    num_wrs, size = 32, 64
    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target), (2 * num_wrs * size,)
    )
    # Every other span, so no two requests merge: 4 batches of 8 WRs on one QP.
    offsets = [2 * i * size for i in range(num_wrs)]
    status = initiator.batch_write(
        [initiator_mem],
        [offsets],
        [target_mem],
        [offsets],
        [[size] * num_wrs],
        [initiator.allocate_transfer_uid()],
    )[0]
    wait_status(status)

    assert status.Succeeded(), status.Message()
    for offset in offsets:
        span = slice(offset, offset + size)
        assert torch.equal(initiator_tensor[span].cpu(), target_tensor[span].cpu())


def test_no_backend():
    config = IOEngineConfig(
        host="127.0.0.1",
        port=0,
    )
    initiator = IOEngine(key="no_be_initiator", config=config)
    target = IOEngine(key="no_be_target", config=config)

    initiator_desc = initiator.get_engine_desc()
    target_desc = target.get_engine_desc()

    initiator.register_remote_engine(target_desc)
    target.register_remote_engine(initiator_desc)

    initiator_tensor, target_tensor, initiator_mem, target_mem = alloc_and_register_mem(
        (initiator, target),
        (32,),
    )

    offsets = (0, 16)
    sizes = (16, 16)

    transfer_uid = initiator.allocate_transfer_uid()
    transfer_status = initiator.batch_read(
        [initiator_mem], [offsets], [target_mem], [offsets], [sizes], [transfer_uid]
    )[0]

    assert transfer_status.Failed()
    assert transfer_status.Code() == StatusCode.ERR_BAD_STATE

    sess = initiator.create_session(initiator_mem, target_mem)
    assert sess is None


@pytest.fixture(scope="module")
def xgmi_engine():
    set_log_level("info")
    config = IOEngineConfig(host="", port=0)
    engine = IOEngine(key="xgmi_engine", config=config)
    xgmi_config = XgmiBackendConfig(num_streams=64, num_events=64)
    engine.create_backend(BackendType.XGMI, xgmi_config)
    yield engine


def alloc_xgmi_mem(engine, src_gpu, dst_gpu, shape):
    src_tensor = torch.randn(
        shape, device=torch.device("cuda", src_gpu), dtype=torch.float32
    )
    dst_tensor = torch.zeros(
        shape, device=torch.device("cuda", dst_gpu), dtype=torch.float32
    )
    wait_for_gpus()
    src_mem = engine.register_torch_tensor(src_tensor)
    dst_mem = engine.register_torch_tensor(dst_tensor)
    return src_tensor, dst_tensor, src_mem, dst_mem


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
@pytest.mark.parametrize("enable_sess", (True, False))
@pytest.mark.parametrize("enable_batch", (True, False))
@pytest.mark.parametrize("op_type", ("write", "read"))
@pytest.mark.parametrize("batch_size", (1, 16))
@pytest.mark.parametrize("buffer_size", (64, 4096))
def test_xgmi_backend_ops(
    xgmi_engine, enable_sess, enable_batch, op_type, batch_size, buffer_size
):
    src_tensor, dst_tensor, src_mem, dst_mem = alloc_xgmi_mem(
        xgmi_engine, src_gpu=0, dst_gpu=1, shape=[batch_size, buffer_size]
    )

    if op_type == "read":
        src_tensor, dst_tensor = dst_tensor, src_tensor
        src_mem, dst_mem = dst_mem, src_mem

    sess = xgmi_engine.create_session(src_mem, dst_mem)
    offsets = [i * buffer_size * 4 for i in range(batch_size)]
    sizes = [buffer_size * 4 for _ in range(batch_size)]

    if enable_batch:
        if enable_sess:
            transfer_uid = sess.allocate_transfer_uid()
            func = sess.batch_read if op_type == "read" else sess.batch_write
            status = func(offsets, offsets, sizes, transfer_uid)
        else:
            transfer_uid = xgmi_engine.allocate_transfer_uid()
            func = (
                xgmi_engine.batch_read if op_type == "read" else xgmi_engine.batch_write
            )
            status = func(
                [src_mem], [offsets], [dst_mem], [offsets], [sizes], [transfer_uid]
            )[0]
    else:
        statuses = []
        for i in range(batch_size):
            if enable_sess:
                transfer_uid = sess.allocate_transfer_uid()
                func = sess.read if op_type == "read" else sess.write
                status = func(offsets[i], offsets[i], sizes[i], transfer_uid)
            else:
                transfer_uid = xgmi_engine.allocate_transfer_uid()
                func = xgmi_engine.read if op_type == "read" else xgmi_engine.write
                status = func(
                    src_mem, offsets[i], dst_mem, offsets[i], sizes[i], transfer_uid
                )
            statuses.append(status)

        for s in statuses:
            s.Wait()
            assert s.Succeeded()
        assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())
        return

    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="requires GPU")
def test_xgmi_same_device(xgmi_engine):
    src_tensor, dst_tensor, src_mem, dst_mem = alloc_xgmi_mem(
        xgmi_engine, src_gpu=0, dst_gpu=0, shape=(1024,)
    )
    transfer_uid = xgmi_engine.allocate_transfer_uid()
    status = xgmi_engine.write(src_mem, 0, dst_mem, 0, 1024 * 4, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_status_completes_without_wait(xgmi_engine):
    src_tensor, dst_tensor, src_mem, dst_mem = alloc_xgmi_mem(
        xgmi_engine, src_gpu=0, dst_gpu=1, shape=(1024,)
    )
    transfer_uid = xgmi_engine.allocate_transfer_uid()
    status = xgmi_engine.write(src_mem, 0, dst_mem, 0, 1024 * 4, transfer_uid)

    deadline = time.time() + 5
    while status.InProgress() and time.time() < deadline:
        time.sleep(0.01)

    assert not status.InProgress(), "XGMI status should progress without calling Wait()"
    assert status.Succeeded(), status.Message()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_no_inbound_notification(xgmi_engine):
    src_tensor, dst_tensor, src_mem, dst_mem = alloc_xgmi_mem(
        xgmi_engine, src_gpu=0, dst_gpu=1, shape=(1024,)
    )
    transfer_uid = xgmi_engine.allocate_transfer_uid()
    status = xgmi_engine.write(src_mem, 0, dst_mem, 0, 1024 * 4, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert xgmi_engine.pop_inbound_transfer_status("any_key", transfer_uid) is None


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_cross_engine_transfer():
    set_log_level("info")

    config = IOEngineConfig(host="", port=0)
    engine_a = IOEngine(key="xgmi_engine_a", config=config)
    engine_b = IOEngine(key="xgmi_engine_b", config=config)

    xgmi_config = XgmiBackendConfig(num_streams=64, num_events=64)
    engine_a.create_backend(BackendType.XGMI, xgmi_config)
    engine_b.create_backend(BackendType.XGMI, xgmi_config)

    engine_a.register_remote_engine(engine_b.get_engine_desc())
    engine_b.register_remote_engine(engine_a.get_engine_desc())

    src_tensor = torch.randn(1024, device=torch.device("cuda", 0), dtype=torch.float32)
    dst_tensor = torch.zeros(1024, device=torch.device("cuda", 1), dtype=torch.float32)
    wait_for_gpus()

    src_mem = engine_a.register_torch_tensor(src_tensor)
    dst_mem = engine_b.register_torch_tensor(dst_tensor)

    assert any(
        b != 0 for b in src_mem.ipc_handle
    ), "IPC handle should be filled by XGMI backend"
    assert any(
        b != 0 for b in dst_mem.ipc_handle
    ), "IPC handle should be filled by XGMI backend"

    src_mem_packed = src_mem.pack()
    dst_mem_packed = dst_mem.pack()

    remote_src_mem = MemoryDesc.unpack(src_mem_packed)
    remote_dst_mem = MemoryDesc.unpack(dst_mem_packed)

    assert (
        remote_src_mem.ipc_handle == src_mem.ipc_handle
    ), "IPC handle should survive serialization"
    assert (
        remote_dst_mem.ipc_handle == dst_mem.ipc_handle
    ), "IPC handle should survive serialization"

    transfer_uid = engine_b.allocate_transfer_uid()
    status = engine_b.read(dst_mem, 0, remote_src_mem, 0, 1024 * 4, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())

    dst_tensor.zero_()
    wait_for_gpus()
    assert not torch.equal(src_tensor.cpu(), dst_tensor.cpu())
    transfer_uid = engine_a.allocate_transfer_uid()
    status = engine_a.write(src_mem, 0, remote_dst_mem, 0, 1024 * 4, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())

    dst_tensor.zero_()
    wait_for_gpus()
    sess = engine_b.create_session(dst_mem, remote_src_mem)
    assert sess is not None
    transfer_uid = sess.allocate_transfer_uid()
    status = sess.read(0, 0, 1024 * 4, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())

    dst_tensor.zero_()
    wait_for_gpus()
    sess = engine_a.create_session(src_mem, remote_dst_mem)
    assert sess is not None
    transfer_uid = sess.allocate_transfer_uid()
    status = sess.write(0, 0, 1024 * 4, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())

    dst_tensor.zero_()
    wait_for_gpus()
    offsets = [0 * 4, 256 * 4, 512 * 4, 768 * 4]
    sizes = [256 * 4, 256 * 4, 256 * 4, 256 * 4]
    transfer_uid = engine_b.allocate_transfer_uid()
    status = engine_b.batch_read(
        [dst_mem], [offsets], [remote_src_mem], [offsets], [sizes], [transfer_uid]
    )[0]
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())

    dst_tensor.zero_()
    wait_for_gpus()
    transfer_uid = engine_a.allocate_transfer_uid()
    status = engine_a.batch_write(
        [src_mem], [offsets], [remote_dst_mem], [offsets], [sizes], [transfer_uid]
    )[0]
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())

    dst_tensor.zero_()
    wait_for_gpus()
    sess = engine_b.create_session(dst_mem, remote_src_mem)
    transfer_uid = sess.allocate_transfer_uid()
    status = sess.batch_read(offsets, offsets, sizes, transfer_uid)
    status.Wait()
    assert status.Succeeded()
    assert torch.equal(src_tensor.cpu(), dst_tensor.cpu())


def create_xgmi_engine(key):
    engine = IOEngine(key=key, config=IOEngineConfig(host="", port=0))
    engine.create_backend(
        BackendType.XGMI, XgmiBackendConfig(num_streams=64, num_events=64)
    )
    return engine


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_deregister_remote_engine_ends_its_sessions():
    """A session to a deregistered engine is dead and refuses transfers; registering the
    engine again gives working sessions."""
    initiator = create_xgmi_engine("xgmi_dereg_initiator")
    target = create_xgmi_engine("xgmi_dereg_target")
    target_desc = target.get_engine_desc()
    initiator.register_remote_engine(target_desc)
    initiator_tensor = torch.randn((1, 4096), device="cuda:0")
    target_tensor = torch.zeros((1, 4096), device="cuda:1")
    wait_for_gpus()
    initiator_mem = initiator.register_torch_tensor(initiator_tensor)
    target_mem = target.register_torch_tensor(target_tensor)
    size = initiator_tensor.numel() * initiator_tensor.element_size()

    sess = initiator.create_session(initiator_mem, target_mem)
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()

    initiator.deregister_remote_engine(target_desc)
    assert not sess.alive()
    status = sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Code() == StatusCode.ERR_BAD_STATE, status.Message()

    initiator.register_remote_engine(target_desc)
    target_tensor.zero_()
    wait_for_gpus()
    new_sess = initiator.create_session(initiator_mem, target_mem)
    assert new_sess.alive()
    status = new_sess.write(0, 0, size, initiator.allocate_transfer_uid())
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert torch.equal(initiator_tensor.cpu(), target_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_engine_replaced_under_the_same_key_gets_the_writes():
    """As test_engine_replaced_under_the_same_key_gets_the_writes, over XGMI: the old
    engine's cached session and memory mapping must not take the new engine's writes."""
    initiator = create_xgmi_engine("xgmi_replace_initiator")
    old_target = create_xgmi_engine("xgmi_replace_target")
    old_desc = old_target.get_engine_desc()
    initiator.register_remote_engine(old_desc)
    initiator_tensor = torch.randn((1, 4096), device="cuda:0")
    old_tensor = torch.zeros((1, 4096), device="cuda:1")
    wait_for_gpus()
    initiator_mem = initiator.register_torch_tensor(initiator_tensor)
    old_mem = old_target.register_torch_tensor(old_tensor)
    size = initiator_tensor.numel() * initiator_tensor.element_size()
    status = initiator.write(
        initiator_mem, 0, old_mem, 0, size, initiator.allocate_transfer_uid()
    )
    wait_status(status)
    assert status.Succeeded(), status.Message()

    new_target = create_xgmi_engine(old_desc.key)
    new_tensor = torch.zeros_like(old_tensor)
    new_mem = new_target.register_torch_tensor(new_tensor)
    assert new_mem.id == old_mem.id

    initiator.deregister_remote_engine(old_desc)
    initiator.register_remote_engine(new_target.get_engine_desc())
    old_tensor.zero_()
    wait_for_gpus()
    status = initiator.write(
        initiator_mem, 0, new_mem, 0, size, initiator.allocate_transfer_uid()
    )
    wait_status(status)
    assert status.Succeeded(), status.Message()
    assert not old_tensor.any(), "the write landed in the old engine's buffer"
    assert torch.equal(initiator_tensor.cpu(), new_tensor.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_fence_refuses_writes_until_unfenced():
    writer = create_xgmi_engine("xgmi_fence_writer")
    target = create_xgmi_engine("xgmi_fence_target")
    target.register_remote_engine(writer.get_engine_desc())
    writer.register_remote_engine(target.get_engine_desc())
    src = torch.full((4096,), 0x5A, dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros(4096, dtype=torch.uint8, device="cuda:1")
    wait_for_gpus()
    src_mem = writer.register_torch_tensor(src)
    dst_mem = target.register_torch_tensor(dst)
    sess = writer.create_session(src_mem, dst_mem)

    def write():
        status = sess.write(0, 0, 4096, writer.allocate_transfer_uid())
        wait_status(status)
        return status

    assert write().Succeeded()
    result = target.fence_remote_engine("xgmi_fence_writer")
    assert result.ok and result.endpoints_fenced == 1, result.message
    dst.zero_()
    wait_for_gpus()
    status = write()
    assert status.Code() == StatusCode.ERR_BAD_STATE, status.Message()
    assert not sess.alive()
    assert not dst.any()

    assert target.unfence_remote_engine("xgmi_fence_writer")
    assert sess.alive()
    assert write().Succeeded()
    assert torch.equal(src.cpu(), dst.cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_fence_survives_a_recreated_backend():
    writer = create_xgmi_engine("xgmi_recreate_writer")
    target = create_xgmi_engine("xgmi_recreate_target")
    writer.register_remote_engine(target.get_engine_desc())
    src = torch.full((4096,), 0x5A, dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros(4096, dtype=torch.uint8, device="cuda:1")
    wait_for_gpus()
    src_mem = writer.register_torch_tensor(src)
    dst_mem = target.register_torch_tensor(dst)

    def write():
        uid = writer.allocate_transfer_uid()
        status = writer.write(src_mem, 0, dst_mem, 0, 4096, uid)
        wait_status(status)
        return status

    assert write().Succeeded()
    assert target.fence_remote_engine("xgmi_recreate_writer").ok
    target.remove_backend(BackendType.XGMI)
    target.create_backend(BackendType.XGMI, XgmiBackendConfig())
    dst.zero_()
    wait_for_gpus()
    status = write()
    assert status.Code() == StatusCode.ERR_BAD_STATE, status.Message()
    assert not dst.any()
    result = target.fence_remote_engine("xgmi_recreate_writer")
    assert result.ok and result.endpoints_fenced == 1, result.message
    assert target.unfence_remote_engine("xgmi_recreate_writer")
    assert write().Succeeded()
    assert torch.equal(src.cpu(), dst.cpu())

    # Nor while there is no XGMI backend: the writer still has its mapping.
    target.remove_backend(BackendType.XGMI)
    result = target.fence_remote_engine("xgmi_recreate_writer")
    assert result.ok and result.endpoints_fenced == 1, result.message
    status = write()
    assert status.Code() == StatusCode.ERR_BAD_STATE, status.Message()
    assert target.unfence_remote_engine("xgmi_recreate_writer")
    assert write().Succeeded()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_fence_knows_peers_from_before_the_backend():
    """An engine of the same process that was registered while the target had no XGMI backend
    counts, also after another took its key: it may be copying without the gate."""
    key = "xgmi_early_writer"
    dst = torch.zeros(4096, dtype=torch.uint8, device="cuda:1")
    wait_for_gpus()

    def engine(name):
        return IOEngine(key=name, config=IOEngineConfig(host="", port=0))

    def fence(target, *earlier):
        for peer in earlier:
            target.register_remote_engine(peer.get_engine_desc())
        return target.fence_remote_engine(key)

    first, second = engine(key), create_xgmi_engine(key)
    for before, ok in (([], True), ([first], False), ([first, second], False)):
        target = engine(f"xgmi_early_target_{len(before)}")
        target.register_torch_tensor(dst)
        for peer in before:
            target.register_remote_engine(peer.get_engine_desc())
        target.create_backend(BackendType.XGMI, XgmiBackendConfig())
        second.register_remote_engine(target.get_engine_desc())
        assert fence(target, second).ok == ok

    # And while the backend is removed.
    target = create_xgmi_engine("xgmi_early_target_removed")
    target.register_torch_tensor(dst)
    second.register_remote_engine(target.get_engine_desc())
    assert fence(target, second).ok
    target.remove_backend(BackendType.XGMI)
    assert fence(target).ok
    assert not fence(target, first).ok


XGMI_FENCE_BUFFER_BYTES = 256 << 20
XGMI_FENCE_LATE_BYTE = 0xA5


def _xgmi_fence_writer(conn, target_desc, target_mem):
    """Child process of the tests below: keeps writes into the parent's buffer in flight, until
    it is stopped or killed. Goes on after refusals, as an application that retries would.
    """
    try:
        engine = create_xgmi_engine("xgmi_fence_stalled_writer")
        src = torch.full(
            (XGMI_FENCE_BUFFER_BYTES,),
            XGMI_FENCE_LATE_BYTE,
            dtype=torch.uint8,
            device="cuda:0",
        )
        torch.cuda.synchronize(src.device)
        src_mem = engine.register_torch_tensor(src)
        mem = MemoryDesc.unpack(target_mem)
        conn.send(engine.get_engine_desc().pack())
        engine.register_remote_engine(EngineDesc.unpack(target_desc))
        in_flight = []
        reported = False
        while True:
            while len(in_flight) < 16:
                uid = engine.allocate_transfer_uid()
                in_flight.append(
                    engine.write(src_mem, 0, mem, 0, XGMI_FENCE_BUFFER_BYTES, uid)
                )
            status = in_flight.pop(0)
            wait_status(status)
            if not reported:
                assert status.Succeeded(), status.Message()
                conn.send("writing")
                reported = True
    except Exception as e:  # the parent fails on what it receives
        conn.send(repr(e))


@contextmanager
def _xgmi_fence_setup():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    target = create_xgmi_engine("xgmi_fence_stall_target")
    dst = torch.zeros(XGMI_FENCE_BUFFER_BYTES, dtype=torch.uint8, device="cuda:1")
    wait_for_gpus()
    dst_mem = target.register_torch_tensor(dst)
    conn, child_conn = ctx.Pipe()
    child = ctx.Process(
        target=_xgmi_fence_writer,
        args=(child_conn, target.get_engine_desc().pack(), dst_mem.pack()),
    )
    child.start()
    child_conn.close()
    try:
        assert conn.poll(120), "the writer did not come up"
        target.register_remote_engine(EngineDesc.unpack(conn.recv()))
        assert conn.poll(120), "the writer did not write"
        message = conn.recv()
        assert message == "writing", message
        assert bool((dst == XGMI_FENCE_LATE_BYTE).any()), "the writes did not land"
        yield target, dst, child
    finally:
        child.kill()
        child.join()


def _reuse(dst):
    dst.fill_(0x11)
    torch.cuda.synchronize(dst.device)


def _overwritten(dst):
    torch.cuda.synchronize(dst.device)
    return bool((dst != 0x11).any())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
def test_xgmi_fence_stalled_writer_lands_nothing_late():
    """A writer that stalls with copies in flight and resumes must not reach the target's
    buffer once a fence was granted. Without a fence it does, which the test checks first.
    """
    with _xgmi_fence_setup() as (target, dst, child):
        os.kill(child.pid, signal.SIGSTOP)
        time.sleep(1)  # what the GPU already has runs to its end
        _reuse(dst)
        os.kill(child.pid, signal.SIGCONT)
        time.sleep(1)
        assert _overwritten(
            dst
        ), "the writer writes nothing late: the test shows nothing"

        granted_while_stopped = 0
        for _ in range(10):
            os.kill(child.pid, signal.SIGSTOP)
            _, wait = os.waitpid(child.pid, os.WUNTRACED)
            assert os.WIFSTOPPED(wait)
            result = target.fence_remote_engine("xgmi_fence_stalled_writer")
            stopped = result.ok
            granted_while_stopped += stopped
            if not stopped:
                assert result.endpoints_failed == 1, result.message
                os.kill(child.pid, signal.SIGCONT)
                deadline = time.monotonic() + 20
                while not result.ok and time.monotonic() < deadline:
                    result = target.fence_remote_engine("xgmi_fence_stalled_writer")
                assert result.ok, result.message
            _reuse(dst)
            os.kill(child.pid, signal.SIGCONT)
            time.sleep(0.5)
            assert not _overwritten(dst), "a write landed after the fence was granted"
            assert target.unfence_remote_engine("xgmi_fence_stalled_writer")
            time.sleep(0.2)
            assert _overwritten(dst), "the writer did not get back in after the unfence"
        assert granted_while_stopped < 10, "no fence met a transfer in flight"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
@pytest.mark.skipif(
    os.stat("/proc/self/ns/pid").st_ino != 0xEFFFFFFC
    or not os.path.isdir("/sys/class/kfd/kfd/proc"),
    reason="a killed peer is only seen to be gone from the host pid namespace",
)
def test_xgmi_fence_of_a_killed_writer():
    """Killed with copies in flight, the writer is cut off once KFD has destroyed its queues."""
    with _xgmi_fence_setup() as (target, dst, child):
        assert os.path.isdir(f"/sys/class/kfd/kfd/proc/{child.pid}")
        os.kill(child.pid, signal.SIGKILL)
        deadline = time.monotonic() + 30
        result = target.fence_remote_engine("xgmi_fence_stalled_writer")
        while not result.ok and time.monotonic() < deadline:
            result = target.fence_remote_engine("xgmi_fence_stalled_writer")
        assert result.ok, result.message
        assert not os.path.exists(f"/sys/class/kfd/kfd/proc/{child.pid}")
        _reuse(dst)
        time.sleep(1)
        assert not _overwritten(dst), "a write landed after the fence was granted"


XGMI_IPC_BUFFER_BYTES = 32 << 20


def _xgmi_target(conn):
    """Child process of the test below: an engine under the test's key with a buffer; reports
    which bytes the buffer ended up with."""
    try:
        engine = create_xgmi_engine("xgmi_ipc_replace_target")
        # Large, so that it is an allocation of its own: an IPC mapping covers the whole
        # allocation, and a stale one would still reach a buffer that shares it.
        buf = torch.zeros(XGMI_IPC_BUFFER_BYTES, dtype=torch.uint8, device="cuda:1")
        torch.cuda.synchronize(buf.device)  # zeroed before the parent writes
        mem = engine.register_torch_tensor(buf)
        conn.send((engine.get_engine_desc().pack(), mem.pack()))
        conn.recv()  # the parent has written
        torch.cuda.synchronize(buf.device)
        conn.send(sorted(set(buf[:4096].cpu().tolist())))
    except Exception as e:  # the parent fails on what it receives
        conn.send(repr(e))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
@pytest.mark.parametrize(
    "deregister", [True, False], ids=["deregistered", "registered_over"]
)
def test_xgmi_replaced_engine_in_another_process_gets_the_writes(deregister):
    """Across processes the initiator maps the target's memory over IPC and keeps the mapping
    by (engine key, memory id). A target restarted under the same key repeats the ids, so the
    old process's mappings must be closed, or the write lands in its buffer. Registering the
    new process over the old one, without deregistering it, closes them too."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    conns, children = [], []
    try:
        targets = []
        # One process each, as a restart: the second has another pid.
        for _ in range(2):
            conn, child_conn = ctx.Pipe()
            child = ctx.Process(target=_xgmi_target, args=(child_conn,))
            child.start()
            child_conn.close()
            conns.append(conn)
            children.append(child)
            assert conn.poll(120), "a target process did not come up"
            desc, mem = conn.recv()
            targets.append((EngineDesc.unpack(desc), MemoryDesc.unpack(mem)))
        (old_desc, old_mem), (new_desc, new_mem) = targets
        assert new_desc.key == old_desc.key and new_mem.id == old_mem.id
        assert new_desc.pid != old_desc.pid

        initiator = create_xgmi_engine("xgmi_ipc_replace_initiator")
        src = torch.empty(4096, dtype=torch.uint8, device="cuda:0")
        src_mem = initiator.register_torch_tensor(src)

        def write(value, remote_mem):
            src.fill_(value)
            wait_for_gpus()
            status = initiator.write(
                src_mem, 0, remote_mem, 0, 4096, initiator.allocate_transfer_uid()
            )
            wait_status(status)
            assert status.Succeeded(), status.Message()

        initiator.register_remote_engine(old_desc)
        write(0x11, old_mem)
        if deregister:
            initiator.deregister_remote_engine(old_desc)
        initiator.register_remote_engine(new_desc)
        write(0x22, new_mem)

        for conn in conns:
            conn.send("written")
        received = []
        for conn in conns:
            assert conn.poll(60), "a target process did not report"
            received.append(conn.recv())
        assert received == [[0x11], [0x22]]
    finally:
        for conn in conns:
            conn.close()  # ends a child still waiting for the parent
        for child in children:
            child.join(timeout=30)
            if child.is_alive():
                child.terminate()
                child.join()
