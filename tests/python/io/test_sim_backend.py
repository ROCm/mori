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
"""Simulated MORI-IO backends (MORI_IO_SIM_ENABLE=1): no GPU or NIC is needed.

Memory pointers are fake and never dereferenced; control flow, timing and
notifications are real.
"""
import ctypes
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time

import pytest

import mori.io
from mori.cpp import io_sim_profile
from mori.io import (
    BackendType,
    EngineDesc,
    IOEngine,
    IOEngineConfig,
    MemoryDesc,
    MemoryLocationType,
    PollCqMode,
    RdmaBackendConfig,
    StatusCode,
)

MiB = 1 << 20
FAKE_PTR = 0x7F0000000000
_counter = [0]


# Fixed profiles, so the timing checks do not move with the calibrated defaults.
PROFILES = {
    "RDMA": {"BW_GBPS": 45, "LATENCY_US": 5, "SEGMENT_NS": 20, "OP_US": 0},
    "TCP": {"BW_GBPS": 10, "LATENCY_US": 30, "SEGMENT_NS": 200, "OP_US": 0},
    "XGMI": {"BW_GBPS": 50, "LATENCY_US": 10, "SEGMENT_NS": 0, "OP_US": 0},
}


@pytest.fixture(autouse=True)
def sim_env(monkeypatch):
    monkeypatch.setenv("MORI_IO_SIM_ENABLE", "1")
    for k in (
        "MORI_NODE_ID",
        "MORI_IO_SIM_BACKEND",
        "MORI_IO_SIM_TIME_SCALE",
        "MORI_IO_SIM_CATALOG",
        "MORI_IO_SIM_GPU",
        "MORI_IO_SIM_NIC",
        "MORI_SIM_LINK_LIB",
        "MORI_RDMA_TC",
        "MORI_IO_TC",
        "MORI_IO_TC_DISABLE",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(k, raising=False)
    for backend, profile in PROFILES.items():
        monkeypatch.delenv(f"MORI_IO_SIM_{backend}_POST_ON_HOST", raising=False)
        for k, v in profile.items():
            monkeypatch.setenv(f"MORI_IO_SIM_{backend}_{k}", str(v))
    return monkeypatch


def make_engine(tag, *, notification=True, backend=BackendType.RDMA):
    _counter[0] += 1
    eng = IOEngine(f"{tag}-{_counter[0]}", IOEngineConfig(host="127.0.0.1", port=0))
    if backend == BackendType.RDMA:
        # Same positional config sglang's mori connector passes.
        eng.create_backend(
            BackendType.RDMA,
            RdmaBackendConfig(4, -1, 4, PollCqMode.POLLING, notification),
        )
    else:
        eng.create_backend(backend)
    return eng


def connect(a, b):
    a.register_remote_engine(b.get_engine_desc())
    b.register_remote_engine(a.get_engine_desc())


def gpu_mem(eng, size, device=0):
    return eng.register_memory(FAKE_PTR, size, device, MemoryLocationType.GPU)


def write(a, src, dst, sizes, local_offs=None, remote_offs=None):
    uid = a.allocate_transfer_uid()
    local_offs = local_offs if local_offs is not None else [0] * len(sizes)
    remote_offs = remote_offs if remote_offs is not None else [0] * len(sizes)
    return (
        uid,
        a.batch_write([src], [local_offs], [dst], [remote_offs], [sizes], [uid])[0],
    )


def timed_wait(a, statuses, t0):
    rc = a.wait_all(statuses)
    return rc, (time.perf_counter() - t0) * 1e3


def model_ms(nbytes, gbps, lat_us, segs=1, seg_ns=0.0, op_us=0.0):
    return (
        nbytes / (gbps * 1e9) * 1e3 + lat_us / 1e3 + segs * seg_ns / 1e6 + op_us / 1e3
    )


def assert_close_ms(got, want, tol=0.25, slack_ms=1.5):
    assert want * (1 - tol) <= got <= want * (1 + tol) + slack_ms, (got, want)


def pop_inbound(eng, remote_key, uid, timeout_s=0.1):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = eng.pop_inbound_transfer_status(remote_key, uid)
        if st is not None:
            return st
        time.sleep(0.001)
    return None


def test_rdma_write_timing_and_notification():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    assert a.get_engine_desc().port > 0
    src, dst = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    t0 = time.perf_counter()
    uid, st = write(a, src, dst, [256 * MiB])
    rc, ms = timed_wait(a, [st], t0)
    assert rc == StatusCode.SUCCESS, st.Message()
    assert_close_ms(ms, model_ms(256 * MiB, 45, 5, 1, 20))
    inbound = pop_inbound(b, a.get_engine_desc().key, uid)
    assert inbound is not None and inbound.Succeeded()
    assert b.pop_inbound_transfer_status(a.get_engine_desc().key, uid + 1000) is None


def test_link_is_shared_fifo_per_direction():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src, dst = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    t0 = time.perf_counter()
    sts = [write(a, src, dst, [64 * MiB])[1] for _ in range(8)]
    rc, ms = timed_wait(a, sts, t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(8 * 64 * MiB, 45, 5, 8, 20))

    t0 = time.perf_counter()
    _, w = write(a, src, dst, [128 * MiB])
    r = a.batch_read(
        [src], [[0]], [dst], [[0]], [[128 * MiB]], [a.allocate_transfer_uid()]
    )[0]
    rc, ms = timed_wait(a, [w, r], t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(128 * MiB, 45, 5, 1, 20))


def writes_ms(eng, pairs, size):
    """The time of one write of `size` for each (src, dst), posted together."""
    t0 = time.perf_counter()
    sts = [write(eng, src, dst, [size])[1] for src, dst in pairs]
    rc, ms = timed_wait(eng, sts, t0)
    assert rc == StatusCode.SUCCESS
    return ms


def test_each_gpu_has_its_own_nic():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src = [gpu_mem(a, 1 << 30, device=d) for d in (0, 1)]
    src.append(a.register_memory(FAKE_PTR, 1 << 30, -1, MemoryLocationType.CPU))
    dst = gpu_mem(b, 1 << 30)
    one = model_ms(256 * MiB, 45, 5, 1, 20)
    assert_close_ms(writes_ms(a, [(s, dst) for s in src], 256 * MiB), one)
    assert_close_ms(writes_ms(a, [(src[0], dst)] * 2, 256 * MiB), 2 * one)


def test_each_gpu_pair_has_its_own_xgmi_link():
    a = make_engine("pf", backend=BackendType.XGMI)
    b = make_engine("dc", backend=BackendType.XGMI)
    connect(a, b)
    src = gpu_mem(a, 1 << 30)
    dst = [gpu_mem(b, 1 << 30, device=d) for d in (1, 2)]
    one = model_ms(256 * MiB, 50, 10)
    assert_close_ms(writes_ms(a, [(src, d) for d in dst], 256 * MiB), one)
    assert_close_ms(writes_ms(a, [(src, dst[0])] * 2, 256 * MiB), 2 * one)


def test_xgmi_link_is_the_one_from_gpu_to_gpu():
    a = make_engine("pf", backend=BackendType.XGMI)
    b, c = (make_engine("dc", backend=BackendType.XGMI) for _ in range(2))
    connect(a, b)
    connect(a, c)
    size = 256 * MiB
    one = model_ms(size, 50, 10)
    g0, g1 = gpu_mem(a, 1 << 30), gpu_mem(a, 1 << 30, device=1)
    # Two engines on one GPU are behind the same link.
    pairs = [(g0, gpu_mem(e, 1 << 30, device=1)) for e in (b, c)]
    assert_close_ms(writes_ms(a, pairs, size), 2 * one)

    def write_and_read(local, remote):
        """GPU 0 writes to GPU 1; at the same time `local` reads from `remote`."""
        t0 = time.perf_counter()
        w = write(a, g0, pairs[0][1], [size])[1]
        r = a.batch_read(
            [local], [[0]], [remote], [[0]], [[size]], [a.allocate_transfer_uid()]
        )[0]
        rc, ms = timed_wait(a, [w, r], t0)
        assert rc == StatusCode.SUCCESS
        return ms

    # A read into GPU 1 from GPU 0 goes the way of the write; one into GPU 0 the other way.
    assert_close_ms(write_and_read(g1, gpu_mem(b, 1 << 30)), 2 * one)
    assert_close_ms(write_and_read(g0, pairs[0][1]), one)


def test_gpus_are_named_across_processes(sim_env):
    a = make_engine("pf")
    assert gpu_mem(a, MiB, device=1).device_bus_id == "sim:1"
    sim_env.setenv("HIP_VISIBLE_DEVICES", "4,5")
    assert gpu_mem(a, MiB, device=1).device_bus_id == "sim:5"
    sim_env.setenv("ROCR_VISIBLE_DEVICES", "GPU-a,GPU-b,2,3,6,7")
    assert gpu_mem(a, MiB, device=1).device_bus_id == "sim:7"
    sim_env.setenv("HIP_VISIBLE_DEVICES", "1")
    assert gpu_mem(a, MiB).device_bus_id == "sim:GPU-b"
    sim_env.setenv("HIP_VISIBLE_DEVICES", "-1")  # no GPU: only the simulated ones
    sim_env.delenv("ROCR_VISIBLE_DEVICES")
    assert gpu_mem(a, MiB, device=3).device_bus_id == "sim:3"


def test_tcp_shares_one_nic_between_gpus():
    a = make_engine("pf", backend=BackendType.TCP)
    b = make_engine("dc", backend=BackendType.TCP)
    connect(a, b)
    pairs = [(gpu_mem(a, 1 << 30, device=d), gpu_mem(b, 1 << 30)) for d in (0, 1)]
    assert_close_ms(
        writes_ms(a, pairs, 64 * MiB), model_ms(2 * 64 * MiB, 10, 30, 2, 200)
    )


@pytest.fixture(scope="module")
def link_model(tmp_path_factory):
    """tests/cpp/utils/sim_link_model.cpp: over RDMA, 10 GB/s to GPU 0, 20 to GPU 1, ..."""
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    root = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    lib = str(tmp_path_factory.mktemp("links") / "liblinks.so")
    src = os.path.join(root, "tests", "cpp", "utils", "sim_link_model.cpp")
    inc = os.path.join(root, "include")
    subprocess.check_call([cxx, "-shared", "-fPIC", "-I", inc, "-o", lib, src])
    return lib


def test_link_model_gives_the_rate_between_two_gpus(sim_env, link_model):
    sim_env.setenv("MORI_SIM_LINK_LIB", link_model)
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    size = 128 * MiB
    src = gpu_mem(a, 1 << 30, device=1)
    # The slower one of the profile (45) and the links; no path to GPU 7, GPU 8 is unknown.
    for device, gbps in ((0, 10), (2, 30), (5, 45), (7, 45), (8, 45)):
        dst = gpu_mem(b, 1 << 30, device=device)
        want = model_ms(size, gbps, 5, 1, 20)
        assert_close_ms(writes_ms(a, [(src, dst)], size), want)
    # A read into GPU 1.
    t0 = time.perf_counter()
    dst = gpu_mem(b, 1 << 30, device=4)
    st = a.batch_read(
        [src], [[0]], [dst], [[0]], [[size]], [a.allocate_transfer_uid()]
    )[0]
    rc, ms = timed_wait(a, [st], t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(size, 20, 5, 1, 20))

    # Memory registered before the backend is there has its place too.
    late = IOEngine("dc-late", IOEngineConfig(host="127.0.0.1", port=0))
    early = gpu_mem(late, 1 << 30)
    late.create_backend(
        BackendType.RDMA, RdmaBackendConfig(4, -1, 4, PollCqMode.POLLING, True)
    )
    connect(a, late)
    assert_close_ms(writes_ms(a, [(src, early)], size), model_ms(size, 10, 5, 1, 20))

    # Without a profile bandwidth the links alone give it: 60 GB/s to GPU 5.
    sim_env.delenv("MORI_IO_SIM_RDMA_BW_GBPS")
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    pair = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30, device=5)
    assert_close_ms(writes_ms(a, [pair], 4 * size), model_ms(4 * size, 60, 5, 1, 20))


def test_no_link_limits_a_copy_on_one_gpu(sim_env, link_model):
    sim_env.setenv("MORI_SIM_LINK_LIB", link_model)
    size = 1 << 30
    for given, want in ((True, model_ms(size, 50, 10)), (False, model_ms(0, 1, 10))):
        if not given:
            sim_env.delenv("MORI_IO_SIM_XGMI_BW_GBPS")
        a = make_engine("pf", backend=BackendType.XGMI)
        b = make_engine("dc", backend=BackendType.XGMI)
        connect(a, b)
        assert_close_ms(
            writes_ms(a, [(gpu_mem(a, size), gpu_mem(b, size))], size), want
        )


def shared_links(sim_env, lib, tmp_path, delay_ms):
    """A model whose transfers share the links (a library is loaded once per path)."""
    copy, log = str(tmp_path / "libshared.so"), tmp_path / "log"
    shutil.copy(lib, copy)
    sim_env.setenv("TEST_SHARED_LINKS", f"{delay_ms},{log}")
    sim_env.setenv("MORI_SIM_LINK_LIB", copy)
    return lambda: [line.split() for line in log.read_text().splitlines()]


def test_shared_links_move_the_end_of_a_transfer(sim_env, link_model, tmp_path):
    log = shared_links(sim_env, link_model, tmp_path, 20)
    sim_env.setenv("MORI_RDMA_TC", "104")
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    size = 128 * MiB
    src = gpu_mem(a, 1 << 30, device=1)
    near, far = (gpu_mem(b, 1 << 30, device=d) for d in (0, 5))
    # The bytes end 20 ms later than alone; the latency comes after them.
    assert_close_ms(
        writes_ms(a, [(src, near)], size), model_ms(size, 10, 5, 1, 20) + 20
    )
    writes_ms(a, [(src, near), (src, far)], size)
    st = a.batch_read(
        [src], [[0]], [far], [[0]], [[size]], [a.allocate_transfer_uid()]
    )[0]
    assert a.wait_all([st]) == StatusCode.SUCCESS

    rows = log()
    begins = [[int(x) for x in r[2:]] for r in rows if r[0] == "begin"]
    assert len(begins) == 4 and sum(r[0] == "over" for r in rows) == 4
    transport, tc = 2, 104
    for row, (gpus, read) in zip(
        begins, (((2, 1), 0), ((2, 1), 0), ((2, 6), 0), ((6, 2), 1))
    ):
        assert row[:4] == [transport, *gpus, size] and row[7:] == [read, tc]
    # Two writes from one NIC: one queue, the second starts where the first ends alone.
    (_, _, _, _, q1, _, end1, _, _), (_, _, _, _, q2, start2, end2, _, _) = begins[1:3]
    assert q1 == q2 == begins[0][4] != begins[3][4]
    assert start2 == end1 and end2 - start2 == pytest.approx(size / 45, rel=1e-3)


def test_shared_links_and_the_posting_time(sim_env, link_model, tmp_path):
    # Whatever is later: the bytes on the shared links, or the posting on the calling thread.
    shared_links(sim_env, link_model, tmp_path, 10)
    sim_env.setenv("MORI_IO_SIM_RDMA_POST_ON_HOST", "1")
    size = 128 * MiB
    for op_us, want in (
        (0, model_ms(size, 10, 5) + 10),
        (40000, 40 + model_ms(0, 1, 5)),
    ):
        sim_env.setenv("MORI_IO_SIM_RDMA_OP_US", str(op_us))
        a, b = make_engine("pf"), make_engine("dc")
        connect(a, b)
        pair = gpu_mem(a, 1 << 30, device=1), gpu_mem(b, 1 << 30)
        assert_close_ms(writes_ms(a, [pair], size), want)


def test_shared_links_that_do_not_know_the_end_yet(sim_env, link_model, tmp_path):
    # Any later time stands for "not known": asked again after a second, and nothing waits for it.
    log = shared_links(sim_env, link_model, tmp_path, 0)
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    pair = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    start, submits, sts = time.monotonic(), [], []
    for _ in range(5):
        t = time.monotonic()
        sts += a.batch_write(
            [pair[0]], [[0]], [pair[1]], [[0]], [[MiB]], [a.allocate_transfer_uid()]
        )
        submits.append(time.monotonic() - t)
        time.sleep(0.05)
    assert max(submits) < 0.1
    assert a.wait_all(sts) == StatusCode.SUCCESS
    assert 1.0 < time.monotonic() - start < 1.6
    assert sum(r[0] == "over" for r in log()) == 5


@pytest.mark.parametrize(
    "env, tc",
    [
        ({"MORI_RDMA_TC": "104"}, 104),
        ({"MORI_RDMA_TC": "104", "MORI_IO_TC": "96"}, 96),
        ({"MORI_RDMA_TC": "104", "MORI_IO_TC": "300"}, 104),
        ({"MORI_RDMA_TC": "104", "MORI_IO_TC": "-1"}, 104),
        ({"MORI_RDMA_TC": "104", "MORI_IO_TC_DISABLE": "1"}, -1),
        ({}, -1),
    ],
)
def test_shared_links_get_the_traffic_class_of_the_qps(
    sim_env, link_model, tmp_path, env, tc
):
    log = shared_links(sim_env, link_model, tmp_path, 1)
    for name, value in env.items():
        sim_env.setenv(name, value)
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    writes_ms(a, [(gpu_mem(a, MiB), gpu_mem(b, MiB))], MiB)
    assert int(log()[0][-1]) == tc


def test_a_transfer_that_stops_leaves_the_shared_links(sim_env, link_model, tmp_path):
    log = shared_links(sim_env, link_model, tmp_path, 10)
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    pair = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    st = [
        a.batch_write(
            [pair[0]], [[0]], [pair[1]], [[0]], [[1 << 30]], [a.allocate_transfer_uid()]
        )[0]
        for _ in range(2)
    ]
    a.fence_remote_engine(b.get_engine_desc().key)
    assert a.wait_all(st) != StatusCode.SUCCESS
    assert sorted(r[0] for r in log()) == ["begin", "begin", "cancel", "cancel"]


def test_place_travels_with_the_descriptor(sim_env, link_model):
    # The owner places its memory; the peer gets the place with the packed descriptor.
    dst = gpu_mem(make_engine("dc"), MiB)
    assert MemoryDesc.unpack(dst.pack()) == dst
    sim_env.setenv("MORI_SIM_LINK_LIB", link_model)
    placed = MemoryDesc.unpack(gpu_mem(make_engine("dc"), MiB).pack())
    assert len(placed.pack()) > len(dst.pack())


def test_bad_link_model_is_rejected(sim_env, tmp_path):
    lib = tmp_path / "liblinks.so"
    lib.write_text("")
    sim_env.setenv("MORI_SIM_LINK_LIB", str(lib))
    with pytest.raises(RuntimeError, match="MORI_SIM_LINK_LIB"):
        make_engine("pf")
    sim_env.setenv("MORI_SIM_LINK_LIB", "libdl.so.2")
    with pytest.raises(RuntimeError, match="has no link model of version 1"):
        make_engine("pf")


def test_messages_do_not_wait_for_an_ack():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src = gpu_mem(a, MiB)
    times = []
    for _ in range(5):
        dst = gpu_mem(b, MiB)
        for _ in range(3):
            t0 = time.perf_counter()
            uid, st = write(a, src, dst, [4096])
            assert pop_inbound(b, a.get_engine_desc().key, uid) is not None
            times.append((time.perf_counter() - t0) * 1e3)
            assert a.wait_all([st]) == StatusCode.SUCCESS
    # One stall is noise of the host, but each new memory and the first notification had one.
    assert sorted(times)[-2] < 20, times


def test_notification_disabled():
    a, b = make_engine("pf", notification=False), make_engine("dc", notification=False)
    connect(a, b)
    src, dst = gpu_mem(a, 64 * MiB), gpu_mem(b, 64 * MiB)
    uid, st = write(a, src, dst, [4096] * 64)
    assert a.wait_all([st]) == StatusCode.SUCCESS
    assert pop_inbound(b, a.get_engine_desc().key, uid, timeout_s=0.01) is None


def test_session_api():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    sess = a.create_session(gpu_mem(a, 64 * MiB), gpu_mem(b, 64 * MiB))
    assert sess is not None and sess.alive()
    st = sess.batch_write(
        [0, 4096], [8192, 0], [4096, 4096], sess.allocate_transfer_uid()
    )
    st.Wait()
    assert st.Succeeded(), st.Message()
    st = sess.read(0, 0, 1 * MiB, sess.allocate_transfer_uid())
    st.Wait()
    assert st.Succeeded(), st.Message()


def test_out_of_bounds_rejected():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    _, st = write(a, gpu_mem(a, MiB), gpu_mem(b, MiB), [4096], remote_offs=[MiB - 100])
    assert st.Code() == StatusCode.ERR_INVALID_ARGS


def test_unknown_remote_memory_raises():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src, dst = gpu_mem(a, MiB), gpu_mem(b, MiB)
    b.deregister_memory(dst)
    with pytest.raises(RuntimeError, match="size mismatch"):
        write(a, src, dst, [4096])


def test_rdma_request_remapped_to_tcp(sim_env):
    sim_env.setenv("MORI_IO_SIM_BACKEND", "tcp")
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    assert a.get_engine_desc().port > 0
    t0 = time.perf_counter()
    _, st = write(a, gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30), [256 * MiB])
    rc, ms = timed_wait(a, [st], t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(256 * MiB, 10, 30, 1, 200))


def test_explicit_tcp_backend_notifies():
    a = make_engine("pf", backend=BackendType.TCP)
    b = make_engine("dc", backend=BackendType.TCP)
    connect(a, b)
    uid, st = write(a, gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30), [64 * MiB])
    assert a.wait_all([st]) == StatusCode.SUCCESS
    assert pop_inbound(b, a.get_engine_desc().key, uid) is not None


def test_rdma_and_tcp_cannot_share_an_engine():
    a = make_engine("pf")
    with pytest.raises(RuntimeError, match="MORI_IO_SIM_BACKEND"):
        a.create_backend(BackendType.TCP)


def test_xgmi_only_for_same_node_gpu_pairs(sim_env):
    sim_env.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    sim_env.setenv("MORI_IO_SIM_XGMI_BW_GBPS", "100")
    sim_env.setenv("MORI_NODE_ID", "nodeA")
    a, b = make_engine("pf"), make_engine("dc")
    sim_env.setenv("MORI_NODE_ID", "nodeB")
    c = make_engine("dc")
    connect(a, b)
    connect(a, c)
    src = gpu_mem(a, 1 << 30)

    t0 = time.perf_counter()
    uid, st = write(a, src, gpu_mem(b, 1 << 30, device=1), [256 * MiB])
    rc, ms = timed_wait(a, [st], t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(256 * MiB, 100, 10))
    assert pop_inbound(b, a.get_engine_desc().key, uid, timeout_s=0.01) is None

    for dst in (
        gpu_mem(c, 1 << 30),
        b.register_memory(FAKE_PTR, 1 << 30, -1, MemoryLocationType.CPU),
    ):
        t0 = time.perf_counter()
        _, st = write(a, src, dst, [256 * MiB])
        rc, ms = timed_wait(a, [st], t0)
        assert rc == StatusCode.SUCCESS
        assert_close_ms(ms, model_ms(256 * MiB, 45, 5, 1, 20))


def test_time_scale(sim_env):
    sim_env.setenv("MORI_IO_SIM_TIME_SCALE", "10")
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    t0 = time.perf_counter()
    _, st = write(a, gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30), [512 * MiB])
    rc, ms = timed_wait(a, [st], t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(512 * MiB, 45, 5, 1, 20) / 10)


def test_peer_death_fails_transfers_and_reports():
    child = subprocess.Popen(
        [sys.executable, __file__, "--target"], stdout=subprocess.PIPE, text=True
    )
    try:
        edesc = EngineDesc.unpack(bytes.fromhex(child.stdout.readline().strip()))
        mdesc = MemoryDesc.unpack(bytes.fromhex(child.stdout.readline().strip()))
        a = make_engine("pf")
        a.register_remote_engine(edesc)
        src = gpu_mem(a, 64 * MiB)
        _, st = write(a, src, mdesc, [MiB])
        assert a.wait_all([st]) == StatusCode.SUCCESS, st.Message()
    finally:
        child.kill()
        child.wait()
    time.sleep(0.05)
    _, st = write(a, src, mdesc, [MiB])
    assert a.wait_all([st]) == StatusCode.ERR_RDMA_OP
    ev = a.pop_peer_failure()
    assert ev is not None and ev.remote_engine_key == edesc.key
    _, st = write(a, src, mdesc, [MiB])
    assert st.Failed()


def test_fence_cuts_peer_until_unfenced():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    a_key = a.get_engine_desc().key
    a_mem, b_mem = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    uid, st = write(a, a_mem, b_mem, [MiB])
    assert a.wait_all([st]) == StatusCode.SUCCESS
    assert pop_inbound(b, a_key, uid) is not None

    # b's own write toward a is still on the link when b fences a.
    _, in_flight = write(b, b_mem, a_mem, [512 * MiB])
    result = b.fence_remote_engine(a_key)
    assert result.ok and result.supported and result.peer_known, result.message
    assert result.endpoints_fenced >= 2  # a's connection into b, and b's own to a
    assert result.transfers_failed == 1
    assert b.wait_all([in_flight]) == StatusCode.ERR_RDMA_OP
    assert "fenced" in in_flight.Message()

    # Nothing a sends lands, and b cannot reach a either.
    uid, st = write(a, a_mem, b_mem, [64 * MiB])
    assert a.wait_all([st]) == StatusCode.ERR_RDMA_OP
    assert pop_inbound(b, a_key, uid, timeout_s=0.05) is None
    # A retry reconnects and is refused, with an error status rather than for good.
    uid, st = write(a, a_mem, b_mem, [MiB])
    assert a.wait_all([st]) == StatusCode.ERR_RDMA_OP
    assert "fenced" in st.Message()
    _, st = write(b, b_mem, a_mem, [MiB])
    assert st.Code() == StatusCode.ERR_RDMA_OP
    with pytest.raises(RuntimeError, match="fenced"):
        b.create_session(b_mem, a_mem)

    assert b.unfence_remote_engine(a_key)
    assert not b.unfence_remote_engine(a_key)
    _, st = write(b, b_mem, a_mem, [MiB])
    assert b.wait_all([st]) == StatusCode.SUCCESS, st.Message()
    # The fenced producer gets back in too.
    uid, st = write(a, a_mem, b_mem, [MiB])
    assert a.wait_all([st]) == StatusCode.SUCCESS, st.Message()
    assert pop_inbound(b, a_key, uid) is not None


# A transfer of this many bytes stays on the simulated 45 GB/s link for about 95 ms.
LONG = 4 << 30


def test_fence_fails_queued_transfers_at_once():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    a_mem, b_mem = gpu_mem(a, 2 * LONG), gpu_mem(b, 2 * LONG)
    _, st = write(b, b_mem, a_mem, [LONG])
    result = b.fence_remote_engine(a.get_engine_desc().key)
    assert result.transfers_failed == 1
    # Failed when the fence returns, as RdmaBackend's FailAll does, not at its deadline.
    assert st.Failed() and "fenced" in st.Message()


def test_fence_reaches_a_peer_deregistered_with_transfers_in_flight():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    a_mem, b_mem = gpu_mem(a, 2 * LONG), gpu_mem(b, 2 * LONG)
    _, st = write(a, a_mem, b_mem, [LONG])
    # The transfer keeps the old registration's connection; registering again makes a new one.
    b_desc = b.get_engine_desc()
    a.deregister_remote_engine(b_desc)
    a.register_remote_engine(b_desc)
    result = a.fence_remote_engine(b_desc.key)
    assert result.transfers_failed == 1 and result.endpoints_fenced >= 1
    assert st.Failed() and "fenced" in st.Message()


def test_producer_fenced_mid_session_is_not_taken_for_dead():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    a_key = a.get_engine_desc().key
    a_mem, b_mem, b_new = (
        gpu_mem(a, 64 * MiB),
        gpu_mem(b, 64 * MiB),
        gpu_mem(b, 64 * MiB),
    )
    _, st = write(a, a_mem, b_mem, [MiB])
    assert a.wait_all([st]) == StatusCode.SUCCESS, st.Message()
    assert b.fence_remote_engine(a_key).ok
    # a's first contact after the fence asks about memory it has not used yet, over the
    # connection b cut: refused, but b is not dead.
    _, st = write(a, a_mem, b_new, [MiB])
    assert a.wait_all([st]) == StatusCode.ERR_RDMA_OP
    assert "fenced" in st.Message()
    assert b.unfence_remote_engine(a_key)
    _, st = write(a, a_mem, b_new, [MiB])
    assert a.wait_all([st]) == StatusCode.SUCCESS, st.Message()


def test_transfer_on_a_cut_connection_fails_after_a_reconnect():
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    a_key = a.get_engine_desc().key
    a_mem, b_mem, b_new = (
        gpu_mem(a, 2 * LONG),
        gpu_mem(b, 2 * LONG),
        gpu_mem(b, 64 * MiB),
    )
    _, long_st = write(a, a_mem, b_mem, [LONG])
    # b cuts a's connection and lets it back in at once; a's next transfer, to memory it has
    # not used yet, opens a new connection while the long one is still on the link.
    assert b.fence_remote_engine(a_key).ok
    assert b.unfence_remote_engine(a_key)
    _, st = write(a, a_mem, b_new, [MiB])
    assert a.wait_all([st]) == StatusCode.SUCCESS, st.Message()
    # The long transfer went out on the cut connection: lost with it, not completed over the
    # new one.
    assert a.wait_all([long_st]) == StatusCode.ERR_RDMA_OP
    assert "connection" in long_st.Message()


def test_fence_of_a_key_never_seen_is_not_ok():
    # A key the engine has no connection with and no registration for is most likely a
    # wrong one; a registered peer with no connection has nothing to cut and is ok.
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    unknown = b.fence_remote_engine("nobody")
    assert unknown.supported and not unknown.peer_known and not unknown.ok
    known = b.fence_remote_engine(a.get_engine_desc().key)
    assert known.peer_known and known.ok, known.message


def test_fence_unsupported_without_a_network_backend():
    # XGMI has no connection a fence could cut, so it must never report the peer as cut off.
    a = make_engine("pf", backend=BackendType.XGMI)
    result = a.fence_remote_engine("anyone")
    assert not result.supported and not result.ok


def test_xgmi_fence_assumes_a_peer_it_cannot_place_is_on_this_node(sim_env):
    sim_env.setenv("MORI_NODE_ID", "nodeA")
    a = make_engine("pf", backend=BackendType.XGMI)
    sim_env.setenv("MORI_NODE_ID", "nodeB")
    remote = make_engine("dc", backend=BackendType.XGMI)
    a.register_remote_engine(remote.get_engine_desc())
    # Nothing exported yet: no peer can write into this engine over XGMI.
    assert not a.fence_remote_engine("anyone").supported
    gpu_mem(a, MiB)
    # A peer known to be on another node has no path; any other peer may hold a mapping.
    assert not a.fence_remote_engine(remote.get_engine_desc().key).supported
    unknown = a.fence_remote_engine("anyone")
    assert unknown.supported and unknown.endpoints_failed == 1 and not unknown.ok


def test_xgmi_fence_ignores_host_memory(sim_env):
    # XGMI carries GPU memory only, so host buffers give no peer a path to cut.
    a = make_engine("pf", backend=BackendType.XGMI)
    a.register_memory(FAKE_PTR, MiB, -1, MemoryLocationType.CPU)
    assert not a.fence_remote_engine("anyone").supported


def test_xgmi_fence_remembers_a_peer_once_seen_on_this_node(sim_env):
    sim_env.setenv("MORI_NODE_ID", "nodeA")
    a = make_engine("pf", backend=BackendType.XGMI)
    gpu_mem(a, MiB)
    key = f"moved-{_counter[0]}"
    here = IOEngine(key, IOEngineConfig(host="127.0.0.1", port=0))
    here.create_backend(BackendType.XGMI)
    a.register_remote_engine(here.get_engine_desc())
    # The key comes back from another node; the incarnation that was here may still hold
    # a mapping of a's memory.
    sim_env.setenv("MORI_NODE_ID", "nodeB")
    there = IOEngine(key, IOEngineConfig(host="127.0.0.1", port=0))
    there.create_backend(BackendType.XGMI)
    a.register_remote_engine(there.get_engine_desc())
    result = a.fence_remote_engine(key)
    assert result.supported and result.endpoints_failed == 1 and not result.ok


def use_catalog(sim_env, tmp_path, *texts):
    """Catalog files in order, with the fixture's per-value variables cleared."""
    for backend, profile in PROFILES.items():
        for k in profile:
            sim_env.delenv(f"MORI_IO_SIM_{backend}_{k}")
    paths = []
    for i, text in enumerate(texts):
        paths.append(tmp_path / f"catalog{i}.yaml")
        paths[-1].write_text(text)
    sim_env.setenv("MORI_IO_SIM_CATALOG", ",".join(map(str, paths)))


def entry(backend, hardware, bw, lat=1, seg=0, op=0, extra=""):
    key = "gpu" if backend == "xgmi" else "nic"
    return (
        f"- backend: {backend}\n  {key}: {hardware}\n  bandwidth_gbps: {bw}\n"
        f"  latency_us: {lat}\n  per_segment_ns: {seg}\n  per_op_us: {op}\n{extra}"
    )


def test_catalog_entry_sets_timing(sim_env, tmp_path):
    use_catalog(
        sim_env, tmp_path, entry("rdma", "testnic", 20, lat=50, seg=1000, op=30)
    )
    sim_env.setenv("MORI_IO_SIM_NIC", "testnic")
    assert io_sim_profile(BackendType.RDMA) == {
        "bw_gbps": 20,
        "latency_us": 50,
        "per_segment_ns": 1000,
        "per_op_us": 30,
        "post_on_host": 0,
    }
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    t0 = time.perf_counter()
    _, st = write(a, gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30), [MiB] * 64)
    rc, ms = timed_wait(a, [st], t0)
    assert rc == StatusCode.SUCCESS
    assert_close_ms(ms, model_ms(64 * MiB, 20, 50, 64, 1000, 30))


def test_post_on_host_overlaps_posting_with_the_wire(sim_env, tmp_path):
    # 16 writes of 16 MiB: 13.4 ms on the wire, 16 x 500 us = 8 ms of posting.
    n, size, bw, lat, op = 16, 16 * MiB, 20, 50, 500
    use_catalog(
        sim_env,
        tmp_path,
        entry("rdma", "testnic", bw, lat=lat, op=op, extra="  post_on_host: 1\n"),
    )
    sim_env.setenv("MORI_IO_SIM_NIC", "testnic")
    assert io_sim_profile(BackendType.RDMA)["post_on_host"] == 1
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src, dst = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    t0 = time.perf_counter()
    sts = [write(a, src, dst, [size])[1] for _ in range(n)]
    post_ms = (time.perf_counter() - t0) * 1e3
    rc, ms = timed_wait(a, sts, t0)
    assert rc == StatusCode.SUCCESS
    # The caller pays the posting; the link carries the bytes meanwhile.
    assert_close_ms(post_ms, n * op / 1e3)
    assert_close_ms(ms, model_ms(n * size, bw, lat))

    # The variable turns it off: posting holds the link again and the caller does not wait.
    sim_env.setenv("MORI_IO_SIM_RDMA_POST_ON_HOST", "0")
    assert io_sim_profile(BackendType.RDMA)["post_on_host"] == 0
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src, dst = gpu_mem(a, 1 << 30), gpu_mem(b, 1 << 30)
    t0 = time.perf_counter()
    sts = [write(a, src, dst, [size])[1] for _ in range(n)]
    post_ms = (time.perf_counter() - t0) * 1e3
    rc, ms = timed_wait(a, sts, t0)
    assert rc == StatusCode.SUCCESS
    assert post_ms < 2
    assert_close_ms(ms, model_ms(n * size, bw, lat, n, 0, n * op))


def test_post_on_host_charges_each_post_once(sim_env):
    # 100 us of posting per write, below the sleep threshold, and a wait after each one.
    sim_env.setenv("MORI_IO_SIM_RDMA_POST_ON_HOST", "1")
    sim_env.setenv("MORI_IO_SIM_RDMA_OP_US", "100")
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src, dst = gpu_mem(a, MiB), gpu_mem(b, MiB)
    assert a.wait_all([write(a, src, dst, [4096])[1]]) == StatusCode.SUCCESS
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        assert a.wait_all([write(a, src, dst, [4096])[1]]) == StatusCode.SUCCESS
    ms = (time.perf_counter() - t0) * 1e3
    # Twice as long if a wait does not count as time to post.
    assert n * 0.1 <= ms < n * 0.17, ms


def test_post_on_host_leaves_the_caller_alone(sim_env):
    sim_env.setenv("MORI_IO_SIM_RDMA_POST_ON_HOST", "1")
    sim_env.setenv("MORI_IO_SIM_RDMA_OP_US", "300000")
    a, b = make_engine("pf"), make_engine("dc")
    connect(a, b)
    src, dst = gpu_mem(a, MiB), gpu_mem(b, MiB)
    slack = ctypes.CDLL(None).prctl
    get_slack = 30  # PR_GET_TIMERSLACK
    before, started, result = slack(get_slack), threading.Event(), []

    def post():
        started.set()
        result.append(write(a, src, dst, [4096])[1])

    thread = threading.Thread(target=post)
    thread.start()
    started.wait()
    time.sleep(0.05)
    # The posting time is slept off without the engine's lock.
    t0 = time.perf_counter()
    a.create_backend(BackendType.XGMI)
    assert time.perf_counter() - t0 < 0.1
    assert not result, "the caller did not wait for its posting"
    thread.join()
    assert a.wait_all(result) == StatusCode.SUCCESS

    assert a.wait_all([write(a, src, dst, [4096])[1]]) == StatusCode.SUCCESS
    assert slack(get_slack) == before


def test_catalogs_layer_and_variables_win(sim_env, tmp_path):
    use_catalog(
        sim_env,
        tmp_path,
        entry("rdma", "testnic", 20) + entry("xgmi", "testgpu", 30),
        "# a later file replaces the rdma entry only\n" + entry("rdma", "testnic", 40),
    )
    sim_env.setenv("MORI_IO_SIM_GPU", "testgpu")
    sim_env.setenv("MORI_IO_SIM_NIC", "testnic")
    assert io_sim_profile(BackendType.RDMA)["bw_gbps"] == 40
    assert io_sim_profile(BackendType.XGMI)["bw_gbps"] == 30
    assert io_sim_profile(BackendType.TCP)["bw_gbps"] == 10  # no tcp entry: the default
    sim_env.setenv("MORI_IO_SIM_RDMA_LATENCY_US", "7")
    assert io_sim_profile(BackendType.RDMA)["latency_us"] == 7
    assert io_sim_profile(BackendType.RDMA)["bw_gbps"] == 40


@pytest.mark.parametrize(
    "text, error",
    [
        ("- backend: rdma\n  nic: n\n  bandwidth_gbps: 1\n", "missing latency_us"),
        (entry("rdma", "n", 1).replace("  nic: n\n", ""), "missing nic"),
        (
            entry("xgmi", "g", 1, extra="  nic: n\n"),
            "a xgmi entry names a gpu, not a nic",
        ),
        (entry("nvlink", "n", 1), "backend must be rdma, tcp or xgmi"),
        (entry("rdma", "n", "fast"), "bandwidth_gbps must be a number"),
        (entry("rdma", "n", 0), "bandwidth must be positive"),
        (entry("rdma", "n", 1, extra="  per_op_ns: 3\n"), "unknown field 'per_op_ns'"),
        (entry("rdma", "n", 1) + entry("rdma", "n", 2), "second rdma entry for nic n"),
    ],
)
def test_bad_catalog_is_rejected(sim_env, tmp_path, text, error):
    use_catalog(sim_env, tmp_path, text)
    with pytest.raises(RuntimeError, match=error):
        make_engine("pf")


SHIPPED_CATALOG = os.path.join(os.path.dirname(mori.io.__file__), "sim_catalog.yaml")


def test_unknown_hardware_lists_the_catalog(sim_env):
    sim_env.setenv("MORI_IO_SIM_CATALOG", SHIPPED_CATALOG)
    sim_env.setenv("MORI_IO_SIM_NIC", "nosuchnic")
    with pytest.raises(
        RuntimeError,
        match="MORI_IO_SIM_NIC=nosuchnic is not in MORI_IO_SIM_CATALOG, "
        "which has .*pollara400",
    ):
        make_engine("pf")


def test_hardware_needs_a_catalog(sim_env):
    sim_env.setenv("MORI_IO_SIM_NIC", "pollara400")
    with pytest.raises(
        RuntimeError,
        match="MORI_IO_SIM_NIC=pollara400 is not in MORI_IO_SIM_CATALOG, which has none",
    ):
        make_engine("pf")


def test_shipped_catalog(sim_env, tmp_path):
    use_catalog(sim_env, tmp_path)
    sim_env.setenv("MORI_IO_SIM_CATALOG", SHIPPED_CATALOG)
    sim_env.setenv("MORI_IO_SIM_GPU", "mi355x")
    sim_env.setenv("MORI_IO_SIM_NIC", "pollara400")
    assert io_sim_profile(BackendType.XGMI)["bw_gbps"] == 61.4
    assert io_sim_profile(BackendType.RDMA)["bw_gbps"] == 47.4


# SimMsgType in src/io/sim/backend_impl.cpp; a frame is the type, a big-endian length, msgpack.
SIM_ASK_MEMORY, SIM_ASK_MEMORY_REPLY = 1, 2
# MORI_IO_CP_TIMEOUT_MS's default: a control-plane read gives up after it.
CP_TIMEOUT_S = 5.0


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return buf


def test_create_session_lets_other_threads_run():
    # The peer's control plane is a Python thread here: the session is only made if
    # create_session lets it run while waiting for the reply.
    a, b = make_engine("gil_a"), make_engine("gil_b")
    b_desc = b.get_engine_desc()
    remote = gpu_mem(b, MiB)
    b.remove_backend(BackendType.RDMA)
    listener = socket.create_server((b_desc.host, b_desc.port))
    listener.settimeout(2 * CP_TIMEOUT_S)
    a.register_remote_engine(b_desc)
    served = threading.Event()

    def serve():
        conn, _ = listener.accept()
        with conn:
            _, n = struct.unpack("!BI", recv_exact(conn, 5))
            recv_exact(conn, n)
            # SimAskMemoryReply{id, found, size}
            body = (
                b"\x93\xce"
                + struct.pack("!I", remote.id)
                + b"\xc3\xcf"
                + struct.pack("!Q", remote.size)
            )
            conn.sendall(struct.pack("!BI", SIM_ASK_MEMORY_REPLY, len(body)) + body)
            served.set()

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    try:
        sess = a.create_session(gpu_mem(a, MiB), remote)
    finally:
        server.join(timeout=CP_TIMEOUT_S)
        listener.close()
    assert served.is_set()
    assert sess is not None and sess.alive()


# Engine calls that wait for another thread's backend change.
WAITING_CALLS = {
    "get_engine_desc": lambda a, c: a.get_engine_desc(),
    "create_backend": lambda a, c: a.create_backend(BackendType.XGMI),
    "remove_backend": lambda a, c: a.remove_backend(BackendType.XGMI),
    "register_memory": lambda a, c: gpu_mem(a, MiB),
    "deregister_memory": lambda a, c: a.deregister_memory(c["local"]),
    "create_session": lambda a, c: a.create_session(c["local"], c["remote"]),
    "register_remote_engine": lambda a, c: a.register_remote_engine(c["peer"]),
    "fence_remote_engine": lambda a, c: a.fence_remote_engine(c["peer"].key),
    "load_module": lambda a, c: a._engine.LoadScatterGatherModule("/nonexistent"),
    # These read the backends, so they must not run while one is destroyed.
    "write": lambda a, c: a.write(c["local"], 0, c["remote"], 0, MiB, 0),
    "batch_read_strided": lambda a, c: a.batch_read_strided(
        [c["local"]],
        [[0]],
        [c["remote"]],
        [[0]],
        [[4096]],
        [[2]],
        [[8192]],
        [[8192]],
        [0],
    ),
    "pop_peer_failure": lambda a, c: a.pop_peer_failure(),
    "pop_inbound_transfer_status": lambda a, c: a.pop_inbound_transfer_status(
        c["peer"].key, 0
    ),
}


HANG_UP_AFTER_S = 0.2


def _call_during_backend_removal(call):
    # A peer stalled mid-frame holds a's control-plane thread, and with it the removal of
    # a's RDMA backend that joins that thread, until a Python thread hangs up.
    a, b = make_engine("gil_a"), make_engine("gil_b")
    peer = b.get_engine_desc()
    a.register_remote_engine(peer)
    ctx = {"peer": peer, "local": gpu_mem(a, MiB), "remote": gpu_mem(b, MiB)}
    stalled = socket.create_connection(("127.0.0.1", a.get_engine_desc().port))
    stalled.sendall(struct.pack("!BI", SIM_ASK_MEMORY, 16))
    time.sleep(0.2)
    removed, errors, hung_up = [], [], []

    def remove():
        try:
            a.remove_backend(BackendType.RDMA)
            removed.append(time.perf_counter())
        except Exception as e:
            errors.append(e)

    def hang_up():
        time.sleep(HANG_UP_AFTER_S)
        hung_up.append(time.perf_counter())
        stalled.close()

    remover = threading.Thread(target=remove)
    t_remove = time.perf_counter()
    remover.start()
    time.sleep(0.1)
    hanger = threading.Thread(target=hang_up, daemon=True)
    hanger.start()
    t0 = time.perf_counter()
    # Kept until the backend is gone: a write that ran first left its status to the sim timer.
    result = WAITING_CALLS[call](a, ctx)
    done = time.perf_counter()
    remover.join()
    hanger.join()
    del result
    if errors:
        raise errors[0]
    return t0, done, hung_up[0], removed[0] - t_remove


@pytest.mark.parametrize("call", list(WAITING_CALLS))
def test_calls_waiting_on_a_backend_change_let_other_threads_run(call):
    # `call` waits for the removal, so it returns early only if it lets the hang-up run.
    for _ in range(3):
        t0, done, hung_up, remove_s = _call_during_backend_removal(call)
        # Back well before the hang-up was due: the removal had not started, nothing waited.
        if done - t0 >= HANG_UP_AFTER_S / 2:
            break
    else:
        pytest.fail(f"{call} never waited for the backend removal")
    assert hung_up < done, "no other thread ran while the call waited"
    assert remove_s < CP_TIMEOUT_S / 2, "remove_backend held the GIL"
    assert done - t0 < CP_TIMEOUT_S / 2


def test_concurrent_registration_and_sessions():
    a, b = make_engine("gil_a"), make_engine("gil_b")
    connect(a, b)
    remote = gpu_mem(b, MiB)
    errors = []

    def work():
        try:
            for _ in range(50):
                local = gpu_mem(a, MiB)
                assert a.create_session(local, remote) is not None
                a.deregister_memory(local)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


if __name__ == "__main__" and "--target" in sys.argv:
    os.environ["MORI_IO_SIM_ENABLE"] = "1"
    t = make_engine("target")
    m = gpu_mem(t, 64 * MiB)
    print(t.get_engine_desc().pack().hex(), flush=True)
    print(m.pack().hex(), flush=True)
    time.sleep(600)
