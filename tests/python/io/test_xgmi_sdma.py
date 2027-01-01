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
"""XGMI transfers on the SDMA engines (XgmiBackendConfig.sdma_copy)."""

import ctypes
import functools
import os
import re
import subprocess
import sys
import threading
import time
import traceback

import pytest
import torch
import torch.multiprocessing as mp

from mori.io import (
    BackendType,
    EngineDesc,
    IOEngine,
    IOEngineConfig,
    MemoryDesc,
    MemoryLocationType,
    StatusCode,
    XgmiBackendConfig,
    XgmiSdmaCopy,
)

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")

GUARD = 4096
# Under and over the size up to which hipMemcpy copies with a kernel, and odd sizes.
SIZES = [1, 7, 4096, 65537, (1 << 20) - 3, (8 << 20) + 5, 20 << 20]


def make_engine(key, mode=XgmiSdmaCopy.REQUIRE, relay=False):
    engine = IOEngine(key=key, config=IOEngineConfig(host="", port=0))
    engine.create_backend(
        BackendType.XGMI, XgmiBackendConfig(sdma_copy=mode, sdma_relay=relay)
    )
    return engine


needs_relay = pytest.mark.skipif(
    torch.cuda.device_count() < 3, reason="requires 3 GPUs"
)

# What runs in processes of its own, for their logs and environments: one process for each
# environment, since starting one takes most of the time. "small" needs a fresh one.
RELAYED = ("small", "skewed_write", "skewed_read")
CASES = {
    "": (
        *(RELAYED if torch.cuda.device_count() > 2 else ()),
        *("batches_write", "batches_read"),
        *("strided_OFF", "strided_PREFER", "strided_REQUIRE"),
        "vmm",  # last: a copy to memory the GPU does not map ends the process
    ),
    "HSA_SDMA_LINEAR_B2B=0": ("batches_write", "batches_read"),
    "HSA_ENABLE_PEER_SDMA=0": ("told_PREFER", "told_REQUIRE", "strided_PREFER"),
    "HSA_REV_COPY_DIR=1": ("told_PREFER", "told_REQUIRE"),
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True": ("expandable",),
}


@functools.lru_cache(maxsize=None)
def _outputs(env):
    added = dict([env.split("=", 1)]) if env else {}
    try:
        out = subprocess.run(
            [sys.executable, os.path.abspath(__file__), *CASES[env]],
            env={**os.environ, "MORI_IO_LOG_LEVEL": "trace", **added},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        ).stdout
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + b"\ntimed out"
    parts = re.split(r"^CASE (\w+)\n", out.decode(errors="replace"), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def output_of(case, env=""):
    out = _outputs(env).get(case, "did not run: an earlier case ended the process")
    assert "RESULT " in out, out[-4000:]
    return out


def make_pair(key, mode=XgmiSdmaCopy.REQUIRE):
    a, b = make_engine(f"{key}_a", mode), make_engine(f"{key}_b", mode)
    a.register_remote_engine(b.get_engine_desc())
    b.register_remote_engine(a.get_engine_desc())
    return a, b


def wait_ok(status):
    status.Wait()
    assert status.Succeeded(), status.Message()


@pytest.mark.parametrize("op", ("write", "read"))
@pytest.mark.parametrize("path", ("session", "engine"))
def test_segments_land_and_gaps_stay(op, path):
    a, b = make_pair(f"sdma_{op}_{path}")
    offsets, at = [], GUARD
    for size in SIZES:
        offsets.append(at)
        at += size + GUARD
    src = torch.randint(1, 256, (at,), dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros(at, dtype=torch.uint8, device="cuda:1")
    local, remote = (src, dst) if op == "write" else (dst, src)
    for dev in (0, 1):
        torch.cuda.synchronize(dev)
    local_mem, remote_mem = a.register_torch_tensor(local), b.register_torch_tensor(
        remote
    )
    uid = a.allocate_transfer_uid()
    if path == "session":
        session = a.create_session(local_mem, remote_mem)
        status = getattr(session, f"batch_{op}")(offsets, offsets, SIZES, uid)
    else:
        status = getattr(a, f"batch_{op}")(
            [local_mem], [offsets], [remote_mem], [offsets], [SIZES], [uid]
        )[0]
    wait_ok(status)
    want = torch.zeros(at, dtype=torch.uint8)
    for offset, size in zip(offsets, SIZES):
        want[offset : offset + size] = src[offset : offset + size].cpu()
    assert torch.equal(dst.cpu(), want)


def run_batches(op):
    """Segments of 16 to 64 KiB, which go to ROCr many at a time, among others."""
    a, b = make_pair(f"sdma_batch_{op}")
    sizes = [16 << 10, (64 << 10) + 1, 20001, 64 << 10, (16 << 10) - 1, 40 << 10] * 1500
    offsets, at = [], GUARD
    for size in sizes:
        offsets.append(at)
        at += size + 64
    data = torch.randint(1, 256, (at,), dtype=torch.uint8)
    src, dst = data.to("cuda:0"), torch.zeros(at, dtype=torch.uint8, device="cuda:1")
    local, remote = (src, dst) if op == "write" else (dst, src)
    mems = a.register_torch_tensor(local), b.register_torch_tensor(remote)
    for dev in (0, 1):
        torch.cuda.synchronize(dev)
    session = a.create_session(*mems)
    uid = a.allocate_transfer_uid()
    wait_ok(getattr(session, f"batch_{op}")(offsets, offsets, sizes, uid))
    want = torch.zeros(at, dtype=torch.uint8)
    for offset, size in zip(offsets, sizes):
        want[offset : offset + size] = data[offset : offset + size]
    assert torch.equal(dst.cpu(), want)


def rocr_copies_in_batches():
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps if "libhsa-runtime64" in line)
    return hasattr(ctypes.CDLL(path), "hsa_amd_memory_async_batch_copy")


@pytest.mark.parametrize("op", ("write", "read"))
@pytest.mark.parametrize(
    "env", ("", "HSA_SDMA_LINEAR_B2B=0"), ids=("batches", "single")
)
def test_small_segments(op, env):
    out = output_of(f"batches_{op}", env)
    if rocr_copies_in_batches():
        assert ("submissions of the SDMA batch copy" in out) == (env == "")


def run_strided(mode):
    """Blocks of rows, one entry contiguous, with the bytes between the rows checked."""
    a, b = make_pair("sdma_strided", getattr(XgmiSdmaCopy, mode))
    # size, rows, local pitch, remote pitch
    entries = [
        (4096, 50, 9000, 8192),
        (20000, 40, 20000, 30000),
        (150001, 7, 200000, 150001),
        (65536, 3, 65536, 65536),
        (777, 1, 0, 0),
    ]
    local, remote, ends = [], [], [GUARD, GUARD]
    for size, rows, *pitches in entries:
        local.append(ends[0])
        remote.append(ends[1])
        ends = [e + rows * max(p, size) + 64 for e, p in zip(ends, pitches)]
    data = torch.randint(1, 256, (ends[1],), dtype=torch.uint8)
    src = data.to("cuda:1")
    dst = torch.zeros(ends[0], dtype=torch.uint8, device="cuda:0")
    want = torch.zeros(ends[0], dtype=torch.uint8)
    for (size, rows, lp, rp), lo, ro in zip(entries, local, remote):
        for r in range(rows):
            want[lo + r * lp :][:size] = data[ro + r * rp :][:size]
    for dev in (0, 1):
        torch.cuda.synchronize(dev)
    mems = a.register_torch_tensor(dst), b.register_torch_tensor(src)
    sizes, rows, lps, rps = map(list, zip(*entries))
    # Without the contiguous entries too: nothing but blocks of rows.
    for n in (3, len(entries)):
        columns = [c[:n] for c in (local, remote, sizes, rows, lps, rps)]
        lo, ro, sz, rw, lp, rp = columns
        uid = [a.allocate_transfer_uid()]
        wait_ok(
            a.batch_read_strided(
                [mems[0]], [lo], [mems[1]], [ro], [sz], [rw], [lp], [rp], uid
            )[0]
        )
        torch.cuda.synchronize(0)
        end = local[n] if n < len(entries) else ends[0]
        assert torch.equal(dst.cpu()[:end], want[:end])


@pytest.mark.parametrize("mode", ("OFF", "PREFER", "REQUIRE"))
def test_strided_reads(mode):
    out = output_of(f"strided_{mode}")
    assert out.count("issued on SDMA") == (0 if mode == "OFF" else 2)


def test_strided_reads_fall_back_to_2d_copies():
    out = output_of("strided_PREFER", "HSA_ENABLE_PEER_SDMA=0")
    assert "issued on SDMA" not in out


def test_many_source_tensors_to_every_peer():
    """The shape of an expert migration: one call, separate source tensors, one buffer per peer."""
    peers = range(1, torch.cuda.device_count())
    a = make_engine("sdma_fan_a")
    row, sources, targets = 3 << 20, [], []
    args = [[], [], [], [], [], []]
    for peer in peers:
        b = make_engine(f"sdma_fan_{peer}")
        a.register_remote_engine(b.get_engine_desc())
        dst = torch.zeros(4 * row, dtype=torch.uint8, device=f"cuda:{peer}")
        targets.append((b, dst, b.register_torch_tensor(dst)))
    for t in range(4):
        src = torch.randint(
            0, 256, (len(targets) * row,), dtype=torch.uint8, device="cuda:0"
        )
        sources.append((src, a.register_torch_tensor(src)))
    for dev in range(torch.cuda.device_count()):
        torch.cuda.synchronize(dev)
    for i, (_, _, dst_mem) in enumerate(targets):
        for t, (_, src_mem) in enumerate(sources):
            values = (src_mem, [i * row], dst_mem, [t * row], [row])
            for column, value in zip(args, (*values, a.allocate_transfer_uid())):
                column.append(value)
    for status in a.batch_write(*args):
        wait_ok(status)
    for i, (_, dst, _) in enumerate(targets):
        want = torch.cat([src[i * row : (i + 1) * row].cpu() for src, _ in sources])
        assert torch.equal(dst.cpu(), want), f"peer {i + 1}"


def run_skewed(op, may_refuse=False, sizes=((5 << 20) + 4099, 300 << 10)):
    """One call between GPU 0 and every other GPU, most bytes with GPU 1."""
    a = make_engine("skewed_a", relay=True)
    rows = [12, 2, 4, 3, 5, 4, 6][: torch.cuda.device_count() - 1]
    checks, args = [], [[], [], [], [], [], []]
    for peer, count in enumerate(rows, start=1):
        b = make_engine(f"skewed_{peer}", relay=True)
        a.register_remote_engine(b.get_engine_desc())
        for size in sizes:
            data = torch.randint(0, 256, (count, size), dtype=torch.uint8)
            here, there = (
                (data.to("cuda:0"), torch.zeros_like(data, device=f"cuda:{peer}"))
                if op == "write"
                else (torch.zeros_like(data, device="cuda:0"), data.to(f"cuda:{peer}"))
            )
            local, remote = a.register_torch_tensor(here), b.register_torch_tensor(
                there
            )
            # Rows in another order on the other side, so that they stay separate segments.
            mine = [i * size for i in range(count)]
            theirs = [(count - 1 - i) * size for i in range(count)]
            values = (local, mine, remote, theirs, [size] * count)
            for column, value in zip(args, (*values, a.allocate_transfer_uid())):
                column.append(value)
            keep = (here, there, b)
            checks.append((data, there if op == "write" else here, keep))
    for dev in range(torch.cuda.device_count()):
        torch.cuda.synchronize(dev)
    for status, (data, dst, _) in zip(getattr(a, f"batch_{op}")(*args), checks):
        status.Wait()
        if may_refuse and "does not map both ends" in status.Message():
            continue
        assert status.Succeeded(), status.Message()
        assert torch.equal(dst.cpu(), data.flip(0))


@needs_relay
@pytest.mark.parametrize("op", ("write", "read"))
def test_relays_take_load_off_the_busiest_link(op):
    out = output_of(f"skewed_{op}")
    relayed = [int(n) for n in re.findall(r"issued on SDMA, .*relayed=(\d+)", out)]
    assert relayed[0] > 0, "nothing of the most loaded transfer went through a relay"


@needs_relay
def test_small_batches_open_no_relay():
    """A relay takes a hardware queue, which others may need."""
    out = output_of("small")
    assert out.count("New SDMA route") == torch.cuda.device_count() - 1, out[-4000:]


@needs_relay
def test_memory_a_gpu_does_not_map_is_not_copied_by_it():
    """Other GPUs may map none or a part of the memory of expandable segments. A GPU that copied
    the rest would fault, which hangs the copy or ends the process."""
    output_of("expandable", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class _Allocation(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle_type", ctypes.c_int),
        ("location", _Location),
        ("reserved", ctypes.c_ubyte * 64),
    ]


def run_vmm():
    """Memory of GPU 1 in three VMM mappings, of which GPU 0 maps the last one only later. The
    range starts in the middle of the first and ends early in the last."""
    from mori.jit.hip_driver import _get_hip_lib

    hip, chunk, on_gpu = _get_hip_lib(), 2 << 20, 1  # hipMemLocationTypeDevice

    def call(name, *args):
        err = getattr(hip, name)(*args)
        assert err == 0, f"{name}: {err}"

    def map_on(gpu, at, size):
        access = _Access(_Location(on_gpu, gpu), 3)  # read and write
        args = ctypes.c_void_p(at), ctypes.c_size_t(size), ctypes.byref(access)
        call("hipMemSetAccess", *args, ctypes.c_size_t(1))

    size, zero = ctypes.c_size_t(chunk), ctypes.c_size_t(0)
    base = ctypes.c_void_p()
    args = ctypes.c_size_t(3 * chunk), zero, None, ctypes.c_ulonglong(0)
    call("hipMemAddressReserve", ctypes.byref(base), *args)
    prop = _Allocation(1, 0, _Location(on_gpu, 1))  # hipMemAllocationTypePinned
    for i in range(3):
        handle, at = ctypes.c_void_p(), base.value + i * chunk
        args = ctypes.byref(prop), ctypes.c_ulonglong(0)
        with torch.cuda.device(1):  # hipMemCreate allocates on the current one
            call("hipMemCreate", ctypes.byref(handle), size, *args)
        args = ctypes.c_void_p(at), size, zero, handle, ctypes.c_ulonglong(0)
        call("hipMemMap", *args)
        map_on(1, at, chunk)
        if i < 2:
            map_on(0, at, chunk)

    a, b = make_pair("sdma_vmm")
    start, nbytes = base.value + chunk // 2, 2 * chunk - chunk // 4
    src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8).to("cuda:0")
    torch.cuda.synchronize(0)
    local = a.register_torch_tensor(src)

    def write():
        remote = b.register_memory(start, nbytes, 1, MemoryLocationType.GPU)
        status = a.write(local, 0, remote, 0, nbytes, a.allocate_transfer_uid())
        status.Wait()
        return status

    status = write()
    assert status.Failed() and "does not map both ends" in status.Message()
    if tuple(map(int, torch.version.hip.split(".")[:2])) < (7, 1):
        return  # ROCr does not say who maps VMM memory
    map_on(0, base.value + 2 * chunk, chunk)
    wait_ok(write())
    assert torch.equal(_view(start, nbytes, 1).cpu(), src.cpu())


def test_every_mapping_of_a_range_counts():
    output_of("vmm")


def _slot_owner(conn, slot_bytes, rounds):
    """Child: two receive slots in uncached memory of its own, checked after every write."""
    try:
        torch.cuda.set_device(1)
        torch.zeros(1, device="cuda:1")
        from mori.jit.hip_driver import _get_hip_lib

        ptr = ctypes.c_void_p()
        uncached = 0x3  # hipDeviceMallocUncached
        err = _get_hip_lib().hipExtMallocWithFlags(
            ctypes.byref(ptr), ctypes.c_size_t(2 * slot_bytes), uncached
        )
        assert err == 0, err
        engine = make_engine("sdma_slots_target")
        mem = engine.register_memory(
            ptr.value, 2 * slot_bytes, 1, MemoryLocationType.GPU
        )
        out = torch.empty(slot_bytes, dtype=torch.uint8, device="cuda:1")
        conn.send((engine.get_engine_desc().pack(), mem.pack()))
        bad = 0
        for i in range(rounds):
            want = conn.recv()
            # A kernel reads the slot, as the commit of a migrated layer does.
            src = _view(ptr.value + (i % 2) * slot_bytes, slot_bytes, 1)
            out.copy_(src)
            bad += int((out != want).sum())
            conn.send("read")
        conn.send(bad)
        conn.recv()
    except Exception as e:  # the parent fails on what it receives
        conn.send(repr(e))


def _view(ptr, nbytes, device):
    storage = torch._C._construct_storage_from_data_pointer(
        ptr, torch.device("cuda", device), nbytes
    )
    return torch.empty(0, dtype=torch.uint8, device=f"cuda:{device}").set_(storage)


def test_two_slots_reused_across_processes():
    slot_bytes, rounds = 48 << 20, 24
    ctx = mp.get_context("spawn")
    conn, child_conn = ctx.Pipe()
    child = ctx.Process(target=_slot_owner, args=(child_conn, slot_bytes, rounds))
    child.start()
    child_conn.close()
    try:
        assert conn.poll(120), "the target process did not come up"
        got = conn.recv()
        assert isinstance(got, tuple), got
        engine = make_engine("sdma_slots_initiator")
        engine.register_remote_engine(EngineDesc.unpack(got[0]))
        remote = MemoryDesc.unpack(got[1])
        src = torch.empty(slot_bytes, dtype=torch.uint8, device="cuda:0")
        mem = engine.register_torch_tensor(src)
        for i in range(rounds):
            src.fill_(i * 7 % 251 + 1)
            torch.cuda.synchronize(0)
            uid = engine.allocate_transfer_uid()
            wait_ok(engine.write(mem, 0, remote, (i % 2) * slot_bytes, slot_bytes, uid))
            conn.send(i * 7 % 251 + 1)
            assert conn.poll(60), "the target process did not answer"
            answer = conn.recv()
            assert answer == "read", answer
        assert conn.poll(60)
        assert conn.recv() == 0, "stale or wrong bytes in a reused slot"
        conn.send("done")
    finally:
        child.join(30)
        if child.is_alive():
            child.kill()


def _buffer_owner(conn, nbytes):
    try:
        engine = make_engine("sdma_dereg_target")
        buf = torch.zeros(nbytes, dtype=torch.uint8, device="cuda:1")
        torch.cuda.synchronize(1)
        mem = engine.register_torch_tensor(buf)
        conn.send((engine.get_engine_desc().pack(), mem.pack()))
        while conn.recv() == "check":
            conn.send(bool((buf == 9).all()))
            buf.zero_()
            torch.cuda.synchronize(1)
            conn.send("cleared")
    except Exception as e:
        conn.send(repr(e))


@pytest.fixture(scope="module")
def buffer_owner():
    nbytes = 1 << 30
    ctx = mp.get_context("spawn")
    conn, child_conn = ctx.Pipe()
    child = ctx.Process(target=_buffer_owner, args=(child_conn, nbytes))
    child.start()
    child_conn.close()
    try:
        assert conn.poll(120), "the target process did not come up"
        got = conn.recv()
        assert isinstance(got, tuple), got
        yield conn, EngineDesc.unpack(got[0]), MemoryDesc.unpack(got[1]), nbytes
        conn.send("done")
    finally:
        child.join(30)
        if child.is_alive():
            child.kill()


@pytest.mark.parametrize("relay", (False, True), ids=("direct", "relays"))
@pytest.mark.parametrize("keep_status", (True, False), ids=("kept", "dropped"))
def test_deregistering_the_peer_waits_for_copies_in_flight(
    buffer_owner, keep_status, relay
):
    """Closing the peer's mapping under a running copy would fault the GPU and end the process."""
    conn, desc, remote, nbytes = buffer_owner
    engine = make_engine(f"sdma_dereg_{keep_status}_{relay}", relay=relay)
    engine.register_remote_engine(desc)
    src = torch.full((nbytes,), 9, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(0)
    mem = engine.register_torch_tensor(src)
    uid = engine.allocate_transfer_uid()
    (status,) = engine.batch_write([mem], [[0]], [remote], [[0]], [[nbytes]], [uid])
    assert status.InProgress(), "too small to be in flight here"
    if not keep_status:
        del status
    engine.deregister_remote_engine(desc)
    if keep_status:
        wait_ok(status)
    conn.send("check")
    assert conn.poll(60)
    assert conn.recv() is True, "the write did not finish"
    assert conn.poll(60)
    assert conn.recv() == "cleared"


@pytest.mark.parametrize("relay", (False, True), ids=("direct", "relays"))
def test_closing_an_engine_waits_for_copies_within_it(relay):
    engine = make_engine("sdma_own", relay=relay)
    src = torch.full((1 << 30,), 9, dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros_like(src, device="cuda:1")
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    mems = engine.register_torch_tensor(src), engine.register_torch_tensor(dst)
    uid = engine.allocate_transfer_uid()
    (status,) = engine.batch_write(
        [mems[0]], [[0]], [mems[1]], [[0]], [[src.numel()]], [uid]
    )
    assert status.InProgress(), "too small to be in flight here"
    del status, engine
    landed = bool((dst == 9).all())  # not in the assert: pytest would print the tensors
    assert landed, "the engine went away before its copy finished"


@needs_relay
def test_batches_race_a_deregistration():
    a, b = make_engine("sdma_race_a", relay=True), make_engine(
        "sdma_race_b", relay=True
    )
    desc, size = b.get_engine_desc(), 4 << 20
    src = torch.ones(size, dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros(size, dtype=torch.uint8, device="cuda:1")
    mems = a.register_torch_tensor(src), b.register_torch_tensor(dst)
    a.register_remote_engine(desc)
    stop, wrong, done = threading.Event(), [], []

    def write():
        while not stop.is_set():
            uid = a.allocate_transfer_uid()
            (status,) = a.batch_write(
                [mems[0]], [[0]], [mems[1]], [[0]], [[size]], [uid]
            )
            status.Wait()
            if status.Succeeded():
                done.append(uid)
            elif status.Code() not in (
                StatusCode.ERR_BAD_STATE,
                StatusCode.ERR_NOT_FOUND,
            ):
                wrong.append(status.Message())

    writers = [threading.Thread(target=write) for _ in range(4)]
    for writer in writers:
        writer.start()
    for _ in range(300):
        a.deregister_remote_engine(desc)
        a.register_remote_engine(desc)
        time.sleep(0.001)
    stop.set()
    for writer in writers:
        writer.join(60)
        assert not writer.is_alive()
    assert done and not wrong, wrong[:3]


@pytest.mark.parametrize("mode", ("PREFER", "REQUIRE"))
def test_one_gpu_has_no_link_to_use(mode):
    engine = make_engine(f"sdma_same_{mode}", getattr(XgmiSdmaCopy, mode))
    src = torch.randint(0, 256, (8192,), dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros_like(src)
    torch.cuda.synchronize(0)
    mems = engine.register_torch_tensor(src), engine.register_torch_tensor(dst)
    uid = engine.allocate_transfer_uid()
    status = engine.write(mems[0], 0, mems[1], 0, 8192, uid)
    status.Wait()
    if mode == "REQUIRE":
        assert status.Failed()
        assert "SDMA copy not started" in status.Message()
    else:
        assert status.Succeeded(), status.Message()
        assert torch.equal(src.cpu(), dst.cpu())


def run_told_another_way(mode):
    a, b = make_pair("sdma_env", getattr(XgmiSdmaCopy, mode))
    src = torch.randint(0, 256, (2 << 20,), dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros_like(src, device="cuda:1")
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    mems = a.register_torch_tensor(src), b.register_torch_tensor(dst)
    status = a.write(mems[0], 0, mems[1], 0, src.numel(), a.allocate_transfer_uid())
    status.Wait()
    if status.Failed():
        print("RESULT failed:", status.Message())
    else:
        print("RESULT equal:", torch.equal(src.cpu(), dst.cpu()))


@pytest.mark.parametrize("mode", ("PREFER", "REQUIRE"))
@pytest.mark.parametrize("env", ("HSA_ENABLE_PEER_SDMA=0", "HSA_REV_COPY_DIR=1"))
def test_rocr_told_to_copy_another_way(env, mode):
    """ROCr would then copy with a kernel, or on the other GPU, without saying so. Trying an
    engine is a copy too."""
    out = output_of(f"told_{mode}", env)
    refused = f"RESULT failed: XGMI: SDMA copy not started: {env}"
    assert (refused if mode == "REQUIRE" else "RESULT equal: True") in out, out[-4000:]
    assert "New SDMA route" not in out, "an engine was tried"


def run_case(case):
    what, _, arg = case.partition("_")
    if what == "told":
        run_told_another_way(arg)
        return
    if what == "expandable":
        run_skewed("write", may_refuse=True)
    elif what == "vmm":
        run_vmm()
    elif what == "small":
        run_skewed("write", sizes=[4 << 10])
    else:
        {"skewed": run_skewed, "batches": run_batches, "strided": run_strided}[what](
            arg
        )
    print("RESULT ok", flush=True)


if __name__ == "__main__":
    for case in sys.argv[1:]:
        print(f"CASE {case}", flush=True)
        try:
            run_case(case)
        except Exception:  # the test of this case fails on it, the others go on
            traceback.print_exc()
        sys.stdout.flush()
