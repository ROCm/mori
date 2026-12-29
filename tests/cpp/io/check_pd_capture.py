#!/usr/bin/env python3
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
"""Offline regression suite, actual MoRI host dispatch and status classes. No device work."""

import json
import os
from pathlib import Path
import subprocess
import struct
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
HEADER = struct.Struct("<2Q32s6Q")
EVENT = struct.Struct("<11Q")
CAP = 65536

PEERS = """101
PP0 writer 0 0 bus0 0
PP1 writer 0 0 bus1 0
DP0 reader 0 0 bus2 0
DP1 reader 0 1 bus3 0
DP2 reader 0 2 bus4 0
DP3 reader 0 3 bus5 0
"""


def build(work):
    rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    vendor = Path(os.environ.get("MORI_VENDOR", ROOT / "3rdparty"))
    compiler = os.environ.get("CXX", str(rocm / "llvm/bin/clang++"))
    common = [
        compiler,
        "-std=c++17",
        "-O1",
        "-pthread",
        "-ffunction-sections",
        "-fdata-sections",
        "-D__HIP_PLATFORM_AMD__",
        "-Iinclude",
        "-I.",
        "-I" + str(rocm / "include"),
        "-I" + str(vendor / "msgpack-c/include"),
        "-I" + str(vendor / "spdlog/include"),
    ]
    if "clang" in compiler:
        common.extend(["-Wno-invalid-constexpr", "-Wno-deprecated-literal-operator"])

    def compile(*args):
        subprocess.run([*common, *args], check=True, cwd=ROOT)

    # Compile the FABRIC backend without loading it or initializing a GPU.
    compile("-c", "src/io/fabric/backend_impl.cpp", "-o", work / "backend.o")
    compile("-c", "src/io/engine.cpp", "-o", work / "engine.o")
    binary = work / "test"
    compile(
        "tests/cpp/io/test_pd_capture.cpp",
        work / "engine.o",
        "-Wl,--gc-sections",
        "-o",
        binary,
    )
    return binary


def verify_exclusions(work, binary):
    folder = work / "disabled"
    folder.mkdir(mode=0o700)
    peers = folder / "peers"
    env = dict(os.environ, MORI_IO_PD_CAPTURE_DIR=str(folder))

    def disabled():
        subprocess.run([binary, "--disabled", "0"], env=env, check=True, timeout=10)
        assert not list(folder.glob("pd-*"))

    disabled()
    for bad in [
        PEERS.replace("101", "other"),
        PEERS.replace("bus1", "bus0"),
        PEERS.replace("DP2", "DP1"),
        PEERS.replace("bus0 0", "bus0 -1"),
        PEERS.replace("bus2 0", "bus2 4294967296"),
        PEERS + "unexpected",
        PEERS + " " * 4096,
        PEERS + "\x00",
    ]:
        peers.write_text(bad)
        peers.chmod(0o600)
        disabled()
    peers.write_text(PEERS)
    peers.chmod(0o644)
    disabled()
    peers.chmod(0o600)
    folder.chmod(0o755)
    disabled()
    folder.chmod(0o700)
    linked = folder / "linked"
    os.link(peers, linked)
    disabled()
    peers.unlink()
    peers.symlink_to(linked)
    disabled()
    peers.unlink()
    os.mkfifo(peers, mode=0o600)
    disabled()


def verify_query(work, folder):
    query = work / "pd_query"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-I.",
            "tools/pd_query.cpp",
            "-o",
            query,
        ],
        cwd=ROOT,
        check=True,
    )

    def invoke(run="101", good=True):
        p = subprocess.run([query, folder, run], capture_output=True)
        if not good:
            assert p.returncode and not p.stdout, p.stdout[:150]
            return
        assert not p.returncode, p.stderr
        return json.loads(p.stdout)

    invoke(good=False)  # real CPU fixture is too short for complete seconds
    positions = [(1, 1, 1), (1, 1, 2), (2, 2, 2), (3, 4, 4)]
    sec = 10**9
    origin = 100 * sec
    base = 1700000000
    pp = {}
    # Re-time native CPU fixture events. Preserve their actual routes, UIDs,
    # submitted payload and observed callback outcomes.
    for path in folder.glob("pd-*"):
        buf = bytearray(path.read_bytes())
        assert not any(
            key in buf for key in (b"writer", b"reader", b"abababab", b"bus0")
        )
        header = list(HEADER.unpack_from(buf))
        assert header[:2] == [2, CAP] and header[3:6] == [4, 0, 0]
        header[-3:] = origin, base * sec, origin
        HEADER.pack_into(buf, 0, *header)
        for i, (submit, ret, finish) in enumerate(positions):
            index = HEADER.size + i * EVENT.size
            row = list(EVENT.unpack_from(buf, index))
            row[5:9] = (
                origin + submit * sec + i * 100,
                origin + submit * sec + i * 100 + 1,
                origin + ret * sec + i * 100 + 2,
                origin + finish * sec + i * 100 + 3,
            )
            EVENT.pack_into(buf, index, *row)
            pp[row[1]] = path
        path.write_bytes(buf)
    invoke("other", good=False)
    invoke("abc", good=False)
    item = invoke()
    assert not any(
        k in json.dumps(item) for k in ("writer", "reader", "abababab", "uid", "bus0")
    )
    assert item["provider"] == "mori.io.fabric" and item["run"] == "101"
    assert item["senders"] == [0, 1] and item["receivers"] == [0, 1, 2, 3]
    assert item["period_us"] == 1000000 and len(item["frames"]) == 6
    assert (
        item["source"] == "P0" and item["destination"] == "D0" and item["schema"] == 1
    )
    for i, (start, end, rank, duration, rows) in enumerate(item["frames"]):
        assert start == (base + 1 + i // 2) * 10**6
        assert rank == i % 2 and end - start == duration == 10**6
        assert [r[0] for r in rows] == [0, 1, 2, 3]
        assert len(rows) == 4 and all(len(r) == 8 for r in rows)
        if i // 2 == 0:
            assert rows[0] == [0, 1, 8, 0, 0, 1, 8, 0]
            assert rows[1] == [1, 0, 0, 0, 1, 1, 8, 0]
        elif i // 2 == 1:
            assert rows[1] == [1, 1, 8, 0, 0, 0, 0, 0]
            assert rows[2] == [2, 0, 0, 1, 0, 1, 8, 0]
        else:
            assert rows[3] == [3, 0, 0, 0, 1, 1, 8, 0]
        assert sum(r[7] for r in rows) == 0

    if output := os.getenv("PD_CAPTURE_FIXTURE"):
        with open(
            output, "x", opener=lambda path, flags: os.open(path, flags, 0o600)
        ) as f:
            json.dump(item, f)
            f.write("\n")

    original = pp[0].read_bytes()

    def update(offset, fmt, **changes):
        buf = bytearray(original)
        data = list(fmt.unpack_from(buf, offset))
        for idx, value in changes.items():
            data[int(idx)] = value
        fmt.pack_into(buf, offset, *data)
        pp[0].write_bytes(buf)

    for idx, bad in [
        (0, 0),
        (1, 0),
        (3, CAP + 1),
        (4, 1),
        (5, 1),
        (8, origin + 1000001),
    ]:
        update(0, HEADER, **{str(idx): bad})
        invoke(good=False)
    for idx, bad in [
        (0, 1),
        (1, 4),
        (2, 4),
        (3, 0),
        (4, 0),
        (5, 0),
        (6, 0),
        (8, 0),
        (9, 0),
        (10, 2**64 - 1),
    ]:
        update(HEADER.size, EVENT, **{str(idx): bad})
        invoke(good=False)
    for outcome in (3, 4, 5):
        update(HEADER.size, EVENT, **{"6": 0, "9": 0, "10": outcome})
        row = invoke()["frames"][0][-1][0]
        assert row == [0, 0, 0, int(outcome != 5), 0, 0, 0, int(outcome == 5)]
    update(HEADER.size, EVENT, **{"8": 0, "10": 0})
    assert all(f[-1][0][4] == 1 for f in invoke()["frames"][::2])
    update(HEADER.size + 2 * EVENT.size, EVENT, **{"7": 0})
    assert len(invoke()["frames"]) == 2  # call in progress holds back watermark
    update(HEADER.size, EVENT, **{"5": origin + 1, "6": origin + 2})
    assert invoke()["frames"][0][-1][0] == [0, 1, 8, 0, 0, 0, 0, 0]
    pp[0].write_bytes(pp[1].read_bytes())
    invoke(good=False)
    pp[0].write_bytes(original[:32])
    invoke(good=False)
    pp[0].write_bytes(original)
    pp[0].chmod(0o644)
    invoke(good=False)
    pp[0].chmod(0o600)
    linked = folder / "linked"
    os.link(pp[0], linked)
    invoke(good=False)
    linked.unlink()
    folder.chmod(0o755)
    invoke(good=False)
    folder.chmod(0o700)
    extra = folder / "pd-extra"
    extra.touch()
    invoke(good=False)
    extra.unlink()
    pp[0].unlink()
    invoke(good=False)
    pp[0].symlink_to(pp[1])
    invoke(good=False)
    print(
        "Direct MoRI-IO native query validation, watermark and CPU sidecar tests passed."
    )


def verify_publishers(work, binary):
    folder = work / "writers"
    folder.mkdir(mode=0o700)
    name = "cpu-pp2.test_01"
    config = folder / "peers"
    config.write_text(PEERS.replace("101", name))
    config.chmod(0o600)
    env = dict(os.environ, MORI_IO_PD_CAPTURE_DIR=str(folder))
    previous = []
    live = 0
    with (
        subprocess.Popen([binary, "--publisher", "0"], env=env) as a,
        subprocess.Popen([binary, "--publisher", "1"], env=env) as b,
    ):
        while True:
            both = a.poll() is None and b.poll() is None
            reply = subprocess.run(
                [work / "pd_query", folder, name], capture_output=True
            )
            if reply.returncode:
                assert not reply.stdout and both, reply.stderr
            else:
                data = json.loads(reply.stdout)
                assert data["run"] == name
                frames = data["frames"]
                assert frames[: len(previous)] == previous and frames
                previous = frames
                for frame in frames:
                    for (
                        _,
                        done,
                        size,
                        failed,
                        pending,
                        submitted,
                        sent,
                        unknown,
                    ) in frame[-1]:
                        assert 32 * done == size and 32 * submitted == sent
                        assert pending <= 1 and unknown == 0 and failed <= submitted + 1
                live += int(both)
            if not both and a.poll() is not None and b.poll() is not None:
                break
            time.sleep(0.05)
    assert live > 1 and a.returncode == b.returncode == 0
    for path in folder.glob("pd-*"):
        buf = path.read_bytes()
        assert HEADER.unpack_from(buf)[3:6] == (150, 0, 0)
        rows = list(
            EVENT.iter_unpack(buf[HEADER.size : HEADER.size + 150 * EVENT.size])
        )
        assert sum(r[4] for r in rows) == 4800
        assert sum(r[10] == 1 for r in rows) == 128
        assert sum(r[10] == 2 for r in rows) == 22
    print("Two concurrent CPU publishers passed", live, "independent live snapshots.")


def main():
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        binary = build(work)
        for folder in (work / "excluded", work / "sample"):
            folder.mkdir(mode=0o700)
            config = folder / "peers"
            config.write_text(PEERS)
            config.chmod(0o600)
        subprocess.run([binary, work / "excluded", work / "sample"], check=True)
        bad = next((work / "excluded").glob("pd-*"))
        assert HEADER.unpack_from(bad.read_bytes())[4] > 0
        verify_exclusions(work, binary)
        verify_query(work, work / "sample")
        verify_publishers(work, binary)
    print("Producer identity, privacy, permissions and interval tests passed.")


if __name__ == "__main__":
    main()
