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
"""`mori check --json`, `mori record` and `mori schema`: the read-only tools for MORI hosts.

One file, standard library only, because it also runs on the peers: over ssh it is piped to
`python3` there, which needs neither MORI nor a copy of this file. Its parts, in this order:

  one host        the checks of this host. Sends no traffic, changes nothing and never
                  prompts for a password
  rdma.connect    whether the NICs of two hosts reach each other: five 4 KB writes per pair
  traffic         --traffic: env_check.sh saturates the NICs, its numbers become checks
  several hosts   `mori check PEER... --json`: the hosts checked over ssh, and compared
  record          `mori record PEER...`: ainic-netmon on several hosts at the same time
  schema          `mori schema`: options, output fields and errors as JSON
  command line    `mori check --json`; in the source tree also `mori_probe.py --record ...`
"""

from __future__ import annotations

import argparse
import glob
import grp
import gzip
import ipaddress
import json
import os
import pwd
import re
import resource
import select
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Where this file is. On a peer it arrives on stdin: it has no place there, and needs none.
HERE = os.path.dirname(os.path.realpath(__file__)) if "__file__" in globals() else None


# ================================================================ one host

# v1, of mori.compare too, only grows: the fields and values it has keep their meaning
SCHEMA = "mori.check/v1"
AINIC_VENDOR = "0x1dd8"
FW_MIN = "1.117.5-a-45"  # IBGDA; same limits as tools/env_check.sh
FW_MIN_VM = "1.117.5-a-230"
ROOT = "/"  # tests point this at a fake tree
LOAD_SECONDS = 1.0  # how long nic.idle watches the counters
IDS = {}  # check id -> function that reports it


def path(p):
    return os.path.join(ROOT, p.lstrip("/"))


def read(p):
    try:
        with open(path(p)) as fh:
            return fh.read().strip()
    except (OSError, UnicodeDecodeError):
        return None


def run(cmd, timeout=30):
    """(exit code, stdout + stderr); 127 if the command is missing, 124 on a timeout."""
    try:
        p = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return p.returncode, p.stdout.decode(errors="replace")
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""


def which(tool):
    return shutil.which(tool)


def fw_key(version):
    m = re.match(r"(\d+)\.(\d+)\.(\d+)(?:-a-?(\d+))?", version or "")
    return tuple(int(x or 0) for x in m.groups()) if m else None


def by_value(per_dev):
    """{dev: value} -> {value: [devs]}, so that an odd NIC stands out."""
    out = {}
    for dev, v in sorted(per_dev.items()):
        out.setdefault(str(v), []).append(dev)
    return out


def names(devs):
    return ", ".join(sorted(devs))


def lookup(fn, number):
    """User or group name of an id, or the number itself."""
    try:
        return fn(number)[0]
    except KeyError:
        return str(number)


def reports(*ids):
    def wrap(fn):
        for i in ids:
            IDS[i] = fn
        fn.ids = ids
        return fn

    return wrap


class Host:
    def __init__(self):
        self.checks = {}
        self.facts = {}
        self.devs = {}  # AINIC RDMA device -> PCI address of its card's port
        self.pci = {}  # every PCI address on the device's path -> device
        for d in sorted(glob.glob(path("/sys/class/infiniband/*"))):
            dev = os.path.basename(d)
            real = os.path.realpath(os.path.join(d, "device"))
            while real not in ("/", "") and not os.path.exists(real + "/vendor"):
                real = os.path.dirname(real)
            try:
                with open(real + "/vendor") as fh:
                    vendor = fh.read().strip()
            except OSError:
                continue
            if vendor == AINIC_VENDOR:
                self.devs[dev] = os.path.basename(real)
                for part in real.split("/"):
                    if re.match(r"^[0-9a-f]{4}:[0-9a-f]{2}:", part):
                        self.pci[part] = dev
        self._nicctl = {}
        self._registers = None

    def add(self, cid, status, summary, evidence=None, reason=None, next=None):
        c = {"id": cid, "status": status, "summary": summary}
        if evidence and status != "pass":  # a pass says it all in the summary
            c["evidence"] = evidence
        if reason:
            c["reason"] = reason
        if next:
            c["next"] = next
        self.checks[cid] = c

    def skip(self, ids, reason, summary):
        for i in ids:
            self.add(i, "skipped", summary, reason=reason, next=AS_ROOT.get(reason))

    def registers(self):
        """({device: None, or the call and errno that failed}, None) or ({}, (reason, message))."""
        if self._registers is None:
            rc, out = run(
                [sys.executable or "python3", "-I", "-c", REGISTER, *self.devs]
            )
            got = dict(re.findall(r"^(\S+)\t(.*)$", out, re.M))
            if rc == 0:
                self._registers = {d: e or None for d, e in got.items()}, None
            elif rc == 3:
                self._registers = {}, (
                    "no_libibverbs",
                    "libibverbs.so.1 is not installed",
                )
            else:
                why = "did not finish in time" if rc == 124 else f"ended with {rc}"
                self._registers = {}, ("test_failed", f"registering memory {why}")
        return self._registers

    def nicctl(self, *args):
        """({device: text of its block}, None) or ({}, (reason, message))."""
        if args not in self._nicctl:
            self._nicctl[args] = self._run_nicctl(args)
        return self._nicctl[args]

    def _run_nicctl(self, args):
        if not which("nicctl"):
            return {}, ("no_nicctl", "nicctl is not installed")
        sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
        rc, out = run(sudo + ["nicctl", *args])
        blocks = {}
        parts = re.split(r"^NIC(?:/Lif)?\s*:\s*\S+\s*\((\S+?)\).*$", out, flags=re.M)
        for bdf, text in zip(parts[1::2], parts[2::2]):
            dev = self.pci.get(bdf, bdf)
            blocks[dev] = blocks.get(dev, "") + text
        if blocks or (rc == 0 and out.startswith("\nLegend")):
            return blocks, None
        if rc == 127 or re.search(
            r"password is required|terminal is required|not in the sudoers"
            r"|not allowed to execute|requires root",
            out,
        ):
            return {}, ("no_root", "nicctl needs root and sudo -n is not permitted")
        if re.search(r"No AMD NICs|Invalid card handle|Failed to get NIC", out):
            return {}, ("no_card", "nicctl sees no card (normal in a VM)")
        if rc == 124:
            return {}, ("timeout", "nicctl did not answer in time")
        first = (out.strip().splitlines() or ["no output"])[0][:200]
        return {}, ("unparsed", f"cannot read nicctl output (exit {rc}): {first}")


# Registers 4 KB on each NIC named in argv; one line per NIC libibverbs sees. In a process of its
# own: a hang or crash in the NIC's library must not take the checks with it.
REGISTER = """
import ctypes, errno, mmap, sys
from ctypes import POINTER, byref, c_char_p, c_int, c_size_t, c_void_p
try:
    lib = ctypes.CDLL("libibverbs.so.1", use_errno=True)
except OSError:
    sys.exit(3)
def verb(name, res, *args):
    fn = getattr(lib, "ibv_" + name)
    fn.restype, fn.argtypes = res, args
    def call(*a):
        ctypes.set_errno(0)
        return fn(*a)
    return call
devices = verb("get_device_list", POINTER(c_void_p), POINTER(c_int))
name = verb("get_device_name", c_char_p, c_void_p)
open_device = verb("open_device", c_void_p, c_void_p)
alloc_pd = verb("alloc_pd", c_void_p, c_void_p)
reg_mr = verb("reg_mr", c_void_p, c_void_p, c_void_p, c_size_t, c_int)
dereg_mr = verb("dereg_mr", c_int, c_void_p)
dealloc_pd = verb("dealloc_pd", c_int, c_void_p)
close_device = verb("close_device", c_int, c_void_p)
buf = mmap.mmap(-1, 4096)
addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
def test(dev):
    def failed(call):
        e = ctypes.get_errno()
        return f"{call}: {errno.errorcode.get(e, e)}"
    ctx = open_device(dev)
    if not ctx:
        return failed("open_device")
    pd = alloc_pd(ctx)
    if not pd:
        return failed("alloc_pd")
    mr = reg_mr(pd, addr, 4096, 1)
    if not mr:
        return failed("reg_mr")
    dereg_mr(mr), dealloc_pd(pd), close_device(ctx)
    return ""
n = c_int()
found = devices(byref(n))
for i in range(n.value):
    dev = name(found[i]).decode()
    if dev in sys.argv[1:]:
        print(dev, test(found[i]), sep="\\t", flush=True)
"""

# next.run_by -> what the command asks of whoever reads the result. Values are only ever
# added: a saved result keeps its meaning, and a reader takes one it does not know for "human".
RUN_BY = {
    "agent": "reads only",
    "notify": "polls the hosts, sends nothing, changes nothing: say so",
    "ask_first": "loads the hosts: ask their users first",
    "confirm_config": "changes the configuration: the user confirms the values first, each time",
    "human": "by a person",
}
SETUP = {
    "cmd": "mori setup",
    "run_by": "confirm_config",
    "requires": ["mori"],
    "note": "rewrites the QoS and DCQCN of every AINIC and sets all their ports up; the switch "
    "must use the same priority and DSCP. `mori setup --dry-run` lists what it would write, "
    "what that changes, and on which NICs",
}
AS_ROOT = {
    "no_root": {
        "cmd": "sudo python3 mori_probe.py --json > HOST.json",
        "run_by": "human",
        "note": "on that host; `mori path probe` prints where the file is, copy it there "
        "if MORI is not installed; then compare with --from-json",
    }
}


# ---------------------------------------------------------------- host, kernel, GPU


@reports("host.memlock")
def check_memlock(h):
    soft = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if soft == resource.RLIM_INFINITY:
        h.add("host.memlock", "pass", "locked memory is unlimited")
    else:
        h.add(
            "host.memlock",
            "warn",
            f"locked memory is limited to {soft // 1024} KB: registering RDMA buffers may fail",
            {"soft_limit_bytes": soft},
            next={"note": "limit of this login; a job or container has its own"},
        )


@reports("gpu.access")
def check_gpu(h):
    kfd = path("/dev/kfd")
    if os.path.exists(kfd):
        st = os.stat(kfd)
        owner, group = lookup(pwd.getpwuid, st.st_uid), lookup(grp.getgrgid, st.st_gid)
        h.facts["kfd"] = f"{st.st_mode & 0o777:o} {owner}:{group}"
    if not os.path.exists(kfd):
        h.add("gpu.access", "fail", "/dev/kfd is missing: amdgpu is not loaded")
    elif not os.access(kfd, os.R_OK | os.W_OK):
        h.add(
            "gpu.access",
            "fail",
            f"no permission on /dev/kfd ({h.facts['kfd']})",
            next={
                "note": f"an admin adds the user to group {group}, or opens the mode "
                "with a udev rule (666 on hosts where every user may use the GPUs)",
                "run_by": "human",
            },
        )
    else:
        h.add("gpu.access", "pass", "/dev/kfd is accessible")
    h.facts["amdgpu"] = read("/sys/module/amdgpu/version")


@reports("gpu.idle")
def check_gpu_idle(h):
    """Before any traffic test: is someone's job on this host?"""
    try:
        pids = os.listdir(path("/sys/class/kfd/kfd/proc"))
    except OSError:
        h.skip(["gpu.idle"], "no_kfd", "KFD's process list is not readable")
        return
    n = len(pids)
    users = h.facts["gpu_users"] = {}
    for pid in pids:
        try:
            user = lookup(pwd.getpwuid, os.stat(path(f"/proc/{pid}")).st_uid)
        except OSError:
            user = "unknown"  # gone by now, or hidden from this user
        name = read(f"/proc/{pid}/comm") or "?"
        users.setdefault(user, {}).setdefault(name, 0)
        users[user][name] += 1
    if n:
        h.add(
            "gpu.idle",
            "warn",
            f"{n} processes of {names(users)} use the GPUs: a traffic test would disturb them",
            {"users": users},
        )
    else:
        h.add("gpu.idle", "pass", "no process is using the GPUs")


@reports("kernel.p2pdma", "kernel.move_notify")
def check_kernel(h):
    rel = os.uname().release
    h.facts["kernel"] = rel
    text = read(f"/boot/config-{rel}") or read(f"/lib/modules/{rel}/build/.config")
    if text is None:
        try:
            with gzip.open(path("/proc/config.gz"), "rt") as fh:
                text = fh.read()
        except OSError:
            pass
    for cid, opt in (
        ("kernel.p2pdma", "CONFIG_PCI_P2PDMA"),
        ("kernel.move_notify", "CONFIG_DMABUF_MOVE_NOTIFY"),
    ):
        if text is None:
            h.skip([cid], "no_kernel_config", f"kernel config not readable: {opt}")
        elif re.search(rf"^{opt}=y$", text, re.M):
            h.add(cid, "pass", f"{opt}=y")
        else:
            h.add(
                cid,
                "warn",
                f"{opt} is not set: EPv2 / cco may be about 9x slower or hang",
                next={"note": "known-issues skill, Issue 1"},
            )


# ---------------------------------------------------------------- NIC and RDMA devices


@reports("nic.firmware")
def check_firmware(h):
    fw = {d: read(f"/sys/class/infiniband/{d}/fw_ver") or "unknown" for d in h.devs}
    h.facts["firmware"] = sorted(set(fw.values()))
    virt = run(["systemd-detect-virt", "--vm"])[1].strip()
    if virt in ("", "none"):
        virt = "vm" if " hypervisor" in (read("/proc/cpuinfo") or "") else None
    h.facts["virt"] = virt
    problems, env = [], {}
    if len(set(fw.values())) > 1:
        problems.append("firmware differs between NICs")
    for v in sorted(set(fw.values())):
        key = fw_key(v)
        if key is None:
            problems.append(f"cannot parse version {v}")
            continue
        if key < fw_key(FW_MIN):
            problems.append(f"{v} is too old for IBGDA (minimum {FW_MIN})")
            env["MORI_ENABLE_HOST_PROXY"] = "1"
        if key[:3] == (1, 117, 5) and key[3] >= 45:
            problems.append(f"{v} can mishandle retransmitted RDMA READs (MORI-IO)")
            env["MORI_IO_QP_MAX_RD_ATOMIC"] = "1"
        if virt and key < fw_key(FW_MIN_VM):
            problems.append(f"{v} fails RDMA atomics into GPU memory in a VM")
            env["MORI_EP_DISABLE_RDMA_ATOMICS"] = "1"
    h.add(
        "nic.firmware",
        "warn" if problems else "pass",
        "; ".join(problems) or f"firmware {names(set(fw.values()))}",
        {"firmware": by_value(fw)},
        next={"env": env, "note": "known-issues skill"} if env else None,
    )


@reports("nic.driver")
def check_driver(h):
    loaded = read("/sys/module/ionic/version")
    h.facts["ionic_driver"] = loaded
    if not os.path.isdir(path("/sys/module/ionic")):
        h.add("nic.driver", "fail", "the ionic driver is not loaded")
        return
    rc, disk = run(["modinfo", "-F", "version", "ionic"])
    disk = disk.strip() if rc == 0 else ""
    if loaded and disk and loaded != disk:
        h.add("nic.driver", "warn", f"{loaded} is loaded, {disk} is on disk")
    else:
        h.add("nic.driver", "pass", f"ionic driver {loaded or 'without version'}")


@reports("rdma.userspace")
def check_userspace(h):
    if not which("ibv_devices"):
        h.skip(["rdma.userspace"], "no_ibv_devices", "ibv_devices is not installed")
        return
    _, out = run(["ibv_devices"])
    seen = set(re.findall(r"^\s+(\S+)\s+[0-9a-f]{16}\s*$", out, re.M))
    missing = set(h.devs) - seen
    if missing:
        h.add(
            "rdma.userspace",
            "fail",
            f"libibverbs does not see {names(missing)}: libionic is missing or does not match",
            {"missing": sorted(missing)},
            next={"note": "install the libionic of the driver's release"},
        )
    else:
        h.add("rdma.userspace", "pass", f"libibverbs sees all {len(h.devs)} NICs")


@reports("rdma.register")
def check_register(h):
    """The one thing here that asks the NIC itself: a NIC whose driver gave up on it still has
    an ACTIVE port, its GID and its place in `ibv_devices`."""
    got, err = h.registers()
    if err:
        h.skip(["rdma.register"], *err)
        return
    bad = {d: e for d, e in got.items() if e}
    gone = sorted(d for d, e in bad.items() if e.endswith(": ENODEV"))
    if gone:
        info = " ".join(
            f"/sys/kernel/debug/ionic/{h.devs[d]}/lif0/rdma/info" for d in gone
        )
        nxt = {
            "cmd": f"sudo grep -H admin_state {info}",
            "run_by": "human",
            "note": "admin_state 2: the driver gave up on the NIC after one command took over 2 s. "
            "Only a rebind of the driver or a reboot brings it back, not `mori setup` "
            "(known-issues skill, Issue 11). Until then jobs can leave it out: "
            f"MORI_RDMA_DEVICES=^{','.join(gone)} on every host",
        }
    else:
        nxt = {
            "note": "EACCES, EPERM: this user may not open /dev/infiniband/uverbs*; "
            "ENOMEM: the locked memory limit (host.memlock)"
        }
    unseen = set(h.devs) - set(got)
    if bad:
        text = ", ".join(f"{d} ({e})" for d, e in sorted(bad.items()))
        text = f"no memory can be registered on {text}"
        h.add("rdma.register", "fail", text, {"error": by_value(bad)}, next=nxt)
    elif unseen:
        text = f"not tested, libibverbs does not see {names(unseen)}"
        h.add("rdma.register", "blocked", text)
        h.checks["rdma.register"]["blocked_by"] = ["rdma.userspace"]
    else:
        h.add("rdma.register", "pass", f"all {len(got)} NICs register memory")


@reports("rdma.link")
def check_link(h):
    state = {}
    for d in h.devs:
        p = f"/sys/class/infiniband/{d}/ports/1/"
        s = (read(p + "state") or "?: unknown").split(": ")[-1]
        phys = (read(p + "phys_state") or "?: unknown").split(": ")[-1]
        state[d] = s if phys in ("LinkUp", "unknown") else f"{s}/{phys}"
    down = [d for d, s in state.items() if s != "ACTIVE"]
    h.add(
        "rdma.link",
        "fail" if down else "pass",
        f"not up: {names(down)}" if down else f"all {len(state)} ports are ACTIVE",
        {"state": by_value(state)},
        next=(
            {
                "cmd": "ip -br link; sudo dmesg | grep ionic",
                "run_by": "human",
                "note": "port switched off (`mori setup --dry-run` lists the admin state "
                "of every port), cable, or switch port",
            }
            if down
            else None
        ),
    )


@reports("rdma.gid")
def check_gid(h):
    bad, first, up = [], {}, {}
    for d in h.devs:
        base = f"/sys/class/infiniband/{d}/ports/1/"
        for g in sorted(glob.glob(path(base + "gids/*")), key=lambda g: (len(g), g)):
            i = os.path.basename(g)
            gid = read(base + "gids/" + i) or ""
            if not gid.strip("0:") or gid.startswith("fe80"):
                continue
            if "v2" in (read(base + "gid_attrs/types/" + i) or ""):
                first[d] = gid
                if "ACTIVE" in (read(base + "state") or ""):
                    up[d] = int(i)
                break
        else:
            bad.append(d)
    h.facts["gids"] = first
    h.facts["rdma_nics"] = up  # usable ones: {NIC: GID index}
    shared = sorted(d for ds in by_value(first).values() if len(ds) > 1 for d in ds)
    if bad:
        status, text = "fail", f"no routable RoCEv2 GID (no IP address?): {names(bad)}"
    elif shared:
        status, text = "warn", f"NICs share one address: {names(shared)}"
    else:
        status, text = "pass", "every NIC has its own routable RoCEv2 GID"
    h.add("rdma.gid", status, text, {"gid": first})


def rdma_bytes(h):
    out = {}
    for d in h.devs:
        base = f"/sys/class/infiniband/{d}/ports/1/hw_counters/"
        v = [read(base + f"{x}_rdma_ucast_bytes") for x in ("tx", "rx")]
        if all(x and x.isdigit() for x in v):
            out[d] = (time.monotonic(), [int(x) for x in v])
    return out


@reports("nic.idle")
def check_nic_idle(h):
    """RDMA traffic now. Bursts can fall between the two readings."""
    before = rdma_bytes(h)
    if not before:
        h.skip(["nic.idle"], "no_counters", "the RDMA byte counters are not readable")
        return
    time.sleep(LOAD_SECONDS)
    after = rdma_bytes(h)
    gbps = {}
    for d in sorted(set(before) & set(after)):
        (t0, a), (t1, b) = before[d], after[d]
        gbps[d] = [round((y - x) * 8e-9 / max(t1 - t0, 1e-3), 1) for x, y in zip(a, b)]
    tx, rx = (round(sum(v[i] for v in gbps.values()), 1) for i in (0, 1))
    h.facts["rdma_gbps"] = {"tx": tx, "rx": rx}
    ev = {"tx_rx_gbps": gbps}
    if max(tx, rx) >= 1:
        text = f"RDMA traffic now: {tx} Gb/s out, {rx} in over {len(gbps)} NICs"
        h.add("nic.idle", "warn", text, ev)
    else:
        text = f"no RDMA traffic during {LOAD_SECONDS:g} s"
        h.add("nic.idle", "pass", text)


# ---------------------------------------------------------------- QoS and DCQCN


def parse_qos(text):
    """One NIC's block of `nicctl show qos`; missing fields are None."""

    def field(name):
        m = re.search(rf"^\s*{name}\s*:[ \t]*(.*?)[ \t]*$", text, re.M)
        return m.group(1) if m else None

    bitmap = field("PFC priority bitmap")
    no_drop = field("PFC no-drop priorities")
    return {
        "class": field("Classification type"),
        "bitmap": (
            int(bitmap, 16) if re.match(r"0x[0-9a-fA-F]+$", bitmap or "") else None
        ),
        "no_drop": (
            None if no_drop is None else [int(x) for x in re.findall(r"\d+", no_drop)]
        ),
        "dscp": {
            int(p): s
            for s, p in re.findall(
                r"^\s+DSCP\s+:\s*(.+?)\s*==>\s*priority\s*:\s*(\d+)\s*$", text, re.M
            )
        },
        "bw": {
            int(p): int(b) if b.isdigit() else 0
            for p, b in re.findall(
                r"^\s+(\d)\s+(?:DWRR|SP|strict)\s+(\S+)\s+\S+\s*$", text, re.M | re.I
            )
        },
    }


def pick_dscp(spec):
    """26 if it is in the list ("0-25, 27"), else the first single value, else the first."""
    lows, singles = [], []
    for tok in re.split(r"[,\s]+", spec.strip()):
        lo, _, hi = tok.partition("-")
        if not lo.isdigit():
            continue
        if int(lo) <= 26 <= int(hi or lo):
            return 26
        lows.append(int(lo))
        if not hi:
            singles.append(int(lo))
    return (singles or lows or [None])[0]


def derive_sl_tc(q):
    """(sl, dscp) MORI should use: the no-drop priority with the most bandwidth."""
    best = None
    for p in q["no_drop"] or []:
        dscp = pick_dscp(q["dscp"].get(p, ""))
        if dscp is not None and p in q["bw"]:
            if best is None or q["bw"][p] > q["bw"][best[0]]:
                best = (p, dscp)
    return best


@reports("qos.classification", "qos.pfc", "qos.sl_tc")
def check_qos(h):
    blocks, err = h.nicctl("show", "qos")
    if err:
        h.skip(check_qos.ids, *err)
        return
    qos = {d: parse_qos(t) for d, t in blocks.items()}
    missing = set(h.devs) - set(qos)

    cls = {d: q["class"] for d, q in qos.items()}
    unread = [d for d, v in cls.items() if v is None] + sorted(missing)
    wrong = [d for d, v in cls.items() if v not in (None, "DSCP")]
    ev = {"classification": by_value(cls)}
    if wrong:
        h.add(
            "qos.classification",
            "fail",
            f"not DSCP: {names(wrong)}",
            ev,
            next=SETUP,
        )
    elif unread:
        h.add(
            "qos.classification",
            "skipped",
            f"not in nicctl's output: {names(unread)}",
            ev,
            reason="unparsed",
        )
    else:
        h.add("qos.classification", "pass", "classification is DSCP")

    off, unread, view = [], sorted(missing), {}
    for d, q in qos.items():
        if q["bitmap"] is None or q["no_drop"] is None:
            unread.append(d)
            continue
        view[d] = f"bitmap={q['bitmap']:#x} no_drop={q['no_drop']}"
        if not q["no_drop"] or any(not q["bitmap"] >> p & 1 for p in q["no_drop"]):
            off.append(d)
    ev = {"pfc": by_value(view)}
    prios = sorted({p for q in qos.values() for p in q["no_drop"] or []})
    if prios and not unread:
        h.facts["pfc_no_drop"] = prios
    if off:
        h.add(
            "qos.pfc",
            "fail",
            f"PFC is off for the no-drop priority on {names(off)}",
            ev,
            next=SETUP,
        )
    elif unread:
        h.add(
            "qos.pfc",
            "skipped",
            f"PFC state not in nicctl's output: {names(unread)}",
            ev,
            reason="unparsed",
        )
    else:
        h.add("qos.pfc", "pass", f"PFC is on for no-drop priorities {prios}")

    sel = {d: derive_sl_tc(q) for d, q in qos.items()}
    ev = {
        "sl_tc": by_value(
            {d: f"SL={s[0]} TC={s[1] * 4}" if s else "none" for d, s in sel.items()}
        )
    }
    if None in sel.values():
        bad = [d for d, s in sel.items() if s is None]
        h.add(
            "qos.sl_tc",
            "fail",
            f"no no-drop priority with a DSCP and bandwidth: {names(bad)}",
            ev,
            next=SETUP,
        )
    elif len(set(sel.values())) > 1:
        h.add("qos.sl_tc", "fail", "SL/TC differ between NICs", ev, next=SETUP)
    elif missing:
        h.add(
            "qos.sl_tc",
            "skipped",
            f"not in nicctl's output: {names(missing)}",
            ev,
            reason="unparsed",
        )
    else:
        sl, dscp = next(iter(sel.values()))
        h.facts.update(sl=sl, dscp=dscp, tc=dscp * 4)
        env = {"MORI_RDMA_SL": str(sl), "MORI_RDMA_TC": str(dscp * 4)}
        h.add("qos.sl_tc", "pass", f"SL={sl} TC={dscp * 4}", next={"env": env})


def dscps(spec):
    """{0, 1, 2, 27} from "0-2, 27"."""
    out = set()
    for lo, hi in re.findall(r"(\d+)(?:-(\d+))?", spec):
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


@reports("qos.in_use")
def check_qps(h):
    """The class the open connections really use, and who they talk to."""
    blocks, err = h.nicctl("show", "rdma", "queue-pair")
    qos, qos_err = h.nicctl("show", "qos")
    if err or qos_err:
        h.skip(check_qps.ids, *(err or qos_err))
        return
    use, lossy, peers, unread = {}, {}, {}, set()
    for d, text in blocks.items():
        q = parse_qos(qos.get(d, ""))
        safe = {x for p in q["no_drop"] or [] for x in dscps(q["dscp"].get(p, ""))}
        for f in map(str.split, text.splitlines()):
            # local, remote, service, state, MACs, source IP, destination IP, ..., DSCP
            if len(f) < 12 or not (f[0].isdigit() and f[-1].isdigit()):
                continue
            if "RTS" not in f[3]:
                continue
            dscp = int(f[-1])
            use.setdefault(d, {}).setdefault(dscp, 0)
            use[d][dscp] += 1
            peers[f[7]] = peers.get(f[7], 0) + 1
            if q["no_drop"] is None:
                unread.add(d)
            elif dscp not in safe:
                lossy.setdefault(dscp, set()).add(d)
    if not use:
        h.skip(
            check_qps.ids, "no_qp", "no open RDMA connection: check while the job runs"
        )
        return
    total = {}
    for per in use.values():
        for dscp, n in per.items():
            total[dscp] = total.get(dscp, 0) + n
    h.facts["qp_dscp"], h.facts["qp_peers"] = total, peers
    ev = {"connections_by_dscp": use}
    text = ", ".join(f"{n} with DSCP {d}" for d, n in sorted(total.items()))
    if unread:
        text += f"; QoS not in nicctl's output: {names(unread)}"
    if lossy:
        where = "; ".join(f"DSCP {d} on {names(v)}" for d, v in sorted(lossy.items()))
        note = "deliberate for KV in its own class, else set MORI_RDMA_TC / MORI_IO_TC (DSCP x 4)"
        h.add(
            "qos.in_use",
            "warn",
            f"connections in a lossy class: {where} (open: {text})",
            ev,
            next={"note": note},
        )
    elif unread:
        text = f"not known whether every connection is lossless (open: {text})"
        h.add("qos.in_use", "skipped", text, ev, reason="unparsed")
    else:
        h.add("qos.in_use", "pass", f"open connections are lossless: {text}")


@reports("dcqcn.enabled", "dcqcn.cnp_dscp")
def check_dcqcn(h):
    blocks, err = h.nicctl("show", "dcqcn")
    if err:
        h.skip(check_dcqcn.ids, *err)
        return
    status, cnp = {}, {}
    for d, text in blocks.items():
        # One entry per RoCE device; a card can have several.
        for part in re.split(r"^ROCE device\s*:\s*", text, flags=re.M)[1:]:
            dev = part.split()[0]
            m = re.search(r"^\s*Status\s*:\s*(\S+)", part, re.M)
            status[dev] = m.group(1) if m else "unknown"
            m = re.search(r"DSCP value used for CNP\s*:\s*(\d+)", part)
            cnp[dev] = int(m.group(1)) if m else "unknown"
    missing = set(h.devs) - set(status)
    if missing:
        h.skip(check_dcqcn.ids, "unparsed", f"not in nicctl's output: {names(missing)}")
        return
    # A NIC that takes no commands reads as "Disabled" too, and `mori setup` does not help it.
    dead = {d for d in status if status[d] != "Enabled" or cnp[d] == "unknown"}
    dead = {d for d in dead if h.registers()[0].get(d)}
    for d in dead:
        del status[d], cnp[d]
    off = [d for d, s in status.items() if s != "Enabled"]
    h.add(
        "dcqcn.enabled",
        "fail" if off else "pass",
        (
            f"DCQCN is not enabled: {names(off)}"
            if off
            else "DCQCN is enabled on every NIC"
        ),
        {"status": by_value(status)},
        next=SETUP if off else None,
    )
    ev = {"cnp_dscp": by_value(cnp)}
    if len(set(cnp.values())) > 1 or "unknown" in cnp.values():
        h.add(
            "dcqcn.cnp_dscp",
            "fail",
            "the CNP DSCP differs between NICs or is not set",
            ev,
            next=SETUP,
        )
    elif cnp:
        h.facts["cnp_dscp"] = next(iter(cnp.values()))
        h.add("dcqcn.cnp_dscp", "pass", f"CNP DSCP {h.facts['cnp_dscp']}")
    for cid in check_dcqcn.ids if dead else ():
        if h.checks.get(cid, {}).get("status") != "fail":
            h.add(cid, "blocked", f"unknown on {names(dead)}, which takes no commands")
            h.checks[cid]["blocked_by"] = ["rdma.register"]


# ---------------------------------------------------------------- perftest


@reports("perftest.present", "perftest.rocm")
def check_perftest(h):
    prefix = os.environ.get(
        "MORI_PERFTEST_PREFIX", os.path.expanduser("~/.local/mori-perftest")
    )
    own = os.path.join(prefix, "bin", "ib_write_bw")
    tool = own if os.access(own, os.X_OK) else which("ib_write_bw")
    if not tool:
        h.add(
            "perftest.present",
            "warn",
            "ib_write_bw is not installed: neither connectivity nor bandwidth can be tested",
            next={
                "note": "install perftest; a distribution package is enough for rdma.connect",
                "run_by": "human",
            },
        )
        h.skip(["perftest.rocm"], "no_perftest", "no perftest to look at")
        return
    h.facts["perftest"] = tool
    h.add("perftest.present", "pass", tool)
    if "--use_rocm" in run([tool, "--help"])[1]:
        h.add("perftest.rocm", "pass", "perftest can use GPU memory")
    else:
        h.add(
            "perftest.rocm",
            "warn",
            "perftest has no ROCm support: GPU-memory bandwidth cannot be tested",
            next={"note": "build linux-rdma/perftest with --enable-rocm"},
        )


# ---------------------------------------------------------------- the result of one host


ON_REQUEST = "qos.in_use"  # several seconds of CPU when a job has many connections
TRAFFIC = ("bw.intra", "bw.inter", "rdma.atomic", "latency.inter")
NIC_CHECKS = ("nic.firmware", "nic.driver", "nic.idle", "rdma.", "qos.", "dcqcn.")


def verdict(checks):
    have = {c["status"] for c in checks}
    if "fail" in have:
        return "fail"
    if have & {"skipped", "blocked"}:
        return "incomplete"
    return "warn" if "warn" in have else "pass"


def selected(only):
    ids = [*IDS, "nic.present", *TRAFFIC]
    if not only:
        return ids
    out = []
    for want in only:
        hit = [i for i in ids if i == want or i.startswith(want + ".")]
        if not hit:
            raise ValueError(f"unknown check '{want}'; known: {', '.join(sorted(ids))}")
        out += hit
    return out


def probe(only=None, qps=False):
    wanted = selected(only)
    qps = qps or ON_REQUEST in (only or [])
    h = Host()
    h.facts["nics"] = len(h.devs)
    if h.devs:
        h.add("nic.present", "pass", f"{len(h.devs)} AINIC RDMA devices")
    else:
        h.add(
            "nic.present",
            "fail",
            "no AINIC RDMA device (only AINIC is supported here; see `mori check`)",
        )
    for fn in dict.fromkeys(IDS[i] for i in wanted if i in IDS):
        if fn is check_qps and not qps:
            h.add(
                ON_REQUEST,
                "not_run",
                "class of the open connections: run it while the job runs",
                reason="on_request",
                next={
                    "cmd": f"mori check --json --only {ON_REQUEST}",
                    "run_by": "agent",
                    "requires": ["mori"],
                },
            )
            continue
        if not h.devs and fn.ids[0].startswith(NIC_CHECKS) and fn is not check_driver:
            h.skip(fn.ids, "no_nic", "no AINIC RDMA device")
            continue
        try:
            fn(h)
        except Exception as exc:  # one broken check must not hide the others
            h.skip(fn.ids, "internal_error", f"{type(exc).__name__}: {exc}")
    for i in TRAFFIC:
        h.add(
            i,
            "not_run",
            "needs traffic: `mori check [PEER] --json --traffic`",
            reason="needs_traffic",
        )
    host = socket.gethostname()
    checks = place(by_status([h.checks[i] for i in sorted(set(wanted))]), host)
    return {
        "schema": SCHEMA,
        "host": host,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "as_root": os.geteuid() == 0,
        "verdict": verdict(checks),
        "checks": checks,
        "facts": {k: v for k, v in h.facts.items() if v not in (None, {})},
    }


ORDER = ("fail", "blocked", "skipped", "warn", "not_run", "pass")


def by_status(checks):
    return sorted(checks, key=lambda c: ORDER.index(c["status"]))


def place(checks, host):
    """Name the host every command is meant for (next.exec_on): run elsewhere, `mori setup`
    configures the wrong machine."""

    def placed(c):
        return {**c, "next": {**c["next"], "exec_on": host}}

    return [placed(c) if "cmd" in c.get("next", {}) else c for c in checks]


def busy(res):
    """Who a traffic test on this host would disturb; empty: nobody was seen."""
    users = res["facts"].get("gpu_users")
    out = [f"{names(users)} on the GPUs"] if users else []
    if max(res["facts"].get("rdma_gbps", {}).values(), default=0) >= 1:
        out.append("RDMA traffic")
    return f"{' and '.join(out)} of {res['host']}" if out else ""


def print_checks(checks, indent=""):
    said = []
    for c in by_status(checks):
        print(f"{indent}[{c['status']:<7}] {c['id']:<20} {c['summary']}")
        nxt = c.get("next") or {}
        if c["status"] in ("fail", "warn", "skipped") and nxt not in said:
            said.append(nxt)
            for k, v in (nxt.get("env") or {}).items():
                print(f"{indent}{'':10}{'':20}  env: {k}={v}")
            if "cmd" in nxt:
                where = f" on {nxt['exec_on']}" if nxt.get("exec_on") else ""
                how = RUN_BY.get(nxt.get("run_by"), RUN_BY["human"])
                print(f"{indent}{'':10}{'':20}  run{where} ({how}): {nxt['cmd']}")
            if "note" in nxt:
                print(f"{indent}{'':10}{'':20}  note: {nxt['note']}")


# kind -> (exit status, meaning). 1 and 3 are results, not errors.
ERRORS = {
    "usage": (2, "wrong arguments"),
    "unknown_check": (2, "--only names a check that does not exist"),
    "bad_file": (2, "a --from-json file cannot be read or is not a check result"),
    "cannot_write": (2, "the output exists already or cannot be written"),
    "confirmation_required": (
        2,
        "nothing was started: --yes says that the hosts' users agreed to a traffic test, "
        "or were told of a recording",
    ),
    "no_recorder": (2, "the ainic-netmon binary was not found"),
    "host_failed": (4, "a host could not be reached or recorded; see details"),
    "no_summary": (4, "recorded, and the files are kept, but summarizing them failed"),
    "internal": (5, "a bug in the tool; the traceback is on stderr"),
}


class Parser(argparse.ArgumentParser):
    """With --json, errors are one JSON object on the last line of stderr."""

    as_json = False

    def __init__(self, **kw):
        super().__init__(allow_abbrev=False, **kw)

    def run(self, body, argv=None):
        argv = sys.argv[1:] if argv is None else argv
        self.as_json = "--json" in argv and not sys.stdout.isatty()
        args = self.parse_args(argv)
        try:
            return body(args, self)
        except Exception as exc:
            traceback.print_exc()
            return self.fail("internal", f"{type(exc).__name__}: {exc}")

    def fail(self, kind, message, hint=None, details=None):
        """Report the error and return its exit status."""
        if self.as_json:
            err = {"kind": kind, "message": message, "hint": hint, "details": details}
            err = {k: v for k, v in err.items() if v}
            print(json.dumps({"error": err}), file=sys.stderr)
        else:
            if kind == "usage":
                self.print_usage(sys.stderr)
            print(f"{self.prog}: error: {message}", file=sys.stderr)
            if hint:
                print(hint, file=sys.stderr)
        return ERRORS[kind][0]

    def confirm(self, yes, refused, details=None, hint=None):
        """None when the user agrees, else the exit status. hint: what to do instead of
        repeating with --yes at once."""
        hint = hint or "Ask the users of the hosts, then repeat with --yes."
        if yes:
            return None
        if sys.stdin.isatty():
            print("Go on? [y/N] ", end="", file=sys.stderr, flush=True)
            if sys.stdin.readline().strip().lower() == "y":
                return None
            hint = None
        return self.fail("confirmation_required", refused, hint, details)

    def error(self, message, kind="usage", hint=None):
        sys.exit(self.fail(kind, message, hint))


def pretty(res):
    """Indented JSON with the plain lists on one line."""
    return re.sub(
        r"\[\n\s*([^\[\]{}]*?)\n\s*\]",
        lambda m: "[" + re.sub(r"\n\s*", " ", m[1]) + "]",
        json.dumps(res, indent=2),
    )


def output(res, args, p, show):
    """JSON to a pipe; on a terminal the text, and the JSON in a file."""
    path = args.out
    if args.json and not path:
        if not sys.stdout.isatty():
            print(json.dumps(res))
            return
        name = time.strftime("mori-check-%Y%m%d-%H%M%S.json")
        path = os.path.join("." if os.access(".", os.W_OK) else "/tmp", name)
    if path:
        try:
            with open(path, "x") as fh:  # never overwrites
                fh.write(pretty(res) + "\n")
        except OSError as exc:
            p.error(f"cannot write the result: {exc}", "cannot_write")
    show()
    if path:
        print(f"\nFull result (JSON): {os.path.abspath(path)}")


def exit_status(res):
    return {"fail": 1, "incomplete": 3}.get(res["verdict"], 0)


# ================================================================ rdma.connect
# Can the RDMA NICs of two hosts reach each other? Every NIC of one host sends five 4 KB RDMA
# writes to every NIC of the other (ib_write_bw, host memory). This file runs on both hosts
# for it, over ssh: as `--serve` on one, as `--send` on the other.

MESSAGES, SIZE = 5, 4096
AT_ONCE = 16
PAIR_TIMEOUT = 8  # s; a pair without a path does not always report an error
LIFETIME = 90  # s; nothing started here outlives it
# ib_write_bw prints one of these after both sides have talked over TCP: the failure is RDMA's
RDMA_FAILED = re.compile("remote address|to RTR|to RTS")
# ... and one of these before any packet when its own NIC refuses, whatever the peer
NIC_FAILED = re.compile(
    r"\b(allocate|create) .*\b(MR|PD|CQs?|QP)\b|context for the device|set the link layer"
    "|QP to INIT",
    re.I,
)


# ---------------------------------------------------------------- on the two hosts


def listening():
    ports = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(f) as fh:
                rows = [line.split() for line in fh][1:]
        except OSError:
            continue
        ports |= {int(r[1].rsplit(":", 1)[1], 16) for r in rows if r[3] == "0A"}
    return ports


def reachable(addr):
    """`addr`, unless it is the loopback: ssh from this host to itself, as in the test of the
    way back (`mori check PEER THIS_HOST --no-local`), where its own name is 127.0.1.1. Then
    the address this host sends from by default, which the other host can reach."""
    try:
        if not ipaddress.ip_address(addr).is_loopback:
            return addr
    except ValueError:
        return addr  # localhost: not over ssh
    for family, far in (
        (socket.AF_INET, "192.0.2.1"),
        (socket.AF_INET6, "2001:db8::1"),
    ):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as s:
                s.connect((far, 9))  # looks up the route; nothing is sent
                return s.getsockname()[0]
        except OSError:
            pass
    return addr


def outcome(out, end, side):
    """[status, what it said] of an ib_write_bw that did not work, and `side` where its own
    NIC refused: 0 the sender's, 1 the receiver's. skipped: RDMA was not reached. end: what to
    say when it said nothing."""
    text = out.decode(errors="replace")
    lines = [x.strip() for x in text.splitlines() if x.strip(" -*")]
    said = [
        x for x in lines if re.search("error|fail|couldn't|unable|incompat", x, re.I)
    ]
    first = (said or lines or [end])[0]
    if NIC_FAILED.search(first):
        return ["fail", first, side]
    if RDMA_FAILED.search(text):
        return ["fail", (said or [end])[0]]
    return ["skipped", first]


def serve(jobs):
    """One ib_write_bw server per job, until stdin closes. Prints where they listen, and at
    the end the outcome of each: why its NIC refused is not something the sender sees.
    """
    socks = [socket.socket() for _ in jobs]
    for s in socks:
        s.bind(("", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    addr = (os.environ.get("SSH_CONNECTION", "").split()[2:3] or ["localhost"])[0]
    addr = reachable(addr)
    over = ["--ipv6-addr"] if ":" in addr else []
    procs = [
        subprocess.Popen(
            [*job, *over, "-p", str(p)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for job, p in zip(jobs, ports)
    ]
    try:
        end = time.monotonic() + 10
        while time.monotonic() < end:
            up = listening()
            if all(n in up or p.poll() is not None for n, p in zip(ports, procs)):
                break
            time.sleep(0.1)
        up = listening()
        ports = [p if p in up else None for p in ports]
        print(json.dumps({"addr": [*over, addr], "ports": ports}), flush=True)
        select.select([0], [], [], LIFETIME)
        said = []
        for p in procs:
            os.set_blocking(p.stdout.fileno(), False)  # it may still run
            said.append(outcome(p.stdout.read() or b"", "the server did not start", 1))
        print(json.dumps({"results": said}), flush=True)
    finally:
        for p in procs:
            p.kill()


def send(jobs):
    """Run the clients; print the outcome of each."""

    def one(job):
        try:
            p = subprocess.run(
                ["stdbuf", "-oL", *job],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=PAIR_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            return outcome(exc.stdout or b"", f"no answer within {PAIR_TIMEOUT} s", 0)
        if p.returncode == 0:
            return ["pass", ""]
        return outcome(p.stdout, f"exit {p.returncode}", 0)

    with ThreadPoolExecutor(AT_ONCE) as pool:
        print(json.dumps({"results": list(pool.map(one, jobs))}), flush=True)


# ---------------------------------------------------------------- from this host


class Remote:
    """This file, running as `role` on target (None: this host); answer(): its next JSON line."""

    def __init__(self, target, ssh, role, jobs):
        with open(__file__, "rb") as fh:
            src = fh.read()
        # stdin stays open after the source: closing it ends `serve`
        boot = f"import sys; exec(sys.stdin.buffer.read({len(src)}))"
        args = ["-c", boot, "--" + role, json.dumps(jobs)]
        if target is None:
            cmd = [sys.executable, *args]
        else:
            remote = " ".join(shlex.quote(a) for a in ["python3", *args])
            cmd = ["ssh", *ssh, "--", target, remote]
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.timer = threading.Timer(LIFETIME, self.p.kill)
        self.timer.start()
        try:
            self.p.stdin.write(src)
            self.p.stdin.flush()
        except OSError:
            pass  # ssh is gone; answer() reports it

    def answer(self, last=False):
        if last:
            self.p.stdin.close()  # ends `serve`
        for line in self.p.stdout:  # a login banner may come first
            if line.startswith((b'{"addr"', b'{"results"')):
                return json.loads(line)
        raise OSError("the test did not start")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.timer.cancel()
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()


def test_pair(a, b, ssh):
    """a, b: (target, facts). {(NIC of a, NIC of b): an outcome()}."""

    def job(facts, nic):
        out = [facts["perftest"], "-d", nic, "-x", str(facts["rdma_nics"][nic])]
        out += ["-n", str(MESSAGES), "-s", str(SIZE), "-F"]
        if ":ffff:" not in facts["gids"][nic]:
            out += ["--ipv6"]
        if facts.get("sl") is not None:
            out += ["-S", str(facts["sl"])]
        if facts.get("tc") is not None:
            out += [f"--tclass={facts['tc']}"]
        return out

    pairs = [(x, y) for x in a[1]["rdma_nics"] for y in b[1]["rdma_nics"]]
    with Remote(b[0], ssh, "serve", [job(b[1], y) for _, y in pairs]) as server:
        up = server.answer()
        go = [(p, port) for p, port in zip(pairs, up["ports"]) if port]
        jobs = [[*job(a[1], p[0]), "-p", str(port), *up["addr"]] for p, port in go]
        with Remote(a[0], ssh, "send", jobs) as client:
            sent = dict(zip([p for p, _ in go], client.answer()["results"]))
        got = dict(zip(pairs, server.answer(last=True)["results"]))
    # of a receiver whose own NIC refused, the sender only sees that it went away
    return {p: got[p] if p not in sent or got[p][2:] else sent[p] for p in pairs}


def rails(pairs):
    """Of the pairs (NIC of one host, NIC of the other), those of the same number. By name: a
    NIC that is down is in no pair, and must not shift the ones after it. In order where the
    hosts name their NICs differently."""
    left, right = (list(dict.fromkeys(p[i] for p in pairs)) for i in (0, 1))
    return [(x, x) for x in left if x in right] or list(zip(left, right))


def failed_nics(works, bad, same):
    """{(0, NIC of the one host), (1, NIC of the other)}: those that work in no pair; same: the
    rails(). If nothing else works, as on a rail-only network, only a NIC's rail tells.
    """
    if works <= same:
        bad = bad & same
    works, bad = ({(i, p[i]) for p in pairs for i in (0, 1)} for pairs in (works, bad))
    return bad - works


def judge_connect(a, b, results):
    """(status, summary) of one pair of hosts; results: from test_pair()."""
    works, bad, unknown = (
        {p for p, r in results.items() if r[0] == status}
        for status in ("pass", "fail", "skipped")
    )
    n, same = len(results), set(rails(results))
    if unknown and not bad:
        why = next(r[1] for r in results.values() if r[0] == "skipped")
        text = f"{a} -> {b}: {len(unknown)} of {n} NIC pairs could not be tested: {why}"
        return "skipped", text
    if not bad:
        return "pass", f"{a} -> {b}: all {n} NIC pairs work"
    if len(bad) == n:
        return "fail", f"no NIC of {a} reaches a NIC of {b} over RDMA"
    also = f"; {len(unknown)} could not be tested" if unknown else ""
    dead = failed_nics(works, bad, same)
    if dead or bad & same or not works:
        text = f"{a} -> {b}: {len(bad)} of {n} NIC pairs do not work"
        if dead:
            ends = (f"{nic} of {(a, b)[i]}" for i, nic in sorted(dead))
            text += f"; every pair with {', '.join(ends)}"
        elif bad & same:
            text += f", among them {names(f'{x} -> {y}' for x, y in bad & same)}"
        return "fail", text + also
    text = f"{a} -> {b}: NICs of the same number work"
    text += " as far as tested" if unknown & same else ""
    text += f", {len(bad)} of {n - len(same)} other pairs do not"
    if works <= same:
        text += " (looks like a rail-only network: MORI-EP v1 does not support it)"
    return "warn", text + also


def route(a, b, facts_a, facts_b, results):
    """What to look at next: the route of one pair that does not work, or the NICs that
    fail by themselves."""
    bad = [p for p, r in results.items() if r[0] == "fail" and not r[2:]]
    if not bad:
        own = {f"{p[r[2]]} of {(a, b)[r[2]]}" for p, r in results.items() if r[2:]}
        text = f"{names(own)} failed before any packet was sent: not the network. See "
        return {"note": text + "rdma.register and host.memlock of that host"}
    x, y = next((p for p in rails(results) if p in bad), bad[0])
    ips = [ipaddress.ip_address(f["gids"][n]) for f, n in ((facts_a, x), (facts_b, y))]
    src, dst = (getattr(ip, "ipv4_mapped", None) or ip for ip in ips)
    return {
        "cmd": f"ip route get {dst} from {src}",
        "run_by": "agent",
        "exec_on": a,
        "note": f"on {a} ({x} -> {y}); on {b}: ip route get {src} from {dst}. It must leave "
        "through that NIC's own interface; if it does, the MTU and the switch ports",
    }


def connect(hosts, ssh):
    """The check `rdma.connect`; hosts: [(name, ssh target or None, facts or None)].
    None: fewer than two hosts answered."""
    c = {"id": "rdma.connect"}
    hosts = [h for h in hosts if h[2]]
    if len(hosts) < 2:
        return None
    no_nic = [n for n, _, facts in hosts if not facts.get("rdma_nics")]
    if no_nic:
        c.update(status="blocked", summary=f"no usable NIC on {', '.join(no_nic)}")
        c["blocked_by"] = [f"{n}:rdma.gid" for n in no_nic]
        return c
    no_tool = [n for n, _, facts in hosts if not facts.get("perftest")]
    if no_tool:
        text = f"needs ib_write_bw (perftest) on {', '.join(no_tool)}"
        c.update(status="skipped", summary=text, reason="no_perftest")
        c["next"] = {
            "note": f"install perftest on {', '.join(no_tool)}: a distribution package is "
            "enough. Then repeat the check",
            "run_by": "human",
        }
        return c
    found, evidence = [], []
    for i, (a, target_a, facts_a) in enumerate(hosts):
        for b, target_b, facts_b in hosts[i + 1 :]:
            try:
                results = test_pair((target_a, facts_a), (target_b, facts_b), ssh)
            except (OSError, ValueError) as exc:
                found.append(("skipped", f"{a} -> {b}: {exc}"))
                continue
            found.append(judge_connect(a, b, results))
            e = {"from": a, "to": b, "pass": 0}
            for (x, y), (status, said, *_) in results.items():
                if status == "pass":
                    e["pass"] += 1
                else:
                    same = e.setdefault(status, {}).setdefault(said, [])
                    same.append(f"{x} -> {y}")
            evidence.append(e)
            if found[-1][0] in ("fail", "warn"):
                pair = route(a, b, facts_a, facts_b, results)
                c.setdefault("next", pair)
    status = min((f[0] for f in found), key=ORDER.index)
    worst = [f for f in found if f[0] == status]
    c.update(status=status, summary="; ".join(f[1] for f in worst))
    if status != "pass":
        c["evidence"] = {"messages": MESSAGES, "bytes": SIZE, "pairs": evidence}
    if status == "skipped":
        c["reason"] = "test_failed"
    return c


# ================================================================ traffic
# `mori check [PEER] --json --traffic`: also bandwidth, latency and atomics. Runs env_check.sh,
# which saturates the NICs for minutes, and turns the numbers it writes to
# $MORI_CHECK_RESULTS into checks. Needs the consent of the hosts' users.

SCRIPT = HERE and os.path.join(HERE, "env_check.sh")
TRAFFIC_TIMEOUT = 1800
# the title env_check.sh gives a table -> (check, what was measured)
TABLES = {
    "intra-node BW": ("bw.intra", "host"),
    "inter-node BW": ("bw.inter", "host"),
    "inter-node BW GPU memory": ("bw.inter", "gpu_mesh"),
    "inter-node BW GPU memory serial": ("bw.inter", "gpu"),
    "inter-node latency": ("latency.inter", "host"),
    "atomic host": ("rdma.atomic", "host"),
    "atomic gpu": ("rdma.atomic", "gpu"),
}


def run_tests(peer, user, gpu, echo):
    """(rows, failures, note): {(check, what): [(from, to, value, limit)]}, the [FAIL] lines."""
    fails, rows, note = [], {}, ""
    # --yes: measure() has asked; the script has no terminal here and would stop
    cmd = ["bash", str(SCRIPT), "--yes", *([] if gpu else ["--no-gpu-mem"])]
    with tempfile.NamedTemporaryFile("r", prefix="mori-check-") as results:
        env = {**os.environ, "MORI_CHECK_RESULTS": results.name}
        if user:
            env["SSH_USER"] = user
        proc = subprocess.Popen(
            [*cmd, *([peer] if peer else [])],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # no terminal: sudo must not ask for a password
        )
        timer = threading.Timer(TRAFFIC_TIMEOUT, os.killpg, (proc.pid, signal.SIGTERM))
        timer.start()
        try:
            for raw in proc.stdout:
                line = re.sub(r"\x1b\[[\d;]*m", "", raw.decode(errors="replace"))
                echo(line.rstrip("\n"))
                if line.startswith("[FAIL]"):
                    fails.append(line[6:].strip())
                if "the meshes run with SL=" in line:
                    note = (
                        "; not in MORI's traffic class, which is unknown without nicctl"
                    )
        finally:
            timer.cancel()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            proc.wait()
        for line in results:
            title, *row = line.rstrip("\n").split("\t")
            if title in TABLES and len(row) == 4:
                rows.setdefault(TABLES[title], []).append(tuple(row))
    return rows, fails, note


def number(v):
    return float(v) if re.fullmatch(r"[0-9.]+", v) else None


def span(values, unit):
    lo, hi = min(values), max(values)
    return f"{lo:g} {unit}" if lo == hi else f"{lo:g} to {hi:g} {unit}"


def table_pairs(rows):
    """({pair: value}, [pairs that failed]) of a table; '-' is a NIC with itself."""
    good = {f"{a} -> {b}": number(v) for a, b, v, _ in rows if number(v) is not None}
    return good, [f"{a} -> {b}" for a, b, v, _ in rows if v == "x"]


SLOW = 0.8  # of what the other NICs reach at best
ENDS = ("from {}", "to {}")  # the two NICs of a pair, where both are of one host


def pair_ends(pair, ends):
    return [end.format(nic) for end, nic in zip(ends, pair.split(" -> "))]


def table_failed(rows, ends):
    """The failed_nics() of a table, named as in `ends`; without "from" and "to" if both."""
    works, bad = ({tuple(p.split(" -> ")) for p in x} for x in table_pairs(rows))
    dead = failed_nics(works, bad, set(rails([r[:2] for r in rows])))
    both = {nic for i, nic in dead if ends is ENDS and (1 - i, nic) in dead}
    return sorted(both | {ends[i].format(nic) for i, nic in dead if nic not in both})


def slow_nics(good, ends):
    """({NIC, named as in `ends`: its best pair}, the median of the NICs' best pairs): the
    NICs that are slow in every pair. A pair alone says nothing: pairs measured at once share
    NICs and switch ports, and between two hosts whose NICs all reached 390 Gb/s at best,
    some pairs came out at half of the median or less in 8 of 10 runs (up to 17 of 64 below
    0.8 of it). That only lowers a number: the best pair of a NIC is what it can do."""
    best = {}
    for pair, v in good.items():
        for nic in pair_ends(pair, ends):
            best[nic] = max(best.get(nic, 0), v)
    ref = statistics.median_high(best.values())  # of two halves, the faster one
    return {nic: v for nic, v in best.items() if v < SLOW * ref}, ref


def judge_mesh(cid, rows, unit, ends=ENDS):
    """A table measured with several pairs at once: who works, and which NIC fails or is slow
    in every pair. Not how fast a pair is."""
    good, bad = table_pairs(rows)
    if not good:
        return {"id": cid, "status": "fail", "summary": "no NIC pair works"}
    ev = {"pairs": len(good) + len(bad), "min": min(good.values())}
    ev.update(median=statistics.median(good.values()), max=max(good.values()))
    text = f"{len(good)} of {len(good) + len(bad)} NIC pairs work"
    text += f", {span(good.values(), unit)} with several at once"
    slow = {}
    if unit == "Gb/s":
        slow, ref = slow_nics(good, ends)
    else:  # latency has no rule yet: evidence only
        far = {p: v for p, v in good.items() if not 0.5 <= v / (ev["median"] or 1) <= 2}
        ev.update({"far_from_median": far} if far else {})
    if slow:
        ev.update(slow_nics=slow, nic_best_median=ref)
        text += f"; slow in every pair: {', '.join(slow)} "
        text += f"({span(slow.values(), unit)} at best, the other NICs {ref:g})"
    failed = table_failed(rows, ends)
    if failed:
        ev["failed_nics"] = failed
        text += f"; failed in every pair: {', '.join(failed)}"
    if bad:
        ev["failed"] = bad
    return {
        "id": cid,
        "status": "fail" if failed else "warn" if bad or slow else "pass",
        "summary": text,
        "evidence": {"unit": unit, **ev},
    }


def judge_bw(rows, gpu, ends):
    c = judge_mesh("bw.inter", rows["bw.inter", "host"], "Gb/s", ends)
    if "evidence" not in c:  # nothing works
        return c
    straight = [
        " -> ".join(p) for p in rails([r[:2] for r in rows["bw.inter", "host"]])
    ]
    broken = [x for x in c["evidence"].get("failed", []) if x in straight]
    if broken:
        c["status"] = "fail"
        c["summary"] += f"; NICs of the same number that fail: {', '.join(broken)}"
    serial = rows.get(("bw.inter", "gpu"), [])
    good, dead = table_pairs(serial)
    dead += [
        x
        for x in table_pairs(rows.get(("bw.inter", "gpu_mesh"), []))[1]
        if x not in dead
    ]
    dead = [x for x in dead if x not in c["evidence"].get("failed", [])]
    slow = {
        f"{a} -> {b}" for a, b, v, lim in serial if number(v) and number(v) < float(lim)
    }
    if good:
        c["evidence"]["gpu"] = good
        c["summary"] += f"; GPU memory, one at a time: {span(good.values(), 'Gb/s')}"
    if slow:
        c["status"] = "fail"
        c["summary"] += f", below {serial[0][3]}: {', '.join(sorted(slow))}"
    if dead:
        c["status"] = "fail"
        c["evidence"]["gpu_failed"] = dead
        c["summary"] += f"; works from host but not GPU memory: {', '.join(dead)}"
    if not serial:
        c["summary"] += "; GPU memory not tested"
        if gpu and c["status"] == "pass":
            c["status"] = "warn"
    return c


def judge_atomic(rows, gpu):
    host = {f"{a} -> {b}": v for a, b, v, _ in rows["rdma.atomic", "host"]}
    dev = {f"{a} -> {b}": v for a, b, v, _ in rows.get(("rdma.atomic", "gpu"), [])}
    bad = [x for x, v in host.items() if len(set(v.split("/"))) > 1]
    bad_gpu = [x for x, v in dev.items() if v == "fail"]
    c = {"id": "rdma.atomic", "status": "pass"}
    c["summary"] = f"atomics work on {len(host) - len(bad)} of {len(host)} NIC pairs"
    if bad or bad_gpu:
        c["status"] = "fail"
        c["evidence"] = {
            "runs_passed": {x: host[x] for x in bad},
            "gpu_failed": bad_gpu,
        }
        c["evidence"] = {k: v for k, v in c["evidence"].items() if v}
        if bad_gpu:
            c["summary"] += f"; into GPU memory they fail on {', '.join(bad_gpu)}"
        c["next"] = {
            "env": {"MORI_EP_DISABLE_RDMA_ATOMICS": "1"},
            "note": "MORI-EP hangs on these NICs without it",
        }
    elif gpu and (not dev or "skip" in dev.values()):
        c["status"] = "warn"
        c["summary"] += "; GPU memory not tested" + (" on all of them" if dev else "")
    return c


def judge_traffic(rows, fails, note, wanted, gpu, ends=ENDS):
    """{check id: check} for the wanted ids; ends: how to name the two NICs of a pair
    between two hosts."""
    out = {}
    for cid in wanted:
        if (cid, "host") not in rows:
            why = f": {fails[-1]}" if fails else ""
            out[cid] = {
                "id": cid,
                "status": "skipped",
                "summary": "env_check.sh gave no result" + why,
                "reason": "test_failed",
            }
        elif cid == "bw.inter":
            out[cid] = judge_bw(rows, gpu, ends)
        elif cid == "rdma.atomic":
            out[cid] = judge_atomic(rows, gpu)
        elif cid == "latency.inter":
            out[cid] = judge_mesh(cid, rows[cid, "host"], "us", ends)
        else:
            out[cid] = judge_mesh(cid, rows[cid, "host"], "Gb/s")
        out[cid]["summary"] += note
    return out


def measure(args, p, who, local=None):
    """({check id: check}, None), or (None, exit status) without consent."""
    peer = args.peers[0] if args.peers else None
    print(
        f"This saturates the NICs of this host{f' and {peer}' if peer else ''} for minutes "
        f"and slows down any job there. {who or 'No job was seen.'}",
        file=sys.stderr,
    )
    rc = p.confirm(args.yes, "no traffic was sent", {"busy": who} if who else None)
    if rc:
        return None, rc
    tty = sys.stdout.isatty()

    def echo(line):
        if tty:
            print(line)
        elif line.startswith("==="):
            print(line, file=sys.stderr)

    wanted = TRAFFIC if peer else ("bw.intra", "rdma.atomic")
    gpu = not args.no_gpu_mem
    ends = (f"{{}} of {local}", f"{{}} of {peer}") if local else ENDS
    rows = run_tests(peer, args.user, gpu, echo)
    return judge_traffic(*rows, wanted, gpu, ends), None


# ================================================================ several hosts
# `mori check PEER... --json`: this file runs here and, over ssh, on every peer (which needs
# python3 but not mori); then it reports what differs, and which NICs reach each other.
# Puts no load on the hosts and changes no configuration. It states facts; working out a
# cause that spans several of them is left to the reader (or the agent).

COMPARE_SCHEMA = "mori.compare/v1"
SSH_OPTS = (
    "-o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "
    "-o LogLevel=ERROR"
).split()
PROBE_TIMEOUT = 120

# fact -> (check id, what it is, status when hosts differ, the host's check it comes from)
COMPARED = {
    "nics": ("compare.nics", "number of AINIC NICs", "warn", "nic.present"),
    "firmware": ("compare.firmware", "AINIC firmware", "warn", "nic.firmware"),
    "ionic_driver": ("compare.driver", "ionic driver", "warn", "nic.driver"),
    "amdgpu": ("compare.amdgpu", "amdgpu driver", "warn", "gpu.access"),
    "kfd": ("compare.kfd", "/dev/kfd permissions", "warn", "gpu.access"),
    "pfc_no_drop": ("compare.pfc", "PFC no-drop priorities", "fail", "qos.pfc"),
    "sl": ("compare.sl", "RDMA service level", "fail", "qos.sl_tc"),
    "dscp": ("compare.dscp", "RoCE DSCP", "fail", "qos.sl_tc"),
    "cnp_dscp": ("compare.cnp_dscp", "CNP DSCP", "warn", "dcqcn.cnp_dscp"),
}
# No exec_on: which host is wrong depends on the switch, which cannot be read from a host.
QOS_FIX = {
    "cmd": "mori setup",
    "run_by": "confirm_config",
    "requires": ["mori"],
    "note": "only on the host that differs from the switch: ask which DSCP and priority "
    "the switch keeps lossless, set IONIC_ROCE_DSCP and IONIC_ROCE_PRIO in ~/.mori/mori.conf "
    "there first. `mori setup --dry-run` lists what it would write",
}
# Facts for the tool itself, or that a check of the host already gives
INTERNAL = ("rdma_nics", "perftest", "gpu_users")
# A failure of one of these makes a traffic test between the hosts meaningless.
TRAFFIC_NEEDS = (
    "ssh",
    "probe.local",
    "nic.",
    "rdma.",
    "qos.",
    "compare.pfc",
    "compare.sl",
    "compare.dscp",
    "compare.gid",
)


def ssh_error(rc, err):
    """(reason, summary) for a peer that gave no result."""
    err = err.strip()
    last = err.splitlines()[-1] if err else f"exit {rc}"
    if rc == 255:
        for pat, reason in (
            (r"Permission denied", "ssh_auth"),
            (r"Host key verification failed|IDENTIFICATION HAS CHANGED", "ssh_hostkey"),
            (r"Could not resolve", "ssh_dns"),
            (r"timed out|No route|refused|unreachable", "ssh_unreachable"),
        ):
            hit = [x for x in err.splitlines() if re.search(pat, x, re.I)]
            if hit:
                return reason, f"ssh failed: {hit[-1]}"
        return "ssh_failed", f"ssh failed: {last}"
    if rc == 127:
        return "no_python3", "logged in, but python3 is not installed there"
    if last.startswith('{"error"'):
        last = json.loads(last)["error"]["message"]
    return "probe_failed", f"logged in, but the check did not run: {last}"


def parse_probe(out):
    """The probe's JSON line; a login banner may come before it."""
    for line in reversed(out.splitlines()):
        if line.startswith('{"schema"'):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def run_probe(target, user=None, qps=False):
    """(result, None) or (None, (reason, summary)); target None is this host."""
    args = ["-", "--json"] + (["--qps"] if qps else [])
    if target is None:
        cmd = [sys.executable, *args]
    else:
        dest = f"{user}@{target}" if user else target
        remote = " ".join(shlex.quote(a) for a in ["python3", *args])
        cmd = ["ssh", *SSH_OPTS, "--", dest, remote]
    with open(__file__, "rb") as src:
        try:
            p = subprocess.run(
                cmd,
                stdin=src,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=PROBE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return None, ("timeout", f"no answer within {PROBE_TIMEOUT} s")
        except FileNotFoundError:
            return None, ("no_ssh", f"{cmd[0]} is not installed here")
    res = parse_probe(p.stdout.decode(errors="replace"))
    if res:
        return res, None
    return None, ssh_error(p.returncode, p.stderr.decode(errors="replace"))


def compare(hosts):
    """Cross-host checks from {name: probe result or None}."""
    out = []
    lost = [n for n, res in hosts.items() if not res]
    known = {n: res["facts"] for n, res in hosts.items() if res}
    if lost:
        out.append(
            {
                "id": "compare.hosts",
                "status": "blocked",
                "summary": f"nothing to compare with: {', '.join(lost)}",
                "blocked_by": [f"{n}:ssh" for n in lost],
            }
        )
    if len(known) < 2:
        return out
    for fact, (cid, what, bad, source) in COMPARED.items():
        values, unknown = {}, []
        for name, facts in known.items():
            v = facts.get(fact)
            if v is None:
                unknown.append(name)
            else:
                text = ", ".join(map(str, v)) if isinstance(v, list) else str(v)
                values.setdefault(text, []).append(name)
        c = {"id": cid, "status": "", "summary": "", "evidence": {fact: values}}
        if len(values) > 1:
            diff = "; ".join(f"{v} on {', '.join(w)}" for v, w in values.items())
            c.update(status=bad, summary=f"{what} differs: {diff}")
            if bad == "fail":
                c["next"] = QOS_FIX
        elif unknown:
            c.update(
                status="blocked",
                summary=f"{what} unknown on {', '.join(unknown)} (see its own checks)",
                blocked_by=[f"{n}:{source}" for n in unknown],
            )
        else:
            c.update(status="pass", summary=f"{what}: {next(iter(values))}")
            del c["evidence"]
        out.append(c)
    out.append(compare_gid(known))
    return out


def compare_gid(known):
    owner, clash, where = {}, {}, []
    for name, facts in known.items():
        for dev, gid in (facts.get("gids") or {}).items():
            first = owner.setdefault(gid, (name, f"{name}:{dev}"))
            if first[0] != name:
                clash.setdefault(gid, [first[1]]).append(f"{name}:{dev}")
                where += [h for h in (first[0], name) if h not in where]
    if clash:
        return {
            "id": "compare.gid",
            "status": "fail",
            "summary": f"the hosts use the same RDMA address: {', '.join(clash)}",
            "evidence": {"gid": clash},
            "next": {
                "cmd": "ip -br addr",
                "run_by": "agent",
                "exec_on": where[0],
                "note": f"and on {', '.join(where[1:])}",
            },
        }
    unknown = [n for n, facts in known.items() if not facts.get("gids")]
    if unknown:
        return {
            "id": "compare.gid",
            "status": "blocked",
            "summary": f"RDMA addresses unknown on {', '.join(unknown)}",
            "blocked_by": [f"{n}:rdma.gid" for n in unknown],
        }
    return {"id": "compare.gid", "status": "pass", "summary": "no shared RDMA address"}


def label(host, c):
    return f"{host}:{c['id']}" if host else c["id"]


def traffic_inter(hosts, checks, peers):
    """Not run here: say whether it makes sense to, and what to ask first."""
    needs = [
        (n, c)
        for n, c in checks
        if c["id"].startswith(TRAFFIC_NEEDS) and c["id"] != "nic.idle"
    ]
    blockers = [
        label(n, c)
        for n, c in needs
        if c["status"] == "fail" or c.get("reason") == "no_perftest"
    ]
    unknown = [
        label(n, c)
        for n, c in needs
        if c["status"] == "skipped" and not c["id"].startswith("compare.")
    ]
    unknown = [u for u in unknown if u not in blockers]
    also = f"; still unknown: {', '.join(unknown)}" if unknown else ""
    c = {"id": "traffic.inter"}
    if blockers:
        c.update(
            status="blocked",
            summary="needs these first: " + ", ".join(blockers) + also,
            blocked_by=blockers,
        )
        return c
    first = next(iter(hosts))
    note = (
        f"run it on {first}; saturates the NICs: ask everyone who uses the hosts first"
    )
    who = "; ".join(filter(None, (busy(r) for r in hosts.values() if r)))
    note += f"; {who}" if who else ""
    blind = [n for n, c in checks if c["id"] == "gpu.access" and c["status"] == "fail"]
    if blind:
        note += (
            f"; GPU memory cannot be tested without gpu.access on {', '.join(blind)}"
        )
    # It loads exec_on and the targets; started on another host, it tests that host instead.
    nxt = {
        "cmd": f"mori check {peers[0] if peers else 'PEER'} --json --traffic",
        "run_by": "ask_first",
        "exec_on": first,
        "targets": peers[:1],
        "requires": ["mori"],
        "note": note,
    }
    c.update(
        status="not_run",
        summary="bandwidth, latency and atomics were not tested" + also,
        reason="needs_traffic",
        next={k: v for k, v in nxt.items() if v},
    )
    return c


def connections(hosts):
    """{host: {peer: open connections}}; a peer that was not checked stays an address."""
    owner = {}
    for name, res in hosts.items():
        for gid in ((res or {}).get("facts", {}).get("gids") or {}).values():
            hi, lo = gid.split(":")[-2:]
            if ":ffff:" in gid:
                n = int(hi + lo, 16)
                owner[".".join(str(n >> s & 255) for s in (24, 16, 8, 0))] = name
    out = {}
    for name, res in hosts.items():
        for ip, n in ((res or {}).get("facts", {}).get("qp_peers") or {}).items():
            per = out.setdefault(name, {})
            per[owner.get(ip, ip)] = per.get(owner.get(ip, ip), 0) + n
    return out


def diagnose(results, peers, local=None, reach=None):
    """results: [(name, probe result or None, error or None)]; local: this host's name;
    reach: the check rdma.connect, if it ran."""
    hosts = {name: res for name, res, _ in results}
    per_host = {}
    for name, res, err in results:
        if res:
            # what needs traffic is said once, in traffic.inter; exec_on: as the host is named here
            checks = [c for c in res["checks"] if c["id"] not in TRAFFIC]
            per_host[name] = place(checks, name)
        else:
            cid = "probe.local" if name == local else "ssh"
            reason, summary = err
            per_host[name] = [
                {"id": cid, "status": "fail", "summary": summary, "reason": reason}
            ]
    cross = compare(hosts)
    if sum(map(bool, hosts.values())) > 1:
        untested = {
            "id": "rdma.connect",
            "status": "not_run",
            "summary": "whether the NICs reach each other was not tested",
            "reason": "saved_results",
        }
        cross.insert(0, reach or untested)
    flat = [(n, c) for n, cs in per_host.items() for c in cs]
    flat += [(None, c) for c in cross]
    cross.append(traffic_inter(hosts, flat, peers))
    flat.append((None, cross[-1]))  # a blocked traffic test is unknown too
    out = {
        "schema": COMPARE_SCHEMA,
        "verdict": verdict([c for _, c in flat]),
        "unchecked": unchecked(flat),
        "compare": cross,
        "hosts": {
            n: {
                "time_utc": (hosts[n] or {}).get("time_utc"),
                # as root, gpu.access and host.memlock say nothing about the job's user
                "as_root": (hosts[n] or {}).get("as_root"),
                "checks": cs,
                "facts": {
                    k: v
                    for k, v in (hosts[n] or {}).get("facts", {}).items()
                    if k not in INTERNAL
                },
            }
            for n, cs in per_host.items()
        },
    }
    per = connections(hosts)
    return {**out, "connections": per} if per else out


# shown also when they passed or did not run
SHOWN = ("rdma.connect", "traffic.inter", *TRAFFIC)
HEADLINE = {
    "fail": "problems found",
    "incomplete": "no failure found, but some checks could not run",
    "warn": "no failure found, with warnings",
    "pass": "configuration checks passed",
}


def print_text(res, verbose):
    print(f"Verdict: {res['verdict']} ({HEADLINE[res['verdict']]})")
    if res["unchecked"]:
        print(
            f"{len(res['unchecked'])} checks could not run: those results are unknown."
        )
    last = res["compare"][-1]["id"] == "traffic.inter"
    more = "bandwidth, transfers from GPU memory, " if last else ""
    print(f"Not tested: {more}the settings of the switches.")
    groups = [(n, h["checks"]) for n, h in res["hosts"].items()]
    for name, checks in [*groups, ("Between the hosts", res["compare"])]:
        hidden = () if verbose else ("pass", "not_run")
        show = [c for c in checks if c["status"] not in hidden or c["id"] in SHOWN]
        n_pass = sum(c["status"] == "pass" for c in checks)
        print(f"\n{name}: {n_pass} passed")
        print_checks(show, "  ")
    if res.get("connections"):
        print("\nOpen RDMA connections")
    for name, per in res.get("connections", {}).items():
        strangers = [p for p in per if p not in res["hosts"]]
        known = [f"{per[p]} to {p}" for p in per if p in res["hosts"]]
        if strangers:
            n = sum(per[p] for p in strangers)
            known.append(f"{n} to hosts not checked: {', '.join(sorted(strangers))}")
        print(f"  {name}: {'; '.join(known)}")


def add_traffic(res, results, local, args, p):
    """Measure, and put the results in place of traffic.inter; an exit status if refused."""
    who = "; ".join(filter(None, (busy(r) for _, r, _ in results if r)))
    found, rc = measure(args, p, who, local)
    if rc:
        return rc
    here = res["hosts"][local]
    here["checks"] = by_status([*here["checks"], found.pop("bw.intra")])
    for c in found.values():  # the NIC pairs are "NIC of this host -> NIC of the peer"
        c["summary"] = f"{local} -> {args.peers[0]}: {c['summary']}"
    bw = found["bw.inter"]
    if bw["status"] == "fail" or "slow_nics" in bw.get("evidence", {}):
        bw["next"] = {
            "cmd": f"mori check {local} --json --traffic",
            "run_by": "ask_first",
            "exec_on": args.peers[0],
            "targets": [local],
            "requires": ["mori"],
            "note": "the other direction, and that host's NICs among themselves (bw.intra): "
            "a NIC that is slow or fails every time is the cause, else the path between",
        }
    res["compare"][-1:] = found.values()
    checks = [(n, c) for n, h in res["hosts"].items() for c in h["checks"]]
    checks += [(None, c) for c in res["compare"]]
    res["verdict"] = verdict([c for _, c in checks])
    res["unchecked"] = unchecked(checks)
    return None


def unchecked(checks):
    return [label(n, c) for n, c in checks if c["status"] in ("skipped", "blocked")]


def load_result(file):
    with open(file) as fh:
        res = json.load(fh)
    if res.get("schema") != SCHEMA:
        raise ValueError(f"{file}: not a {SCHEMA} file")
    return res


def body_hosts(args, p):
    """The part of `mori check --json` for more than one host; p: its parser."""
    if args.peers and args.from_json:
        p.error("give either PEER... or --from-json FILE...")
    if args.only:
        p.error("--only covers this host only; leave it out to compare hosts")
    if any(x.startswith("-") for x in args.peers):
        p.error("a peer name cannot start with '-'")

    local = reach = None
    if args.from_json:
        try:
            saved = [load_result(f) for f in args.from_json]
        except (OSError, ValueError, AttributeError) as exc:
            p.error(str(exc), "bad_file")
        results = [(r["host"], r, None) for r in saved]
        peers = [r["host"] for r in saved[1:]]
    else:
        peers = list(dict.fromkeys(args.peers))
        targets = peers if args.no_local else [None, *peers]
        with ThreadPoolExecutor(8) as pool:
            done = list(pool.map(lambda t: run_probe(t, args.user, args.qps), targets))
        if not args.no_local:
            local = done[0][0]["host"] if done[0][0] else "this host"
        results = [(t or local, *r) for t, r in zip(targets, done)]
        peers = peers[args.no_local :]
    real = [res["host"] for _, res, _ in results if res]
    if len(set(real)) != len(real):
        p.error("the same host is given twice (this host is included by default)")

    if not args.from_json:
        ssh = SSH_OPTS + (["-l", args.user] if args.user else [])
        both = zip(results, targets)
        reach = connect(
            [(name, t, res and res["facts"]) for (name, res, _), t in both], ssh
        )
    res = diagnose(results, peers, local, reach)
    if args.traffic and res["compare"][-1]["status"] == "not_run":
        rc = add_traffic(res, results, local, args, p)
        if rc:
            return rc
    output(res, args, p, lambda: print_text(res, args.verbose))
    return exit_status(res)


# ================================================================ record
# `mori record PEER...`: record the NIC counters of several hosts at the same time.

RECORD_HELP = (
    "Copies ainic-netmon to every host over ssh, records, brings the files back, removes what "
    "it copied, and prints `ainic-netmon-report summary`. Sends no traffic and changes no "
    "configuration, but polls the NIC firmware about 500 times per second and NIC: it says so "
    "and, without a terminal to ask, stops unless --yes is given (the users of the hosts have "
    "been told)."
)
MAX_SECONDS = 600
# --yes: body() has asked already, and over ssh the recorder has nobody to ask
RECORD_SCRIPT = """set -e
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
cat >"$d/ainic-netmon"; chmod +x "$d/ainic-netmon"
"$d/ainic-netmon" record -q -o "$d/rec" -d {seconds}s --host-id "$(hostname -s)" --yes >&2
echo; echo __TAR__
tar -C "$d/rec" -cf - ."""


def command(target, user, script):
    """Run a bash script on a host; target None is this one."""
    if target is None:
        return ["bash", "-c", script]
    dest = f"{user}@{target}" if user else target
    return ["ssh", *SSH_OPTS, "--", dest, "bash -c " + shlex.quote(script)]


RUNNING_TIMEOUT = 30  # s; `ps` can hang on a process that hangs in its driver
RUNNING_SCRIPT = """echo; echo "boot_id $(cat /proc/sys/kernel/random/boot_id)"
ps -eo user:32=,args= | grep '[a]inic-netmon record' || :"""


def running(target, user):
    """(which machine it is, recorders already running there, None) or (None, [], why the host
    is not reachable)."""
    try:
        p = subprocess.run(
            command(target, user, RUNNING_SCRIPT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=RUNNING_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return None, [], f"no answer within {RUNNING_TIMEOUT} s"
    if p.returncode:
        return None, [], ssh_error(p.returncode, p.stderr.decode(errors="replace"))[1]
    # a login banner may come first
    said = p.stdout.decode(errors="replace").partition("\nboot_id ")[2]
    boot, _, recorders = said.partition("\n")
    return boot, recorders.splitlines(), None


def record(target, user, binary, seconds, out):
    """None, or why it failed. The files end up in `out`."""
    # not with_suffix: it would give 10.0.0.1 and 10.0.0.2 one file, 10.0.0.tar
    tar = out.with_name(out.name + ".tar")
    with open(binary, "rb") as src, open(tar, "wb") as dst:
        try:
            p = subprocess.run(
                command(target, user, RECORD_SCRIPT.format(seconds=seconds)),
                stdin=src,
                stdout=dst,
                stderr=subprocess.PIPE,
                timeout=seconds + 120,
            )
            err = p.stderr.decode(errors="replace").strip()
            why = err or f"exit {p.returncode}" if p.returncode else None
        except subprocess.TimeoutExpired:
            why = "no answer in time"
    if why is None:
        out.mkdir()
        try:
            with open(tar, "rb") as src:
                for line in src:  # a login banner may come first
                    if line == b"__TAR__\n":
                        break
                with tarfile.open(fileobj=src, mode="r|") as t:
                    for m in t:
                        if m.isfile():  # a flat directory: never write outside `out`
                            data = t.extractfile(m).read()
                            (out / os.path.basename(m.name)).write_bytes(data)
        except tarfile.TarError as exc:
            why = f"unreadable reply: {exc}"
    tar.unlink()
    return why


def duration(text):
    m = re.fullmatch(r"(\d+)(s|m)?", text)
    seconds = int(m.group(1)) * (60 if m.group(2) == "m" else 1) if m else 0
    if not 1 <= seconds <= MAX_SECONDS:
        raise argparse.ArgumentTypeError(f"1s to {MAX_SECONDS}s, e.g. 30s")
    return seconds


def source_report(argv):
    tool = os.path.join(HERE, "netmon", "report", "ainic_netmon_report.py")
    return subprocess.run([sys.executable, tool, *argv]).returncode


def failed(p, lost):
    text = "; ".join(f"{n}: {w}" for n, w in lost.items())
    return p.fail("host_failed", f"not recorded: {text}", details={"hosts": lost})


def record_parser(binary=None):
    p = Parser(
        prog="mori record",
        description=RECORD_HELP,
        epilog="Exit status: 0 recorded, 2 usage or not confirmed, 4 a host or the summary failed, "
        "5 internal error.",
    )
    p.add_argument("peers", nargs="*", metavar="PEER", help="hosts to reach over ssh")
    p.add_argument("--no-local", action="store_true", help="only the PEERs")
    p.add_argument("--user", help="ssh user (default: ssh's own)")
    p.add_argument("-d", "--duration", type=duration, default=30, help="default: 30s")
    p.add_argument("-o", "--out", type=Path, help="default: ./netmon-<time>")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.add_argument(
        "--yes",
        action="store_true",
        help="do not ask: the users of the hosts have been told",
    )
    p.add_argument("--binary", type=Path, default=binary, help="ainic-netmon to copy")
    return p


def record_body(args, p, report):
    targets = list(dict.fromkeys(args.peers))
    if any(t.startswith("-") for t in targets):
        p.error("a peer name cannot start with '-'")
    if not args.no_local:
        targets.insert(0, None)
    if not targets:
        p.error("no host to record")
    # Each host's recording gets a directory of this name.
    folders = [t or os.uname().nodename.split(".")[0] for t in targets]
    if len(set(folders)) != len(folders):
        p.error("the same host is given twice (this host is included by default)")
    if not args.binary or not args.binary.is_file():
        p.error(
            "no ainic-netmon here",
            "no_recorder",
            "Build tools/netmon and pass the binary with --binary.",
        )

    say = lambda text: print(text, file=sys.stderr)  # noqa: E731  stdout is the summary
    name = {t: t or "this host" for t in targets}
    with ThreadPoolExecutor(16) as pool:
        found = list(pool.map(lambda t: running(t, args.user), targets))
        lost, machines = {}, {}
        for t, (boot, procs, why) in zip(targets, found):
            if why:
                lost[name[t]] = why
            elif boot:
                machines.setdefault(boot, []).append(name[t])
            for line in procs:
                say(f"{name[t]}: already being recorded: {' '.join(line.split())}")
        if lost:
            return failed(p, lost)
        twice = [" = ".join(who) for who in machines.values() if len(who) > 1]
        if twice:
            p.error(
                f"the same host is given twice: {'; '.join(twice)} (this host is included by "
                "default)"
            )
        say(
            f"Record {', '.join(name.values())} for {args.duration} s. No traffic, but about "
            "500 firmware requests per second and NIC; the effect on a running job is not measured."
        )
        rc = p.confirm(
            args.yes,
            "not recorded",
            hint="Tell the user what this does to the hosts, then repeat with --yes.",
        )
        if rc:
            return rc

        out = args.out or Path(time.strftime("netmon-%Y%m%d-%H%M%S"))
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            p.error(str(exc), "cannot_write")
        dirs = [out / f for f in folders]
        if any(d.exists() for d in dirs):
            p.error(f"{out} already has a recording", "cannot_write")
        why = list(
            pool.map(
                lambda x: record(x[0], args.user, args.binary, args.duration, x[1]),
                zip(targets, dirs),
            )
        )
    good, bad = [str(d) for d, w in zip(dirs, why) if not w], None
    if good:
        say(f"Recordings: {' '.join(good)}")
        try:
            bad = report(["summary", *good, *(["--json"] if args.json else [])])
        except SystemExit as exc:  # the report tool refuses a recording
            bad = exc.code
    lost = {name[t]: w for t, w in zip(targets, why) if w}
    if isinstance(bad, str):
        say(bad)
    if lost:
        return failed(p, lost)
    if bad:
        text = f"recorded, but not summarized: {' '.join(good)}"
        return p.fail("no_summary", text, details={"recordings": good})
    return 0


def record_main(argv=None, binary=None, report=source_report):
    return record_parser(binary).run(lambda args, p: record_body(args, p, report), argv)


# ================================================================ schema
# `mori schema [COMMAND]`: what the commands accept, print and return, as JSON. The document
# follows clispec v0.2 (https://clispec.dev/spec/v0.2/). The options come from the parsers
# themselves. Only `check --json` and `record` are described in full.


def field(name, type_, description):
    return {"name": name, "type": type_, "description": description}


CHECK_FIELDS = [
    field(
        "schema", "string", "mori.check/v1; with peers or --from-json mori.compare/v1"
    ),
    field("verdict", "string", "fail | incomplete | warn | pass"),
    field(
        "checks",
        "object[]",
        "id, status (pass | warn | fail | skipped | not_run | blocked), summary; optional "
        "evidence (on a pass only measured numbers), reason, blocked_by, next",
    ),
    field(
        "checks[].next",
        "object",
        "a suggestion: env (for the job to set, also on a pass), note, cmd. With a cmd also "
        "run_by; exec_on, the host to run it on, named as in hosts (missing: the tool cannot "
        "tell which host, ask); targets, the other hosts it acts on; requires, the commands "
        "exec_on must have. A note with run_by human: only a person can do it",
    ),
    field(
        "checks[].evidence",
        "object",
        "the facts behind the status; differs per check. A NIC pair reads 'NIC of the host "
        "the test ran on -> NIC of the peer'",
    ),
    field(
        "checks[].next.run_by",
        "string",
        " | ".join(f"{k} ({v})" for k, v in RUN_BY.items())
        + ". Values are only added: read one you do not know as human",
    ),
    field("facts", "object", "versions, QoS values and addresses of the host"),
    field("host", "string", "one host only"),
    field("time_utc", "string", "one host only"),
    field(
        "as_root",
        "boolean",
        "one host only, and in hosts: the check ran as root, so gpu.access and host.memlock "
        "say nothing about the job's user",
    ),
    field("hosts", "object", "compare: {host: {time_utc, as_root, checks, facts}}"),
    field(
        "compare",
        "object[]",
        "compare: the checks between the hosts. rdma.connect, compare.*, and traffic.inter: "
        "whether a traffic test makes sense; --traffic puts its results in its place",
    ),
    field(
        "unchecked",
        "string[]",
        "compare: every host:check that is skipped or blocked, its result unknown",
    ),
    field("connections", "object", "compare, with --qps: {host: {peer: count}}"),
]
RECORD_FIELDS = [
    field("schema", "string", "netmon.summary/v1"),
    field(
        "recordings", "object[]", "per host: NICs with rates, totals and flags; events"
    ),
]
# `mori setup` is python/mori/cli.py and env_setup.sh: there is no parser to read these from.
SETUP_ARGS = [
    {
        "name": "--config",
        "type": "path",
        "required": False,
        "description": "AINIC QoS values (default: ~/.mori/mori.conf, created from a template)",
    },
    {
        "name": "--path",
        "type": "boolean",
        "required": False,
        "description": "only print the path of env_setup.sh, for `source $(mori setup --path)`",
    },
]


def options(p):
    out = []
    for a in p._actions:
        if isinstance(a, argparse._HelpAction):
            continue
        type_ = {Path: "path", int: "integer"}.get(a.type, "string")
        if a.nargs == 0:
            type_ = "boolean"
        elif a.nargs in ("*", "+") or a.dest == "only":
            type_ = "string[]"
        o = {
            "name": a.option_strings[-1] if a.option_strings else a.metavar,
            "type": type_,
            "required": a.required and bool(a.option_strings),
            "description": a.help,
        }
        if isinstance(a.default, (bool, int, str)):
            o["default"] = a.default
        if a.dest == "only":
            o["known"] = sorted([*IDS, "nic.present", *TRAFFIC])
        out.append(o)
    return out


LOADS = ("--traffic", "--yes", "--no-gpu-mem")


def schema(commands=None, version="source"):
    """commands: {name: description} of the other `mori` commands."""
    check = options(parser())
    full = [
        {
            "name": "check",
            "description": "SENDS TRAFFIC that saturates the NICs: ask the hosts' users first. "
            "Stops without --yes when nobody can be asked. Text only. For the read-only checks "
            "use `check --json`",
            "args": [
                {"name": "PEER", "type": "string", "required": False},
                {"name": "--no-gpu-mem", "type": "boolean", "required": False},
                {"name": "--yes", "type": "boolean", "required": False},
            ],
        },
        {
            "name": "check --json",
            "description": "Checks of this host and its peers, compared; changes nothing. With a PEER, five 4 KB "
            "RDMA writes per NIC pair test which NICs reach each other: no load. "
            "--only, --qps, --no-local and --from-json select it too, as text",
            "mutating": False,
            "args": [a for a in check if a["name"] not in LOADS],
            "output_fields": CHECK_FIELDS,
            "example": {"args": ["--only", "nic.present"]},
        },
        {
            "name": "check --json --traffic",
            "description": "The same, and bandwidth, latency and atomics of this host or with one "
            "PEER. SATURATES THE NICs for minutes; refuses without --yes when nobody can be asked",
            "args": [
                a for a in check if a["name"] in ("PEER", "--user", "--out", *LOADS)
            ],
            "output_fields": CHECK_FIELDS,
        },
        {
            "name": "record",
            "description": "Copies a recorder to the hosts over ssh and polls their NIC firmware; "
            "no traffic, no configuration change. Tell the hosts' users; stops without --yes "
            "when nobody can be asked",
            "mutating": True,
            "args": options(record_parser()),
            "output_fields": RECORD_FIELDS,
        },
        {
            "name": "setup",
            "description": "CHANGES THE CONFIGURATION of this host for all its users: rewrites "
            "PFC, DSCP and DCQCN of the NICs of the vendor with the most RDMA devices, and on "
            "AINIC sets every port up. The user confirms the values of `setup --dry-run` first",
            "mutating": True,
            "args": SETUP_ARGS,
        },
        {
            "name": "setup --dry-run",
            "description": "Lists the vendor, NICs, ports and values `setup` would write on "
            "this host, which of them differ from now, and its commands; changes nothing",
            "mutating": False,
            "args": SETUP_ARGS[:1],
        },
    ]
    known = {c["name"] for c in full}
    others = [
        {"name": n, "description": d}
        for n, d in (commands or {}).items()
        if n not in known
    ]
    return {
        "clispec": "0.2",
        "name": "mori",
        "version": version,
        "output": {"tty": "text", "piped": "text"},
        "command_layout": "flat",
        "commands": full + others,
        "errors": [
            {"kind": k, "exit_code": code, "retryable": False, "description": text}
            for k, (code, text) in ERRORS.items()
        ],
        "outcomes": [
            {
                "code": 1,
                "name": "problems_found",
                "description": "check: a check failed; the result is on stdout",
            },
            {
                "code": 3,
                "name": "incomplete",
                "description": "check: nothing failed, but some checks could not run",
            },
        ],
    }


def schema_main(argv=None, commands=None, version="source"):
    p = Parser(
        prog="mori schema",
        description="`mori schema [COMMAND]`: what the commands accept, print and return, as JSON.",
    )
    p.add_argument("command", nargs="?", metavar="COMMAND", help="only this command")
    p.add_argument("--json", action="store_true", help="always on")

    def show(args, p):
        doc = schema(commands, version)
        if args.command:
            doc["commands"] = [
                c for c in doc["commands"] if c["name"].split()[0] == args.command
            ]
            if not doc["commands"]:
                p.error(f"unknown command '{args.command}'")
        print(json.dumps(doc, indent=2 if sys.stdout.isatty() else None))
        return 0

    return p.run(show, argv)


# ================================================================ command line


def parser():
    p = Parser(
        prog="mori check --json",
        description="Read-only checks of this host and, over ssh, of its peers, compared. "
        "With a PEER, a few small RDMA messages test every NIC pair; no load, no configuration change.",
        epilog="Exit status: 0 pass or warn, 1 fail, 3 incomplete; 2 usage, 5 internal error.",
    )
    p.add_argument("peers", nargs="*", metavar="PEER", help="hosts to reach over ssh")
    p.add_argument(
        "--json",
        action="store_true",
        help="read-only checks; JSON to a pipe, on a terminal text and ./mori-check-<time>.json",
    )
    p.add_argument("-o", "--out", metavar="FILE", help="write the JSON to FILE")
    p.add_argument(
        "--only",
        type=lambda s: [x for x in s.split(",") if x],
        help="this host only: check ids or groups, e.g. qos.pfc,rdma",
    )
    p.add_argument(
        "--qps",
        action="store_true",
        help="also the DSCP and peers of every open connection (while the job runs)",
    )
    p.add_argument(
        "--traffic",
        action="store_true",
        help="also bandwidth, latency and atomics, of this host or with one PEER: "
        "saturates the NICs for minutes",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="--traffic: do not ask, the users of the hosts agreed",
    )
    p.add_argument(
        "--no-gpu-mem", action="store_true", help="--traffic: host memory only"
    )
    p.add_argument("--user", help="ssh user (default: ssh's own)")
    p.add_argument(
        "--no-local", action="store_true", help="only the PEERs, not this host"
    )
    p.add_argument(
        "--from-json",
        nargs="+",
        metavar="FILE",
        help="compare saved `mori check --json` results instead (no ssh needed)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="also list passes")
    p.add_argument(
        "--schema",
        action="store_true",
        help="print the options, output fields and errors as JSON, and exit",
    )
    return p


def body(args, p):
    if args.schema:
        return schema_main(["check"])
    if args.traffic:
        if args.only or args.from_json or args.no_local or len(args.peers) > 1:
            p.error("--traffic tests this host, or this host and one PEER")
        if args.out and os.path.exists(args.out):
            p.error(f"{args.out} exists already", "cannot_write")
    elif args.yes or args.no_gpu_mem:
        p.error("--yes and --no-gpu-mem go with --traffic")
    if args.peers or args.from_json:
        return body_hosts(args, p)
    if args.no_local:
        p.error("--no-local needs a PEER")
    # nicctl and modinfo live in sbin, which a non-interactive ssh may not have on PATH.
    os.environ["PATH"] = os.environ.get("PATH", "") + ":/usr/sbin:/sbin:/usr/local/sbin"
    try:
        res = probe(args.only, args.qps)
    except ValueError as exc:
        p.error(str(exc), "unknown_check")
    if args.traffic and res["facts"]["nics"]:
        found, rc = measure(args, p, busy(res))
        if rc:
            return rc
        res["checks"] = by_status([found.get(c["id"], c) for c in res["checks"]])
        res["verdict"] = verdict(res["checks"])

    def show():
        print(f"{res['host']}: {res['verdict']}")
        print_checks(res["checks"], "  ")

    output(res, args, p, show)
    return exit_status(res)


def main(argv=None):
    return parser().run(body, argv)


if __name__ == "__main__":
    mode = sys.argv[1:2]
    if mode in (["--serve"], ["--send"]):  # on one of two hosts, started by Remote
        {"--serve": serve, "--send": send}[mode[0]](json.loads(sys.argv[2]))
    elif mode == ["--record"]:  # `mori record`, in the source tree
        sys.exit(record_main(sys.argv[2:]))
    else:
        sys.exit(main())
