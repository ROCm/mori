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
"""tools/mori_probe.py and env_setup.sh against faked hosts (no hardware).

python -m unittest discover -s tests/tools
"""

import ast
import contextlib
import importlib.util
import io
import itertools
import json
import os
import pty
import pwd
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import mori_probe as probe  # noqa: E402

FW_GOOD = "1.118.0-a-1"  # 1.117.5 builds from a-45 on get a warning
NO_ROOT = (1, "sudo: a password is required\n")


def qos_block(prio=3, dscp=26, bitmap=None, cls="DSCP"):
    bitmap = f"{1 << prio:#x}" if bitmap is None else bitmap
    return f"""
Port : 0490812b-8ee8-4242-4242-000011010000

  Classification type         : {cls}

  DSCP-to-priority :
    DSCP bitmap               : 0x0000000004000000 ==> priority : {prio}
    DSCP                      : 0-{dscp - 1}, {dscp + 1}-47, 49-63 ==> priority : 0
    DSCP                      : {dscp} ==> priority : {prio}
    DSCP                      : 48 ==> priority : 6


  PFC :
    PFC priority bitmap       : {bitmap}
    PFC no-drop priorities    : {prio}

  Scheduling :
    --------------------------------------------
    Priority  Scheduling  Bandwidth Rate-limit
              Type        (in %age) (in Gbps)
    --------------------------------------------
    0         DWRR        10        N/A
    {prio}         DWRR        90        N/A
    6         strict      N/A       10
"""


def dcqcn_block(dev, status="Enabled", cnp=48):
    return f"""
Lif id                                     : 44000070-0100-0000-4242-0490812b8ee8
ROCE device                                : {dev}
  DCQCN profile id                         : 1
  Status                                   : {status}
  Rate increase in AI phase                : 160
  Rate increase byte count                 : 431068
  Alpha update G value                     : 512
  Alpha update interval                    : 1
  Rate increase in HAI phase               : 300
  Initial alpha value                      : 64
  Rate reduce monitor period               : 1
  Rate increase threshold                  : 1
  Rate increase interval                   : 1
  Token bucket size                        : 800000
  DSCP value used for CNP                  : {cnp}
"""


class FakeHost:
    """A healthy two-NIC AINIC host; tests break one thing at a time."""

    def __init__(self, root, name="node-a", nics=2):
        self.root, self.name = Path(root), name
        self.bdf = {f"ionic_{i}": f"0000:{i}6:00.0" for i in range(nics)}
        self.qos = {d: qos_block() for d in self.bdf}
        self.dcqcn = {d: "Enabled" for d in self.bdf}
        self.missing_tools = set()
        self.nicctl_error = None
        self.perftest_help = "--use_rocm"
        self.no_verbs = set()
        self.register_error = {}  # device -> "reg_mr: ENODEV"
        self.register_exit = 0
        self.qps = []  # (device, destination IP, state, DSCP)
        self.put("proc/cpuinfo", "flags : fpu")
        self.put("dev/kfd", "")
        self.put("sys/module/amdgpu/version", "6.16.6")
        self.put("sys/module/ionic/version", "26.03")
        self.put(
            f"boot/config-{os.uname().release}",
            "CONFIG_PCI_P2PDMA=y\nCONFIG_DMABUF_MOVE_NOTIFY=y\n",
        )
        (self.root / "sys/class/kfd/kfd/proc").mkdir(parents=True)
        for i, (dev, bdf) in enumerate(self.bdf.items()):
            pci = self.root / "sys/devices/pci0000:00" / bdf / f"0000:{i + 1}9:00.0"
            self.put(pci / "vendor", probe.AINIC_VENDOR)
            ib = self.root / "sys/class/infiniband" / dev
            ib.mkdir(parents=True)
            (ib / "device").symlink_to(pci)
            self.put(ib / "fw_ver", FW_GOOD)
            self.put(ib / "ports/1/state", "4: ACTIVE")
            self.put(ib / "ports/1/phys_state", "5: LinkUp")
            self.put(ib / "ports/1/gids/0", "fe80:0000:0000:0000:0690:81ff:fe2b:a040")
            self.put(ib / "ports/1/gids/1", self.gid(i))
            self.put(ib / "ports/1/gid_attrs/types/1", "RoCE v2")
            for way in ("tx", "rx"):
                self.put(ib / f"ports/1/hw_counters/{way}_rdma_ucast_bytes", "1000")

    def gid(self, i):
        host = 0x100 if self.name == "node-a" else 0x200
        return f"0000:0000:0000:0000:0000:ffff:c0a8:{host + i:04x}"

    def put(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n")

    def ib(self, dev, rel, text):
        self.put(f"sys/class/infiniband/{dev}/{rel}", text)

    def run(self, cmd, timeout=30):
        cmd = [c for c in cmd if c not in ("sudo", "-n")]
        if cmd[0] == "nicctl":
            if self.nicctl_error:
                return self.nicctl_error
            out = ""
            if cmd[-1] == "queue-pair":
                return 0, self.queue_pairs()
            for dev, bdf in self.bdf.items():
                out += f"\nNIC  : 4242-{dev} ({bdf})\n"
                if cmd[-1] == "qos":
                    out += self.qos[dev]
                else:
                    out += dcqcn_block(dev, self.dcqcn[dev])
            return 0, out
        if cmd[0] == "ibv_devices":
            rows = [f"    {d}   069081fffe2ba040" for d in self.bdf]
            rows = [r for r in rows if r.split()[0] not in self.no_verbs]
            return 0, "    device    node GUID\n    ------    ----\n" + "\n".join(rows)
        if probe.REGISTER in cmd:
            devs = [d for d in cmd if d in self.bdf and d not in self.no_verbs]
            rows = [f"{d}\t{self.register_error.get(d, '')}\n" for d in devs]
            return self.register_exit, "".join(rows)
        if cmd[0] == "modinfo":
            return 0, "26.03\n"
        if cmd[-1] == "--help":
            return 1, self.perftest_help
        return 1, "none\n"  # systemd-detect-virt

    def queue_pairs(self):
        out = "\nLegend\nRTS : ready-to-send            RTR  : ready-to-receive\n"
        for dev, bdf in self.bdf.items():
            out += f"\nNIC/Lif : 4242-{dev} ({bdf}) / 4300-0100 (67)\n-----\n"
            out += "LocalQP   RemoteQP  Service   LQ/RQ     SrcMACAddress  DSCP \n"
            for i, (d, ip, state, dscp) in enumerate(self.qps):
                if d == dev:
                    out += f"{i}  7  RC  {state}/{state}  04:90:81:30:e7:78  9c:69:ed:65:d6:ab"
                    out += f"  192.168.1.10  {ip}  49156  4791  -  {dscp}  \n"
        return out

    @contextlib.contextmanager
    def faked(self):
        """Inside, whatever mori_probe reads or runs is this host's."""
        unlimited = (probe.resource.RLIM_INFINITY,) * 2
        with (
            mock.patch.multiple(
                probe,
                ROOT=str(self.root),
                LOAD_SECONDS=0,
                run=self.run,
                which=lambda t: None if t in self.missing_tools else "/usr/bin/" + t,
            ),
            mock.patch.object(probe.resource, "getrlimit", return_value=unlimited),
            mock.patch.dict(os.environ, {"MORI_PERFTEST_PREFIX": "/nonexistent"}),
            mock.patch.object(probe.socket, "gethostname", return_value=self.name),
        ):
            yield

    def probe(self, only=None, **kw):
        with self.faked():
            return json.loads(json.dumps(probe.probe(only, **kw)))


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.a = FakeHost(self.tmp / "a", "node-a")
        self.b = FakeHost(self.tmp / "b", "node-b")

    def status(self, res):
        return {c["id"]: c["status"] for c in res["checks"]}

    def check(self, res, cid):
        return next(c for c in res["checks"] if c["id"] == cid)

    def commands(self, checks, hosts, on=None):
        """What every `next` with a command promises; on: the host the checks are of.
        Returns {check id: next}."""
        found = {}
        for c in checks:
            nxt = c.get("next", {})
            if "cmd" not in nxt:
                self.assertFalse({"exec_on", "targets", "requires"} & set(nxt), c["id"])
                continue
            found[c["id"]] = nxt
            self.assertIn(nxt["run_by"], probe.RUN_BY, c["id"])
            where = nxt.get("exec_on")
            if on:
                self.assertEqual(where, on, c["id"])
            elif where is None:  # only what a person has to decide anyway
                self.assertIn(nxt["run_by"], ("confirm_config", "human"), c["id"])
            else:
                self.assertIn(where, hosts, c["id"])
            others = set(hosts) - {where}
            self.assertLessEqual(set(nxt.get("targets", [])), others, c["id"])
            if nxt["cmd"].startswith("mori "):
                self.assertEqual(nxt["requires"], ["mori"], c["id"])
        return found

    def contract(self, res):
        """What every mori.compare/v1 result promises, whatever was found."""
        checks = [(None, c) for c in res["compare"]]
        self.commands(res["compare"], res["hosts"])
        for name, h in res["hosts"].items():
            checks += [(name, c) for c in h["checks"]]
            self.commands(h["checks"], res["hosts"], name)
            answered = h["time_utc"] is not None
            self.assertIs(type(h["as_root"]), bool if answered else type(None), name)
        unknown = [
            probe.label(n, c)
            for n, c in checks
            if c["status"] in ("skipped", "blocked")
        ]
        self.assertEqual(sorted(res["unchecked"]), sorted(unknown))
        self.assertEqual(res["verdict"], probe.verdict([c for _, c in checks]))
        return res


class ProbeTests(Base):
    def test_healthy(self):
        res = self.a.probe()
        bad = [c for c in res["checks"] if c["status"] not in ("pass", "not_run")]
        self.assertEqual(bad, [])
        self.assertEqual(res["verdict"], "pass")
        self.assertEqual((res["facts"]["sl"], res["facts"]["tc"]), (3, 104))
        self.assertEqual(self.status(res)["bw.inter"], "not_run")

    def test_pfc_off_on_the_second_nic_only(self):
        self.a.qos["ionic_1"] = qos_block(bitmap="0x0")
        res = self.a.probe()
        pfc = self.check(res, "qos.pfc")
        self.assertEqual(pfc["status"], "fail")
        self.assertIn("ionic_1", pfc["summary"])
        self.assertNotIn("ionic_0", pfc["summary"])
        self.assertEqual(self.status(res)["dcqcn.enabled"], "pass")  # still checked

    def test_every_command_says_who_runs_it_and_where(self):
        self.a.qos["ionic_1"] = qos_block(bitmap="0x0")
        self.a.ib("ionic_1", "ports/1/state", "1: DOWN")
        cmds = self.commands(self.a.probe()["checks"], ["node-a"], "node-a")
        self.assertEqual(cmds["qos.pfc"]["cmd"], "mori setup")
        self.assertEqual(cmds["qos.pfc"]["run_by"], "confirm_config")
        self.assertIn("--dry-run", cmds["qos.pfc"]["note"])
        self.assertEqual(cmds["rdma.link"]["run_by"], "human")
        self.assertEqual(cmds["qos.in_use"]["run_by"], "agent")
        self.a.nicctl_error = NO_ROOT
        cmds = self.commands(self.a.probe()["checks"], ["node-a"], "node-a")
        self.assertEqual(cmds["qos.pfc"]["run_by"], "human")  # sudo needs a password
        # a saved result keeps its meaning: these values stay, others are only added
        self.assertLessEqual({"agent", "ask_first", "human"}, set(probe.RUN_BY))

    def test_no_sudo_is_not_a_pass(self):
        self.a.nicctl_error = NO_ROOT
        res = self.a.probe()
        self.assertEqual(self.check(res, "qos.pfc")["reason"], "no_root")
        self.assertEqual(self.status(res)["dcqcn.enabled"], "skipped")
        self.assertEqual(res["verdict"], "incomplete")
        self.assertNotIn("sl", res["facts"])

    def test_unknown_nicctl_format_is_not_a_verdict(self):
        self.a.qos = {d: "\n  something new\n" for d in self.a.bdf}
        s = self.status(self.a.probe(["qos.classification", "qos.pfc"]))
        self.assertEqual(set(s.values()), {"skipped"})

    def test_two_problems_are_both_reported(self):
        self.a.ib("ionic_1", "ports/1/state", "1: DOWN")
        self.a.dcqcn["ionic_0"] = "Disabled"
        res = self.a.probe()
        self.assertIn("ionic_1", self.check(res, "rdma.link")["summary"])
        self.assertIn("ionic_0", self.check(res, "dcqcn.enabled")["summary"])

    def test_link_local_gid_only(self):
        zero = "0000:0000:0000:0000:0000:0000:0000:0000"
        self.a.ib("ionic_0", "ports/1/gids/1", zero)
        self.assertIn("ionic_0", self.check(self.a.probe(), "rdma.gid")["summary"])

    def test_two_nics_with_one_address(self):
        self.a.ib("ionic_1", "ports/1/gids/1", self.a.gid(0))
        c = self.check(self.a.probe(), "rdma.gid")
        self.assertEqual(c["status"], "warn")
        self.assertIn("ionic_0, ionic_1", c["summary"])

    def test_firmware(self):
        for ver, env in (
            ("1.117.5-a-45", "MORI_IO_QP_MAX_RD_ATOMIC"),
            ("1.117.5-a-77", "MORI_IO_QP_MAX_RD_ATOMIC"),
            ("1.117.1-a-63", "MORI_ENABLE_HOST_PROXY"),
        ):
            for d in self.a.bdf:
                self.a.ib(d, "fw_ver", ver)
            c = self.check(self.a.probe(), "nic.firmware")
            self.assertEqual((c["status"], list(c["next"]["env"])), ("warn", [env]))

    def test_missing_userspace_and_perftest(self):
        self.a.no_verbs = {"ionic_0"}
        self.a.perftest_help = "no gpu here"
        s = self.status(self.a.probe())
        self.assertEqual(s["rdma.userspace"], "fail")
        self.assertEqual(s["perftest.rocm"], "warn")
        self.a.missing_tools = {"ib_write_bw", "nicctl"}
        s = self.status(self.a.probe())
        self.assertEqual((s["perftest.rocm"], s["qos.pfc"]), ("skipped", "skipped"))

    def test_nic_that_takes_no_commands(self):
        # Seen on a host: ACTIVE port, GID and ibv_devices fine, DCQCN reads "Disabled".
        self.a.register_error = {"ionic_1": "reg_mr: ENODEV"}
        self.a.dcqcn["ionic_1"] = "Disabled"
        res = self.a.probe()
        c, s = self.check(res, "rdma.register"), self.status(res)
        self.assertEqual((c["status"], res["verdict"]), ("fail", "fail"))
        self.assertIn("ionic_1 (reg_mr: ENODEV)", c["summary"])
        self.assertNotIn("ionic_0", c["summary"])
        self.assertIn("/0000:29:00.0/lif0/", c["next"]["cmd"])
        self.assertEqual(c["next"]["run_by"], "human")
        self.assertEqual((s["rdma.link"], s["rdma.gid"]), ("pass", "pass"))
        for cid in (
            "dcqcn.enabled",
            "dcqcn.cnp_dscp",
        ):  # `mori setup` is no cure for it
            d = self.check(res, cid)
            self.assertEqual(d["status"], "blocked", cid)
            self.assertEqual(d["blocked_by"], ["rdma.register"])
            self.assertNotIn("next", d)
        self.assertEqual(res["facts"]["cnp_dscp"], 48)
        # Another NIC with DCQCN off is still a failure of its own.
        self.a.dcqcn["ionic_0"] = "Disabled"
        d = self.check(self.a.probe(["dcqcn"]), "dcqcn.enabled")
        self.assertEqual(d["status"], "fail")
        self.assertNotIn("ionic_1", d["summary"])

    def test_register_without_an_answer(self):
        self.a.register_error = {"ionic_0": "open_device: EACCES"}
        c = self.check(self.a.probe(), "rdma.register")
        self.assertEqual(c["status"], "fail")
        self.assertNotIn("cmd", c["next"])
        self.a.register_error, self.a.no_verbs = {}, {"ionic_0"}
        c = self.check(self.a.probe(), "rdma.register")
        self.assertEqual(
            (c["status"], c["blocked_by"]), ("blocked", ["rdma.userspace"])
        )
        for code, reason in (
            (3, "no_libibverbs"),
            (124, "test_failed"),
            (-11, "test_failed"),
        ):
            self.a.register_exit = code
            c = self.check(self.a.probe(), "rdma.register")
            self.assertEqual((c["status"], c["reason"]), ("skipped", reason))

    def test_only(self):
        self.assertEqual(list(self.status(self.a.probe(["qos.pfc"]))), ["qos.pfc"])
        self.assertEqual(len(self.a.probe(["qos.sl_tc", "dcqcn"])["checks"]), 3)
        with self.assertRaises(ValueError):
            self.a.probe(["qos.typo"])

    def test_a_crash_in_one_check_is_contained(self):
        def boom(h):
            raise RuntimeError("x")

        boom.ids = ("rdma.link",)
        with mock.patch.dict(probe.IDS, {"rdma.link": boom}):
            res = self.a.probe()
        self.assertEqual(self.check(res, "rdma.link")["reason"], "internal_error")
        self.assertEqual(self.status(res)["qos.pfc"], "pass")

    def test_who_uses_the_gpus(self):
        (self.a.root / "sys/class/kfd/kfd/proc/42").mkdir()
        (self.a.root / "sys/class/kfd/kfd/proc/43").mkdir()  # exited meanwhile
        self.a.put("proc/42/comm", "VLLM::Worker_DP")
        res = self.a.probe(["gpu.idle"])
        me = pwd.getpwuid(os.getuid()).pw_name
        users = {me: {"VLLM::Worker_DP": 1}, "unknown": {"?": 1}}
        self.assertEqual(res["facts"]["gpu_users"], users)
        self.assertIn(me, self.check(res, "gpu.idle")["summary"])

    def test_nic_traffic(self):
        moved = {"n": 0}
        counter = "sys/class/infiniband/ionic_1/ports/1/hw_counters/tx_rdma_ucast_bytes"

        def traffic(_):
            moved["n"] += 1
            self.a.put(counter, str(10**12))

        with mock.patch.object(probe.time, "sleep", traffic):
            res = self.a.probe(["nic.idle"])
        c = self.check(res, "nic.idle")
        self.assertEqual((moved["n"], c["status"]), (1, "warn"))
        self.assertGreater(c["evidence"]["tx_rx_gbps"]["ionic_1"][0], 1)
        self.assertEqual(c["evidence"]["tx_rx_gbps"]["ionic_0"], [0, 0])

    def test_kfd_permissions(self):
        with mock.patch.object(probe.os, "access", return_value=False):
            c = self.check(self.a.probe(["gpu.access"]), "gpu.access")
        mode = os.stat(self.a.root / "dev/kfd").st_mode & 0o777
        self.assertIn(f"({mode:o} ", c["summary"])
        self.assertIn(f"({mode:o} ", c["summary"])

    def test_dscp_of_the_open_connections(self):
        ip = "192.168.1.56"
        self.assertEqual(self.status(self.a.probe())["qos.in_use"], "not_run")
        c = self.check(self.a.probe(["qos.in_use"]), "qos.in_use")
        self.assertEqual((c["status"], c["reason"]), ("skipped", "no_qp"))

        self.a.qps = [("ionic_0", ip, "RTS", 26), ("ionic_0", ip, "RST", 0)]
        res = self.a.probe(qps=True)
        self.assertEqual(self.status(res)["qos.in_use"], "pass")  # reset: not in use
        self.assertEqual(res["facts"]["qp_peers"], {ip: 1})

        self.a.qps.append(("ionic_1", ip, "RTS", 0))
        c = self.check(self.a.probe(qps=True), "qos.in_use")
        self.assertEqual(c["status"], "warn")
        self.assertIn("DSCP 0 on ionic_1", c["summary"])
        self.assertEqual(probe.dscps("0-2, 27"), {0, 1, 2, 27})

        # a NIC whose QoS nicctl does not show: unknown, which is not lossy
        self.a.qos["ionic_1"] = ""
        c = self.check(self.a.probe(qps=True), "qos.in_use")
        self.assertEqual((c["status"], c["reason"]), ("skipped", "unparsed"))
        self.assertIn("ionic_1", c["summary"])
        self.a.qps.append(("ionic_0", ip, "RTS", 0))
        c = self.check(self.a.probe(qps=True), "qos.in_use")
        self.assertEqual(c["status"], "warn")
        self.assertIn("lossy class: DSCP 0 on ionic_0 (", c["summary"])
        self.assertIn("not in nicctl's output: ionic_1", c["summary"])

    def test_json_goes_to_a_file_on_a_terminal(self):
        res = self.a.probe()
        path = self.tmp / "out.json"

        class Terminal(io.StringIO):
            def isatty(self):
                return True

        def run(out, *argv):
            with mock.patch.object(probe, "probe", return_value=res):
                with contextlib.redirect_stdout(out):
                    self.assertEqual(probe.main(["--json", *argv]), 0)
            return out.getvalue()

        self.assertEqual(json.loads(run(io.StringIO())), res)
        cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            text = run(Terminal())
        finally:
            os.chdir(cwd)
        (saved,) = self.tmp.glob("mori-check-*.json")
        self.assertEqual(json.loads(saved.read_text()), res)
        self.assertIn(saved.name, text)
        self.assertNotIn('"schema"', text)
        run(io.StringIO(), "-o", str(path))
        self.assertEqual(json.loads(path.read_text()), res)

    def error(self, *argv):
        """(exit status, the error object) of a --json run."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                rc = probe.main(["--json", *argv])
            except SystemExit as e:
                rc = e.code
        return rc, json.loads(err.getvalue().splitlines()[-1])["error"]

    def test_json_errors(self):
        old = self.tmp / "old.json"
        old.write_text("{}")
        for argv, kind in (
            (["--bogus"], "usage"),
            (["--no-local"], "usage"),
            (["--only", "nope"], "unknown_check"),
            (["--from-json", str(old)], "bad_file"),
            (["--from-json", str(self.tmp / "none")], "bad_file"),
            (["-o", str(old), "--only", "nic.present"], "cannot_write"),
        ):
            rc, err = self.error(*argv)
            self.assertEqual((rc, err["kind"]), (2, kind), argv)
            self.assertTrue(err["message"])
        self.assertEqual(old.read_text(), "{}")
        with mock.patch.object(probe, "probe", side_effect=KeyError("x")):
            rc, err = self.error()
        self.assertEqual((rc, err["kind"]), (5, "internal"))  # not 1: "problems found"

    def test_schema(self):
        doc = probe.schema({"check": "", "setup": "configure the NICs"}, "1.0")
        cmds = {c["name"]: c for c in doc["commands"]}
        # `mutating: false` lets an agent run it unasked: only for what just reads
        self.assertNotIn("mutating", cmds["check"])
        self.assertIn("--yes", [a["name"] for a in cmds["check"]["args"]])
        self.assertIs(cmds["setup"]["mutating"], True)
        self.assertIs(cmds["setup --dry-run"]["mutating"], False)
        self.assertIs(cmds["check --json"]["mutating"], False)
        self.assertIs(cmds["record"]["mutating"], True)
        self.assertNotIn("mutating", cmds["check --json --traffic"])
        self.assertNotIn("--traffic", [a["name"] for a in cmds["check --json"]["args"]])
        args = {a["name"]: a for a in cmds["check --json"]["args"]}
        self.assertIn("qos.pfc", args["--only"]["known"])
        fields = {f["name"]: f for f in cmds["check --json"]["output_fields"]}
        nested = {n for n in fields if "[" in n}  # what is inside a check
        one = self.a.probe()
        two = probe.diagnose([("a", one, None), ("b", self.b.probe(), None)], ["b"])
        # "connections": with --qps only
        self.assertEqual(set(fields) - nested, {*one, *two, "connections"})
        for value in probe.RUN_BY:
            self.assertIn(value, fields["checks[].next.run_by"]["description"])
        for key in ("exec_on", "targets", "requires"):
            self.assertIn(key, fields["checks[].next"]["description"])
        codes = {e["exit_code"] for e in doc["errors"]}
        self.assertFalse(codes & {o["code"] for o in doc["outcomes"]})

    def test_usage(self):
        for argv, word in (
            (["node-b", "--only", "qos"], "--only"),
            (["--no-local"], "--no-local"),
            (["node-b", "--from-json", "a.json"], "--from-json"),
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
                probe.main(argv)
            self.assertEqual(e.exception.code, 2)
            self.assertIn(word, err.getvalue())

    def test_pick_dscp(self):
        self.assertEqual(probe.pick_dscp("0-25, 27-47"), 0)
        self.assertEqual(probe.pick_dscp("20-30"), 26)
        self.assertEqual(probe.pick_dscp("8-10, 24"), 24)
        self.assertIsNone(probe.pick_dscp(""))


class CompareTests(Base):
    def diagnose(self, err=None):
        b = (None, err) if err else (self.b.probe(), None)
        return self.contract(
            probe.diagnose(
                [("node-a", self.a.probe(), None), ("node-b", *b)], ["node-b"]
            )
        )

    def compare(self, res, cid):
        return next(c for c in res["compare"] if c["id"] == cid)

    def test_a_blocked_traffic_test_is_unchecked(self):
        self.b.qos = {d: qos_block(dscp=24) for d in self.b.bdf}
        res = self.diagnose()
        self.assertEqual(self.compare(res, "traffic.inter")["status"], "blocked")
        self.assertEqual(res["unchecked"], ["traffic.inter"])

    def test_root_on_one_host_is_kept(self):
        with mock.patch.object(probe.os, "geteuid", return_value=1000):
            a = self.a.probe()
        with mock.patch.object(probe.os, "geteuid", return_value=0):
            b = self.b.probe()
        res = self.contract(
            probe.diagnose([("node-a", a, None), ("node-b", b, None)], ["node-b"])
        )
        roots = {n: h["as_root"] for n, h in res["hosts"].items()}
        self.assertEqual(roots, {"node-a": False, "node-b": True})

    def test_healthy(self):
        res = self.diagnose()
        self.assertEqual(res["verdict"], "pass")
        self.assertEqual(res["compare"][0]["id"], "rdma.connect")
        self.assertLess(list(res).index("compare"), list(res).index("hosts"))
        checks = res["compare"] + res["hosts"]["node-a"]["checks"]
        self.assertEqual([c["id"] for c in checks if "evidence" in c], [])
        self.assertEqual({c["id"] for c in checks} & set(probe.TRAFFIC), set())
        t = self.compare(res, "traffic.inter")
        self.assertEqual((t["status"], t["next"]["run_by"]), ("not_run", "ask_first"))
        where = {k: t["next"][k] for k in ("exec_on", "targets", "requires")}
        want = {"exec_on": "node-a", "targets": ["node-b"], "requires": ["mori"]}
        self.assertEqual(where, want)

    def test_dscp_mismatch(self):
        self.b.qos = {d: qos_block(dscp=24) for d in self.b.bdf}
        res = self.diagnose()
        self.assertEqual(self.compare(res, "compare.pfc")["status"], "pass")
        c = self.compare(res, "compare.dscp")
        self.assertEqual(c["status"], "fail")
        self.assertEqual(c["evidence"]["dscp"], {"26": ["node-a"], "24": ["node-b"]})
        # which of the two is wrong depends on the switch: no host is named
        self.assertEqual(c["next"]["run_by"], "confirm_config")
        self.assertNotIn("exec_on", c["next"])
        blocked = self.compare(res, "traffic.inter")
        self.assertEqual(blocked["blocked_by"], ["compare.dscp"])

    def test_both_hosts_with_one_address(self):
        self.b.ib("ionic_1", "ports/1/gids/1", self.a.gid(0))
        c = self.compare(self.diagnose(), "compare.gid")
        self.assertEqual(c["status"], "fail")
        self.assertEqual(
            c["evidence"]["gid"], {self.a.gid(0): ["node-a:ionic_0", "node-b:ionic_1"]}
        )
        self.assertEqual(
            (c["next"]["exec_on"], c["next"]["note"]), ("node-a", "and on node-b")
        )

    def test_unknown_qos_is_named_next_to_a_failure(self):
        self.a.nicctl_error = NO_ROOT
        self.b.qos["ionic_1"] = qos_block(bitmap="0x0")
        res = self.diagnose()
        self.assertEqual(res["verdict"], "fail")
        self.assertIn("node-a:qos.pfc", res["unchecked"])
        c = self.compare(res, "compare.pfc")
        self.assertEqual(c["blocked_by"], ["node-a:qos.pfc"])  # node-b's is known
        self.assertIn(
            "still unknown: node-a:qos", self.compare(res, "traffic.inter")["summary"]
        )

    def test_peer_pfc_off_names_the_peer(self):
        self.b.qos = {d: qos_block(bitmap="0x0") for d in self.b.bdf}
        res = self.diagnose()
        blocked = self.compare(res, "traffic.inter")
        self.assertIn("node-b:qos.pfc", blocked["blocked_by"])
        self.assertFalse([b for b in blocked["blocked_by"] if "node-a" in b])
        # `mori setup` is for node-b, though the check ran on node-a
        fix = self.check(res["hosts"]["node-b"], "qos.pfc")["next"]
        self.assertEqual((fix["cmd"], fix["exec_on"]), ("mori setup", "node-b"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            probe.print_text(res, False)
        self.assertIn("run on node-b (changes the configuration", out.getvalue())

    def test_unreachable_peer(self):
        err = probe.ssh_error(255, "ssh: connect to host b port 22: Timed out")
        self.assertEqual(err[0], "ssh_unreachable")
        res = self.diagnose(err)
        self.assertEqual(res["hosts"]["node-b"]["checks"][0]["id"], "ssh")
        ids = [c["id"] for c in res["compare"]]
        self.assertEqual(ids, ["compare.hosts", "traffic.inter"])  # said once
        self.assertEqual(res["verdict"], "fail")

    def test_busy_peer_is_mentioned_before_traffic(self):
        (self.b.root / "sys/class/kfd/kfd/proc/4242").mkdir()
        note = self.compare(self.diagnose(), "traffic.inter")["next"]["note"]
        self.assertIn("node-b", note)

    def test_kfd_permissions_differ(self):
        os.chmod(self.a.root / "dev/kfd", 0o660)
        os.chmod(self.b.root / "dev/kfd", 0o666)
        res = self.diagnose()
        c = self.compare(res, "compare.kfd")
        self.assertEqual(c["status"], "warn")
        self.assertIn("666", c["summary"])
        # said before a load test that could not use GPU memory anyway
        with mock.patch.object(probe.os, "access", return_value=False):
            note = self.compare(self.diagnose(), "traffic.inter")["next"]["note"]
        self.assertIn("gpu.access on node-a, node-b", note)
        self.assertNotIn(
            "gpu.access", self.compare(res, "traffic.inter")["next"]["note"]
        )

    def test_no_perftest_means_no_traffic_test(self):
        self.b.missing_tools.add("ib_write_bw")
        lost = {"id": "rdma.connect", "status": "skipped", "summary": ""}
        lost["reason"] = "no_perftest"
        res = probe.diagnose(
            [("node-a", self.a.probe(), None), ("node-b", self.b.probe(), None)],
            ["node-b"],
            reach=lost,
        )
        c = self.compare(res, "traffic.inter")
        self.assertEqual((c["status"], c["blocked_by"]), ("blocked", ["rdma.connect"]))
        self.assertNotIn("still unknown: rdma.connect", c["summary"])

    def test_connections_name_the_checked_hosts(self):
        self.a.qps = [
            ("ionic_0", "192.168.2.1", "RTS", 26),  # ionic_1 of node-b
            ("ionic_0", "192.168.9.9", "RTS", 26),
        ]
        a = self.a.probe(qps=True)
        res = probe.diagnose(
            [("node-a", a, None), ("node-b", self.b.probe(), None)], ["node-b"]
        )
        self.assertEqual(
            res["connections"], {"node-a": {"node-b": 1, "192.168.9.9": 1}}
        )
        with contextlib.redirect_stdout(io.StringIO()) as out:
            probe.print_text(res, False)
        self.assertIn("1 to hosts not checked: 192.168.9.9", out.getvalue())

    def test_no_local(self):
        runs = {"b": self.b.probe(), "a": self.a.probe(), None: None}
        asked = []

        def run_probe(target, user, qps):
            asked.append(target)
            return runs[target], None

        works = {"id": "rdma.connect", "status": "pass", "summary": ""}
        with (
            mock.patch.object(probe, "run_probe", run_probe),
            mock.patch.object(probe, "connect", return_value=works) as check,
        ):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = probe.main(["a", "b", "--no-local", "--json"])
        res = json.loads(out.getvalue())
        self.assertEqual((rc, sorted(asked)), (0, ["a", "b"]))
        self.assertEqual(list(res["hosts"]), ["a", "b"])
        self.assertEqual(
            [h[:2] for h in check.call_args[0][0]], [("a",) * 2, ("b",) * 2]
        )
        # run here, on a third host, the command would test this host and b
        nxt = self.compare(self.contract(res), "traffic.inter")["next"]
        self.assertEqual(nxt["cmd"], "mori check b --json --traffic")
        self.assertEqual((nxt["exec_on"], nxt["targets"]), ("a", ["b"]))
        self.assertIn("run it on a", nxt["note"])

    def test_one_host_has_no_peer_to_test_with(self):
        only = [("node-a", self.a.probe(), None)]
        nxt = self.compare(self.contract(probe.diagnose(only, [])), "traffic.inter")
        self.assertEqual(nxt["next"]["cmd"], "mori check PEER --json --traffic")
        self.assertNotIn("targets", nxt["next"])

    def test_the_same_host_twice(self):
        res = self.a.probe()
        with (
            mock.patch.object(probe, "run_probe", lambda *_: (res, None)),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            probe.main(["alias-of-this-host"])

    def test_exit_status(self):
        files = []
        for h in (self.a, self.b):
            files.append(str(self.tmp / (h.name + ".json")))
            Path(files[-1]).write_text(json.dumps(h.probe()))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main(["--from-json", *files]), 0)
        self.b.nicctl_error = NO_ROOT
        Path(files[1]).write_text(json.dumps(self.b.probe()))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(probe.main(["--from-json", *files, "--json"]), 3)
        res = self.contract(json.loads(out.getvalue()))
        self.assertEqual(res["schema"], probe.COMPARE_SCHEMA)
        # saved before next.exec_on existed: the comparison still says where
        old = json.loads(Path(files[1]).read_text())
        for c in old["checks"]:
            c.get("next", {}).pop("exec_on", None)
        Path(files[1]).write_text(json.dumps(old))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            probe.main(["--from-json", *files, "--json"])
        self.contract(json.loads(out.getvalue()))


def script(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class SshTests(Base):
    """The real transport, with an `ssh` that runs the command here."""

    def over_ssh(self, ssh):
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        script(bin_ / "ssh", "#!/bin/bash\n" + ssh)
        env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
        cmd = [sys.executable, str(TOOLS / "mori_probe.py")]
        cmd += ["peer", "--no-local", "--json"]
        out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, timeout=120).stdout
        return json.loads(out)["hosts"]["peer"]["checks"]

    def test_probe_runs_on_the_peer_behind_a_login_banner(self):
        checks = self.over_ssh(
            'echo "Welcome {to} the cluster"; exec bash -c "${@: -1}"'
        )
        self.assertIn("nic.present", [c["id"] for c in checks])

    def test_permission_denied(self):
        checks = self.over_ssh(
            'echo "u@peer: Permission denied (publickey)." >&2; exit 255'
        )
        self.assertEqual([c["reason"] for c in checks], ["ssh_auth"])

    def test_env_check_hands_over_read_only_options(self):
        cmd = ["bash", str(TOOLS / "env_check.sh")]
        for argv in (["--json", "--only", "qos.pfc"], ["--only=qos.pfc", "--json"]):
            out = subprocess.run(cmd + argv, stdout=subprocess.PIPE, timeout=60).stdout
            self.assertEqual([c["id"] for c in json.loads(out)["checks"]], ["qos.pfc"])
        p = subprocess.run(
            cmd + ["a", "b", "--no-local", "--only", "qos"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"--only covers this host only", p.stderr)

    def test_no_python_on_the_peer(self):
        self.assertEqual(self.over_ssh("exit 127")[0]["reason"], "no_python3")


TOOL = """#!/usr/bin/env python3
import socket, sys, time
a = sys.argv[1:]
nic, port = a[a.index("-d") + 1], int(a[a.index("-p") + 1])
if nic == "dead":
    sys.exit("cannot open the device")
if nic == "shut":
    sys.exit(" Couldn't get context for the device")
if a[-1] == str(port):
    s = socket.create_server(("", port)).accept()[0]
    if nic == "ill":
        sys.exit("Couldn't allocate MR with error=19\\nFailed to create MR")
    s.sendall(nic.encode())
    time.sleep(9)
peer = socket.create_connection((a[-1], port)).recv(99).decode()
if nic == "ill":
    sys.exit("Couldn't allocate MR with error=19\\nFailed to create MR")
if not peer:
    sys.exit("ethernet_read_keys: Couldn't read remote address")
if peer == "old":
    sys.exit("Incompatibility issue")
print(" remote address: ...", flush=True)
if peer == "far" or nic != peer and "x" in nic + peer:
    sys.exit("Completion with error")
if peer == "mute":
    time.sleep(60)
"""


class ConnectTests(Base):
    """rdma.connect over an `ssh` that runs the command here, with a fake ib_write_bw."""

    def connect(self, left, right, ssh='exec bash -c "${@: -1}"'):
        script(self.tmp / "ib_write_bw", TOOL)
        script(self.tmp / "ssh", "#!/bin/bash\n" + ssh)

        def facts(nics):
            gids = {n: "0000:0000:0000:0000:0000:ffff:c0a8:0101" for n in nics}
            tool = str(self.tmp / "ib_write_bw")
            nics = {n: 1 for n in nics}
            return {"perftest": tool, "rdma_nics": nics, "gids": gids, "sl": 3}

        hosts = [("A", None, facts(left)), ("B", "b", facts(right))]
        env = {"PATH": f"{self.tmp}:{os.environ['PATH']}"}
        with mock.patch.dict(os.environ, env):
            return probe.connect(hosts, [])

    def test_all_pairs(self):
        c = self.connect(["n0", "n1"], ["n0", "n1"], 'echo Hi; exec bash -c "${@: -1}"')
        self.assertEqual(c["status"], "pass")
        self.assertEqual(c["summary"], "A -> B: all 4 NIC pairs work")  # one direction

    def test_one_nic_out_of_reach(self):
        c = self.connect(["n0", "n1"], ["n0", "far"])
        self.assertEqual(c["status"], "fail")
        self.assertIn("2 of 4", c["summary"])
        self.assertIn("every pair with far of B", c["summary"])
        ((said, same),) = c["evidence"]["pairs"][0]["fail"].items()
        self.assertIn("Completion", said)
        self.assertEqual(same, ["n0 -> far", "n1 -> far"])
        self.assertEqual(c["next"]["cmd"], "ip route get 192.168.1.1 from 192.168.1.1")
        self.assertEqual((c["next"]["run_by"], c["next"]["exec_on"]), ("agent", "A"))

    def test_silence_is_a_failure(self):
        with mock.patch.object(probe, "PAIR_TIMEOUT", 1):  # the summary only
            c = self.connect(["n0"], ["mute"])
        self.assertEqual(c["status"], "fail")
        self.assertIn("no NIC of A", c["summary"])

    def test_rail_only(self):
        c = self.connect(["x0", "x1"], ["x0", "x1"])
        self.assertEqual(c["status"], "warn")
        self.assertIn("rail-only", c["summary"])

    def test_rail_only_with_a_nic_missing_or_not_tested(self):
        def judge(a_lacks=(), b_lacks=(), broken=(), untested=()):
            """rdma.connect and bw.inter of 8 NICs, where only equal numbers are connected."""
            res = {}
            for x, y in itertools.product(range(8), repeat=2):
                if x not in a_lacks and y not in b_lacks:
                    status = "pass" if x == y and x not in broken else "fail"
                    status = "skipped" if x == y and x in untested else status
                    res[f"ionic_{x}", f"ionic_{y}"] = [status, "why"]
            rows = [(*p, "371" if r[0] == "pass" else "x", "") for p, r in res.items()]
            ends = ("{} of A", "{} of B")
            bw = probe.judge_bw({("bw.inter", "host"): rows}, False, ends)
            return *probe.judge_connect("A", "B", res), bw

        for lacks in ({"b_lacks": [3]}, {"a_lacks": [2], "b_lacks": [5]}):
            status, text, bw = judge(**lacks)
            self.assertEqual((status, bw["status"]), ("warn", "warn"), lacks)
            self.assertIn("rail-only", text)
            # ionic_3 of A has no counterpart: nothing is known about it
            self.assertNotIn("failed_nics", bw["evidence"])
            self.assertNotIn("same number that fail", bw["summary"])
        status, text, bw = judge(b_lacks=[3], broken=[5])
        self.assertEqual((status, bw["status"]), ("fail", "fail"))
        self.assertIn("every pair with ionic_5 of A, ionic_5 of B", text)
        both = ["ionic_5 of A", "ionic_5 of B"]
        self.assertEqual(bw["evidence"]["failed_nics"], both)
        self.assertIn("same number that fail: ionic_5 -> ionic_5;", bw["summary"])

        status, text, _ = judge(untested=[5])
        self.assertEqual(status, "warn")
        self.assertIn("same number work as far as tested, 56 of 56 other", text)
        self.assertIn("rail-only", text)
        self.assertTrue(text.endswith("; 1 could not be tested"), text)
        status, text, _ = judge(untested=range(8))  # nothing works
        self.assertEqual(status, "fail")
        self.assertIn("56 of 64 NIC pairs do not work; 8 could not be tested", text)
        # hosts that name their NICs differently: in order
        pairs = [("a0", "b1"), ("a0", "b2"), ("a7", "b1"), ("a7", "b2")]
        self.assertEqual(probe.rails(pairs), [("a0", "b1"), ("a7", "b2")])

    def test_a_nic_that_fails_by_itself_is_named_from_both_ends(self):
        why = {
            "ill": "Couldn't allocate MR with error=19",
            "shut": "Couldn't get context for the device",
        }
        for nic, said in why.items():
            for left, right, host in (
                (["n0", nic], ["n0", "n1"], "A"),
                (["n0", "n1"], ["n0", nic], "B"),
            ):
                c = self.connect(left, right)
                self.assertEqual(c["status"], "fail")
                self.assertIn("2 of 4 NIC pairs do not work", c["summary"])
                self.assertIn(f"every pair with {nic} of {host}", c["summary"])
                self.assertEqual(list(c["evidence"]["pairs"][0]["fail"]), [said])
                self.assertNotIn("cmd", c["next"])  # no route explains it
                self.assertIn(f"{nic} of {host}", c["next"]["note"])
                self.assertIn("rdma.register", c["next"]["note"])
        # next to a NIC out of reach, whose route is worth a look
        c = self.connect(["ill", "n1"], ["n0", "far"])
        self.assertIn("ip route get", c["next"]["cmd"])
        self.assertIn("n1 -> far", c["next"]["note"])

    def test_a_test_that_did_not_run_is_not_a_failure(self):
        for right in (["dead"], ["n0", "dead"], ["old"]):
            c = self.connect(["n0"], right)
            self.assertEqual((c["status"], c["reason"]), ("skipped", "test_failed"))
        self.assertEqual(self.connect(["n0"], ["n0"], "exit 255")["status"], "skipped")

    def test_a_host_reached_over_its_loopback_names_an_address_the_peer_can_use(self):
        """The way back: ssh to this host itself arrives at 127.0.1.1, which is no address
        for the client on the other host."""
        routes = {socket.AF_INET: "10.9.8.7"}

        class Lookup:  # socket.socket: what a UDP connect() finds as the source address
            def __init__(self, family, kind):
                self.family = family

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def connect(self, far):
                if self.family not in routes:
                    raise OSError("Network is unreachable")

            def getsockname(self):
                return (routes[self.family], 4242)

        with mock.patch.object(probe.socket, "socket", Lookup):
            self.assertEqual(probe.reachable("127.0.1.1"), "10.9.8.7")
            self.assertEqual(probe.reachable("::1"), "10.9.8.7")
            for as_it_is in ("10.1.2.3", "fd00::5", "localhost"):
                self.assertEqual(probe.reachable(as_it_is), as_it_is)
            routes = {socket.AF_INET6: "fd00::7"}
            self.assertEqual(probe.reachable("127.0.0.1"), "fd00::7")
            routes = (
                {}
            )  # no route: as before, and the test says that it could not connect
            self.assertEqual(probe.reachable("127.0.1.1"), "127.0.1.1")

    def test_nothing_to_test_with(self):
        full = {"rdma_nics": {"n0": 1}, "perftest": "/x"}
        for facts, status in (
            ({**full, "rdma_nics": {}}, "blocked"),
            ({**full, "perftest": None}, "skipped"),
        ):
            c = probe.connect([("A", None, full), ("B", "b", facts)], [])
            self.assertEqual(c["status"], status)
        # what is missing, and where: for a person, not a command
        self.assertEqual(c["next"]["run_by"], "human")
        self.assertIn("perftest on B", c["next"]["note"])
        self.assertNotIn("cmd", c["next"])
        self.assertIsNone(probe.connect([("A", None, full), ("B", "b", None)], []))


class TrafficTests(Base):
    """--traffic with a script in place of env_check.sh that only writes its numbers."""

    def rows(self, table, value="371.2", limit="", **odd):
        nics = ("n0", "n1")
        return [
            (table, a, b, odd.get(f"{a}_{b}", value), limit)
            for a in nics
            for b in nics
            if a == b or "serial" not in table and "atomic" not in table
        ]

    def healthy(self):
        return {
            "intra": self.rows("intra-node BW", n0_n0="-", n1_n1="-"),
            "inter": self.rows("inter-node BW"),
            "mesh": self.rows("inter-node BW GPU memory"),
            "gpu": self.rows("inter-node BW GPU memory serial", "380", "300"),
            "lat": self.rows("inter-node latency", "5.7"),
            "atomic": self.rows("atomic host", "3/3"),
            "atomic_gpu": self.rows("atomic gpu", "ok"),
        }

    def check(self, *argv, said="", yes=True, peer=True, rc=None, **tables):
        text = "\n".join("\t".join(r) for t in tables.values() for r in t)
        (self.tmp / "numbers").write_text(text + "\n")
        fake = self.tmp / "env_check.sh"
        # like the real one, it sends nothing unless it is told that this was agreed
        test = f'[[ " $* " == *" --yes "* ]] || exit 2; cat {self.tmp}/numbers'
        script(fake, f'{test} >"$MORI_CHECK_RESULTS"; echo "$*"; {said}')
        works = {"id": "rdma.connect", "status": "pass", "summary": ""}
        runs = {None: self.a.probe(), "node-b": self.b.probe()}
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(probe, "run_probe", lambda t, *_: (runs[t], None)),
            mock.patch.object(probe, "probe", return_value=runs[None]),
            mock.patch.object(probe, "connect", return_value=works),
            mock.patch.object(probe, "SCRIPT", fake),
            mock.patch.object(probe.sys, "stdin", io.StringIO()),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            argv = [*argv, "--json", "--traffic", *(["--yes"] if yes else [])]
            try:
                got = probe.main(["node-b", *argv] if peer else argv)
            except SystemExit as exc:
                got = exc.code
        if rc is not None:
            self.assertEqual(got, rc, err.getvalue())
            return json.loads(err.getvalue().splitlines()[-1])["error"]
        res = json.loads(out.getvalue())
        if "hosts" in res:
            self.contract(res)
        checks = res.get("compare", []) + res.get("checks", [])
        for h in res.get("hosts", {}).values():
            checks += h["checks"]
        return res, {c["id"]: c for c in checks}

    def test_healthy(self):
        res, c = self.check(**self.healthy())
        self.assertEqual((res["verdict"], res["unchecked"]), ("pass", []))
        self.assertNotIn("traffic.inter", c)
        self.assertEqual({c[i]["status"] for i in probe.TRAFFIC}, {"pass"})
        self.assertEqual(c["bw.inter"]["evidence"]["gpu"]["n0 -> n0"], 380)
        self.assertEqual(c["bw.intra"]["evidence"]["pairs"], 2)
        self.assertNotIn("next", c["bw.inter"])
        # whose NICs the pairs are: only bw.intra is this host's alone
        for i in probe.TRAFFIC:
            first = c[i]["summary"].startswith("node-a -> node-b: ")
            self.assertEqual(first, i != "bw.intra", i)

    def test_needs_consent_and_says_who_is_there(self):
        users = {"bob": {"python3": 8}}
        busy = self.b.probe()
        busy["facts"]["gpu_users"] = users
        with mock.patch.object(self.b, "probe", return_value=busy):
            err = self.check(yes=False, rc=2)
        self.assertEqual(err["kind"], "confirmation_required")
        self.assertIn("bob on the GPUs of node-b", err["details"]["busy"])

    def test_faults(self):
        t = self.healthy()
        t["inter"] = self.rows("inter-node BW", n0_n1="x")
        t["mesh"] = self.rows("inter-node BW GPU memory", n0_n1="-")
        t["gpu"] = self.rows(
            "inter-node BW GPU memory serial", "380", "300", n1_n1="90"
        )
        t["atomic"] = self.rows("atomic host", "3/3", n1_n1="2/3")
        res, c = self.check(**t)
        self.assertEqual(c["bw.inter"]["status"], "fail")
        self.assertIn("below 300: n1 -> n1", c["bw.inter"]["summary"])
        self.assertEqual(c["bw.inter"]["evidence"]["failed"], ["n0 -> n1"])
        self.assertNotIn("gpu_failed", c["bw.inter"]["evidence"])
        # next: the same test from the other end, which is a load there too
        nxt = c["bw.inter"]["next"]
        self.assertEqual(nxt["cmd"], "mori check node-a --json --traffic")
        where = (nxt["run_by"], nxt["exec_on"], nxt["targets"])
        self.assertEqual(where, ("ask_first", "node-b", ["node-a"]))
        self.assertEqual(
            c["rdma.atomic"]["evidence"]["runs_passed"], {"n1 -> n1": "2/3"}
        )
        self.assertEqual(c["latency.inter"]["status"], "pass")

    def test_a_slow_nic_is_not_a_pass(self):
        # one slow pair says nothing: several run at once, and share NICs and switch ports
        t = self.healthy()
        t["inter"] = self.rows("inter-node BW", n0_n1="170")
        c = self.check(**t)[1]["bw.inter"]
        self.assertEqual((c["status"], c["evidence"]["min"]), ("pass", 170))
        self.assertNotIn("next", c)
        # a NIC that is slow in all of its pairs is said, with its best one
        t["inter"] = self.rows("inter-node BW", n0_n1="170", n1_n1="174.3")
        t["intra"] = self.rows("intra-node BW", n0_n0="-", n1_n1="-", n0_n1="100")
        t["lat"] = self.rows("inter-node latency", "5.7", n0_n1="40")
        c = self.check(**t)[1]
        said = "slow in every pair: n1 of node-b (174.3 Gb/s at best, the other NICs 371.2)"
        self.assertIn(said, c["bw.inter"]["summary"])
        self.assertEqual(
            c["bw.inter"]["evidence"]["slow_nics"], {"n1 of node-b": 174.3}
        )
        self.assertEqual(c["bw.inter"]["next"]["exec_on"], "node-b")
        self.assertIn("from n0, to n1 (100 Gb/s", c["bw.intra"]["summary"])
        self.assertEqual({c[i]["status"] for i in ("bw.inter", "bw.intra")}, {"warn"})
        # no rule for latency yet: the pair is in the evidence only
        self.assertEqual(c["latency.inter"]["status"], "pass")
        self.assertEqual(
            c["latency.inter"]["evidence"]["far_from_median"], {"n0 -> n1": 40}
        )

    def test_a_nic_that_fails_in_every_pair_is_a_failure(self):
        nics = [f"ionic_{i}" for i in range(8)]

        def intra(broken):
            rows = [
                (a, b, "-" if a == b else "x" if broken(a, b) else "371", "")
                for a in nics
                for b in nics
            ]
            return probe.judge_mesh("bw.intra", rows, "Gb/s")

        c = intra(lambda a, b: "ionic_7" in (a, b))
        self.assertEqual(c["status"], "fail")
        self.assertIn("42 of 56 NIC pairs work", c["summary"])
        self.assertIn("failed in every pair: ionic_7", c["summary"])
        self.assertEqual(c["evidence"]["failed_nics"], ["ionic_7"])
        c = intra(lambda a, b: b == "ionic_7" or a == "ionic_2")  # one way only
        self.assertEqual(c["evidence"]["failed_nics"], ["from ionic_2", "to ionic_7"])
        c = intra(lambda a, b: a == "ionic_1" and b != "ionic_0")  # no NIC's fault
        self.assertEqual(c["status"], "warn")
        self.assertNotIn("failed_nics", c["evidence"])
        self.assertEqual(intra(lambda a, b: True)["summary"], "no NIC pair works")
        # between two hosts, with the name of the host
        t = self.healthy()
        t["inter"] = self.rows("inter-node BW", n0_n1="x", n1_n1="x")
        t["lat"] = self.rows("inter-node latency", "5.7", n0_n1="x", n1_n1="x")
        c = self.check(**t)[1]
        for i in ("bw.inter", "latency.inter"):
            self.assertEqual(c[i]["status"], "fail", i)
            self.assertEqual(c[i]["evidence"]["failed_nics"], ["n1 of node-b"], i)
        self.assertEqual(c["bw.inter"]["evidence"]["gpu"]["n0 -> n0"], 380)

    def test_what_two_hosts_measured(self):
        # n06 -> n08 on 2026-12-28: every NIC reaches 358 to 390 Gb/s at best, a quarter of
        # the pairs half of that. Nothing is wrong there, and nothing may be said
        real = """356.45 187.37 357.94 334.95 323.29 168.60 154.27 160.80
            389.67 390.09 390.30 358.98 389.75 363.71 384.42 381.22
            229.78 225.70 356.95 383.12 388.97 248.34 373.84 323.05
            389.80 261.50 252.26 389.94 377.48 374.86 364.28 364.47
            390.26 334.74 377.74 351.55 359.51 287.91 216.71 360.12
            389.95 348.16 389.95 390.13 355.37 336.03 277.34 228.45
            226.57 390.07 359.97 352.01 389.95 382.12 203.10 233.66
            372.45 327.79 390.14 354.41 348.50 322.43 308.15 390.49"""
        rows = [
            (f"ionic_{i}", f"ionic_{j}", v, "")
            for i, line in enumerate(real.splitlines())
            for j, v in enumerate(line.split())
        ]
        c = probe.judge_mesh("bw.inter", rows, "Gb/s")
        self.assertEqual((c["status"], c["evidence"]["min"]), ("pass", 154.27))
        self.assertNotIn("slow_nics", c["evidence"])
        # the same table with a NIC of the peer at half speed
        rows = [(a, b, "195.1" if b == "ionic_5" else v, x) for a, b, v, x in rows]
        c = probe.judge_mesh("bw.inter", rows, "Gb/s")
        self.assertEqual(c["evidence"]["slow_nics"], {"to ionic_5": 195.1})

    def test_gpu_memory_only_fails(self):
        t = self.healthy()
        t["gpu"] = self.rows("inter-node BW GPU memory serial", "380", "300", n0_n0="x")
        c = self.check(**t)[1]["bw.inter"]
        self.assertEqual(
            (c["status"], c["evidence"]["gpu_failed"]), ("fail", ["n0 -> n0"])
        )

    def test_gpu_memory_not_tested_is_not_a_pass(self):
        t = self.healthy()
        del t["mesh"], t["gpu"], t["atomic_gpu"]
        c = self.check(**t)[1]
        self.assertEqual(
            {c[i]["status"] for i in ("bw.inter", "rdma.atomic")}, {"warn"}
        )
        c = self.check("--no-gpu-mem", **t)[1]  # asked for
        self.assertEqual(
            {c[i]["status"] for i in ("bw.inter", "rdma.atomic")}, {"pass"}
        )

    def test_a_run_that_stopped_early(self):
        res, c = self.check(
            said="echo '[FAIL] cannot ping node-b'; exit 1",
            intra=self.healthy()["intra"],
        )
        self.assertEqual(c["bw.intra"]["status"], "pass")
        self.assertEqual(c["bw.inter"]["status"], "skipped")
        self.assertIn("cannot ping node-b", c["bw.inter"]["summary"])
        self.assertIn("bw.inter", res["unchecked"])

    def test_this_host_only(self):
        res, c = self.check(peer=False, **self.healthy())
        self.assertEqual(c["bw.intra"]["status"], "pass")
        self.assertEqual(c["bw.inter"]["status"], "not_run")

    def test_not_run_while_something_is_broken(self):
        self.b.qos = {d: qos_block(prio=4) for d in self.b.qos}
        c = self.check(said="exit 9")[1]
        self.assertEqual(c["traffic.inter"]["status"], "blocked")

    def test_usage(self):
        for argv in (["node-c"], ["--only", "qos"], ["--no-local"]):
            self.assertEqual(self.check(*argv, rc=2)["kind"], "usage")

    def test_env_check_writes_its_numbers(self):
        src = (TOOLS / "env_check.sh").read_text()
        parts = [src[src.index(f"\n{f}() {{") :] for f in ("result", "mesh_report")]
        code = parts[0].split("\n\n")[0] + parts[1].split("\n}\n")[0] + "\n}\n"
        code += """log_ok() { :; }; log_warn() { :; }; GREEN= RED= NC= MESH_PARALLEL=1
        declare -A C=([0,0]=371.2 [0,1]=x); R=(n0) S=(n0 n1)
        mesh_report C R S "inter-node BW" Gbps int >/dev/null"""
        env = {**os.environ, "MORI_CHECK_RESULTS": str(self.tmp / "r")}
        subprocess.run(["bash", "-c", code], env=env, check=True)
        rows = [r.split("\t") for r in (self.tmp / "r").read_text().splitlines()]
        self.assertEqual(
            [r[1:4] for r in rows], [["n0", "n0", "371.2"], ["n0", "n1", "x"]]
        )
        self.assertTrue(all(r[0] in probe.TABLES for r in rows))
        for title in ("intra-node BW", "inter-node BW", "inter-node latency"):
            self.assertIn(f'"{title}"', src)

    def test_env_check_orders_its_pairs_and_sends_them_in_moris_class(self):
        """mesh_execute alone, with a perftest that only logs how it was started."""
        src = (TOOLS / "env_check.sh").read_text()
        code = src[src.index("\nmesh_execute() {") :].split("\n}\n")[0] + "\n}\n"
        tool = self.tmp / "ib_write_bw"
        answer = 'echo "$*" >>"$LOG"; echo " 65536 1000 0.00 371.20 0.7"'
        script(
            tool, f"#!/bin/bash\n[[ ${{@: -1}} == localhost ]] || exit 0\n{answer}\n"
        )
        # one at a time, so that the log is the order; the real one runs 8 at once
        code += f"""MESH_CLI_BIN={tool} MESH_SRV_BIN={tool} MESH_SRV_TIMEOUT=6 MESH_CLI_TIMEOUT=3
        MESH_SRV_WAIT_LOCAL=0 MESH_RETRIES=0 MESH_PARALLEL=1 MESH_USE_GPU= MSG_SIZE=65536
        BW_QP=4 IB_PORT=18515 MORI_RDMA_SL=3 MORI_RDMA_TC=104
        R=(a0 a1 a2 a3 a4 a5 a6 a7) S=(b0 b1 b2 b3 b4 b5 b6 b7) T=(c0 c1 c2)
        declare -A C=() D=() G=(); for d in "${{R[@]}}" "${{S[@]}}" "${{T[@]}}"; do G[$d]=1; done
        mesh_execute C ib_write_bw localhost false 1000 G G R S
        mesh_execute D ib_write_bw localhost false 1000 G G R T
        echo "${{#C[@]}} ${{#D[@]}} ${{C[7,0]}}" """
        env = {**os.environ, "LOG": str(self.tmp / "log")}
        out = subprocess.run(["bash", "-c", code], env=env, stdout=subprocess.PIPE)
        self.assertEqual(out.stdout.split(), [b"64", b"24", b"371.20"])
        runs = [line.split() for line in (self.tmp / "log").read_text().splitlines()]

        def pair(run, columns):  # (row, column) of a probe, from its NIC and its port
            port = int(run[run.index("-p") + 1]) - 18515
            return int(run[run.index("-d") + 1][1:]), port % columns

        square = [pair(r, 8) for r in runs[:64]]
        self.assertEqual(len(set(square)), 64)  # every pair, once
        self.assertEqual(len({pair(r, 3) for r in runs[64:]}), 24)  # 8 x 3 NICs too
        for at in range(0, 64, 8):  # what runs at once: 8 pairs on 16 different NICs
            rows, columns = zip(*square[at : at + 8])
            self.assertEqual((len(set(rows)), len(set(columns))), (8, 8), at)
        # as a MORI job sends: the service level alone leaves the packets in another class
        for r in runs:
            at = r.index("--sl")
            self.assertEqual(r[at : at + 4], ["--sl", "3", "--tclass", "104"])

    def old_check_asks(self, setup, answer=None):
        """(exit status, stdout, stderr) of the question `mori check [PEER]` asks before it
        sends traffic; answer: what is typed at a terminal, None: there is none. Only the
        question is run: the script itself would load this host."""
        src = (TOOLS / "env_check.sh").read_text()
        # asked once the arguments are known, before anything else runs
        self.assertIn('\nparse_args "$@"\n', src)
        self.assertLess(src.index("\nconfirm_traffic\n"), src.index("\nrequire_cmd()"))
        code = src[src.index("\nconfirm_traffic() {") :].split("\n}\n")[0] + "\n}\n"
        code = f"{setup}{code}confirm_traffic; echo went on"
        stdin, tty = subprocess.DEVNULL, None
        if answer is not None:
            tty, stdin = pty.openpty()
            os.write(tty, f"{answer}\n".encode())
        try:
            p = subprocess.run(
                ["bash", "-c", code], stdin=stdin, capture_output=True, timeout=30
            )
        finally:
            for fd in (tty, stdin) if tty else ():
                os.close(fd)
        return p.returncode, p.stdout.decode(), p.stderr.decode()

    def test_the_old_check_does_not_send_traffic_unasked(self):
        rc, out, err = self.old_check_asks("ASSUME_YES=false PEER_IP=10.0.0.2")
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("this host and 10.0.0.2", err)
        self.assertIn("--yes", err)
        rc, out, _ = self.old_check_asks("ASSUME_YES=true PEER_IP=")
        self.assertEqual((rc, out), (0, "went on\n"))
        for answer, want in (("y", (0, "went on\n")), ("", (2, "")), ("yes", (2, ""))):
            rc, out, _ = self.old_check_asks("ASSUME_YES=false PEER_IP=", answer)
            self.assertEqual((rc, out), want, answer)
        src = (TOOLS / "env_check.sh").read_text()
        self.assertIn("--yes)              ASSUME_YES=true ;;", src)


class RecordTests(Base):
    """`mori record` with an `ssh` that runs the command here and a fake recorder."""

    HERE = 'exec bash -c "${@: -1}"'
    # as if on another host: with an identity of its own
    PEER = (
        """export PEER="${@: -2:1}"
        cat() { [[ $1 == */boot_id ]] && echo "$PEER" || command cat "$@"; }
        export -f cat; [[ $PEER != *.2 ]] || sleep 0.5; """
        + HERE
    )

    def record(self, *argv, ssh=PEER, refuses=None):
        bin_ = self.tmp / "bin"
        bin_.mkdir(exist_ok=True)
        script(bin_ / "ssh", "#!/bin/bash\n" + ssh)
        tool = self.tmp / "ainic-netmon"
        script(
            tool,
            '#!/bin/bash\nmkdir "$4" && echo "${PEER:-} $*" >"$4/nic_meta.json"\n',
        )
        reports = []

        def report(argv):
            reports.append(argv)
            if refuses:
                raise SystemExit(refuses)

        err = io.StringIO()
        env = {"PATH": f"{bin_}:{os.environ['PATH']}", "TMPDIR": str(self.tmp / "t")}
        (self.tmp / "t").mkdir(exist_ok=True)
        with mock.patch.dict(os.environ, env), contextlib.redirect_stderr(err):
            with mock.patch.object(probe.sys, "stdin", io.StringIO()):
                rc = probe.record_main(
                    [*argv, "-o", str(self.tmp / "out")], tool, report
                )
        return rc, reports, err.getvalue()

    def test_needs_consent(self):
        rc, reports, err = self.record("peer")
        self.assertEqual((rc, reports), (2, []))
        self.assertIn("--yes", err)
        self.assertFalse((self.tmp / "out").exists())

    def test_records_every_host_and_cleans_up(self):
        rc, reports, err = self.record("p1", "p2", "--no-local", "--yes", "-d", "5s")
        self.assertEqual(rc, 0, err)
        dirs = [str(self.tmp / "out" / p) for p in ("p1", "p2")]
        self.assertEqual(reports, [["summary", *dirs]])
        self.assertIn("-d 5s", (self.tmp / "out/p1/nic_meta.json").read_text())
        self.assertEqual(list((self.tmp / "t").iterdir()), [])
        shutil.rmtree(self.tmp / "out")

    def test_hosts_that_differ_after_the_last_dot(self):
        # 10.0.0.2 answers later: its reply must not be the file 10.0.0.1 used and removed
        peers = ("10.0.0.1", "10.0.0.2")
        rc, _, err = self.record(*peers, "--no-local", "--yes", "-d", "1s")
        self.assertEqual(rc, 0, err)
        for ip in peers:
            self.assertIn(ip, (self.tmp / "out" / ip / "nic_meta.json").read_text())
        self.assertEqual(sorted(p.name for p in (self.tmp / "out").iterdir()), [*peers])

    def test_a_login_banner_comes_before_the_files(self):
        for banner in ("echo Welcome", "printf 'no newline at the end'"):
            ssh = f"{banner}; {self.PEER}"
            rc, _, err = self.record("p1", "--no-local", "--yes", "-d", "1s", ssh=ssh)
            self.assertEqual(rc, 0, err)
            self.assertEqual(
                [p.name for p in (self.tmp / "out/p1").iterdir()], ["nic_meta.json"]
            )
            shutil.rmtree(self.tmp / "out")
        rc, _, err = self.record("p1", "--no-local", "--yes", ssh="echo Welcome")
        self.assertEqual(rc, 4)
        self.assertIn("unreadable reply", err)

    def test_this_host_named_as_a_peer(self):
        # both recordings would go to one directory: refused before anything is recorded
        me = os.uname().nodename.split(".")[0]
        with self.assertRaises(SystemExit) as e:
            self.record(me, "--yes")
        self.assertEqual(e.exception.code, 2)
        self.assertFalse((self.tmp / "out").exists())
        rc, reports, err = self.record(me, "--no-local", "--yes")
        self.assertEqual((rc, len(reports)), (0, 1), err)

    def test_one_host_by_two_names(self):
        # its full name, an address, an alias: only the host itself can tell
        for argv, both in (
            (["10.0.0.7"], "this host = 10.0.0.7"),
            (["n1", "n1-ib", "--no-local"], "n1 = n1-ib"),
        ):
            stop = mock.patch.object(probe.Parser, "error", side_effect=SystemExit)
            with stop as error, self.assertRaises(SystemExit):
                self.record(*argv, "--yes", ssh="echo -n Welcome; " + self.HERE)
            self.assertIn(
                f"the same host is given twice: {both}", error.call_args[0][0]
            )
            self.assertFalse((self.tmp / "out").exists())

    def test_the_one_file_is_mori_record_too(self):
        cmd = [sys.executable, str(TOOLS / "mori_probe.py")]
        for mode, usage in ((["--record"], b"mori record"), ([], b"mori check --json")):
            p = subprocess.run([*cmd, *mode, "--help"], stdout=subprocess.PIPE)
            self.assertEqual(p.returncode, 0)
            self.assertTrue(p.stdout.startswith(b"usage: " + usage), p.stdout[:40])

    def test_unreachable_peer(self):
        rc, reports, err = self.record(
            "peer", "--yes", ssh="echo Permission denied >&2; exit 255"
        )
        self.assertEqual((rc, reports), (4, []))
        self.assertIn("Permission denied", err)

    def test_a_host_that_hangs_after_the_login(self):
        with mock.patch.object(probe, "RUNNING_TIMEOUT", 0.3):
            rc, reports, err = self.record("peer", "--yes", ssh="exec sleep 9")
        self.assertEqual((rc, reports), (4, []))
        self.assertIn("peer: no answer within 0.3 s", err)
        self.assertFalse((self.tmp / "out").exists())

    def test_a_summary_that_fails(self):
        argv = ("p1", "p2", "--no-local", "--yes", "--json", "-d", "1s")
        for refuses in ("p2: unsupported format_version 1", 1):  # 1: numpy is missing
            rc, _, err = self.record(*argv, refuses=refuses)
            last = json.loads(err.splitlines()[-1])["error"]
            self.assertEqual((rc, last["kind"]), (4, "no_summary"))
            self.assertEqual(len(last["details"]["recordings"]), 2)
            self.assertIn(str(refuses), err)
            shutil.rmtree(self.tmp / "out")
        # a host that was not recorded is still reported
        ssh = "[[ $* != *tar* || $* != *p2* ]] || exit 9; " + self.PEER
        rc, _, err = self.record(*argv, refuses="p1: no", ssh=ssh)
        last = json.loads(err.splitlines()[-1])["error"]
        self.assertEqual((rc, last["kind"]), (4, "host_failed"))
        self.assertEqual(list(last["details"]["hosts"]), ["p2"])

    def test_json_errors(self):
        rc, _, err = self.record("peer", "--json")
        last = json.loads(err.splitlines()[-1])["error"]
        self.assertEqual((rc, last["kind"]), (2, "confirmation_required"))
        self.assertIn("--yes", last["hint"])
        rc, _, err = self.record("peer", "--json", "--yes", ssh="exit 127")
        last = json.loads(err.splitlines()[-1])["error"]
        self.assertEqual((rc, last["kind"]), (4, "host_failed"))
        self.assertEqual(list(last["details"]["hosts"]), ["peer"])


STUB = r"""#!/bin/bash
# sudo, nicctl, dcb, ...: log the call, fail what $FAIL_ON matches, answer what is read
name=${0##*/}
[[ $name == sudo ]] && { name=$1; shift; }
echo "$name $*" >>"$STUB_LOG"
[[ -n "${FAIL_ON:-}" && "$name $*" == *$FAIL_ON* ]] && exit 1
case "$name $*" in
  "nicctl show qos") /bin/cat "$QOS_FILE" ;;
  "nicctl show port") /bin/cat "$PORT_FILE" ;;
  "nicctl show dcqcn"*) /bin/cat "$DCQCN_FILE" ;;
  "dcb app show dev "*) echo "dscp-prio 24:3 46:5" ;;
  "mlxconfig -d "*" q") echo "         ROCE_CC_PRIO_MASK_P1                0" ;;
esac
exit 0
"""
# The vendor of the PCI devices READLINK names; everything else is the real cat.
CAT = r"""#!/bin/bash
dev=${1#/sys/class/infiniband/}
case "$1" in
  /sys/devices/*:?7:00.1/vendor) echo 0x1dd8 ;;
  /sys/devices/*:b?:00.0/vendor) echo 0x14e4 ;;
  /sys/devices/*:0?:00.0/vendor) echo 0x15b3 ;;
  */mlx5*/ports/1/link_layer) echo Ethernet ;;
  */bnxt*/ports/1/gid_attrs/ndevs/0) echo "eth_${dev%%/*}" ;;
  /sys/*) exit 1 ;;
  *) exec /bin/cat "$@" ;;
esac
"""
# The netdev and the PCI device of an RDMA device. ionic_1 is on the card PORTS has at 16; its
# "device" is an auxiliary device, which has no "vendor" of its own.
READLINK = r"""#!/bin/bash
dev=${2#/sys/class/infiniband/} dev=${dev%%/*}
case "$2" in
  */mlx5*/device/net/*) echo "/sys/devices/pci0000:00/net/eth_$dev" ;;
  */mlx5*/device) echo "/sys/devices/pci0000:00/0000:0${dev##*_}:00.0" ;;
  */bnxt*/device) echo "/sys/devices/pci0000:00/0000:b${dev##*re}:00.0" ;;
  */ionic_1/device) echo "/sys/devices/pci0000:00/0000:16:00.0/0000:17:00.1/ionic.rdma.0" ;;
  */ionic*/device) echo "/sys/devices/pci0000:00/0000:${dev##*_}6:00.0/0000:${dev##*_}7:00.1" ;;
  *) exec /usr/bin/readlink "$@" ;;
esac
"""
# `nicctl show port`, shortened: one port as `mori setup` leaves it, one switched off.
PORTS = """
NIC  : 42424650-4c32-3530-3130-304441000000 (0000:06:00.0)

Port : 0490812b-8ee8-4242-4242-000011010000 (eth1/1)
  Spec:
    Ifindex                                  : 0x11010000
    Admin state                              : UP
    FEC type                                 : RS
    Pause type                               : PFC
    TX pause                                 : enabled
    RX pause                                 : enabled
  Status:
    Operational status                       : UP
    FEC type                                 : RS
-------------------------------------------------------------------------------------

NIC  : 42424650-4c32-3530-3130-314131000000 (0000:16:00.0)

Port : 0490812b-a190-4242-4242-000011010000 (eth1/1)
  Spec:
    Ifindex                                  : 0x11010000
    Admin state                              : DOWN
    FEC type                                 : RS
    Pause type                               : NONE
    TX pause                                 : disabled
    RX pause                                 : disabled
  Status:
    Operational status                       : DOWN
"""
SUDO_TOOLS = ("sudo", "nicctl", "dcb", "ethtool", "mlnx_qos", "mlxconfig", "mst")


def stub_host(tmp, devs, ports=PORTS, fail_on="", qos=None, dcqcn=None):
    """The environment env_setup.sh runs in without touching this host: the RDMA devices
    `devs`, and the stubs above in place of sudo and the NIC tools. Calls go to tmp/log.
    qos, dcqcn: {device: its block, where that is not the healthy one}.
    """
    bin_ = tmp / "bin"
    bin_.mkdir(exist_ok=True)
    for t in SUDO_TOOLS:
        script(bin_ / t, STUB)
    script(bin_ / "cat", CAT)
    script(bin_ / "readlink", READLINK)
    rows = "\n".join(f"    {d}   069081fffe2ba040" for d in devs)
    script(bin_ / "ibv_devices", f"#!/bin/bash\necho 'd g\n- -\n{rows}'\n")
    (tmp / "log").write_text("")
    (tmp / "ports").write_text(ports)
    for name, block, odd in (
        ("qos", lambda dev: qos_block(), qos or {}),
        ("dcqcn", dcqcn_block, dcqcn or {}),
    ):
        said = ""
        for dev in (d for d in devs if d.startswith("ionic")):
            said += f"\nNIC  : 4242-{dev} (0000:{dev[-1]}6:00.0)\n"
            said += odd.get(dev) or block(dev)
        (tmp / name).write_text(said)
    return {
        "PATH": f"{bin_}:/usr/bin:/bin",
        "HOME": str(tmp),
        "STUB_LOG": str(tmp / "log"),
        "QOS_FILE": str(tmp / "qos"),
        "PORT_FILE": str(tmp / "ports"),
        "DCQCN_FILE": str(tmp / "dcqcn"),
        "FAIL_ON": fail_on,
    }


class SetupTests(Base):
    def setup_sh(self, devs, *args, sourced=False, **host):
        env = stub_host(self.tmp, devs, **host)
        log = self.tmp / "log"
        sh = str(TOOLS / "env_setup.sh")
        if sourced:
            run = f'source "{sh}" "$@"; echo "rc=$? TC=${{MORI_RDMA_TC:-}}"; declare -F'
            cmd = ["bash", "-c", run, "bash", *args]
        else:
            cmd = ["bash", sh, *args]
        p = subprocess.run(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60
        )
        return p.returncode, p.stdout.decode(), log.read_text()

    def test_success(self):
        rc, out, _ = self.setup_sh(["ionic_0", "ionic_1"])
        self.assertEqual(rc, 0, out)
        _, out, _ = self.setup_sh(["ionic_0"], sourced=True)
        self.assertIn("rc=0 TC=104", out)

    def test_failure_is_reported(self):
        for step in (
            "update qos scheduling --priority 0,3,6",
            "update dcqcn",
            "show qos",
        ):
            rc, out, _ = self.setup_sh(["ionic_0"], fail_on=step)
            self.assertEqual(rc, 1, f"{step}: {out}")
        _, out, _ = self.setup_sh(["ionic_0"], fail_on="update dcqcn", sourced=True)
        self.assertIn("rc=1", out)

    def test_the_majority_vendor_is_configured(self):
        _, _, log = self.setup_sh([*(f"ionic_{i}" for i in range(8)), "bnxt_re0"])
        self.assertIn("nicctl update dcqcn", log)
        self.assertNotIn("dcb ", log)

    READS = ("nicctl show ", "dcb app show ", "mlxconfig -d 0000:00:00.0 q")

    def dry_run(self, devs, *args, **kw):
        """`mori setup --dry-run`: (exit status, what it says before the commands, the
        commands it lists, as the stubs log them, and what it really ran)."""
        rc, out, log = self.setup_sh(devs, "--dry-run", *args, **kw)
        head, _, rest = out.partition("\nCommands, in this order")
        cmds = [s.split("sudo ", 1)[1] for s in rest.splitlines() if " sudo " in s]
        return rc, head, cmds, log.splitlines()

    def test_dry_run_lists_the_commands_and_runs_none(self):
        for devs in (["ionic_0", "ionic_1"], ["bnxt_re0", "bnxt_re1"], ["mlx5_0"]):
            real = self.setup_sh(devs)[2].splitlines()
            shutil.rmtree(self.tmp / ".mori", ignore_errors=True)
            rc, head, listed, ran = self.dry_run(devs)
            self.assertEqual(rc, 0, head)
            for cmd in ran:  # it only reads
                self.assertTrue(cmd.startswith(self.READS), cmd)
            changes = [c for c in real if not c.startswith(self.READS)]
            # the stubs create no configfs directory: there a real run stops early
            end = next((i for i, c in enumerate(changes) if "mkdir" in c), None)
            self.assertGreater(len(changes[:end]), 5)
            self.assertEqual(listed[:end], changes[:end])
            self.assertFalse((self.tmp / ".mori").exists())  # not even its own file
        # what a real run writes once the directory is there, with the values
        _, out, _ = self.setup_sh(["bnxt_re0"], "--dry-run")
        cc = "/sys/kernel/config/bnxt_re/bnxt_re0/ports/1/cc"
        self.assertIn(f"    echo 26 | sudo tee {cc}/roce_dscp\n", out)
        self.assertIn(f"    echo 0x1 | sudo tee {cc}/apply\n", out)
        self.assertIn("    echo RoCE\\ v2 | sudo tee /sys/kernel/config/rdma_cm/", out)

    def test_dry_run_names_the_nics_ports_and_values(self):
        rc, head, _, _ = self.dry_run(["ionic_0", "ionic_1", "bnxt_re0"])
        self.assertEqual(rc, 0, head)
        for said in (
            "Vendor: ionic,",
            "    ionic_0 ionic_1\n    left as they are: bnxt_re0",
            f"from {TOOLS}/mori.conf (the template",
            "RoCE   DSCP 26 -> priority 3, lossless (PFC), 90 %",
            # by the name `mori check` gives the NIC, not only nicctl's
            "ionic_0 (0000:06:00.0) eth1/1  admin UP, pause PFC (rx enabled, tx enabled)"
            "  ->  no change",
            "ionic_1 (0000:16:00.0) eth1/1  admin DOWN, pause NONE (rx disabled, tx disabled)"
            "  ->  IS SWITCHED ON, gets PFC pause",
            "MORI_RDMA_SL=3 MORI_RDMA_TC=104",
        ):
            self.assertIn(said, head)
        # the values are those of the file a real run would read
        conf = (TOOLS / "mori.conf").read_text()
        conf = conf.replace("ROCE_PRIO=3", "ROCE_PRIO=4").replace("DSCP=26", "DSCP=24")
        (self.tmp / "conf").write_text(conf)
        args = ("--config", str(self.tmp / "conf"))
        rc, head, listed, _ = self.dry_run(["ionic_0"], *args)
        self.assertIn("RoCE   DSCP 24 -> priority 4", head)
        self.assertIn("MORI_RDMA_SL=4 MORI_RDMA_TC=96", head)
        self.assertIn(
            "nicctl update qos dscp-to-priority --dscp 24 --priority 4", listed
        )
        (self.tmp / "conf").write_text("IONIC_ROCE_PRIO=9\n")
        self.assertEqual(self.dry_run(["ionic_0"], *args)[0], 1)
        # without root the ports cannot be read: said, not left out
        _, head, listed, _ = self.dry_run(["ionic_0"], fail_on="show port")
        self.assertIn("not readable", head)
        self.assertEqual(len(listed), 20)
        rc, out, log = self.setup_sh([], "--dry-run")
        self.assertEqual((rc, log), (0, ""))
        self.assertIn("would change nothing", out)

    def test_dry_run_shows_what_the_nics_have_now(self):
        def changes(devs, conf=(), **now):
            """{what: "now -> after"}, or the one line said instead of a list."""
            text = (TOOLS / "mori.conf").read_text()
            for old, new in conf:
                self.assertIn(old, text)
                text = text.replace(old, new)
            (self.tmp / "conf").write_text(text)
            rc, head, _, _ = self.dry_run(
                devs, "--config", str(self.tmp / "conf"), **now
            )
            self.assertEqual(rc, 0, head)
            part = head.split("Changes in the values (now -> after):\n")[1]
            rows = part.split("\n\n")[0].splitlines()
            if "->" not in rows[0]:
                (row,) = rows
                return row.strip()
            return dict(re.split(r"\s{2,}", r.strip(), maxsplit=1) for r in rows)

        two = ["ionic_0", "ionic_1"]
        self.assertIn("none", changes(two))
        # an older file: the user is asked to confirm 46, and has to see that it is 48 now
        self.assertEqual(
            changes(two, [("CNP_DSCP=48", "CNP_DSCP=46")]),
            {
                "priority of DSCP 46": "0 -> 6",
                "priority of DSCP 48": "6 -> 0",
                "CNP DSCP": "48 -> 46",
            },
        )
        # the NICs are named where they do not all have the same
        odd = dcqcn_block("ionic_1", "Disabled", 24).replace("160", "80")
        self.assertEqual(
            changes(two, dcqcn={"ionic_1": odd}, qos={"ionic_1": qos_block(4, 24)}),
            {
                "priority of DSCP 24": "4 (ionic_1) -> 0",
                "priority of DSCP 26": "0 (ionic_1) -> 3",
                "bandwidth of priority 3": "unused (ionic_1) -> DWRR 90 %",
                "bandwidth of priority 4": "DWRR 90 % (ionic_1) -> unused",
                "PFC no-drop priority": "4 (ionic_1) -> 3",
                "PFC bitmap": "0x10 (ionic_1) -> 0x8",
                "DCQCN": "Disabled (ionic_1) -> Enabled",
                "CNP DSCP": "24 (ionic_1) -> 48",
                "DCQCN rate increase in AI phase": "80 (ionic_1) -> 160",
            },
        )
        # each of two NICs with another value, neither of them the new one
        got = changes(
            two, [("DCQCN_AI_RATE=160", "DCQCN_AI_RATE=300")], dcqcn={"ionic_1": odd}
        )
        self.assertEqual(
            got["DCQCN rate increase in AI phase"],
            "160 (ionic_0); 80 (ionic_1) -> 300",
        )
        # a DCQCN profile that the NICs do not have yet
        lost = "NIC 4242 (0000:06:00.0) : ERROR - DCQCN profile id 1 not found\n"
        got = changes(two, dcqcn={d: lost for d in two})
        self.assertEqual(
            (got["CNP DSCP"], got["DCQCN"]), ("none -> 48", "none -> Enabled")
        )
        for command in ("show qos", "show dcqcn"):
            self.assertIn("not readable", changes(two, fail_on=command))
        # another vendor's are not read: said, not left out
        self.assertIn("not compared", self.dry_run(["bnxt_re0"])[1])
        self.assertIn("not compared", self.dry_run(["mlx5_0"])[1])

    def test_dry_run_leaves_nothing_in_a_shell_that_sources_it(self):
        # least of all its own `sudo`, which only lists what it is given
        rc, out, log = self.setup_sh(["ionic_0"], "--dry-run", sourced=True)
        for cmd in log.splitlines():
            self.assertTrue(cmd.startswith("nicctl show "), cmd)
        self.assertTrue(out.endswith("\nNothing was changed.\nrc=0 TC=\n"), out[-200:])
        _, out, _ = self.setup_sh(["ionic_0"], sourced=True)
        self.assertTrue(out.endswith("rc=0 TC=104\ndeclare -f ionic_reset_qos\n"), out)

    def test_mori_setup_hands_dry_run_over(self):
        cli, said = load_cli(), io.StringIO()
        with mock.patch.object(cli, "_run_script", return_value=0) as run:
            with mock.patch.object(cli, "_script_path"):
                with contextlib.redirect_stderr(said):
                    cli._cmd_setup(["--dry-run", "--config", "/x/conf"])
                    self.assertEqual(said.getvalue(), "")  # nothing "will be applied"
                    cli._cmd_setup([])
        calls = [c.args for c in run.call_args_list]
        self.assertEqual(
            calls, [("setup", ["--dry-run", "--config", "/x/conf"]), ("setup", [])]
        )
        self.assertIn("will be applied", said.getvalue())
        # sourcing the script for its variables is a second setup: said, not implied
        self.assertIn("configures the NICs once more", said.getvalue())


def load_cli(path=TOOLS.parent / "python/mori/cli.py"):
    spec = importlib.util.spec_from_file_location("mori_cli", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


class PackageTests(Base):
    """What only the installed `mori` has: its version and the skills."""

    def test_both_ways_to_the_schema_agree(self):
        cli, said = load_cli(), []
        for command, argv in (("schema", ["check"]), ("check", ["--json", "--schema"])):
            out = io.StringIO()
            with (
                mock.patch.object(cli, "_version", return_value="1.2.3"),
                mock.patch.object(cli, "_probe", return_value=probe),
                contextlib.redirect_stdout(out),
            ):
                cli._COMMANDS[command][0](argv)
            said.append(json.loads(out.getvalue()))
        self.assertEqual(said[0], said[1])
        self.assertEqual(said[0]["version"], "1.2.3")

    def test_the_skills_get_into_the_package_and_out_of_it(self):
        # of setup.py only what copies them: the rest builds mori
        setup = (TOOLS.parent / "setup.py").read_text()
        tree, here = ast.parse(setup), {"Path": Path, "os": os, "shutil": shutil}
        wanted = ("_BUNDLED_TOOL_FILES", "_BUNDLED_SKILLS", "_sync_bundled_scripts")
        named = [(getattr(n, "targets", [n])[0], n) for n in tree.body]
        named = [(getattr(t, "id", getattr(t, "name", "")), n) for t, n in named]
        tree.body = [n for name, n in named if name in wanted]
        self.assertEqual(len(tree.body), len(wanted))
        here["__file__"] = str(self.tmp / "setup.py")
        exec(compile(tree, "setup.py", "exec"), here)
        (self.tmp / ".claude").symlink_to(TOOLS.parent / ".claude")
        here["_sync_bundled_scripts"]()
        package = self.tmp / "python/mori"
        files = [p for p in package.glob("skills/**/*") if p.is_file()]
        self.assertIn('"skills/*/*"', setup)  # the package data, which must cover them
        self.assertEqual(sorted(files), sorted(package.glob("skills/*/*")))

        shutil.copy(TOOLS.parent / "python/mori/cli.py", package)
        cli, to = load_cli(package / "cli.py"), self.tmp / "to"

        def skills(*argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    rc = cli._cmd_skills([*argv, *(["--dir", str(to)] if argv else [])])
                except SystemExit as exc:
                    rc = exc.code
            return rc, out.getvalue() + err.getvalue()

        have = sorted(here["_BUNDLED_SKILLS"])
        self.assertEqual(skills(), (0, "\n".join(have) + "\n"))  # none is missing
        self.assertEqual(skills("install", "mori-check")[0], 0)
        self.assertEqual([p.name for p in to.iterdir()], ["mori-check"])
        mine = to / "mori-check/SKILL.md"
        mine.write_text("changed by the user")
        rc, said = skills("install")  # the others; this one is kept, and said to be
        self.assertEqual((rc, sorted(p.name for p in to.iterdir())), (1, have))
        self.assertIn(f"kept {to / 'mori-check'} (use --force", said)
        self.assertEqual(mine.read_text(), "changed by the user")
        self.assertEqual(skills("install", "mori-check", "--force")[0], 0)
        shipped = TOOLS.parent / ".claude/skills/mori-check/SKILL.md"
        self.assertEqual(mine.read_text(), shipped.read_text())
        rc, said = skills("install", "nope")
        self.assertEqual(rc, 2)
        self.assertIn("no such skill: nope", said)


if __name__ == "__main__":
    unittest.main()
