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
"""EPv2 dispatch/combine trees and runs on one 8-GPU box or a cluster.

    EP_MACHINES=<machine file> ep.py <command> [args]

The machine file (machines.example.env) names the nodes: one node is the
intranode scope, several the internode one. Timing and the keep/reject verdict
belong to the shared harness (tools/harness/cco: ab.py, preflight.py); this
script builds the trees, launches the runs ab.py times, and runs the
correctness gate. Every GPU run, build, clone and sync holds EP_LOCK, so
campaigns started from several shells interleave and never overlap.

  status                      preflight.py on every node; exit 1 if a GPU is busy
  sync  <worktree> <tree>     copy the worktree's changed files, by content, into
                              EP_ROOT/<tree> on every node, and refresh their
                              copies in _jit-sources, which the JIT compiles (a
                              new file under src/ or include/ needs build)
  build <worktree> <tree>     sync, then compile the tree for EP_ARCH
  clone <from> <to>           copy a built tree (a device-side variant)
  run [opts] <tree> "<K=V ..>" bench|test|stress|pytest [args]
      one launch; bench results print as bench_ep's JSON table (one node) or
      RESULT_JSON lines (several nodes) for ab.py, then one summary line;
      exit 0 only when clean. Options:
        --tokens 4,128,...   token counts (one node: SWEEP; several: a launch each)
        --prof               every rank under rocprofv3, per-kernel summary
        --nic                NIC counter deltas over the run
        --timeout S          per launch (default 900)
  gate  <tree> quick|full|suite [--cases FILE]
                              the correctness gate, one line per case
  soak  <rounds> <loops> <tree:tokens:kernel[:args]>...
                              checked stress with DIAG fingerprints (several nodes)
  summary <ab.py --out dir> [--stall 1.08]
                              ab.py's verdicts again, with stalled rounds dropped
  kcheck <repo> <tu.hip>... | kcheck --example
                              compile-only VGPR/SGPR/spill/scratch/LDS/wbl2/inv
  exec  <node|all> <command>  a shell command on a node, inside the container
"""

import argparse
import concurrent.futures as cf
import contextlib
import csv
import fcntl
import glob
import hashlib
import importlib.util
import io
import json
import os
import random
import re
import runpy
import shlex
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "cco"
T2 = "tests/python/ops/dispatch_combine_v2"
INTER_TEST = f"{T2}/test_dispatch_combine_v2_internode.py"
SYNC_PATHS = [
    "src",
    "include",
    "python",
    "tests",
    "tools",
    "examples",
    "cmake",
    "CMakeLists.txt",
    "setup.py",
    "pyproject.toml",
]
SUBMODULES = ["3rdparty/spdlog", "3rdparty/msgpack-c"]
VARS = {
    "EP_SSH_OPTS": "-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o LogLevel=ERROR",
    "EP_CONTAINER": "",
    "EP_DOCKER": "docker",
    "EP_ROOT": "/work/ep",
    "EP_GPUS_PER_NODE": "8",
    "EP_ARCH": "gfx950",
    "EP_MASTER_ADDR": "",
    "EP_BASE_ENV": "",
    "EP_SHAPE": "",
    "EP_PIN": "1",
    "EP_BUILD_ENV": "BUILD_UMBP=OFF MAX_JOBS=32",
    "EP_LOCK": "~/.cache/ep_harness.lock",
    "EP_LOCAL": "~/ep_harness",
}


def die(msg, code=2):
    print(msg, file=sys.stderr)
    sys.exit(code)


# ---------------------------------------------------------------- machines


class Machines:
    def __init__(self):
        f = os.environ.get("EP_MACHINES") or os.environ.get("EP_CLUSTER")
        if not f:
            die("set EP_MACHINES to a machine file (see machines.example.env)")
        dump = (
            'source "$1" || exit 3; printf "%s\\0" "${EP_HOSTS[@]}"; printf "\\1\\0";'
            f' for v in {" ".join(VARS)}; do [ -n "${{!v+x}}" ] && printf "%s=%s\\0" "$v" "${{!v}}"; done'
        )
        dump += "; true"
        p = subprocess.run(["bash", "-c", dump, "_", f], capture_output=True, text=True)
        if p.returncode:
            die(f"cannot source {f}: {p.stderr.strip()}")
        hosts, _, rest = p.stdout.partition("\1\0")
        self.hosts = [h for h in hosts.split("\0") if h != ""] or ["local"]
        v = dict(VARS)
        v.update(kv.split("=", 1) for kv in rest.split("\0") if "=" in kv)
        self.v = v
        self.n = len(self.hosts)
        self.root = v["EP_ROOT"]
        self.gpus = int(v["EP_GPUS_PER_NODE"])
        self.logs = f"{self.root}/logs"
        self.harness = f"{self.root}/.harness"
        self.lock = os.path.expanduser(v["EP_LOCK"])
        self.local = Path(os.path.expanduser(v["EP_LOCAL"]))
        if self.n > 1 and not v["EP_MASTER_ADDR"]:
            die("several nodes need EP_MASTER_ADDR (node 0 on the control network)")

    def _argv(self, node, cmd, host_side, interactive):
        inner = f"bash -c {shlex.quote(cmd)}"
        if self.v["EP_CONTAINER"] and not host_side:
            inner = (
                f"{self.v['EP_DOCKER']} exec {'-i ' if interactive else ''}"
                f"{self.v['EP_CONTAINER']} {inner}"
            )
        host = self.hosts[node]
        if host == "local":
            return ["bash", "-c", inner], True
        return ["ssh", *shlex.split(self.v["EP_SSH_OPTS"]), host, inner], False

    def sh(self, node, cmd, stdin=None, timeout=120, host_side=False):
        """Run cmd on a node (in the container unless host_side). ssh exit 255,
        the connection itself failing, is retried when nothing is piped in."""
        argv, local = self._argv(node, cmd, host_side, stdin is not None)
        for attempt in range(3):
            try:
                p = subprocess.run(
                    argv, input=stdin, capture_output=True, timeout=timeout
                )
            except subprocess.TimeoutExpired:
                return 124, "", f"timeout after {timeout}s"
            if p.returncode != 255 or local or stdin is not None:
                break
            time.sleep(2 * (attempt + 1))
        dec = lambda b: b.decode(errors="replace")  # noqa: E731
        return p.returncode, dec(p.stdout), dec(p.stderr)

    def all(self, cmd, **kw):
        """sh on every node in parallel: [(rc, out, err)] in node order."""
        with cf.ThreadPoolExecutor(self.n) as ex:
            return list(ex.map(lambda r: self.sh(r, cmd, **kw), range(self.n)))

    def put(self, node, data, path):
        return (
            self.sh(
                node,
                f"mkdir -p {shlex.quote(os.path.dirname(path))} && "
                f"cat > {shlex.quote(path)}.tmp && mv {shlex.quote(path)}.tmp {shlex.quote(path)}",
                stdin=data,
            )[0]
            == 0
        )

    def helpers(self):
        """ep.py and the shared preflight.py, in EP_ROOT/.harness on every node."""
        files = {
            "ep.py": Path(__file__).read_bytes(),
            "preflight.py": (SHARED / "preflight.py").read_bytes(),
        }
        want = " ".join(f"{hashlib.md5(b).hexdigest()}  {n}" for n, b in files.items())
        for r, (rc, out, _) in enumerate(
            self.all(f"cd {self.harness} 2>/dev/null && md5sum {' '.join(files)}")
        ):
            if " ".join(out.split()) != " ".join(want.split()):
                for n, b in files.items():
                    self.put(r, b, f"{self.harness}/{n}")


M = None
ACTIVE_RUN = None


@contextlib.contextmanager
def held():
    os.makedirs(os.path.dirname(M.lock), exist_ok=True)
    with open(M.lock, "a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def tree_name(t):
    if not t or "/" in t or ".." in t:
        die(f"tree name only, no path: {t!r}")
    return t


# ---------------------------------------------------------------- trees


def worktree_files(wt):
    conflicted = subprocess.run(
        ["git", "-C", wt, "diff", "--name-only", "--diff-filter=U"],
        capture_output=True,
        text=True,
    ).stdout.split()
    if conflicted:
        die(f"{wt} has unresolved conflicts: {' '.join(conflicted[:5])}")
    p = subprocess.run(
        [
            "git",
            "-C",
            wt,
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
            "--",
            *SYNC_PATHS,
        ],
        capture_output=True,
    )
    if p.returncode:
        die(f"{wt} is not a git worktree")
    files = {
        f: os.path.join(wt, f)
        for f in p.stdout.decode().split("\0")
        if f
        and "/_jit-sources/" not in f
        and "__pycache__" not in f
        and not f.endswith(".so")
        and os.path.isfile(os.path.join(wt, f))
    }
    # submodules from the worktree, else from the repository's main worktree
    common = subprocess.run(
        ["git", "-C", wt, "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    for sub in SUBMODULES:
        src = os.path.join(wt, sub)
        if not os.path.isdir(src) or not os.listdir(src):
            src = os.path.join(os.path.dirname(common), sub)
        if not os.path.isdir(src) or not os.listdir(src):
            print(
                f"note: {sub} is empty in {wt} and its main worktree; the tree must have it already",
                file=sys.stderr,
            )
            continue
        for d, dirs, names in os.walk(src):
            dirs[:] = [x for x in dirs if x != ".git"]
            files.update(
                {
                    os.path.join(
                        sub, os.path.relpath(os.path.join(d, n), src)
                    ): os.path.join(d, n)
                    for n in names
                    if n != ".git"
                }
            )
    return files


def do_sync(wt, tree, quiet=False):
    wt = os.path.abspath(wt)
    src = worktree_files(wt)
    files = sorted(src)
    local = {f: hashlib.md5(Path(src[f]).read_bytes()).hexdigest() for f in files}
    dest = f"{M.root}/{tree}"
    listing = "\0".join(files).encode()
    manifest = ".ep-sync-files.json"
    skipped = tuple(
        f"{sub}/"
        for sub in SUBMODULES
        if not any(f.startswith(f"{sub}/") for f in files)
    )

    def one(r):
        # md5 of the tree's copies, then of the JIT's copies (python/mori/_jit-sources)
        _, out, _ = M.sh(
            r,
            f"mkdir -p {dest} && cd {dest} || exit 1; "
            f"if [[ -f {manifest} ]]; then cat {manifest}; fi; echo __FILES__; "
            "xargs -0 md5sum 2>/dev/null; echo __JIT__; "
            f"cd python/mori/_jit-sources 2>/dev/null && find src include -type f -print0 "
            f"2>/dev/null | xargs -0 -r md5sum",
            stdin=listing,
            timeout=600,
        )
        previous, marker, out = out.partition("__FILES__\n")
        if not marker:
            raise RuntimeError(f"n{r}: could not read sync manifest")
        previous_files = set(json.loads(previous or "[]"))
        kept = {f for f in previous_files if f.startswith(skipped)}
        removed = sorted(previous_files - src.keys() - kept)
        tree_part, _, jit_part = out.partition("__JIT__\n")
        have = dict(
            reversed(ln.split("  ", 1)) for ln in tree_part.splitlines() if "  " in ln
        )
        jit = dict(
            reversed(ln.split("  ", 1)) for ln in jit_part.splitlines() if "  " in ln
        )
        changed = [f for f in files if have.get(f) != local[f]]
        # refresh every JIT copy that differs, even when src/ is current; which
        # files the JIT gets at all is setup.py's call, so a new one needs build
        mirror = [f for f in files if f in jit and jit[f] != local[f]]
        if previous and not (changed or mirror or removed):
            return 0
        buf = io.BytesIO()
        now = time.time()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for n, f in [(f, f) for f in changed] + [
                (f"python/mori/_jit-sources/{f}", f) for f in mirror
            ]:
                data = Path(src[f]).read_bytes()
                ti = tarfile.TarInfo(n)
                ti.size, ti.mtime, ti.mode = (
                    len(data),
                    now,
                    os.stat(src[f]).st_mode & 0o777,
                )
                tar.addfile(ti, io.BytesIO(data))
        if any(Path(f).is_absolute() or ".." in Path(f).parts for f in removed):
            raise RuntimeError(f"n{r}: invalid path in sync manifest")
        stale = removed + [f"python/mori/_jit-sources/{f}" for f in removed if f in jit]
        delete = "rm -f -- " + shlex.join(stale) + " && " if stale else ""
        rc, _, err = M.sh(
            r, f"cd {dest} && {delete}tar xf -", stdin=buf.getvalue(), timeout=1800
        )
        if rc:
            raise RuntimeError(f"n{r}: unpack failed: {err.strip()[:200]}")
        snapshot = json.dumps(sorted(src.keys() | kept)).encode()
        if not M.put(r, snapshot, f"{dest}/{manifest}"):
            raise RuntimeError(f"n{r}: could not save sync manifest")
        return len(set(changed) | set(mirror) | set(removed))

    with cf.ThreadPoolExecutor(M.n) as ex:
        counts = list(ex.map(one, range(M.n)))
    if not quiet:
        print(f"synced {max(counts)} changed file(s) into {tree} on {M.n} node(s)")
    return counts


def cmd_sync(a):
    with held():
        do_sync(a.worktree, tree_name(a.tree))


def cmd_build(a):
    tree = tree_name(a.tree)
    with held():
        do_sync(a.worktree, tree)
        d = f"{M.root}/{tree}"
        # a clone carries its source tree's CMake cache, which names that tree's path
        build = (
            f"mkdir -p {M.logs} && cd {d} && rm -rf {M.root}/jit_{tree} && "
            f"{{ grep -qx 'CMAKE_HOME_DIRECTORY:INTERNAL={d}' build/CMakeCache.txt 2>/dev/null || rm -rf build; }} && "
            f"export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev0+{tree} MORI_GPU_ARCHS={M.v['EP_ARCH']} "
            f"{M.v['EP_BUILD_ENV']} && python3 setup.py build_ext --inplace > {M.logs}/build_{tree}.log 2>&1 && "
            f"PYTHONPATH={d}/python python3 -c 'import mori.ops' && echo built"
        )
        res = M.all(build, timeout=7200)
    bad = [r for r, (rc, out, _) in enumerate(res) if rc or "built" not in out]
    for r in bad:
        print(
            f"n{r}: build failed, see {M.logs}/build_{tree}.log ({res[r][2].strip()[-200:]})"
        )
    if bad:
        sys.exit(1)
    print(f"built {tree} for {M.v['EP_ARCH']} on {M.n} node(s)")


def cmd_clone(a):
    s, d = tree_name(a.src), tree_name(a.dst)
    with held():
        res = M.all(
            f"test -d {M.root}/{s} && rm -rf {M.root}/{d} {M.root}/jit_{d} && "
            f"cp -a {M.root}/{s} {M.root}/{d}",
            timeout=1800,
        )
    bad = [
        f"n{r} rc={rc} {err.strip()[:120]}" for r, (rc, _, err) in enumerate(res) if rc
    ]
    if bad:
        die("clone failed: " + "; ".join(bad), 1)
    print(f"cloned {s} -> {d} on {M.n} node(s)")


# ---------------------------------------------------------------- runs


def kfd_count():
    return [
        out.strip()
        for _, out, _ in M.all("ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l")
    ]


def reap():
    global ACTIVE_RUN
    if ACTIVE_RUN is None:
        return
    nodes, token = ACTIVE_RUN
    ACTIVE_RUN = None
    marker = shlex.quote(f"EP_HARNESS_RUN={token}")
    cmd = (
        'for pid in $(pgrep -u "$(id -u)"); do '
        f'grep -zFxq -- {marker} "/proc/$pid/environ" 2>/dev/null && '
        'kill -KILL "$pid" 2>/dev/null; done; true'
    )
    with cf.ThreadPoolExecutor(len(nodes)) as ex:
        list(ex.map(lambda node: M.sh(node, cmd, timeout=15), nodes))


def launch_cmd(r, tree, script, args, prof_dir, port):
    g = M.gpus
    if M.n == 1:
        tr = f"torchrun --standalone --nproc_per_node={g}"
    else:
        tr = (
            f"torchrun --nnodes={M.n} --node_rank={r} --nproc_per_node={g} "
            f"--master_addr={M.v['EP_MASTER_ADDR']} --master_port={port}"
        )
    py = f"{M.harness}/ep.py pin {script}" if M.v["EP_PIN"] == "1" else script
    if prof_dir:
        return (
            f"rm -rf {prof_dir}; {tr} --no-python rocprofv3 --kernel-trace --output-format csv "
            f"-d {prof_dir} -o n{r}_%pid% -- python3 {py} {args}"
        )
    return f"{tr} {py} {args}"


def one_launch(tree, env, kind, args, tag, tmo, prof):
    """Launch on every node; return log paths and failed node exit codes."""
    global ACTIVE_RUN
    token = uuid.uuid4().hex
    d = f"{M.root}/{tree}"
    shape = M.v["EP_SHAPE"]
    if kind == "pytest":
        nodes, script = [0], None
    elif M.n == 1:
        nodes = [0]
        script = f"{T2}/bench_ep.py" if kind == "bench" else f"{T2}/test_op.py"
        env = ("MODES=graph E2E_R=0 " if kind == "bench" else "") + f"{shape} {env}"
    else:
        nodes, script = list(range(M.n)), INTER_TEST
        args = f"--spawn 0 --cmd {kind} {shape} {args}"
    port = 29500 + random.randrange(400)
    prof_dir = f"{M.root}/rp/{tag}" if prof else ""

    def go(r):
        run = (
            f"python3 -m pytest -q -p no:cacheprovider {args}"
            if script is None
            else launch_cmd(r, tree, script, args, prof_dir, port)
        )
        cmd = (
            f"mkdir -p {M.logs} && cd {d} && export PYTHONPATH={d}/python:{d} "
            f"MORI_JIT_CACHE_DIR={M.root}/jit_{tree} PYTHONUNBUFFERED=1 {M.v['EP_BASE_ENV']} {env}; "
            '[ -n "${MORI_JIT_EXTRA_FLAGS:-}" ] && export MORI_JIT_EXTRA_FLAGS="${MORI_JIT_EXTRA_FLAGS//,/ }"; '
            f"EP_HARNESS_RUN={token} timeout -k 20 {tmo} {run} > {M.logs}/{tag}_n{r}.log 2>&1"
        )
        return M.sh(r, cmd, timeout=tmo + 120)

    ACTIVE_RUN = nodes, token
    try:
        with cf.ThreadPoolExecutor(len(nodes)) as ex:
            results = list(ex.map(go, nodes))
    finally:
        reap()
    failed = [f"n{r}={rc}" for r, (rc, _, _) in zip(nodes, results) if rc]
    return [f"{M.logs}/{tag}_n{r}.log" for r in nodes], failed


def grab(r, log, pattern, last=True):
    _, out, _ = M.sh(
        r,
        f"grep -aE {shlex.quote(pattern)} {log} 2>/dev/null; "
        + (
            f'echo "__LAST__ $(tail -n1 {log} 2>/dev/null | cut -c1-160)"'
            if last
            else "true"
        ),
    )
    lines = out.splitlines()
    tail = next((ln[9:] for ln in lines if ln.startswith("__LAST__ ")), "")
    return [ln for ln in lines if not ln.startswith("__LAST__ ")], tail


def inter_avg(lines):
    """D and C from the internode bench: the Average row of each table."""
    d = c = None
    sec = None
    for ln in lines:
        if "Dispatch Performance" in ln:
            sec = "d"
        elif "Combine Performance" in ln:
            sec = "c"
        elif "Average" in ln and sec:
            nums = re.findall(
                r"[-+]?\d+(?:\.\d+)?", ln
            )  # | Average | rdma | xgmi | ll | latency |
            if nums:
                if sec == "d" and d is None:
                    d = float(nums[-1])
                elif sec == "c" and c is None:
                    c = float(nums[-1])
    return d, c


def judge(kind, r0lines, tail):
    """(summary, ok) for node 0's filtered log."""
    if kind == "pytest":
        s = next(
            (
                ln
                for ln in reversed(r0lines)
                if re.search(r"\d+ (passed|failed|skipped|errors?)\b", ln)
            ),
            None,
        )
        return (
            (s, " passed" in s and not re.search(r"failed|error", s))
            if s
            else (None, False)
        )
    if any("BENCH ABORTED" in ln for ln in r0lines):
        return (
            "ABORTED " + next(ln for ln in r0lines if "BENCH ABORTED" in ln)[:120],
            False,
        )
    st = next((ln for ln in r0lines if re.search(r"# STRESS (OK|FAILED)", ln)), None)
    if st:
        return st[:160], " OK" in st
    ops = [ln for ln in r0lines if ln.startswith("# OP-")]
    if ops:
        npass = sum(": PASS" in ln for ln in ops)
        nfail = sum(": FAIL" in ln for ln in ops)
        rel = [float(m) for ln in ops for m in re.findall(r"rel_l2=([0-9.]+)", ln)]
        return (
            f"pass={npass} fail={nfail}" + (f" rel_l2<={max(rel):.4f}" if rel else ""),
            nfail == 0 and npass > 0,
        )
    npass = sum(": PASS (" in ln for ln in r0lines)
    nfail = sum(": FAIL (" in ln for ln in r0lines)
    if npass + nfail:
        return f"pass={npass} fail={nfail}", nfail == 0
    return None, False


NIC_CTRS = (
    "tx_rdma_ucast_pkts tx_rdma_retx_pkts req_rx_pkt_seq_err tx_rdma_ack_timeout "
    "req_rx_dup_response resp_rx_outouf_seq resp_rx_dup_request resp_rx_outof_buf "
    "tx_rdma_cnp_pkts rx_rdma_ecn_pkts frames_rx_pause frames_tx_pause"
).split()
NIC_SNAP = r"""
rdma link show 2>/dev/null | while read -r _ l _ _ _ _ _ nd _; do
  rdma statistic show link "$l" | tr " " "\n" | paste - -
  ethtool -S "$nd" 2>/dev/null | awk '/frames_[rt]x_pause:/ {sub(":", "", $1); print $1 "\t" $2}'
done | awk -v want="%s" 'BEGIN {n = split(want, w, " "); for (i = 1; i <= n; i++) k[w[i]] = 1}
  ($1 in k) {s[$1] += $2} END {for (c in s) print c, s[c]}'
""" % " ".join(
    NIC_CTRS
)


def nic_snap():
    snap = {}
    for r, (_, out, _) in enumerate(M.all(NIC_SNAP, host_side=True)):
        for ln in out.splitlines():
            c, _, v = ln.partition(" ")
            if v.strip().isdigit():
                snap[(r, c)] = int(v)
    return snap


def nic_report(b, a):
    print(
        "# NIC counter deltas (host-wide: valid only when nobody else is on the nodes)"
    )
    print(
        "# "
        + f"{'counter':<22}"
        + "".join(f"{'n' + str(r):>12}" for r in range(M.n))
        + f"{'total':>13}"
    )
    for c in NIC_CTRS:
        ds = [a.get((r, c), 0) - b.get((r, c), 0) for r in range(M.n)]
        print("# " + f"{c:<22}" + "".join(f"{x:>12}" for x in ds) + f"{sum(ds):>13}")
    tx = sum(
        a.get((r, "tx_rdma_ucast_pkts"), 0) - b.get((r, "tx_rdma_ucast_pkts"), 0)
        for r in range(M.n)
    )
    rx = sum(
        a.get((r, "tx_rdma_retx_pkts"), 0) - b.get((r, "tx_rdma_retx_pkts"), 0)
        for r in range(M.n)
    )
    if tx:
        print(f"# retransmitted / sent = {rx / tx * 100:.2f}%")


def run(
    tree,
    env,
    kind,
    args="",
    tokens=None,
    tag=None,
    tmo=900,
    prof=False,
    nic=False,
    echo=True,
):
    """One run (several launches for several-node --tokens). Prints results for
    ab.py and returns (summary, ok)."""
    tree = tree_name(tree)
    if kind not in ("bench", "test", "stress", "pytest"):
        die("kind is bench, test, stress or pytest")
    if kind == "stress" and M.n == 1:
        die("stress is the internode test's mode; on one box repeat gate cases instead")
    tag = tag or f"{kind}_{tree}_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    if M.sh(0, f"test -d {M.root}/{tree}")[0]:
        return f"NO RESULT: no tree {M.root}/{tree}", False
    if M.n > 1:
        for sw in ("MORI_EP_BENCH_NO_CHECK", "MORI_EP_TEST_DIAG"):
            if (
                f"{sw}=" in env
                and M.sh(0, f"grep -q {sw} {M.root}/{tree}/{INTER_TEST}")[0]
            ):
                return f"NO RESULT: {tree}'s test does not support {sw}", False
    M.helpers()
    launches = [(tag, args, None)]
    if tokens and M.n == 1:
        env = f"SWEEP={tokens} {env}"
    elif tokens:
        launches = [
            (f"{tag}_t{t}", f"--max-tokens {t} {args}", int(t))
            for t in tokens.split(",")
        ]
    pat = (
        r'"rows"|^# OP-|BENCH (ABORTED|UNCHECKED)|# STRESS|: (PASS|FAIL) \(|Performance|Average|'
        r"[0-9]+ (passed|failed|skipped|errors?)|Traceback"
    )
    summaries, ok_all = [], True
    with held():
        k0 = kfd_count()
        nb = nic_snap() if nic else None
        for t_tag, t_args, t in launches:
            logs, failed = one_launch(tree, env, kind, t_args, t_tag, tmo, prof)
            lines, tail = grab(0, logs[0], pat)
            s, ok = judge(kind, lines, tail)
            if failed:
                detail = s or tail
                s = (
                    "LAUNCH FAILED: "
                    + ", ".join(failed)
                    + (f"; {detail}" if detail else "")
                )
                ok = False
            elif kind == "bench" and M.n == 1:
                rows = []
                for ln in lines:
                    if '"rows"' in ln and ln.lstrip().startswith("{"):
                        if echo:
                            print(ln.strip())
                        rows += json.loads(ln.strip()).get("rows", [])
                if rows:
                    multi = len({(x.get("backend"), x.get("mode")) for x in rows}) > 1
                    # a point that failed its check has err_msg and no timings
                    s = " | ".join(
                        (f"{x.get('backend')}/{x.get('mode')} " if multi else "")
                        + (
                            f"T={x['m']} ERR {x['err_msg']}"
                            if x.get("err_msg")
                            else f"T={x['m']} D={x['dispatch_us']:.1f} C={x['combine_us']:.1f}"
                        )
                        for x in rows
                    )
                    if any(x.get("verified") == "none" for x in rows):
                        s += " UNCHECKED"
                    ok = not any(x.get("err_msg") for x in rows)
            elif kind != "pytest":
                # ab.py reads these; one record per launch, none when nothing came out
                mt = re.findall(r"--max-tokens\s+(\d+)", f"{M.v['EP_SHAPE']} {t_args}")
                m = t if t is not None else (int(mt[-1]) if mt else None)
                rec = {"tag": t_tag, "tree": tree, "m": m}
                if kind == "bench":
                    d, c = inter_avg(lines)
                    if d is not None and c is not None and not s:
                        unchecked = any("BENCH UNCHECKED" in ln for ln in lines)
                        rec.update(
                            pair_us=round(d + c, 3),
                            dispatch_us=d,
                            combine_us=c,
                            unchecked=unchecked,
                            validated=True,
                        )  # a ceiling run is still a result
                        s, ok = (
                            f"T={m} D {d} C {c}" + (" UNCHECKED" if unchecked else ""),
                            True,
                        )
                elif s and kind == "stress":
                    rec.update(stress="OK" if ok else "FAILED", validated=ok)
                elif s:
                    rec.update(
                        {
                            k: float(v) if "." in v else int(v)
                            for k, v in re.findall(r"(pass|fail|rel_l2)<?=([0-9.]+)", s)
                        },
                        validated=ok,
                    )
                if echo and "validated" in rec:
                    print("RESULT_JSON " + json.dumps(rec))
            if M.n > 1 and kind in ("test", "stress"):
                for r in range(M.n):
                    diag, _ = grab(
                        r, f"{M.logs}/{t_tag}_n{r}.log", "^# DIAG", last=False
                    )
                    for ln in diag[:3]:
                        print(f"# n{r} {ln[:220]}")
            if s is None:
                tails = [
                    grab(r, f"{M.logs}/{t_tag}_n{r}.log", "^$")[1]
                    for r in range(M.n if kind != "pytest" else 1)
                ]
                s, ok = (
                    "NO RESULT: "
                    + " | ".join(f"n{r}: {x}" for r, x in enumerate(tails)),
                    False,
                )
            if prof and not failed:
                _, out, _ = M.sh(
                    0,
                    f"python3 {M.harness}/ep.py rpsum {M.root}/rp/{t_tag}",
                    timeout=600,
                )
                print("\n".join("# " + ln for ln in out.splitlines()))
            summaries.append(s)
            ok_all = ok_all and ok
        if nic:
            nic_report(nb, nic_snap())
        k1 = kfd_count()
    if any(b.isdigit() and a.isdigit() and int(a) > int(b) for b, a in zip(k0, k1)):
        print(f"LEFTOVER kfd {k0} -> {k1}", file=sys.stderr)
    return " ; ".join(summaries), ok_all


def cmd_run(a):
    s, ok = run(
        a.tree,
        a.env,
        a.kind,
        " ".join(a.args),
        a.tokens,
        a.tag,
        a.timeout,
        a.prof,
        a.nic,
    )
    print(s)
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- gate

INTRA_QUICK = [
    (
        "hip-gather-fresh-scales",
        "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16 FRESH=1 SCALE_DIM=32",
    ),
    ("flydsl-gather-fresh", "MORI_V2_KERNEL_BACKEND=flydsl DTYPE=bf16 FRESH=1"),
    ("hip-cap-replay", "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16 MAXRECV=1024 REPLAY=1"),
    (
        "hip-ragged-topk9-noself-replay",
        "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16 RAGGED=1 TOPK=9 NOSELF=1 REPLAY=1",
    ),
    (
        "flydsl-cap-replay",
        "MORI_V2_KERNEL_BACKEND=flydsl DTYPE=bf16 MAXRECV=1024 REPLAY=1",
    ),
    (
        "hip-fp8-1x128-x0.001",
        "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16 COMBINE=scatter QUANT=fp8_blockwise_1x128 INSCALE=0.001",
    ),
    (
        "flydsl-fp8-1x32-ragged",
        "MORI_V2_KERNEL_BACKEND=flydsl DTYPE=bf16 COMBINE=scatter QUANT=fp8_blockwise_1x32 RAGGED=1",
    ),
    (
        "hip-plain-scatter-cap",
        "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16 COMBINE=scatter MAXRECV=1024",
    ),
    ("hip-stdmoe-reroute", "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16 STDMOE=1 REROUTE=4"),
]
INTRA_SUITE = [
    ("intranode-suite", f"{T2}/test_dispatch_combine_v2_intranode.py"),
    (
        "cpu",
        " ".join(
            f"{T2}/{f}"
            for f in (
                "test_quant_types.py",
                "test_jit_binding.py",
                "test_v2_tuning_tables.py",
                "test_tuning_configs.py",
                "test_tuning_profile.py",
                "test_gfx1250_strict_arch.py",
            )
        ),
    ),
]
# name | test|stress | tokens | kernel | env | extra args   (quick: the cases marked *)
INTER_CASES = """
*ll_t1      | test   | 1    | v2_ll |                           |
ll_t4       | test   | 4    | v2_ll |                           |
ll_t32      | test   | 32   | v2_ll |                           |
*ll_t128    | test   | 128  | v2_ll |                           |
ll_t512     | test   | 512  | v2_ll |                           |
*v2_t1024   | test   | 1024 | v2    |                           |
v2_t4096    | test   | 4096 | v2    |                           |
auto_t128   | test   | 128  | auto  |                           |
auto_t1024  | test   | 1024 | auto  |                           | --auto-ll-max-tokens 512
*skewed     | test   | 128  | v2_ll |                           | --routing skewed
*local      | test   | 128  | v2_ll |                           | --routing local
bf16        | test   | 128  | v2_ll |                           | --dtype bf16
qp_sched    | test   | 128  | v2_ll |                           | --num-qp 8 --active-qp-counts 1,2,4,8
small_grid  | test   | 4    | v2_ll | MORI_EP_COMB_GEOM=8,1,4   |
small_v2    | test   | 1024 | v2    | MORI_EP_COMB_GEOM=8,1,4,4 | --num-qp 4
st_t4       | stress | 4    | v2_ll |                           | --rounds 500 --stress-check-interval 1
st_t128     | stress | 128  | v2_ll |                           | --rounds 500 --stress-check-interval 1
st_t1024    | stress | 1024 | v2    |                           | --rounds 200 --stress-check-interval 1
"""


def inter_cases(text, level):
    out = []
    for ln in text.splitlines():
        ln = ln.split("#", 1)[0] if not ln.lstrip().startswith("*") else ln
        f = [x.strip() for x in ln.split("|")]
        if len(f) < 6 or not f[0]:
            continue
        quick = f[0].startswith("*")
        if level == "quick" and not quick:
            continue
        out.append((f[0].lstrip("*"), f[1], f[2], f[3], f[4], f[5]))
    return out


def gate_cases(level, extra_files):
    """[(name, env, kind, args, timeout)] for the scope (node count) and level."""
    H, F = (
        "MORI_V2_KERNEL_BACKEND=hip DTYPE=bf16",
        "MORI_V2_KERNEL_BACKEND=flydsl DTYPE=bf16",
    )
    if M.n > 1:
        if level == "suite":
            die("suite is the intranode pytest set; several nodes use quick or full")
        text = INTER_CASES + "".join(Path(f).read_text() for f in extra_files)
        return [
            (
                name,
                env,
                kind,
                f"--kernel-type {kt} --max-tokens {t} "
                + ("--rounds 3 " if kind == "test" and "--rounds" not in extra else "")
                + extra,
                None,
            )
            for name, kind, t, kt, env, extra in inter_cases(text, level)
        ]
    if level == "suite":
        return [(name, "", "pytest", files, 3600) for name, files in INTRA_SUITE]
    cases = list(INTRA_QUICK)
    if level == "full":
        fmts = ["fp8_blockwise_1x32", "fp8_blockwise_1x128"]
        hfmts = fmts + (
            ["fp4_blockwise_1x32", "fp4_blockwise_1x128"]
            if M.v["EP_ARCH"] == "gfx950"
            else []
        )
        for x in ("1", "200", "0.001"):
            cases += [
                (f"hip-{q}-x{x}", f"{H} COMBINE=scatter QUANT={q} INSCALE={x}")
                for q in hfmts
            ]
            cases += [
                (f"flydsl-{q}-x{x}", f"{F} COMBINE=scatter QUANT={q} INSCALE={x}")
                for q in fmts
            ]
        cases += [
            (
                "hip-1x32-spread",
                f"{H} COMBINE=scatter QUANT=fp8_blockwise_1x32 SPREAD=6",
            ),
            (
                "hip-scatter-h2304-ragged",
                f"{H} COMBINE=scatter HIDDEN=2304 RAGGED=1 TOPK=9",
            ),
            ("hip-scatter-f32", "MORI_V2_KERNEL_BACKEND=hip DTYPE=f32 COMBINE=scatter"),
            (
                "hip-1x128-h2304-cap",
                f"{H} COMBINE=scatter QUANT=fp8_blockwise_1x128 HIDDEN=2304 MAXRECV=1024",
            ),
        ]
    sweep = os.environ.get("SWEEP", "1,128,512")
    return [(name, f"SWEEP={sweep} {env}", "test", "", None) for name, env in cases]


def cmd_gate(a):
    tree = tree_name(a.tree)
    bad = n = 0
    for name, env, kind, args, tmo in gate_cases(a.level, a.cases):
        s, ok = run(tree, env, kind, args, tmo=tmo or a.timeout, echo=False)
        print(f"{name:<34} {s}", flush=True)
        n, bad = n + 1, bad + (not ok)
    print(f"# {tree} {a.level}: {n - bad}/{n} ok")
    sys.exit(1 if bad else 0)


def cmd_soak(a):
    if M.n == 1:
        die("soak runs the internode stress mode; on one box repeat gate cases instead")
    if a.rounds < 1 or a.loops < 1:
        die("soak rounds and loops must be positive")
    M.local.mkdir(parents=True, exist_ok=True)
    log = M.local / f"soak_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.log"
    counts = {c: [0, 0, 0] for c in a.cases}
    diag_ok = {}
    for p in range(1, a.loops + 1):
        for c in a.cases:
            tree, t, kt, *extra = c.split(":", 3)
            if tree not in diag_ok:
                diag_ok[tree] = (
                    M.sh(0, f"grep -q MORI_EP_TEST_DIAG {M.root}/{tree}/{INTER_TEST}")[
                        0
                    ]
                    == 0
                )
            env = ("MORI_EP_TEST_DIAG=1 " if diag_ok[tree] else "") + os.environ.get(
                "EP_ENV", ""
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s, ok = run(
                    tree,
                    env,
                    "stress",
                    f"--stress-check-interval 1 --rounds {a.rounds} "
                    f"--kernel-type {kt} --max-tokens {t} {' '.join(extra)}",
                    tmo=a.timeout,
                )
            k = 0 if ok else 1 if "STRESS FAILED" in s else 2
            counts[c][k] += 1
            diag = " ".join(
                ln for ln in buf.getvalue().splitlines() if ln.startswith("# n")
            )
            line = f"[{time.strftime('%H:%M:%S', time.gmtime())}] {c} p={p} {s} {diag}"
            print(line, flush=True)
            with open(log, "a") as f:
                f.write(line + "\n")
    for c, (o, b, n) in counts.items():
        print(f"{c}: ok={o} failed={b} no_result={n}")
    print(f"# log: {log}")
    sys.exit(
        1 if any(failed or missing for _, failed, missing in counts.values()) else 0
    )


# ---------------------------------------------------------------- summary


def cmd_summary(a):
    spec = importlib.util.spec_from_file_location("ab", SHARED / "ab.py")
    ab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ab)
    per = {}
    order = []
    out = Path(a.out)
    if not (out / "summary.json").is_file():
        die(f"no completed A/B summary in {out}")
    for ln in (out / "runs.jsonl").read_text().splitlines():
        rec = json.loads(ln)
        if rec["arm"] not in per:
            per[rec["arm"]] = {}
            order.append(rec["arm"])
        if rec["round"] in per[rec["arm"]]:
            die(f"duplicate round {rec['round']} for arm {rec['arm']} in {out}")
        per[rec["arm"]][rec["round"]] = rec["values"] if rec["ok"] else None
    base = order[0]
    pts = sorted(
        {p for rs in per.values() for vs in rs.values() if vs for p in vs},
        key=lambda p: [
            float(x) if x.replace(".", "", 1).isdigit() else x for x in p.split("/")
        ],
    )
    print(
        f"{'point':>10} {'arm':>12} {'median':>10} {'stalls':>6}  verdict "
        f"(a round over {a.stall}x the arm's fastest is a stall; each candidate is "
        "judged on the rounds where neither it nor the baseline stalled)"
    )
    for p in pts:
        series = {
            n: {
                r: (vs or {}).get(p) if vs is not None else None
                for r, vs in per[n].items()
            }
            for n in order
        }
        stalls = {}
        for n in order:
            vals = [v for v in series[n].values() if v is not None]
            lo = min(vals) if vals else 0
            stalls[n] = {
                r for r, v in series[n].items() if v is not None and v > a.stall * lo
            }
        for n in order:
            got = [
                v for r, v in series[n].items() if v is not None and r not in stalls[n]
            ]
            if n == base:
                v, why = "baseline", ""
            else:
                drop = stalls[base] | stalls[n]
                v, why = ab.verdict(
                    {r: x for r, x in series[base].items() if r not in drop},
                    {r: x for r, x in series[n].items() if r not in drop},
                )[:2]
                if v == "keep" and len(stalls[n]) > len(stalls[base]):
                    v = "inconclusive"
                    why = (
                        f"candidate stalled in {len(stalls[n])} rounds, "
                        f"baseline in {len(stalls[base])}; rerun or investigate"
                    )
            med = f"{statistics.median(got):10.2f}" if got else f"{'-':>10}"
            print(
                f"{p:>10} {n:>12} {med} {len(stalls[n]):>6}  {v}{': ' + why if why else ''}"
            )


# ---------------------------------------------------------------- kcheck

KCHECK_EXAMPLE = """\
// ep.py kcheck example: the internode passes for one config, as the JIT would build them.
// Set the fields to the shape under test and keep only the passes you changed.
#include "src/ops/dispatch_combine_v2/ep_internode_kernel.hpp"
constexpr ::mori::ops::v2::EpInterNodeKernelCfg kConfig{
    .worldSize = 32, .hiddenDim = 7168, .scaleDim = 56, .scaleTypeSize = 4,
    .maxTokenTypeSize = 2, .maxNumInpTokenPerRank = 128, .numExpertPerRank = 8,
    .numExpertPerToken = 8, .gpuPerNode = 8, .numQpPerPe = 2, .numQpToDrain = 2,
};
using TokT = hip_bfloat16;
MORI_EP_INTERNODE_CCO_ENTRY_LOCAL(k_copy_staging, EpDispatchCopyToStaging_body)
MORI_EP_INTERNODE_CCO_ENTRY(k_dispatch_ll, EpDispatchInterNodeV2LL_body)
MORI_EP_INTERNODE_CCO_ENTRY(k_combine_ll, EpCombineInterNodeV2LL_body)
MORI_EP_INTERNODE_CCO_ENTRY_LOCAL(k_combine_all, EpCombineAll_body)
"""


def kcheck_one(repo, tu, tag, arch):
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    flags = [
        "--genco",
        f"--offload-arch={arch}",
        "-std=c++20",
        "-O2",
        "-D__HIP_PLATFORM_AMD__",
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
        "-DBUILD_CCO_SDMA=1",
    ]
    if arch.startswith("gfx950"):
        flags.append("-DHIP_ENABLE_GFX950_OCP_BUILTINS=1")
    nic = os.environ.get("KCHECK_NIC", "ionic")
    flags += {
        "ionic": ["-DMORI_DEVICE_NIC_IONIC"],
        "bnxt": ["-DMORI_DEVICE_NIC_BNXT"],
    }.get(nic, [])
    flags += shlex.split(os.environ.get("KCHECK_DEFS", ""))
    inc = ["-I", repo, "-I", f"{repo}/include", "-I", f"{repo}/src"]
    for s in ("3rdparty/spdlog/include", "3rdparty/msgpack-c/include"):
        if os.path.isdir(f"{repo}/{s}"):
            inc += ["-I", f"{repo}/{s}"]
    with tempfile.TemporaryDirectory() as t:
        p = subprocess.run(
            [f"{rocm}/bin/hipcc", *flags, *inc, tu, "-o", f"{t}/k.co"],
            capture_output=True,
            text=True,
        )
        if p.returncode:
            print(f"{tu} [{tag}]: COMPILE FAILED")
            print(
                "\n".join(
                    [ln for ln in (p.stdout + p.stderr).splitlines() if "error" in ln][
                        :5
                    ]
                )
            )
            return False
        if subprocess.run(
            [
                f"{rocm}/llvm/bin/clang-offload-bundler",
                "--unbundle",
                "--type=o",
                f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
                f"--input={t}/k.co",
                f"--output={t}/k.elf",
            ],
            capture_output=True,
        ).returncode:
            Path(f"{t}/k.elf").write_bytes(Path(f"{t}/k.co").read_bytes())
        isa = subprocess.run(
            [f"{rocm}/llvm/bin/llvm-objdump", "-d", "--no-show-raw-insn", f"{t}/k.elf"],
            capture_output=True,
            text=True,
        ).stdout
        cache, k = {}, None
        for ln in isa.splitlines():
            m = re.match(r"^[0-9a-f]+ <([^>]+)>:$", ln)
            if m:
                k = m.group(1)
            for op in ("buffer_wbl2", "buffer_inv"):
                if op in ln and k:
                    cache[(k, op)] = cache.get((k, op), 0) + 1
        notes = subprocess.run(
            [f"{rocm}/llvm/bin/llvm-readelf", "--notes", f"{t}/k.elf"],
            capture_output=True,
            text=True,
        ).stdout
        cur = {}
        for ln in notes.splitlines():
            m = re.search(
                r"\.(name|vgpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|"
                r"private_segment_fixed_size|group_segment_fixed_size|wavefront_size):\s+(\S+)",
                ln,
            )
            if not m or (m.group(1) == "name" and m.group(2).endswith(".kd")):
                continue
            cur[m.group(1)] = m.group(2)
            if m.group(1) == "wavefront_size":
                n = cur.get("name", "?")
                print(
                    f"{tu} [{tag}] {n}: vgpr={cur.get('vgpr_count')} sgpr={cur.get('sgpr_count')} "
                    f"vgpr_spill={cur.get('vgpr_spill_count')} sgpr_spill={cur.get('sgpr_spill_count')} "
                    f"scratch={cur.get('private_segment_fixed_size')} lds={cur.get('group_segment_fixed_size')} "
                    f"wbl2={cache.get((n, 'buffer_wbl2'), 0)} inv={cache.get((n, 'buffer_inv'), 0)}"
                )
                cur = {}
        if os.environ.get("KCHECK_ISA") == "1":
            Path(f"{os.path.splitext(tu)[0]}.{tag}.s").write_text(isa)
    return True


def cmd_kcheck(a):
    if a.example:
        sys.stdout.write(KCHECK_EXAMPLE)
        return
    if len(a.files) < 2:
        die("kcheck <repo> <tu.hip>... | kcheck --example")
    arch = os.environ.get("KCHECK_ARCH", "gfx950")
    repo, tus = os.path.abspath(a.files[0]), a.files[1:]
    ok = True
    for tu in tus:
        ok &= kcheck_one(repo, tu, "new", arch)
        if os.environ.get("KCHECK_BASE"):
            ok &= kcheck_one(
                os.path.abspath(os.environ["KCHECK_BASE"]), tu, "base", arch
            )
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- node-side helpers


def _cpulist(text):
    out = []
    for part in text.strip().split(","):
        if "-" in part:
            x, y = part.split("-")
            out += range(int(x), int(y) + 1)
        elif part:
            out.append(int(part))
    return out


def pin_rank():
    """Pin this rank to physical cores on its GPU's NUMA node (sysfs only, before
    the script touches HIP): every phase waits for the slowest rank, so a
    descheduled host thread becomes kernel time on all of them."""
    lr, nl = int(os.environ.get("LOCAL_RANK", "0")), int(
        os.environ.get("LOCAL_WORLD_SIZE", "8")
    )
    per = int(os.environ.get("PIN_CORES", "4"))
    bdfs = []
    for n in sorted(
        glob.glob("/sys/class/kfd/kfd/topology/nodes/*"),
        key=lambda p: int(p.rsplit("/", 1)[1]),
    ):
        props = dict(
            ln.split() for ln in open(f"{n}/properties") if len(ln.split()) == 2
        )
        if int(props.get("simd_count", 0)) == 0:
            continue
        loc, dom = int(props["location_id"]), int(props.get("domain", 0))
        bdfs.append(f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7}")
    vis = [
        int(x)
        for x in os.environ.get("HIP_VISIBLE_DEVICES", "").split(",")
        if x.strip().isdigit()
    ]
    bdfs = [bdfs[i] for i in vis if i < len(bdfs)] if vis else bdfs
    nodes = []
    for b in bdfs[:nl]:
        try:
            nodes.append(
                max(0, int(open(f"/sys/bus/pci/devices/{b}/numa_node").read()))
            )
        except OSError:
            nodes.append(0)
    if lr >= len(nodes):
        return
    slot = sum(1 for d in range(lr) if nodes[d] == nodes[lr])
    cores = [
        c
        for c in _cpulist(
            open(f"/sys/devices/system/node/node{nodes[lr]}/cpulist").read()
        )
        if min(
            _cpulist(
                open(
                    f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
                ).read()
            )
        )
        == c
    ]
    allowed = os.sched_getaffinity(0)
    cores = [core for core in cores if core in allowed]
    if cores[slot * per : (slot + 1) * per]:
        os.sched_setaffinity(0, cores[slot * per : (slot + 1) * per])


def rpsum(root, tail=int(os.environ.get("RP_TAIL", "400"))):
    """Per-kernel median/p90 and the median gap between consecutive kernels, over
    the last `tail` kernels of every process (the timed loop runs last)."""
    files = sorted(
        glob.glob(os.path.join(root, "**", "*kernel_trace.csv"), recursive=True)
    )
    if not files:
        die(f"no *kernel_trace.csv under {root}", 1)
    dur, gap = {}, {}
    for path in files:
        rows = sorted(
            csv.DictReader(open(path)), key=lambda r: int(r["Start_Timestamp"])
        )
        prev = None
        for r in rows[-tail:]:
            name = r["Kernel_Name"].split("(")[0][:70]
            s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            dur.setdefault(name, []).append((e - s) / 1e3)
            if prev:
                gap.setdefault((prev[0], name), []).append((s - prev[1]) / 1e3)
            prev = (name, e)
    print(
        f"{len(files)} processes, last {tail} kernels each (us; the profiler adds its own overhead)"
    )
    for name, v in sorted(
        dur.items(), key=lambda x: -statistics.median(x[1]) * len(x[1])
    ):
        v.sort()
        print(
            f"{statistics.median(v):9.1f} p90 {v[int(len(v) * 0.9)]:9.1f} n={len(v):6d}  {name}"
        )
    print("gaps: median us, previous -> next")
    for (x, y), v in sorted(gap.items(), key=lambda x: -len(x[1]))[:12]:
        print(f"{statistics.median(v):9.1f} n={len(v):6d}  {x[:40]} -> {y[:40]}")


# ---------------------------------------------------------------- main


def visible_gpus():
    m = re.search(r"HIP_VISIBLE_DEVICES=([0-9,]+)", M.v["EP_BASE_ENV"])
    return [int(x) for x in m.group(1).split(",") if x] if m else list(range(M.gpus))


def cmd_status(a):
    M.helpers()
    gpus = ",".join(str(i) for i in visible_gpus())
    busy = False
    for r, (rc, out, err) in enumerate(
        M.all(
            f"python3 {M.harness}/preflight.py --arch {M.v['EP_ARCH']} --gpus {gpus} "
            f"--no-sdma --out /dev/null"
        )
    ):
        if rc:
            for line in (out + "\n" + err).strip().splitlines() or [f"exit {rc}"]:
                print(f"n{r} {M.hosts[r].split('@')[-1]}: {line}")
            busy = True
            continue
        print(
            f"n{r} {M.hosts[r].split('@')[-1]}: {(out or err).strip().splitlines()[-1] if (out or err).strip() else rc}"
        )
        busy |= rc != 0
    sys.exit(1 if busy else 0)


def cmd_exec(a):
    nodes = range(M.n) if a.node == "all" else [int(a.node)]
    rc_all = 0
    for r in nodes:
        rc, out, err = M.sh(r, a.command, timeout=a.timeout)
        for ln in (out + err).splitlines():
            print(f"n{r}: {ln}" if M.n > 1 else ln)
        rc_all |= rc
    sys.exit(rc_all)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["pin"]:  # torchrun shim, node side: no machine file
        pin_rank() if os.environ.get("PIN", "1") != "0" else None
        script = os.path.abspath(argv[1])
        sys.argv = argv[1:]
        sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__")
        return
    if argv[:1] == ["rpsum"]:
        rpsum(argv[1])
        return
    ap = argparse.ArgumentParser(
        prog="ep.py",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("sync")
    p.add_argument("worktree")
    p.add_argument("tree")  # noqa: E702
    p = sub.add_parser("build")
    p.add_argument("worktree")
    p.add_argument("tree")  # noqa: E702
    p = sub.add_parser("clone")
    p.add_argument("src")
    p.add_argument("dst")  # noqa: E702
    p = sub.add_parser("run")
    p.add_argument("--tokens")
    p.add_argument("--tag")  # noqa: E702
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--prof", action="store_true")
    p.add_argument("--nic", action="store_true")  # noqa: E702
    p.add_argument("tree")
    p.add_argument("env")
    p.add_argument("kind")  # noqa: E702
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("gate")
    p.add_argument("tree")
    p.add_argument("level", choices=["quick", "full", "suite"])  # noqa: E702
    p.add_argument(
        "--cases", action="append", default=[], help="extra internode cases file"
    )
    p.add_argument("--timeout", type=int, default=900)
    p = sub.add_parser("soak")
    p.add_argument("rounds", type=int)
    p.add_argument("loops", type=int)  # noqa: E702
    p.add_argument("cases", nargs="+")
    p.add_argument("--timeout", type=int, default=1500)  # noqa: E702
    p = sub.add_parser("summary")
    p.add_argument("out")
    p.add_argument("--stall", type=float, default=1.08)  # noqa: E702
    p = sub.add_parser("kcheck")
    p.add_argument("files", nargs="*")
    p.add_argument("--example", action="store_true")  # noqa: E702
    p = sub.add_parser("exec")
    p.add_argument("node")
    p.add_argument("command")
    p.add_argument("--timeout", type=int, default=120)  # noqa: E702
    a = ap.parse_args(argv)
    if a.cmd not in ("summary", "kcheck"):
        global M
        M = Machines()

        def on_term(*_):  # ab.py's run.sh timeout: clear the remote ranks too
            reap()
            sys.exit(124)

        signal.signal(signal.SIGTERM, on_term)
    {
        "status": cmd_status,
        "sync": cmd_sync,
        "build": cmd_build,
        "clone": cmd_clone,
        "run": cmd_run,
        "gate": cmd_gate,
        "soak": cmd_soak,
        "summary": cmd_summary,
        "kcheck": cmd_kcheck,
        "exec": cmd_exec,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
