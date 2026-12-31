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
"""ib_port_exporter.py: InfiniBand port counters as Prometheus metrics, for the traffic dashboards.

    mori_nic_xmit_wait_ticks_total{host,ibdev,port}   PortXmitWait: ticks the port had data to send
                                                      and sent none (no credits from the far end)
    mori_nic_wire_bytes_total{host,ibdev,port,dir}    PortXmitData / PortRcvData in bytes (tx / rx)

Reads the 64-bit counters with `perfquery -x` (infiniband-diags; root, or passwordless sudo) every
--interval seconds, all ports at once (one read takes about 0.6 s). The 32-bit port_xmit_wait in
sysfs and node_exporter saturates within seconds.

    ib_port_exporter.py [--port 9391] [--addr 127.0.0.1] [--interval 1] [--ports FILE]

Without --ports: the InfiniBand ports of this host. A port is read by its LID, so one exporter can
read the ports of every host of the subnet (and switch ports); FILE has one port per line:
    <host label> <ibdev label> <lid> [port, default 1]
A host prints its own lines with `ib_port_exporter.py --list`.
"""
import argparse
import glob
import os
import re
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

IB = "/sys/class/infiniband"
FIELDS = {"PortXmitData": "tx", "PortRcvData": "rx", "PortXmitWait": "wait"}


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def local_ports():
    host = os.environ.get("MORI_METRICS_HOST_ID") or socket.gethostname()
    out = []
    for p in sorted(glob.glob(IB + "/*/ports/*")):
        if read(p + "/link_layer") != "InfiniBand" or "ACTIVE" not in read(
            p + "/state"
        ):
            continue
        dev, port = p.split("/")[-3], p.split("/")[-1]
        out.append((host, dev, read(p + "/lid"), port))
    return out


def query(via, lid, port):
    cmd = ["perfquery", "-x", "-C", via[0], "-P", via[1], str(lid), str(port)]
    if os.geteuid() != 0:
        cmd = ["sudo", "-n"] + cmd
    try:
        text = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    found = dict(re.findall(r"^(\w+):\.+(\d+)$", text, re.M))
    return {name: int(found[field]) for field, name in FIELDS.items() if field in found}


class Collector:
    def __init__(self, ports, via, interval):
        self.ports, self.via, self.interval = ports, via, interval
        self.last = [
            {} for _ in ports
        ]  # a read that fails keeps the port's previous values
        self.text = self.collect()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        pool = ThreadPoolExecutor(max_workers=16)
        while True:
            start = time.time()
            self.text = self.collect(pool)
            time.sleep(max(0.0, self.interval - (time.time() - start)))

    def collect(self, pool=None):
        def read_one(p):
            return query(self.via, p[2], p[3])

        values = (
            list(pool.map(read_one, self.ports)) if pool else [read_one(self.ports[0])]
        )
        wait = ["# TYPE mori_nic_xmit_wait_ticks_total counter"]
        wire = ["# TYPE mori_nic_wire_bytes_total counter"]
        for i, v in enumerate(values):
            self.last[i].update(v)
        for (host, dev, _, port), v in zip(self.ports, self.last):
            labels = 'host="%s",ibdev="%s",port="%s"' % (host, dev, port)
            if "wait" in v:
                wait.append(
                    "mori_nic_xmit_wait_ticks_total{%s} %d" % (labels, v["wait"])
                )
            for d in ("tx", "rx"):
                if d in v:  # the counters are in 4-byte words
                    wire.append(
                        'mori_nic_wire_bytes_total{%s,dir="%s"} %d'
                        % (labels, d, 4 * v[d])
                    )
        return "\n".join(wait + wire) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=9391)
    ap.add_argument("--addr", default="127.0.0.1")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between reads")
    ap.add_argument("--ports", help="file of ports to read; default: this host's")
    ap.add_argument(
        "--list", action="store_true", help="print this host's ports as --ports lines"
    )
    args = ap.parse_args()

    local = local_ports()
    if args.list:
        for p in local:
            print(*p)
        return
    if not local:
        raise SystemExit("no active InfiniBand port on this host")
    ports = local
    if args.ports:
        with open(args.ports) as f:
            rows = [
                line.split() for line in f if line.strip() and not line.startswith("#")
            ]
        ports = [(r[0], r[1], r[2], r[3] if len(r) > 3 else "1") for r in rows]
    collector = Collector(ports, (local[0][1], local[0][3]), args.interval)
    if "mori_nic_xmit_wait_ticks_total{" not in collector.text:
        raise SystemExit(
            "perfquery -x returned no PortXmitWait (needs infiniband-diags and root or sudo -n)"
        )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Not a MORI process: the sampling switch leaves a target that says so alone.
            sampling = self.path.split("?")[0] == "/sampling"
            body = b"no sampling here\n" if sampling else collector.text.encode()
            self.send_response(404 if sampling else 200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *a):
            pass

    ThreadingHTTPServer((args.addr, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
