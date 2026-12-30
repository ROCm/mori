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
"""Regression tests for report/ainic_netmon_report.py on synthetic recordings (numpy only)."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "report")
)
import ainic_netmon_report as R  # noqa: E402

MS = 1_000_000


def write_run(d, streams, host="h"):
    """streams: list of dicts(netdev, source, names, t0, rtt, real, err, values[n, k])."""
    os.makedirs(d, exist_ok=True)
    meta = {
        "format_version": 2,
        "status": "complete",
        "host_id": host,
        "tags": {},
        "streams": [],
        "nics": [{"netdev": s["netdev"], "speed_mbps": 400000} for s in streams],
        "run_stats": {},
    }
    for s in streams:
        f = f"{s['netdev']}.{s['source']}.bin"
        n = len(s["t0"])
        rec = np.zeros((n, 4 + len(s["names"])), dtype="<u8")
        rec[:, 0] = s["t0"]
        rec[:, 1] = s["t0"] + s["rtt"]
        rec[:, 2] = s["real"]
        rec[:, 3] = s["err"]
        rec[:, 4:] = s["values"]
        rec.tofile(os.path.join(d, f))
        meta["streams"].append(
            {
                "file": f,
                "netdev": s["netdev"],
                "source": s["source"],
                "names": s["names"],
                "record_words": rec.shape[1],
                "interval_ns": s.get("interval", 2 * MS),
                "snapshot_fraction": 0.5,
            }
        )
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return R.Run(d)


def steady(
    n, interval=2 * MS, rate_bytes_per_ns=50.0, rtt=1 * MS, step_at=None, step_ns=0
):
    t0 = (np.arange(n) * interval + 10**12).astype(np.uint64)
    rtts = np.full(n, rtt, dtype=np.uint64)
    real = t0.astype(np.int64) + 1_700_000_000 * 10**9
    if step_at is not None:
        real[step_at:] += step_ns
    v = (np.arange(n) * interval * rate_bytes_per_ns).astype(np.uint64)
    return t0, rtts, real.astype(np.uint64), np.zeros(n, dtype=np.uint64), v


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="netmon-report-test-")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_nic_meta_file_name(self):
        # Recordings name their metadata nic_meta.json (other tools share the directory);
        # earlier ones meta.json. nic_meta.json wins when both exist.
        t0, rtt, real, err, v = steady(20)
        spec = {"netdev": "n0", "source": "rdma", "names": [R.RDMA_TX], "t0": t0, "rtt": rtt,
                "real": real, "err": err, "values": v[:, None], "interval": 2 * MS}  # fmt: skip
        d = self.tmp + "/run"
        write_run(d, [spec])
        os.rename(d + "/meta.json", d + "/" + R.META_FILE)
        self.assertEqual(len(R.Run(d).stream("n0", "rdma").rec), 20)
        with open(d + "/meta.json", "w") as fh:
            fh.write("{not json")  # would fail if it were read
        self.assertEqual(len(R.Run(d).stream("n0", "rdma").rec), 20)

    def test_summary(self):
        # Two NICs at 50 B/ns = 400 Gb/s; n1 also retransmits 1 packet in 100.
        n = 500
        t0, rtt, real, err, v = steady(n)
        names = [R.RDMA_TX, R.RDMA_RX, "tx_rdma_ucast_pkts", "tx_rdma_retx_pkts"]
        pkts = np.arange(n, dtype=np.uint64) * 100
        zero = np.zeros(n, dtype=np.uint64)
        specs = [
            {"netdev": nd, "source": "rdma", "names": names, "t0": t0, "rtt": rtt,
             "real": real, "err": err, "values": np.stack([v, zero, pkts, retx], axis=1)}
            for nd, retx in (("n0", zero), ("n1", pkts // 100))
        ]  # fmt: skip
        write_run(self.tmp + "/run", specs)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.main(["summary", "--json", self.tmp + "/run"])
        res = json.loads(out.getvalue())
        self.assertEqual(res["schema"], "netmon.summary/v1")
        n0, n1 = res["recordings"][0]["nics"]
        self.assertAlmostEqual(n0["rdma_gbps"]["tx"]["avg"], 400, delta=1)
        self.assertAlmostEqual(n0["rdma_gbps"]["tx"]["peak_10ms"], 400, delta=1)
        self.assertEqual(n0["rdma_gbps"]["rx"]["avg"], 0)
        self.assertEqual(n0["flags"], [])
        self.assertEqual(n1["totals"]["tx_rdma_retx_pkts"], n - 1)
        self.assertAlmostEqual(n1["retx_ratio"], 0.01)
        self.assertEqual(n1["flags"], ["retransmissions"])
        (event,) = res["recordings"][0]["retx_events"]
        self.assertEqual(event["count"], {"n1": n - 1})
        with contextlib.redirect_stdout(out):
            R.main(["summary", self.tmp + "/run"])
        self.assertIn(f"{n - 1} packets on 1 NIC(s): n1", out.getvalue())
        self.assertNotIn("tx_rdma_cnp_pkts", n1["totals"])  # not recorded: not 0
        self.assertIn("tx_rdma_cnp_pkts", n1["not_recorded"])

    def test_summary_bins_show_when(self):
        # 1 s at 400 Gb/s; packets are retransmitted only between 0.4 and 0.6 s.
        n = 501
        t0, rtt, real, err, v = steady(n)
        retx = np.clip(np.arange(n) - 200, 0, 100).astype(np.uint64)
        spec = {"netdev": "n0", "source": "rdma", "names": [R.RDMA_TX, "tx_rdma_retx_pkts"],
                "t0": t0, "rtt": rtt, "real": real, "err": err,
                "values": np.stack([v, retx], axis=1)}  # fmt: skip
        run = write_run(self.tmp + "/run", [spec])
        b = R.bin_series(run, "n0", *R.run_span(run), 0.2)
        self.assertEqual(sum(b["tx_rdma_retx_pkts"]), 100)
        self.assertGreaterEqual(b["tx_rdma_retx_pkts"][2], 98)
        self.assertAlmostEqual(b["tx_gbps"][0], 400, delta=1)
        self.assertNotIn("rx_gbps", b)
        # a window that is a whole number of bins: as many bins, whatever the rounding does
        w0 = R.run_span(run)[0]
        for start in range(0, 50):
            for length, seconds in ((1, 0.01), (5, 0.01), (25, 0.05), (45, 0.01)):
                w = (w0 + start * 1e7, w0 + (start + length) * 1e7)
                b = R.bin_series(run, "n0", *w, seconds)
                self.assertEqual(len(b["tx_gbps"]), round(length / 100 / seconds))
        b = R.bin_series(
            run, "n0", w0, w0 + 0.455e9, 0.01
        )  # and what is left is the last
        self.assertEqual(len(b["tx_gbps"]), 46)

    def test_retransmissions_at_the_same_moment_are_one_event(self):
        # 1 s: n0 and n1 retransmit around 0.4 s, n1 again at 0.8 s; n2 never.
        n = 501
        t0, rtt, real, err, v = steady(n)
        at = lambda *steps: sum((np.arange(n) >= s) * 5 for s in steps)  # noqa: E731
        specs = [
            {"netdev": nd, "source": "rdma", "t0": t0, "rtt": rtt, "real": real, "err": err,
             "names": ["tx_rdma_ucast_pkts", "tx_rdma_retx_pkts"],
             "values": np.stack([v, retx.astype(np.uint64)], axis=1)}
            for nd, retx in (("n0", at(200)), ("n1", at(210, 400)), ("n2", v * 0))
        ]  # fmt: skip
        run = write_run(self.tmp + "/run", specs)
        w0, w1 = R.run_span(run)
        events, total = R.loss_events(
            run, ["n0", "n1", "n2"], w0, w1, w0, "tx_rdma_retx_pkts"
        )
        self.assertEqual(total, 2)
        self.assertEqual([e["count"] for e in events], [{"n0": 5, "n1": 5}, {"n1": 5}])
        self.assertAlmostEqual(events[0]["start"], 0.4, delta=0.01)
        self.assertAlmostEqual(events[1]["start"], 0.8, delta=0.01)
        self.assertEqual(
            R.summarize_nic(run, "n1", w0, w1)["flags"][-1], "few_retransmissions"
        )

    def test_summary_marks_low_coverage(self):
        t0, rtt, real, err, v = steady(200)
        keep = np.r_[0:60, 140:200]  # 160 ms without samples
        spec = {"netdev": "n0", "source": "rdma", "names": [R.RDMA_TX], "t0": t0[keep],
                "rtt": rtt[keep], "real": real[keep], "err": err[keep],
                "values": v[keep, None]}  # fmt: skip
        run = write_run(self.tmp + "/gap", [spec])
        nic = R.summarize_nic(run, "n0", *R.run_span(run))
        self.assertIn("low_coverage", nic["flags"])
        self.assertNotIn("no_data", nic["flags"])

    def test_summary_tells_a_nic_without_data_from_an_idle_one(self):
        t0, rtt, real, err, v = steady(200)
        idle = {"netdev": "idle", "source": "rdma", "names": [R.RDMA_TX, R.RDMA_RX],
                "t0": t0, "rtt": rtt, "real": real, "err": err,
                "values": np.stack([v * 0, v * 0], axis=1)}  # fmt: skip
        once = {**idle, "netdev": "once", "values": idle["values"][:1]}
        for k in ("t0", "rtt", "real", "err"):
            once[k] = idle[k][:1]
        port = {**idle, "netdev": "port", "source": "ethtool", "names": R.PAUSE}
        d = self.tmp + "/run"
        write_run(d, [idle, once, port])
        with open(d + "/meta.json") as fh:
            meta = json.load(fh)
        meta["nics"].append({"netdev": "gone", "ibdev": "ionic_3"})  # no stream at all
        with open(d + "/meta.json", "w") as fh:
            json.dump(meta, fh)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.main(["summary", "--json", d])
        (rec,) = json.loads(out.getvalue())["recordings"]
        flags = {n["netdev"]: n["flags"] for n in rec["nics"]}
        self.assertEqual(list(flags), ["idle", "once", "port", "gone"])
        self.assertEqual(flags["idle"], [])
        for nic in ("once", "port", "gone"):
            self.assertEqual(flags[nic][0], "no_data", nic)
        with contextlib.redirect_stdout(out):
            R.main(["summary", d, "--nics", "gone"])
        self.assertIn("gone (ionic_3)", out.getvalue())
        self.assertIn("flags: no_data", out.getvalue())

    def test_a_host_without_rdma_samples_does_not_hide_the_others(self):
        t0, rtt, real, err, v = steady(200)
        spec = {"netdev": "n0", "source": "rdma", "names": [R.RDMA_TX, R.RDMA_RX],
                "t0": t0, "rtt": rtt, "real": real, "err": err,
                "values": np.stack([v, v], axis=1)}  # fmt: skip
        good, bad = self.tmp + "/good", self.tmp + "/bad"
        write_run(good, [spec])
        port = {**spec, "source": "ethtool", "names": R.PAUSE[:2]}
        write_run(bad, [port], host="bad")
        with open(bad + "/meta.json") as fh:
            meta = json.load(fh)
        for at, i in (("start", 0), ("end", -1)):
            meta[at] = {"realtime_ns": int(real[i])}
        with open(bad + "/meta.json", "w") as fh:
            json.dump(meta, fh)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.main(["summary", "--json", "--bins", "0.1", bad, good])
        recs = {r["host"]: r for r in json.loads(out.getvalue())["recordings"]}
        self.assertEqual(recs["h"]["nics"][0]["flags"], [])
        self.assertAlmostEqual(recs["bad"]["seconds"], 0.398)
        (nic,) = recs["bad"]["nics"]
        self.assertEqual(nic["flags"][0], "no_data")
        self.assertEqual(nic["bins"], {"seconds": 0.1})
        with contextlib.redirect_stdout(out):
            R.main(["summary", bad])
        self.assertIn("n0: no rdma stream", out.getvalue())
        with self.assertRaisesRegex(SystemExit, "bad: no rdma/ipc samples"):
            R.run_span(R.Run(bad))  # `report`: nothing to plot
        with open(bad + "/meta.json", "w") as fh:
            json.dump({**meta, "end": None}, fh)  # and not finished
        with self.assertRaisesRegex(SystemExit, "bad: no rdma/ipc samples"):
            R.main(["summary", bad])

    def one(self, t0, rtt, real, err, v, interval=2 * MS, name="x"):
        run = write_run(
            self.tmp + "/" + name,
            [
                {
                    "netdev": "n0",
                    "source": "rdma",
                    "names": ["tx_rdma_ucast_bytes"],
                    "t0": t0,
                    "rtt": rtt,
                    "real": real,
                    "err": err,
                    "values": v.reshape(-1, 1),
                    "interval": interval,
                }
            ],
        )
        return run, run.stream("n0", "rdma")

    def test_slow_sample_does_not_bridge_a_reset(self):
        t0, rtt, real, err, v = steady(40)
        v = v.copy()
        rtt = rtt.copy()
        rtt[20] = 4 * MS  # imprecise sample (> 1.5x median) ...
        v[20:] = v[20:] - v[20]  # ... that also carries a counter reset to 0,
        v[21:] += 1000  # after which the counter keeps counting from 0
        _, s = self.one(t0, rtt, real, err, v)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        # Samples 19 and 21 are adjacent after dropping 20, but a reset lies between them.
        bridged = (r.t_start == s.times()[0][19]) & (r.t_end == s.times()[0][21])
        self.assertTrue(bridged.any())
        self.assertFalse(r.valid[bridged].any())
        self.assertTrue(np.all(r.rate[r.valid] >= 0))

    def test_rdma_dip_stays_a_reset(self):
        # The read-anomaly rule is for IPC replies only: RDMA keeps the plain reset rule.
        t0, rtt, real, err, v = steady(40)
        v = v.copy()
        v[20] = 0
        _, s = self.one(t0, rtt, real, err, v)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        self.assertEqual(r.glitches, 0)
        self.assertTrue(r.reset.any())

    def test_glitch_mask(self):
        a = np.uint64(0x0000_1234_0000_1000)
        v = np.array(
            [
                a,
                a + np.uint64(0x25FDC << 32),
                a + np.uint64(9),
                np.uint64(3),
                a + np.uint64(20),
            ],
            dtype=np.uint64,
        )
        self.assertEqual(R.glitch_mask(v).tolist(), [False, True, False, True, False])

    def test_clock_step_segments(self):
        t0, rtt, real, err, v = steady(100, step_at=50, step_ns=10 * MS)
        _, s = self.one(t0, rtt, real, err, v)
        wall, seg = s.times()[1], s.segments()
        # Sample 49's anchor is before the step and the next anchor after it: uncertain.
        self.assertTrue(np.isnan(wall[49]))
        self.assertEqual(seg[49], -1)
        self.assertEqual(seg[48], 0)
        self.assertEqual(seg[50], 1)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        # No displayed interval spans the step, but local rates on both sides are fine.
        self.assertFalse(r.valid[48:50].any())
        self.assertTrue(r.valid[:48].all() and r.valid[50:].all())
        self.assertTrue(np.allclose(r.rate[r.valid] * 8 / 1e9, 400.0))

    def test_peak_includes_last_window_and_needs_resolution(self):
        t0, rtt, real, err, v = steady(11)  # exactly 20 ms of 2 ms samples
        v = v.copy()
        v[6:] += 2_000_000  # extra bytes in the last 10 ms only
        _, s = self.one(t0, rtt, real, err, v)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        m = r.valid & ~r.lowres
        peak = R.window_rates(r, m, 8 / 1e9).max()
        self.assertGreater(peak, 400.0 + 1.0)  # the last window carries the extra bytes
        # 1 s sampling cannot give a 10 ms peak.
        t0, rtt, real, err, v = steady(5, interval=1000 * MS)
        _, s = self.one(t0, rtt, real, err, v, interval=1000 * MS, name="coarse")
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        self.assertEqual(len(R.window_rates(r, r.valid & ~r.lowres, 8 / 1e9)), 0)
        st = R.series_stats(r, *R.run_span(R.Run(self.tmp + "/coarse")), 8 / 1e9)
        self.assertTrue(np.isnan(st["peak10"]))
        self.assertAlmostEqual(st["p99"], 400.0, places=3)  # of the intervals, then

    def test_p99_is_not_above_the_peak(self):
        # 400 Gb/s, every other sample late: 440 and 360 by turns, but not over 10 ms
        t0, rtt, real, err, v = steady(501)
        v[1::2] += 5_000_000 * 2
        _, s = self.one(t0, rtt, real, err, v)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        st = R.series_stats(r, r.w_start[0], r.w_end[-1], 8 / 1e9)
        self.assertGreater(r.rate.max() * 8 / 1e9, 435)
        self.assertLessEqual(st["p99"], st["peak10"])
        self.assertLess(st["peak10"], 410)

    def test_one_coarse_interval_only_cuts_the_peak_windows(self):
        # 5 ms sampling with one 12 ms gap (not low-res: 3x baseline is 15 ms): both sides
        # still have enough data for 10 ms windows.
        steps = [5] * 6 + [12] + [5] * 6
        t0 = (np.concatenate([[0], np.cumsum(steps)]) * MS + 10**12).astype(np.uint64)
        n = len(t0)
        rtt = np.full(n, 1 * MS, dtype=np.uint64)
        real = (t0.astype(np.int64) + 1_700_000_000 * 10**9).astype(np.uint64)
        v = ((t0 - t0[0]).astype(np.float64) * 50.0).astype(np.uint64)  # 400 Gb/s
        _, s = self.one(t0, rtt, real, np.zeros(n, dtype=np.uint64), v, interval=5 * MS)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        mask = r.valid & ~r.lowres
        self.assertTrue(mask.all())  # the 12 ms interval is not low resolution
        rates = R.window_rates(r, mask, 8 / 1e9)
        self.assertGreater(len(rates), 2)
        self.assertAlmostEqual(rates.max(), 400.0, places=3)

    def test_budget_respects_nic_filter(self):
        t0, rtt, real, err, v = steady(10)
        streams = [
            {
                "netdev": f"n{i}",
                "source": "rdma",
                "names": ["tx_rdma_ucast_bytes"],
                "t0": t0,
                "rtt": rtt,
                "real": real,
                "err": err,
                "values": v.reshape(-1, 1),
            }
            for i in range(8)
        ]
        run = write_run(self.tmp + "/multi", streams)
        self.assertEqual(len(R.plotted_streams([run], ["n3"])), 1)
        self.assertEqual(len(R.plotted_streams([run], None)), 8)

    def test_average_skips_reset_interval(self):
        t0, rtt, real, err, v = steady(30)
        v = v.copy()
        v[15:] = v[15:] - v[15]  # reset at sample 15
        _, s = self.one(t0, rtt, real, err, v)
        r = R.Rates(s, "tx_rdma_ucast_bytes")
        w = s.times()[1]
        st = R.series_stats(r, w[0], w[-1], 8 / 1e9)
        self.assertAlmostEqual(st["avg"], 400.0, places=3)
        self.assertLess(st["coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
