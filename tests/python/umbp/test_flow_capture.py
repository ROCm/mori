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
"""Offline replay contract. Run directly with Python 3, without GPU dependencies."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[3] / "tools" / "umbp_flow.py"
SPEC = importlib.util.spec_from_file_location("umbp_flow", TOOL)
flow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(flow)


class OfflineReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.path = self.directory / "P.jsonl"
        self.rows = []
        for seq, us in enumerate([300_000, 1_000_010, 2_000_030, 2_400_000]):
            row = dict(
                schema=1,
                run="trial",
                instance="P0",
                role="prefill",
                wall_us=1_700_000_000_000_000 + us,
                mono_us=100_000_000 + us + 2 * seq,
                period_ms=1000,
                phase="start" if seq == 0 else "stop" if seq == 3 else "tick",
                seq=seq,
                rows=[["peer_copy", "D0", seq, seq * 256, 0, 0, 0]] if seq else [],
            )
            if not seq:
                row.update(peers=["D0"], nodes=[])
            self.rows.append(row)

    def save(self, path=None, rows=None):
        src = self.rows if rows is None else rows
        p = path or self.path
        p.write_text("".join(json.dumps(r) + "\n" for r in src))
        return p

    def test_interval_deltas_and_partial_bounds(self):
        data = flow.dataset([self.save()])
        self.assertEqual(data["missing"], ["D0"])
        self.assertEqual(data["count"], 3)
        intervals = data["hosts"][0]["frames"]
        self.assertEqual([f[2] for f in intervals], [700012, 1000022, 399972])
        self.assertEqual([f[3] for f in intervals], [True, False, True])
        self.assertEqual([f[4][0][3] for f in intervals], [256, 256, 256])

    def test_real_zero_delta(self):
        self.rows[2]["rows"] = self.rows[1]["rows"]
        _, _, host, _ = flow.read_capture(self.save())
        self.assertEqual(host["frames"][1][4], [])
        self.assertEqual(host["frames"][2][4][0][3], 512)

    def test_no_interpolation_over_missing_tick(self):
        del self.rows[1]
        _, _, host, issues = flow.read_capture(self.save())
        self.assertEqual(host["frames"][:2], [None, None])
        self.assertEqual(host["frames"][2][4][0][3], 256)
        self.assertTrue(any("omitted" in msg for msg in issues))

    def test_late_tick_then_regular_tick_preserves_the_following_interval(self):
        for key in ("wall_us", "mono_us"):
            self.rows[1][key] += 750_000
        _, _, host, issues = flow.read_capture(self.save())
        self.assertEqual(host["frames"][:2], [None, None])
        self.assertEqual(host["frames"][2][4][0][3], 256)
        self.assertTrue(any("omitted" in msg for msg in issues))

    def test_stop_near_boundary_keeps_actual_interval(self):
        for key in ("wall_us", "mono_us"):
            self.rows[3][key] += 600_100
        _, _, host, _ = flow.read_capture(self.save())
        self.assertEqual(len(host["frames"]), 3)
        self.assertEqual(host["frames"][2][2], 1_000_072)
        self.assertTrue(host["frames"][2][3])

    def test_interrupted_final_line(self):
        self.save(rows=self.rows[:-1])
        with self.path.open("ab") as f:
            f.write(b'{"phase": "sto')
        data = flow.dataset([self.path])
        self.assertEqual(data["count"], 2)
        self.assertTrue(any("No stop" in issue for issue in data["warnings"]))
        self.assertTrue(any("unfinished" in issue for issue in data["warnings"]))
        with self.path.open("ab") as f:
            f.write(b"\n")
        with self.assertRaises(ValueError):
            flow.dataset([self.path])

    def test_unsafe_counter_or_clock_reset(self):
        for edit in (
            {"seq": 1},
            {"wall_us": self.rows[1]["wall_us"] - 1},
            {"mono_us": self.rows[1]["mono_us"]},
            {"mono_us": self.rows[2]["mono_us"] + 500000},
            {"phase": "start"},
            {"rows": []},
            {"period_ms": 100},
            {"schema": 2},
            {"rows": [["peer_copy", "D0", 2, 50, 0, 0, 0]]},
            {"rows": [["peer_copy", "D0", -1, 512, 0, 0, 0]]},
            {"rows": [["peer_copy", "D0", 2, 2**53, 0, 0, 0]]},
            {"rows": [["peer_copy", "D0", 2, False, 0, 0, 0]]},
            {"rows": [["peer_copy", "D0", 2, 512, 0, 0, 0]] * 2},
            {"rows": [["store_read", "secret", 2, 512, 0, 0, 0]]},
            {"rows": [["dram_commit", "D0", 2, 512, 0, 0, 0]]},
            {"other": "not permitted"},
        ):
            rows = self.rows.copy()
            rows[2] = {**rows[2], **edit}
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                flow.dataset([self.save(rows=rows)])

    def test_no_baseline_or_end(self):
        for rows in ([], self.rows[:1], self.rows[1:]):
            with self.assertRaises(ValueError):
                flow.dataset([self.save(rows=rows)])

    def test_two_hosts_shifted_and_duplicate_epochs(self):
        self.save()
        p = self.directory / "D.jsonl"
        other = [
            dict(
                r,
                instance="D0",
                role="decode",
                wall_us=r["wall_us"] + 1_000_000,
                rows=[],
            )
            for r in self.rows
        ]
        other[0]["peers"] = []
        self.save(p, other)
        result = flow.dataset([self.path, p], expected=["D1"])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["missing"], ["D1"])
        self.assertEqual([h["begin"] for h in result["hosts"]], [0, 1])
        with self.assertRaises(ValueError):
            flow.dataset([self.path, self.path])
        for r in other:
            r["run"] = "different"
        with self.assertRaises(ValueError):
            flow.dataset([self.path, self.save(p, other)])

    def test_explicit_store_reader_for_complete_pair(self):
        path = self.directory / "usage.json"
        other = [dict(r, instance="D0", role="decode", rows=[]) for r in self.rows]
        other[0]["peers"] = []
        self.rows[1]["rows"].append(["store_read", "P0", 1, 240, 0, 0, 0])
        for row in self.rows[2:]:
            row["rows"].append(["store_read", "P0", 1, 240, 0, 0, 0])
        self.save()
        peer = self.save(self.directory / "D0.jsonl", other)
        data = flow.dataset([self.path, peer])
        self.assertNotIn("store_reader", data)
        for reader in ("D0", "unknown", None, True):
            path.write_text(
                json.dumps(dict(run="trial", hosts={}, store_reader=reader))
            )
            with self.subTest(reader=reader), self.assertRaises(ValueError):
                flow.attach_resident(data, path)
            self.assertNotIn("store_reader", data)
        path.write_text(json.dumps(dict(run="trial", hosts={}, store_reader="P0")))
        with self.assertRaises(ValueError):
            flow.attach_resident(flow.dataset([self.path]), path)
        flow.attach_resident(data, path)
        self.assertEqual(data["store_reader"], "P0")
        self.assertIn('"store_reader":"P0"', flow.report(data))
        other[-1]["rows"] = [["store_read", "D0", 1, 2, 0, 0, 0]]
        self.save(peer, other)
        with self.assertRaises(ValueError):
            flow.attach_resident(flow.dataset([self.path, peer]), path)

    def test_store_reader_cannot_hide_a_second_reader_in_a_gap(self):
        other = [dict(r, instance="D0", role="decode", rows=[]) for r in self.rows]
        other[0]["peers"] = []
        del other[1]
        for row in other[1:]:
            row["rows"] = [["store_read", "D0", 1, 240, 0, 0, 0]]
        for row in self.rows[1:]:
            row["rows"].append(["store_read", "P0", 1, 480, 0, 0, 0])
        peer = self.save(self.directory / "D0.jsonl", other)
        data = flow.dataset([self.save(), peer])
        frames = data["hosts"][1]["frames"]
        self.assertEqual(frames[:2], [None, None])
        self.assertEqual(frames[-1][4], [])
        metadata = self.directory / "usage.json"
        metadata.write_text(json.dumps(dict(run="trial", hosts={}, store_reader="P0")))
        with self.assertRaisesRegex(ValueError, "another requester"):
            flow.attach_resident(data, metadata)
        self.assertNotIn("store_reader", data)

    def test_optional_occupancy(self):
        out = self.directory / "with-usage.html"
        usage = self.directory / "usage.json"
        when = self.rows[1]["wall_us"]
        readings = {"DRAM": [[when, 0, 10], [when + 5, 10, 10]], "SSD": []}
        usage.write_text(json.dumps({"run": "trial", "hosts": {"P0": readings}}))
        capture = self.save()
        self.assertNotIn("resident", flow.dataset([capture])["hosts"][0])
        command = [
            sys.executable,
            str(TOOL),
            str(capture),
            "--resident",
            str(usage),
            "-o",
            str(out),
        ]
        generated = subprocess.run(command, capture_output=True)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        html = out.read_text()
        self.assertIn('"resident":' + json.dumps(readings, separators=(",", ":")), html)
        self.assertIn("drawWidths", html)
        self.assertIn("Transfer volume", html)

    def test_rank_capacity_and_partial_readings(self):
        data = flow.dataset([self.save()])
        path = self.directory / "hbm.json"
        when = self.rows[1]["wall_us"]
        rank = dict(rank=0, slots=10, slot_bytes=256, samples=[[when, 7, 2]])
        ranks = [rank, dict(rank, rank=1, samples=[])]
        path.write_text(json.dumps({"run": "trial", "hosts": {}, "hbm": {"P0": ranks}}))
        flow.attach_resident(data, path)
        self.assertEqual(data["hosts"][0]["hbm"], ranks)
        for broken in [
            [rank, rank],
            [dict(rank, note="extra")],
            [dict(rank, rank=-1)],
            [dict(rank, slots=0)],
            [dict(rank, slot_bytes=2**52)],
            [dict(rank, samples=[[when, 11, 0]])],
            [dict(rank, samples=[[when, 7, 4]])],
            [dict(rank, samples=[[when, 0, -1]])],
            [dict(rank, samples=[[when, 1, 3], [when, 2, 3]])],
        ]:
            path.write_text(
                json.dumps({"run": "trial", "hosts": {}, "hbm": {"P0": broken}})
            )
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                flow.attach_resident(data, path)
        self.assertEqual(data["hosts"][0]["hbm"], ranks)

    def test_media_and_layout(self):
        data = flow.dataset([self.save()])
        path = self.directory / "metadata.json"
        entry = {"label": "Link A", "detail": "source </script><img src=x>"}
        media = {"peer": entry}
        layout = {"P0": {"gpus": 2, "parallelism": "PP2"}}
        source = {"run": "trial", "hosts": {}, "media": media, "layout": layout}
        path.write_text(json.dumps(source))
        flow.attach_resident(data, path)
        self.assertEqual(data["hosts"][0]["layout"], layout["P0"])
        self.assertEqual(data["media"], media)
        self.assertNotIn(entry["detail"], flow.report(data))
        for invalid in [
            {"media": {"missing": entry}},
            {"media": {"tier": {"label": "claimed"}}},
            {"media": {"local": dict(entry, label=" ")}},
            {"media": {"peer": dict(entry, label="x" * 49)}},
            {"media": {"remote": dict(entry, detail="x" * 1025)}},
            {"media": {"peer": dict(entry, detail="x\n")}},
            {"layout": {"D0": layout["P0"]}},
            {"layout": {"P0": {"gpus": True, "parallelism": "PP2"}}},
            {"layout": {"P0": {"gpus": 0, "parallelism": "PP2"}}},
            {"layout": {"P0": {"gpus": 2, "parallelism": "<PP2>"}}},
        ]:
            path.write_text(json.dumps({**source, **invalid}))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                flow.attach_resident(data, path)

    def fabric_source(self):
        start = 1_700_000_000_000_000
        destinations = [[idx, 1, 512, 0, 0, 1, 512, 0] for idx in range(4)]
        frames = [
            [start, start + 1_000_000, rank, 1_000_000, destinations] for rank in (0, 1)
        ]
        return dict(
            schema=1,
            provider="mori.io.fabric",
            run="trial",
            source="P0",
            destination="D0",
            senders=[0, 1],
            receivers=[0, 1, 2, 3],
            period_us=1_000_000,
            frames=frames,
        )

    def test_native_mori_io_only(self):
        source = self.fabric_source()
        path = self.directory / "native.json"
        path.write_text(json.dumps(source))
        data = flow.dataset([self.save()])
        self.assertNotIn("mori_io", data)
        flow.attach_mori_io(data, path)
        self.assertEqual(data["mori_io"], source)
        out = self.directory / "native.html"
        cmd = [
            sys.executable,
            str(TOOL),
            str(self.path),
            "--mori-io",
            str(path),
            "-o",
            str(out),
        ]
        generated = subprocess.run(cmd, capture_output=True)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        self.assertIn(
            '"mori_io":' + json.dumps(source, separators=(",", ":")), out.read_text()
        )
        self.assertIn("Peer L1 fetch", out.read_text())
        self.assertIn("MoRI-IO P/D", out.read_text())

    def test_malformed_mori_io(self):
        source = self.fabric_source()
        path = self.directory / "bad-source.json"
        data = flow.dataset([self.save()])
        frame = source["frames"][0]
        rows = frame[-1]
        for change in [
            {"schema": True},
            {"provider": "unverified"},
            {"run": "other"},
            {"source": "D0", "destination": "P0"},
            {"destination": "D1"},
            {"senders": [0]},
            {"receivers": [0, 1, 2]},
            {"period_us": 2_000_000},
            {"frames": [frame, frame]},
            {"frames": [[frame[0] + 1, *frame[1:]]]},
            {"frames": [[*frame[:3], 0, rows]]},
            {"frames": [[*frame[:4], rows[:-1]]]},
            {"frames": [[*frame[:4], rows[::-1]]]},
            {"frames": [[*frame[:4], [[0, 0, 1, 0, 0, 0, 0, 0], *rows[1:]]]]},
            {"frames": [[*frame[:4], [[0, 1, 1, 0, -1, 1, 1, 0], *rows[1:]]]]},
            {"frames": [[*frame[:4], [[0, 1, 2**53 - 1, 0, 0, 1, 1, 0], *rows[1:]]]]},
        ]:
            path.write_text(json.dumps({**source, **change}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                flow.attach_mori_io(data, path)
        self.assertNotIn("mori_io", data)

    def test_reject_invalid_occupancy(self):
        data = flow.dataset([self.save()])
        path = self.directory / "bad.json"
        invalid = [
            {"run": "different", "hosts": {}},
            {"run": "trial", "hosts": {"D0": {}}},
            {"run": "trial", "hosts": {"P0": {"HBM": []}}},
            {"run": "trial", "hosts": {}, "note": "extra"},
        ]
        for samples in [
            "wrong",
            [1],
            [[1, 2]],
            [[1, 0, 0]],
            [[1, 2, 1]],
            [[1, -1, 2]],
            [[1, True, 2]],
            [[1, 0, 2**53]],
            [[1, 0, 1], [1, 1, 1]],
            [[2, 0, 1], [1, 1, 1]],
            [[1, 0, 1], [2, 1, 2]],
        ]:
            invalid.append({"run": "trial", "hosts": {"P0": {"SSD": samples}}})
        for obj in invalid:
            path.write_text(json.dumps(obj))
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                flow.attach_resident(data, path)
        self.assertNotIn("resident", data["hosts"][0])

    def test_backend_resolution_is_independent_of_requester_transfers(self):
        for row in self.rows[1:]:
            seq = row["seq"]
            row["rows"].extend(
                [
                    ["dram_resolve", "P0", seq, seq * 40, 0, 0, 0],
                    ["ssd_resolve", "P0", seq, seq * 60, 0, 0, 0],
                    ["store_read", "P0", seq, seq * 72, 0, 0, 0],
                    ["promote", "P0", seq, seq * 15, 0, 0, 0],
                ]
            )
        data = flow.dataset([self.save()])
        for frame in data["hosts"][0]["frames"]:
            payload = {r[0]: r[3] for r in frame[4]}
            self.assertEqual(payload["dram_resolve"] + payload["ssd_resolve"], 100)
            self.assertEqual(payload["store_read"], 72)
            self.assertEqual(payload["promote"], 15)
        html = flow.report(data)
        self.assertIn("Resolved for all clients", html)
        self.assertIn("Store loads", html)
        self.assertIn("All traffic", html)
        self.assertIn('id="tierPaths"', html)
        self.assertIn('id="mode"', html)

    def test_tier_cards_retain_only_transfer_fields_and_keep_raw_rows(self):
        for row in self.rows[1:]:
            seq = row["seq"]
            for event in ("probe", "lookup", "fetch", "dram_resolve", "ssd_resolve"):
                row["rows"].append([event, "P0", 3 * seq, 0, 2 * seq, seq, 0])
        data = flow.dataset([self.save()])
        frame = data["hosts"][0]["frames"][1]
        self.assertEqual(len(frame[4]), 6)
        for event in frame[4][1:]:
            self.assertEqual(event[2:], [3, 0, 2, 1, 0])
        html = flow.report(data)
        self.assertNotRegex(html, r"(?i)\bmiss(?:es)?\b")
        for text in [
            "Failed probe / fetch calls",
            "Failed resolves",
            "Busy retries",
            "Resolved bytes",
            "Committed bytes",
            "Served to",
        ]:
            self.assertIn(text, html)

    def test_cli_private_portable_html(self):
        note = "</script><script>alert(1)</script>"
        out = self.directory / "replay.html"
        target = [
            sys.executable,
            str(TOOL),
            "--note",
            note,
            "-o",
            str(out),
            str(self.save()),
        ]
        generated = subprocess.run(target, capture_output=True)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        content = out.read_text()
        self.assertNotIn(note, content)
        self.assertNotIn("/*__UMBP_FLOW__*/", content)
        self.assertNotIn('src="http', content)
        self.assertIn("Play", content)
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        self.assertNotEqual(subprocess.run(target, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
