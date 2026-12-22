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
"""tools/harness/cco/bound_latency.py on the CPU.

The worked example is the gemm_ar_flash_decode case's step 1 (its step1/probe_k1024.json):
the bounds it gives are the ones the case's README and bounds.md quote. The three files are
frozen copies in fixtures/bound_latency/; the case is not in this repository.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
HARNESS = REPO / "tools" / "harness" / "cco"
STEP1 = Path(__file__).resolve().parent / "fixtures" / "bound_latency"

spec = importlib.util.spec_from_file_location(
    "harness_bound_latency", HARNESS / "bound_latency.py"
)
bl = importlib.util.module_from_spec(spec)
sys.modules["harness_bound_latency"] = bl
spec.loader.exec_module(bl)

ROW = {
    "m": 48,
    "ar_bytes": 48 * 5120 * 2,
    "gemm_aiter_cold": 4.0,
    "ar_aiter": 7.5,
    "quant_aiter": 2.0,
    "chain_aiter_cold": 14.0,
}


def test_the_bounds_of_one_bucket():
    b = bl.bucket(ROW, dict(bl.DEFAULTS))
    assert b["native_us"] == 14.0 and b["fold_us"] == 11.5 and b["ideal_us"] == 7.5
    assert b["boundary_us"] == pytest.approx(0.5)
    assert b["fold_saving_pct"] == pytest.approx(100 * 2.5 / 14)
    assert b["ideal_saving_pct"] == pytest.approx(100 * 6.5 / 14)
    # a two-shot moves 2 * bytes / world over each link
    assert b["ar_link_floor_us"] == pytest.approx(2 * 491520 / 8 / 58.1e3)
    assert b["ar_regime"] == "latency" and b["go"] is True


def test_without_a_measured_chain_the_parts_add_up():
    row = dict(ROW, chain_aiter_cold="not applicable")
    b = bl.bucket(row, dict(bl.DEFAULTS))
    assert b["native_us"] == pytest.approx(13.5) and b["boundary_us"] == 0


def test_a_bucket_missing_a_part_is_skipped_and_the_gain_threshold_decides():
    cfg = dict(bl.DEFAULTS)
    assert bl.bucket({"m": 6, "gemm_aiter_cold": 1.0, "ar_aiter": 2.0}, cfg) is None
    assert bl.bucket(dict(ROW, ar_aiter=None), cfg) is None
    assert bl.bucket(ROW, dict(cfg, min_gain_pct=20.0))["go"] is False
    big = dict(ROW, ar_bytes=7864320, ar_aiter=42.0, chain_aiter_cold=58.0)
    assert bl.bucket(big, cfg)["ar_regime"] == "bandwidth"


def test_step1_bounds_are_what_the_case_quotes(tmp_path):
    out_md, out_json = tmp_path / "b.md", tmp_path / "b.json"
    assert (
        bl.main(
            [
                str(STEP1 / "probe_k1024.json"),
                "--out-md",
                str(out_md),
                "--out-json",
                str(out_json),
            ]
        )
        == 0
    )
    got = json.loads(out_json.read_text())["buckets"]
    want = json.loads((STEP1 / "bounds.json").read_text())["buckets"]
    assert [b["m"] for b in got] == [6, 48, 96, 192, 384, 768]
    for g, w in zip(got, want):
        assert g.pop("hw_parts") == pytest.approx(w.pop("hw_parts"))
        assert g == pytest.approx(w)
    assert [round(b["fold_saving_pct"]) for b in got] == [19, 17, 16, 12, 11, 7]
    assert [round(b["ideal_saving_pct"]) for b in got] == [51, 46, 48, 40, 42, 28]
    assert out_md.read_text() == (STEP1 / "bounds.md").read_text()


def test_bad_input_exits_2(tmp_path, capsys):
    assert bl.main([str(tmp_path / "absent.json")]) == 2
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"rows": [{"m": 6}]}))
    assert bl.main([str(empty)]) == 2
    assert "no row has every part" in capsys.readouterr().err


def test_the_hardware_floor():
    cfg = dict(bl.DEFAULTS)
    hw = bl.hw_floor(48, 5120, 1024, 48 * 5120 * 2, cfg)
    # the weights dominate the GEMM's bytes: 5 MiB at 8 TB/s
    assert hw["gemm_floor_us"] == pytest.approx(
        (5120 * 1024 + 5120 + 48 * 1024 + 48 * 32) / 8e6
    )
    # the two-shot's link floor binds, plus a kernel and two hops
    link = 2 * 48 * 5120 * 2 / 8 / 58.1e3
    assert cfg["hop_us"] == 0.6  # measured, G950-XGMI-01
    assert hw["hw_floor_us"] == pytest.approx(link + 1.87 + 2 * 0.6)
    assert hw["hw_parts"]["hops"] == 2
    small = bl.hw_floor(6, 5120, 1024, 6 * 5120 * 2, cfg)
    assert small["hw_parts"]["hops"] == 1  # 61 KB: one stage
    # at 768 the GEMM's FLOPs outrun its bytes at these peaks
    big = bl.hw_floor(768, 5120, 1024, 768 * 5120 * 2, cfg)
    assert big["gemm_floor_us"] == pytest.approx(2 * 768 * 5120 * 1024 / 5e9)
    assert bl.hw_floor(48, None, None, 1.0, cfg) is None
    cfg0 = dict(cfg, hop_us=0.0, kernel_us=0.0)
    assert bl.hw_floor(48, 5120, 1024, 48 * 5120 * 2, cfg0)[
        "hw_floor_us"
    ] == pytest.approx(link)


def test_rows_get_the_hardware_floor_when_the_shape_is_known():
    cfg = dict(bl.DEFAULTS)
    data = {"n": 5120, "k": 1024, "rows": [ROW]}
    (b,) = bl.evaluate(data, cfg)
    assert (
        b["hw_floor_us"] < b["ideal_us"] and b["hw_saving_pct"] > b["ideal_saving_pct"]
    )
    assert b["gemm_vs_floor"] == pytest.approx(4.0 / b["gemm_floor_us"])
    assert "T_hw (saving)" in bl.render([b], cfg)
    assert "0.6 µs per cross-GPU hop (measured, G950-XGMI-01)" in bl.render([b], cfg)
    assert f"`targets.floor.us`: {{{ROW['m']}: {b['hw_floor_us']:.2f}}}" in bl.render(
        [b], cfg
    )
    assert "0.0 µs per cross-GPU hop (set with --hop-us)" in bl.render(
        [b], dict(cfg, hop_us=0.0)
    )
    (plain,) = bl.evaluate({"rows": [ROW]}, cfg)
    assert "hw_floor_us" not in plain and "T_hw" not in bl.render([plain], cfg)
