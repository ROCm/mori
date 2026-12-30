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
"""ainic-netmon-report: offline report (HTML) and CSV export for ainic-netmon recordings.

Reads recording directories written by `ainic-netmon record` (format_version 2):
  nic_meta.json + nic_<netdev>.<source>.bin (earlier recordings: meta.json +
  <netdev>.<source>.bin), records of little-endian u64
  [t0_mono_ns, t1_mono_ns, real_ns, real_err_ns, values...].

Rules (tools/netmon README, design §7.4 / §9):
  * Sample time (monotonic): t0 + f*rtt, f = stream "snapshot_fraction" (rdma 0.70, ipc 0.25).
    A request slower than 1.5x the median rtt has no trustworthy snapshot time: the wait can be
    before the snapshot (rdma stalls, ipc ~136 ms stalls) or after it (ipc requests of a few ms
    snapshot at the start). Such samples are skipped for rates: the rate is taken between the
    surrounding precise samples (counters are cumulative, so no bytes are lost; the interval
    is longer and may become low resolution). With 3x instead of 1.5x, 2 ms rates and even
    10 ms peaks exceeded the 400G line rate on steady traffic (n06-21, 2026-11-11).
  * Wall clock: anchor offset = real - (t0 - real_err/2), trusted only if real_err <= 50 us.
    A change of more than 1 ms between trusted anchors is a clock step: samples are split into
    segments there, and samples between the two anchors around a step are "alignment
    uncertain" (no wall time).
  * Rates: consecutive samples only, counter compared before subtracting (a decrease is a
    reset: no rate, the interval counts as uncovered). IPC replies only (firmware 1.117.5-a-45
    returns one field with garbage upper 32 bits for one sample now and then): a value that
    breaks the order while its raw neighbours agree (v[i-1] <= v[i+1], v[i] outside them) is
    an anomaly: that sample is skipped for that counter and the interval bridging it is
    invalid like a reset (a real reset, e.g. of a small counter or after a long stall, can look
    the same, so it is never bridged into a rate). Without this, the jump back after such a
    value became a "rate" of ~1e9 Gb/s. RDMA (netlink) counters never showed it and keep the plain rule. The
    first and last samples are never judged (one neighbour). An interval longer than 3x the baseline
    (max(configured interval, median observed spacing)) is "low resolution": it only gives the
    interval average and is drawn and counted separately.
  * Stats: average = sum of valid increments / sum of their durations (low-res included);
    peak and p99 are over 10 ms windows; they and the time above a threshold use
    normal-resolution intervals only and come with their coverage.

Only numpy (and plotly for `report`) are needed; nothing here imports mori.
"""

import argparse
import datetime as _dt
import html
import json
import os
import sys

import numpy as np

HEADER = 4
SLOW_FACTOR = 1.5  # n06-21: skips ~2% of rdma and <1% of ipc samples
ANCHOR_MAX_ERR_NS = 50_000
CLOCK_STEP_NS = 1_000_000
LOWRES_FACTOR = 3.0
PEAK_WINDOW_NS = 10_000_000

META_FILE = "nic_meta.json"  # the recorder's file names all start with nic_
RDMA_TX, RDMA_RX = "tx_rdma_ucast_bytes", "rx_rdma_ucast_bytes"
# ethtool port statistics used where a NIC has no firmware IPC (e.g. a VM with a VF). The
# firmware refreshes them only about every 5 s, so their rates are taken between refreshes:
# a sample is a refresh when any of these changed since the previous sample (the same set
# on the live side, exporter.cc kEthtoolPortCounters). NETMON_CUSTOMER_FIXES_DESIGN §2.
ETHTOOL_PORT_COUNTERS = [
    "octets_tx_ok",
    "octets_rx_ok",
    "frames_tx_ok",
    "frames_rx_ok",
    "frames_tx_pripause",
    "frames_rx_pripause",
    "frames_tx_pause",
    "frames_rx_pause",
]
IPC_TX, IPC_RX = "octets_tx_ok", "octets_rx_ok"
CONGESTION = [
    "rx_rdma_cnp_pkts",
    "tx_rdma_cnp_pkts",
    "rx_rdma_ecn_pkts",
    "tx_rdma_retx_pkts",
    "tx_rdma_ack_timeout",
]


# --------------------------------------------------------------------------- loading


class Stream:
    def __init__(self, run_dir, spec):
        self.file = spec["file"]
        self.netdev = spec["netdev"]
        self.source = spec["source"]
        self.names = list(spec["names"])
        self.width = int(spec["record_words"])
        self.interval_ns = int(spec["interval_ns"])
        self.f = float(spec.get("snapshot_fraction", 0.5))
        self.ipc_unverified = bool(spec.get("ipc_unverified", False))
        path = os.path.join(run_dir, self.file)
        size = os.path.getsize(path) if os.path.exists(path) else 0
        n = size // (8 * self.width)  # drop a partial last record (killed mid-write)
        self.partial_bytes = size - n * 8 * self.width
        if n:
            self.rec = np.memmap(path, dtype="<u8", mode="r", shape=(n, self.width))
        else:
            self.rec = np.zeros((0, self.width), dtype="<u8")
        self._times = None

    def col(self, name):
        try:
            return self.rec[:, HEADER + self.names.index(name)]
        except ValueError:
            return None

    def times(self):
        """(t_mono ns float64, wall ns float64 with NaN where uncertain, slow mask)."""
        if self._times is None:
            self._times = sample_times(self.rec, self.f)
        return self._times[:3]

    def refresh_mask(self):
        """ethtool: samples at which the firmware's port statistics were refreshed (any of
        ETHTOOL_PORT_COUNTERS changed since the previous sample). The first sample is never
        one: its values may be from before the recording."""
        cols = [self.col(c) for c in ETHTOOL_PORT_COUNTERS if c in self.names]
        n = len(self.rec)
        m = np.zeros(n, dtype=bool)
        for c in cols:
            m[1:] |= np.asarray(c[1:]) != np.asarray(c[:-1])
        return m

    def segments(self):
        """Wall-clock segment id per sample (-1: alignment uncertain)."""
        self.times()
        return self._times[3]


class Run:
    def __init__(self, run_dir):
        self.dir = run_dir
        meta = os.path.join(run_dir, META_FILE)
        if not os.path.exists(meta):  # recorded before the nic_ prefix
            meta = os.path.join(run_dir, "meta.json")
        with open(meta) as fh:
            self.meta = json.load(fh)
        if self.meta.get("format_version") != 2:
            raise SystemExit(
                f"{run_dir}: unsupported format_version {self.meta.get('format_version')}"
            )
        self.host = (
            self.meta.get("host_id")
            or self.meta.get("hostname")
            or os.path.basename(run_dir)
        )
        self.status = self.meta.get("status", "?")
        self.streams = [Stream(run_dir, s) for s in self.meta["streams"]]
        self.speed = {
            n["netdev"]: n.get("speed_mbps", -1) for n in self.meta.get("nics", [])
        }
        self.tags = self.meta.get("tags") or {}

    def stream(self, netdev, source):
        for s in self.streams:
            if s.netdev == netdev and s.source == source:
                return s
        return None

    def netdevs(self):
        out = []
        for s in self.streams:
            if s.netdev not in out:
                out.append(s.netdev)
        return out


# --------------------------------------------------------------------------- timestamps


def sample_times(rec, f):
    if len(rec) == 0:
        e = np.zeros(0)
        return e, e, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    t0 = rec[:, 0].astype(np.int64)
    t1 = rec[:, 1].astype(np.int64)
    rtt = (t1 - t0).astype(np.float64)
    med = float(np.median(rtt))
    slow = rtt > SLOW_FACTOR * med if med > 0 else np.zeros(len(rtt), dtype=bool)
    t = t0 + f * rtt  # for slow samples this is only a nominal time (see module doc)
    wall, seg = wall_times(rec, t)
    return t, wall, slow, seg


def wall_times(rec, t_mono):
    """Map monotonic sample times to wall clock with clock-step segmentation.

    Returns (wall ns, segment id). Record i's anchor is read just *before* its query, and the
    snapshot happens inside the query, so sample i lies between its own anchor and the next
    trusted anchor after it. If those two anchors are in different segments (a clock step in
    between), the sample's wall time is uncertain: wall = NaN, segment = -1.
    """
    n = len(rec)
    t0 = rec[:, 0].astype(np.float64)
    real = rec[:, 2].astype(np.float64)
    err = rec[:, 3].astype(np.float64)
    off = real - (t0 - err / 2.0)
    good = np.flatnonzero(err <= ANCHOR_MAX_ERR_NS)
    if len(good) == 0:
        return np.full(n, np.nan), np.full(n, -1, dtype=np.int64)
    steps = np.abs(np.diff(off[good])) > CLOCK_STEP_NS
    seg_of_good = np.concatenate([[0], np.cumsum(steps)]).astype(np.int64)
    idx = np.arange(n)
    before = np.searchsorted(good, idx, side="right") - 1  # last trusted anchor <= i
    after = before + 1  # first trusted anchor > i
    has_before = before >= 0
    has_after = after < len(good)
    seg_before = seg_of_good[np.clip(before, 0, len(good) - 1)]
    seg_after = seg_of_good[np.clip(after, 0, len(good) - 1)]
    seg = np.where(has_before, seg_before, seg_after)
    seg = np.where(has_before & has_after & (seg_before != seg_after), -1, seg)
    nseg = int(seg_of_good[-1]) + 1
    seg_off = np.array([np.median(off[good][seg_of_good == k]) for k in range(nseg)])
    wall = np.where(seg >= 0, t_mono + seg_off[np.clip(seg, 0, None)], np.nan)
    return wall, seg


# --------------------------------------------------------------------------- rates and stats


def glitch_mask(v):
    """IPC read anomalies (module doc), judged on the raw neighbours: v[i-1] <= v[i+1] and
    v[i] outside them. Same rule as LiveRates (live push)."""
    v = np.asarray(v, dtype=np.uint64)
    g = np.zeros(len(v), dtype=bool)
    if len(v) >= 3:
        a, b, c = v[:-2], v[1:-1], v[2:]
        g[1:-1] = (a <= c) & ((b < a) | (b > c))
    return g


class Rates:
    """Per-interval rates of one counter. Arrays are per interval (len = samples - 1)."""

    def __init__(self, stream, name):
        t, wall, slow = stream.times()
        seg = stream.segments()
        v = stream.col(name)
        self.name = name
        resets_between = None
        self.glitches = 0
        if v is not None:
            v = np.asarray(v)
            forced = None
            if stream.source == "ipc":
                # IPC read anomalies first (module doc): the sample is skipped for this
                # counter and the interval bridging it is a reset (never a rate).
                g = glitch_mask(v)
                if g.any():
                    self.glitches = int(g.sum())
                    forced = np.cumsum(g)[~g]
                    ok_g = ~g
                    t, wall, seg, v = t[ok_g], wall[ok_g], seg[ok_g], v[ok_g]
                    slow = slow[ok_g]
            # Counter resets are found on the full series first, so dropping an imprecise
            # sample can never bridge over a reset (e.g. 1000 -> [0] -> 1200 is not +200).
            dec = np.concatenate([[0], np.cumsum(v[1:] < v[:-1])])
            if forced is not None:
                dec = dec + forced
            keep = ~slow  # imprecise (slow) samples are skipped, see module doc
            if stream.source == "ethtool":
                # Only refreshes are readings; the first one is the base, so the first rate
                # starts there (the values before it may predate the recording).
                keep = keep & stream.refresh_mask()
            t, wall, seg, v, dec = t[keep], wall[keep], seg[keep], v[keep], dec[keep]
            resets_between = np.diff(dec) > 0
        n = 0 if v is None else len(v)
        self.base_ns = float(stream.interval_ns)
        if n < 2:
            z = np.zeros(0)
            self.t_start = self.t_end = self.w_start = self.w_end = self.rate = (
                self.dv
            ) = self.dt = z
            self.valid = self.lowres = self.local_valid = np.zeros(0, dtype=bool)
            self.reset = self.clock = np.zeros(0, dtype=bool)
            return
        later, earlier = v[1:], v[:-1]
        ok = (later >= earlier) & ~resets_between  # compare before subtracting (u64)
        dv = np.where(ok, later - np.where(ok, earlier, later), 0).astype(np.float64)
        dt = np.diff(t)
        valid = ok & (dt > 0)
        dt_ok = dt[valid]
        base = max(
            float(stream.interval_ns), float(np.median(dt_ok)) if len(dt_ok) else 0.0
        )
        self.t_start, self.t_end = t[:-1], t[1:]
        self.w_start, self.w_end = wall[:-1], wall[1:]
        self.dv, self.dt = dv, dt
        # Local validity (monotonic rate is meaningful) vs wall-clock validity (both ends in
        # the same clock segment): display and windowed stats need both.
        self.local_valid = valid
        same_seg = (seg[:-1] == seg[1:]) & (seg[:-1] >= 0)
        self.valid = (
            valid & same_seg & np.isfinite(self.w_start) & np.isfinite(self.w_end)
        )
        self.base_ns = base
        self.lowres = (
            self.valid & (dt > LOWRES_FACTOR * base)
            if base > 0
            and stream.source != "ethtool"  # refresh intervals: all "normal"
            else np.zeros_like(valid)
        )
        # Why an interval is not usable (for the importer's gap series): a counter reset /
        # decrease, or a rate that is fine locally but has no certain wall-clock placement.
        self.reset = ~ok
        self.clock = valid & ~self.valid
        with np.errstate(divide="ignore", invalid="ignore"):
            self.rate = np.where(self.valid, dv / dt * 1e9, np.nan)  # per second

    def clip(self, w0, w1):
        """Mask of intervals lying inside [w0, w1] (wall ns)."""
        return self.valid & (self.w_start >= w0) & (self.w_end <= w1)

    def end_ms(self):
        """Wall-clock end of each interval in integer ms (VM's resolution); -1 if unknown."""
        e = np.where(np.isfinite(self.w_end), self.w_end, -1e6)
        return np.round(e / 1e6).astype(np.int64)


# --------------------------------------------------------------------------- windows
# One rule shared by the offline report and the dashboards (NETMON_DASHBOARD_DESIGN §3.4):
# windows are (t - w, t] on a grid of integer ms; an interval belongs to the window that
# contains its (ms-rounded) end time. Envelope and mean use normal-resolution intervals.


def epoch_grid(from_ms, to_ms, step_ms):
    """Window ends covering [from_ms, to_ms], aligned to multiples of step from the epoch
    (Grafana's alignment; NETMON_DASHBOARD_DESIGN §2)."""
    step_ms = max(int(step_ms), 1)
    first = (int(from_ms) // step_ms) * step_ms
    last = -(-int(to_ms) // step_ms) * step_ms
    return np.arange(first, last + 1, step_ms, dtype=np.int64)


def window_aggregate(r, grid_ms, w_ms, scale=1.0):
    """Per window ending at grid_ms[i] (window (t - w_ms, t]): max, min, mean over
    normal-resolution intervals, the max low-resolution rate, and max_all / mean_all over
    every valid interval (normal and low resolution: the dashboards' peak and average
    lines). NaN where a window has no such interval (no zero filling)."""
    grid_ms = np.asarray(grid_ms, dtype=np.int64)
    n = len(grid_ms)
    out = {
        k: np.full(n, np.nan)
        for k in ("max", "min", "mean", "low", "max_all", "mean_all")
    }
    if n == 0 or len(r.valid) == 0:
        return out
    end = r.end_ms()
    step = int(grid_ms[1] - grid_ms[0]) if n > 1 else int(w_ms)
    if step != int(w_ms):
        raise ValueError("window_aggregate needs window == grid step")
    # Window index: grid[i] - w < end <= grid[i]  ->  i = ceil((end - grid[0]) / step)
    idx = -((grid_ms[0] - end) // step)
    inside = (idx >= 0) & (idx < n)
    normal = r.valid & ~r.lowres & inside
    low = r.valid & r.lowres & inside
    if normal.any():
        i = idx[normal]
        vals = r.rate[normal] * scale
        mx = np.full(n, -np.inf)
        mn = np.full(n, np.inf)
        np.maximum.at(mx, i, vals)
        np.minimum.at(mn, i, vals)
        dv = np.bincount(i, weights=r.dv[normal], minlength=n)
        dt = np.bincount(i, weights=r.dt[normal], minlength=n)
        has = np.bincount(i, minlength=n) > 0
        out["max"] = np.where(has, mx, np.nan)
        out["min"] = np.where(has, mn, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["mean"] = np.where(has & (dt > 0), dv / dt * 1e9 * scale, np.nan)
    every = r.valid & inside
    if every.any():
        i = idx[every]
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, i, r.rate[every] * scale)
        dv = np.bincount(i, weights=r.dv[every], minlength=n)
        dt = np.bincount(i, weights=r.dt[every], minlength=n)
        has = np.bincount(i, minlength=n) > 0
        out["max_all"] = np.where(has, mx, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["mean_all"] = np.where(has & (dt > 0), dv / dt * 1e9 * scale, np.nan)
    if low.any():
        lw = np.full(n, -np.inf)
        np.maximum.at(lw, idx[low], r.rate[low] * scale)
        out["low"] = np.where(np.isfinite(lw), lw, np.nan)
    return out


def weighted_quantile(values, weights, q):
    if len(values) == 0 or weights.sum() <= 0:
        return float("nan")
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(cw, q), len(v) - 1)])


def series_stats(r, w0, w1, scale, threshold=None):
    """Stats of a Rates object in the window; values multiplied by `scale`."""
    m = r.clip(w0, w1)
    normal = m & ~r.lowres
    span = max(w1 - w0, 1.0)
    out = {
        "coverage": float(r.dt[normal].sum() / span) if normal.any() else 0.0,
        "lowres_n": int((m & r.lowres).sum()),
        "lowres_s": float(r.dt[m & r.lowres].sum() / 1e9),
    }
    out["avg"] = (
        float(r.dv[m].sum() / r.dt[m].sum() * 1e9 * scale)
        if r.dt[m].sum() > 0
        else float("nan")
    )
    vals = r.rate[normal] * scale
    wts = r.dt[normal]
    # p99 and peak over the same windows: a single interval is off by the error of two sample
    # times, so its p99 can be above the 10 ms peak. Coarser sampling has only the intervals.
    windows = window_rates(r, normal, scale)
    if len(windows):
        out["peak10"] = float(windows.max())
        out["p99"] = weighted_quantile(windows, np.ones(len(windows)), 0.99)
    else:
        out["peak10"], out["p99"] = float("nan"), weighted_quantile(vals, wts, 0.99)
    out["above"] = (
        float(wts[vals > threshold].sum() / wts.sum())
        if threshold and wts.sum() > 0
        else float("nan")
    )
    return out


def window_rates(r, mask, scale):
    """Rates over 10 ms windows lying entirely in normal-resolution coverage.

    Only intervals no longer than the window can resolve 10 ms: longer ones cut the runs (an
    interval average is not a 10 ms rate) without discarding the usable data around them.
    Windows step by half a window and always include the one ending at the run's end.
    """
    idx = np.flatnonzero(mask & (r.dt <= PEAK_WINDOW_NS))
    out = [np.zeros(0)]
    for ii in filter(len, np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)):
        t = np.concatenate([[r.t_start[ii[0]]], r.t_end[ii]])
        c = np.concatenate([[0.0], np.cumsum(r.dv[ii])])
        last = t[-1] - PEAK_WINDOW_NS
        if last < t[0]:
            continue
        g = np.unique(np.append(np.arange(t[0], last, PEAK_WINDOW_NS / 2), last))
        out.append(
            (np.interp(g + PEAK_WINDOW_NS, t, c) - np.interp(g, t, c))
            / PEAK_WINDOW_NS
            * 1e9
            * scale
        )
    return np.concatenate(out)


# --------------------------------------------------------------------------- report


def overview_step_ms(w0, w1, bins):
    return max(1, int(np.ceil((w1 - w0) / 1e6 / max(bins, 1))))


def overview_series(r, w0, w1, bins, scale):
    """Envelope (min, max) and mean per window, by the rule shared with the dashboards
    (window_aggregate on an epoch-aligned ms grid), plus the low-resolution intervals as
    flat segments for display."""
    step = overview_step_ms(w0, w1, bins)
    grid = epoch_grid(w0 / 1e6, w1 / 1e6, step)
    a = window_aggregate(r, grid, step, scale)
    m = r.clip(w0, w1)
    lo = m & r.lowres
    return (
        grid.astype(np.float64) * 1e6,
        a["min"],
        a["max"],
        a["mean"],
        (r.w_start[lo], r.w_end[lo], r.rate[lo] * scale),
    )


def detail_series(r, w0, w1, scale):
    """Raw rate points in the window, with NaN breaks at gaps (invalid / low-res)."""
    m = r.clip(w0, w1)
    normal = m & ~r.lowres
    idx = np.flatnonzero(normal)
    if len(idx) == 0:
        return np.zeros(0), np.zeros(0), (np.zeros(0), np.zeros(0), np.zeros(0))
    x = r.w_end[idx]
    y = r.rate[idx] * scale
    # Break the line at gaps: repeat the next x with a NaN y (x itself stays a valid time).
    gap = np.flatnonzero(np.diff(idx) != 1)
    x = np.insert(x, gap + 1, x[gap + 1])
    y = np.insert(y, gap + 1, np.nan)
    lo = m & r.lowres
    return x, y, (r.w_start[lo], r.w_end[lo], r.rate[lo] * scale)


class Fig:
    """Collects traces per subplot row for one NIC; renders with plotly."""

    def __init__(self, title):
        self.title = title
        self.rows = []  # (row title, [traces])

    def row(self, title):
        self.rows.append((title, []))
        return self.rows[-1][1]


def add_series(traces, r, w0, w1, scale, label, color, mode, bins):
    import plotly.graph_objects as go

    if mode == "detail":
        x, y, lo = detail_series(r, w0, w1, scale)
        traces.append(
            go.Scattergl(
                x=_dtn(x),
                y=y,
                name=label,
                mode="lines",
                line=dict(color=color, width=1.5),
                connectgaps=False,
                legendgroup=label,
            )
        )
    else:
        c, mn, mx, mean, lo = overview_series(r, w0, w1, bins, scale)
        xs = _dtn(c)
        traces.append(
            go.Scattergl(
                x=xs,
                y=mx,
                name=label + " max",
                mode="lines",
                line=dict(color=color, width=0.5),
                connectgaps=False,
                legendgroup=label,
                showlegend=False,
            )
        )
        traces.append(
            go.Scattergl(
                x=xs,
                y=mn,
                name=label + " min",
                mode="lines",
                line=dict(color=color, width=0.5),
                fill="tonexty",
                connectgaps=False,
                legendgroup=label,
                showlegend=False,
            )
        )
        traces.append(
            go.Scattergl(
                x=xs,
                y=mean,
                name=label,
                mode="lines",
                line=dict(color=color, width=1.5),
                connectgaps=False,
                legendgroup=label,
            )
        )
    s, e, v = lo
    if len(s):
        xs, ys = [], []
        for a, b, val in zip(s, e, v):
            xs += [a, b, b]
            ys += [val, val, np.nan]
        traces.append(
            go.Scattergl(
                x=_dtn(np.array(xs)),
                y=ys,
                name=label + " (low-res avg)",
                mode="lines",
                line=dict(color=color, width=1, dash="dash"),
                connectgaps=False,
                legendgroup=label,
                showlegend=False,
            )
        )


def _dtn(ns):
    """Finite ns timestamps (float) -> datetime64[ns] array for a plotly date axis."""
    return (
        np.round(np.asarray(ns, dtype=np.float64))
        .astype(np.int64)
        .astype("datetime64[ns]")
    )


# Categorical palette in fixed order (validated: lightness, chroma, CVD and normal-vision
# separation pass on the light surface; slots 3-5 are below 3:1 contrast, so every series is
# also named in the legend and hover, and the summary table is the text view).
PALETTE = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]
TX, RX = (
    PALETTE[0],
    PALETTE[1],
)  # colour follows the entity: tx is always blue, rx orange


def build_nic_fig(run, netdev, w0, w1, mode, bins):
    fig = Fig(f"{run.host} / {netdev}")
    gbps = 8 / 1e9
    rd = run.stream(netdev, "rdma")
    ip = run.stream(netdev, "ipc")
    if rd is not None:
        tr = fig.row("RDMA payload bytes, Gb/s")
        add_series(tr, Rates(rd, RDMA_TX), w0, w1, gbps, "tx", TX, mode, bins)
        add_series(tr, Rates(rd, RDMA_RX), w0, w1, gbps, "rx", RX, mode, bins)
        tr = fig.row("Congestion and retransmission, per second")
        for i, name in enumerate(CONGESTION):
            if rd.col(name) is not None:
                add_series(
                    tr, Rates(rd, name), w0, w1, 1.0, name, PALETTE[i], mode, bins
                )
    if ip is not None:
        tr = fig.row("Port wire bytes (IPC), Gb/s, all traffic incl. ACKs")
        add_series(tr, Rates(ip, IPC_TX), w0, w1, gbps, "wire tx", TX, mode, bins)
        add_series(tr, Rates(ip, IPC_RX), w0, w1, gbps, "wire rx", RX, mode, bins)
        active = [
            n
            for n in ip.names
            if (
                n.endswith("_1us_count")
                and ("pripause" in n or n == "rx_pause_1us_count")
            )
            and len(ip.col(n)) > 1
            and int(ip.col(n)[-1]) != int(ip.col(n)[0])
        ]
        if active:
            more = len(active) - len(PALETTE)
            tr = fig.row(
                "PFC pause counter increments /s (semantics unvalidated)"
                + (f"; {more} more in csv" if more > 0 else "")
            )
            for k, name in enumerate(
                active[: len(PALETTE)]
            ):  # never more hues than the palette
                add_series(
                    tr, Rates(ip, name), w0, w1, 1.0, name, PALETTE[k], mode, bins
                )
    return fig


def to_plotly(fig):
    """One NIC: stacked panels sharing the time axis, one y-scale per panel."""
    from plotly.subplots import make_subplots

    n = len(fig.rows)
    sp = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.32 / n,
        subplot_titles=[t for t, _ in fig.rows],
    )
    legends = {}
    for i, (_, traces) in enumerate(fig.rows):
        key = "legend" if i == 0 else f"legend{i + 1}"
        for tr in traces:
            tr.legend = key
            sp.add_trace(tr, row=i + 1, col=1)
        top = sp.layout["yaxis" if i == 0 else f"yaxis{i + 1}"].domain[1]
        # Each panel has its own legend, right-aligned on the panel's title line.
        legends[key] = dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=top,
            yanchor="bottom",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        )
    sp.update_layout(
        title=dict(text=fig.title, x=0.01, xanchor="left"),
        height=250 * n + 90,
        hovermode="x unified",
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        font=dict(color="#3d3d3a", size=12),
        margin=dict(l=60, r=20, t=70, b=40),
        **legends,
    )
    sp.update_annotations(font=dict(size=12, color="#5f5e5a"), x=0, xanchor="left")
    sp.update_xaxes(tickformat="%H:%M:%S.%L", gridcolor="#e8e7e2", zeroline=False)
    sp.update_yaxes(gridcolor="#e8e7e2", zeroline=False, rangemode="tozero")
    return sp


def render_html(runs, figs, summary_rows, notes, out_path, title):
    parts = [
        f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title>",
        "<style>body{font-family:sans-serif;margin:16px} table{border-collapse:collapse;font-size:12px}"
        " td,th{border:1px solid #ccc;padding:2px 6px;text-align:right} th{background:#f3f3f3}"
        " td.l{text-align:left} .note{color:#a60}</style></head><body>",
        f"<h2>{html.escape(title)}</h2>",
    ]
    for n in notes:
        parts.append(f"<p class='note'>{html.escape(n)}</p>")
    parts.append(
        "<table><tr><th>host</th><th>netdev</th><th>series</th><th>avg</th><th>peak 10 ms</th>"
        "<th>p99</th><th>&gt;80% line</th><th>coverage</th><th>low-res (n / s)</th>"
        "<th>samples / missed / dropped / errors</th></tr>"
    )
    for r in summary_rows:
        parts.append(
            "<tr>"
            + "".join(
                (
                    f"<td class='l'>{html.escape(str(c))}</td>"
                    if i < 3
                    else f"<td>{html.escape(str(c))}</td>"
                )
                for i, c in enumerate(r)
            )
            + "</tr>"
        )
    parts.append("</table>")
    first = True
    for fig in figs:
        if not fig.rows:
            continue
        parts.append(to_plotly(fig).to_html(full_html=False, include_plotlyjs=first))
        first = False
    parts.append("</body></html>")
    data = "\n".join(parts)
    with open(out_path, "w") as fh:
        fh.write(data)
    return len(data)


def parse_window(spec, w0, w1):
    """START,END as seconds from the common start (e.g. 12.5,13.0) or ISO times (UTC)."""
    a, b = spec.split(",")

    def one(x):
        x = x.strip()
        try:
            return w0 + float(x) * 1e9
        except ValueError:
            t = _dt.datetime.fromisoformat(x)
            if t.tzinfo is None:
                t = t.replace(tzinfo=_dt.timezone.utc)
            return t.timestamp() * 1e9

    s, e = one(a), one(b)
    if not (w0 <= s < e <= w1):
        raise SystemExit(
            f"--window {spec} is outside the common recording window "
            f"(0 to {(w1 - w0) / 1e9:.2f} s)"
        )
    return s, e


def plotted_streams(runs, nics):
    """(stream, number of curves drawn from it) for everything the report will plot."""
    out = []
    for r in runs:
        for s in r.streams:
            if (
                (nics and s.netdev not in nics)
                or s.source not in ("rdma", "ipc")
                or not len(s.rec)
            ):
                continue
            if s.source == "rdma":
                n = 2 + len(CONGESTION)
            else:
                n = 2 + len(PALETTE)  # wire tx/rx + at most one palette of PFC counters
            out.append((s, n))
    return out


def run_span(r, whole=False):
    """Wall-clock window of one recording: the span of its plotted (rdma/ipc) streams.
    ethtool samples once per second and is not plotted, so it must not shrink the window.
    whole: without such a stream, all of the recording.
    """
    ws = [
        s.times()[1]
        for s in r.streams
        if s.source in ("rdma", "ipc") and len(s.rec) > 1
    ]
    ws = [w[np.isfinite(w)] for w in ws]
    ws = [w for w in ws if len(w) > 1]
    if not ws and whole and r.meta.get("end"):  # null: not finished
        return tuple(float(r.meta[at]["realtime_ns"]) for at in ("start", "end"))
    if not ws:
        raise SystemExit(f"{r.dir}: no rdma/ipc samples")
    return min(w[0] for w in ws), max(w[-1] for w in ws)


def cmd_report(args):
    try:
        import plotly  # noqa: F401
    except ImportError:
        raise SystemExit("plotly is required for `report`: pip install plotly")
    runs = [Run(d) for d in args.run_dirs]
    notes = []
    starts, ends = [], []
    for r in runs:
        a, b = run_span(r)
        starts.append(a)
        ends.append(b)
        if r.status not in ("complete", "interrupted"):
            notes.append(
                f"{r.host}: recording status is '{r.status}' (not finished normally); data up to the last whole record is shown."
            )
        if r.meta.get("abandoned"):
            notes.append(
                f"{r.host}: streams abandoned at stop: {', '.join(r.meta['abandoned'])}"
            )
        for d in r.meta.get("degraded", []):
            notes.append(
                f"{r.host}: {d['netdev']}.{d['source']} not recorded: {d['reason']}"
            )
        for s in r.streams:
            if s.ipc_unverified:
                notes.append(f"{r.host}: {s.file} recorded with --ipc-unverified")
            if s.source == "ipc" and len(s.rec) >= 3:
                # IPC read anomalies (module doc) in the plotted counters
                cols = [c for c in (IPC_TX, IPC_RX) if c in s.names]
                n_anom = sum(int(glitch_mask(s.col(c)).sum()) for c in cols)
                if n_anom:
                    notes.append(
                        f"{r.host}: {s.file}: {n_anom} IPC read anomalies skipped in the wire-byte "
                        "counters (single bad values; see the module doc)"
                    )
            unc = int(np.sum(~np.isfinite(s.times()[1])))
            if unc:
                notes.append(
                    f"{r.host}: {s.file}: {unc} samples have uncertain wall-clock alignment (clock step)"
                )
    w0, w1 = max(starts), min(ends)
    if w1 <= w0:
        raise SystemExit("the recordings do not overlap in time")
    mode = "overview"
    if args.window:
        w0, w1 = parse_window(args.window, w0, w1)
        mode = "detail"
    figs, rows = [], []
    plotted = plotted_streams(runs, args.nics)
    nseries = sum(n for _, n in plotted)
    bins = args.bins
    if mode == "overview":
        # Budget: ~3 traces x bins points per series, ~25 bytes per point in the HTML.
        max_bins = int(args.max_mb * 1e6 / max(nseries, 1) / 3 / 25)
        if bins > max_bins:
            notes.append(
                f"overview reduced to {max_bins} bins per series to stay within {args.max_mb} MB"
            )
            bins = max(max_bins, 50)
    else:
        npts = 0
        for s, ncurves in plotted:  # same NIC filter and curve count as the plots
            w = s.times()[1]
            npts += int(np.sum((w >= w0) & (w <= w1))) * ncurves
        if npts > args.max_points:
            raise SystemExit(
                f"--window selects ~{npts} points (limit {args.max_points}); choose a smaller window or --nics"
            )
    for r in runs:
        st = r.meta.get("run_stats") or {}
        for nd in r.netdevs():
            if args.nics and nd not in args.nics:
                continue
            figs.append(build_nic_fig(r, nd, w0, w1, mode, bins))
            line = r.speed.get(nd, -1)
            thr = line * 1e6 * 0.8 if line and line > 0 else None
            for src, keys, label in (
                ("rdma", (RDMA_TX, RDMA_RX), ("rdma tx", "rdma rx")),
                ("ipc", (IPC_TX, IPC_RX), ("wire tx", "wire rx")),
            ):
                s = r.stream(nd, src)
                if s is None:
                    continue
                q = st.get(s.file, {})
                qual = f"{q.get('samples', '?')} / {q.get('missed_slots', '?')} / {q.get('dropped', '?')} / {q.get('errors', '?')}"
                for k, lab in zip(keys, label):
                    x = series_stats(
                        Rates(s, k), w0, w1, 8 / 1e9, thr / 1e9 if thr else None
                    )
                    rows.append(
                        [
                            r.host,
                            nd,
                            lab,
                            fmt(x["avg"]),
                            fmt(x["peak10"]),
                            fmt(x["p99"]),
                            pct(x["above"]),
                            pct(x["coverage"]),
                            f"{x['lowres_n']} / {x['lowres_s']:.2f}",
                            qual,
                        ]
                    )
    span = (w1 - w0) / 1e9
    title = (
        f"ainic-netmon report: {', '.join(r.host for r in runs)} - "
        f"{_dt.datetime.fromtimestamp(w0 / 1e9, _dt.timezone.utc):%Y-%m-%d %H:%M:%S.%f} UTC, "
        f"{span:.3f} s, {mode}"
    )
    notes.insert(
        0,
        "Rates in Gb/s from RDMA payload bytes unless noted. Peak and p99 are over 10 ms; "
        "they and '>80% line' use normal-resolution intervals only; 'coverage' is their share "
        "of the window. Dashed lines are low-resolution intervals (interval averages, e.g. firmware "
        "stalls); the shaded band in the overview is the min-max envelope per time bin, "
        "the solid line its average. All times UTC.",
    )
    size = render_html(runs, figs, rows, notes, args.output, title)
    print(
        f"wrote {args.output} ({size / 1e6:.1f} MB, {len(figs)} NIC panels, window {span:.3f} s, {mode})"
    )
    print_table(rows)


# --------------------------------------------------------------------------- summary

SUMMARY_SCHEMA = "netmon.summary/v1"
MIN_COVERAGE = 0.9  # below this, peak and p99 may have missed what happened
PAUSE = ["frames_rx_pripause", "frames_tx_pripause"]
PORT_ERRORS = ["frames_rx_bad_fcs", "frames_rx_stomped_crc", "frames_rx_dropped"]
SEQ_GAP = "resp_rx_outouf_seq"  # the driver's spelling
# "retransmissions" instead of "few_retransmissions". Judgment calls, not limits of the NIC.
RETX_RATIO = 1e-3
TIMEOUTS_PER_S = 1.0
EVENT_GAP_NS = 100 * 10**6  # closer retransmissions, on any NIC, are one event
MAX_EVENTS = 20


def finite(x, digits=3):
    return round(float(x), digits) if x is not None and np.isfinite(x) else None


def summarize_nic(run, netdev, w0, w1):
    line = run.speed.get(netdev, -1)
    line_gbps = line / 1e3 if line and line > 0 else None
    meta = next((n for n in run.meta.get("nics", []) if n["netdev"] == netdev), {})
    nic = {
        "netdev": netdev,
        "ibdev": meta.get("ibdev"),  # the name `mori check` uses
        "line_gbps": line_gbps,
        "flags": [],
    }
    for src, tx, rx, label in (
        ("rdma", RDMA_TX, RDMA_RX, "rdma_gbps"),
        ("ipc", IPC_TX, IPC_RX, "wire_gbps"),
    ):
        s = run.stream(netdev, src)
        if s is None:
            continue
        nic[label] = {}
        for name, d in ((tx, "tx"), (rx, "rx")):
            x = series_stats(
                Rates(s, name), w0, w1, 8 / 1e9, line_gbps * 0.8 if line_gbps else None
            )
            nic[label][d] = {
                "avg": finite(x["avg"]),
                "p99": finite(x["p99"]),
                "peak_10ms": finite(x["peak10"]),
                "above_80pct_line": finite(x["above"]),
                "coverage": finite(x["coverage"]),
            }
            if x["coverage"] < MIN_COVERAGE and "low_coverage" not in nic["flags"]:
                nic["flags"].append("low_coverage")
    if all(x["avg"] is None for x in nic.get("rdma_gbps", {}).values()):
        nic["flags"].insert(0, "no_data")  # its RDMA counters: unknown, not idle

    # Totals over the window; a counter the recording does not have is named instead.
    totals, missing = {}, []
    for src, wanted in (
        ("rdma", ["tx_rdma_ucast_pkts", *CONGESTION, "req_rx_pkt_seq_err", SEQ_GAP]),
        ("ethtool", PAUSE + PORT_ERRORS),
    ):
        s = run.stream(netdev, src)
        for name in wanted:
            if s is None or s.col(name) is None:
                missing.append(name)
                continue
            r = Rates(s, name)
            m = r.clip(w0, w1)
            totals[name] = int(r.dv[m].sum()) if m.any() else None
    nic["totals"], nic["not_recorded"] = totals, missing
    sent, retx = totals.get("tx_rdma_ucast_pkts"), totals.get("tx_rdma_retx_pkts")
    if sent and retx is not None:
        nic["retx_ratio"] = finite(retx / sent, 6)
    timeouts = totals.get("tx_rdma_ack_timeout") or 0
    if retx or timeouts:
        much = (sent and (retx or 0) / sent >= RETX_RATIO) or (
            timeouts / ((w1 - w0) / 1e9) >= TIMEOUTS_PER_S
        )
        nic["flags"].append("retransmissions" if much else "few_retransmissions")
    return nic


def loss_events(run, netdevs, w0, w1, origin, counter):
    """When `counter` rose, and on which NICs together; times from `origin`."""
    hits = []
    for nd in netdevs:
        s = run.stream(nd, "rdma")
        if s is None or s.col(counter) is None:
            continue
        r = Rates(s, counter)
        for i in np.flatnonzero(r.clip(w0, w1) & (r.dv > 0)):
            hits.append((r.w_start[i], r.w_end[i], nd, int(r.dv[i])))
    events = []
    for a, b, nd, n in sorted(hits):
        if not events or a - events[-1]["end"] > EVENT_GAP_NS:
            events.append({"start": a, "end": b, "count": {}})
        e = events[-1]
        e["end"] = max(e["end"], b)
        e["count"][nd] = e["count"].get(nd, 0) + n
    biggest = sorted(events, key=lambda e: -sum(e["count"].values()))[:MAX_EVENTS]
    out = [
        {
            "start": finite((e["start"] - origin) / 1e9),
            "end": finite((e["end"] - origin) / 1e9),
            "utc": _dt.datetime.fromtimestamp(
                e["start"] / 1e9, _dt.timezone.utc
            ).isoformat(timespec="milliseconds"),
            "count": e["count"],
        }
        for e in sorted(biggest, key=lambda e: e["start"])
    ]
    return out, len(events)


def bin_series(run, netdev, w0, w1, seconds):
    """What happened when: rates and counts per bin. None where nothing was sampled."""
    # whole bins, then the rest. Not arange(w0, w1, step): it can end on w1 or past it, and
    # with ns as floats a window of 45 bins is 45.00005 of them
    step = seconds * 1e9
    whole = max(1, int(np.ceil((w1 - w0) / step - 1e-3)))
    edges = np.append(w0 + step * np.arange(whole), w1)
    out = {"seconds": seconds}
    s = run.stream(netdev, "rdma")
    if s is None:
        return out
    for name, key in (
        (RDMA_TX, "tx_gbps"),
        (RDMA_RX, "rx_gbps"),
        *zip(CONGESTION, CONGESTION),
    ):
        if s.col(name) is None:
            continue
        r = Rates(s, name)
        m = r.clip(w0, w1)
        dv = np.histogram(r.w_end[m], edges, weights=r.dv[m])[0]
        dt = np.histogram(r.w_end[m], edges, weights=r.dt[m])[0]
        if key != name:
            dv = dv * 8 / np.maximum(dt, 1)
            out[key] = [finite(v, 1) if t else None for v, t in zip(dv, dt)]
        else:
            out[key] = [int(v) if t else None for v, t in zip(dv, dt)]
    return out


def cmd_summary(args):
    out = []
    for d in args.run_dirs:
        r = Run(d)
        # a host whose RDMA counters cannot be read must not hide the others
        origin, w1 = run_span(r, whole=True)
        w0 = origin
        if args.window:
            w0, w1 = parse_window(args.window, w0, w1)
        start = _dt.datetime.fromtimestamp(w0 / 1e9, _dt.timezone.utc)
        # also a NIC of which nothing could be recorded
        nics = dict.fromkeys(n["netdev"] for n in r.meta.get("nics", []))
        nics = [*nics, *(n for n in r.netdevs() if n not in nics)]
        nics = [n for n in nics if not args.nics or n in args.nics]
        rows = [summarize_nic(r, n, w0, w1) for n in nics]
        events, n_events = loss_events(r, nics, w0, w1, origin, "tx_rdma_retx_pkts")
        gaps, n_gaps = loss_events(r, nics, w0, w1, origin, SEQ_GAP)
        if args.bins:
            for row in rows:
                row["bins"] = bin_series(r, row["netdev"], w0, w1, args.bins)
        out.append(
            {
                "host": r.host,
                "dir": d,
                "status": r.status,
                "start_utc": start.isoformat(timespec="milliseconds"),
                "seconds": finite((w1 - w0) / 1e9),
                "not_recorded": r.meta.get("degraded", []),
                "retx_events": events,  # the largest, if there are more
                "retx_events_total": n_events,
                "seq_gap_events": gaps,  # receiver side: where packets were missing
                "seq_gap_events_total": n_gaps,
                "nics": rows,
            }
        )
    if args.json:
        print(
            json.dumps({"schema": SUMMARY_SCHEMA, "recordings": out}, allow_nan=False)
        )
        return
    for r in out:
        print(f"{r['host']}: {r['seconds']} s from {r['start_utc']} ({r['status']})")
        for key, what, unit in (
            ("retx_events", "retransmitted", "packets"),
            ("seq_gap_events", "received with packets missing", "gaps"),
        ):
            if r[key]:
                print(f"  {what}: {r[key + '_total']} events")
            for e in r[key]:
                on = ", ".join(e["count"])
                total = sum(e["count"].values())
                print(
                    f"    {e['start']:.2f}-{e['end']:.2f} s ({e['utc'][11:23]} UTC):"
                    f" {total} {unit} on {len(e['count'])} NIC(s): {on}"
                )
        for n in r["nics"]:
            rd = n.get("rdma_gbps")
            rate = (
                "  ".join(
                    f"{d} avg {v['avg']} p99 {v['p99']} peak {v['peak_10ms']} Gb/s"
                    for d, v in rd.items()
                )
                if rd
                else "no rdma stream"
            )
            name = f"{n['netdev']} ({n['ibdev']})" if n["ibdev"] else n["netdev"]
            print(f"  {name}: {rate}")
            seen = "  ".join(f"{k} {v}" for k, v in n["totals"].items())
            print(f"    totals: {seen}")
            if n["flags"]:
                print(f"    flags: {', '.join(n['flags'])}")
            if n["not_recorded"]:
                print(f"    not recorded: {', '.join(n['not_recorded'])}")
            for k, v in n.get("bins", {}).items():
                if k != "seconds" and any(v):
                    print(f"    {k} per {args.bins:g} s: {v}")


def fmt(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.1f}"


def pct(x):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def print_table(rows):
    hdr = [
        "host",
        "netdev",
        "series",
        "avg",
        "peak10ms",
        "p99",
        ">80%",
        "coverage",
        "lowres n/s",
        "samp/miss/drop/err",
    ]
    w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))


# --------------------------------------------------------------------------- csv


def cmd_csv(args):
    run = Run(args.run_dir)
    out = sys.stdout
    for s in run.streams:
        if args.nic and s.netdev != args.nic:
            continue
        if args.source and s.source != args.source:
            continue
        names = args.counters.split(",") if args.counters else s.names
        cols = [n for n in names if n in s.names]
        if not cols:
            continue
        t, wall, slow = s.times()
        out.write(f"# {run.host} {s.netdev}.{s.source}\n")
        if args.rate:
            rs = [Rates(s, c) for c in cols]
            out.write(
                "t_start_wall_ns,t_end_wall_ns,low_res,"
                + ",".join(c + "_per_s" for c in cols)
                + "\n"
            )
            for i in range(len(rs[0].rate)):
                if not rs[0].valid[i]:
                    continue
                vals = ",".join(
                    "" if not np.isfinite(r.rate[i]) else f"{r.rate[i]:.3f}" for r in rs
                )
                out.write(
                    f"{rs[0].w_start[i]:.0f},{rs[0].w_end[i]:.0f},{int(rs[0].lowres[i])},{vals}\n"
                )
        else:
            idx = [s.names.index(c) for c in cols]
            out.write("t_mono_ns,t_wall_ns,rtt_us,slow," + ",".join(cols) + "\n")
            for i in range(len(s.rec)):
                rec = s.rec[i]
                w = "" if not np.isfinite(wall[i]) else f"{wall[i]:.0f}"
                rtt = (int(rec[1]) - int(rec[0])) / 1e3
                out.write(
                    f"{t[i]:.0f},{w},{rtt:.1f},{int(slow[i])},"
                    + ",".join(str(int(rec[HEADER + j])) for j in idx)
                    + "\n"
                )


def main(argv=None):
    import signal

    signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # quiet exit when piped into head
    p = argparse.ArgumentParser(
        prog="ainic-netmon-report", description=__doc__.split("\n")[0]
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser(
        "report", help="HTML report for one or more recordings (one per node)"
    )
    r.add_argument("run_dirs", nargs="+")
    r.add_argument("-o", "--output", default="ainic-netmon-report.html")
    r.add_argument(
        "--window",
        help="START,END: seconds from the common start, or ISO UTC times; "
        "draws raw points instead of the overview envelope",
    )
    r.add_argument("--nics", type=lambda s: s.split(","), help="only these netdevs")
    r.add_argument("--bins", type=int, default=2000, help="overview bins per series")
    r.add_argument(
        "--max-mb", type=float, default=50.0, help="overview HTML size budget"
    )
    r.add_argument(
        "--max-points", type=int, default=2_000_000, help="detail window point limit"
    )
    m = sub.add_parser(
        "summary", help="per-NIC rates, congestion and retransmission totals"
    )
    m.add_argument("run_dirs", nargs="+")
    m.add_argument("--json", action="store_true", help=f"print {SUMMARY_SCHEMA} JSON")
    m.add_argument(
        "--bins", type=float, metavar="SEC", help="also a time series, SEC per point"
    )
    m.add_argument("--window", help="START,END: seconds from each recording's start")
    m.add_argument("--nics", type=lambda s: s.split(","), help="only these netdevs")
    c = sub.add_parser("csv", help="raw values or rates as CSV")
    c.add_argument("run_dir")
    c.add_argument("--nic")
    c.add_argument("--source")
    c.add_argument("--counters", help="comma-separated counter names (default: all)")
    c.add_argument(
        "--rate",
        action="store_true",
        help="per-second rates between consecutive samples",
    )
    args = p.parse_args(argv)
    if args.cmd == "report":
        cmd_report(args)
    elif args.cmd == "summary":
        cmd_summary(args)
    else:
        cmd_csv(args)


if __name__ == "__main__":
    main()
