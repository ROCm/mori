// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "summary.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>

#include "rates.h"
#include "recording.h"

namespace xgmi {
namespace {

constexpr double kBin = 0.01;         // seconds; p99 and peak are over 10 ms, as in ainic-netmon
constexpr double kMinCoverage = 0.9;  // below this, p99 and peak may have missed what happened
constexpr double kBusy = 0.8;

// What was sent over one link, or the sum of several.
struct Series {
  double avg = 0;            // bytes/s, NaN without data
  double coverage = 1;       // share of the window sampled finely enough
  double capacity = 0;       // bytes/s, of all the links
  int no_data = 0;           // links without one valid interval: not in the other numbers
  std::vector<double> bins;  // bytes/s per kBin, NaN where nothing is known

  // A bin that one link lacks stays unknown in the sum: without that link it would look like a
  // dip. A link without any data is left out instead, or it would hide all the others.
  void Add(const Series& o) {
    capacity += o.capacity;
    no_data += o.no_data;
    if (bins.empty() || std::isnan(avg)) {  // the first one, or the first one with data
      avg = o.avg;
      coverage = o.coverage;
      bins = o.bins;
    } else if (!std::isnan(o.avg)) {
      avg += o.avg;
      coverage = std::min(coverage, o.coverage);
      for (size_t i = 0; i < bins.size(); ++i) bins[i] += o.bins[i];
    }
  }
};

struct GpuSummary {
  const GpuFile* file = nullptr;
  std::map<int, Series> link;  // peer GPU -> sent to it
  Series sent, received;
  bool received_known = true;  // false if a peer was not recorded
  uint64_t dropped = 0;        // link intervals without a valid value
  double max_interval = 0;
};

GpuSummary Measure(const GpuFile& f, uint64_t origin_ns, double from, double to) {
  GpuSummary g;
  g.file = &f;
  const FileHeader& h = f.header;
  const size_t n = static_cast<size_t>(std::ceil((to - from) / kBin - 1e-6));
  // An interval longer than this hides the peaks in it.
  const double fine = std::max(kBin, 1.5e-9 * static_cast<double>(h.period_ns));
  struct Acc {
    double bytes = 0, seconds = 0, fine_seconds = 0;
    std::vector<double> bin_bytes, bin_seconds;
  };
  std::vector<Acc> acc(kNumLinks);
  for (Acc& a : acc) {
    a.bin_bytes.assign(n, 0);
    a.bin_seconds.assign(n, 0);
  }
  Intervals calc(h.peer, h.link_max);
  Interval iv;
  for (const Record& r : f.records) {
    if (!calc.Next(r.s, &iv)) continue;
    const double end =
        static_cast<double>(static_cast<int64_t>(r.real_ns - origin_ns)) * 1e-9 - from;
    const double a = std::max(0.0, end - iv.dt), b = std::min(to - from, end);
    if (b <= a) continue;
    g.max_interval = std::max(g.max_interval, iv.dt);
    for (int p = 0; p < kNumLinks; ++p) {
      if (h.peer[p] < 0) continue;
      if (!iv.ok[p][1]) {
        ++g.dropped;
        continue;
      }
      const double rate = static_cast<double>(iv.bytes[p][1]) / iv.dt;
      acc[p].bytes += rate * (b - a);
      acc[p].seconds += b - a;
      if (iv.dt <= fine) acc[p].fine_seconds += b - a;
      for (size_t i = static_cast<size_t>(a / kBin); i < n && i * kBin < b; ++i) {
        const double part = std::min(b, (i + 1) * kBin) - std::max(a, i * kBin);
        if (part <= 0) continue;
        acc[p].bin_bytes[i] += rate * part;
        acc[p].bin_seconds[i] += part;
      }
    }
  }
  for (int p = 0; p < kNumLinks; ++p) {
    if (h.peer[p] < 0) continue;
    const Acc& a = acc[p];
    Series s;
    s.avg = a.seconds > 0 ? a.bytes / a.seconds : NAN;
    s.no_data = a.seconds > 0 ? 0 : 1;
    s.coverage = std::min(1.0, a.fine_seconds / (to - from));
    s.capacity = h.link_max;
    s.bins.resize(n);
    for (size_t i = 0; i < n; ++i)
      s.bins[i] = a.bin_seconds[i] >= kBin / 2 ? a.bin_bytes[i] / a.bin_seconds[i] : NAN;
    g.link[h.peer[p]].Add(s);  // several links to one peer count as one
    g.sent.Add(s);
  }
  return g;
}

struct Stats {
  double p99 = NAN, peak = NAN, busy = NAN;
};

Stats Describe(const Series& s) {
  std::vector<double> v;
  for (double x : s.bins)
    if (!std::isnan(x)) v.push_back(x);
  Stats st;
  if (v.empty()) return st;
  std::sort(v.begin(), v.end());
  st.p99 = v[static_cast<size_t>(std::ceil(0.99 * v.size())) - 1];
  st.peak = v.back();
  if (s.capacity > 0)
    st.busy =
        static_cast<double>(v.end() - std::upper_bound(v.begin(), v.end(), kBusy * s.capacity)) /
        v.size();
  return st;
}

std::string Num(double v, int digits = 3) {
  if (!std::isfinite(v)) return "null";
  char b[40];
  std::snprintf(b, sizeof(b), "%.*f", digits, v);
  return b;
}

std::string StatsJson(const Series& s) {
  const Stats st = Describe(s);
  return "{\"avg\": " + Num(s.avg / 1e9) + ", \"p99\": " + Num(st.p99 / 1e9) +
         ", \"peak_10ms\": " + Num(st.peak / 1e9) + ", \"above_80pct_capacity\": " + Num(st.busy) +
         ", \"coverage\": " + Num(s.coverage) + "}";
}

std::string BinsJson(const Series& s, double width) {
  std::string out = "[";
  const size_t step = std::max<size_t>(1, static_cast<size_t>(std::lround(width / kBin)));
  for (size_t i = 0; i < s.bins.size(); i += step) {
    double sum = 0;
    size_t n = 0;
    for (size_t k = i; k < std::min(i + step, s.bins.size()); ++k)
      if (!std::isnan(s.bins[k])) sum += s.bins[k], ++n;
    out += (i ? ", " : "") + Num(n ? sum / n / 1e9 : NAN);
  }
  return out + "]";
}

std::string UtcMs(uint64_t real_ns) {
  const time_t t = static_cast<time_t>(real_ns / 1000000000);
  tm u;
  gmtime_r(&t, &u);
  char b[32], out[48];
  std::strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%S", &u);
  std::snprintf(out, sizeof(out), "%s.%03d+00:00", b, static_cast<int>(real_ns / 1000000 % 1000));
  return out;
}

// The recorder's own word for how it ended; "running" also means that it died.
std::string Status(const std::string& dir) {
  std::ifstream f(dir + "/xgmi_meta.json");
  std::stringstream text;
  text << f.rdbuf();
  const std::string s = text.str(), key = "\"status\": \"";
  const size_t a = s.find(key);
  if (a == std::string::npos) return "unknown";
  const size_t b = a + key.size();
  return s.substr(b, s.find('"', b) - b);
}

std::vector<std::string> Flags(const GpuSummary& g) {
  std::vector<std::string> f;
  if (std::isnan(g.sent.avg)) return {"no_data"};
  if (std::min(g.sent.coverage, g.received.coverage) < kMinCoverage) f.push_back("low_coverage");
  if (g.dropped) f.push_back("invalid_intervals");
  if (g.sent.no_data || g.received.no_data) f.push_back("link_without_data");
  if (!g.received_known) f.push_back("peer_not_recorded");
  return f;
}

std::string GpuJson(const GpuSummary& g, double bins_s) {
  const FileHeader& h = g.file->header;
  std::string flags, links;
  for (const std::string& f : Flags(g)) flags += (flags.empty() ? "" : ", ") + JsonString(f);
  for (const auto& l : g.link)
    links += std::string(links.empty() ? "" : ",") +
             "\n        {\"peer\": " + std::to_string(l.first) +
             ", \"sent_gbytes_per_s\": " + StatsJson(l.second) + "}";
  std::string j = "      {\"gpu\": " + std::to_string(h.gpu_idx) +
                  ", \"card\": " + JsonString(h.card) + ", \"pci\": " + JsonString(h.pci) +
                  ", \"capacity_gbytes_per_s\": " + Num(g.sent.capacity / 1e9) + ", \"flags\": [" +
                  flags + "],\n       \"sent_gbytes_per_s\": " + StatsJson(g.sent) +
                  ",\n       \"received_gbytes_per_s\": " +
                  (g.received_known ? StatsJson(g.received) : "null") +
                  ",\n       \"max_interval_ms\": " + Num(g.max_interval * 1e3) +
                  ", \"invalid_intervals\": " + std::to_string(g.dropped) +
                  ",\n       \"links\": [" + links + "]";
  if (bins_s > 0)
    j += ",\n       \"bins\": {\"seconds\": " + Num(bins_s) +
         ", \"sent\": " + BinsJson(g.sent, bins_s) +
         ", \"received\": " + (g.received_known ? BinsJson(g.received, bins_s) : "null") + "}";
  return j + "}";
}

std::string GpuText(const GpuSummary& g) {
  char b[256];
  const Stats s = Describe(g.sent), r = Describe(g.received);
  std::snprintf(b, sizeof(b), "  %3d %8.2f %8.2f %8.2f  %8.2f %8.2f %8.2f  %6.1f%%  ",
                g.file->header.gpu_idx, g.sent.avg / 1e9, s.p99 / 1e9, s.peak / 1e9,
                g.received_known ? g.received.avg / 1e9 : NAN, g.received_known ? r.p99 / 1e9 : NAN,
                g.received_known ? r.peak / 1e9 : NAN, 100 * g.sent.coverage);
  std::string out = b;
  const std::pair<const int, Series>* top = nullptr;
  for (const auto& l : g.link)
    if (l.second.avg > 0 && (!top || l.second.avg > top->second.avg)) top = &l;
  if (top) {
    std::snprintf(b, sizeof(b), "GPU%d %.2f", top->first, top->second.avg / 1e9);
    out += b;
  }
  for (const std::string& f : Flags(g)) out += "  " + f;
  return out + "\n";
}

}  // namespace

bool Summarize(const SummaryOptions& opt, std::string* out, std::string* err) {
  std::string json, text;
  for (const std::string& dir : opt.dirs) {
    HostRecording rec;
    if (!LoadDir(dir, &rec, err)) return false;
    uint64_t first = UINT64_MAX, last = 0;
    for (const GpuFile& f : rec.gpus) {
      if (f.records.empty()) continue;
      first = std::min(first, f.records.front().real_ns);
      last = std::max(last, f.records.back().real_ns);
    }
    const double seconds = last > first ? static_cast<double>(last - first) * 1e-9 : 0;
    if (!(seconds >= kBin)) {
      *err = dir + ": the recording has no data";
      return false;
    }
    const double to = opt.to_s < 0 ? seconds : std::min(opt.to_s, seconds);
    if (opt.from_s < 0 || to - opt.from_s < kBin) {
      *err = dir + ": the window must be at least 10 ms within 0 .. " + Num(seconds) + " s";
      return false;
    }
    std::map<int, GpuSummary> gpus;
    for (const GpuFile& f : rec.gpus) gpus[f.header.gpu_idx] = Measure(f, first, opt.from_s, to);
    // Received is what the peers sent: a GPU's own read counter can be 30 % off (README).
    for (auto& g : gpus) {
      for (const auto& l : g.second.link) {
        const auto peer = gpus.find(l.first);
        if (peer == gpus.end() || !peer->second.link.count(g.first))
          g.second.received_known = false;
        else
          g.second.received.Add(peer->second.link.at(g.first));
      }
    }

    const std::string status = Status(dir), start = UtcMs(first);
    json += std::string(json.empty() ? "" : ",") + "\n    {\"host\": " + JsonString(rec.host) +
            ", \"dir\": " + JsonString(dir) +
            ",\n     \"experiment\": " + JsonString(rec.gpus[0].header.experiment) +
            ", \"status\": " + JsonString(status) + ",\n     \"start_utc\": " + JsonString(start) +
            ", \"seconds\": " + Num(seconds) + ", \"window\": [" + Num(opt.from_s) + ", " +
            Num(to) + "],\n     \"gpus\": [\n";
    text += rec.host + ": " + Num(seconds) + " s from " + start + " (" + status + ")";
    if (opt.from_s > 0 || to < seconds)
      text += ", window " + Num(opt.from_s) + "-" + Num(to) + " s";
    text +=
        "\n  GB/s of link bytes. received = what the peers sent; p99 and peak over 10 ms\n"
        "  gpu     sent      p99     peak  received      p99     peak  coverage  most sent to\n";
    bool comma = false;
    for (const auto& g : gpus) {
      json += (comma ? ",\n" : "") + GpuJson(g.second, opt.bins_s);
      text += GpuText(g.second);
      comma = true;
    }
    json += "\n    ]}";
  }
  *out = opt.json ? "{\"schema\": \"xgmi.summary/v1\",\n  \"recordings\": [" + json + "\n  ]}\n"
                  : text;
  return true;
}

}  // namespace xgmi
