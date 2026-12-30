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
// Interval rules, shared by the live push, the importer and the summary so they agree.
//
// For consecutive snapshots of one GPU:
//   dt = delta firmware_timestamp * 10 ns   (no point if dt <= 0)
//   per link and direction: bytes = delta counter * 1024
//     - a decrease (driver reload) gives no point for that link and direction
//     - a rate above 2x the link max is not physical: no point (counted as implausible)
// Point time = real_ns of the read that first saw the snapshot, in ms.
//
// Series, labels experiment, host, gpu, and peer, dir per link (dir = wr: sent by this GPU on the
// link, rd: received):
//   xgmi_bytes, xgmi_rate_bytes_per_second  per link and direction
//   xgmi_pcie_inst                          per GPU, if gpu_metrics has it: raw pcie_bandwidth_inst
//   at the
//                                           end of each interval (PCIe traffic of both directions)
//   xgmi_interval_seconds                   per GPU; extra labels links (connected links) and
//                                           link_max_bytes_per_second (one link, one direction)
// Output is VictoriaMetrics' /api/v1/import format, one JSON line per series (as ainic-netmon):
//   {"metric":{"__name__":...,labels},"values":[...],"timestamps":[...]}
// so the labels are sent once per series and flush, not once per point.
#pragma once

#include <cstdint>
#include <string>

#include "recording.h"

namespace xgmi {

struct RateStats {
  uint64_t intervals = 0;
  uint64_t points = 0;       // points added
  uint64_t stale = 0;        // firmware_timestamp did not advance
  uint64_t decreases = 0;    // link-direction intervals dropped: counter went down
  uint64_t implausible = 0;  // link-direction intervals dropped: rate > 2x link max
};

// One interval between two snapshots, index [port][0 = rd, 1 = wr].
struct Interval {
  double dt = 0;               // seconds
  bool ok[kNumLinks][2] = {};  // false: no valid value for this link and direction
  uint64_t bytes[kNumLinks][2] = {};
};

class Intervals {
 public:
  Intervals(const int peer[kNumLinks], double link_max);
  // The interval that `s` ends; false if there is none (first snapshot, stale timestamp).
  bool Next(const Snapshot& s, Interval* out);
  RateStats stats;

 private:
  bool connected_[kNumLinks] = {};
  double link_max_;
  bool have_prev_ = false;
  Snapshot prev_;
};

// A JSON string literal, with quotes.
std::string JsonString(const std::string& s);
// PromQL label value escaping (\, ", newline), for selectors.
std::string EscapeLabel(const std::string& v);

class RateCalc {
 public:
  RateCalc(const std::string& experiment, const std::string& host, int gpu,
           const int peer[kNumLinks], double link_max, bool has_pcie);
  // Adds the points of the interval ending at `r` (none for the first record).
  void Add(const Record& r);
  // Points added since the last Flush.
  uint64_t pending() const { return pending_; }
  // Appends one JSON line per series that has pending points, and clears them.
  void Flush(std::string* out);
  const RateStats& stats() const { return intervals_.stats; }

 private:
  struct Series {
    std::string head;  // {"metric":{...},"values":[
    std::string values, timestamps;
  };
  void Point(Series* s, const char* value, const char* ts);

  Series interval_;
  Series pcie_;
  bool has_pcie_;
  Series link_[kNumLinks][2][2];  // [port][0 = rd, 1 = wr][0 = bytes, 1 = rate]
  Intervals intervals_;
  uint64_t pending_ = 0;
};

}  // namespace xgmi
