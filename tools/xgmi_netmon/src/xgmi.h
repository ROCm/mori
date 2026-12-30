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
// MI355X-class GPUs: the scale-up links are XGMI. This is their part of xgmi-netmon: gpu_metrics
// (where the counters are), GPU discovery, the recording file, the interval points and
// `xgmi-netmon record`. ualoe.h has the same five sections for the GPUs with UALoE links.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "netmon.h"

namespace mori::xgmi_netmon {

// ---------------------------------------------------------------------------------------------
// Parsing of /sys/class/drm/cardN/device/gpu_metrics: the XGMI counters and the PMFW timestamp.
//
// v1.8 (amdgpu 6.16.6): fixed struct gpu_metrics_v1_8.
// v1.9 (amdgpu 6.16.13): header, int attr_count, then packed [u64 encoding, values] per field,
// encoding = unit << 24 | type << 20 | id << 10 | count.

constexpr int kXgmiNumLinks = 8;

// The units of gpu_metrics: firmware_timestamp counts 10 ns, the xgmi_*_data_acc counters KB.
constexpr double kXgmiFirmwareTickSeconds = 1e-8;
constexpr double kXgmiFirmwareTickMs = 1e-5;
constexpr uint64_t kBytesPerKb = 1024;

// Byte offsets of the fields xgmi-netmon uses.
struct XgmiLayout {
  size_t read_data_acc = 0;       // xgmi_read_data_acc[8], u64, KB
  size_t write_data_acc = 0;      // xgmi_write_data_acc[8], u64, KB
  size_t firmware_timestamp = 0;  // u64, 10 ns
  size_t link_width = 0;          // xgmi_link_width, u16, lanes
  size_t link_speed = 0;          // xgmi_link_speed, u16, Gbps
  // u64, PCIe traffic of both directions; 0: not in this layout
  size_t pcie_bandwidth_inst = 0;
};

// Fills *out; on failure returns false and sets *error.
bool ParseXgmiLayout(const uint8_t* raw, size_t raw_size, XgmiLayout* out, std::string* error);

struct XgmiSnapshot {
  uint64_t firmware_timestamp = 0;        // 10 ns
  uint64_t read_kb[kXgmiNumLinks] = {};   // xgmi_read_data_acc: received on each link
  uint64_t write_kb[kXgmiNumLinks] = {};  // xgmi_write_data_acc: sent on each link
  uint64_t pcie_bandwidth_inst = 0;       // raw; 0 if the layout has none
};

// `raw` must hold at least XgmiRequiredBytes(layout) bytes.
void ParseXgmiSnapshot(const uint8_t* raw, const XgmiLayout& layout, XgmiSnapshot* out);
size_t XgmiRequiredBytes(const XgmiLayout& layout);
uint64_t ParseXgmiFirmwareTimestamp(const uint8_t* raw, const XgmiLayout& layout);
// Bytes per second per direction: width * Gbps / 8.
double ParseXgmiLinkMaxBytesPerSecond(const uint8_t* raw, const XgmiLayout& layout);

// ---------------------------------------------------------------------------------------------
// GPU discovery: cards with XGMI under /sys/class/drm, their gpu_metrics layout and peers.

struct XgmiGpu {
  int index = 0;             // position in card order (card0, card8, ... -> 0, 1, ...)
  std::string card;          // "card8"
  std::string pci;           // "0000:15:00.0"
  std::string metrics_path;  // .../device/gpu_metrics
  XgmiLayout layout;         // where its fields are
  double link_max = 0;       // bytes/s per direction
  bool has_pcie = false;     // gpu_metrics has pcie_bandwidth_inst
  int peer[kXgmiNumLinks];   // XGMI port -> peer GPU index, -1 if the port is not connected
};

struct XgmiPortLine {
  int src_node;
  int src_port;
  int dst_node;
};

// Parses xgmi_port_num lines like "01:05 ->  02:05". Returns false on a malformed line.
bool ParseXgmiPortNum(const std::string& text, std::vector<XgmiPortLine>* out, std::string* error);

// Lists GPUs below `drm_root` (normally /sys/class/drm). Returns false and sets *error on failure;
// an empty list with true means no GPU has XGMI.
bool DiscoverXgmiGpus(const std::string& drm_root, std::vector<XgmiGpu>* gpus, std::string* error);

// ---------------------------------------------------------------------------------------------
// On-disk recording: one file per GPU, a 512-byte header followed by fixed-size records.
//
//   DIR/xgmi.lock         written when a recording starts (pid, host, start time); it stays
//   DIR/xgmi_meta.json    status, host, experiment, GPUs, statistics (for people; tools use the
//                         headers)
//   DIR/xgmi_gpu<N>.bin   XgmiFileHeader, then XgmiRecord... (little-endian)
//
// A record is written only when firmware_timestamp changed, i.e. once per PMFW snapshot that was
// read. A recording killed mid-write may end with a partial record; ReadXgmiRecording drops it.

struct XgmiRecord {
  uint64_t t0_mono_ns;   // CLOCK_MONOTONIC just before the read
  uint64_t t1_mono_ns;   // CLOCK_MONOTONIC just after the read
  uint64_t real_ns;      // CLOCK_REALTIME read just before t0
  uint64_t real_err_ns;  // time taken to read CLOCK_REALTIME (wall-clock error bound)
  XgmiSnapshot snapshot;
};
static_assert(sizeof(XgmiRecord) == 22 * 8, "XgmiRecord must be 22 packed u64");
// Format version 1 had 21 words (no pcie_bandwidth_inst); ReadXgmiRecording still reads it, with
// pcie_bandwidth_inst 0.
constexpr uint32_t kXgmiRecordBytesV1 = 21 * 8;

constexpr char kXgmiMagic[8] = {'X', 'G', 'M', 'I', 'N', 'M', '0', '1'};
constexpr uint32_t kXgmiFormatVersion = 2;
// XgmiFileHeader::flags: the GPU's gpu_metrics has pcie_bandwidth_inst.
constexpr uint32_t kXgmiFlagPcie = 1;

struct XgmiFileHeader {
  char magic[8];
  uint32_t version;
  uint32_t record_bytes;
  int32_t gpu_index;
  int32_t peer[kXgmiNumLinks];  // port -> peer GPU index, -1 if not connected
  uint32_t flags;
  double link_max;  // bytes/s per direction
  uint64_t period_ns;
  char card[16];
  char pci[32];
  char host[64];
  char experiment[128];
  uint8_t reserved[200];
};
static_assert(sizeof(XgmiFileHeader) == 512, "XgmiFileHeader must be 512 bytes");

constexpr size_t kMaxHostLength = sizeof(XgmiFileHeader::host) - 1;
constexpr size_t kMaxExperimentLength = sizeof(XgmiFileHeader::experiment) - 1;

XgmiFileHeader MakeXgmiHeader(const XgmiGpu& gpu, const std::string& host,
                              const std::string& experiment, uint64_t period_ns);

// Reads a whole xgmi_gpu<N>.bin. *partial_bytes is the size of a trailing partial record (dropped).
bool ReadXgmiRecording(const std::string& path, XgmiFileHeader* header,
                       std::vector<XgmiRecord>* records, size_t* partial_bytes, std::string* error);

// ---------------------------------------------------------------------------------------------
// Interval rules, shared by the live push and the importer so both write the same points.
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
//   xgmi_pcie_inst                          per GPU, if gpu_metrics has it: the raw
//                                           pcie_bandwidth_inst at the end of each interval (PCIe
//                                           traffic of both directions)
//   xgmi_interval_seconds                   per GPU; extra labels links (connected links) and
//                                           link_max_bytes_per_second (one link, one direction)
// Output is VictoriaMetrics' /api/v1/import format, one JSON line per series (as ainic-netmon):
//   {"metric":{"__name__":...,labels},"values":[...],"timestamps":[...]}
// so the labels are sent once per series and flush, not once per point.

class XgmiRateCalc {
 public:
  XgmiRateCalc(const std::string& experiment, const std::string& host, int gpu_index,
               const int peer[kXgmiNumLinks], double link_max, bool has_pcie);
  // Adds the points of the interval ending at `record` (none for the first record).
  void Add(const XgmiRecord& record);
  // Points added since the last Flush.
  uint64_t pending() const { return pending_; }
  // Appends one JSON line per series that has pending points, and clears them.
  void Flush(std::string* out);
  const RateStats& stats() const { return stats_; }

 private:
  struct Series {
    std::string head;  // {"metric":{...},"values":[
    std::string values;
    std::string timestamps;
  };
  // The two series of a byte counter: its bytes in each interval and its rate.
  struct BytesAndRate {
    Series bytes;
    Series rate;
  };
  // One XGMI link: what this GPU received on it (dir = rd) and what it sent (dir = wr).
  struct LinkSeries {
    BytesAndRate received;
    BytesAndRate sent;
  };
  void AddPoint(Series* series, const char* value, const char* timestamp);

  Series interval_series_;
  Series pcie_series_;
  bool has_pcie_;
  LinkSeries link_series_[kXgmiNumLinks];  // by XGMI port
  bool connected_[kXgmiNumLinks] = {};
  double link_max_;
  bool have_previous_ = false;
  XgmiSnapshot previous_;
  uint64_t pending_ = 0;
  RateStats stats_;
};

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon record` on XGMI GPUs (MI355X class): one sampler thread per GPU, a writer thread,
// an optional push thread.
//
// Sampler: wakes on the wall-clock grid (multiples of the period in CLOCK_REALTIME, like
// ainic-netmon) with clock_nanosleep(TIMER_ABSTIME), preads gpu_metrics and, when
// firmware_timestamp changed, offers the record to the writer ring and the push ring. It never
// blocks and never allocates: a full ring drops the record and counts it.
// Writer: drains the rings into DIR/xgmi_gpu<N>.bin every 100 ms.
// Push: every 1 s turns new records into interval points (XgmiRateCalc) and POSTs them; a failed
// POST drops its points (counted) and is never resent.

int RunXgmiRecord(const RecordOptions& options, const std::vector<XgmiGpu>& gpus);

}  // namespace mori::xgmi_netmon
