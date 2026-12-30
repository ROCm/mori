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
#include "xgmi.h"

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mori::xgmi_netmon {

// ---------------------------------------------------------------------------------------------
// gpu_metrics

namespace {

// Every gpu_metrics starts with struct metrics_table_header: u16 structure_size,
// u8 format_revision, u8 content_revision.
constexpr size_t kTableHeaderBytes = 4;
constexpr size_t kFormatRevisionOffset = 2;
constexpr size_t kContentRevisionOffset = 3;

// v1.8, struct gpu_metrics_v1_8, is fixed: the byte offsets of its fields.
XgmiLayout XgmiLayoutV18() {
  XgmiLayout layout;
  layout.link_width = 72;           // xgmi_link_width
  layout.link_speed = 74;           // xgmi_link_speed
  layout.pcie_bandwidth_inst = 96;  // pcie_bandwidth_inst
  layout.read_data_acc = 136;       // xgmi_read_data_acc
  layout.write_data_acc = 200;      // xgmi_write_data_acc
  layout.firmware_timestamp = 288;  // firmware_timestamp
  return layout;
}

// v1.9, struct gpu_metrics_v1_9, describes itself: after the table header an int attr_count,
// then per attribute a u64 encoding followed by its values.
constexpr size_t kAttributeCountOffset = 4;
constexpr size_t kAttributesOffset = 8;
constexpr size_t kAttributeEncodingBytes = sizeof(uint64_t);
// encoding = unit << 24 | type << 20 | id << 10 | number of values (AMDGPU_METRICS_ATTR_*).
constexpr unsigned kAttributeTypeShift = 20;
constexpr unsigned kAttributeTypeMask = 0xf;
constexpr unsigned kAttributeIdShift = 10;
constexpr unsigned kAttributeIdMask = 0x3ff;
constexpr unsigned kAttributeCountMask = 0x3ff;
// The attribute ids (enum amdgpu_metrics_attr_id) and types (enum amdgpu_metrics_attr_type)
// of the fields xgmi-netmon reads.
constexpr unsigned kAttributeIdXgmiLinkWidth = 18;
constexpr unsigned kAttributeIdXgmiLinkSpeed = 19;
constexpr unsigned kAttributeIdPcieBandwidthInst = 23;
constexpr unsigned kAttributeIdXgmiReadDataAcc = 29;
constexpr unsigned kAttributeIdXgmiWriteDataAcc = 30;
constexpr unsigned kAttributeIdFirmwareTimestamp = 32;
constexpr unsigned kAttributeTypeU16 = 2;
constexpr unsigned kAttributeTypeU64 = 6;
constexpr size_t kAttributeTypeBytes[] = {1, 1, 2, 2, 4, 4, 8, 8};  // bytes of one value, by type

bool ParseXgmiLayoutV19(const uint8_t* raw, size_t raw_size, XgmiLayout* out, std::string* error) {
  if (raw_size < kAttributesOffset) {
    *error = "gpu_metrics v1.9: shorter than its header";
    return false;
  }
  const int count = Load<int32_t>(raw + kAttributeCountOffset);
  // The attributes to find.
  struct WantedField {
    unsigned id;
    unsigned type;
    unsigned count;        // number of values
    size_t* layout_field;  // where the offset of the values goes
    const char* name;
    bool optional;  // the layout may do without it
    bool found;
  };
  // clang-format off
  WantedField wanted_fields[] = {
      {kAttributeIdXgmiReadDataAcc, kAttributeTypeU64, kXgmiNumLinks, &out->read_data_acc,
       "xgmi_read_data_acc", false, false},
      {kAttributeIdXgmiWriteDataAcc, kAttributeTypeU64, kXgmiNumLinks, &out->write_data_acc,
       "xgmi_write_data_acc", false, false},
      {kAttributeIdFirmwareTimestamp, kAttributeTypeU64, 1, &out->firmware_timestamp,
       "firmware_timestamp", false, false},
      {kAttributeIdXgmiLinkWidth, kAttributeTypeU16, 1, &out->link_width,
       "xgmi_link_width", false, false},
      {kAttributeIdXgmiLinkSpeed, kAttributeTypeU16, 1, &out->link_speed,
       "xgmi_link_speed", false, false},
      {kAttributeIdPcieBandwidthInst, kAttributeTypeU64, 1, &out->pcie_bandwidth_inst,
       "pcie_bandwidth_inst", true, false},
  };
  // clang-format on
  size_t offset = kAttributesOffset;
  for (int i = 0; i < count; ++i) {
    if (offset + kAttributeEncodingBytes > raw_size) {
      *error = "gpu_metrics v1.9: attribute " + std::to_string(i) + " runs past the end";
      return false;
    }
    const uint64_t encoding = Load<uint64_t>(raw + offset);
    const unsigned type = (encoding >> kAttributeTypeShift) & kAttributeTypeMask;
    const unsigned id = (encoding >> kAttributeIdShift) & kAttributeIdMask;
    const unsigned num_values = encoding & kAttributeCountMask;
    offset += kAttributeEncodingBytes;
    if (type >= std::size(kAttributeTypeBytes)) {
      *error = "gpu_metrics v1.9: unknown attribute type " + std::to_string(type);
      return false;
    }
    const size_t values_bytes = kAttributeTypeBytes[type] * num_values;
    if (offset + values_bytes > raw_size) {
      *error = "gpu_metrics v1.9: attribute " + std::to_string(id) + " runs past the end";
      return false;
    }
    for (WantedField& field : wanted_fields) {
      if (field.id != id) continue;
      if (field.type != type || field.count != num_values) {
        *error = std::string("gpu_metrics v1.9: ") + field.name + " has type " +
                 std::to_string(type) + " x" + std::to_string(num_values) + ", expected type " +
                 std::to_string(field.type) + " x" + std::to_string(field.count);
        return false;
      }
      *field.layout_field = offset;
      field.found = true;
    }
    offset += values_bytes;
  }
  for (const WantedField& field : wanted_fields) {
    if (!field.found && !field.optional) {
      *error = std::string("gpu_metrics v1.9: no ") + field.name;
      return false;
    }
  }
  return true;
}

}  // namespace

bool ParseXgmiLayout(const uint8_t* raw, size_t raw_size, XgmiLayout* out, std::string* error) {
  if (raw_size < kTableHeaderBytes) {
    *error = "gpu_metrics: shorter than its header";
    return false;
  }
  const unsigned format_revision = raw[kFormatRevisionOffset];
  const unsigned content_revision = raw[kContentRevisionOffset];
  XgmiLayout layout;
  if (format_revision == 1 && content_revision == 8) {
    layout = XgmiLayoutV18();
  } else if (format_revision == 1 && content_revision == 9) {
    if (!ParseXgmiLayoutV19(raw, raw_size, &layout, error)) return false;
  } else {
    *error = "gpu_metrics v" + std::to_string(format_revision) + "." +
             std::to_string(content_revision) + " is not supported (known: v1.8, v1.9)";
    return false;
  }
  if (XgmiRequiredBytes(layout) > raw_size) {
    *error = "gpu_metrics: " + std::to_string(raw_size) + " bytes, the fields need " +
             std::to_string(XgmiRequiredBytes(layout));
    return false;
  }
  *out = layout;
  return true;
}

size_t XgmiRequiredBytes(const XgmiLayout& layout) {
  return std::max({layout.read_data_acc + sizeof(uint64_t) * kXgmiNumLinks,
                   layout.write_data_acc + sizeof(uint64_t) * kXgmiNumLinks,
                   layout.firmware_timestamp + sizeof(uint64_t),
                   layout.link_width + sizeof(uint16_t), layout.link_speed + sizeof(uint16_t),
                   layout.pcie_bandwidth_inst ? layout.pcie_bandwidth_inst + sizeof(uint64_t) : 0});
}

uint64_t ParseXgmiFirmwareTimestamp(const uint8_t* raw, const XgmiLayout& layout) {
  return Load<uint64_t>(raw + layout.firmware_timestamp);
}

void ParseXgmiSnapshot(const uint8_t* raw, const XgmiLayout& layout, XgmiSnapshot* out) {
  out->firmware_timestamp = Load<uint64_t>(raw + layout.firmware_timestamp);
  for (int i = 0; i < kXgmiNumLinks; ++i) {
    out->read_kb[i] = Load<uint64_t>(raw + layout.read_data_acc + sizeof(uint64_t) * i);
    out->write_kb[i] = Load<uint64_t>(raw + layout.write_data_acc + sizeof(uint64_t) * i);
  }
  out->pcie_bandwidth_inst =
      layout.pcie_bandwidth_inst ? Load<uint64_t>(raw + layout.pcie_bandwidth_inst) : 0;
}

double ParseXgmiLinkMaxBytesPerSecond(const uint8_t* raw, const XgmiLayout& layout) {
  return Load<uint16_t>(raw + layout.link_width) *
         static_cast<double>(Load<uint16_t>(raw + layout.link_speed)) * 1e9 / 8;
}

// ---------------------------------------------------------------------------------------------
// GPU discovery

namespace {

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return false;
  std::ostringstream content;
  content << file.rdbuf();
  *out = content.str();
  return true;
}

}  // namespace

bool ParseXgmiPortNum(const std::string& text, std::vector<XgmiPortLine>* out, std::string* error) {
  std::istringstream stream(text);
  std::string line;
  while (std::getline(stream, line)) {
    if (line.find("->") == std::string::npos) continue;
    XgmiPortLine port_line;
    int dst_port;
    if (std::sscanf(line.c_str(), " %d:%d -> %d:%d", &port_line.src_node, &port_line.src_port,
                    &port_line.dst_node, &dst_port) != 4) {
      *error = "xgmi_port_num: cannot parse \"" + line + "\"";
      return false;
    }
    out->push_back(port_line);
  }
  return true;
}

bool DiscoverXgmiGpus(const std::string& drm_root, std::vector<XgmiGpu>* gpus, std::string* error) {
  std::vector<std::pair<int, std::string>> cards;
  DIR* handle = opendir(drm_root.c_str());
  if (!handle) {
    *error = "cannot open " + drm_root;
    return false;
  }
  while (dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    if (IsCardName(name) &&
        access((drm_root + "/" + name + "/device/xgmi_device_id").c_str(), F_OK) == 0) {
      cards.emplace_back(std::stoi(name.substr(4)), name);
    }
  }
  closedir(handle);
  std::sort(cards.begin(), cards.end());

  std::map<int, int> node_to_index;
  std::vector<std::vector<XgmiPortLine>> port_lines(cards.size());
  for (size_t i = 0; i < cards.size(); ++i) {
    const std::string device_dir = drm_root + "/" + cards[i].second + "/device";
    XgmiGpu gpu;
    gpu.index = static_cast<int>(i);
    gpu.card = cards[i].second;
    gpu.metrics_path = device_dir + "/gpu_metrics";
    std::fill(std::begin(gpu.peer), std::end(gpu.peer), -1);
    char real_path[PATH_MAX];
    if (realpath(device_dir.c_str(), real_path)) {
      const std::string resolved = real_path;
      gpu.pci = resolved.substr(resolved.find_last_of('/') + 1);
    }
    std::string text;
    std::string raw;
    if (!ReadFile(device_dir + "/xgmi_port_num", &text)) {
      *error = "cannot read " + device_dir + "/xgmi_port_num";
      return false;
    }
    if (!ParseXgmiPortNum(text, &port_lines[i], error)) return false;
    if (!port_lines[i].empty()) node_to_index[port_lines[i][0].src_node] = gpu.index;
    if (!ReadFile(gpu.metrics_path, &raw)) {
      *error = "cannot read " + gpu.metrics_path;
      return false;
    }
    std::string layout_error;
    if (!ParseXgmiLayout(reinterpret_cast<const uint8_t*>(raw.data()), raw.size(), &gpu.layout,
                         &layout_error)) {
      *error = gpu.card + ": " + layout_error;
      return false;
    }
    gpu.link_max =
        ParseXgmiLinkMaxBytesPerSecond(reinterpret_cast<const uint8_t*>(raw.data()), gpu.layout);
    gpu.has_pcie = gpu.layout.pcie_bandwidth_inst != 0;
    gpus->push_back(gpu);
  }
  for (size_t i = 0; i < gpus->size(); ++i) {
    for (const XgmiPortLine& line : port_lines[i]) {
      auto it = node_to_index.find(line.dst_node);
      if (it != node_to_index.end() && line.src_port >= 0 && line.src_port < kXgmiNumLinks) {
        (*gpus)[i].peer[line.src_port] = it->second;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// The recording file

XgmiFileHeader MakeXgmiHeader(const XgmiGpu& gpu, const std::string& host,
                              const std::string& experiment, uint64_t period_ns) {
  XgmiFileHeader header;
  std::memset(&header, 0, sizeof(header));
  std::memcpy(header.magic, kXgmiMagic, sizeof(header.magic));
  header.version = kXgmiFormatVersion;
  header.record_bytes = sizeof(XgmiRecord);
  header.gpu_index = gpu.index;
  for (int i = 0; i < kXgmiNumLinks; ++i) header.peer[i] = gpu.peer[i];
  header.link_max = gpu.link_max;
  header.flags = gpu.has_pcie ? kXgmiFlagPcie : 0;
  header.period_ns = period_ns;
  CopyString(header.card, gpu.card);
  CopyString(header.pci, gpu.pci);
  CopyString(header.host, host);
  CopyString(header.experiment, experiment);
  return header;
}

bool ReadXgmiRecording(const std::string& path, XgmiFileHeader* header,
                       std::vector<XgmiRecord>* records, size_t* partial_bytes,
                       std::string* error) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    *error = path + ": " + std::strerror(errno);
    return false;
  }
  struct stat file_stat;
  if (fstat(fd, &file_stat) != 0) {
    *error = path + ": " + std::strerror(errno);
    close(fd);
    return false;
  }
  std::vector<char> buf(static_cast<size_t>(file_stat.st_size));
  size_t file_bytes = 0;
  while (file_bytes < buf.size()) {
    const ssize_t bytes_read = read(fd, buf.data() + file_bytes, buf.size() - file_bytes);
    if (bytes_read < 0 && errno == EINTR) continue;
    if (bytes_read <= 0) break;
    file_bytes += static_cast<size_t>(bytes_read);
  }
  close(fd);
  if (file_bytes < sizeof(XgmiFileHeader)) {
    *error = path + ": shorter than the header";
    return false;
  }
  std::memcpy(header, buf.data(), sizeof(XgmiFileHeader));
  if (std::memcmp(header->magic, kXgmiMagic, sizeof(kXgmiMagic)) != 0) {
    *error = path + ": not an xgmi-netmon recording";
    return false;
  }
  const bool is_v1 = header->version == 1 && header->record_bytes == kXgmiRecordBytesV1;
  const bool is_v2 =
      header->version == kXgmiFormatVersion && header->record_bytes == sizeof(XgmiRecord);
  if (!is_v1 && !is_v2) {
    *error = path + ": format version " + std::to_string(header->version) + " / record size " +
             std::to_string(header->record_bytes) + " not supported";
    return false;
  }
  const size_t body_bytes = file_bytes - sizeof(XgmiFileHeader);
  // pcie_bandwidth_inst is the last word: a v1 record is a prefix.
  const size_t stride = header->record_bytes;
  const size_t count = body_bytes / stride;
  *partial_bytes = body_bytes % stride;
  records->assign(count, XgmiRecord{});
  for (size_t i = 0; i < count; ++i) {
    std::memcpy(&(*records)[i], buf.data() + sizeof(XgmiFileHeader) + i * stride, stride);
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// The interval points

XgmiRateCalc::XgmiRateCalc(const std::string& experiment, const std::string& host, int gpu_index,
                           const int peer[kXgmiNumLinks], double link_max, bool has_pcie)
    : has_pcie_(has_pcie), link_max_(link_max) {
  const std::string common_labels = ",\"experiment\":" + JsonString(experiment) +
                                    ",\"host\":" + JsonString(host) + ",\"gpu\":\"" +
                                    std::to_string(gpu_index) + "\"";
  // The per-GPU series also carries the link capacity (number of connected links and the
  // per-direction max of one link, from gpu_metrics), so dashboards draw reference lines
  // without assuming a GPU model; no extra points are sent.
  int num_links = 0;
  for (int p = 0; p < kXgmiNumLinks; ++p) num_links += peer[p] >= 0;
  interval_series_.head =
      "{\"metric\":{\"__name__\":\"xgmi_interval_seconds\"" + common_labels + ",\"links\":\"" +
      std::to_string(num_links) + "\",\"link_max_bytes_per_second\":\"" +
      std::to_string(static_cast<unsigned long long>(link_max)) + "\"},\"values\":[";
  pcie_series_.head =
      "{\"metric\":{\"__name__\":\"xgmi_pcie_inst\"" + common_labels + "},\"values\":[";
  // The two series of one direction of the link to `peer_gpu`.
  auto set_heads = [&common_labels](BytesAndRate* series, int peer_gpu, const char* direction) {
    // What follows the name is the same for both series.
    const std::string rest = common_labels + ",\"peer\":\"" + std::to_string(peer_gpu) +
                             "\",\"dir\":\"" + direction + "\"},\"values\":[";
    series->bytes.head = "{\"metric\":{\"__name__\":\"xgmi_bytes\"" + rest;
    series->rate.head = "{\"metric\":{\"__name__\":\"xgmi_rate_bytes_per_second\"" + rest;
  };
  for (int p = 0; p < kXgmiNumLinks; ++p) {
    if (peer[p] < 0) continue;
    connected_[p] = true;
    set_heads(&link_series_[p].received, peer[p], "rd");
    set_heads(&link_series_[p].sent, peer[p], "wr");
  }
}

void XgmiRateCalc::AddPoint(Series* series, const char* value, const char* timestamp) {
  if (!series->values.empty()) {
    series->values += ',';
    series->timestamps += ',';
  }
  series->values += value;
  series->timestamps += timestamp;
  ++pending_;
  ++stats_.points;
}

void XgmiRateCalc::Add(const XgmiRecord& record) {
  if (!have_previous_) {
    previous_ = record.snapshot;
    have_previous_ = true;
    return;
  }
  // A failed read returns all ones; as previous_ it would block every later record.
  if (record.snapshot.firmware_timestamp == UINT64_MAX) {
    ++stats_.stale;
    return;
  }
  // The timestamp went back (PMFW restart): new baseline.
  if (record.snapshot.firmware_timestamp < previous_.firmware_timestamp) {
    ++stats_.stale;
    previous_ = record.snapshot;
    return;
  }
  if (record.snapshot.firmware_timestamp == previous_.firmware_timestamp) {
    ++stats_.stale;
    return;  // keep previous_: the next advancing snapshot spans from it
  }
  const double dt =
      static_cast<double>(record.snapshot.firmware_timestamp - previous_.firmware_timestamp) *
      kXgmiFirmwareTickSeconds;
  char timestamp[24];
  char value[40];
  std::snprintf(timestamp, sizeof(timestamp), "%llu",
                static_cast<unsigned long long>(record.real_ns / kNsPerMs));
  ++stats_.intervals;
  std::snprintf(value, sizeof(value), "%.9f", dt);
  AddPoint(&interval_series_, value, timestamp);
  if (has_pcie_) {
    std::snprintf(value, sizeof(value), "%llu",
                  static_cast<unsigned long long>(record.snapshot.pcie_bandwidth_inst));
    AddPoint(&pcie_series_, value, timestamp);
  }
  // The points of one direction of a link, from its counter in this snapshot and the previous.
  auto add_points = [&](BytesAndRate* series, uint64_t current, uint64_t previous) {
    if (current < previous) {
      ++stats_.decreases;
      return;
    }
    const unsigned long long bytes = (current - previous) * kBytesPerKb;
    const double rate = static_cast<double>(bytes) / dt;
    if (link_max_ > 0 && rate > kImplausibleFactor * link_max_) {
      ++stats_.implausible;
      return;
    }
    std::snprintf(value, sizeof(value), "%llu", bytes);
    AddPoint(&series->bytes, value, timestamp);
    std::snprintf(value, sizeof(value), "%.6g", rate);
    AddPoint(&series->rate, value, timestamp);
  };
  for (int p = 0; p < kXgmiNumLinks; ++p) {
    if (!connected_[p]) continue;
    add_points(&link_series_[p].received, record.snapshot.read_kb[p], previous_.read_kb[p]);
    add_points(&link_series_[p].sent, record.snapshot.write_kb[p], previous_.write_kb[p]);
  }
  previous_ = record.snapshot;
}

void XgmiRateCalc::Flush(std::string* out) {
  auto emit = [out](Series* series) {
    if (series->values.empty()) return;
    *out += series->head;
    *out += series->values;
    *out += "],\"timestamps\":[";
    *out += series->timestamps;
    *out += "]}\n";
    series->values.clear();
    series->timestamps.clear();
  };
  emit(&interval_series_);
  emit(&pcie_series_);
  for (LinkSeries& link : link_series_) {
    for (BytesAndRate* direction : {&link.received, &link.sent}) {
      emit(&direction->bytes);
      emit(&direction->rate);
    }
  }
  pending_ = 0;
}

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon record`

namespace {

constexpr uint64_t kXgmiDefaultPeriodNs = 2000000;   // 2 ms: one read per PMFW snapshot
constexpr uint64_t kXgmiGridLeadPeriods = 50;        // the first read is this many periods ahead
constexpr size_t kXgmiRingRecords = 8192;            // ~16 s at one snapshot per 2 ms
constexpr uint64_t kXgmiLongIntervalTicks = 300000;  // 3 ms in firmware_timestamp units (10 ns)
constexpr size_t kXgmiMetricsBufferBytes = 4096;     // gpu_metrics is smaller (v1.8: 3872 bytes)
constexpr size_t kXgmiBatchRecords = 4096;           // taken from a ring at once

struct XgmiSamplerStats {
  uint64_t reads = 0;        // reads of gpu_metrics
  uint64_t snapshots = 0;    // ... that found a new firmware_timestamp
  uint64_t read_errors = 0;  // ... that failed
  uint64_t late_rounds = 0;  // wake-ups a period or more after their grid point
  uint64_t write_drops = 0;  // records the full write ring did not take
  uint64_t push_drops = 0;   // records the full push ring did not take
  // The time between two recorded snapshots, in firmware_timestamp units: how often it was
  // above kXgmiLongIntervalTicks, and the longest.
  uint64_t long_intervals = 0;
  uint64_t max_interval_ticks = 0;
  // How long after its grid point a read started: the sum over the reads, and the longest.
  uint64_t wake_sum_ns = 0;
  uint64_t wake_max_ns = 0;
};

struct XgmiStream {
  XgmiGpu gpu;
  int metrics_fd = -1;
  int output_fd = -1;
  std::string file_name;
  std::unique_ptr<SpscRing<XgmiRecord>> write_ring;
  std::unique_ptr<SpscRing<XgmiRecord>> push_ring;  // null without --push
  XgmiSamplerStats stats;
  std::thread thread;
};

void XgmiSamplerMain(XgmiStream* stream, uint64_t first_ns, uint64_t period_ns,
                     const std::atomic<bool>* stop) {
  alignas(8) uint8_t buf[kXgmiMetricsBufferBytes];
  const size_t required_bytes = XgmiRequiredBytes(stream->gpu.layout);
  uint64_t deadline_ns = first_ns;
  uint64_t last_timestamp = 0;
  bool have_last = false;
  XgmiSamplerStats& stats = stream->stats;
  while (!stop->load(std::memory_order_relaxed)) {
    timespec wake_time{static_cast<time_t>(deadline_ns / kNsPerSecond),
                       static_cast<long>(deadline_ns % kNsPerSecond)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake_time, nullptr) == EINTR) {
      // A signal interrupted the sleep: sleep on until the deadline.
    }
    const uint64_t woke_ns = NowNs(CLOCK_MONOTONIC);
    if (woke_ns >= deadline_ns + period_ns) {  // overslept: skip the grid points already past
      ++stats.late_rounds;
      deadline_ns += (woke_ns - deadline_ns) / period_ns * period_ns;
    }
    XgmiRecord record;
    record.real_ns = NowNs(CLOCK_REALTIME);
    record.t0_mono_ns = NowNs(CLOCK_MONOTONIC);
    record.real_err_ns = record.t0_mono_ns - woke_ns;
    const ssize_t bytes_read = pread(stream->metrics_fd, buf, sizeof(buf), 0);
    record.t1_mono_ns = NowNs(CLOCK_MONOTONIC);
    ++stats.reads;
    const uint64_t wake_delay_ns = record.t0_mono_ns - deadline_ns;
    stats.wake_sum_ns += wake_delay_ns;
    stats.wake_max_ns = std::max(stats.wake_max_ns, wake_delay_ns);
    deadline_ns += period_ns;
    if (bytes_read < static_cast<ssize_t>(required_bytes)) {
      ++stats.read_errors;
      continue;
    }
    const uint64_t firmware_timestamp = ParseXgmiFirmwareTimestamp(buf, stream->gpu.layout);
    if (firmware_timestamp == UINT64_MAX) {  // seen once on n06-21: a read that returned all ones
      ++stats.read_errors;
      continue;
    }
    if (have_last && firmware_timestamp == last_timestamp) continue;
    ParseXgmiSnapshot(buf, stream->gpu.layout, &record.snapshot);
    if (have_last && firmware_timestamp > last_timestamp) {
      const uint64_t interval_ticks = firmware_timestamp - last_timestamp;
      stats.long_intervals += interval_ticks > kXgmiLongIntervalTicks;
      stats.max_interval_ticks = std::max(stats.max_interval_ticks, interval_ticks);
    }
    last_timestamp = firmware_timestamp;
    have_last = true;
    ++stats.snapshots;
    if (!stream->write_ring->Push(record)) ++stats.write_drops;
    if (stream->push_ring && !stream->push_ring->Push(record)) ++stats.push_drops;
  }
}

// Drains the write rings every kWriterPeriodMs; after `stop` it drains once more and returns.
void XgmiWriterMain(std::vector<XgmiStream>* streams, const std::atomic<bool>* stop,
                    std::atomic<bool>* write_failed, std::string* write_error) {
  std::vector<XgmiRecord> buf(kXgmiBatchRecords);
  for (;;) {
    const bool stopping = stop->load(std::memory_order_acquire);
    for (XgmiStream& stream : *streams) {
      size_t count;
      while ((count = stream.write_ring->PopMany(buf.data(), buf.size())) > 0) {
        std::string error;
        if (!WriteAll(stream.output_fd, buf.data(), count * sizeof(XgmiRecord), &error)) {
          *write_error = stream.file_name + ": " + error;
          write_failed->store(true);
          return;
        }
      }
    }
    if (stopping) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(kWriterPeriodMs));
  }
}

void XgmiPushMain(std::vector<XgmiStream>* streams, const Url& url, const std::string& experiment,
                  const std::string& host, const std::atomic<bool>* stop, PushStats* push_stats) {
  std::vector<XgmiRateCalc> calcs;
  for (XgmiStream& stream : *streams) {
    calcs.emplace_back(experiment, host, stream.gpu.index, stream.gpu.peer, stream.gpu.link_max,
                       stream.gpu.has_pcie);
  }
  std::vector<XgmiRecord> buf(kXgmiBatchRecords);
  std::string body;
  uint64_t last_warn_ns = 0;
  for (;;) {
    const bool stopping = stop->load(std::memory_order_acquire);
    body.clear();
    uint64_t points = 0;
    for (size_t i = 0; i < streams->size(); ++i) {
      size_t count;
      while ((count = (*streams)[i].push_ring->PopMany(buf.data(), buf.size())) > 0) {
        for (size_t k = 0; k < count; ++k) calcs[i].Add(buf[k]);
      }
      points += calcs[i].pending();
      calcs[i].Flush(&body);
    }
    if (!body.empty()) PushBody(url, body, points, push_stats, &last_warn_ns);
    if (stopping) break;
    // Until the next push is due, or the recording ends.
    for (int waited_ms = 0; waited_ms < kPushPeriodMs && !stop->load(std::memory_order_acquire);
         waited_ms += kStopPollMs) {
      std::this_thread::sleep_for(std::chrono::milliseconds(kStopPollMs));
    }
  }
  for (const XgmiRateCalc& calc : calcs) {
    push_stats->rates.intervals += calc.stats().intervals;
    push_stats->rates.stale += calc.stats().stale;
    push_stats->rates.decreases += calc.stats().decreases;
    push_stats->rates.implausible += calc.stats().implausible;
  }
}

struct XgmiMeta {
  std::string status;
  std::string host;
  std::string experiment;
  std::string push_url;
  std::string error;
  uint64_t period_ns = 0;
  uint64_t start_real_ns = 0;
  uint64_t end_real_ns = 0;
  double cpu_user_s = 0;
  double cpu_sys_s = 0;
  bool push = false;
  PushStats push_stats;
};

bool WriteXgmiMeta(const std::string& dir, const XgmiMeta& meta,
                   const std::vector<XgmiStream>& streams, std::string* error) {
  std::string json = "{\n";
  json += "  \"tool\": \"xgmi-netmon\",\n  \"version\": \"" XGMI_NETMON_VERSION "\",\n";
  json += "  \"status\": " + JsonString(meta.status) + ",\n";
  json += "  \"host\": " + JsonString(meta.host) +
          ",\n  \"experiment\": " + JsonString(meta.experiment) + ",\n";
  json += "  \"period_ns\": " + std::to_string(meta.period_ns) + ",\n";
  json += "  \"start_real_ns\": " + std::to_string(meta.start_real_ns) + ",\n";
  json += "  \"end_real_ns\": " + std::to_string(meta.end_real_ns) + ",\n";
  json +=
      "  \"record_fields\": [\"t0_mono_ns\", \"t1_mono_ns\", \"real_ns\", \"real_err_ns\", "
      "\"firmware_timestamp_10ns\", \"rd0_kb\", \"rd1_kb\", \"rd2_kb\", \"rd3_kb\", \"rd4_kb\", "
      "\"rd5_kb\", "
      "\"rd6_kb\", \"rd7_kb\", \"wr0_kb\", \"wr1_kb\", \"wr2_kb\", \"wr3_kb\", \"wr4_kb\", "
      "\"wr5_kb\", "
      "\"wr6_kb\", \"wr7_kb\"],\n";
  json += "  \"gpus\": [\n";
  for (size_t i = 0; i < streams.size(); ++i) {
    const XgmiStream& stream = streams[i];
    const XgmiSamplerStats& stats = stream.stats;
    json += "    {\"gpu\": " + std::to_string(stream.gpu.index) +
            ", \"card\": " + JsonString(stream.gpu.card) +
            ", \"pci\": " + JsonString(stream.gpu.pci) +
            ", \"file\": " + JsonString(stream.file_name) + ", \"link_max_bytes_per_second\": " +
            std::to_string(static_cast<uint64_t>(stream.gpu.link_max)) +
            ", \"pcie\": " + (stream.gpu.has_pcie ? "true" : "false") + ", \"peers\": {";
    bool first = true;
    for (int p = 0; p < kXgmiNumLinks; ++p) {
      if (stream.gpu.peer[p] < 0) continue;
      json += std::string(first ? "" : ", ") + "\"" + std::to_string(p) +
              "\": " + std::to_string(stream.gpu.peer[p]);
      first = false;
    }
    json +=
        "}, \"reads\": " + std::to_string(stats.reads) +
        ", \"snapshots\": " + std::to_string(stats.snapshots) +
        ", \"intervals_over_3ms\": " + std::to_string(stats.long_intervals) +
        ", \"max_interval_ms\": " + std::to_string(stats.max_interval_ticks * kXgmiFirmwareTickMs) +
        ", \"late_rounds\": " + std::to_string(stats.late_rounds) +
        ", \"read_errors\": " + std::to_string(stats.read_errors) +
        ", \"write_ring_drops\": " + std::to_string(stats.write_drops) +
        ", \"push_ring_drops\": " + std::to_string(stats.push_drops) + "}" +
        (i + 1 < streams.size() ? ",\n" : "\n");
  }
  json += "  ],\n";
  if (meta.push) json += PushStatsJson(meta.push_url, meta.push_stats);
  json += "  \"cpu_user_s\": " + std::to_string(meta.cpu_user_s) +
          ",\n  \"cpu_sys_s\": " + std::to_string(meta.cpu_sys_s) + ",\n";
  json += "  \"error\": " + JsonString(meta.error) + "\n}\n";
  return WriteMetaFile(dir, json, error);
}

}  // namespace

int RunXgmiRecord(const RecordOptions& options, const std::vector<XgmiGpu>& gpus) {
  std::string error;
  RecordTarget target;
  if (!PrepareRecording(options, &target)) return 1;
  const std::string& host = target.host;
  const std::string& dir = target.dir;
  const std::string& experiment = target.experiment;
  const bool push = target.push;
  const Url& url = target.url;
  const uint64_t period_ns = options.period_ns ? options.period_ns : kXgmiDefaultPeriodNs;

  std::vector<XgmiStream> streams(gpus.size());
  for (size_t i = 0; i < gpus.size(); ++i) {
    XgmiStream& stream = streams[i];
    stream.gpu = gpus[i];
    stream.file_name = "xgmi_gpu" + std::to_string(stream.gpu.index) + ".bin";
    stream.metrics_fd = open(stream.gpu.metrics_path.c_str(), O_RDONLY | O_CLOEXEC);
    stream.output_fd =
        open((dir + "/" + stream.file_name).c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (stream.metrics_fd < 0 || stream.output_fd < 0) {
      std::fprintf(
          stderr, "error: open %s: %s\n",
          stream.metrics_fd < 0 ? stream.gpu.metrics_path.c_str() : stream.file_name.c_str(),
          std::strerror(errno));
      return 1;
    }
    const XgmiFileHeader header = MakeXgmiHeader(stream.gpu, host, experiment, period_ns);
    if (!WriteAll(stream.output_fd, &header, sizeof(header), &error)) {
      std::fprintf(stderr, "error: %s: %s\n", stream.file_name.c_str(), error.c_str());
      return 1;
    }
    stream.write_ring = std::make_unique<SpscRing<XgmiRecord>>(kXgmiRingRecords);
    if (push) stream.push_ring = std::make_unique<SpscRing<XgmiRecord>>(kXgmiRingRecords);
  }

  XgmiMeta meta;
  meta.status = "running";
  meta.host = host;
  meta.experiment = experiment;
  meta.period_ns = period_ns;
  meta.push = push;
  meta.push_url = options.push_url;
  meta.start_real_ns = NowNs(CLOCK_REALTIME);
  if (!WriteXgmiMeta(dir, meta, streams, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }

  InstallStopHandlers();

  // First grid point a little ahead, so every sampler thread is waiting when it comes.
  const uint64_t mono_ns = NowNs(CLOCK_MONOTONIC);
  const uint64_t real_ns = NowNs(CLOCK_REALTIME);
  const uint64_t first_real_ns =
      (real_ns / period_ns + 1) * period_ns + kXgmiGridLeadPeriods * period_ns;
  const uint64_t first_ns = mono_ns + (first_real_ns - real_ns);

  std::atomic<bool> stop_samplers{false};
  std::atomic<bool> stop_writer{false};
  std::atomic<bool> stop_push{false};
  std::atomic<bool> write_failed{false};
  std::string write_error;
  PushStats push_stats;
  for (XgmiStream& stream : streams) {
    stream.thread = std::thread(XgmiSamplerMain, &stream, first_ns, period_ns, &stop_samplers);
  }
  std::thread writer(XgmiWriterMain, &streams, &stop_writer, &write_failed, &write_error);
  std::thread pusher;
  if (push) {
    pusher = std::thread(XgmiPushMain, &streams, url, experiment, host, &stop_push, &push_stats);
  }

  std::fprintf(
      stderr,
      "recording %zu GPUs into %s (experiment \"%s\", host \"%s\", every %.3g ms)%s%s; %s\n",
      streams.size(), dir.c_str(), experiment.c_str(), host.c_str(), period_ns * 1e-6,
      push ? ", pushing to " : "", push ? options.push_url.c_str() : "",
      options.duration_s > 0 ? "stops after the duration or on Ctrl-C" : "Ctrl-C stops");
  const uint64_t end_mono_ns =
      options.duration_s > 0 ? mono_ns + static_cast<uint64_t>(options.duration_s * kNsPerSecond)
                             : 0;
  while (!StopRequested() && !write_failed.load() &&
         (end_mono_ns == 0 || NowNs(CLOCK_MONOTONIC) < end_mono_ns)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(kStopPollMs));
  }

  stop_samplers.store(true);
  for (XgmiStream& stream : streams) stream.thread.join();
  stop_writer.store(true, std::memory_order_release);
  writer.join();
  if (push) {
    stop_push.store(true, std::memory_order_release);
    pusher.join();
  }
  for (XgmiStream& stream : streams) {
    close(stream.metrics_fd);
    if (fsync(stream.output_fd) != 0 && !write_failed.load()) {
      write_failed.store(true);
      write_error = stream.file_name + ": fsync: " + std::strerror(errno);
    }
    close(stream.output_fd);
  }

  rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  meta.cpu_user_s = usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1e-6;
  meta.cpu_sys_s = usage.ru_stime.tv_sec + usage.ru_stime.tv_usec * 1e-6;
  meta.end_real_ns = NowNs(CLOCK_REALTIME);
  meta.status = write_failed.load() ? "failed" : "complete";
  meta.error = write_error;
  meta.push_stats = push_stats;
  if (!WriteXgmiMeta(dir, meta, streams, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
  }

  const double elapsed_s = (meta.end_real_ns - meta.start_real_ns) * 1e-9;
  std::fprintf(stderr, "%-4s %10s %8s %12s %10s %12s %6s %8s\n", "gpu", "snapshots", "per s",
               "> 3 ms", "max ms", "wake us avg", "late", "dropped");
  for (const XgmiStream& stream : streams) {
    const XgmiSamplerStats& stats = stream.stats;
    const uint64_t intervals = stats.snapshots ? stats.snapshots - 1 : 0;
    std::fprintf(
        stderr, "%-4d %10llu %8.1f %6llu %4.1f%% %10.3f %12.1f %6llu %8llu\n", stream.gpu.index,
        static_cast<unsigned long long>(stats.snapshots), stats.snapshots / elapsed_s,
        static_cast<unsigned long long>(stats.long_intervals),
        intervals ? 100.0 * stats.long_intervals / intervals : 0.0,
        stats.max_interval_ticks * kXgmiFirmwareTickMs,
        stats.reads ? stats.wake_sum_ns * 1e-3 / stats.reads : 0.0,
        static_cast<unsigned long long>(stats.late_rounds),
        static_cast<unsigned long long>(stats.write_drops + stats.push_drops + stats.read_errors));
  }
  std::fprintf(stderr, "cpu: user %.2f s, sys %.2f s over %.1f s\n", meta.cpu_user_s,
               meta.cpu_sys_s, elapsed_s);
  if (push) {
    std::fprintf(stderr, "push: %llu points, %llu failed in %llu of %llu requests\n",
                 static_cast<unsigned long long>(push_stats.pushed_points),
                 static_cast<unsigned long long>(push_stats.failed_points),
                 static_cast<unsigned long long>(push_stats.failed_requests),
                 static_cast<unsigned long long>(push_stats.requests));
  }
  if (write_failed.load()) {
    std::fprintf(stderr, "error: recording failed: %s\n", write_error.c_str());
    return 1;
  }
  return 0;
}

}  // namespace mori::xgmi_netmon
