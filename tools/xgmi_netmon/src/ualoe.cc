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
#include "ualoe.h"

#include <dirent.h>
#include <fcntl.h>
#include <grp.h>
#include <limits.h>
#include <pwd.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mori::xgmi_netmon {

// ---------------------------------------------------------------------------------------------
// The telemetry snapshot

const char* const kUaloeCounterNames[kUaloeNumCounters] = {
    "tx_bytes",
    "rx_bytes",
    "tx_packets",
    "rx_packets",
    "req_tx_bytes",
    "req_rx_bytes",
    "res_tx_bytes",
    "res_rx_bytes",
    "fec_corrected_cw",
    "fec_uncorrected_cw",
    "rx_dropped_packets",
    "tx_pause_frames",
    "rx_pause_frames",
    "link_status",
    "link_speed_gbps",
    "tx_write_data_full_cycles",
    "tx_write_data_empty_cycles",
    "tx_read_data_full_cycles",
    "tx_read_data_empty_cycles",
    "tx_valid_cycles",
    "tx_stall_cycles",
    "rx_request_stall_cycles",
    "rx_response_stall_cycles",
    "rx_request_held_cycles",
    "rx_response_held_cycles",
    "tx_xoff",
    "rx_xoff",
    "tx_xoff_delay",
};

namespace {

// The snapshot starts with the driver's struct cfg_telem_snapshot_hdr: u64 gen_count, then u32
// const_offset, const_size, dyn_offset, dyn_size. The byte offsets of the fields and its size:
constexpr size_t kGenCountFieldOffset = 0;
constexpr size_t kConstOffsetFieldOffset = 8;
constexpr size_t kConstSizeFieldOffset = 12;
constexpr size_t kDynOffsetFieldOffset = 16;
constexpr size_t kDynSizeFieldOffset = 20;
constexpr size_t kSnapshotHeaderBytes = 24;

// The first page of each region is the host buffer descriptor; the page size is the kernel's,
// one of these.
constexpr size_t kPageSizes[] = {4096, 16384, 65536};

// After that page a region is TLVs made of u64 words (IFOE_TELEM_TLV_* in the driver's
// ifoe_telemetry.h): the tag, the length of the payload in bytes, the payload.
constexpr size_t kWordBytes = sizeof(uint64_t);
constexpr size_t kTlvHeaderBytes = 2 * kWordBytes;

// The fields of a tag: field = (tag >> shift) & mask.
constexpr unsigned kTagTypeShift = 56;
constexpr unsigned kTagTypeMask = 0xff;
constexpr unsigned kTagStationShift = 36;
constexpr unsigned kTagStationMask = 0xfff;
constexpr unsigned kTagNetportShift = 32;
constexpr unsigned kTagNetportMask = 0xf;

// The type of a TLV.
enum TlvType : uint64_t {
  kTlvTypeNull = 0,
  kTlvTypeHeader = 1,
  kTlvTypeDescriptorLocator = 2,
  kTlvTypeDatasetLocator = 3,
  kTlvTypeDescriptor = 4,
  kTlvTypeDatasetHeader = 5,
  kTlvTypeData = 6,
  kTlvTypeDatasetFooter = 7,
};

// The payload of the TLVs whose content is fixed, in bytes:
//   HEADER       magic, version, total length
//   DATASET_HDR  gen_count, timestamp in ms
//   DATASET_FTR  gen_count
constexpr uint64_t kHeaderPayloadBytes = 3 * kWordBytes;
constexpr uint64_t kDatasetHeaderPayloadBytes = 2 * kWordBytes;
constexpr uint64_t kDatasetFooterPayloadBytes = kWordBytes;
constexpr uint64_t kTelemetryMagic = 0x1f0e5ca1ab1eda7aull;

// The telemetry categories that are read. IFOE has one instance per station (its tag has the
// station and network port 0), the others one per network port.
constexpr int kCategoryIfoe = 0;
constexpr int kCategoryPfc = 3;
constexpr int kCategoryNetport = 4;
constexpr int kCategoryDerivedNetport = 6;

// Where each recorded value comes from; two ids of one counter are added.
struct Source {
  int counter;
  int category;
  uint64_t id;
};
const Source kSources[] = {
    {kUaloeTxBytes, kCategoryNetport, 0x4000001},            // NETPORT_TX_TOTAL_BYTES
    {kUaloeRxBytes, kCategoryNetport, 0x4001001},            // NETPORT_RX_TOTAL_BYTES
    {kUaloeTxPackets, kCategoryNetport, 0x4000004},          // NETPORT_TX_TOTAL_PACKETS
    {kUaloeRxPackets, kCategoryNetport, 0x4001004},          // NETPORT_RX_TOTAL_PACKETS
    {kUaloeFecCorrected, kCategoryNetport, 0x4002002},       // NETPORT_RX_FEC_CORRECTED_CW
    {kUaloeFecUncorrected, kCategoryNetport, 0x4002003},     // NETPORT_RX_FEC_UNCORRECTED_CW
    {kUaloeRxDropped, kCategoryNetport, 0x4001007},          // NETPORT_RX_PACKET_DROPPED
    {kUaloeTxPause, kCategoryNetport, 0x4000019},            // NETPORT_TX_PAUSE
    {kUaloeTxPause, kCategoryNetport, 0x400001a},            // NETPORT_TX_USER_PAUSE
    {kUaloeRxPause, kCategoryNetport, 0x4001021},            // NETPORT_RX_PAUSE
    {kUaloeRxPause, kCategoryNetport, 0x4001022},            // NETPORT_RX_USER_PAUSE
    {kUaloeReqTxBytes, kCategoryPfc, 0x3002001},             // PFC_REQ_Q_TX_TOTAL_BYTES
    {kUaloeResTxBytes, kCategoryPfc, 0x3002101},             // PFC_RES_Q_TX_TOTAL_BYTES
    {kUaloeReqRxBytes, kCategoryPfc, 0x3003001},             // PFC_REQ_Q_RX_TOTAL_BYTES
    {kUaloeResRxBytes, kCategoryPfc, 0x3003101},             // PFC_RES_Q_RX_TOTAL_BYTES
    {kUaloeLinkStatus, kCategoryDerivedNetport, 0x6000001},  // NETPORT_LINK_STATUS
    {kUaloeLinkSpeed, kCategoryDerivedNetport, 0x6000002},   // NETPORT_LINK_SPEED
    {kUaloeTxWriteDataFullCycles, kCategoryIfoe, 0xa},       // IFOE_SDP_TX_PACK_ORIG_DATA_EB_FULL
    {kUaloeTxWriteDataEmptyCycles, kCategoryIfoe, 0xb},      // IFOE_SDP_TX_PACK_ORIG_DATA_EB_EMPTY
    {kUaloeTxReadDataFullCycles, kCategoryIfoe, 0xe},        // IFOE_SDP_TX_PACK_RD_RSP_EB_FULL
    {kUaloeTxReadDataEmptyCycles, kCategoryIfoe, 0xf},       // IFOE_SDP_TX_PACK_RD_RSP_EB_EMPTY
    {kUaloeTxValidCycles, kCategoryIfoe, 0x200d},            // IFOE_TX_ENCAP_VALID_EGRESS_XRSEC
    {kUaloeTxStallCycles, kCategoryIfoe, 0x200e},            // IFOE_TX_ENCAP_STALL_EGRESS_XRSEC
    {kUaloeRxRequestStallCycles, kCategoryIfoe, 0x500f},   // IFOE_SDP_RX_UNPACK_REQ_CYCLES_STALLED
    {kUaloeRxResponseStallCycles, kCategoryIfoe, 0x5010},  // IFOE_SDP_RX_UNPACK_RSP_CYCLES_STALLED
    {kUaloeRxRequestHeldCycles, kCategoryIfoe, 0x5011},    // ..._REQ_CYCLES_STALLED_CNT
    {kUaloeRxResponseHeldCycles, kCategoryIfoe, 0x5012},   // ..._RSP_CYCLES_STALLED_CNT
    {kUaloeTxXoff, kCategoryPfc, 0x3002003},               // PFC_REQ_Q_TX_XOFF_TOTAL
    {kUaloeTxXoff, kCategoryPfc, 0x3002103},               // PFC_RES_Q_TX_XOFF_TOTAL
    {kUaloeRxXoff, kCategoryPfc, 0x3003006},               // PFC_REQ_Q_RX_XOFF_TOTAL
    {kUaloeRxXoff, kCategoryPfc, 0x3003106},               // PFC_RES_Q_RX_XOFF_TOTAL
    {kUaloeTxXoffDelay, kCategoryPfc, 0x3002004},          // PFC_REQ_Q_TX_DELAY_TOTAL
    {kUaloeTxXoffDelay, kCategoryPfc, 0x3002104},          // PFC_RES_Q_TX_DELAY_TOTAL
};
constexpr size_t kNumSources = std::size(kSources);

// A bounds-checked view of one region.
struct Region {
  const uint8_t* data = nullptr;
  size_t size = 0;

  bool Word(size_t offset, uint64_t* value) const {
    if (offset > size || size - offset < kWordBytes) return false;
    std::memcpy(value, data + offset, kWordBytes);
    return true;
  }
  // The TLV at `offset`: its type, tag and payload length; false if it does not fit in the region.
  bool TlvAt(size_t offset, uint64_t* type, uint64_t* tag, uint64_t* length) const {
    if (!Word(offset, tag) || !Word(offset + kWordBytes, length)) return false;
    if (*length > size - offset - kTlvHeaderBytes) return false;
    *type = (*tag >> kTagTypeShift) & kTagTypeMask;
    return true;
  }
};

bool Fail(std::string* error, const std::string& what) {
  *error = "telemetry snapshot: " + what;
  return false;
}

}  // namespace

bool SameUaloePorts(const UaloePorts& first, const UaloePorts& second) {
  return first.count == second.count &&
         std::equal(first.station, first.station + first.count, second.station) &&
         std::equal(first.netport, first.netport + first.count, second.netport);
}

bool ParseUaloeSnapshot(const uint8_t* data, size_t size, UaloePorts* ports, UaloeSnapshot* out,
                        std::string* error) {
  if (size < kSnapshotHeaderBytes) return Fail(error, "shorter than its header");
  const uint64_t const_offset = Load<uint32_t>(data + kConstOffsetFieldOffset);
  const uint64_t const_size = Load<uint32_t>(data + kConstSizeFieldOffset);
  const uint64_t dyn_offset = Load<uint32_t>(data + kDynOffsetFieldOffset);
  const uint64_t dyn_size = Load<uint32_t>(data + kDynSizeFieldOffset);
  if (const_offset + const_size > size || dyn_offset + dyn_size > size) {
    return Fail(error, "regions exceed the mapping");
  }

  // Try the page sizes: with the right one, the HEADER TLV comes right after the first page.
  Region constant_region;
  Region dynamic_region;
  for (const size_t page_size : kPageSizes) {
    if (const_size <= page_size || dyn_size <= page_size) break;
    const Region candidate{data + const_offset + page_size,
                           static_cast<size_t>(const_size) - page_size};
    uint64_t type;
    uint64_t tag;
    uint64_t length;
    uint64_t magic;
    if (candidate.TlvAt(0, &type, &tag, &length) && type == kTlvTypeHeader &&
        length == kHeaderPayloadBytes && candidate.Word(kTlvHeaderBytes, &magic) &&
        magic == kTelemetryMagic) {
      constant_region = candidate;
      dynamic_region =
          Region{data + dyn_offset + page_size, static_cast<size_t>(dyn_size) - page_size};
      break;
    }
  }
  if (!constant_region.data) return Fail(error, "no telemetry header (magic not found)");

  uint64_t type;
  uint64_t tag;
  uint64_t length;
  size_t offset = kTlvHeaderBytes + kHeaderPayloadBytes;
  if (!constant_region.TlvAt(offset, &type, &tag, &length) || type != kTlvTypeDescriptorLocator) {
    return Fail(error, "no descriptor locator");
  }
  const size_t descriptor_locator = offset + kTlvHeaderBytes;
  const size_t num_descriptors = length / kWordBytes;
  offset += kTlvHeaderBytes + length;
  if (!constant_region.TlvAt(offset, &type, &tag, &length) || type != kTlvTypeDatasetLocator) {
    return Fail(error, "no dataset locator");
  }
  const size_t dataset_locator = offset + kTlvHeaderBytes;
  const size_t num_datasets = length / kWordBytes;

  UaloePorts found;
  std::memset(out->counters, 0, sizeof(out->counters));
  out->generation = out->firmware_ms = 0;
  // NETPORT first: it gives the ports. A value of IFOE goes to network port 0 of its station.
  for (const int category :
       {kCategoryNetport, kCategoryPfc, kCategoryDerivedNetport, kCategoryIfoe}) {
    const std::string category_name = "category " + std::to_string(category);
    uint64_t descriptor_offset = 0;
    uint64_t dataset_offset = 0;
    if (static_cast<size_t>(category) < num_descriptors) {
      constant_region.Word(descriptor_locator + kWordBytes * category, &descriptor_offset);
    }
    if (static_cast<size_t>(category) < num_datasets) {
      constant_region.Word(dataset_locator + kWordBytes * category, &dataset_offset);
    }
    if (!dataset_offset) {  // the firmware does not deliver this category
      if (category == kCategoryNetport) {
        return Fail(error, "no NETPORT telemetry (network port counters)");
      }
      continue;
    }
    if (!constant_region.TlvAt(descriptor_offset, &type, &tag, &length) ||
        type != kTlvTypeDescriptor) {
      return Fail(error, category_name + ": no descriptor");
    }
    const size_t num_ids = length / kWordBytes;
    int column[kNumSources];  // index of each source's value in a DATA TLV, -1 if absent
    for (size_t source = 0; source < kNumSources; ++source) {
      column[source] = -1;
      if (kSources[source].category != category) continue;
      for (size_t i = 0; i < num_ids; ++i) {
        uint64_t id = 0;
        constant_region.Word(descriptor_offset + kTlvHeaderBytes + kWordBytes * i, &id);
        if (id == kSources[source].id) {
          column[source] = static_cast<int>(i);
          found.mask |= 1u << kSources[source].counter;
          break;
        }
      }
    }

    uint64_t header_generation = 0;
    uint64_t header_ms = 0;
    uint64_t footer_generation = 0;
    offset = dataset_offset;
    if (!dynamic_region.TlvAt(offset, &type, &tag, &length) || type != kTlvTypeDatasetHeader ||
        length != kDatasetHeaderPayloadBytes ||
        !dynamic_region.Word(offset + kTlvHeaderBytes, &header_generation) ||
        !dynamic_region.Word(offset + kTlvHeaderBytes + kWordBytes, &header_ms)) {
      return Fail(error, category_name + ": no dataset header");
    }
    offset += kTlvHeaderBytes + length;
    for (;;) {  // every TLV advances by at least its header, so this ends at the region's end
      if (!dynamic_region.TlvAt(offset, &type, &tag, &length)) {
        return Fail(error, category_name + ": dataset is cut off");
      }
      if (type != kTlvTypeData && type != kTlvTypeNull) break;
      if (type == kTlvTypeData) {
        const uint16_t station = (tag >> kTagStationShift) & kTagStationMask;
        const uint8_t netport = (tag >> kTagNetportShift) & kTagNetportMask;
        uint32_t port = 0;
        while (port < found.count &&
               (found.station[port] != station || found.netport[port] != netport)) {
          ++port;
        }
        if (port == found.count && category == kCategoryNetport) {
          if (found.count == kUaloeMaxPorts) {
            return Fail(error, "more network ports than supported");
          }
          found.station[port] = station;
          found.netport[port] = netport;
          ++found.count;
        }
        if (port < found.count) {
          for (size_t source = 0; source < kNumSources; ++source) {
            uint64_t value = 0;
            if (column[source] >= 0 && static_cast<size_t>(column[source]) < length / kWordBytes &&
                dynamic_region.Word(
                    offset + kTlvHeaderBytes + kWordBytes * static_cast<size_t>(column[source]),
                    &value)) {
              out->counters[port][kSources[source].counter] += value;
            }
          }
        }
      }
      offset += kTlvHeaderBytes + length;
    }
    if (type != kTlvTypeDatasetFooter || length != kDatasetFooterPayloadBytes ||
        !dynamic_region.Word(offset + kTlvHeaderBytes, &footer_generation)) {
      return Fail(error, category_name + ": no dataset footer");
    }
    if (footer_generation != header_generation ||
        (category != kCategoryNetport && header_generation != out->generation)) {
      return Fail(error, category_name + ": torn (generations differ)");
    }
    if (category == kCategoryNetport) {
      out->generation = header_generation;
      out->firmware_ms = header_ms;
    }
  }
  const uint32_t required_mask = 1u << kUaloeTxBytes | 1u << kUaloeRxBytes;
  if (found.count == 0 || (found.mask & required_mask) != required_mask) {
    return Fail(error, "no network port byte counters in the NETPORT telemetry");
  }
  *ports = found;
  return true;
}

namespace {

// Maps `size` bytes of the current snapshot; nullptr with *error set on failure.
const uint8_t* MapSnapshot(int fd, size_t size, std::string* error) {
  struct stat file_stat;
  if (fstat(fd, &file_stat) == 0 && S_ISREG(file_stat.st_mode) &&
      static_cast<size_t>(file_stat.st_size) < size) {
    *error = "telemetry snapshot: file shorter than the snapshot";  // would fault past its end
    return nullptr;
  }
  void* mapped = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    *error = std::string("mmap of the telemetry snapshot: ") + std::strerror(errno);
    return nullptr;
  }
  return static_cast<const uint8_t*>(mapped);
}

}  // namespace

bool ReadUaloeGeneration(int fd, uint64_t* generation, std::string* error) {
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const uint8_t* mapped = MapSnapshot(fd, page_size, error);
  if (!mapped) return false;
  std::memcpy(generation, mapped + kGenCountFieldOffset, sizeof(*generation));
  munmap(const_cast<uint8_t*>(mapped), page_size);
  return true;
}

bool ReadUaloeSnapshot(int fd, UaloePorts* ports, UaloeSnapshot* out, std::string* error) {
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const uint8_t* mapped = MapSnapshot(fd, page_size, error);
  if (!mapped) return false;
  // The driver only maps one page or the whole snapshot: its size is in the header.
  const uint64_t snapshot_size =
      static_cast<uint64_t>(Load<uint32_t>(mapped + kDynOffsetFieldOffset)) +
      Load<uint32_t>(mapped + kDynSizeFieldOffset);
  munmap(const_cast<uint8_t*>(mapped), page_size);
  if (snapshot_size < kSnapshotHeaderBytes) return Fail(error, "empty (telemetry not started?)");
  const size_t map_size =
      static_cast<size_t>((snapshot_size + page_size - 1) / page_size * page_size);
  mapped = MapSnapshot(fd, map_size, error);
  if (!mapped) return false;
  const bool ok = ParseUaloeSnapshot(mapped, map_size, ports, out, error);
  munmap(const_cast<uint8_t*>(mapped), map_size);
  return ok;
}

double UaloePortMaxBytesPerSecond(const UaloePorts& ports, const UaloeSnapshot& snapshot) {
  uint64_t gbps = 0;
  for (uint32_t p = 0; p < ports.count; ++p) {
    gbps = std::max(gbps, snapshot.counters[p][kUaloeLinkSpeed]);
  }
  return static_cast<double>(gbps) * 1e9 / 8;
}

// ---------------------------------------------------------------------------------------------
// GPU discovery

namespace {

// <domain>:<bus>:<device>.<function>, the name of a PCI function in sysfs ("0002:01:00.0"): hex
// digits, with the separators at fixed distances from the end.
bool IsPciFunction(const std::string& name) {
  constexpr size_t kMinLength = sizeof("0000:00:00.0") - 1;
  constexpr size_t kBusColonFromEnd = sizeof(":00:00.0") - 1;
  constexpr size_t kDeviceColonFromEnd = sizeof(":00.0") - 1;
  constexpr size_t kFunctionDotFromEnd = sizeof(".0") - 1;
  const size_t length = name.size();
  if (length < kMinLength) return false;
  const size_t bus_colon = length - kBusColonFromEnd;
  const size_t device_colon = length - kDeviceColonFromEnd;
  const size_t function_dot = length - kFunctionDotFromEnd;
  if (name[bus_colon] != ':' || name[device_colon] != ':' || name[function_dot] != '.') {
    return false;
  }
  for (size_t i = 0; i < length; ++i) {
    if (i == bus_colon || i == device_colon || i == function_dot) continue;
    if (!std::isxdigit(static_cast<unsigned char>(name[i]))) return false;
  }
  return true;
}

}  // namespace

bool DiscoverUaloeGpus(const std::string& drm_root, const std::string& dev_root,
                       std::vector<UaloeGpu>* gpus, std::string* error) {
  std::vector<std::pair<int, std::string>> cards;
  DIR* handle = opendir(drm_root.c_str());
  if (!handle) {
    *error = "cannot open " + drm_root;
    return false;
  }
  while (dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    if (IsCardName(name) &&
        access((drm_root + "/" + name + "/device/ualink/link_type").c_str(), F_OK) == 0) {
      cards.emplace_back(std::stoi(name.substr(4)), name);
    }
  }
  closedir(handle);
  std::sort(cards.begin(), cards.end());

  int next_index = 0;
  for (const auto& card : cards) {
    UaloeGpu gpu;
    gpu.card = card.second;
    char real_path[PATH_MAX];
    if (!realpath((drm_root + "/" + gpu.card + "/device").c_str(), real_path)) {
      *error = "cannot resolve " + drm_root + "/" + gpu.card + "/device";
      return false;
    }
    const std::string path = real_path;
    const std::string parent = path.substr(0, path.find_last_of('/'));
    gpu.pci = path.substr(path.find_last_of('/') + 1);
    // Not a PCI function: a compute partition. In the DPX / QPX / CPX modes every partition is a
    // card too (a platform device, amdgpu_xcp_<N>) with the ualink attributes of its GPU, but the
    // telemetry is per GPU.
    if (!IsPciFunction(gpu.pci)) continue;
    gpu.index = next_index++;
    // The functions of one PCI device are siblings named <domain>:<bus>:<device>.<function>.
    const std::string prefix = gpu.pci.substr(0, gpu.pci.find_last_of('.') + 1);
    std::vector<std::string> functions;
    if (DIR* parent_dir = opendir(parent.c_str())) {
      while (dirent* entry = readdir(parent_dir)) {
        const std::string name = entry->d_name;
        if (name != gpu.pci && name.compare(0, prefix.size(), prefix) == 0) {
          functions.push_back(name);
        }
      }
      closedir(parent_dir);
    }
    std::sort(functions.begin(), functions.end());
    for (const std::string& function : functions) {
      DIR* function_dir = opendir((parent + "/" + function).c_str());
      if (!function_dir) continue;
      while (dirent* entry = readdir(function_dir)) {
        const std::string name = entry->d_name;
        if (gpu.device_path.empty() && name.compare(0, 9, "ifoe.cfg.") == 0) {
          gpu.device_path = dev_root + "/cbl-cfg-" + name;
        }
      }
      closedir(function_dir);
    }
    if (gpu.device_path.empty()) {
      *error = gpu.card + " (" + gpu.pci + "): no ifoe.cfg device on its other PCI functions; " +
               "is the ifoe driver loaded?";
      return false;
    }
    gpus->push_back(gpu);
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// The recording file

UaloeFileHeader MakeUaloeHeader(const UaloeGpu& gpu, const UaloePorts& ports, double port_max,
                                const std::string& host, const std::string& experiment,
                                uint64_t period_ns) {
  UaloeFileHeader header;
  std::memset(&header, 0, sizeof(header));
  std::memcpy(header.magic, kUaloeMagic, sizeof(header.magic));
  header.version = kUaloeFormatVersion;
  header.record_bytes = static_cast<uint32_t>(UaloeRecordBytes(ports.count));
  header.gpu_index = gpu.index;
  header.num_ports = ports.count;
  header.num_counters = kUaloeNumCounters;
  header.counter_mask = ports.mask;
  header.port_max = port_max;
  header.period_ns = period_ns;
  CopyString(header.card, gpu.card);
  CopyString(header.pci, gpu.pci);
  CopyString(header.host, host);
  CopyString(header.experiment, experiment);
  std::copy(ports.station, ports.station + ports.count, header.station);
  std::copy(ports.netport, ports.netport + ports.count, header.netport);
  return header;
}

UaloePorts UaloePortsOf(const UaloeFileHeader& header) {
  UaloePorts ports;
  ports.count = std::min<uint32_t>(header.num_ports, kUaloeMaxPorts);
  // Only the counters the file has: an older recording ends before the newer ones.
  const uint32_t num_counters = std::min<uint32_t>(header.num_counters, kUaloeNumCounters);
  ports.mask = header.counter_mask & static_cast<uint32_t>((uint64_t{1} << num_counters) - 1);
  std::copy(header.station, header.station + ports.count, ports.station);
  std::copy(header.netport, header.netport + ports.count, ports.netport);
  return ports;
}

void UaloeRecording::Get(size_t index, UaloeRecord* out) const {
  const size_t record_words = header.record_bytes / kUaloeWordBytes;
  const uint64_t* source = words.data() + index * record_words;
  std::memcpy(static_cast<void*>(out), source, kUaloeRecordHeadWords * kUaloeWordBytes);
  // A row of the file has the first header.num_counters values of a row of the record.
  const uint64_t* row = source + kUaloeRecordHeadWords;
  for (uint32_t p = 0; p < header.num_ports; ++p, row += header.num_counters) {
    uint64_t* counters = out->snapshot.counters[p];
    std::copy(row, row + header.num_counters, counters);
    std::fill(counters + header.num_counters, counters + kUaloeNumCounters, 0);
  }
}

bool ReadUaloeRecording(const std::string& path, UaloeRecording* out, std::string* error) {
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
  UaloeFileHeader& header = out->header;
  if (file_bytes < sizeof(header)) {
    *error = path + ": shorter than the header";
    return false;
  }
  std::memcpy(&header, buf.data(), sizeof(header));
  if (std::memcmp(header.magic, kUaloeMagic, sizeof(kUaloeMagic)) != 0) {
    *error = path + ": not an xgmi-netmon UALoE recording";
    return false;
  }
  // Counters are only ever added at the end: a recording with fewer of them is an older one.
  if (header.version != kUaloeFormatVersion || header.num_ports == 0 ||
      header.num_ports > kUaloeMaxPorts ||
      header.num_counters < static_cast<uint32_t>(kUaloeMinCounters) ||
      header.record_bytes !=
          kUaloeWordBytes * (kUaloeRecordHeadWords +
                             static_cast<size_t>(header.num_ports) * header.num_counters)) {
    *error = path + ": format version " + std::to_string(header.version) + " / " +
             std::to_string(header.num_ports) + " ports x " + std::to_string(header.num_counters) +
             " counters not supported";
    return false;
  }
  if (header.num_counters > static_cast<uint32_t>(kUaloeNumCounters)) {
    *error = path + ": " + std::to_string(header.num_counters) +
             " counters per port: recorded by a newer xgmi-netmon (this one knows " +
             std::to_string(kUaloeNumCounters) + ")";
    return false;
  }
  const size_t body_bytes = file_bytes - sizeof(header);
  out->count = body_bytes / header.record_bytes;
  out->partial_bytes = body_bytes % header.record_bytes;
  out->words.resize(out->count * (header.record_bytes / kUaloeWordBytes));
  std::memcpy(out->words.data(), buf.data() + sizeof(header), out->count * header.record_bytes);
  return true;
}

// ---------------------------------------------------------------------------------------------
// The interval points

namespace {

// Which series UaloeRateCalc writes from the counters of UaloeCounter. Each row is one counter
// and the labels of its series; the series are kept and written in the order of the rows.

// Per network port: the bytes on the wire in each direction.
struct Direction {
  const char* direction;
  int counter;
};
const Direction kDirections[] = {{"tx", kUaloeTxBytes}, {"rx", kUaloeRxBytes}};

// Per GPU: the bytes of each traffic class in each direction, summed over the ports.
struct ClassDirection {
  const char* traffic_class;
  const char* direction;
  int counter;
};
const ClassDirection kClasses[] = {{"req", "tx", kUaloeReqTxBytes},
                                   {"req", "rx", kUaloeReqRxBytes},
                                   {"res", "tx", kUaloeResTxBytes},
                                   {"res", "rx", kUaloeResRxBytes}};

// Per network port: how often each kind of event happened.
struct Event {
  const char* kind;
  int counter;
};
const Event kEvents[] = {{"fec_corrected", kUaloeFecCorrected},
                         {"fec_uncorrected", kUaloeFecUncorrected},
                         {"rx_dropped", kUaloeRxDropped},
                         {"tx_pause", kUaloeTxPause},
                         {"rx_pause", kUaloeRxPause},
                         {"tx_xoff", kUaloeTxXoff},
                         {"rx_xoff", kUaloeRxXoff}};

// Per station: in how many clock cycles data waited in it, by kind. A station's counters are in
// the row of its network port 0.
struct StationCycles {
  const char* kind;
  int counter;
};
const StationCycles kStationCycles[] = {{"tx_write_data_full", kUaloeTxWriteDataFullCycles},
                                        {"tx_read_data_full", kUaloeTxReadDataFullCycles},
                                        {"tx_valid", kUaloeTxValidCycles},
                                        {"tx_stall", kUaloeTxStallCycles},
                                        {"rx_request_stall", kUaloeRxRequestStallCycles},
                                        {"rx_response_stall", kUaloeRxResponseStallCycles},
                                        {"rx_request_held", kUaloeRxRequestHeldCycles},
                                        {"rx_response_held", kUaloeRxResponseHeldCycles}};

// The buffers of a station whose full and empty cycles the firmware counts. One that is not in
// use is empty in every cycle: its full + empty cycles are all cycles of the interval.
struct StationBuffer {
  int full;
  int empty;
};
const StationBuffer kStationBuffers[] = {
    {kUaloeTxWriteDataFullCycles, kUaloeTxWriteDataEmptyCycles},
    {kUaloeTxReadDataFullCycles, kUaloeTxReadDataEmptyCycles}};

}  // namespace

UaloeRateCalc::UaloeRateCalc(const std::string& experiment, const std::string& host, int gpu_index,
                             const UaloePorts& ports, double port_max)
    : ports_(ports), port_max_(port_max), port_series_(ports.count) {
  const std::string common_labels = ",\"experiment\":" + JsonString(experiment) +
                                    ",\"host\":" + JsonString(host) + ",\"gpu\":\"" +
                                    std::to_string(gpu_index) + "\"";
  auto series_head = [&common_labels](const char* name, const std::string& labels) {
    return std::string("{\"metric\":{\"__name__\":\"") + name + "\"" + common_labels + labels +
           "},\"values\":[";
  };
  auto delivered = [&ports](int counter) { return (ports.mask >> counter & 1) != 0; };
  // The per-GPU series also carries the capacity (number of ports and the per-direction speed
  // of one port), so dashboards draw reference lines without assuming a GPU model.
  interval_series_.head = series_head(
      "ualoe_interval_seconds",
      ",\"ports\":\"" + std::to_string(ports.count) + "\",\"port_max_bytes_per_second\":\"" +
          std::to_string(static_cast<unsigned long long>(port_max)) + "\"");
  class_series_.resize(std::size(kClasses));
  for (size_t i = 0; i < std::size(kClasses); ++i) {
    const ClassDirection& row = kClasses[i];
    if (!delivered(row.counter)) continue;
    const std::string labels =
        std::string(",\"class\":\"") + row.traffic_class + "\",\"dir\":\"" + row.direction + "\"";
    class_series_[i].bytes.head = series_head("ualoe_class_bytes", labels);
    class_series_[i].rate.head = series_head("ualoe_class_rate_bytes_per_second", labels);
  }
  for (uint32_t p = 0; p < ports.count; ++p) {
    const std::string port_labels = ",\"station\":\"" + std::to_string(ports.station[p]) +
                                    "\",\"netport\":\"" + std::to_string(ports.netport[p]) + "\"";
    port_series_[p].traffic.resize(std::size(kDirections));
    for (size_t i = 0; i < std::size(kDirections); ++i) {
      const std::string labels = port_labels + ",\"dir\":\"" + kDirections[i].direction + "\"";
      port_series_[p].traffic[i].bytes.head = series_head("ualoe_bytes", labels);
      port_series_[p].traffic[i].rate.head = series_head("ualoe_rate_bytes_per_second", labels);
    }
    port_series_[p].events.resize(std::size(kEvents));
    for (size_t i = 0; i < std::size(kEvents); ++i) {
      if (!delivered(kEvents[i].counter)) continue;
      port_series_[p].events[i].head =
          series_head("ualoe_events", port_labels + ",\"kind\":\"" + kEvents[i].kind + "\"");
    }
    if (delivered(kUaloeTxXoffDelay)) {
      port_series_[p].xoff_delay.head = series_head("ualoe_xoff_delay", port_labels);
    }
    if (delivered(kUaloeLinkStatus)) {
      port_series_[p].status.head = series_head("ualoe_port_status", port_labels);
    }
    // What the station counts: once per station, at its network port 0.
    port_series_[p].station_cycles.resize(std::size(kStationCycles));
    if (ports.netport[p] != 0) continue;
    const std::string station_labels = ",\"station\":\"" + std::to_string(ports.station[p]) + "\"";
    for (size_t i = 0; i < std::size(kStationCycles); ++i) {
      if (!delivered(kStationCycles[i].counter)) continue;
      port_series_[p].station_cycles[i].head = series_head(
          "ualoe_station_cycles", station_labels + ",\"kind\":\"" + kStationCycles[i].kind + "\"");
    }
    for (const StationBuffer& buffer : kStationBuffers) {
      if (!delivered(buffer.full) || !delivered(buffer.empty)) continue;
      port_series_[p].station_interval_cycles.head =
          series_head("ualoe_station_interval_cycles", station_labels);
    }
  }
}

void UaloeRateCalc::AddPoint(Series* series, const char* value, const char* timestamp) {
  if (series->head.empty()) return;
  if (!series->values.empty()) {
    series->values += ',';
    series->timestamps += ',';
  }
  series->values += value;
  series->timestamps += timestamp;
  ++pending_;
  ++stats_.points;
}

void UaloeRateCalc::Add(const UaloeRecord& record) {
  const size_t row_bytes = kUaloeNumCounters * kUaloeWordBytes;
  auto keep_as_previous = [&] {
    previous_.resize(static_cast<size_t>(ports_.count) * kUaloeNumCounters);
    std::memcpy(previous_.data(), record.snapshot.counters, ports_.count * row_bytes);
    previous_ms_ = record.snapshot.firmware_ms;
    have_previous_ = true;
  };
  if (!have_previous_) {
    keep_as_previous();
    return;
  }
  if (record.snapshot.firmware_ms <= previous_ms_) {
    ++stats_.stale;
    // The timestamp went back (firmware restart): new baseline.
    if (record.snapshot.firmware_ms < previous_ms_) keep_as_previous();
    return;
  }
  const double dt =
      static_cast<double>(record.snapshot.firmware_ms - previous_ms_) * kUaloeFirmwareTickSeconds;
  char timestamp[24];
  char value[40];
  std::snprintf(timestamp, sizeof(timestamp), "%llu",
                static_cast<unsigned long long>(record.real_ns / kNsPerMs));
  ++stats_.intervals;
  std::snprintf(value, sizeof(value), "%.9f", dt);
  AddPoint(&interval_series_, value, timestamp);

  // The delta of a cumulative counter; false if it went down.
  auto difference = [&](uint32_t port_index, int counter, unsigned long long* out) {
    const uint64_t current = record.snapshot.counters[port_index][counter];
    const uint64_t previous = previous_[port_index * kUaloeNumCounters + counter];
    if (current < previous) return false;
    *out = current - previous;
    return true;
  };
  // ... and a decrease is counted: once per counter and interval.
  auto delta = [&](uint32_t port_index, int counter, unsigned long long* out) {
    if (difference(port_index, counter, out)) return true;
    ++stats_.decreases;
    return false;
  };
  auto add_points = [&](BytesAndRate* series, unsigned long long amount) {
    std::snprintf(value, sizeof(value), "%llu", amount);
    AddPoint(&series->bytes, value, timestamp);
    std::snprintf(value, sizeof(value), "%.6g", static_cast<double>(amount) / dt);
    AddPoint(&series->rate, value, timestamp);
  };
  for (uint32_t p = 0; p < ports_.count; ++p) {
    PortSeries& port = port_series_[p];
    unsigned long long amount = 0;
    for (size_t i = 0; i < std::size(kDirections); ++i) {
      if (!delta(p, kDirections[i].counter, &amount)) continue;
      if (port_max_ > 0 && static_cast<double>(amount) / dt > kImplausibleFactor * port_max_) {
        ++stats_.implausible;
        continue;
      }
      add_points(&port.traffic[i], amount);
    }
    for (size_t i = 0; i < std::size(kEvents); ++i) {
      if (port.events[i].head.empty() || !delta(p, kEvents[i].counter, &amount)) continue;
      std::snprintf(value, sizeof(value), "%llu", amount);
      AddPoint(&port.events[i], value, timestamp);
    }
    if (!port.xoff_delay.head.empty() && delta(p, kUaloeTxXoffDelay, &amount)) {
      std::snprintf(value, sizeof(value), "%llu", amount);
      AddPoint(&port.xoff_delay, value, timestamp);
    }
    const unsigned long long status = record.snapshot.counters[p][kUaloeLinkStatus];
    std::snprintf(value, sizeof(value), "%llu", status);
    AddPoint(&port.status, value, timestamp);
    for (size_t i = 0; i < std::size(kStationCycles); ++i) {
      if (port.station_cycles[i].head.empty() || !delta(p, kStationCycles[i].counter, &amount)) {
        continue;
      }
      std::snprintf(value, sizeof(value), "%llu", amount);
      AddPoint(&port.station_cycles[i], value, timestamp);
    }
    if (port.station_interval_cycles.head.empty()) continue;
    // All cycles of the interval: the most that a buffer was full or empty in.
    unsigned long long cycles = 0;
    bool known = true;
    for (const StationBuffer& buffer : kStationBuffers) {
      const uint32_t both = 1u << buffer.full | 1u << buffer.empty;
      if ((ports_.mask & both) != both) continue;
      unsigned long long full = 0;
      unsigned long long empty = 0;
      // A decrease of the full cycles is already counted: they are a series of their own.
      const bool full_known = difference(p, buffer.full, &full);
      const bool empty_known = delta(p, buffer.empty, &empty);
      known = known && full_known && empty_known;
      cycles = std::max(cycles, full + empty);
    }
    if (!known) continue;
    std::snprintf(value, sizeof(value), "%llu", cycles);
    AddPoint(&port.station_interval_cycles, value, timestamp);
  }
  for (size_t i = 0; i < std::size(kClasses); ++i) {
    if (class_series_[i].bytes.head.empty()) continue;
    unsigned long long total = 0;
    unsigned long long amount = 0;
    bool ok = true;
    for (uint32_t p = 0; p < ports_.count && ok; ++p) {
      ok = delta(p, kClasses[i].counter, &amount);
      total += amount;
    }
    if (ok) add_points(&class_series_[i], total);
  }
  keep_as_previous();
}

void UaloeRateCalc::Flush(std::string* out) {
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
  for (BytesAndRate& pair : class_series_) {
    emit(&pair.bytes);
    emit(&pair.rate);
  }
  for (PortSeries& port : port_series_) {
    for (BytesAndRate& pair : port.traffic) {
      emit(&pair.bytes);
      emit(&pair.rate);
    }
    for (Series& series : port.events) emit(&series);
    emit(&port.xoff_delay);
    emit(&port.status);
    for (Series& series : port.station_cycles) emit(&series);
    emit(&port.station_interval_cycles);
  }
  pending_ = 0;
}

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon record`

namespace {

// How often to look for a new snapshot: 50 ms.
constexpr uint64_t kUaloeDefaultPeriodNs = 50000000;
// ~1 minute at one snapshot per second (32 KiB per record).
constexpr size_t kUaloeRingRecords = 64;

struct UaloeSamplerStats {
  uint64_t polls = 0;             // looks at the generation count
  uint64_t snapshots = 0;         // ... that found a new generation and read its snapshot
  uint64_t read_errors = 0;       // ... where reading the count or the snapshot failed
  uint64_t missed_snapshots = 0;  // generations between two recorded snapshots
  uint64_t write_drops = 0;       // records the full write ring did not take
  uint64_t push_drops = 0;        // records the full push ring did not take
  uint64_t max_interval_ms = 0;   // the longest firmware time between two recorded snapshots
  std::string last_error;         // written by the sampler, read after it stopped
};

struct UaloeStream {
  UaloeGpu gpu;
  UaloePorts ports;
  double port_max = 0;
  int device_fd = -1;
  int output_fd = -1;
  std::string file_name;
  std::unique_ptr<SpscRing<UaloeRecord>> write_ring;
  std::unique_ptr<SpscRing<UaloeRecord>> push_ring;  // null without --push
  UaloeSamplerStats stats;
};

void UaloeSamplerMain(std::vector<UaloeStream>* streams, uint64_t first_ns, uint64_t period_ns,
                      uint64_t* late_rounds, const std::atomic<bool>* stop) {
  const size_t num_streams = streams->size();
  std::vector<uint64_t> last_generation(num_streams, 0);
  std::vector<uint64_t> last_firmware_ms(num_streams, 0);
  std::vector<bool> have_last(num_streams, false);
  auto record = std::make_unique<UaloeRecord>();
  uint64_t deadline_ns = first_ns;
  while (!stop->load(std::memory_order_relaxed)) {
    timespec wake_time{static_cast<time_t>(deadline_ns / kNsPerSecond),
                       static_cast<long>(deadline_ns % kNsPerSecond)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake_time, nullptr) == EINTR) {
      // A signal interrupted the sleep: sleep on until the deadline.
    }
    const uint64_t woke_ns = NowNs(CLOCK_MONOTONIC);
    if (woke_ns >= deadline_ns + period_ns) {  // overslept: skip the grid points already past
      ++*late_rounds;
      deadline_ns += (woke_ns - deadline_ns) / period_ns * period_ns;
    }
    deadline_ns += period_ns;
    for (size_t i = 0; i < num_streams; ++i) {
      UaloeStream& stream = (*streams)[i];
      UaloeSamplerStats& stats = stream.stats;
      std::string error;
      uint64_t generation = 0;
      ++stats.polls;
      const uint64_t before_ns = NowNs(CLOCK_MONOTONIC);
      record->real_ns = NowNs(CLOCK_REALTIME);
      record->t0_mono_ns = NowNs(CLOCK_MONOTONIC);
      record->real_err_ns = record->t0_mono_ns - before_ns;
      if (!ReadUaloeGeneration(stream.device_fd, &generation, &error)) {
        ++stats.read_errors;
        stats.last_error = error;
        continue;
      }
      if (have_last[i] && generation == last_generation[i]) continue;
      UaloePorts ports;
      const bool ok = ReadUaloeSnapshot(stream.device_fd, &ports, &record->snapshot, &error);
      record->t1_mono_ns = NowNs(CLOCK_MONOTONIC);
      // A torn snapshot is read again at the next poll.
      if (!ok || !SameUaloePorts(ports, stream.ports)) {
        ++stats.read_errors;
        stats.last_error = ok ? "the network ports changed while recording" : error;
        continue;
      }
      if (have_last[i] && record->snapshot.generation == last_generation[i]) continue;
      if (have_last[i] && record->snapshot.generation > last_generation[i]) {
        stats.missed_snapshots += record->snapshot.generation - last_generation[i] - 1;
        if (record->snapshot.firmware_ms > last_firmware_ms[i]) {
          stats.max_interval_ms =
              std::max(stats.max_interval_ms, record->snapshot.firmware_ms - last_firmware_ms[i]);
        }
      }
      last_generation[i] = record->snapshot.generation;
      last_firmware_ms[i] = record->snapshot.firmware_ms;
      have_last[i] = true;
      ++stats.snapshots;
      if (!stream.write_ring->Push(*record)) ++stats.write_drops;
      if (stream.push_ring && !stream.push_ring->Push(*record)) ++stats.push_drops;
    }
  }
}

// Drains the write rings every kWriterPeriodMs; after `stop` it drains once more and returns.
void UaloeWriterMain(std::vector<UaloeStream>* streams, const std::atomic<bool>* stop,
                     std::atomic<bool>* write_failed, std::string* write_error) {
  auto record = std::make_unique<UaloeRecord>();
  for (;;) {
    const bool stopping = stop->load(std::memory_order_acquire);
    for (UaloeStream& stream : *streams) {
      while (stream.write_ring->PopMany(record.get(), 1) > 0) {
        std::string error;
        if (!WriteAll(stream.output_fd, record.get(), UaloeRecordBytes(stream.ports.count),
                      &error)) {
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

void UaloePushMain(std::vector<UaloeStream>* streams, const Url& url, const std::string& experiment,
                   const std::string& host, const std::atomic<bool>* stop, PushStats* push_stats) {
  std::vector<UaloeRateCalc> calcs;
  for (UaloeStream& stream : *streams) {
    calcs.emplace_back(experiment, host, stream.gpu.index, stream.ports, stream.port_max);
  }
  auto record = std::make_unique<UaloeRecord>();
  std::string body;
  uint64_t last_warn_ns = 0;
  for (;;) {
    const bool stopping = stop->load(std::memory_order_acquire);
    body.clear();
    uint64_t points = 0;
    for (size_t i = 0; i < streams->size(); ++i) {
      while ((*streams)[i].push_ring->PopMany(record.get(), 1) > 0) calcs[i].Add(*record);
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
  for (const UaloeRateCalc& calc : calcs) {
    push_stats->rates.intervals += calc.stats().intervals;
    push_stats->rates.stale += calc.stats().stale;
    push_stats->rates.decreases += calc.stats().decreases;
    push_stats->rates.implausible += calc.stats().implausible;
  }
}

struct UaloeMeta {
  std::string status;
  std::string push_url;
  std::string error;
  uint64_t period_ns = 0;
  uint64_t start_real_ns = 0;
  uint64_t end_real_ns = 0;
  uint64_t late_rounds = 0;  // wake-ups of the sampler a period or more after their grid point
  double cpu_user_s = 0;
  double cpu_sys_s = 0;
  PushStats push_stats;
};

bool WriteUaloeMeta(const RecordTarget& target, const UaloeMeta& meta,
                    const std::vector<UaloeStream>& streams, std::string* error) {
  std::string json = "{\n";
  json += "  \"tool\": \"xgmi-netmon\",\n  \"version\": \"" XGMI_NETMON_VERSION "\",\n";
  json += "  \"links\": \"ualoe\",\n";
  json += "  \"status\": " + JsonString(meta.status) + ",\n";
  json += "  \"host\": " + JsonString(target.host) +
          ",\n  \"experiment\": " + JsonString(target.experiment) + ",\n";
  json += "  \"period_ns\": " + std::to_string(meta.period_ns) + ",\n";
  json += "  \"start_real_ns\": " + std::to_string(meta.start_real_ns) + ",\n";
  json += "  \"end_real_ns\": " + std::to_string(meta.end_real_ns) + ",\n";
  json +=
      "  \"record_fields\": [\"t0_mono_ns\", \"t1_mono_ns\", \"real_ns\", \"real_err_ns\", "
      "\"gen\", \"firmware_ms\"],\n";
  json += "  \"port_fields\": [";
  for (int counter = 0; counter < kUaloeNumCounters; ++counter) {
    json += std::string(counter ? ", " : "") + "\"" + kUaloeCounterNames[counter] + "\"";
  }
  json += "],\n  \"gpus\": [\n";
  for (size_t i = 0; i < streams.size(); ++i) {
    const UaloeStream& stream = streams[i];
    const UaloeSamplerStats& stats = stream.stats;
    json +=
        "    {\"gpu\": " + std::to_string(stream.gpu.index) +
        ", \"card\": " + JsonString(stream.gpu.card) + ", \"pci\": " + JsonString(stream.gpu.pci) +
        ", \"device\": " + JsonString(stream.gpu.device_path) +
        ", \"file\": " + JsonString(stream.file_name) +
        ", \"ports\": " + std::to_string(stream.ports.count) + ", \"port_max_bytes_per_second\": " +
        std::to_string(static_cast<uint64_t>(stream.port_max)) +
        ", \"counter_mask\": " + std::to_string(stream.ports.mask) +
        ", \"polls\": " + std::to_string(stats.polls) +
        ", \"snapshots\": " + std::to_string(stats.snapshots) +
        ", \"missed_snapshots\": " + std::to_string(stats.missed_snapshots) +
        ", \"max_interval_ms\": " + std::to_string(stats.max_interval_ms) +
        ", \"read_errors\": " + std::to_string(stats.read_errors) +
        ", \"last_read_error\": " + JsonString(stats.last_error) +
        ", \"write_ring_drops\": " + std::to_string(stats.write_drops) +
        ", \"push_ring_drops\": " + std::to_string(stats.push_drops) + "}" +
        (i + 1 < streams.size() ? ",\n" : "\n");
  }
  json += "  ],\n";
  json += "  \"late_rounds\": " + std::to_string(meta.late_rounds) + ",\n";
  if (target.push) json += PushStatsJson(meta.push_url, meta.push_stats);
  json += "  \"cpu_user_s\": " + std::to_string(meta.cpu_user_s) +
          ",\n  \"cpu_sys_s\": " + std::to_string(meta.cpu_sys_s) + ",\n";
  json += "  \"error\": " + JsonString(meta.error) + "\n}\n";
  return WriteMetaFile(target.dir, json, error);
}

// When root through sudo: becomes the user who ran sudo again (with that user's groups), so the
// output belongs to them. Call it after opening what needs root and before starting any thread.
// Does nothing otherwise. Returns false with *error set if the privileges could not be dropped.
bool DropSudoPrivileges(std::string* error) {
  const char* sudo_uid = getenv("SUDO_UID");
  const char* sudo_gid = getenv("SUDO_GID");
  if (geteuid() != 0 || !sudo_uid || !sudo_gid) return true;
  char* end = nullptr;
  const uid_t uid = static_cast<uid_t>(std::strtoul(sudo_uid, &end, 10));
  if (*sudo_uid == 0 || *end != 0 || uid == 0) return true;  // sudo run by root: nothing to drop to
  const gid_t gid = static_cast<gid_t>(std::strtoul(sudo_gid, &end, 10));
  if (*sudo_gid == 0 || *end != 0) return true;
  const passwd* user = getpwuid(uid);
  const int groups_rc = user ? initgroups(user->pw_name, gid) : setgroups(0, nullptr);
  if (groups_rc != 0 || setgid(gid) != 0 || setuid(uid) != 0) {
    *error = std::string("cannot drop root to uid ") + sudo_uid + ": " + std::strerror(errno);
    return false;
  }
  if (setuid(0) == 0) {
    *error = "root could be regained after dropping it";
    return false;
  }
  std::fprintf(stderr, "opened the devices as root; continuing as uid %s (the user who ran sudo)\n",
               sudo_uid);
  return true;
}

}  // namespace

int RunUaloeRecord(const RecordOptions& options, const std::vector<UaloeGpu>& gpus) {
  // Everything that needs root comes first: open the devices and read one snapshot of each.
  std::string error;
  std::vector<UaloeStream> streams(gpus.size());
  auto snapshot = std::make_unique<UaloeSnapshot>();
  for (size_t i = 0; i < gpus.size(); ++i) {
    UaloeStream& stream = streams[i];
    stream.gpu = gpus[i];
    stream.device_fd = open(stream.gpu.device_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (stream.device_fd < 0) {
      const bool denied = errno == EACCES || errno == EPERM;
      std::fprintf(stderr, "error: open %s: %s%s\n", stream.gpu.device_path.c_str(),
                   std::strerror(errno),
                   denied ? "\nThe telemetry of UALoE GPUs is root only: run the recorder through "
                            "sudo (it gives up root once the devices are open)."
                          : "");
      return 1;
    }
    if (!ReadUaloeSnapshot(stream.device_fd, &stream.ports, snapshot.get(), &error)) {
      std::fprintf(stderr, "error: %s: %s\n", stream.gpu.device_path.c_str(), error.c_str());
      return 1;
    }
    stream.port_max = UaloePortMaxBytesPerSecond(stream.ports, *snapshot);
  }
  if (options.drop_sudo_privileges && !DropSudoPrivileges(&error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }

  RecordTarget target;
  if (!PrepareRecording(options, &target)) return 1;
  const uint64_t period_ns = options.period_ns ? options.period_ns : kUaloeDefaultPeriodNs;
  for (UaloeStream& stream : streams) {
    stream.file_name = "xgmi_ualoe_gpu" + std::to_string(stream.gpu.index) + ".bin";
    stream.output_fd = open((target.dir + "/" + stream.file_name).c_str(),
                            O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (stream.output_fd < 0) {
      std::fprintf(stderr, "error: open %s: %s\n", stream.file_name.c_str(), std::strerror(errno));
      return 1;
    }
    const UaloeFileHeader header = MakeUaloeHeader(stream.gpu, stream.ports, stream.port_max,
                                                   target.host, target.experiment, period_ns);
    if (!WriteAll(stream.output_fd, &header, sizeof(header), &error)) {
      std::fprintf(stderr, "error: %s: %s\n", stream.file_name.c_str(), error.c_str());
      return 1;
    }
    stream.write_ring = std::make_unique<SpscRing<UaloeRecord>>(kUaloeRingRecords);
    if (target.push) stream.push_ring = std::make_unique<SpscRing<UaloeRecord>>(kUaloeRingRecords);
  }

  UaloeMeta meta;
  meta.status = "running";
  meta.period_ns = period_ns;
  meta.push_url = options.push_url;
  meta.start_real_ns = NowNs(CLOCK_REALTIME);
  if (!WriteUaloeMeta(target, meta, streams, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  InstallStopHandlers();

  // First grid point a little ahead, so the sampler thread is waiting when it comes.
  const uint64_t mono_ns = NowNs(CLOCK_MONOTONIC);
  const uint64_t real_ns = NowNs(CLOCK_REALTIME);
  const uint64_t first_real_ns = (real_ns / period_ns + 1) * period_ns + period_ns;
  const uint64_t first_ns = mono_ns + (first_real_ns - real_ns);

  std::atomic<bool> stop_sampler{false};
  std::atomic<bool> stop_writer{false};
  std::atomic<bool> stop_push{false};
  std::atomic<bool> write_failed{false};
  std::string write_error;
  PushStats push_stats;
  std::thread sampler(UaloeSamplerMain, &streams, first_ns, period_ns, &meta.late_rounds,
                      &stop_sampler);
  std::thread writer(UaloeWriterMain, &streams, &stop_writer, &write_failed, &write_error);
  std::thread pusher;
  if (target.push) {
    pusher = std::thread(UaloePushMain, &streams, target.url, target.experiment, target.host,
                         &stop_push, &push_stats);
  }

  std::fprintf(stderr,
               "recording %zu UALoE GPUs (%u network ports each, one snapshot per second) into %s "
               "(experiment \"%s\", host \"%s\", polling every %.3g ms)%s%s; %s\n",
               streams.size(), streams[0].ports.count, target.dir.c_str(),
               target.experiment.c_str(), target.host.c_str(), period_ns * 1e-6,
               target.push ? ", pushing to " : "", target.push ? options.push_url.c_str() : "",
               options.duration_s > 0 ? "stops after the duration or on Ctrl-C" : "Ctrl-C stops");
  const uint64_t end_mono_ns =
      options.duration_s > 0 ? mono_ns + static_cast<uint64_t>(options.duration_s * kNsPerSecond)
                             : 0;
  while (!StopRequested() && !write_failed.load() &&
         (end_mono_ns == 0 || NowNs(CLOCK_MONOTONIC) < end_mono_ns)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(kStopPollMs));
  }

  stop_sampler.store(true);
  sampler.join();
  stop_writer.store(true, std::memory_order_release);
  writer.join();
  if (target.push) {
    stop_push.store(true, std::memory_order_release);
    pusher.join();
  }
  for (UaloeStream& stream : streams) {
    close(stream.device_fd);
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
  if (!WriteUaloeMeta(target, meta, streams, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
  }

  const double elapsed_s = (meta.end_real_ns - meta.start_real_ns) * 1e-9;
  std::fprintf(stderr, "%-4s %6s %10s %8s %8s %8s %12s %8s\n", "gpu", "ports", "snapshots", "per s",
               "missed", "max ms", "read errors", "dropped");
  for (const UaloeStream& stream : streams) {
    const UaloeSamplerStats& stats = stream.stats;
    std::fprintf(stderr, "%-4d %6u %10llu %8.2f %8llu %8llu %12llu %8llu\n", stream.gpu.index,
                 stream.ports.count, static_cast<unsigned long long>(stats.snapshots),
                 stats.snapshots / elapsed_s,
                 static_cast<unsigned long long>(stats.missed_snapshots),
                 static_cast<unsigned long long>(stats.max_interval_ms),
                 static_cast<unsigned long long>(stats.read_errors),
                 static_cast<unsigned long long>(stats.write_drops + stats.push_drops));
    if (stats.read_errors) {
      std::fprintf(stderr, "     last read error: %s\n", stats.last_error.c_str());
    }
  }
  std::fprintf(stderr, "cpu: user %.2f s, sys %.2f s over %.1f s\n", meta.cpu_user_s,
               meta.cpu_sys_s, elapsed_s);
  if (target.push) {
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
