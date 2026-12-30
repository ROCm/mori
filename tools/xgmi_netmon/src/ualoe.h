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
// MI455X-class GPUs: the scale-up links are UALoE, not XGMI. This is their part of xgmi-netmon:
// the firmware telemetry snapshot (where the counters are; what gpu_metrics is for XGMI GPUs),
// GPU discovery, the recording file, the interval points and `xgmi-netmon record`. xgmi.h has
// the same five sections for the GPUs with XGMI links.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "netmon.h"

namespace mori::xgmi_netmon {

// ---------------------------------------------------------------------------------------------
// Firmware telemetry of the UALoE scale-up links of MI455X-class GPUs (each GPU's IFoE function).
//
// These GPUs have no per-link XGMI counters in gpu_metrics. The link counters come from the IFoE
// firmware instead: it delivers a telemetry snapshot to the ifoe driver once per second, and
// mmap() of /dev/cbl-cfg-ifoe.cfg.<K> (root only, read-only) returns the snapshot that is current
// at that moment. All words are little-endian u64 unless noted:
//   header   gen_count u64, then u32 const_offset, const_size, dyn_offset, dyn_size
//   const    one page (host buffer descriptor), then TLVs: HEADER (magic, version, total length),
//            DESC_LOCATOR (per category the offset of its DESC), DATASET_LOCATOR (per category the
//            offset of its dataset in the dynamic region; 0: not delivered), and per category a
//            DESC: the counter ids, in the order of the values
//   dynamic  one page, then per category DATASET_HDR (gen_count, timestamp in ms), one DATA TLV
//            per instance (the values), DATASET_FTR (gen_count)
// A TLV is tag, length (bytes after these two words), payload. Tag bits 56-63: TLV type, 48-55:
// category, 36-47: station, 32-35: network port within the station. Offsets in the locators count
// from the end of the region's first page.
//
// xgmi-netmon reads three categories that have one instance per network port: NETPORT (the MAC
// counters), PFC (the request and response queues) and DERIVED_NETPORT (link status and speed),
// and IFOE, which has one instance per station (the data path between the GPU and the station's
// ports). The layout is found from the snapshot itself; counters the firmware does not deliver
// read as 0 and are left out of UaloePorts::mask.

constexpr int kUaloeMaxPorts = 144;  // the driver's maximum: 36 stations x 4 network ports

// The per-port values xgmi-netmon records, in record order: cumulative but for the two gauges.
// New ones are only ever added at the end, so an older recording holds the first of them.
enum UaloeCounter : int {
  kUaloeTxBytes = 0,     // bytes sent on the wire (headers included)
  kUaloeRxBytes,         // bytes received
  kUaloeTxPackets,       // packets sent
  kUaloeRxPackets,       // packets received
  kUaloeReqTxBytes,      // request queue: writes and read requests sent
  kUaloeReqRxBytes,      // ... and received
  kUaloeResTxBytes,      // response queue: read data and write acknowledgements sent
  kUaloeResRxBytes,      // ... and received
  kUaloeFecCorrected,    // received FEC codewords that were corrected
  kUaloeFecUncorrected,  // received FEC codewords that could not be corrected
  kUaloeRxDropped,       // received packets dropped
  kUaloeTxPause,         // pause frames sent (802.3x and per-priority)
  kUaloeRxPause,         // pause frames received
  kUaloeLinkStatus,      // gauge: 0 = link up and no fault, else the firmware's fault flags
  kUaloeLinkSpeed,       // gauge: Gbps
  // Where data waited in a station, in cycles of the station's clock. A station counts these for
  // its two ports together: they are in the row of its network port 0, and 0 in the other rows.
  // First in each comment: the firmware's name, after IFOE_TELEM_ID_IFOE_ in ifoe_telemetry.h of
  // the ifoe driver.
  kUaloeTxWriteDataFullCycles,   // SDP_TX_PACK_ORIG_DATA_EB_FULL: the buffer that takes the data
                                 // the GPU writes to its peers was full, so the GPU had to wait
  kUaloeTxWriteDataEmptyCycles,  // SDP_TX_PACK_ORIG_DATA_EB_EMPTY: ... was empty
  kUaloeTxReadDataFullCycles,    // SDP_TX_PACK_RD_RSP_EB_FULL: the buffer that takes the data the
                                 // peers read from the GPU was full
  kUaloeTxReadDataEmptyCycles,   // SDP_TX_PACK_RD_RSP_EB_EMPTY: ... was empty
  kUaloeTxValidCycles,           // TX_ENCAP_VALID_EGRESS_XRSEC: a beat of data (up to 64 bytes)
                                 // went on towards the ports
  kUaloeTxStallCycles,           // TX_ENCAP_STALL_EGRESS_XRSEC: ... was ready and not taken
  kUaloeRxRequestStallCycles,    // SDP_RX_UNPACK_REQ_CYCLES_STALLED: received requests (writes
                                 // and read requests) waited to go on to the GPU
  kUaloeRxResponseStallCycles,   // SDP_RX_UNPACK_RSP_CYCLES_STALLED: received responses (read
                                 // data and write acknowledgements) waited
  kUaloeRxRequestHeldCycles,     // SDP_RX_UNPACK_REQ_CYCLES_STALLED_CNT: received requests were
                                 // held because the GPU did not take them
  kUaloeRxResponseHeldCycles,    // SDP_RX_UNPACK_RSP_CYCLES_STALLED_CNT: ... responses
  // Flow control of a network port: its request queue and its response queue together. First:
  // the firmware's name after IFOE_TELEM_ID_PFC_, for REQ_Q and for RES_Q.
  kUaloeTxXoff,       // *_TX_XOFF_TOTAL: "count of time XOFF was applied" to what the port sends
  kUaloeRxXoff,       // *_RX_XOFF_TOTAL: ... to what it receives
  kUaloeTxXoffDelay,  // *_TX_DELAY_TOTAL: "amount of time a packet transmission was delayed due
                      // to XOFF"; the firmware's header does not give the unit
  kUaloeNumCounters
};
static_assert(kUaloeNumCounters <= 32, "UaloePorts::mask has one bit per counter");
// Their names in `port_fields` of xgmi_meta.json.
extern const char* const kUaloeCounterNames[kUaloeNumCounters];
// The fewest a recording has: those there were before the counters of where data waited.
constexpr int kUaloeMinCounters = kUaloeLinkSpeed + 1;

// The network ports of one GPU, in the order of the NETPORT dataset.
struct UaloePorts {
  uint32_t count = 0;
  uint32_t mask = 0;  // bit i: the firmware delivers counter i
  uint16_t station[kUaloeMaxPorts] = {};
  uint8_t netport[kUaloeMaxPorts] = {};  // index within the station
};
bool SameUaloePorts(const UaloePorts& first, const UaloePorts& second);

// The firmware timestamp of a snapshot counts ms.
constexpr double kUaloeFirmwareTickSeconds = 1e-3;

struct UaloeSnapshot {
  uint64_t generation = 0;   // +1 per snapshot the firmware delivered
  uint64_t firmware_ms = 0;  // firmware timestamp of the snapshot, ms
  // One row per network port: rows 0 .. ports.count - 1 are valid.
  uint64_t counters[kUaloeMaxPorts][kUaloeNumCounters];
};

// Parses a whole snapshot. Returns false with *error set if it is malformed, has no NETPORT byte
// counters, or is torn (a dataset whose header and footer generation differ).
bool ParseUaloeSnapshot(const uint8_t* data, size_t size, UaloePorts* ports, UaloeSnapshot* out,
                        std::string* error);

// `fd`: an open /dev/cbl-cfg-ifoe.cfg.<K> (or, in tests, a file holding a snapshot).
// Generation count of the current snapshot; maps only its first page.
bool ReadUaloeGeneration(int fd, uint64_t* generation, std::string* error);
// Maps and parses the current snapshot.
bool ReadUaloeSnapshot(int fd, UaloePorts* ports, UaloeSnapshot* out, std::string* error);

// Bytes per second per direction of one port: the highest link speed among the ports; 0 if the
// firmware does not deliver the speed.
double UaloePortMaxBytesPerSecond(const UaloePorts& ports, const UaloeSnapshot& snapshot);

// ---------------------------------------------------------------------------------------------
// GPU discovery: the cards with UALoE links under /sys/class/drm and their telemetry devices.

// A GPU whose scale-up links are UALoE (MI455X class): no XGMI ports; the link counters come from
// the telemetry of its IFoE function.
struct UaloeGpu {
  int index = 0;            // position in card order
  std::string card;         // "card9"
  std::string pci;          // "0002:01:00.0"
  std::string device_path;  // /dev/cbl-cfg-ifoe.cfg.<K>
};

// Lists the GPUs below `drm_root`: the cards with device/ualink/link_type whose device is a PCI
// function (the cards of a GPU's compute partitions have the file too). The telemetry device of a
// GPU is `dev_root`/cbl-cfg-ifoe.cfg.<K>, where ifoe.cfg.<K> is the auxiliary device of another
// function of the same PCI device (0002:01:00.1 for the GPU 0002:01:00.0). Returns false and sets
// *error on failure; an empty list with true means no GPU has UALoE links.
bool DiscoverUaloeGpus(const std::string& drm_root, const std::string& dev_root,
                       std::vector<UaloeGpu>* gpus, std::string* error);

// ---------------------------------------------------------------------------------------------
// On-disk recording of UALoE GPUs: one file per GPU next to xgmi_meta.json,
//   DIR/xgmi_ualoe_gpu<N>.bin   UaloeFileHeader, then records (little-endian u64 words):
//       t0_mono_ns, t1_mono_ns, real_ns, real_err_ns, generation, firmware_ms,
//       then per network port (header order) the kUaloeNumCounters values of UaloeCounter
// A record is written once per telemetry snapshot (generation) that was read. A recording killed
// mid-write may end with a partial record; ReadUaloeRecording drops it. A recording made before
// counters were added has fewer values per port (header.num_counters, kUaloeMinCounters at
// least); it is read with the missing ones as 0.

struct UaloeRecord {
  uint64_t t0_mono_ns;   // CLOCK_MONOTONIC just before the snapshot was read
  uint64_t t1_mono_ns;   // CLOCK_MONOTONIC just after
  uint64_t real_ns;      // CLOCK_REALTIME read just before t0
  uint64_t real_err_ns;  // time taken to read CLOCK_REALTIME (wall-clock error bound)
  UaloeSnapshot snapshot;
};
// A record is u64 words: kUaloeRecordHeadWords of them, then kUaloeNumCounters per network port.
constexpr size_t kUaloeWordBytes = sizeof(uint64_t);
constexpr size_t kUaloeRecordHeadWords = 6;
static_assert(offsetof(UaloeRecord, snapshot.counters) == kUaloeRecordHeadWords * kUaloeWordBytes &&
                  sizeof(UaloeRecord) == kUaloeWordBytes * (kUaloeRecordHeadWords +
                                                            kUaloeMaxPorts * kUaloeNumCounters),
              "UaloeRecord must be packed u64");
// Bytes of one record on disk: the head and the rows of `num_ports` network ports.
constexpr size_t UaloeRecordBytes(uint32_t num_ports) {
  return kUaloeWordBytes *
         (kUaloeRecordHeadWords + static_cast<size_t>(num_ports) * kUaloeNumCounters);
}

constexpr char kUaloeMagic[8] = {'X', 'G', 'M', 'I', 'U', 'A', '0', '1'};
constexpr uint32_t kUaloeFormatVersion = 1;

struct UaloeFileHeader {
  char magic[8];
  uint32_t version;
  uint32_t record_bytes;  // 8 * (kUaloeRecordHeadWords + num_ports * num_counters)
  int32_t gpu_index;
  uint32_t num_ports;     // network ports per record
  uint32_t num_counters;  // values per port (kUaloeNumCounters when this was written)
  uint32_t counter_mask;  // bit i: the firmware delivers counter i
  double port_max;        // bytes/s per direction of one port; 0 if unknown
  uint64_t period_ns;     // how often the recorder looked for a new snapshot
  char card[16];
  char pci[32];
  char host[64];
  char experiment[128];
  uint16_t station[kUaloeMaxPorts];  // station of each port
  uint8_t netport[kUaloeMaxPorts];   // index of each port within its station
  uint8_t reserved[304];
};
static_assert(sizeof(UaloeFileHeader) == 1024, "UaloeFileHeader must be 1024 bytes");

UaloeFileHeader MakeUaloeHeader(const UaloeGpu& gpu, const UaloePorts& ports, double port_max,
                                const std::string& host, const std::string& experiment,
                                uint64_t period_ns);
UaloePorts UaloePortsOf(const UaloeFileHeader& header);

struct UaloeRecording {
  UaloeFileHeader header;
  std::vector<uint64_t> words;  // the records, as on disk
  size_t count = 0;
  size_t partial_bytes = 0;  // size of a trailing partial record (dropped)
  // Copies record `index` to *out; the rows past header.num_ports are left untouched, and the
  // counters past header.num_counters are 0.
  void Get(size_t index, UaloeRecord* out) const;
};

bool ReadUaloeRecording(const std::string& path, UaloeRecording* out, std::string* error);

// ---------------------------------------------------------------------------------------------
// Interval rules for UALoE GPUs, shared by the live push and the importer (as XgmiRateCalc for
// XGMI).
//
// For consecutive snapshots of one GPU:
//   dt = delta firmware timestamp (ms)     (no point if it did not advance; one that went back
//                                           is a new baseline: the firmware restarted)
//   per cumulative counter: delta          (a decrease gives no point and is counted)
//   a port rate above 2x the port speed is not physical: no point (counted as implausible)
// Point time = real_ns of the read that first saw the snapshot, in ms.
//
// Series, labels experiment, host, gpu:
//   ualoe_interval_seconds                 per GPU; extra labels ports (network ports) and
//                                          port_max_bytes_per_second (one port, one direction)
//   ualoe_bytes, ualoe_rate_bytes_per_second
//                                          per port and direction (labels station, netport,
//                                          dir = tx: sent by this GPU, rx: received): bytes on the
//                                          wire, headers included
//   ualoe_class_bytes, ualoe_class_rate_bytes_per_second
//                                          per GPU, class and direction (labels class = req:
//                                          writes and read requests, res: read data and write
//                                          acknowledgements; dir): the sum over the ports
//   ualoe_events                           per port and kind (fec_corrected, fec_uncorrected,
//                                          rx_dropped, tx_pause, rx_pause, tx_xoff, rx_xoff):
//                                          count in the interval
//   ualoe_xoff_delay                       per port: how long packets waited to be sent because
//                                          of XOFF in the interval, in the firmware's unit
//   ualoe_port_status                      per port: the firmware's link status at the end of the
//                                          interval (0 = up, no fault)
//   ualoe_station_cycles                   per station and kind (labels station, kind): in how
//                                          many clock cycles of the interval data waited in the
//                                          station. Sending: tx_write_data_full and
//                                          tx_read_data_full (the buffer that takes the data the
//                                          GPU writes, or the data read from it, was full: the
//                                          GPU had to wait), tx_valid and tx_stall (a beat of
//                                          data went on towards the ports; was ready and not
//                                          taken). Receiving: rx_request_stall and
//                                          rx_response_stall (received requests, responses
//                                          waited to go on to the GPU), rx_request_held and
//                                          rx_response_held (... because the GPU did not take
//                                          them)
//   ualoe_station_interval_cycles          per station: all clock cycles of the interval, to
//                                          divide the above by. The firmware does not count
//                                          them; it counts the cycles in which a buffer was
//                                          full and those in which it was empty. A buffer that
//                                          is not in use is empty in every cycle, so this is
//                                          full + empty of the write data buffer or of the read
//                                          data buffer, whichever is more: exact while the GPU
//                                          only writes or is only read from; with both in one
//                                          interval too low, by the cycles in which the buffer
//                                          with fewer of them was partly filled
// Series whose counter the firmware does not deliver are not written.

class UaloeRateCalc {
 public:
  UaloeRateCalc(const std::string& experiment, const std::string& host, int gpu_index,
                const UaloePorts& ports, double port_max);
  // Adds the points of the interval ending at `record` (none for the first record).
  void Add(const UaloeRecord& record);
  uint64_t pending() const { return pending_; }
  // Appends one JSON line per series that has pending points, and clears them.
  void Flush(std::string* out);
  const RateStats& stats() const { return stats_; }

 private:
  struct Series {
    std::string head;  // {"metric":{...},"values":[ ; empty: not written
    std::string values;
    std::string timestamps;
  };
  // The two series of a byte counter: its bytes in each interval and its rate.
  struct BytesAndRate {
    Series bytes;
    Series rate;
  };
  // Which series there are is in four tables in ualoe.cc (kDirections, kClasses, kEvents,
  // kStationCycles); the series here are in the order of their rows.
  struct PortSeries {
    std::vector<BytesAndRate> traffic;  // per row of kDirections: tx, rx
    std::vector<Series> events;         // per row of kEvents
    Series xoff_delay;
    Series status;
    // What the station counts: at its network port 0 only.
    std::vector<Series> station_cycles;  // per row of kStationCycles
    Series station_interval_cycles;
  };
  void AddPoint(Series* series, const char* value, const char* timestamp);

  UaloePorts ports_;
  double port_max_;
  Series interval_series_;
  std::vector<BytesAndRate> class_series_;  // per row of kClasses: req and res, each tx and rx
  std::vector<PortSeries> port_series_;
  bool have_previous_ = false;
  uint64_t previous_ms_ = 0;
  std::vector<uint64_t> previous_;  // ports x kUaloeNumCounters
  uint64_t pending_ = 0;
  RateStats stats_;
};

// ---------------------------------------------------------------------------------------------
// `xgmi-netmon record` on UALoE GPUs (MI455X class): the firmware delivers one telemetry
// snapshot per second, so one sampler thread serves every GPU.
//
// Sampler: wakes on the wall-clock grid (multiples of the period in CLOCK_REALTIME, 50 ms by
// default), reads each GPU's generation count and, when it changed, the snapshot; it offers the
// record to the writer ring and the push ring and never blocks on them (a full ring drops the
// record and counts it).
// Writer: drains the rings into DIR/xgmi_ualoe_gpu<N>.bin every 100 ms.
// Push: every 1 s turns new records into interval points (UaloeRateCalc) and POSTs them.
//
// The telemetry devices are root only. Run through sudo with options.drop_sudo_privileges (as the
// command line sets it), the recorder opens them and then continues as the user who ran sudo, so
// the output belongs to that user.

int RunUaloeRecord(const RecordOptions& options, const std::vector<UaloeGpu>& gpus);

}  // namespace mori::xgmi_netmon
