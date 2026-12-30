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
// Unit tests for xgmi-netmon. No GPU needed: gpu_metrics captures from MI355X (v1.8 from amdgpu
// 6.16.6, v1.9 from amdgpu 6.16.13), an IFoE telemetry snapshot from MI455X (ifoe driver 0.3.1,
// telemetry 1.2; the DMA addresses in the first page of each region zeroed), a fake
// /sys/class/drm tree and a fake VictoriaMetrics.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "netmon.h"
#include "ualoe.h"
#include "xgmi.h"

namespace mori::xgmi_netmon {
namespace {

namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(condition)                                                            \
  do {                                                                              \
    if (!(condition)) {                                                             \
      std::fprintf(stderr, "  %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #condition); \
      ++g_failures;                                                                 \
    }                                                                               \
  } while (0)

#define CHECK_STR(actual, expected)                                                \
  do {                                                                             \
    const std::string actual_ = (actual);                                          \
    const std::string expected_ = (expected);                                      \
    if (actual_ != expected_) {                                                    \
      std::fprintf(stderr, "  %s:%d: \"%s\"\n    != \"%s\"\n", __FILE__, __LINE__, \
                   actual_.c_str(), expected_.c_str());                            \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)

std::string ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::ostringstream content;
  content << file.rdbuf();
  return content.str();
}

std::string Fixture(const char* name) { return ReadFile(std::string(XGMI_FIXTURES) + "/" + name); }

const uint8_t* AsBytes(const std::string& text) {
  return reinterpret_cast<const uint8_t*>(text.data());
}

struct TempDir {
  fs::path path;
  TempDir() {
    char path_template[] = "/tmp/xgmi_netmon_test_XXXXXX";
    path = mkdtemp(path_template);
  }
  ~TempDir() { fs::remove_all(path); }
};

// A fake VictoriaMetrics: records every request and answers by path.
class FakeVm {
 public:
  struct Request {
    std::string method;
    std::string path;
    std::string body;
  };
  std::string series_body = R"({"status":"success","data":[]})";
  std::atomic<bool> hang{false};
  std::atomic<bool> slow{false};  // read 64 KiB every 20 ms
  std::atomic<int> import_status{204};

  FakeVm() {
    fd_ = socket(AF_INET, SOCK_STREAM, 0);
    // A fixed, small receive buffer (inherited by the accepted sockets): left to the kernel it
    // grows to several MiB on loopback and takes a whole request before `slow` reads any of it.
    const int rcvbuf = 65536;
    setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address));
    listen(fd_, 16);
    socklen_t address_size = sizeof(address);
    getsockname(fd_, reinterpret_cast<sockaddr*>(&address), &address_size);
    port_ = ntohs(address.sin_port);
    thread_ = std::thread([this] { Loop(); });
  }
  ~FakeVm() {
    stop_ = true;
    thread_.join();
    close(fd_);
  }
  std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
  std::vector<Request> requests() {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_;
  }
  std::string imported() {
    std::string bodies;
    for (const Request& request : requests()) {
      if (request.path == "/api/v1/import") bodies += request.body;
    }
    return bodies;
  }

 private:
  void Loop() {
    while (!stop_) {
      pollfd pfd{fd_, POLLIN, 0};
      if (poll(&pfd, 1, 20) <= 0) continue;
      const int client = accept(fd_, nullptr, nullptr);
      if (client < 0) continue;
      Handle(client);
      close(client);
    }
  }
  void Handle(int client) {
    std::string received;
    char buf[65536];
    size_t need = std::string::npos;
    while (need == std::string::npos || received.size() < need) {
      if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const ssize_t got = recv(client, buf, sizeof(buf), 0);
      if (got <= 0) return;
      received.append(buf, static_cast<size_t>(got));
      const size_t header_end = received.find("\r\n\r\n");
      if (need == std::string::npos && header_end != std::string::npos) {
        size_t content_length = 0;
        const size_t length_pos = received.find("Content-Length: ");
        if (length_pos != std::string::npos && length_pos < header_end) {
          content_length = std::stoul(received.substr(length_pos + 16));
        }
        need = header_end + 4 + content_length;
      }
    }
    Request request;
    std::istringstream line(received.substr(0, received.find("\r\n")));
    line >> request.method >> request.path;
    request.body = received.substr(received.find("\r\n\r\n") + 4);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      requests_.push_back(request);
    }
    if (hang) {
      while (!stop_) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      return;
    }
    std::string status = "200 OK";
    std::string body;
    if (request.path == "/health") {
      body = "OK";
    } else if (request.path.rfind("/api/v1/series", 0) == 0) {
      body = series_body;
    } else if (request.path == "/api/v1/import") {
      status =
          std::to_string(import_status.load()) + (import_status == 204 ? " No Content" : " Error");
    } else if (request.path.rfind("/api/v1/admin/tsdb/delete_series", 0) == 0) {
      status = "204 No Content";
    }
    const std::string reply = "HTTP/1.1 " + status +
                              "\r\nContent-Length: " + std::to_string(body.size()) +
                              "\r\nConnection: close\r\n\r\n" + body;
    send(client, reply.data(), reply.size(), MSG_NOSIGNAL);
  }

  int fd_ = -1;
  int port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::mutex mutex_;
  std::vector<Request> requests_;
};

XgmiRecord MakeXgmiRecord(uint64_t real_ns, uint64_t firmware_timestamp, uint64_t read1_kb,
                          uint64_t write1_kb) {
  XgmiRecord record{};
  record.real_ns = real_ns;
  record.snapshot.firmware_timestamp = firmware_timestamp;
  record.snapshot.read_kb[1] = read1_kb;
  record.snapshot.write_kb[1] = write1_kb;
  record.snapshot.pcie_bandwidth_inst = read1_kb + 7;
  return record;
}

// A fake /sys/class/drm with two connected GPUs (port 5 <-> port 5) backed by `metrics`.
void MakeFakeXgmiSysfs(const fs::path& root, const std::string& metrics) {
  const struct {
    const char* card;
    const char* pci;
    const char* ports;
  } cards[] = {{"card0", "0000:05:00.0", "01:05 ->  02:05\n"},
               {"card8", "0000:15:00.0", "02:05 ->  01:05\n"}};
  fs::create_directories(root / "drm");
  for (const auto& entry : cards) {
    const fs::path device_dir = root / "devices" / entry.pci;
    fs::create_directories(device_dir);
    std::ofstream(device_dir / "gpu_metrics", std::ios::binary) << metrics;
    std::ofstream(device_dir / "xgmi_device_id") << "1\n";
    std::ofstream(device_dir / "xgmi_port_num") << entry.ports;
    fs::create_directories(root / "drm" / entry.card);
    fs::create_directory_symlink(device_dir, root / "drm" / entry.card / "device");
  }
  fs::create_directories(root / "drm" / "card0-DP-1");  // connectors and render nodes are ignored
  fs::create_directories(root / "drm" / "renderD128");
}

// ---------------------------------------------------------------------------------------------

void TestXgmiLayoutV18() {
  const std::string raw = Fixture("gpu_metrics_v1_8.bin");
  XgmiLayout layout;
  std::string error;
  CHECK(ParseXgmiLayout(AsBytes(raw), raw.size(), &layout, &error));
  CHECK(layout.read_data_acc == 136 && layout.write_data_acc == 200 &&
        layout.firmware_timestamp == 288 && layout.link_width == 72 && layout.link_speed == 74 &&
        layout.pcie_bandwidth_inst == 96);
  XgmiSnapshot snapshot;
  ParseXgmiSnapshot(AsBytes(raw), layout, &snapshot);
  CHECK(snapshot.firmware_timestamp == 243647961296168ull && snapshot.pcie_bandwidth_inst == 18);
  CHECK(snapshot.read_kb[0] == 0 && snapshot.read_kb[1] == 1233066902317ull &&
        snapshot.read_kb[7] == 1237512831488ull);
  CHECK(snapshot.write_kb[5] == 1851049654948ull);
  CHECK(ParseXgmiLinkMaxBytesPerSecond(AsBytes(raw), layout) == 72e9);
}

void TestXgmiLayoutV19() {
  const std::string raw = Fixture("gpu_metrics_v1_9.bin");
  XgmiLayout layout;
  std::string error;
  CHECK(ParseXgmiLayout(AsBytes(raw), raw.size(), &layout, &error));
  CHECK(layout.read_data_acc == 376 && layout.write_data_acc == 448 &&
        layout.firmware_timestamp == 544 && layout.link_width == 228 && layout.link_speed == 238 &&
        layout.pcie_bandwidth_inst != 0);
  XgmiSnapshot snapshot;
  ParseXgmiSnapshot(AsBytes(raw), layout, &snapshot);
  CHECK(snapshot.firmware_timestamp == 189831201677852ull && snapshot.pcie_bandwidth_inst == 18);
  CHECK(snapshot.read_kb[3] == 1366248931244ull);
  CHECK(snapshot.write_kb[1] == 541954904484ull && snapshot.write_kb[7] == 541451658948ull);
  CHECK(ParseXgmiLinkMaxBytesPerSecond(AsBytes(raw), layout) == 72e9);
}

void TestXgmiLayoutErrors() {
  std::string error;
  XgmiLayout layout;
  std::string raw = Fixture("gpu_metrics_v1_8.bin");
  raw[3] = 7;
  CHECK(!ParseXgmiLayout(AsBytes(raw), raw.size(), &layout, &error) &&
        error.find("v1.7") != std::string::npos);

  raw = Fixture("gpu_metrics_v1_9.bin");
  CHECK(!ParseXgmiLayout(AsBytes(raw), 600, &layout, &error));  // cut inside the attribute list

  raw = Fixture("gpu_metrics_v1_9.bin");
  uint64_t encoding;
  std::memcpy(&encoding, raw.data() + 376 - 8, 8);         // encoding of xgmi_read_data_acc
  encoding = (encoding & ~(0xfull << 20)) | (4ull << 20);  // claim u32
  std::memcpy(&raw[376 - 8], &encoding, 8);
  CHECK(!ParseXgmiLayout(AsBytes(raw), raw.size(), &layout, &error) &&
        error.find("xgmi_read_data_acc") != std::string::npos);

  CHECK(!ParseXgmiLayout(AsBytes(raw), 3, &layout, &error));
}

void TestXgmiPortNum() {
  // xgmi_port_num of card0 in a machine with 8 GPUs.
  const char card0[] =
      "01:05 ->  02:05\n"
      "01:03 ->  03:03\n"
      "01:04 ->  04:04\n"
      "01:01 ->  05:01\n"
      "01:07 ->  06:07\n"
      "01:02 ->  07:02\n"
      "01:06 ->  08:06\n";
  std::vector<XgmiPortLine> lines;
  std::string error;
  CHECK(ParseXgmiPortNum(card0, &lines, &error));
  CHECK(lines.size() == 7);
  CHECK(lines[0].src_node == 1 && lines[0].src_port == 5 && lines[0].dst_node == 2);
  CHECK(lines[6].src_port == 6 && lines[6].dst_node == 8);
  lines.clear();
  CHECK(!ParseXgmiPortNum("01:xx -> 02:05\n", &lines, &error));
}

void TestDiscoverXgmiGpus() {
  TempDir temp;
  MakeFakeXgmiSysfs(temp.path, Fixture("gpu_metrics_v1_8.bin"));
  std::vector<XgmiGpu> gpus;
  std::string error;
  CHECK(DiscoverXgmiGpus((temp.path / "drm").string(), &gpus, &error));
  CHECK(gpus.size() == 2);
  if (gpus.size() != 2) return;
  CHECK(gpus[0].card == "card0" && gpus[1].card == "card8");
  CHECK(gpus[0].pci == "0000:05:00.0" && gpus[1].pci == "0000:15:00.0");
  CHECK(gpus[0].peer[5] == 1 && gpus[1].peer[5] == 0);
  CHECK(gpus[0].peer[1] == -1);
  CHECK(gpus[0].link_max == 72e9);
}

void TestXgmiRates() {
  int peer[kXgmiNumLinks] = {-1, 4, -1, -1, -1, -1, -1, -1};
  XgmiRateCalc calc("exp\"1", "h1", 0, peer, 72e9, true);
  const uint64_t start_ns = 1000000000123456789ull;
  calc.Add(MakeXgmiRecord(start_ns, 1000, 100, 200));
  CHECK(calc.pending() == 0);  // first record: no interval
  // 2 ms later, 1000 KB received
  calc.Add(MakeXgmiRecord(start_ns + 2000000, 1000 + 200000, 1100, 200));
  // the same firmware_timestamp again
  calc.Add(MakeXgmiRecord(start_ns + 4000000, 1000 + 200000, 1200, 200));
  CHECK(calc.stats().stale == 1);
  // rd went down: no rd point
  calc.Add(MakeXgmiRecord(start_ns + 6000000, 1000 + 400000, 50, 300));
  CHECK(calc.stats().decreases == 1);
  // 2 ms at 2x 72 GB/s = 288 MB = 281250 KB; 400000 KB is not physical: no wr point.
  calc.Add(MakeXgmiRecord(start_ns + 8000000, 1000 + 600000, 50, 300 + 400000));
  CHECK(calc.stats().implausible == 1 && calc.stats().intervals == 3);
  CHECK(calc.pending() == 3 + 3 + 4 + 2 + 2);

  std::string out;
  calc.Flush(&out);
  CHECK(calc.pending() == 0);
  const std::string metric = "{\"metric\":{\"__name__\":\"";
  const std::string labels = "\",\"experiment\":\"exp\\\"1\",\"host\":\"h1\",\"gpu\":\"0\"";
  // the interval series also carries the link capacity (1 connected link here, 72 GB/s)
  const std::string interval_labels =
      labels + ",\"links\":\"1\",\"link_max_bytes_per_second\":\"72000000000\"";
  const std::string time1 = "1000000000125";
  const std::string time3 = "1000000000129";
  const std::string time4 = "1000000000131";
  CHECK_STR(out, metric + "xgmi_interval_seconds" + interval_labels +
                     "},\"values\":[0.002000000,0.002000000,0.002000000],\"timestamps\":[" + time1 +
                     "," + time3 + "," + time4 + "]}\n" + metric + "xgmi_pcie_inst" + labels +
                     "},\"values\":[1107,57,57],\"timestamps\":[" + time1 + "," + time3 + "," +
                     time4 + "]}\n" + metric + "xgmi_bytes" + labels +
                     ",\"peer\":\"4\",\"dir\":\"rd\"},\"values\":[1024000,0]," +
                     "\"timestamps\":[" + time1 + "," + time4 + "]}\n" + metric +
                     "xgmi_rate_bytes_per_second" + labels +
                     ",\"peer\":\"4\",\"dir\":\"rd\"},\"values\":[5.12e+08,0],\"timestamps\":[" +
                     time1 + "," + time4 + "]}\n" + metric + "xgmi_bytes" + labels +
                     ",\"peer\":\"4\",\"dir\":\"wr\"},\"values\":[0,102400]," + "\"timestamps\":[" +
                     time1 + "," + time3 + "]}\n" + metric + "xgmi_rate_bytes_per_second" + labels +
                     ",\"peer\":\"4\",\"dir\":\"wr\"},\"values\":[0,5.12e+07],\"timestamps\":[" +
                     time1 + "," + time3 + "]}\n");
  out.clear();
  calc.Flush(&out);
  CHECK(out.empty());
  CHECK(JsonString("a\"b\\c\n") == "\"a\\\"b\\\\c\\u000a\"");
}

void TestXgmiRatesBadSnapshots() {
  int peer[kXgmiNumLinks] = {-1, 4, -1, -1, -1, -1, -1, -1};
  XgmiRateCalc calc("e", "h", 0, peer, 72e9, false);
  const uint64_t start_ns = 1000000000123456789ull;
  calc.Add(MakeXgmiRecord(start_ns, 1000, 100, 200));
  // a read that failed
  calc.Add(MakeXgmiRecord(start_ns + 2000000, UINT64_MAX, UINT64_MAX, UINT64_MAX));
  calc.Add(MakeXgmiRecord(start_ns + 4000000, 1000 + 200000, 1100, 200));
  CHECK(calc.stats().intervals == 1 && calc.stats().stale == 1 && calc.stats().decreases == 0);
  // the timestamp went back: a new baseline
  calc.Add(MakeXgmiRecord(start_ns + 6000000, 500, 1100, 200));
  calc.Add(MakeXgmiRecord(start_ns + 8000000, 500 + 200000, 1200, 200));
  CHECK(calc.stats().intervals == 2 && calc.stats().stale == 2);
}

void TestXgmiRecordingFile() {
  TempDir temp;
  XgmiGpu gpu;
  gpu.index = 3;
  gpu.card = "card24";
  gpu.pci = "0000:75:00.0";
  gpu.link_max = 72e9;
  gpu.has_pcie = true;
  for (int i = 0; i < kXgmiNumLinks; ++i) gpu.peer[i] = i == 0 ? -1 : 7 - i;
  const XgmiFileHeader header = MakeXgmiHeader(gpu, "n06-21", "exp42", 2000000);
  std::vector<XgmiRecord> records = {MakeXgmiRecord(1, 2, 3, 4), MakeXgmiRecord(5, 6, 7, 8),
                                     MakeXgmiRecord(9, 10, 11, 12)};
  const std::string path = (temp.path / "xgmi_gpu3.bin").string();
  {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(records.data()), records.size() * sizeof(XgmiRecord));
    file.write("0123456789", 10);  // killed mid-write
  }
  XgmiFileHeader read_header;
  std::vector<XgmiRecord> read_records;
  size_t partial = 0;
  std::string error;
  CHECK(ReadXgmiRecording(path, &read_header, &read_records, &partial, &error));
  CHECK(read_records.size() == 3 && partial == 10);
  CHECK(std::memcmp(read_records.data(), records.data(), 3 * sizeof(XgmiRecord)) == 0);
  CHECK(read_header.gpu_index == 3 && read_header.peer[0] == -1 && read_header.peer[1] == 6 &&
        read_header.link_max == 72e9);
  CHECK_STR(read_header.host, "n06-21");
  CHECK_STR(read_header.experiment, "exp42");
  CHECK_STR(read_header.pci, "0000:75:00.0");
  CHECK(read_header.version == kXgmiFormatVersion && (read_header.flags & kXgmiFlagPcie) != 0);
  CHECK(read_records[2].snapshot.pcie_bandwidth_inst == 18);

  // a version 1 file (21-word records, no pcie_bandwidth_inst) stays readable
  {
    XgmiFileHeader header_v1 = header;
    header_v1.version = 1;
    header_v1.record_bytes = kXgmiRecordBytesV1;
    header_v1.flags = 0;
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&header_v1), sizeof(header_v1));
    for (const XgmiRecord& record : records) {
      file.write(reinterpret_cast<const char*>(&record), kXgmiRecordBytesV1);
    }
    file.write("01234", 5);
  }
  std::vector<XgmiRecord> v1_records;
  CHECK(ReadXgmiRecording(path, &read_header, &v1_records, &partial, &error));
  CHECK(v1_records.size() == 3 && partial == 5 && read_header.version == 1 &&
        (read_header.flags & kXgmiFlagPcie) == 0);
  CHECK(v1_records[1].snapshot.firmware_timestamp == 6 && v1_records[1].snapshot.read_kb[1] == 7 &&
        v1_records[1].snapshot.write_kb[1] == 8 && v1_records[1].snapshot.pcie_bandwidth_inst == 0);

  std::ofstream(path, std::ios::binary) << std::string(600, 'x');
  CHECK(!ReadXgmiRecording(path, &read_header, &read_records, &partial, &error) &&
        error.find("not an xgmi-netmon") != std::string::npos);
}

void TestRing() {
  SpscRing<int> ring(3);
  CHECK(ring.Push(1) && ring.Push(2) && ring.Push(3) && !ring.Push(4));
  int out[8];
  CHECK(ring.PopMany(out, 8) == 3 && out[0] == 1 && out[2] == 3);
  CHECK(ring.PopMany(out, 8) == 0);

  SpscRing<uint64_t> queue(1000);
  constexpr uint64_t kCount = 1000000;
  std::thread producer([&] {
    for (uint64_t i = 0; i < kCount;) {
      if (queue.Push(i)) ++i;
    }
  });
  uint64_t expect = 0;
  uint64_t buf[256];
  bool ordered = true;
  while (expect < kCount) {
    const size_t count = queue.PopMany(buf, 256);
    for (size_t k = 0; k < count; ++k) ordered &= buf[k] == expect++;
  }
  producer.join();
  CHECK(ordered && expect == kCount);
}

void TestUrl() {
  Url url;
  std::string error;
  CHECK(ParseUrl("http://127.0.0.1:28428", &url, &error) && url.host == "127.0.0.1" &&
        url.port == "28428" && url.prefix.empty());
  CHECK(ParseUrl("http://vm.example/", &url, &error) && url.host == "vm.example" &&
        url.port == "80" && url.prefix.empty());
  CHECK(ParseUrl("http://[::1]:9/sub/", &url, &error) && url.host == "::1" && url.port == "9" &&
        url.prefix == "/sub");
  CHECK(!ParseUrl("https://x", &url, &error));
  CHECK(UrlEncode("a{b=\"c\"}") == "a%7Bb%3D%22c%22%7D");
}

void TestVmCalls() {
  FakeVm vm;
  Url url;
  std::string error;
  CHECK(ParseUrl(vm.url(), &url, &error));
  CHECK(VmHealthy(url, &error));
  CHECK(VmHasSeries(url, "e", "h", &error) == 0);
  vm.series_body = R"({"status":"success","data":[{"__name__":"xgmi_interval_seconds"}]})";
  CHECK(VmHasSeries(url, "e", "h", &error) == 1);
  {  // must look at all time: VictoriaMetrics' default window is only the last few minutes
    const std::string path = vm.requests().back().path;
    CHECK(path.find("start=1&") != std::string::npos &&
          path.find("end=4102444800&") != std::string::npos);
  }
  const std::string body = std::string(3 << 20, 'x') + "\n";  // larger than socket buffers
  CHECK(VmImport(url, body, 5000, 0, &error));
  CHECK(vm.imported() == body);
  CHECK(VmDeleteSeries(url, "e", "h", &error));
  const auto requests = vm.requests();
  CHECK(requests.back().method == "POST" &&
        requests.back().path.find(
            "delete_series?match[]=%7B__name__%3D~%22%28xgmi%7Cualoe%29_.%2A%22%2Cexperiment%3D%22e"
            "%22") != std::string::npos);
  vm.import_status = 400;
  CHECK(!VmImport(url, "x\n", 2000, 0, &error) && error.find("HTTP 400") != std::string::npos);

  // A slow link that keeps moving: 3 MiB at 64 KiB per 20 ms takes ~1 s, far over the 300 ms
  // timeout, and must still succeed (the live push through an ssh tunnel looks like this).
  vm.import_status = 204;
  vm.slow = true;
  const auto slow_start = std::chrono::steady_clock::now();
  CHECK(VmImport(url, body, 300, 0, &error));
  CHECK(std::chrono::steady_clock::now() - slow_start > std::chrono::milliseconds(500));
  // ... unless the total budget is shorter (the live push gives up after 3 s).
  const auto budget_start = std::chrono::steady_clock::now();
  CHECK(!VmImport(url, body, 300, 400, &error));
  const double budget_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - budget_start)
          .count();
  CHECK(budget_ms >= 350 && budget_ms < 800);
  vm.slow = false;

  vm.hang = true;  // accepts, never answers
  const auto hang_start = std::chrono::steady_clock::now();
  CHECK(!VmImport(url, "x\n", 300, 0, &error));
  const double hang_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hang_start)
          .count();
  CHECK(hang_ms >= 250 && hang_ms < 1000);

  CHECK(!ParseUrl("http://127.0.0.1:1", &url, &error) ||
        !VmHealthy(url, &error));  // nothing listens on port 1
}

void TestXgmiImport() {
  TempDir temp;
  XgmiGpu gpu;
  gpu.index = 0;
  gpu.card = "card0";
  gpu.link_max = 72e9;
  gpu.has_pcie = true;
  for (int i = 0; i < kXgmiNumLinks; ++i) gpu.peer[i] = i == 1 ? 4 : -1;
  const XgmiFileHeader header = MakeXgmiHeader(gpu, "h1", "e1", 2000000);
  std::vector<XgmiRecord> records;
  for (uint64_t i = 0; i < 100; ++i) {
    records.push_back(
        MakeXgmiRecord(1000000000000000000ull + i * 2000000, 1000 + i * 200000, i * 10, i * 20));
  }
  fs::create_directories(temp.path / "e1" / "h1");
  {
    std::ofstream file(temp.path / "e1" / "h1" / "xgmi_gpu0.bin", std::ios::binary);
    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(records.data()), records.size() * sizeof(XgmiRecord));
  }
  std::string expect;
  XgmiRateCalc calc("e1", "h1", 0, gpu.peer, gpu.link_max, true);
  for (const XgmiRecord& record : records) calc.Add(record);
  calc.Flush(&expect);

  FakeVm vm;
  ImportOptions options;
  options.dirs = {(temp.path / "e1" / "h1").string()};
  options.url = vm.url();
  CHECK(RunImport(options) == 0);
  CHECK(vm.imported() == expect);  // same points as the live push would write

  vm.series_body = R"({"status":"success","data":[{"__name__":"xgmi_interval_seconds"}]})";
  CHECK(RunImport(options) == 1);  // data present, no --replace
  options.replace = true;
  CHECK(RunImport(options) == 0);
  bool deleted = false;
  for (const auto& request : vm.requests()) {
    deleted |= request.path.find("delete_series") != std::string::npos;
  }
  CHECK(deleted);

  // files of the first version are named gpu<N>.bin
  fs::rename(temp.path / "e1" / "h1" / "xgmi_gpu0.bin", temp.path / "e1" / "h1" / "gpu0.bin");
  FakeVm vm2;
  options.url = vm2.url();
  options.replace = false;
  CHECK(RunImport(options) == 0);
  CHECK(vm2.imported() == expect);
}

void TestXgmiRecordEndToEnd() {
  // Static fixture files: each GPU's firmware_timestamp never changes, so one snapshot per GPU.
  TempDir temp;
  MakeFakeXgmiSysfs(temp.path, Fixture("gpu_metrics_v1_9.bin"));
  FakeVm vm;
  RecordOptions options;
  options.output_dir = (temp.path / "exp7" / "{host}").string();
  options.duration_s = 0.4;
  options.push_url = vm.url();
  options.host_id = "nodeA";
  options.drm_root = (temp.path / "drm").string();
  CHECK(RunRecord(options) == 0);
  const fs::path dir = temp.path / "exp7" / "nodeA";
  for (const char* name : {"xgmi_gpu0.bin", "xgmi_gpu1.bin"}) {
    XgmiFileHeader header;
    std::vector<XgmiRecord> records;
    size_t partial = 0;
    std::string error;
    CHECK(ReadXgmiRecording((dir / name).string(), &header, &records, &partial, &error));
    CHECK(records.size() == 1 && partial == 0);
    CHECK_STR(header.experiment, "exp7");
    CHECK_STR(header.host, "nodeA");
    if (!records.empty()) {
      CHECK(records[0].snapshot.firmware_timestamp == 189831201677852ull &&
            records[0].t1_mono_ns >= records[0].t0_mono_ns);
    }
  }
  const std::string meta = ReadFile((dir / "xgmi_meta.json").string());
  CHECK(meta.find("\"status\": \"complete\"") != std::string::npos);
  CHECK(meta.find("\"peers\": {\"5\": 1}") != std::string::npos);
  CHECK(fs::exists(dir / "xgmi.lock"));
  // A recording is never overwritten.
  CHECK(RunRecord(options) == 1);
  // A directory with files of another tool (ainic-netmon) is fine.
  fs::create_directories(temp.path / "exp8" / "nodeA");
  std::ofstream(temp.path / "exp8" / "nodeA" / "nic_meta.json") << "{}";
  options.output_dir = (temp.path / "exp8" / "{host}").string();
  CHECK(RunRecord(options) == 0);
  CHECK(fs::exists(temp.path / "exp8" / "nodeA" / "xgmi_gpu0.bin") &&
        fs::exists(temp.path / "exp8" / "nodeA" / "nic_meta.json"));
}

// ---------------------------------------------------------------------------------------------
// UALoE GPUs (MI455X class)

constexpr char kUaloeFixture[] = "ualoe_telemetry_mi455x.bin";
// Where things are in the capture: 24-byte header, constant region at 24, dynamic region at
// 12312, 4 KiB pages; in the constant region HEADER (40 bytes), DESC_LOCATOR (16 + 9 * 8), then
// DATASET_LOCATOR.
constexpr size_t kFixtureConstantRegion = 24 + 4096;
constexpr size_t kFixtureDynamicRegion = 12312 + 4096;
constexpr size_t kFixtureDescriptorLocator = kFixtureConstantRegion + 40 + 16;
constexpr size_t kFixtureDatasetLocator = kFixtureConstantRegion + 40 + 88 + 16;

uint64_t GetWord(const std::string& data, size_t offset) {
  uint64_t word;
  std::memcpy(&word, data.data() + offset, 8);
  return word;
}
void PutWord(std::string* data, size_t offset, uint64_t word) {
  std::memcpy(&(*data)[offset], &word, 8);
}

// Telemetry categories, and the TLV types of a dataset: DATASET_HDR, then one DATA per instance,
// then DATASET_FTR. A TLV is tag, length, payload; header and footer begin with the generation.
constexpr int kFixtureIfoe = 0;
constexpr int kFixturePfc = 3;
constexpr int kFixtureNetport = 4;
constexpr int kFixtureDerivedNetport = 6;
constexpr uint64_t kFixtureTlvData = 6;
constexpr uint64_t kFixtureTlvDatasetFooter = 7;

// Where the dataset of `category` begins in the capture and where its footer is.
void LocateFixtureDataset(const std::string& capture, int category, size_t* header_offset,
                          size_t* footer_offset) {
  *header_offset = kFixtureDynamicRegion + GetWord(capture, kFixtureDatasetLocator + category * 8);
  *footer_offset = *header_offset + 32;
  while (GetWord(capture, *footer_offset) >> 56 == kFixtureTlvData) {
    *footer_offset += 16 + GetWord(capture, *footer_offset + 8);
  }
}

// Where the value of counter `id` is in the `instance`-th DATA TLV of `category`: the values of
// an instance are in the order of the ids in the category's DESC.
size_t FixtureValueOffset(const std::string& capture, int category, uint64_t id, int instance) {
  const size_t descriptor_offset =
      kFixtureConstantRegion + GetWord(capture, kFixtureDescriptorLocator + category * 8);
  const size_t num_ids = GetWord(capture, descriptor_offset + 8) / 8;
  size_t column = 0;
  while (column + 1 < num_ids && GetWord(capture, descriptor_offset + 16 + 8 * column) != id) {
    ++column;
  }
  size_t offset = 0;
  size_t footer_offset = 0;
  LocateFixtureDataset(capture, category, &offset, &footer_offset);
  offset += 32;
  for (int i = 0; i < instance; ++i) {
    offset += 16 + GetWord(capture, offset + 8);
  }
  return offset + 16 + 8 * column;
}

void TestUaloeSnapshot() {
  const std::string raw = Fixture(kUaloeFixture);
  UaloePorts ports;
  auto snapshot = std::make_unique<UaloeSnapshot>();
  std::string error;
  CHECK(ParseUaloeSnapshot(AsBytes(raw), raw.size(), &ports, snapshot.get(), &error));
  CHECK(ports.count == 36 && ports.mask == (1u << kUaloeNumCounters) - 1);  // 18 stations x 2 ports
  CHECK(ports.station[0] == 0 && ports.netport[0] == 0 && ports.station[1] == 0 &&
        ports.netport[1] == 1 && ports.station[35] == 17 && ports.netport[35] == 1);
  CHECK(snapshot->generation == 312019 && snapshot->firmware_ms == 312062716);
  CHECK(snapshot->counters[0][kUaloeTxBytes] == 84544176471366ull &&
        snapshot->counters[0][kUaloeRxBytes] == 84374468682480ull);
  const uint64_t* port35 = snapshot->counters[35];
  CHECK(port35[kUaloeTxBytes] == 84066987264558ull && port35[kUaloeRxBytes] == 83783329437966ull);
  CHECK(port35[kUaloeTxPackets] == 43327742764ull && port35[kUaloeRxPackets] == 42712265729ull);
  CHECK(port35[kUaloeReqTxBytes] == 79545469086750ull &&
        port35[kUaloeReqRxBytes] == 78046289925372ull);
  CHECK(port35[kUaloeResTxBytes] == 4233604106686ull &&
        port35[kUaloeResRxBytes] == 5566186450318ull);
  CHECK(port35[kUaloeFecCorrected] == 329869581 && port35[kUaloeFecUncorrected] == 0);
  CHECK(port35[kUaloeRxDropped] == 0 && port35[kUaloeTxPause] == 4496242 &&
        port35[kUaloeRxPause] == 0);
  CHECK(port35[kUaloeLinkStatus] == 0 && port35[kUaloeLinkSpeed] == 400);
  CHECK(UaloePortMaxBytesPerSecond(ports, *snapshot) == 50e9);  // 400 Gbps
  CHECK(SameUaloePorts(ports, ports));
  UaloePorts other = ports;
  other.netport[35] = 0;
  CHECK(!SameUaloePorts(ports, other));
}

// A record has the values of a port in the order of UaloeCounter, and xgmi_meta.json names them
// in that order. An older recording has the first of them, so the place of a counter must never
// change: new ones go to the end.
void TestUaloeCounterOrder() {
  const std::pair<int, const char*> counters[] = {
      {kUaloeTxBytes, "tx_bytes"},
      {kUaloeRxBytes, "rx_bytes"},
      {kUaloeTxPackets, "tx_packets"},
      {kUaloeRxPackets, "rx_packets"},
      {kUaloeReqTxBytes, "req_tx_bytes"},
      {kUaloeReqRxBytes, "req_rx_bytes"},
      {kUaloeResTxBytes, "res_tx_bytes"},
      {kUaloeResRxBytes, "res_rx_bytes"},
      {kUaloeFecCorrected, "fec_corrected_cw"},
      {kUaloeFecUncorrected, "fec_uncorrected_cw"},
      {kUaloeRxDropped, "rx_dropped_packets"},
      {kUaloeTxPause, "tx_pause_frames"},
      {kUaloeRxPause, "rx_pause_frames"},
      {kUaloeLinkStatus, "link_status"},
      {kUaloeLinkSpeed, "link_speed_gbps"},
      // since the counters of where data waited
      {kUaloeTxWriteDataFullCycles, "tx_write_data_full_cycles"},
      {kUaloeTxWriteDataEmptyCycles, "tx_write_data_empty_cycles"},
      {kUaloeTxReadDataFullCycles, "tx_read_data_full_cycles"},
      {kUaloeTxReadDataEmptyCycles, "tx_read_data_empty_cycles"},
      {kUaloeTxValidCycles, "tx_valid_cycles"},
      {kUaloeTxStallCycles, "tx_stall_cycles"},
      {kUaloeRxRequestStallCycles, "rx_request_stall_cycles"},
      {kUaloeRxResponseStallCycles, "rx_response_stall_cycles"},
      {kUaloeRxRequestHeldCycles, "rx_request_held_cycles"},
      {kUaloeRxResponseHeldCycles, "rx_response_held_cycles"},
      {kUaloeTxXoff, "tx_xoff"},
      {kUaloeRxXoff, "rx_xoff"},
      {kUaloeTxXoffDelay, "tx_xoff_delay"},
  };
  CHECK(std::size(counters) == static_cast<size_t>(kUaloeNumCounters) && kUaloeMinCounters == 15);
  for (size_t i = 0; i < std::size(counters) && i < static_cast<size_t>(kUaloeNumCounters); ++i) {
    CHECK(counters[i].first == static_cast<int>(i));
    CHECK_STR(kUaloeCounterNames[i], counters[i].second);
  }
}

// The counters of where data waited: what a station counts (IFOE) and flow control (PFC).
void TestUaloeSnapshotWaiting() {
  const std::string raw = Fixture(kUaloeFixture);
  UaloePorts ports;
  auto snapshot = std::make_unique<UaloeSnapshot>();
  std::string error;
  CHECK(ParseUaloeSnapshot(AsBytes(raw), raw.size(), &ports, snapshot.get(), &error));
  // What a station counts is in the row of its network port 0: stations 0 and 17 are rows 0
  // and 34.
  const uint64_t* port0 = snapshot->counters[0];
  CHECK(port0[kUaloeTxWriteDataFullCycles] == 2048192362490ull &&
        port0[kUaloeTxWriteDataEmptyCycles] == 571436471354291ull);
  CHECK(port0[kUaloeTxReadDataFullCycles] == 2 &&
        port0[kUaloeTxReadDataEmptyCycles] == 573987989287458ull);
  CHECK(port0[kUaloeTxValidCycles] == 2681765690346ull &&
        port0[kUaloeTxStallCycles] == 48248468705ull);
  CHECK(port0[kUaloeRxRequestStallCycles] == 32293979829ull &&
        port0[kUaloeRxResponseStallCycles] == 11006651872ull);
  CHECK(port0[kUaloeRxRequestHeldCycles] == 29269394867ull &&
        port0[kUaloeRxResponseHeldCycles] == 40225342);
  const uint64_t* port34 = snapshot->counters[34];
  CHECK(port34[kUaloeTxWriteDataFullCycles] == 2042097507131ull &&
        port34[kUaloeTxWriteDataEmptyCycles] == 571446286739135ull);
  CHECK(port34[kUaloeTxReadDataFullCycles] == 5 &&
        port34[kUaloeTxReadDataEmptyCycles] == 573988099747749ull);
  CHECK(port34[kUaloeTxValidCycles] == 2672374696816ull &&
        port34[kUaloeTxStallCycles] == 48899174364ull);
  CHECK(port34[kUaloeRxRequestStallCycles] == 31742349945ull &&
        port34[kUaloeRxResponseStallCycles] == 13260253674ull);
  CHECK(port34[kUaloeRxRequestHeldCycles] == 28741741716ull &&
        port34[kUaloeRxResponseHeldCycles] == 40790839);
  const uint64_t* port35 = snapshot->counters[35];
  for (int counter = kUaloeTxWriteDataFullCycles; counter <= kUaloeRxResponseHeldCycles;
       ++counter) {
    CHECK(snapshot->counters[1][counter] == 0 && port35[counter] == 0);
  }
  // What a port counts is still its own.
  CHECK(port34[kUaloeTxBytes] == 84725321921052ull && port35[kUaloeTxBytes] == 84066987264558ull);

  // Flow control never stopped a port in the capture. With stops put in: a counter is the sum of
  // the request queue's and the response queue's.
  for (uint32_t port = 0; port < ports.count; ++port) {
    const uint64_t* counters = snapshot->counters[port];
    CHECK(counters[kUaloeTxXoff] == 0 && counters[kUaloeRxXoff] == 0 &&
          counters[kUaloeTxXoffDelay] == 0);
  }
  std::string stopped = raw;
  const struct {
    uint64_t id;
    uint64_t value;
  } stops[] = {{0x3002003, 5},     // PFC_REQ_Q_TX_XOFF_TOTAL
               {0x3002103, 7},     // PFC_RES_Q_TX_XOFF_TOTAL
               {0x3003006, 11},    // PFC_REQ_Q_RX_XOFF_TOTAL
               {0x3003106, 13},    // PFC_RES_Q_RX_XOFF_TOTAL
               {0x3002004, 1000},  // PFC_REQ_Q_TX_DELAY_TOTAL
               {0x3002104, 234}};  // PFC_RES_Q_TX_DELAY_TOTAL
  for (const auto& stop : stops) {
    const size_t offset = FixtureValueOffset(raw, kFixturePfc, stop.id, 35);
    CHECK(GetWord(raw, offset) == 0);
    PutWord(&stopped, offset, stop.value);
  }
  CHECK(ParseUaloeSnapshot(AsBytes(stopped), stopped.size(), &ports, snapshot.get(), &error));
  CHECK(port35[kUaloeTxXoff] == 12 && port35[kUaloeRxXoff] == 24 &&
        port35[kUaloeTxXoffDelay] == 1234);
  CHECK(port34[kUaloeTxXoff] == 0 && port34[kUaloeRxXoff] == 0 && port34[kUaloeTxXoffDelay] == 0);
  CHECK(port35[kUaloeTxPause] == 4496242 && port35[kUaloeReqTxBytes] == 79545469086750ull);
}

void TestUaloeSnapshotErrors() {
  const std::string raw = Fixture(kUaloeFixture);
  UaloePorts ports;
  auto snapshot = std::make_unique<UaloeSnapshot>();
  std::string error;
  auto parse = [&](const std::string& data) {
    error.clear();
    return ParseUaloeSnapshot(AsBytes(data), data.size(), &ports, snapshot.get(), &error);
  };
  CHECK(!parse(raw.substr(0, 16)) && error.find("shorter") != std::string::npos);
  CHECK(!parse(raw.substr(0, raw.size() / 2)) && error.find("exceed") != std::string::npos);
  CHECK(!parse(std::string(raw.size(), '\0')));

  std::string bad = raw;
  bad[kFixtureConstantRegion + 16] ^= 1;  // the magic
  CHECK(!parse(bad) && error.find("magic") != std::string::npos);

  // A dataset header whose generation differs from the footer's:
  size_t netport_offset = 0;
  size_t footer_offset = 0;
  LocateFixtureDataset(raw, kFixtureNetport, &netport_offset, &footer_offset);
  CHECK(GetWord(raw, netport_offset + 16) == 312019);
  bad = raw;
  PutWord(&bad, netport_offset + 16, 312020);
  CHECK(!parse(bad) && error.find("torn") != std::string::npos);
  // ... and a dataset of another generation than NETPORT (its header and footer agree).
  for (const int category : {kFixturePfc, kFixtureDerivedNetport, kFixtureIfoe}) {
    size_t header_offset = 0;
    LocateFixtureDataset(raw, category, &header_offset, &footer_offset);
    CHECK(GetWord(raw, footer_offset) >> 56 == kFixtureTlvDatasetFooter &&
          GetWord(raw, footer_offset + 16) == 312019);
    bad = raw;
    PutWord(&bad, header_offset + 16, 312020);
    PutWord(&bad, footer_offset + 16, 312020);
    CHECK(!parse(bad) &&
          error.find("category " + std::to_string(category) + ": torn") != std::string::npos);
  }

  // A length that runs past the region.
  bad = raw;
  PutWord(&bad, netport_offset + 32 + 8, 1ull << 40);  // the first DATA TLV
  CHECK(!parse(bad) && error.find("cut off") != std::string::npos);

  // Categories the firmware does not deliver: without NETPORT there is nothing to record,
  // without PFC the request / response split and the flow control are missing, without IFOE
  // what the stations count, and the rest still works.
  bad = raw;
  PutWord(&bad, kFixtureDatasetLocator + kFixtureNetport * 8, 0);
  CHECK(!parse(bad) && error.find("NETPORT") != std::string::npos);
  bad = raw;
  PutWord(&bad, kFixtureDatasetLocator + kFixturePfc * 8, 0);
  CHECK(parse(bad) && ports.count == 36);
  CHECK((ports.mask >> kUaloeReqTxBytes & 1) == 0 && (ports.mask >> kUaloeTxXoff & 1) == 0 &&
        (ports.mask >> kUaloeTxBytes & 1) == 1 &&
        (ports.mask >> kUaloeTxWriteDataFullCycles & 1) == 1);
  CHECK(snapshot->counters[35][kUaloeReqTxBytes] == 0 &&
        snapshot->counters[35][kUaloeTxBytes] == 84066987264558ull);
  bad = raw;
  PutWord(&bad, kFixtureDatasetLocator + kFixtureIfoe * 8, 0);
  CHECK(parse(bad) && ports.count == 36);
  const uint32_t station_counters =
      ((1u << (kUaloeRxResponseHeldCycles + 1)) - 1) & ~((1u << kUaloeTxWriteDataFullCycles) - 1);
  CHECK((ports.mask & station_counters) == 0 &&
        (ports.mask | station_counters) == (1u << kUaloeNumCounters) - 1);
  CHECK(snapshot->counters[0][kUaloeTxWriteDataFullCycles] == 0 &&
        snapshot->counters[0][kUaloeTxBytes] == 84544176471366ull);
}

void TestUaloeDevice() {
  // The device maps like a file holding the snapshot.
  TempDir temp;
  const std::string raw = Fixture(kUaloeFixture);
  const std::string path = (temp.path / "cbl-cfg-ifoe.cfg.0").string();
  std::ofstream(path, std::ios::binary) << raw;
  int fd = open(path.c_str(), O_RDONLY);
  uint64_t generation = 0;
  UaloePorts ports;
  auto snapshot = std::make_unique<UaloeSnapshot>();
  std::string error;
  CHECK(ReadUaloeGeneration(fd, &generation, &error) && generation == 312019);
  CHECK(ReadUaloeSnapshot(fd, &ports, snapshot.get(), &error) && ports.count == 36 &&
        snapshot->generation == 312019);
  close(fd);
  // A file shorter than the snapshot its header announces must not be mapped past its end.
  std::ofstream(path, std::ios::binary) << raw.substr(0, 8192);
  fd = open(path.c_str(), O_RDONLY);
  CHECK(ReadUaloeGeneration(fd, &generation, &error) && generation == 312019);
  CHECK(!ReadUaloeSnapshot(fd, &ports, snapshot.get(), &error) &&
        error.find("shorter") != std::string::npos);
  close(fd);
  std::ofstream(path, std::ios::binary) << "";
  fd = open(path.c_str(), O_RDONLY);
  CHECK(!ReadUaloeGeneration(fd, &generation, &error));
  close(fd);
}

// A fake sysfs and /dev with two UALoE GPUs: each GPU is function 0 of a PCI device whose
// function 1 has the ifoe.cfg.<K> auxiliary device, and dev/cbl-cfg-ifoe.cfg.<K> holds `snapshot`.
// The first GPU is in DPX mode, as amdgpu 7.1 shows it: its compute partitions are cards of their
// own (platform devices), the second partition with the GPU's ualink attributes, the unused
// ones with an empty ualink directory.
void MakeFakeUaloeSysfs(const fs::path& root, const std::string& snapshot) {
  const struct {
    const char* card;
    const char* bridge;
    const char* pci;
    const char* ifoe;
    const char* cfg;
  } cards[] = {{"card1", "pci0001:00/0001:00:08.1", "0001:01:00.0", "0001:01:00.1", "ifoe.cfg.0"},
               {"card9", "pci0002:00/0002:00:08.1", "0002:01:00.0", "0002:01:00.1", "ifoe.cfg.2"}};
  fs::create_directories(root / "drm");
  fs::create_directories(root / "dev");
  for (const auto& entry : cards) {
    const fs::path bridge = root / "devices" / entry.bridge;
    fs::create_directories(bridge / entry.pci / "ualink");
    std::ofstream(bridge / entry.pci / "ualink" / "link_type") << "UALoE\n";
    fs::create_directories(bridge / entry.ifoe / entry.cfg);
    // the command device: not telemetry
    fs::create_directories(bridge / entry.ifoe / "ifoe.cmd.9");
    fs::create_directories(root / "drm" / entry.card);
    fs::create_directory_symlink(bridge / entry.pci, root / "drm" / entry.card / "device");
    std::ofstream(root / "dev" / (std::string("cbl-cfg-") + entry.cfg), std::ios::binary)
        << snapshot;
  }
  const struct {
    const char* card;
    const char* device;
    bool in_use;
  } partitions[] = {{"card2", "amdgpu_xcp_0", true}, {"card3", "amdgpu_xcp_1", false}};
  for (const auto& partition : partitions) {
    const fs::path device = root / "devices" / "platform" / partition.device;
    fs::create_directories(device / "ualink");
    if (partition.in_use) std::ofstream(device / "ualink" / "link_type") << "UALoE\n";
    fs::create_directories(root / "drm" / partition.card);
    fs::create_directory_symlink(device, root / "drm" / partition.card / "device");
  }
  fs::create_directories(root / "drm" / "card1-DP-1");
  fs::create_directories(root / "drm" / "renderD128");
}

void TestDiscoverUaloeGpus() {
  TempDir temp;
  MakeFakeUaloeSysfs(temp.path, "");
  const std::string drm_root = (temp.path / "drm").string();
  const std::string dev_root = (temp.path / "dev").string();
  std::vector<UaloeGpu> gpus;
  std::string error;
  CHECK(DiscoverUaloeGpus(drm_root, dev_root, &gpus, &error));
  CHECK(gpus.size() == 2);  // card2 and card3 are compute partitions of card1, not GPUs
  if (gpus.size() != 2) return;
  CHECK(gpus[0].index == 0 && gpus[0].card == "card1" && gpus[0].pci == "0001:01:00.0");
  CHECK(gpus[1].index == 1 && gpus[1].card == "card9" && gpus[1].pci == "0002:01:00.0");
  CHECK_STR(gpus[0].device_path, dev_root + "/cbl-cfg-ifoe.cfg.0");
  CHECK_STR(gpus[1].device_path, dev_root + "/cbl-cfg-ifoe.cfg.2");

  // Without the ifoe driver the auxiliary device is missing: an error, not a silent skip.
  fs::remove_all(temp.path / "devices" / "pci0002:00/0002:00:08.1" / "0002:01:00.1" / "ifoe.cfg.2");
  gpus.clear();
  CHECK(!DiscoverUaloeGpus(drm_root, dev_root, &gpus, &error) &&
        error.find("card9") != std::string::npos);

  // XGMI GPUs are not UALoE GPUs.
  TempDir xgmi_temp;
  MakeFakeXgmiSysfs(xgmi_temp.path, Fixture("gpu_metrics_v1_8.bin"));
  gpus.clear();
  CHECK(DiscoverUaloeGpus((xgmi_temp.path / "drm").string(), dev_root, &gpus, &error) &&
        gpus.empty());
}

// A fake sysfs and /dev of a tray of four MI455X as amdgpu 7.1 lays it out, with
// `partitions_per_gpu` compute partitions in use on every GPU (1: SPX, 2: DPX, 4: QPX, 8: CPX).
// card0 is the BMC's. A GPU is card 1 + 8 * g, a PCI function, and its first partition. Its seven
// other partitions have cards of their own in every mode: platform devices amdgpu_xcp_<N> with a
// ualink directory, whose files are there only while the partition is in use. Only the PCI
// function has xgmi_device_id. The SPX tree is the one of the tray these tests were written on;
// the other modes follow the driver source and were not seen on hardware.
constexpr int kTrayGpus = 4;
constexpr int kTrayCardsPerGpu = 8;
void MakeFakeTraySysfs(const fs::path& root, int partitions_per_gpu) {
  const fs::path bmc = root / "devices" / "pci0000:00" / "0000:08:00.0";
  fs::create_directories(bmc);
  fs::create_directories(root / "drm" / "card0");
  fs::create_directory_symlink(bmc, root / "drm" / "card0" / "device");
  fs::create_directories(root / "dev");
  for (int gpu = 0; gpu < kTrayGpus; ++gpu) {
    const std::string domain = "000" + std::to_string(gpu + 1);
    const fs::path bridge = root / "devices" / ("pci" + domain + ":00") / (domain + ":00:08.1");
    const fs::path function = bridge / (domain + ":01:00.0");
    fs::create_directories(function / "ualink");
    std::ofstream(function / "ualink" / "link_type") << "UALoE\n";
    std::ofstream(function / "xgmi_device_id") << gpu << "\n";
    const std::string cfg = "ifoe.cfg." + std::to_string(2 * gpu);
    fs::create_directories(bridge / (domain + ":01:00.1") / cfg);
    std::ofstream(root / "dev" / ("cbl-cfg-" + cfg)) << "";
    const int first_card = 1 + kTrayCardsPerGpu * gpu;
    fs::create_directories(root / "drm" / ("card" + std::to_string(first_card)));
    fs::create_directory_symlink(function,
                                 root / "drm" / ("card" + std::to_string(first_card)) / "device");
    for (int partition = 1; partition < kTrayCardsPerGpu; ++partition) {
      const int platform_index = (kTrayCardsPerGpu - 1) * gpu + partition - 1;
      const fs::path device =
          root / "devices" / "platform" / ("amdgpu_xcp_" + std::to_string(platform_index));
      fs::create_directories(device / "ualink");
      if (partition < partitions_per_gpu) {
        std::ofstream(device / "ualink" / "link_type") << "UALoE\n";
      }
      const std::string card = "card" + std::to_string(first_card + partition);
      fs::create_directories(root / "drm" / card);
      fs::create_directory_symlink(device, root / "drm" / card / "device");
    }
  }
}

// The cards below `drm_root` that have `file` in their device directory, in card order.
std::vector<std::string> CardsWith(const fs::path& drm_root, const std::string& file) {
  std::vector<std::pair<int, std::string>> cards;
  for (const auto& entry : fs::directory_iterator(drm_root)) {
    const std::string name = entry.path().filename().string();
    if (fs::exists(entry.path() / "device" / file)) {
      cards.emplace_back(std::stoi(name.substr(4)), name);
    }
  }
  std::sort(cards.begin(), cards.end());
  std::vector<std::string> names;
  for (const auto& card : cards) {
    names.push_back(card.second);
  }
  return names;
}

// The compute partition modes change neither which GPUs there are, nor their numbers, nor their
// telemetry devices: the telemetry is per GPU, whatever its partitions.
void TestDiscoverUaloeGpusPartitionModes() {
  for (const int partitions_per_gpu : {1, 2, 4, 8}) {  // SPX, DPX, QPX, CPX
    TempDir temp;
    MakeFakeTraySysfs(temp.path, partitions_per_gpu);
    const fs::path drm_root = temp.path / "drm";
    const std::string dev_root = (temp.path / "dev").string();
    // What the mode changes: the cards that look like a UALoE GPU, one per partition in use.
    CHECK(CardsWith(drm_root, "ualink/link_type").size() ==
          static_cast<size_t>(kTrayGpus * partitions_per_gpu));

    std::vector<UaloeGpu> gpus;
    std::string error;
    CHECK(DiscoverUaloeGpus(drm_root.string(), dev_root, &gpus, &error));
    CHECK(gpus.size() == static_cast<size_t>(kTrayGpus));
    if (gpus.size() != static_cast<size_t>(kTrayGpus)) continue;
    // MORI numbers the GPUs of its gpu label by the cards with device/xgmi_device_id, in card
    // order (PhysicalGpuIndexForPci in mori/metrics/metrics.hpp): the same numbers.
    const std::vector<std::string> mori_order = CardsWith(drm_root, "xgmi_device_id");
    CHECK(mori_order.size() == static_cast<size_t>(kTrayGpus));
    for (int gpu = 0; gpu < kTrayGpus; ++gpu) {
      CHECK(gpus[gpu].index == gpu);
      CHECK_STR(gpus[gpu].card, "card" + std::to_string(1 + kTrayCardsPerGpu * gpu));
      CHECK_STR(gpus[gpu].pci, "000" + std::to_string(gpu + 1) + ":01:00.0");
      CHECK_STR(gpus[gpu].device_path, dev_root + "/cbl-cfg-ifoe.cfg." + std::to_string(2 * gpu));
      if (mori_order.size() == static_cast<size_t>(kTrayGpus)) {
        CHECK_STR(mori_order[gpu], gpus[gpu].card);
      }
    }
  }
}

// Two network ports (station 0, ports 0 and 1) with every counter.
UaloePorts TwoUaloePorts() {
  UaloePorts ports;
  ports.count = 2;
  ports.mask = (1u << kUaloeNumCounters) - 1;
  ports.netport[1] = 1;
  return ports;
}

std::unique_ptr<UaloeRecord> MakeUaloeRecord(uint64_t real_ns, uint64_t generation,
                                             uint64_t firmware_ms) {
  auto record = std::make_unique<UaloeRecord>();
  std::memset(static_cast<void*>(record.get()), 0, sizeof(UaloeRecord));
  record->real_ns = real_ns;
  record->snapshot.generation = generation;
  record->snapshot.firmware_ms = firmware_ms;
  return record;
}

void TestUaloeRates() {
  UaloeRateCalc calc("e", "h", 2, TwoUaloePorts(), 50e9);
  const uint64_t start_ns = 1000000000123456789ull;
  auto record = MakeUaloeRecord(start_ns, 10, 5000);
  record->snapshot.counters[0][kUaloeTxBytes] = 1000;
  record->snapshot.counters[1][kUaloeTxBytes] = 2000;
  record->snapshot.counters[0][kUaloeReqTxBytes] = 100;
  record->snapshot.counters[1][kUaloeReqTxBytes] = 200;
  record->snapshot.counters[1][kUaloeFecCorrected] = 5;
  calc.Add(*record);
  CHECK(calc.pending() == 0);  // first record: no interval

  record->real_ns = start_ns + 1000000000;  // 1 s later: port 0 sent 5 GB, port 1 nothing
  record->snapshot.generation = 11;
  record->snapshot.firmware_ms = 6000;
  record->snapshot.counters[0][kUaloeTxBytes] += 5000000000ull;
  record->snapshot.counters[0][kUaloeReqTxBytes] += 4000000000ull;
  record->snapshot.counters[1][kUaloeReqTxBytes] += 1;
  record->snapshot.counters[1][kUaloeFecCorrected] += 7;
  record->snapshot.counters[1][kUaloeTxXoff] += 3;
  record->snapshot.counters[1][kUaloeRxXoff] += 4;
  record->snapshot.counters[1][kUaloeTxXoffDelay] += 77;
  record->snapshot.counters[1][kUaloeLinkStatus] = 3;
  calc.Add(*record);
  // interval, 2 ports x (2 dirs x (bytes, rate) + 7 events + XOFF delay + status), 2 classes x
  // 2 dirs x 2, and of the one station 8 kinds of cycles and the cycles of the interval
  CHECK(calc.stats().intervals == 1 && calc.pending() == 1 + 2 * (4 + 7 + 1 + 1) + 8 + 8 + 1);

  record->real_ns = start_ns + 1500000000;  // the same snapshot again
  calc.Add(*record);
  CHECK(calc.stats().stale == 1 && calc.stats().intervals == 1);

  record->real_ns = start_ns + 3000000000ull;  // 2 s later (one snapshot missed)
  record->snapshot.generation = 13;
  record->snapshot.firmware_ms = 8000;
  record->snapshot.counters[0][kUaloeTxBytes] = 500;  // went down: no point
  // 125 GB/s on a 50 GB/s port: not physical
  record->snapshot.counters[1][kUaloeTxBytes] += 250000000000ull;
  record->snapshot.counters[1][kUaloeRxBytes] += 20000000000ull;  // 10 GB/s
  calc.Add(*record);
  CHECK(calc.stats().intervals == 2 && calc.stats().decreases == 1 &&
        calc.stats().implausible == 1);

  std::string out;
  calc.Flush(&out);
  CHECK(calc.pending() == 0);
  const std::string time1 = "1000000001123";
  const std::string time2 = "1000000003123";
  const std::string labels = "\",\"experiment\":\"e\",\"host\":\"h\",\"gpu\":\"2\"";
  auto has = [&out](const std::string& line) { return out.find(line + "\n") != std::string::npos; };
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_interval_seconds" + labels +
            ",\"ports\":\"2\",\"port_max_bytes_per_second\":\"50000000000\"},"
            "\"values\":[1.000000000,2.000000000],\"timestamps\":[" +
            time1 + "," + time2 + "]}"));
  const std::string port0_labels = labels + ",\"station\":\"0\",\"netport\":\"0\"";
  const std::string port1_labels = labels + ",\"station\":\"0\",\"netport\":\"1\"";
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_bytes" + port0_labels +
            ",\"dir\":\"tx\"},\"values\":[5000000000],\"timestamps\":[" + time1 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_rate_bytes_per_second" + port0_labels +
            ",\"dir\":\"tx\"},\"values\":[5e+09],\"timestamps\":[" + time1 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_bytes" + port1_labels +
            ",\"dir\":\"tx\"},\"values\":[0],\"timestamps\":[" + time1 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_rate_bytes_per_second" + port1_labels +
            ",\"dir\":\"rx\"},\"values\":[0,1e+10],\"timestamps\":[" + time1 + "," + time2 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_class_bytes" + labels +
            ",\"class\":\"req\",\"dir\":\"tx\"},\"values\":[4000000001,0],\"timestamps\":[" +
            time1 + "," + time2 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_class_rate_bytes_per_second" + labels +
            ",\"class\":\"res\",\"dir\":\"rx\"},\"values\":[0,0],\"timestamps\":[" + time1 + "," +
            time2 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_events" + port1_labels +
            ",\"kind\":\"fec_corrected\"},\"values\":[7,0],\"timestamps\":[" + time1 + "," + time2 +
            "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_port_status" + port1_labels +
            "},\"values\":[3,3],\"timestamps\":[" + time1 + "," + time2 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_events" + port1_labels +
            ",\"kind\":\"tx_xoff\"},\"values\":[3,0],\"timestamps\":[" + time1 + "," + time2 +
            "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_events" + port1_labels +
            ",\"kind\":\"rx_xoff\"},\"values\":[4,0],\"timestamps\":[" + time1 + "," + time2 +
            "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_xoff_delay" + port1_labels +
            "},\"values\":[77,0],\"timestamps\":[" + time1 + "," + time2 + "]}"));
  CHECK(has("{\"metric\":{\"__name__\":\"ualoe_xoff_delay" + port0_labels +
            "},\"values\":[0,0],\"timestamps\":[" + time1 + "," + time2 + "]}"));

  // The firmware timestamp went back (the firmware restarted): a new baseline, no interval.
  record->real_ns = start_ns + 4000000000ull;
  record->snapshot.generation = 1;
  record->snapshot.firmware_ms = 100;
  calc.Add(*record);
  record->real_ns = start_ns + 5000000000ull;
  record->snapshot.generation = 2;
  record->snapshot.firmware_ms = 1100;
  calc.Add(*record);
  CHECK(calc.stats().intervals == 3 && calc.stats().stale == 2 && calc.stats().decreases == 1);

  // Counters the firmware does not deliver get no series.
  UaloePorts bare = TwoUaloePorts();
  bare.mask = 1u << kUaloeTxBytes | 1u << kUaloeRxBytes;
  UaloeRateCalc bare_calc("e", "h", 0, bare, 0);
  bare_calc.Add(*MakeUaloeRecord(start_ns, 1, 1000));
  bare_calc.Add(*MakeUaloeRecord(start_ns + 1000000000, 2, 2000));
  CHECK(bare_calc.pending() == 1 + 2 * 4);
  out.clear();
  bare_calc.Flush(&out);
  CHECK(out.find("ualoe_class") == std::string::npos &&
        out.find("ualoe_events") == std::string::npos &&
        out.find("ualoe_xoff_delay") == std::string::npos &&
        out.find("ualoe_port_status") == std::string::npos &&
        out.find("ualoe_station") == std::string::npos);
}

// What a station counts: the cycles in which data waited in it, and the cycles of the interval.
void TestUaloeStationCycles() {
  // Stations 0 and 5 with two ports each: a station's counters are in the row of its port 0.
  UaloePorts ports;
  ports.count = 4;
  ports.mask = (1u << kUaloeNumCounters) - 1;
  ports.station[2] = ports.station[3] = 5;
  ports.netport[1] = ports.netport[3] = 1;
  UaloeRateCalc calc("e", "h", 2, ports, 50e9);
  const uint64_t start_ns = 1000000000123456789ull;
  auto record = MakeUaloeRecord(start_ns, 10, 5000);
  uint64_t* station0 = record->snapshot.counters[0];
  uint64_t* station5 = record->snapshot.counters[2];
  for (int counter = kUaloeTxWriteDataFullCycles; counter <= kUaloeRxResponseHeldCycles;
       ++counter) {
    station0[counter] = 1000000 + counter;  // they have counted before
    station5[counter] = 2000000 + counter;
  }
  calc.Add(*record);

  // 1 s. Station 0 only writes: its write data buffer was full in 300 cycles, empty in 500 and
  // partly filled in the other 200. Its read data buffer, empty in all 1000, has their number.
  record->real_ns = start_ns + 1000000000;
  record->snapshot.generation = 11;
  record->snapshot.firmware_ms = 6000;
  station0[kUaloeTxWriteDataFullCycles] += 300;
  station0[kUaloeTxWriteDataEmptyCycles] += 500;
  station0[kUaloeTxReadDataEmptyCycles] += 1000;
  station0[kUaloeTxValidCycles] += 700;
  station0[kUaloeTxStallCycles] += 50;
  station0[kUaloeRxRequestStallCycles] += 40;
  station0[kUaloeRxResponseStallCycles] += 30;
  station0[kUaloeRxRequestHeldCycles] += 20;
  station0[kUaloeRxResponseHeldCycles] += 10;
  // Station 5 is only read from.
  station5[kUaloeTxWriteDataEmptyCycles] += 1000;
  station5[kUaloeTxReadDataFullCycles] += 250;
  station5[kUaloeTxReadDataEmptyCycles] += 350;
  // A row of a station's other port has no counters of the station.
  record->snapshot.counters[1][kUaloeTxWriteDataFullCycles] = 999;
  calc.Add(*record);
  // interval, 4 ports x (2 dirs x (bytes, rate) + 7 events + XOFF delay + status), 2 classes x
  // 2 dirs x 2, 2 stations x (8 kinds of cycles + the cycles of the interval)
  CHECK(calc.pending() == 1 + 4 * (4 + 7 + 1 + 1) + 8 + 2 * (8 + 1));

  // 2 s. Station 0 writes and is read from: 2000 cycles, of which the write data buffer was
  // partly filled in 400 and the read data buffer in 100. The buffers give 1900.
  record->real_ns = start_ns + 3000000000ull;
  record->snapshot.generation = 13;
  record->snapshot.firmware_ms = 8000;
  station0[kUaloeTxWriteDataFullCycles] += 100;
  station0[kUaloeTxWriteDataEmptyCycles] += 1500;
  station0[kUaloeTxReadDataFullCycles] += 600;
  station0[kUaloeTxReadDataEmptyCycles] += 1300;
  // Counters of station 5 went down: no point of theirs, and no cycles of the interval.
  station5[kUaloeTxReadDataEmptyCycles] -= 1;
  station5[kUaloeTxWriteDataEmptyCycles] += 2000;
  station5[kUaloeRxRequestHeldCycles] -= 1;
  calc.Add(*record);
  CHECK(calc.stats().intervals == 2 && calc.stats().decreases == 2);

  // 1 s. The full cycles of station 5 went down: counted once, though two series need them.
  record->real_ns = start_ns + 4000000000ull;
  record->snapshot.generation = 14;
  record->snapshot.firmware_ms = 9000;
  station5[kUaloeTxReadDataFullCycles] -= 1;
  station5[kUaloeTxReadDataEmptyCycles] += 1000;
  station5[kUaloeTxWriteDataEmptyCycles] += 1000;
  calc.Add(*record);
  CHECK(calc.stats().intervals == 3 && calc.stats().decreases == 3);

  std::string out;
  calc.Flush(&out);
  const std::string times = "\"timestamps\":[1000000001123,1000000003123,1000000004123]}";
  const std::string labels = "\",\"experiment\":\"e\",\"host\":\"h\",\"gpu\":\"2\"";
  auto has = [&out](const std::string& line) { return out.find(line + "\n") != std::string::npos; };
  auto cycles = [&labels](const char* station, const char* kind) {
    return "{\"metric\":{\"__name__\":\"ualoe_station_cycles" + labels + ",\"station\":\"" +
           station + "\",\"kind\":\"" + kind + "\"},\"values\":";
  };
  auto interval_cycles = [&labels](const char* station) {
    return "{\"metric\":{\"__name__\":\"ualoe_station_interval_cycles" + labels +
           ",\"station\":\"" + station + "\"},\"values\":";
  };
  CHECK(has(cycles("0", "tx_write_data_full") + "[300,100,0]," + times));
  CHECK(has(cycles("0", "tx_read_data_full") + "[0,600,0]," + times));
  CHECK(has(cycles("0", "tx_valid") + "[700,0,0]," + times));
  CHECK(has(cycles("0", "tx_stall") + "[50,0,0]," + times));
  CHECK(has(cycles("0", "rx_request_stall") + "[40,0,0]," + times));
  CHECK(has(cycles("0", "rx_response_stall") + "[30,0,0]," + times));
  CHECK(has(cycles("0", "rx_request_held") + "[20,0,0]," + times));
  CHECK(has(cycles("0", "rx_response_held") + "[10,0,0]," + times));
  CHECK(has(interval_cycles("0") + "[1000,1900,0]," + times));
  CHECK(has(cycles("5", "tx_write_data_full") + "[0,0,0]," + times));
  CHECK(has(cycles("5", "tx_read_data_full") +
            "[250,0],\"timestamps\":[1000000001123,1000000003123]}"));
  CHECK(
      has(cycles("5", "rx_request_held") + "[0,0],\"timestamps\":[1000000001123,1000000004123]}"));
  CHECK(has(interval_cycles("5") + "[1000],\"timestamps\":[1000000001123]}"));
  // 2 stations x 8 kinds: the empty cycles are no kind, and a station's series have no port.
  size_t series = 0;
  std::istringstream lines(out);
  for (std::string line; std::getline(lines, line);) {
    if (line.find("ualoe_station") == std::string::npos) continue;
    series += line.find("ualoe_station_cycles") != std::string::npos;
    CHECK(line.find("netport") == std::string::npos && line.find("empty") == std::string::npos);
  }
  CHECK(series == 2 * 8);

  // Firmware that counts one buffer only: the cycles of the interval are that buffer's.
  auto two_intervals = [&](uint32_t mask) {
    UaloePorts some = ports;
    some.mask = mask;
    UaloeRateCalc some_calc("e", "h", 2, some, 50e9);
    auto first = MakeUaloeRecord(start_ns, 10, 5000);
    some_calc.Add(*first);
    first->real_ns = start_ns + 1000000000;
    first->snapshot.firmware_ms = 6000;
    first->snapshot.counters[0][kUaloeTxWriteDataFullCycles] = 300;
    first->snapshot.counters[0][kUaloeTxWriteDataEmptyCycles] = 500;
    first->snapshot.counters[0][kUaloeTxReadDataEmptyCycles] = 1000;
    some_calc.Add(*first);
    out.clear();
    some_calc.Flush(&out);
  };
  const uint32_t all = (1u << kUaloeNumCounters) - 1;
  const uint32_t read_buffer = 1u << kUaloeTxReadDataFullCycles | 1u << kUaloeTxReadDataEmptyCycles;
  const uint32_t write_buffer =
      1u << kUaloeTxWriteDataFullCycles | 1u << kUaloeTxWriteDataEmptyCycles;
  const std::string one_time = "\"timestamps\":[1000000001123]}";
  two_intervals(all & ~read_buffer);
  CHECK(has(interval_cycles("0") + "[800]," + one_time) &&
        has(cycles("0", "tx_write_data_full") + "[300]," + one_time) &&
        out.find("tx_read_data_full") == std::string::npos);
  // ... only when it counts both the full and the empty cycles of one.
  two_intervals(all & ~(1u << kUaloeTxReadDataFullCycles));
  CHECK(has(interval_cycles("0") + "[800]," + one_time));
  two_intervals(all & ~(1u << kUaloeTxReadDataFullCycles | 1u << kUaloeTxWriteDataEmptyCycles));
  CHECK(out.find("ualoe_station_interval_cycles") == std::string::npos &&
        has(cycles("0", "tx_write_data_full") + "[300]," + one_time) &&
        has(cycles("0", "tx_stall") + "[0]," + one_time));
  two_intervals(all & ~(read_buffer | write_buffer));
  CHECK(out.find("ualoe_station_interval_cycles") == std::string::npos &&
        out.find("data_full") == std::string::npos &&
        has(cycles("0", "rx_request_held") + "[0]," + one_time));
}

// Writes a recording of `count` records, one per second, port 0 sending 1 GB/s.
UaloeFileHeader WriteUaloeRecording(const fs::path& path, int gpu_index, const char* host,
                                    const char* experiment, int count, const char* tail = "") {
  UaloeGpu gpu;
  gpu.index = gpu_index;
  gpu.card = "card9";
  gpu.pci = "0002:01:00.0";
  const UaloeFileHeader header =
      MakeUaloeHeader(gpu, TwoUaloePorts(), 50e9, host, experiment, 50000000);
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(&header), sizeof(header));
  for (int i = 0; i < count; ++i) {
    auto record =
        MakeUaloeRecord(1000000000000000000ull + i * 1000000000ull, 100 + i, 5000 + i * 1000);
    record->snapshot.counters[0][kUaloeTxBytes] = i * 1000000000ull;
    record->snapshot.counters[1][kUaloeRxBytes] = i * 7;
    file.write(reinterpret_cast<const char*>(record.get()), UaloeRecordBytes(2));
  }
  file << tail;
  return header;
}

void TestUaloeRecordingFile() {
  TempDir temp;
  const std::string path = (temp.path / "xgmi_ualoe_gpu1.bin").string();
  WriteUaloeRecording(path, 1, "n1", "exp9", 3, "0123456789");  // killed mid-write
  UaloeRecording recording;
  std::string error;
  CHECK(ReadUaloeRecording(path, &recording, &error));
  CHECK(recording.count == 3 && recording.partial_bytes == 10);
  CHECK(recording.header.gpu_index == 1 && recording.header.num_ports == 2 &&
        recording.header.port_max == 50e9);
  CHECK(recording.header.record_bytes == 8 * (6 + 2 * kUaloeNumCounters));
  CHECK_STR(recording.header.host, "n1");
  CHECK_STR(recording.header.experiment, "exp9");
  CHECK_STR(recording.header.pci, "0002:01:00.0");
  CHECK(SameUaloePorts(UaloePortsOf(recording.header), TwoUaloePorts()) &&
        UaloePortsOf(recording.header).mask == TwoUaloePorts().mask);
  auto record = MakeUaloeRecord(0, 0, 0);
  recording.Get(2, record.get());
  CHECK(record->snapshot.generation == 102 && record->snapshot.firmware_ms == 7000 &&
        record->real_ns == 1000000002000000000ull);
  CHECK(record->snapshot.counters[0][kUaloeTxBytes] == 2000000000ull &&
        record->snapshot.counters[1][kUaloeRxBytes] == 14);

  std::ofstream(path, std::ios::binary) << std::string(2000, 'x');
  CHECK(!ReadUaloeRecording(path, &recording, &error) &&
        error.find("not an xgmi-netmon") != std::string::npos);
  // An XGMI recording is not a UALoE recording, and the other way round.
  WriteUaloeRecording(path, 1, "n1", "exp9", 1);
  XgmiFileHeader xgmi_header;
  std::vector<XgmiRecord> xgmi_records;
  size_t partial = 0;
  CHECK(!ReadXgmiRecording(path, &xgmi_header, &xgmi_records, &partial, &error));
}

// Writes a recording as xgmi-netmon wrote it when it had `num_counters` counters per port: the
// same header, and in a record the head and the first `num_counters` values of each of the two
// ports. Record i has i in every counter c of port 0 times c + 1, and 7 * i in rx bytes of port 1.
void WriteOlderUaloeRecording(const fs::path& path, uint32_t num_counters, int count,
                              uint32_t record_bytes = 0, uint32_t counter_mask = 0) {
  UaloeGpu gpu;
  gpu.card = "card9";
  gpu.pci = "0002:01:00.0";
  UaloePorts ports = TwoUaloePorts();
  ports.mask =
      counter_mask ? counter_mask : static_cast<uint32_t>((uint64_t{1} << num_counters) - 1);
  UaloeFileHeader header = MakeUaloeHeader(gpu, ports, 50e9, "n1", "exp9", 50000000);
  header.num_counters = num_counters;
  header.record_bytes = record_bytes ? record_bytes : 8 * (6 + 2 * num_counters);
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(&header), sizeof(header));
  for (int i = 0; i < count; ++i) {
    std::vector<uint64_t> words = {0, 0,          1000000000000000000ull + i * 1000000000ull,
                                   0, 100ull + i, 5000ull + i * 1000};
    for (uint32_t counter = 0; counter < num_counters; ++counter) {
      words.push_back(static_cast<uint64_t>(i) * (counter + 1));
    }
    for (uint32_t counter = 0; counter < num_counters; ++counter) {
      words.push_back(counter == kUaloeRxBytes ? 7ull * i : 0);
    }
    file.write(reinterpret_cast<const char*>(words.data()),
               static_cast<std::streamsize>(words.size() * 8));
  }
}

void TestUaloeOlderRecording() {
  // A recording made before the counters of where data waited were added still reads and
  // imports: its records are shorter, and it has no series of those counters.
  TempDir temp;
  fs::create_directories(temp.path / "old");
  const std::string path = (temp.path / "old" / "xgmi_ualoe_gpu0.bin").string();
  WriteOlderUaloeRecording(path, kUaloeMinCounters, 3);
  CHECK(kUaloeMinCounters == 15 && fs::file_size(path) == 1024 + 3 * 8 * (6 + 2 * 15));
  UaloeRecording recording;
  std::string error;
  CHECK(ReadUaloeRecording(path, &recording, &error));
  CHECK(recording.count == 3 && recording.partial_bytes == 0 &&
        recording.header.num_counters == 15 && recording.header.record_bytes == 8 * (6 + 2 * 15));
  if (recording.count != 3) return;
  CHECK(UaloePortsOf(recording.header).mask == (1u << 15) - 1);
  auto record = std::make_unique<UaloeRecord>();
  std::memset(static_cast<void*>(record.get()), 0xff, sizeof(UaloeRecord));
  recording.Get(2, record.get());
  CHECK(record->snapshot.generation == 102 && record->snapshot.firmware_ms == 7000 &&
        record->real_ns == 1000000002000000000ull);
  for (int counter = 0; counter < kUaloeNumCounters; ++counter) {
    const uint64_t expected = counter < 15 ? 2ull * (counter + 1) : 0;
    CHECK(record->snapshot.counters[0][counter] == expected);
    CHECK(record->snapshot.counters[1][counter] == (counter == kUaloeRxBytes ? 14u : 0u));
  }
  // The rows past its ports are not touched.
  CHECK(record->snapshot.counters[2][0] == ~0ull);

  FakeVm vm;
  ImportOptions options;
  options.dirs = {(temp.path / "old").string()};
  options.url = vm.url();
  CHECK(RunImport(options) == 0);
  const std::string imported = vm.imported();
  CHECK(imported.find("\"ualoe_bytes\",\"experiment\":\"exp9\",\"host\":\"n1\",\"gpu\":\"0\","
                      "\"station\":\"0\",\"netport\":\"0\",\"dir\":\"tx\"},\"values\":[1,1],") !=
        std::string::npos);
  CHECK(imported.find("\"kind\":\"rx_pause\"},\"values\":[13,13],") != std::string::npos);
  CHECK(imported.find("ualoe_station") == std::string::npos &&
        imported.find("xoff") == std::string::npos);
  // ... the same points as before the counters were added: 2 intervals x (the interval, 2 ports
  // x (2 dirs x (bytes, rate) + 5 events + status), 2 classes x 2 dirs x 2).
  size_t points = 0;
  std::istringstream lines(imported);
  for (std::string line; std::getline(lines, line);) {
    const size_t values = line.find("\"values\":[");
    const size_t end = line.find(']', values);
    CHECK(values != std::string::npos && end != std::string::npos);
    if (values == std::string::npos || end == std::string::npos) break;
    points += 1 + std::count(line.begin() + static_cast<std::ptrdiff_t>(values),
                             line.begin() + static_cast<std::ptrdiff_t>(end), ',');
  }
  CHECK(points == 2 * (1 + 2 * (4 + 5 + 1) + 8));
  // A header that says the firmware delivered counters the records do not have: they are not
  // there.
  WriteOlderUaloeRecording(path, 15, 3, 0, ~0u);
  CHECK(ReadUaloeRecording(path, &recording, &error) && recording.header.counter_mask == ~0u &&
        UaloePortsOf(recording.header).mask == 0x7fff);

  // A recording with fewer counters than there ever were, whose record size does not go with
  // its counters, or with counters this version does not know, is not read.
  WriteOlderUaloeRecording(path, 14, 3);
  CHECK(!ReadUaloeRecording(path, &recording, &error) &&
        error.find("14 counters not supported") != std::string::npos);
  WriteOlderUaloeRecording(path, 15, 3, 8 * (6 + 2 * kUaloeNumCounters));
  CHECK(!ReadUaloeRecording(path, &recording, &error) &&
        error.find("not supported") != std::string::npos);
  WriteOlderUaloeRecording(path, kUaloeNumCounters + 1, 3);
  const bool refused = !ReadUaloeRecording(path, &recording, &error);
  CHECK(refused && error.find("recorded by a newer xgmi-netmon") != std::string::npos);
  if (!refused) return;
  CHECK(RunImport(options) == 1);
  // One of today's counters short: still a recording (of a version in between).
  WriteOlderUaloeRecording(path, kUaloeNumCounters - 1, 3);
  CHECK(ReadUaloeRecording(path, &recording, &error) && recording.count == 3);
  if (recording.count != 3) return;
  CHECK(UaloePortsOf(recording.header).mask == (1u << (kUaloeNumCounters - 1)) - 1);
  std::memset(static_cast<void*>(record.get()), 0xff, sizeof(UaloeRecord));
  recording.Get(1, record.get());
  CHECK(record->snapshot.counters[0][kUaloeNumCounters - 2] == kUaloeNumCounters - 1 &&
        record->snapshot.counters[0][kUaloeNumCounters - 1] == 0 &&
        record->snapshot.counters[1][kUaloeRxBytes] == 7);
}

void TestUaloeImport() {
  TempDir temp;
  fs::create_directories(temp.path / "e1" / "h1");
  const UaloeFileHeader header =
      WriteUaloeRecording(temp.path / "e1" / "h1" / "xgmi_ualoe_gpu0.bin", 0, "h1", "e1", 20);
  std::string expect;
  UaloeRateCalc calc("e1", "h1", 0, UaloePortsOf(header), header.port_max);
  UaloeRecording recording;
  std::string error;
  CHECK(ReadUaloeRecording((temp.path / "e1" / "h1" / "xgmi_ualoe_gpu0.bin").string(), &recording,
                           &error));
  auto record = MakeUaloeRecord(0, 0, 0);
  for (size_t i = 0; i < recording.count; ++i) {
    recording.Get(i, record.get());
    calc.Add(*record);
  }
  calc.Flush(&expect);
  CHECK(calc.stats().intervals == 19);
  CHECK(expect.find("\"dir\":\"tx\"},\"values\":[1e+09,1e+09,") != std::string::npos);

  FakeVm vm;
  ImportOptions options;
  options.dirs = {(temp.path / "e1" / "h1").string()};
  options.url = vm.url();
  CHECK(RunImport(options) == 0);
  CHECK(vm.imported() == expect);  // same points as the live push would write

  vm.series_body = R"({"status":"success","data":[{"__name__":"ualoe_interval_seconds"}]})";
  CHECK(RunImport(options) == 1);  // data present, no --replace
  options.replace = true;
  CHECK(RunImport(options) == 0);
  // the check and the delete cover the ualoe_* series
  bool looked = false;
  bool deleted = false;
  for (const auto& request : vm.requests()) {
    looked |= request.path.find("/api/v1/series") != std::string::npos &&
              request.path.find("%28xgmi%7Cualoe%29_interval_seconds") != std::string::npos;
    deleted |= request.path.find("delete_series") != std::string::npos &&
               request.path.find("%28xgmi%7Cualoe%29_.%2A") != std::string::npos;
  }
  CHECK(looked && deleted);
}

void TestUaloeRecordEndToEnd() {
  // Static snapshot files: the generation never changes, so one record per GPU.
  TempDir temp;
  MakeFakeUaloeSysfs(temp.path, Fixture(kUaloeFixture));
  FakeVm vm;
  RecordOptions options;
  options.output_dir = (temp.path / "exp7" / "{host}").string();
  options.duration_s = 0.4;
  options.push_url = vm.url();
  options.host_id = "nodeA";
  options.drm_root = (temp.path / "drm").string();
  options.dev_root = (temp.path / "dev").string();
  CHECK(RunRecord(options) == 0);
  const fs::path dir = temp.path / "exp7" / "nodeA";
  for (const char* name : {"xgmi_ualoe_gpu0.bin", "xgmi_ualoe_gpu1.bin"}) {
    UaloeRecording recording;
    std::string error;
    CHECK(ReadUaloeRecording((dir / name).string(), &recording, &error));
    CHECK(recording.count == 1 && recording.partial_bytes == 0);
    CHECK(recording.header.num_ports == 36 && recording.header.port_max == 50e9 &&
          recording.header.period_ns == 50000000);
    CHECK_STR(recording.header.experiment, "exp7");
    CHECK_STR(recording.header.host, "nodeA");
    if (recording.count == 1) {
      auto record = MakeUaloeRecord(0, 0, 0);
      recording.Get(0, record.get());
      CHECK(record->snapshot.generation == 312019 && record->snapshot.firmware_ms == 312062716 &&
            record->t1_mono_ns >= record->t0_mono_ns);
      CHECK(record->snapshot.counters[35][kUaloeTxBytes] == 84066987264558ull);
    }
  }
  CHECK(!fs::exists(dir / "xgmi_gpu0.bin"));
  const std::string meta = ReadFile((dir / "xgmi_meta.json").string());
  CHECK(meta.find("\"status\": \"complete\"") != std::string::npos);
  CHECK(meta.find("\"links\": \"ualoe\"") != std::string::npos);
  CHECK(meta.find("\"ports\": 36") != std::string::npos);
  CHECK(meta.find("\"snapshots\": 1,") != std::string::npos);
  CHECK(fs::exists(dir / "xgmi.lock"));
  CHECK(RunRecord(options) == 1);  // a recording is never overwritten

  // The recording imports (one record per GPU: no interval, so no point).
  FakeVm vm2;
  ImportOptions import_options;
  import_options.dirs = {dir.string()};
  import_options.url = vm2.url();
  CHECK(RunImport(import_options) == 0);
  CHECK(vm2.imported().empty());

  // A telemetry device that cannot be opened fails the recording before anything is written.
  fs::remove(temp.path / "dev" / "cbl-cfg-ifoe.cfg.2");
  options.output_dir = (temp.path / "exp8" / "{host}").string();
  CHECK(RunRecord(options) == 1);
  CHECK(!fs::exists(temp.path / "exp8"));
}

// The firmware of one GPU, for a telemetry "device" that is a file holding the capture: every
// Deliver() is the next snapshot, 1 s later for the firmware, in which port 0 has sent 1 GB more
// and the write data buffer of station 0 was full in kFullCyclesPerSecond more cycles.
// The driver hands out whole snapshots only. Here the file changes in place, so the NETPORT
// footer is written first and the NETPORT header last: a reader that overlaps the change finds
// generations that differ and reads again.
class FakeUaloeFirmware {
 public:
  FakeUaloeFirmware(const std::string& path, const std::string& capture)
      : fd_(open(path.c_str(), O_WRONLY)) {
    LocateFixtureDataset(capture, kFixtureNetport, &netport_offset_, &netport_footer_offset_);
    for (const int category : {kFixtureIfoe, kFixturePfc, kFixtureDerivedNetport}) {
      size_t header_offset;
      size_t footer_offset;
      LocateFixtureDataset(capture, category, &header_offset, &footer_offset);
      other_generation_offsets_.push_back(header_offset + 16);
      other_generation_offsets_.push_back(footer_offset + 16);
    }
    // NETPORT_TX_TOTAL_BYTES of port 0, IFOE_SDP_TX_PACK_ORIG_DATA_EB_FULL of station 0
    tx_offset_ = FixtureValueOffset(capture, kFixtureNetport, 0x4000001, 0);
    full_offset_ = FixtureValueOffset(capture, kFixtureIfoe, 0xa, 0);
    generation_ = GetWord(capture, 0);
    firmware_ms_ = GetWord(capture, netport_offset_ + 24);
    tx_bytes_ = GetWord(capture, tx_offset_);
    full_cycles_ = GetWord(capture, full_offset_);
  }
  ~FakeUaloeFirmware() { close(fd_); }
  // `generations` > 1: the snapshots in between were never delivered. `half_ms`: stops for that
  // long half way, when the generation count already announces the snapshot.
  void Deliver(uint64_t generations = 1, int half_ms = 0) {
    generation_ += generations;
    firmware_ms_ += 1000 * generations;
    tx_bytes_ += 1000000000ull * generations;
    full_cycles_ += kFullCyclesPerSecond * generations;
    Put(netport_footer_offset_ + 16, generation_);
    if (half_ms) {
      Put(0, generation_);
      std::this_thread::sleep_for(std::chrono::milliseconds(half_ms));
    }
    Put(tx_offset_, tx_bytes_);
    Put(full_offset_, full_cycles_);
    Put(netport_offset_ + 24, firmware_ms_);
    for (const size_t offset : other_generation_offsets_) Put(offset, generation_);
    Put(netport_offset_ + 16, generation_);
    Put(0, generation_);  // the generation count the recorder polls
  }
  bool ok() const { return ok_; }
  // In each second of the firmware, the write data buffer of station 0 is full for this long.
  static constexpr uint64_t kFullCyclesPerSecond = 600000000;

 private:
  void Put(size_t offset, uint64_t word) {
    if (pwrite(fd_, &word, 8, static_cast<off_t>(offset)) != 8) ok_ = false;
  }
  int fd_;
  bool ok_ = true;
  size_t netport_offset_ = 0;
  size_t netport_footer_offset_ = 0;
  size_t tx_offset_ = 0;
  size_t full_offset_ = 0;
  // where IFOE, PFC and DERIVED_NETPORT have their generation
  std::vector<size_t> other_generation_offsets_;
  uint64_t generation_ = 0;
  uint64_t firmware_ms_ = 0;
  uint64_t tx_bytes_ = 0;
  uint64_t full_cycles_ = 0;
};

void TestUaloeRecordLive() {
  // The sampler while the firmware of GPU 0 delivers a snapshot every 20 ms: now and then one is
  // lost, and one is there in two halves, 60 ms apart.
  TempDir temp;
  const std::string capture = Fixture(kUaloeFixture);
  MakeFakeUaloeSysfs(temp.path, capture);
  FakeVm vm;
  RecordOptions options;
  options.output_dir = (temp.path / "exp5" / "{host}").string();
  options.duration_s = 0.5;
  options.period_ns = 1000000;
  options.push_url = vm.url();
  options.host_id = "nodeA";
  options.drm_root = (temp.path / "drm").string();
  options.dev_root = (temp.path / "dev").string();
  const fs::path dir = temp.path / "exp5" / "nodeA";
  FakeUaloeFirmware firmware((temp.path / "dev" / "cbl-cfg-ifoe.cfg.0").string(), capture);
  std::atomic<bool> stop{false};
  std::thread firmware_thread([&] {
    // The recorder reads a snapshot of each GPU, then writes xgmi_meta.json and starts.
    while (!stop && !fs::exists(dir / "xgmi_meta.json")) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (int i = 0; !stop; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      firmware.Deliver(i % 4 == 2 ? 2 : 1, i == 5 ? 60 : 0);
    }
  });
  const int rc = RunRecord(options);
  stop = true;
  firmware_thread.join();
  CHECK(rc == 0 && firmware.ok());

  UaloeRecording recording;
  std::string error;
  CHECK(ReadUaloeRecording((dir / "xgmi_ualoe_gpu0.bin").string(), &recording, &error));
  CHECK(recording.count >= 5 && recording.partial_bytes == 0);
  // Every record is a whole snapshot, once: bytes and firmware time go with the generation.
  auto earlier = MakeUaloeRecord(0, 0, 0);
  auto later = MakeUaloeRecord(0, 0, 0);
  uint64_t missed = 0;
  for (size_t i = 1; i < recording.count; ++i) {
    recording.Get(i - 1, earlier.get());
    recording.Get(i, later.get());
    const uint64_t generations = later->snapshot.generation - earlier->snapshot.generation;
    CHECK(later->snapshot.generation > earlier->snapshot.generation &&
          later->snapshot.firmware_ms - earlier->snapshot.firmware_ms == 1000 * generations);
    CHECK(later->snapshot.counters[0][kUaloeTxBytes] -
              earlier->snapshot.counters[0][kUaloeTxBytes] ==
          1000000000ull * generations);
    CHECK(later->snapshot.counters[0][kUaloeTxWriteDataFullCycles] -
              earlier->snapshot.counters[0][kUaloeTxWriteDataFullCycles] ==
          FakeUaloeFirmware::kFullCyclesPerSecond * generations);
    CHECK(later->snapshot.counters[35][kUaloeTxBytes] == 84066987264558ull &&
          later->snapshot.counters[34][kUaloeTxWriteDataFullCycles] == 2042097507131ull);
    missed += generations - 1;
  }
  CHECK(missed >= 1);
  const std::string meta = ReadFile((dir / "xgmi_meta.json").string());
  CHECK(meta.find("\"snapshots\": " + std::to_string(recording.count) +
                  ", \"missed_snapshots\": " + std::to_string(missed) + ",") != std::string::npos);
  // The half snapshot was not recorded: it was read again at every poll until it was whole.
  CHECK(meta.find("torn (generations differ)\"") != std::string::npos);
  // The GPU whose firmware delivered nothing new has its one record.
  CHECK(ReadUaloeRecording((dir / "xgmi_ualoe_gpu1.bin").string(), &recording, &error) &&
        recording.count == 1);
  // The live push: 1 GB per firmware second on port 0, whatever was missed.
  const std::string pushed = vm.imported();
  CHECK(pushed.find("\"ualoe_rate_bytes_per_second\",\"experiment\":\"exp5\","
                    "\"host\":\"nodeA\",\"gpu\":\"0\",\"station\":\"0\",\"netport\":\"0\","
                    "\"dir\":\"tx\"},\"values\":[1e+09") != std::string::npos);
  // ... and the cycles of station 0, of the one or two firmware seconds of the first interval.
  // No other counter of a buffer moves here, so these are all the cycles the buffers count.
  const std::string station0 =
      "\",\"experiment\":\"exp5\",\"host\":\"nodeA\",\"gpu\":\"0\",\"station\":\"0\"";
  for (const std::string& series :
       {"ualoe_station_cycles" + station0 + ",\"kind\":\"tx_write_data_full\"},\"values\":[",
        "ualoe_station_interval_cycles" + station0 + "},\"values\":["}) {
    CHECK(pushed.find(series + "600000000,") != std::string::npos ||
          pushed.find(series + "1200000000,") != std::string::npos);
  }
}

// Runs every test; returns the exit status of the test program.
int RunTests() {
  const std::pair<const char*, std::function<void()>> tests[] = {
      {"xgmi layout v1.8", TestXgmiLayoutV18},
      {"xgmi layout v1.9", TestXgmiLayoutV19},
      {"xgmi layout errors", TestXgmiLayoutErrors},
      {"xgmi port num", TestXgmiPortNum},
      {"xgmi discover", TestDiscoverXgmiGpus},
      {"xgmi rates", TestXgmiRates},
      {"xgmi rates bad snapshots", TestXgmiRatesBadSnapshots},
      {"xgmi recording file", TestXgmiRecordingFile},
      {"ring", TestRing},
      {"url", TestUrl},
      {"vm calls", TestVmCalls},
      {"xgmi import", TestXgmiImport},
      {"xgmi record end to end", TestXgmiRecordEndToEnd},
      {"ualoe snapshot", TestUaloeSnapshot},
      {"ualoe counter order", TestUaloeCounterOrder},
      {"ualoe snapshot waiting", TestUaloeSnapshotWaiting},
      {"ualoe snapshot errors", TestUaloeSnapshotErrors},
      {"ualoe device", TestUaloeDevice},
      {"ualoe discover", TestDiscoverUaloeGpus},
      {"ualoe discover partition modes", TestDiscoverUaloeGpusPartitionModes},
      {"ualoe rates", TestUaloeRates},
      {"ualoe station cycles", TestUaloeStationCycles},
      {"ualoe recording file", TestUaloeRecordingFile},
      {"ualoe older recording", TestUaloeOlderRecording},
      {"ualoe import", TestUaloeImport},
      {"ualoe record end to end", TestUaloeRecordEndToEnd},
      {"ualoe record live", TestUaloeRecordLive},
  };
  for (const auto& test : tests) {
    const int before = g_failures;
    test.second();
    std::fprintf(stderr, "%s %s\n", g_failures == before ? "ok  " : "FAIL", test.first);
  }
  std::fprintf(stderr, "%s (%d failed checks)\n", g_failures ? "FAILED" : "all passed", g_failures);
  return g_failures ? 1 : 0;
}

}  // namespace
}  // namespace mori::xgmi_netmon

int main() { return mori::xgmi_netmon::RunTests(); }
