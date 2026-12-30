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
// 6.16.6, v1.9 from amdgpu 6.16.13), a fake /sys/class/drm tree and a fake VictoriaMetrics.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "gpu_metrics.h"
#include "http.h"
#include "import.h"
#include "rates.h"
#include "recorder.h"
#include "recording.h"
#include "ring.h"
#include "summary.h"
#include "topology.h"
#include "vm.h"

namespace fs = std::filesystem;
using namespace xgmi;

namespace {

int g_failures = 0;

#define CHECK(c)                                                            \
  do {                                                                      \
    if (!(c)) {                                                             \
      std::fprintf(stderr, "  %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
      ++g_failures;                                                         \
    }                                                                       \
  } while (0)

#define CHECK_STR(a, b)                                                                        \
  do {                                                                                         \
    const std::string a_ = (a), b_ = (b);                                                      \
    if (a_ != b_) {                                                                            \
      std::fprintf(stderr, "  %s:%d: \"%s\"\n    != \"%s\"\n", __FILE__, __LINE__, a_.c_str(), \
                   b_.c_str());                                                                \
      ++g_failures;                                                                            \
    }                                                                                          \
  } while (0)

std::string ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string Fixture(const char* name) { return ReadFile(std::string(XGMI_FIXTURES) + "/" + name); }

const uint8_t* U8(const std::string& s) { return reinterpret_cast<const uint8_t*>(s.data()); }

struct TempDir {
  fs::path path;
  TempDir() {
    char tmpl[] = "/tmp/xgmi_netmon_test_XXXXXX";
    path = mkdtemp(tmpl);
  }
  ~TempDir() { fs::remove_all(path); }
};

// A fake VictoriaMetrics: records every request and answers by path.
class FakeVm {
 public:
  struct Request {
    std::string method, path, body;
  };
  std::string series_body = R"({"status":"success","data":[]})";
  std::atomic<bool> hang{false};
  std::atomic<bool> slow{false};  // read 64 KiB every 20 ms
  std::atomic<int> import_status{204};

  FakeVm() {
    fd_ = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof(a));
    listen(fd_, 16);
    socklen_t len = sizeof(a);
    getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    thread_ = std::thread([this] { Loop(); });
  }
  ~FakeVm() {
    stop_ = true;
    thread_.join();
    close(fd_);
  }
  std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
  std::vector<Request> requests() {
    std::lock_guard<std::mutex> g(mu_);
    return reqs_;
  }
  std::string imported() {
    std::string all;
    for (const Request& r : requests())
      if (r.path == "/api/v1/import") all += r.body;
    return all;
  }

 private:
  void Loop() {
    while (!stop_) {
      pollfd p{fd_, POLLIN, 0};
      if (poll(&p, 1, 20) <= 0) continue;
      const int c = accept(fd_, nullptr, nullptr);
      if (c < 0) continue;
      Handle(c);
      close(c);
    }
  }
  void Handle(int c) {
    std::string in;
    char buf[65536];
    size_t need = std::string::npos;
    while (need == std::string::npos || in.size() < need) {
      if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const ssize_t r = recv(c, buf, sizeof(buf), 0);
      if (r <= 0) return;
      in.append(buf, static_cast<size_t>(r));
      const size_t sep = in.find("\r\n\r\n");
      if (need == std::string::npos && sep != std::string::npos) {
        size_t cl = 0;
        const size_t h = in.find("Content-Length: ");
        if (h != std::string::npos && h < sep) cl = std::stoul(in.substr(h + 16));
        need = sep + 4 + cl;
      }
    }
    Request req;
    std::istringstream line(in.substr(0, in.find("\r\n")));
    line >> req.method >> req.path;
    req.body = in.substr(in.find("\r\n\r\n") + 4);
    {
      std::lock_guard<std::mutex> g(mu_);
      reqs_.push_back(req);
    }
    if (hang) {
      while (!stop_) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      return;
    }
    std::string status = "200 OK", body;
    if (req.path == "/health") {
      body = "OK";
    } else if (req.path.rfind("/api/v1/series", 0) == 0) {
      body = series_body;
    } else if (req.path == "/api/v1/import") {
      status =
          std::to_string(import_status.load()) + (import_status == 204 ? " No Content" : " Error");
    } else if (req.path.rfind("/api/v1/admin/tsdb/delete_series", 0) == 0) {
      status = "204 No Content";
    }
    const std::string out = "HTTP/1.1 " + status +
                            "\r\nContent-Length: " + std::to_string(body.size()) +
                            "\r\nConnection: close\r\n\r\n" + body;
    send(c, out.data(), out.size(), MSG_NOSIGNAL);
  }

  int fd_ = -1, port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::mutex mu_;
  std::vector<Request> reqs_;
};

Record MakeRecord(uint64_t real_ns, uint64_t fw, uint64_t rd1, uint64_t wr1) {
  Record r{};
  r.real_ns = real_ns;
  r.s.fw = fw;
  r.s.rd[1] = rd1;
  r.s.wr[1] = wr1;
  r.s.pcie_inst = rd1 + 7;
  return r;
}

// A fake /sys/class/drm with two connected GPUs (port 5 <-> port 5) backed by `metrics`.
void MakeFakeDrm(const fs::path& root, const std::string& metrics) {
  const struct {
    const char* card;
    const char* pci;
    const char* ports;
  } cards[] = {{"card0", "0000:05:00.0", "01:05 ->  02:05\n"},
               {"card8", "0000:15:00.0", "02:05 ->  01:05\n"}};
  fs::create_directories(root / "drm");
  for (const auto& c : cards) {
    const fs::path dev = root / "devices" / c.pci;
    fs::create_directories(dev);
    std::ofstream(dev / "gpu_metrics", std::ios::binary) << metrics;
    std::ofstream(dev / "xgmi_device_id") << "1\n";
    std::ofstream(dev / "xgmi_port_num") << c.ports;
    fs::create_directories(root / "drm" / c.card);
    fs::create_directory_symlink(dev, root / "drm" / c.card / "device");
  }
  fs::create_directories(root / "drm" / "card0-DP-1");  // connectors and render nodes are ignored
  fs::create_directories(root / "drm" / "renderD128");
}

// ---------------------------------------------------------------------------------------------

void TestLayoutV18() {
  const std::string raw = Fixture("gpu_metrics_v1_8.bin");
  Layout l;
  std::string err;
  CHECK(ParseLayout(U8(raw), raw.size(), &l, &err));
  CHECK(l.rd == 136 && l.wr == 200 && l.fw == 288 && l.width == 72 && l.speed == 74 &&
        l.pcie_inst == 96);
  Snapshot s;
  ReadSnapshot(U8(raw), l, &s);
  CHECK(s.fw == 243647961296168ull && s.pcie_inst == 18);
  CHECK(s.rd[0] == 0 && s.rd[1] == 1233066902317ull && s.rd[7] == 1237512831488ull);
  CHECK(s.wr[5] == 1851049654948ull);
  CHECK(LinkMaxBytesPerSecond(U8(raw), l) == 72e9);
}

void TestLayoutV19() {
  const std::string raw = Fixture("gpu_metrics_v1_9.bin");
  Layout l;
  std::string err;
  CHECK(ParseLayout(U8(raw), raw.size(), &l, &err));
  CHECK(l.rd == 376 && l.wr == 448 && l.fw == 544 && l.width == 228 && l.speed == 238 &&
        l.pcie_inst != 0);
  Snapshot s;
  ReadSnapshot(U8(raw), l, &s);
  CHECK(s.fw == 189831201677852ull && s.pcie_inst == 18);
  CHECK(s.rd[3] == 1366248931244ull);
  CHECK(s.wr[1] == 541954904484ull && s.wr[7] == 541451658948ull);
  CHECK(LinkMaxBytesPerSecond(U8(raw), l) == 72e9);
}

void TestLayoutErrors() {
  std::string err;
  Layout l;
  std::string raw = Fixture("gpu_metrics_v1_8.bin");
  raw[3] = 7;
  CHECK(!ParseLayout(U8(raw), raw.size(), &l, &err) && err.find("v1.7") != std::string::npos);

  raw = Fixture("gpu_metrics_v1_9.bin");
  CHECK(!ParseLayout(U8(raw), 600, &l, &err));  // cut inside the attribute list

  raw = Fixture("gpu_metrics_v1_9.bin");
  uint64_t enc;
  std::memcpy(&enc, raw.data() + 376 - 8, 8);    // encoding of xgmi_read_data_acc
  enc = (enc & ~(0xFull << 20)) | (4ull << 20);  // claim u32
  std::memcpy(&raw[376 - 8], &enc, 8);
  CHECK(!ParseLayout(U8(raw), raw.size(), &l, &err) &&
        err.find("xgmi_read_data_acc") != std::string::npos);

  CHECK(!ParseLayout(U8(raw), 3, &l, &err));
}

void TestPortNum() {
  std::vector<PortLine> p;
  std::string err;
  CHECK(ParsePortNum(Fixture("xgmi_port_num_card0.txt"), &p, &err));
  CHECK(p.size() == 7);
  CHECK(p[0].src_node == 1 && p[0].src_port == 5 && p[0].dst_node == 2);
  CHECK(p[6].src_port == 6 && p[6].dst_node == 8);
  p.clear();
  CHECK(!ParsePortNum("01:xx -> 02:05\n", &p, &err));
}

void TestDiscover() {
  TempDir t;
  MakeFakeDrm(t.path, Fixture("gpu_metrics_v1_8.bin"));
  std::vector<Gpu> gpus;
  std::string err;
  CHECK(Discover((t.path / "drm").string(), &gpus, &err));
  CHECK(gpus.size() == 2);
  if (gpus.size() != 2) return;
  CHECK(gpus[0].card == "card0" && gpus[1].card == "card8");
  CHECK(gpus[0].pci == "0000:05:00.0" && gpus[1].pci == "0000:15:00.0");
  CHECK(gpus[0].peer[5] == 1 && gpus[1].peer[5] == 0);
  CHECK(gpus[0].peer[1] == -1);
  CHECK(gpus[0].link_max == 72e9);
}

void TestRates() {
  int peer[kNumLinks] = {-1, 4, -1, -1, -1, -1, -1, -1};
  RateCalc c("exp\"1", "h1", 0, peer, 72e9, true);
  const uint64_t t = 1000000000123456789ull;
  c.Add(MakeRecord(t, 1000, 100, 200));
  CHECK(c.pending() == 0);                                   // first record: no interval
  c.Add(MakeRecord(t + 2000000, 1000 + 200000, 1100, 200));  // 2 ms, 1000 KB received
  c.Add(MakeRecord(t + 4000000, 1000 + 200000, 1200, 200));  // same firmware_timestamp
  CHECK(c.stats().stale == 1);
  c.Add(MakeRecord(t + 6000000, 1000 + 400000, 50, 300));  // rd went down: no rd point
  CHECK(c.stats().decreases == 1);
  // 2 ms at 2x 72 GB/s = 288 MB = 281250 KB; 400000 KB is not physical: no wr point.
  c.Add(MakeRecord(t + 8000000, 1000 + 600000, 50, 300 + 400000));
  CHECK(c.stats().implausible == 1 && c.stats().intervals == 3);
  CHECK(c.pending() == 3 + 3 + 4 + 2 + 2);

  std::string out;
  c.Flush(&out);
  CHECK(c.pending() == 0);
  const std::string M = "{\"metric\":{\"__name__\":\"";
  const std::string L = "\",\"experiment\":\"exp\\\"1\",\"host\":\"h1\",\"gpu\":\"0\"";
  // the interval series also carries the link capacity (1 connected link here, 72 GB/s)
  const std::string LI = L + ",\"links\":\"1\",\"link_max_bytes_per_second\":\"72000000000\"";
  const std::string T1 = "1000000000125", T3 = "1000000000129", T4 = "1000000000131";
  CHECK_STR(out,
            M + "xgmi_interval_seconds" + LI +
                "},\"values\":[0.002000000,0.002000000,0.002000000],\"timestamps\":[" + T1 + "," +
                T3 + "," + T4 + "]}\n" + M + "xgmi_pcie_inst" + L +
                "},\"values\":[1107,57,57],\"timestamps\":[" + T1 + "," + T3 + "," + T4 + "]}\n" +
                M + "xgmi_bytes" + L + ",\"peer\":\"4\",\"dir\":\"rd\"},\"values\":[1024000,0]," +
                "\"timestamps\":[" + T1 + "," + T4 + "]}\n" + M + "xgmi_rate_bytes_per_second" + L +
                ",\"peer\":\"4\",\"dir\":\"rd\"},\"values\":[5.12e+08,0],\"timestamps\":[" + T1 +
                "," + T4 + "]}\n" + M + "xgmi_bytes" + L +
                ",\"peer\":\"4\",\"dir\":\"wr\"},\"values\":[0,102400]," + "\"timestamps\":[" + T1 +
                "," + T3 + "]}\n" + M + "xgmi_rate_bytes_per_second" + L +
                ",\"peer\":\"4\",\"dir\":\"wr\"},\"values\":[0,5.12e+07],\"timestamps\":[" + T1 +
                "," + T3 + "]}\n");
  out.clear();
  c.Flush(&out);
  CHECK(out.empty());
  CHECK(JsonString("a\"b\\c\n") == "\"a\\\"b\\\\c\\u000a\"");
}

void TestRatesBadSnapshots() {
  int peer[kNumLinks] = {-1, 4, -1, -1, -1, -1, -1, -1};
  RateCalc c("e", "h", 0, peer, 72e9, false);
  const uint64_t t = 1000000000123456789ull;
  c.Add(MakeRecord(t, 1000, 100, 200));
  Record bad = MakeRecord(t + 2000000, UINT64_MAX, UINT64_MAX, UINT64_MAX);  // a read that failed
  c.Add(bad);
  c.Add(MakeRecord(t + 4000000, 1000 + 200000, 1100, 200));
  CHECK(c.stats().intervals == 1 && c.stats().stale == 1 && c.stats().decreases == 0);
  c.Add(MakeRecord(t + 6000000, 500, 1100, 200));  // timestamp went back: new baseline
  c.Add(MakeRecord(t + 8000000, 500 + 200000, 1200, 200));
  CHECK(c.stats().intervals == 2 && c.stats().stale == 2);
}

void TestRecordingFile() {
  TempDir t;
  Gpu g;
  g.idx = 3;
  g.card = "card24";
  g.pci = "0000:75:00.0";
  g.link_max = 72e9;
  g.has_pcie = true;
  for (int i = 0; i < kNumLinks; ++i) g.peer[i] = i == 0 ? -1 : 7 - i;
  const FileHeader h = MakeHeader(g, "n06-21", "exp42", 2000000);
  std::vector<Record> recs = {MakeRecord(1, 2, 3, 4), MakeRecord(5, 6, 7, 8),
                              MakeRecord(9, 10, 11, 12)};
  const std::string path = (t.path / "xgmi_gpu3.bin").string();
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    f.write(reinterpret_cast<const char*>(recs.data()), recs.size() * sizeof(Record));
    f.write("0123456789", 10);  // killed mid-write
  }
  FileHeader rh;
  std::vector<Record> got;
  size_t partial = 0;
  std::string err;
  CHECK(ReadRecording(path, &rh, &got, &partial, &err));
  CHECK(got.size() == 3 && partial == 10);
  CHECK(std::memcmp(got.data(), recs.data(), 3 * sizeof(Record)) == 0);
  CHECK(rh.gpu_idx == 3 && rh.peer[0] == -1 && rh.peer[1] == 6 && rh.link_max == 72e9);
  CHECK_STR(rh.host, "n06-21");
  CHECK_STR(rh.experiment, "exp42");
  CHECK_STR(rh.pci, "0000:75:00.0");
  CHECK(rh.version == kFormatVersion && (rh.flags & kFlagPcie) != 0);
  CHECK(got[2].s.pcie_inst == 18);

  // a version 1 file (21-word records, no pcie_inst) stays readable
  {
    FileHeader h1 = h;
    h1.version = 1;
    h1.record_bytes = kRecordBytesV1;
    h1.flags = 0;
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&h1), sizeof(h1));
    for (const Record& r : recs) f.write(reinterpret_cast<const char*>(&r), kRecordBytesV1);
    f.write("01234", 5);
  }
  std::vector<Record> old;
  CHECK(ReadRecording(path, &rh, &old, &partial, &err));
  CHECK(old.size() == 3 && partial == 5 && rh.version == 1 && (rh.flags & kFlagPcie) == 0);
  CHECK(old[1].s.fw == 6 && old[1].s.rd[1] == 7 && old[1].s.wr[1] == 8 && old[1].s.pcie_inst == 0);

  std::ofstream(path, std::ios::binary) << std::string(600, 'x');
  CHECK(!ReadRecording(path, &rh, &got, &partial, &err) &&
        err.find("not an xgmi-netmon") != std::string::npos);
}

void TestRing() {
  SpscRing<int> r(3);
  CHECK(r.Push(1) && r.Push(2) && r.Push(3) && !r.Push(4));
  int out[8];
  CHECK(r.PopMany(out, 8) == 3 && out[0] == 1 && out[2] == 3);
  CHECK(r.PopMany(out, 8) == 0);

  SpscRing<uint64_t> q(1000);
  constexpr uint64_t kN = 1000000;
  std::thread producer([&] {
    for (uint64_t i = 0; i < kN;)
      if (q.Push(i)) ++i;
  });
  uint64_t expect = 0, buf[256];
  bool ordered = true;
  while (expect < kN) {
    const size_t n = q.PopMany(buf, 256);
    for (size_t k = 0; k < n; ++k) ordered &= buf[k] == expect++;
  }
  producer.join();
  CHECK(ordered && expect == kN);
}

void TestUrl() {
  Url u;
  std::string err;
  CHECK(ParseUrl("http://127.0.0.1:28428", &u, &err) && u.host == "127.0.0.1" &&
        u.port == "28428" && u.prefix.empty());
  CHECK(ParseUrl("http://vm.example/", &u, &err) && u.host == "vm.example" && u.port == "80" &&
        u.prefix.empty());
  CHECK(ParseUrl("http://[::1]:9/sub/", &u, &err) && u.host == "::1" && u.port == "9" &&
        u.prefix == "/sub");
  CHECK(!ParseUrl("https://x", &u, &err));
  CHECK(UrlEncode("a{b=\"c\"}") == "a%7Bb%3D%22c%22%7D");
}

void TestVmCalls() {
  FakeVm vm;
  Url u;
  std::string err;
  CHECK(ParseUrl(vm.url(), &u, &err));
  CHECK(VmHealthy(u, &err));
  CHECK(VmHasSeries(u, "e", "h", &err) == 0);
  vm.series_body = R"({"status":"success","data":[{"__name__":"xgmi_interval_seconds"}]})";
  CHECK(VmHasSeries(u, "e", "h", &err) == 1);
  {  // must look at all time: VictoriaMetrics' default window is only the last few minutes
    const std::string path = vm.requests().back().path;
    CHECK(path.find("start=1&") != std::string::npos &&
          path.find("end=4102444800&") != std::string::npos);
  }
  const std::string body = std::string(3 << 20, 'x') + "\n";  // larger than socket buffers
  CHECK(VmImport(u, body, 5000, 0, &err));
  CHECK(vm.imported() == body);
  CHECK(VmDeleteSeries(u, "e", "h", &err));
  const auto reqs = vm.requests();
  CHECK(reqs.back().method == "POST" &&
        reqs.back().path.find(
            "delete_series?match[]=%7B__name__%3D~%22xgmi_.%2A%22%2Cexperiment%3D%22e%22") !=
            std::string::npos);
  vm.import_status = 400;
  CHECK(!VmImport(u, "x\n", 2000, 0, &err) && err.find("HTTP 400") != std::string::npos);

  // A slow link that keeps moving: 3 MiB at 64 KiB per 20 ms takes ~1 s, far over the 300 ms
  // timeout, and must still succeed (the live push through an ssh tunnel looks like this).
  vm.import_status = 204;
  vm.slow = true;
  const auto s0 = std::chrono::steady_clock::now();
  CHECK(VmImport(u, body, 300, 0, &err));
  CHECK(std::chrono::steady_clock::now() - s0 > std::chrono::milliseconds(500));
  // ... unless the total budget is shorter (the live push gives up after 3 s).
  const auto b0 = std::chrono::steady_clock::now();
  CHECK(!VmImport(u, body, 300, 400, &err));
  const double bms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count();
  CHECK(bms >= 350 && bms < 800);
  vm.slow = false;

  vm.hang = true;  // accepts, never answers
  const auto t0 = std::chrono::steady_clock::now();
  CHECK(!VmImport(u, "x\n", 300, 0, &err));
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  CHECK(ms >= 250 && ms < 1000);

  CHECK(!ParseUrl("http://127.0.0.1:1", &u, &err) ||
        !VmHealthy(u, &err));  // nothing listens on port 1
}

void TestImport() {
  TempDir t;
  Gpu g;
  g.idx = 0;
  g.card = "card0";
  g.link_max = 72e9;
  g.has_pcie = true;
  for (int i = 0; i < kNumLinks; ++i) g.peer[i] = i == 1 ? 4 : -1;
  const FileHeader h = MakeHeader(g, "h1", "e1", 2000000);
  std::vector<Record> recs;
  for (uint64_t i = 0; i < 100; ++i)
    recs.push_back(
        MakeRecord(1000000000000000000ull + i * 2000000, 1000 + i * 200000, i * 10, i * 20));
  fs::create_directories(t.path / "e1" / "h1");
  {
    std::ofstream f(t.path / "e1" / "h1" / "xgmi_gpu0.bin", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    f.write(reinterpret_cast<const char*>(recs.data()), recs.size() * sizeof(Record));
  }
  std::string expect;
  RateCalc c("e1", "h1", 0, g.peer, g.link_max, true);
  for (const Record& r : recs) c.Add(r);
  c.Flush(&expect);

  FakeVm vm;
  ImportOptions o;
  o.dirs = {(t.path / "e1" / "h1").string()};
  o.url = vm.url();
  CHECK(RunImport(o) == 0);
  CHECK(vm.imported() == expect);  // same points as the live push would write

  vm.series_body = R"({"status":"success","data":[{"__name__":"xgmi_interval_seconds"}]})";
  CHECK(RunImport(o) == 1);  // data present, no --replace
  o.replace = true;
  CHECK(RunImport(o) == 0);
  bool deleted = false;
  for (const auto& r : vm.requests()) deleted |= r.path.find("delete_series") != std::string::npos;
  CHECK(deleted);

  // files of the first version are named gpu<N>.bin
  fs::rename(t.path / "e1" / "h1" / "xgmi_gpu0.bin", t.path / "e1" / "h1" / "gpu0.bin");
  FakeVm vm2;
  o.url = vm2.url();
  o.replace = false;
  CHECK(RunImport(o) == 0);
  CHECK(vm2.imported() == expect);
}

// Two linked GPUs for 1 s: GPU 0 sends 10 GB/s, 60 GB/s during [0.5, 0.52); GPU 1 sends nothing.
// bad_link: they have a second link, and GPU 0's write counter on it only goes down.
void WriteRecordings(const fs::path& dir, bool gap, bool bad_link = false) {
  fs::create_directories(dir);
  for (int gpu = 0; gpu < 2; ++gpu) {
    Gpu g;
    g.idx = gpu;
    g.card = "card" + std::to_string(gpu);
    g.link_max = 72e9;
    for (int i = 0; i < kNumLinks; ++i) g.peer[i] = i == 1 || (bad_link && i == 2) ? 1 - gpu : -1;
    const FileHeader h = MakeHeader(g, "h1", "e1", 2000000);
    std::ofstream f(dir / ("xgmi_gpu" + std::to_string(gpu) + ".bin"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    double kb = 0;
    for (uint64_t i = 0; i <= 500; ++i) {  // one record per 2 ms
      if (i > 0 && gpu == 0) kb += (i > 250 && i <= 260 ? 60e9 : 10e9) * 0.002 / 1024;
      if (gap && i > 300 && i < 450) continue;
      Record r = MakeRecord(1700000000000000000ull + i * 2000000, 1000 + i * 200000, 0,
                            static_cast<uint64_t>(kb));
      if (bad_link && gpu == 0) r.s.wr[2] = 1000 - i;
      f.write(reinterpret_cast<const char*>(&r), sizeof(r));
    }
  }
  std::ofstream(dir / "xgmi_meta.json") << "{\n  \"status\": \"complete\"\n}\n";
}

void TestSummary() {
  TempDir t;
  WriteRecordings(t.path / "a", false);
  SummaryOptions o;
  o.dirs = {(t.path / "a").string()};
  o.json = true;
  std::string out, err;
  auto has = [&](const char* s) { return out.find(s) != std::string::npos; };
  CHECK(Summarize(o, &out, &err));
  CHECK(has("\"schema\": \"xgmi.summary/v1\"") && has("\"status\": \"complete\""));
  CHECK(has("\"start_utc\": \"2023-11-14T22:13:20.000+00:00\", \"seconds\": 1.000"));
  // 0.98 s at 10 and 0.02 s at 60 GB/s; 2 of 100 bins are above 80 % of 72 GB/s
  const std::string busy =
      "{\"avg\": 11.000, \"p99\": 60.000, \"peak_10ms\": 60.000, \"above_80pct_capacity\": 0.020, "
      "\"coverage\": 1.000}";
  CHECK(has(("{\"peer\": 1, \"sent_gbytes_per_s\": " + busy).c_str()));
  CHECK(has(("\"received_gbytes_per_s\": " + busy).c_str()));  // GPU 1, from GPU 0's counter
  CHECK(has("\"flags\": []") && !has("low_coverage") && !has("\"bins\""));

  o.from_s = 0.1;
  o.to_s = 0.3;
  o.bins_s = 0.1;
  CHECK(Summarize(o, &out, &err));
  CHECK(has("\"window\": [0.100, 0.300]") && has("\"avg\": 10.000, \"p99\": 10.000"));
  CHECK(has("\"sent\": [10.000, 10.000], \"received\": [0.000, 0.000]"));
  o.from_s = 5;
  o.to_s = 6;
  CHECK(!Summarize(o, &out, &err) && err.find("0 .. 1.000 s") != std::string::npos);

  // 0.3 s without samples: the bytes are still counted, but the peaks in it are unknown
  WriteRecordings(t.path / "b", true);
  SummaryOptions b;
  b.dirs = {(t.path / "b").string()};
  b.json = true;
  CHECK(Summarize(b, &out, &err));
  CHECK(has("\"avg\": 11.000") && has("\"coverage\": 0.700") &&
        has("\"flags\": [\"low_coverage\"]"));

  // one of two links without a valid interval: left out and flagged at both ends, it does not hide
  // the other one
  WriteRecordings(t.path / "c", false, true);
  SummaryOptions c;
  c.dirs = {(t.path / "c").string()};
  c.json = true;
  CHECK(Summarize(c, &out, &err));
  const std::string rest =
      "{\"avg\": 11.000, \"p99\": 60.000, \"peak_10ms\": 60.000, \"above_80pct_capacity\": 0.000, "
      "\"coverage\": 1.000}";
  CHECK(has(("\"sent_gbytes_per_s\": " + rest).c_str()));
  CHECK(has(("\"received_gbytes_per_s\": " + rest).c_str()));
  CHECK(has("\"flags\": [\"invalid_intervals\", \"link_without_data\"]"));
  CHECK(has("\"flags\": [\"link_without_data\"]"));
  CHECK(has("\"capacity_gbytes_per_s\": 144.000"));
  // nothing of any link: the GPU has no data, and what the other one received is unknown
  fs::resize_file(t.path / "c" / "xgmi_gpu0.bin", sizeof(FileHeader) + sizeof(Record));
  CHECK(Summarize(c, &out, &err));
  CHECK(has("\"flags\": [\"no_data\"]") && has("\"received_gbytes_per_s\": {\"avg\": null"));

  // without GPU 1's file, what GPU 0 received is unknown, not zero
  fs::remove(t.path / "a" / "xgmi_gpu1.bin");
  SummaryOptions a;
  a.dirs = {(t.path / "a").string()};
  a.json = true;
  CHECK(Summarize(a, &out, &err));
  CHECK(has("\"received_gbytes_per_s\": null") && has("\"flags\": [\"peer_not_recorded\"]"));
  a.json = false;
  CHECK(Summarize(a, &out, &err) && has("GPU1 11.00"));
  a.dirs = {(t.path / "none").string()};
  CHECK(!Summarize(a, &out, &err));
}

void TestRecordEndToEnd() {
  // Static fixture files: each GPU's firmware_timestamp never changes, so one snapshot per GPU.
  TempDir t;
  MakeFakeDrm(t.path, Fixture("gpu_metrics_v1_9.bin"));
  FakeVm vm;
  RecordOptions o;
  o.out = (t.path / "exp7" / "{host}").string();
  o.duration_s = 0.4;
  o.push_url = vm.url();
  o.host_id = "nodeA";
  o.drm_root = (t.path / "drm").string();
  CHECK(RunRecord(o) == 0);
  const fs::path dir = t.path / "exp7" / "nodeA";
  for (const char* f : {"xgmi_gpu0.bin", "xgmi_gpu1.bin"}) {
    FileHeader h;
    std::vector<Record> recs;
    size_t partial = 0;
    std::string err;
    CHECK(ReadRecording((dir / f).string(), &h, &recs, &partial, &err));
    CHECK(recs.size() == 1 && partial == 0);
    CHECK_STR(h.experiment, "exp7");
    CHECK_STR(h.host, "nodeA");
    if (!recs.empty())
      CHECK(recs[0].s.fw == 189831201677852ull && recs[0].t1_mono_ns >= recs[0].t0_mono_ns);
  }
  const std::string meta = ReadFile((dir / "xgmi_meta.json").string());
  CHECK(meta.find("\"status\": \"complete\"") != std::string::npos);
  CHECK(meta.find("\"peers\": {\"5\": 1}") != std::string::npos);
  CHECK(fs::exists(dir / "xgmi.lock"));
  // A recording is never overwritten.
  CHECK(RunRecord(o) == 1);
  // A directory with files of another tool (ainic-netmon) is fine.
  fs::create_directories(t.path / "exp8" / "nodeA");
  std::ofstream(t.path / "exp8" / "nodeA" / "nic_meta.json") << "{}";
  o.out = (t.path / "exp8" / "{host}").string();
  CHECK(RunRecord(o) == 0);
  CHECK(fs::exists(t.path / "exp8" / "nodeA" / "xgmi_gpu0.bin") &&
        fs::exists(t.path / "exp8" / "nodeA" / "nic_meta.json"));
}

}  // namespace

int main() {
  const std::pair<const char*, std::function<void()>> tests[] = {
      {"layout v1.8", TestLayoutV18},
      {"layout v1.9", TestLayoutV19},
      {"layout errors", TestLayoutErrors},
      {"xgmi_port_num", TestPortNum},
      {"discover", TestDiscover},
      {"rates", TestRates},
      {"rates bad snapshots", TestRatesBadSnapshots},
      {"recording file", TestRecordingFile},
      {"ring", TestRing},
      {"url", TestUrl},
      {"vm calls", TestVmCalls},
      {"import", TestImport},
      {"summary", TestSummary},
      {"record end to end", TestRecordEndToEnd},
  };
  for (const auto& t : tests) {
    const int before = g_failures;
    t.second();
    std::fprintf(stderr, "%s %s\n", g_failures == before ? "ok  " : "FAIL", t.first);
  }
  std::fprintf(stderr, "%s (%d failed checks)\n", g_failures ? "FAILED" : "all passed", g_failures);
  return g_failures ? 1 : 0;
}
