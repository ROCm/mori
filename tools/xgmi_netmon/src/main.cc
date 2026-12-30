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
// xgmi-netmon: bandwidth of the scale-up links of AMD Instinct GPUs: per XGMI link at 2 ms
// resolution (MI355X class), per UALoE network port at 1 s resolution (MI455X class).
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "netmon.h"
#include "ualoe.h"
#include "xgmi.h"

namespace mori::xgmi_netmon {
namespace {

const char kUsage[] =
    "usage:\n"
    "  xgmi-netmon list\n"
    "  xgmi-netmon record -o DIR [-d DURATION] [--interval-ms MS] [--push URL]\n"
    "                     [--experiment NAME] [--host-id NAME]\n"
    "  xgmi-netmon import DIR... [--url URL] [--experiment NAME] [--replace]\n"
    "  xgmi-netmon version\n"
    "\n"
    "record:\n"
    "  -o DIR            output directory; {host} expands to the host id. Must not hold xgmi_* "
    "files.\n"
    "  -d DURATION       e.g. 60, 60s, 5m, 1h (default: until Ctrl-C / SIGTERM)\n"
    "  --interval-ms MS  read period per GPU (default 2, as ainic-netmon; on UALoE GPUs: how\n"
    "                    often to look for the next 1 s firmware snapshot, default 50)\n"
    "  --push URL        also push live to VictoriaMetrics, e.g. http://127.0.0.1:8428\n"
    "  --experiment NAME experiment label (default: name of DIR's parent directory)\n"
    "  --host-id NAME    host label (default: the hostname)\n"
    "import:\n"
    "  --url URL         VictoriaMetrics (default http://127.0.0.1:8428)\n"
    "  --experiment NAME override the experiment stored in the recordings\n"
    "  --replace         replace xgmi data already in VictoriaMetrics for these hosts\n"
    "\n"
    "GPUs with XGMI links (MI355X class) need no root. GPUs with UALoE links (MI455X class) are\n"
    "read through the root-only telemetry of the ifoe driver: run list and record through sudo;\n"
    "record gives up root once the devices are open.\n";

// The seconds in one `unit` of a duration: seconds ("s" or no unit), minutes ("m") or hours
// ("h"); 0 for anything else.
double SecondsPerUnit(const std::string& unit) {
  if (unit.empty() || unit == "s") return 1;
  if (unit == "m") return 60;
  if (unit == "h") return 3600;
  return 0;
}

// A positive number with an optional unit ("60", "60s", "5m", "1h"), in seconds.
bool ParseDuration(const std::string& text, double* out) {
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  const double seconds_per_unit = SecondsPerUnit(end);
  if (end == text.c_str() || seconds_per_unit == 0 || value <= 0) return false;
  *out = value * seconds_per_unit;
  return true;
}

int Usage(const char* message) {
  if (message) std::fprintf(stderr, "error: %s\n\n", message);
  std::fputs(kUsage, stderr);
  return 2;
}

// GPUs with UALoE links: the network ports and their state, from one telemetry snapshot each.
int ListUaloeGpus(const std::vector<UaloeGpu>& gpus) {
  std::printf("%3s  %-7s %-13s %-26s %5s %12s %10s  %s\n", "gpu", "card", "pci", "telemetry device",
              "ports", "port max/dir", "GPU max", "links");
  auto snapshot = std::make_unique<UaloeSnapshot>();
  int rc = 0;
  for (const UaloeGpu& gpu : gpus) {
    std::printf("%3d  %-7s %-13s %-26s ", gpu.index, gpu.card.c_str(), gpu.pci.c_str(),
                gpu.device_path.c_str());
    UaloePorts ports;
    std::string error;
    const int fd = open(gpu.device_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      std::printf("%s%s\n", std::strerror(errno),
                  errno == EACCES || errno == EPERM ? " (root only: use sudo)" : "");
      rc = 1;
      continue;
    }
    const bool ok = ReadUaloeSnapshot(fd, &ports, snapshot.get(), &error);
    close(fd);
    if (!ok) {
      std::printf("%s\n", error.c_str());
      rc = 1;
      continue;
    }
    uint32_t ports_up = 0;
    for (uint32_t p = 0; p < ports.count; ++p) {
      ports_up += snapshot->counters[p][kUaloeLinkStatus] == 0;
    }
    const double port_max = UaloePortMaxBytesPerSecond(ports, *snapshot);
    std::printf("%5u %7.1f GB/s %5.0f GB/s  %u up", ports.count, port_max / 1e9,
                ports.count * port_max / 1e9, ports_up);
    if (ports_up != ports.count) std::printf(", %u down or faulty", ports.count - ports_up);
    std::printf("\n");
  }
  return rc;
}

// GPUs with XGMI links: which peer GPU each XGMI port leads to.
int ListXgmiGpus(const std::vector<XgmiGpu>& gpus) {
  std::printf("%3s  %-7s %-13s %12s  %s\n", "gpu", "card", "pci", "link max/dir", "port->peer");
  for (const XgmiGpu& gpu : gpus) {
    std::string links;
    for (int p = 0; p < kXgmiNumLinks; ++p) {
      if (gpu.peer[p] >= 0) {
        links += std::to_string(p) + "->GPU" + std::to_string(gpu.peer[p]) + " ";
      }
    }
    std::printf("%3d  %-7s %-13s %7.1f GB/s  %s\n", gpu.index, gpu.card.c_str(), gpu.pci.c_str(),
                gpu.link_max / 1e9, links.c_str());
  }
  return 0;
}

// Lists the UALoE GPUs if the machine has any, else the XGMI GPUs (as RunRecord).
int ListGpus() {
  std::vector<UaloeGpu> ualoe_gpus;
  std::string error;
  if (!DiscoverUaloeGpus(kDrmRoot, kDevRoot, &ualoe_gpus, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  if (!ualoe_gpus.empty()) return ListUaloeGpus(ualoe_gpus);
  std::vector<XgmiGpu> xgmi_gpus;
  if (!DiscoverXgmiGpus(kDrmRoot, &xgmi_gpus, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  if (xgmi_gpus.empty()) {
    std::fprintf(stderr, "no GPU with XGMI or UALoE links found\n");
    return 1;
  }
  return ListXgmiGpus(xgmi_gpus);
}

int Main(int argc, char** argv) {
  if (argc < 2) return Usage(nullptr);
  const std::string command = argv[1];
  std::vector<std::string> args(argv + 2, argv + argc);
  // Takes the operand of the option at args[*index]; false if the option is the last argument.
  auto take_operand = [&args](size_t* index, std::string* out) {
    if (*index + 1 >= args.size()) return false;
    *out = args[++*index];
    return true;
  };

  if (command == "list") return ListGpus();
  if (command == "version" || command == "--version") {
    std::printf("xgmi-netmon %s\n", XGMI_NETMON_VERSION);
    return 0;
  }
  if (command == "-h" || command == "--help" || command == "help") {
    std::fputs(kUsage, stdout);
    return 0;
  }
  if (command == "record") {
    RecordOptions options;
    options.drop_sudo_privileges = true;
    for (size_t i = 0; i < args.size(); ++i) {
      const std::string& arg = args[i];
      std::string operand;
      if ((arg == "-o" || arg == "--output") && take_operand(&i, &operand)) {
        options.output_dir = operand;
      } else if ((arg == "-d" || arg == "--duration") && take_operand(&i, &operand)) {
        if (!ParseDuration(operand, &options.duration_s)) return Usage("bad duration");
      } else if (arg == "--interval-ms" && take_operand(&i, &operand)) {
        const double interval_ms = std::atof(operand.c_str());
        if (interval_ms < 0.1 || interval_ms > 1000) {
          return Usage("--interval-ms must be 0.1 .. 1000");
        }
        options.period_ns = static_cast<uint64_t>(interval_ms * kNsPerMs);
      } else if (arg == "--push" && take_operand(&i, &operand)) {
        options.push_url = operand;
      } else if (arg == "--experiment" && take_operand(&i, &operand)) {
        options.experiment = operand;
      } else if (arg == "--host-id" && take_operand(&i, &operand)) {
        options.host_id = operand;
      } else {
        return Usage(("unknown or incomplete option " + arg).c_str());
      }
    }
    if (options.output_dir.empty()) return Usage("record needs -o DIR");
    return RunRecord(options);
  }
  if (command == "import") {
    ImportOptions options;
    for (size_t i = 0; i < args.size(); ++i) {
      const std::string& arg = args[i];
      std::string operand;
      if (arg == "--url" && take_operand(&i, &operand)) {
        options.url = operand;
      } else if (arg == "--experiment" && take_operand(&i, &operand)) {
        options.experiment = operand;
      } else if (arg == "--replace") {
        options.replace = true;
      } else if (!arg.empty() && arg[0] == '-') {
        return Usage(("unknown or incomplete option " + arg).c_str());
      } else {
        options.dirs.push_back(arg);
      }
    }
    if (options.dirs.empty()) return Usage("import needs at least one recording directory");
    return RunImport(options);
  }
  return Usage(("unknown command " + command).c_str());
}

}  // namespace
}  // namespace mori::xgmi_netmon

int main(int argc, char** argv) { return mori::xgmi_netmon::Main(argc, argv); }
