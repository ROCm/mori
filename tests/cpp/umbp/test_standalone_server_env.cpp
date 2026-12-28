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

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "server_env.h"

namespace {
using namespace mori::umbp;

void Check(bool ok, const char* field) {
  if (!ok) {
    std::cerr << "Standalone server environment mismatch for " << field << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void RoundTrip(const UMBPConfig& parent, const char* durability) {
  const std::string address = "unix:///tmp/unused.sock";
  standalone::detail::ExportServerEnv(parent, address);
  const auto child = UMBPConfig::FromEnvironment();
  const auto& expected = parent.ssd;
  const auto& actual = child.ssd;
  Check(actual.enabled == expected.enabled, "enabled");
  Check(actual.storage_dir == expected.storage_dir, "storage_dir");
  Check(actual.capacity_bytes == expected.capacity_bytes, "capacity_bytes");
  Check(actual.ssd_backend == expected.ssd_backend, "ssd_backend");
  Check(actual.layout_mode == expected.layout_mode, "layout_mode");
  Check(actual.high_watermark == expected.high_watermark, "high_watermark");
  Check(actual.low_watermark == expected.low_watermark, "low_watermark");
  Check(actual.segment_size_bytes == expected.segment_size_bytes, "segment_size_bytes");
  Check(actual.shard_io_threads == expected.shard_io_threads, "shard_io_threads");
  Check(actual.tier_io_threads == expected.tier_io_threads, "tier_io_threads");
  Check(actual.io.read_rings == expected.io.read_rings, "read_rings");
  Check(actual.direct_io == expected.direct_io, "direct_io");
  Check(actual.reuse_bonus_pct == expected.reuse_bonus_pct, "reuse_bonus_pct");
  Check(actual.single_flight_reads == expected.single_flight_reads, "single_flight_reads");
  Check(actual.verify_crc == expected.verify_crc, "verify_crc");
  Check(actual.durability.mode == expected.durability.mode, "durability");
  Check(child.dram.capacity_bytes == parent.dram.capacity_bytes, "dram.capacity_bytes");
  const char* mode = std::getenv("UMBP_SSD_DURABILITY");
  Check(mode && std::string(mode) == durability, "UMBP_SSD_DURABILITY");
  const char* exported = std::getenv("UMBP_STANDALONE_ADDRESS");
  Check(exported && address == exported, "UMBP_STANDALONE_ADDRESS");
}
}  // namespace

int main() {
  // This executable owns its environment. Each export must override the previous one.
  Check(clearenv() == 0, "clearenv");
  Check(UMBPConfig{}.ssd.reuse_bonus_pct == 0, "default reuse bonus");
  for (const char* invalid : {"-1", "501", "3x", "9999999999999999999999999"}) {
    Check(setenv("UMBP_SSD_REUSE_BONUS_PCT", invalid, 1) == 0, "setenv");
    try {
      UMBPConfig::FromEnvironment();
      Check(false, "invalid reuse bonus accepted");
    } catch (const std::invalid_argument&) {
    }
  }
  Check(unsetenv("UMBP_SSD_REUSE_BONUS_PCT") == 0, "unsetenv");
  UMBPConfig config;
  auto& ssd = config.ssd;
  ssd.storage_dir = "/ssd/a,/ssd/b";
  ssd.capacity_bytes = 128ULL << 30;
  ssd.segment_size_bytes = 8ULL << 30;
  ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  ssd.reuse_bonus_pct = 500;
  ssd.high_watermark = 0.85;
  ssd.low_watermark = 0.65;
  ssd.shard_io_threads = 3;
  ssd.tier_io_threads = 7;
  ssd.io.read_rings = 2;
  ssd.direct_io = false;
  ssd.single_flight_reads = false;
  ssd.verify_crc = false;
  ssd.durability.mode = UMBPDurabilityMode::Relaxed;
  config.dram.capacity_bytes = 123456789;
  RoundTrip(config, "relaxed");

  ssd = UMBPSsdConfig{};
  Check(setenv("UMBP_SSD_BACKEND", "spdk", 1) == 0, "setenv");
  RoundTrip(config, "strict");

  ssd.storage_dir.clear();
  ssd.enabled = false;
  ssd.single_flight_reads = false;
  RoundTrip(config, "strict");
}
