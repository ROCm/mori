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
// A link model (mori/utils/sim_link_model.h) for the tests of MORI-IO and UMBP.
#include "mori/utils/sim_link_model.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <mutex>
#include <string>

namespace {

constexpr uint64_t kHost = 100;

// GPU g is at 1 + g; GPUs from 8 on have no place.
uint64_t Place(int memory, int index, const void*) {
  if (memory == MORI_SIM_HOST) return kHost;
  return index < 0 || index > 7 ? 0 : 1 + index;
}

double Rate(uint64_t src, uint64_t dst, int transport) {
  switch (transport) {
    case MORI_SIM_PCIE:  // to GPU 0, 1, ...: 4.096, 8.192, ... MB/s; from them: twice that
      return src == kHost ? dst * 4096e3 : src * 8192e3;
    case MORI_SIM_XGMI:
      return src == dst ? INFINITY : 25e9;
    case MORI_SIM_RDMA:  // to GPU 0, 1, ...: 10, 20, ... GB/s; no path to GPU 7
      return dst == 8 ? 0 : dst * 10e9;
    default:
      return 5e9;
  }
}

// With TEST_SHARED_LINKS=<ms>,<log>: transfers share the links. Each is over that much later, half
// of which is known only when its time is asked for again. With 0 ms, nothing is known the first
// time. The log has a line per call.
std::mutex mu;
std::map<uint64_t, int64_t> ends;
std::string log_path;
int64_t delay_ns = 0;

int64_t Now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000000000LL + t.tv_nsec;
}

void Log(const std::string& line) {
  if (FILE* f = std::fopen(log_path.c_str(), "a")) {
    std::fprintf(f, "%s\n", line.c_str());
    std::fclose(f);
  }
}

uint64_t Begin(const mori_sim_transfer_t* t) {
  static uint64_t next = 0;
  std::lock_guard<std::mutex> lock(mu);
  if (t->size != sizeof(*t)) return 0;
  ends[++next] = t->end_ns + delay_ns / 2;
  static std::map<uint64_t, int> queues;  // a small number for each queue
  const int queue = queues.try_emplace(t->queue, queues.size()).first->second;
  Log("begin " + std::to_string(next) + " " + std::to_string(t->transport) + " " +
      std::to_string(t->src) + " " + std::to_string(t->dst) + " " + std::to_string(t->bytes) + " " +
      std::to_string(queue) + " " + std::to_string(t->start_ns) + " " + std::to_string(t->end_ns) +
      " " + std::to_string(t->read) + " " + std::to_string(t->traffic_class));
  return next;
}

int64_t Finish(uint64_t id) {
  static std::map<uint64_t, bool> moved;
  std::lock_guard<std::mutex> lock(mu);
  const auto it = ends.find(id);
  if (it == ends.end()) return 0;
  const int64_t end = it->second;
  if (end > Now()) return end;
  if (!moved[id]) {
    moved[id] = true;
    if (delay_ns == 0) return INT64_MAX;
    return it->second = end + delay_ns / 2;
  }
  ends.erase(it);
  Log("over " + std::to_string(id));
  return end;
}

void Cancel(uint64_t id) {
  std::lock_guard<std::mutex> lock(mu);
  if (ends.erase(id) != 0) Log("cancel " + std::to_string(id));
}

mori_sim_link_model_t model{MORI_SIM_LINK_MODEL_VERSION,
                            offsetof(mori_sim_link_model_t, begin),
                            Place,
                            Rate,
                            nullptr,
                            nullptr,
                            nullptr};

}  // namespace

extern "C" const mori_sim_link_model_t* mori_sim_link_model(void) {
  if (const char* shared = std::getenv("TEST_SHARED_LINKS")) {
    const std::string s = shared;
    delay_ns = static_cast<int64_t>(std::stod(s) * 1e6);
    log_path = s.substr(s.find(',') + 1);
    model = {MORI_SIM_LINK_MODEL_VERSION, sizeof(model), Place, Rate, Begin, Finish, Cancel};
  }
  return &model;
}
