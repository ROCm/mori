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
#pragma once

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "mori/utils/env_utils.hpp"
#include "mori/utils/sim_link_model.h"

namespace mori {

// The GPU behind a HIP ordinal, by a name that the processes of a node share: its number or UUID in
// the visible-devices variables.
inline std::string SimGpuName(int ordinal) {
  std::string name = std::to_string(ordinal);
  const char* hip =
      env::GetString("HIP_VISIBLE_DEVICES") ? "HIP_VISIBLE_DEVICES" : "CUDA_VISIBLE_DEVICES";
  for (const char* var : {hip, "ROCR_VISIBLE_DEVICES"}) {
    if (name.find_first_not_of("0123456789") != std::string::npos) break;
    std::stringstream list(env::GetString(var).value_or(""));
    std::string token;
    // As in HIP, the list ends at a negative entry.
    for (int i = std::stoi(name); std::getline(list, token, ',') && token[0] != '-'; --i) {
      if (i > 0) continue;
      name = token;
      break;
    }
  }
  return name;
}

// The link model of MORI_SIM_LINK_LIB (sim_link_model.h).
class SimLinks {
 public:
  // The one of this process: null without the variable; throws when the library does not load.
  static std::shared_ptr<SimLinks> Get() {
    const auto path = env::GetString("MORI_SIM_LINK_LIB");
    if (!path) return nullptr;
    static std::mutex mu;
    static std::map<std::string, std::shared_ptr<SimLinks>> loaded;
    std::lock_guard<std::mutex> lock(mu);
    auto& links = loaded[*path];
    if (!links) links = Load(*path);
    return links;
  }

  const std::string& Path() const { return path_; }
  uint64_t Place(int memory, int index, const void* addr) const {
    return model_.place(memory, index, addr);
  }

  // Bytes per ns from src to dst, infinite when no link limits the transfer; nullopt when the model
  // has no path.
  std::optional<double> Rate(uint64_t src, uint64_t dst, int transport) {
    std::lock_guard<std::mutex> lock(mu_);
    auto [it, fresh] = rates_.try_emplace({src, dst, transport}, 0.0);
    if (fresh) it->second = model_.rate(src, dst, transport) / 1e9;
    if (!(it->second > 0)) return std::nullopt;
    return it->second;
  }

  using Clock = std::chrono::steady_clock;

  // The model lets the transfers of all processes share the links.
  bool Shares() const { return model_.begin != nullptr; }

  // A transfer that holds its queue from start to end when it is alone. 0: it keeps these times.
  uint64_t Begin(mori_sim_transfer_t transfer, Clock::time_point start, Clock::time_point end) {
    if (!Shares() || transfer.src == 0 || transfer.dst == 0 || transfer.bytes == 0) return 0;
    transfer.size = sizeof(transfer);
    transfer.start_ns = Ns(start);
    transfer.end_ns = Ns(end);
    return model_.begin(&transfer);
  }

  // When it is over, as known now, not before `end`. Final, and the number is free, once that has
  // passed. At most a second ahead of now, so any time does for "not known yet".
  Clock::time_point Finish(uint64_t transfer, Clock::time_point end) const {
    const Clock::time_point over(std::chrono::nanoseconds(model_.finish(transfer)));
    return std::max(end, std::min(over, Clock::now() + std::chrono::seconds(1)));
  }

  void Cancel(uint64_t transfer) const {
    if (transfer != 0) model_.cancel(transfer);
  }

 private:
  static int64_t Ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
  }

  static std::shared_ptr<SimLinks> Load(const std::string& path) {
    // Never closed: the library may have threads of its own.
    void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) throw std::runtime_error("MORI_SIM_LINK_LIB: " + std::string(dlerror()));
    using Entry = decltype(&mori_sim_link_model);
    const auto entry = reinterpret_cast<Entry>(dlsym(lib, "mori_sim_link_model"));
    const mori_sim_link_model_t* model = entry ? entry() : nullptr;
    if (model == nullptr || model->version != MORI_SIM_LINK_MODEL_VERSION ||
        model->size < offsetof(mori_sim_link_model_t, begin) || !model->place || !model->rate) {
      throw std::runtime_error("MORI_SIM_LINK_LIB: " + path + " has no link model of version " +
                               std::to_string(MORI_SIM_LINK_MODEL_VERSION));
    }
    return std::shared_ptr<SimLinks>(new SimLinks(path, *model));
  }

  SimLinks(std::string path, const mori_sim_link_model_t& model) : path_(std::move(path)) {
    std::memcpy(&model_, &model, std::min<size_t>(model.size, sizeof(model_)));
    if (!model_.begin || !model_.finish || !model_.cancel) model_.begin = nullptr;
  }

  std::string path_;
  mori_sim_link_model_t model_{};
  std::mutex mu_;
  std::map<std::tuple<uint64_t, uint64_t, int>, double> rates_;
};

}  // namespace mori
