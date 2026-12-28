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

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

#include "umbp/common/flow_capture.h"

namespace mori::umbp::flow::test {
// Each gtest process runs tests serially. Restore the user's environment
// after all writers have stopped, including when an assertion fails.
struct Capture {
  std::string directory = ::testing::TempDir() + "/umbp-test-XXXXXX";
  std::string path;
  std::map<std::string, std::optional<std::string>> original;

  Capture() {
    if (!mkdtemp(directory.data())) throw std::runtime_error("mkdtemp failed");
    path = directory + "/flow";
    Set("PATH", path);
    Set("RUN", "test");
    Set("INSTANCE", "P0");
    Set("ROLE", "prefill");
    Set("MS", "100");
    Set("L1_PEERS", "D0");
    Set("STORE_NODES", "private-node=D0");
  }
  void Set(const std::string& suffix, const std::string& value) {
    const std::string name = "UMBP_FLOW_" + suffix;
    const char* old = std::getenv(name.c_str());
    original.try_emplace(name, old ? std::optional<std::string>(old) : std::nullopt);
    setenv(name.c_str(), value.c_str(), 1);
  }
  std::string Read() const {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  }
  ~Capture() {
    unlink(path.c_str());
    rmdir(directory.c_str());
    for (const auto& [key, value] : original) {
      if (value)
        setenv(key.c_str(), value->c_str(), 1);
      else
        unsetenv(key.c_str());
    }
  }
};
}  // namespace mori::umbp::flow::test
