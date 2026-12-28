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

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>

#include <cstddef>
#include <string>
#include <vector>

namespace mori::umbp::test {

// Missing paths and non-numeric values return -1.
inline double StateNumber(const std::string& json, const std::vector<std::string>& path) {
  google::protobuf::Struct root;
  if (!google::protobuf::util::JsonStringToMessage(json, &root).ok()) return -1;
  const google::protobuf::Struct* node = &root;
  for (std::size_t i = 0; i < path.size(); ++i) {
    auto it = node->fields().find(path[i]);
    if (it == node->fields().end()) return -1;
    if (i + 1 == path.size()) {
      return it->second.kind_case() == google::protobuf::Value::kNumberValue
                 ? it->second.number_value()
                 : -1;
    }
    if (it->second.kind_case() != google::protobuf::Value::kStructValue) return -1;
    node = &it->second.struct_value();
  }
  return -1;
}

inline double ClassNumber(const std::string& json, const std::string& pool, const std::string& tag,
                          const std::vector<std::string>& field) {
  std::vector<std::string> path = {"pools", pool, "classes", tag};
  path.insert(path.end(), field.begin(), field.end());
  return StateNumber(json, path);
}

}  // namespace mori::umbp::test
