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

// For tests: reads the pool-rules state document (GetPoolRulesState), a
// node's or a cluster's, by path.

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>

#include <string>
#include <vector>

namespace mori::umbp {

// The value at `path` of a parsed document; null when the path is absent.
inline const google::protobuf::Value* StateValue(const google::protobuf::Struct& root,
                                                 const std::vector<std::string>& path) {
  const google::protobuf::Struct* node = &root;
  for (size_t i = 0; i < path.size(); ++i) {
    auto it = node->fields().find(path[i]);
    if (it == node->fields().end()) return nullptr;
    if (i + 1 == path.size()) return &it->second;
    if (it->second.kind_case() != google::protobuf::Value::kStructValue) return nullptr;
    node = &it->second.struct_value();
  }
  return nullptr;
}

// The document parsed; empty when `json` is no JSON object.
inline google::protobuf::Struct ParsedState(const std::string& json) {
  google::protobuf::Struct root;
  if (!google::protobuf::util::JsonStringToMessage(json, &root).ok()) root.Clear();
  return root;
}

// One number of the document by path, e.g.
// {"pools", "state", "classes", "7", "declined"}.  -1 when the path is absent.
inline double StateNumber(const std::string& json, const std::vector<std::string>& path) {
  const google::protobuf::Struct root = ParsedState(json);
  const google::protobuf::Value* value = StateValue(root, path);
  return value != nullptr && value->kind_case() == google::protobuf::Value::kNumberValue
             ? value->number_value()
             : -1;
}

// Whether the document has anything at `path`.
inline bool StateHas(const std::string& json, const std::vector<std::string>& path) {
  const google::protobuf::Struct root = ParsedState(json);
  return StateValue(root, path) != nullptr;
}

// One number of a class: pools.<pool>.classes.<tag>.<field...>.
inline double ClassNumber(const std::string& json, const std::string& pool, const std::string& tag,
                          const std::vector<std::string>& field) {
  std::vector<std::string> path = {"pools", pool, "classes", tag};
  path.insert(path.end(), field.begin(), field.end());
  return StateNumber(json, path);
}

}  // namespace mori::umbp
