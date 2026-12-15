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

// Private to the pool-rules sources.  Their JSON is read and written through
// protobuf's Struct; these are the pieces the table and the state document
// share, so that neither public header names a protobuf type.

#include <google/protobuf/struct.pb.h>

#include <string>
#include <string_view>

#include "umbp/distributed/pool/pool_rule_table.h"

namespace mori::umbp::pool_rule_json {

// Sets *error (when given) and returns false.
bool Fail(std::string* error, std::string message);

bool Parse(std::string_view json, google::protobuf::Struct* out, std::string* error);
std::string Text(const google::protobuf::Struct& message);

bool TableFromStruct(const google::protobuf::Struct& root, PoolRuleTableForm form,
                     PoolRuleTable* out, std::string* error);
void TableToStruct(const PoolRuleTable& table, google::protobuf::Struct* out);

}  // namespace mori::umbp::pool_rule_json
