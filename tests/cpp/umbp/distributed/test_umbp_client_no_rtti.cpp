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
#include "umbp/umbp_client.h"

#ifdef __cpp_rtti
#error "Build this consumer with -fno-rtti"
#endif

int main() {
  using namespace mori::umbp;
  UMBPConfig config;
  config.dram.capacity_bytes = 64ULL << 20;
  config.page_size = 262144;
  auto client = CreateUMBPClient(config);
  if (!client || client->BatchTouch({"missing"}) != 0) return 1;
  const auto caps = client->GetLifetimeCapabilities();
  if (caps.version != 1) return 2;
  ContextRevision id{caps.owner_epoch, "adapter", "branch", 1};
  if (client->ReplaceContext(id, {"missing"}, 1000) != ContextResult::kApplied) return 3;
  ++id.revision;
  return client->EndContext(id) == ContextResult::kApplied ? 0 : 4;
}
