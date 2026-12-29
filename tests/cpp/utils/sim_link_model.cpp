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

const mori_sim_link_model_t kModel{MORI_SIM_LINK_MODEL_VERSION, sizeof(mori_sim_link_model_t),
                                   Place, Rate};

}  // namespace

extern "C" const mori_sim_link_model_t* mori_sim_link_model(void) { return &kModel; }
