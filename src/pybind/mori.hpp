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

#include <pybind11/pybind11.h>

namespace mori {
void RegisterMoriOps(pybind11::module_& m);
void RegisterMoriShmem(pybind11::module_& m);
void RegisterMoriIo(pybind11::module_& m);
#ifdef MORI_BUILD_COLLECTIVE
void RegisterMoriCcl(pybind11::module_& m);
#endif
#ifdef BUILD_XLA_FFI_OPS
void RegisterXLAFFIOps(pybind11::module_& m);
#endif
#ifdef MORI_BUILD_UMBP
#ifdef MORI_SPARSE_SPDK_PROXY
void RegisterSparseSpdkStore(pybind11::module_& m);
#endif
void RegisterSparseFileReader(pybind11::module_& m);
void RegisterMoriUmbp(pybind11::module_& m);
#endif
}  // namespace mori
