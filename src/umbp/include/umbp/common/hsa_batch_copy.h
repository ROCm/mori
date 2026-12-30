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

#include <cstddef>
#include <cstdint>
#include <string>

namespace mori::umbp {

struct HsaCopyFragment {
  const void* src;
  void* dst;
  size_t bytes;
};

enum class HsaCopyStatus {
  kDone,      // every fragment landed
  kNotTaken,  // no copy is still in flight, so the caller may copy the fragments another way
  kFailed,    // a copy may still be in flight: its destination must not be touched or rewritten
};

// Scatter-gather copies on the SDMA copy engine, through ROCr's batch copy
// (hsa_amd_memory_async_batch_copy): no kernel, no compute units, and the
// fragments of one batch go to the engine back to back instead of one runtime
// submission each.  Host <-> GPU, or GPU -> GPU between two devices.
//
// Off unless UMBP_HBM_COPY_HSA is set (the standalone server sets it on gfx1250, see
// HbmSdmaByDefault), and it also needs the ROCr mode that
// HsaSdmaLinearB2bValue() names in HSA_SDMA_LINEAR_B2B: back-to-back, 1, on gfx9;
// 0, which fans the fragments out over the engines, on gfx1250.  ROCr reads it
// once, when it initialises, so it has to be in the environment before the
// process makes its first HIP call; setting it later changes nothing.  Without it
// a batch is slower than a hipMemcpy per fragment, so a process that did not set
// it never enables this path (on gfx1250 1 is also taken, slower).  The check can
// only see the variable, not whether ROCr already read it.
//
// A host side must be page-locked (hipHostRegister) and given as the GPU's own
// address of it (hipHostGetDevicePointer), as for the gather kernel.  That is
// the host address only when ROCr registers host memory as SVM; with
// HSA_USE_SVM=0, or a driver without SVM, the host address faults the GPU and
// ends the process.
// The copy has the gather kernel's ordering contract: it does not wait for work
// in any stream, and the caller makes the source ready beforehand.
bool HsaBatchCopyEnabled();
// Runtime availability independent of the HbmCopyEngine policy switch. L1 has
// its own opt-in so enabling peer batches need not change DRAM transfers.
bool HsaBatchCopyAvailable();
bool L1HsaBatchCopyRequested();

// Whether UMBP_HBM_COPY_HSA asks for the batch copy: set, and not "", "0", "off"
// or "false".  False when the installed ROCr headers have no batch copy.  Reads
// the environment and nothing else, so a program can call it before its first
// HIP call, to decide whether to put HSA_SDMA_LINEAR_B2B in the environment.
// HsaBatchCopyEnabled() uses the same test.
bool HsaBatchCopyRequested();

// What HSA_SDMA_LINEAR_B2B should be for the GPUs of this host: "1", ROCr's
// back-to-back mode, and "0" when every GPU is a gfx1250, where fanning
// the fragments out over the SDMA engines is about twice as fast for fragments of 2 to
// 8 KiB (2048 B x 6000: 273 us against 575 us; 8448 B x 8000: 356 against 770) and 1.9
// times at 42 KiB (1600 fragments: 92 us against 173).
// Reads KFD's topology and nothing else, so a program can call it before its
// first HIP call, to put the value in the environment.
const char* HsaSdmaLinearB2bValue();

// Whether a server's copies between host memory and its GPUs, and between two of its GPUs, go
// to the SDMA engines when the environment has no UMBP_HBM_COPY_HSA.  Yes on a host with gfx1250
// GPUs alone, in the ROCr mode that uses all their engines (`linear_b2b`, HSA_SDMA_LINEAR_B2B:
// "0", or unset, which the server then makes "0"), and not where ROCr is told to do without them
// (`enable_sdma`, HSA_ENABLE_SDMA: "0").  Measured there with fragments of 2 KiB to 2 MiB on GPUs
// that are computing: the engines copy between 5 % slower and twice as fast as the gather kernel,
// and what is computing keeps 92 % or more of its speed.  Next to the gather kernel, work that
// waits for GPU memory keeps 6 to 25 % of it from 8 KiB a fragment on.
bool HbmSdmaByDefault(bool every_gpu_is_gfx1250, const char* enable_sdma, const char* linear_b2b);
// The same for this host and this process's environment.  Can be called before the first HIP
// call, as HsaSdmaLinearB2bValue().  False when ROCr has no batch copy.
bool HbmSdmaByDefault();

// Whether the copies a server makes over the fabric go to the SDMA engines when the
// environment has neither MORI_IO_FABRIC_COPY_SDMA nor UMBP_L1_FABRIC_COPY_SDMA.  Yes for a
// process that makes such copies (`kernel_path`, UMBP_FABRIC_KERNEL_PATH, is not empty) on a
// host with gfx1250 GPUs alone, whose engines have been checked to reach memory imported from
// another tray, in a ROCr mode the copies are fast in (`linear_b2b`, HSA_SDMA_LINEAR_B2B: "0", or
// unset, which the server then makes "0"): with "1" they reach about 40 % of the copy kernel's
// rate.  Not where ROCr is told to do without the engines (`enable_sdma`, HSA_ENABLE_SDMA: "0").
bool FabricSdmaByDefault(bool every_gpu_is_gfx1250, const char* kernel_path,
                         const char* enable_sdma, const char* linear_b2b);
// The same for this host and this process's environment.  Can be called before the first HIP
// call, as HsaSdmaLinearB2bValue().  False when ROCr has no batch copy.
bool FabricSdmaByDefault();
// Those of the two switches the environment does not have, by name, for a log line: "A and B".
std::string UnsetFabricSdmaSwitches();

// Fragments in one op of the batch copy: 4096.  Exposed for tests.
size_t HsaBatchCopyEntriesPerOp();

// Which plans the batch copy is worth using for.  The copy engine pays a fixed
// cost per fragment, about 150 ns to the GPU and 100 ns from it, whatever the
// fragment size, while the gather kernel copies the fragments in parallel.
// Measured on MI355X with 6000 fragments in a call, copy engine against kernel:
// 2 KiB is 3.5x slower to the GPU and 2.3x from it, 4 KiB 2.0x and 1.4x, 8 KiB
// 1.2x and 1.0x, 16 KiB 0.95x.  Below the floor the kernel is the faster path; at
// it and above, the copy engine is level or ahead and takes no compute units.
// There is no upper bound, unlike the kernel's: a large fragment is the copy
// engine's best case, and its other way is one hipMemcpy each.  One fragment is
// hipMemcpy's best case, and 0 is nothing to copy.
inline constexpr size_t kHsaMinMeanFragmentBytes = 8ULL << 10;
inline bool HsaShapeEligible(size_t fragments, size_t bytes) {
  return fragments >= 2 && bytes / fragments >= kHsaMinMeanFragmentBytes;
}

// UMBP_HBM_COPY_HSA_FORCE (set, and not "", "0", "off" or "false") drops the
// size rule: every plan with a GPU side goes to the batch copy whatever its
// shape, also fragments under the floor and a single fragment.  For a process
// that copies between pools an engine is computing on, where a gather kernel
// takes compute units from that engine and the copy time matters less.  The
// other conditions stay: a registered host side, and between two GPUs two
// devices with peer access both ways.  Reads the environment and nothing else.
bool HsaBatchCopyAnyShape();

// Blocks until every fragment has landed.  `src_device` / `dst_device` are HIP
// device ordinals, or -1 for host memory.  Fragments must not overlap.
HsaCopyStatus HsaBatchCopy(int src_device, int dst_device, const HsaCopyFragment* fragments,
                           size_t count, std::string* error);

// One batch of HsaBatchCopyMany: the fragments between one pair of devices, and
// what became of them.
struct HsaCopyBatch {
  int src_device = -1;
  int dst_device = -1;
  const HsaCopyFragment* fragments = nullptr;
  size_t count = 0;
  // Out: what HsaBatchCopy would have returned for this batch alone, the reason
  // when it is not kDone, and the time from the call's start until the batch was
  // seen to have landed.
  HsaCopyStatus status = HsaCopyStatus::kNotTaken;
  std::string error;
  double seconds = 0;
};

// Several batches in one call.  Every batch is posted before any is waited for,
// so batches that run on different GPUs' copy engines (host to GPU 0, 1, 2 and 3,
// say) run at the same time instead of one after another.  Blocks until every
// batch has landed or failed.  The batches must not overlap each other.
void HsaBatchCopyMany(HsaCopyBatch* batches, size_t count);

// Batches completed so far; for tests.
uint64_t HsaBatchCopyCount();

}  // namespace mori::umbp
