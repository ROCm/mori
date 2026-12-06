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
#include <vector>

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
// Off unless UMBP_HBM_COPY_HSA is set, and it also needs the ROCr mode that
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

// Relays.  A copy between two GPUs runs on the source's copy engine and is held
// to the one link between the two devices (about 60 GB/s per direction on MI355X).
// ROCr runs a batch on the engine of the op's src_agent, and nothing says that
// agent must hold the memory: the copy engine of a third GPU reads the source and
// writes the destination through its own links, with no staging buffer.  This
// rests on how ROCr picks the copy agent (hsa_ext_amd.cpp, for a multi-entry
// linear op with a GPU source: "D2D or D2H: use src GPU as the copy engine"), not
// on anything the API documents; test_hbm_copy_hsa checks that it still holds.  Spread
// over the source's engine and R relay GPUs, one copy goes over R + 1 links, up
// to R + 1 times as fast (measured on MI355X, 6 relays: 4.6x for 2000 fragments
// of 8448 B, 5.1x for 8000, 6.2x for 1600 of 41984 B, on an idle node).
//
// UMBP_HBM_COPY_HSA_RELAY names the relay GPUs: "all" (every GPU but the two the
// copy is between), or a comma separated list of HIP device ordinals.  Unset, "",
// "0", "off" and "false" mean no relays, which is the default.  The copy must be
// worth it: UMBP_HBM_COPY_HSA_RELAY_MIN_BYTES (default 1 MiB, where it is already
// about 2x faster; below 0.2 MB it is level with the direct copy) is the smallest
// batch that is sent through relays.  Both are read once.
//
// A relay's engine reads and writes the pool memory through the relay GPU's own
// page tables.  Without peer access from the relay to both devices, in both
// directions, the GPU faults and ROCr ends the process: the caller passes only
// relays it has enabled peer access for (HbmCopyEngine does, with the check it
// makes for the source and destination).  hipMalloc memory and memory opened with
// hipIpcOpenMemHandle both work this way once peer access is on (checked on
// MI355X); other kinds of memory have not been tried.
//
// The configured relays for a batch of `bytes` between two GPUs, never `src_device`
// or `dst_device`: empty for a host side, for the same device, for a batch below
// the minimum, with relays off, or with the batch copy not enabled.
std::vector<int> HsaBatchRelayCandidates(int src_device, int dst_device, size_t bytes);

// Blocks until every fragment has landed.  `src_device` / `dst_device` are HIP
// device ordinals, or -1 for host memory.  Fragments must not overlap.
// `relay_devices` (GPU -> GPU only): the fragments are shared out evenly, in
// order, between the source's engine and these GPUs' engines.  See the note on
// relays above for what each of them must be able to reach.
HsaCopyStatus HsaBatchCopy(int src_device, int dst_device, const HsaCopyFragment* fragments,
                           size_t count, std::string* error,
                           const std::vector<int>& relay_devices = {});

// Batches that went through at least one relay, so far; for tests.
uint64_t HsaBatchRelayCount();

// Batches completed so far; for tests.
uint64_t HsaBatchCopyCount();

}  // namespace mori::umbp
