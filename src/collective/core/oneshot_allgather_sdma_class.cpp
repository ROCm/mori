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

#include "mori/collective/allgather/oneshot_allgather_sdma_class.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "mori/shmem/shmem.hpp"

namespace mori {
namespace collective {
#if 0
// Implementation of ShmemDeleter::operator()
void ShmemDeleter::operator()(void* ptr) const {
    if (ptr) {
        shmem::ShmemFree(ptr);
    }
}
#endif

// One cacheline for a single uint64_t: the generation counter is re-read by
// every kernel launch, and sharing a line with the flags the peers AMO_SET
// would have that remote traffic invalidate it on every collective.
static constexpr size_t kGenCounterBytes = 128;

// Constructor implementation - delegating version
template <typename T>
AllgatherSdma<T>::AllgatherSdma(int myPe, int npes, size_t transit_buffer_size,
                                bool copy_output_to_user)
    : AllgatherSdma(myPe, npes, transit_buffer_size / 2, transit_buffer_size / 2,
                    copy_output_to_user) {
  // Delegated to another constructor
}

// Main constructor implementation
template <typename T>
AllgatherSdma<T>::AllgatherSdma(int myPe, int npes, size_t input_buffer_size,
                                size_t output_buffer_size, bool copy_output_to_user)
    : myPe_(myPe),
      npes_(npes),
      dtype_size_(sizeof(T)),
      flags_(nullptr, ShmemDeleter()),
      gen_(nullptr, ShmemDeleter()),
      input_transit_buffer_(nullptr),
      input_transit_buffer_size_(input_buffer_size),
      input_transit_buffer_ptr_(nullptr, ShmemDeleter()),
      output_transit_buffer_(nullptr),
      output_transit_buffer_size_(output_buffer_size),
      output_transit_buffer_ptr_(nullptr, ShmemDeleter()),
      async_in_progress_(false),
      async_input_(nullptr),
      async_output_(nullptr),
      async_total_count_(0),
      async_stream_(nullptr),
      async_dst_obj_(),
      async_start_time_(0.0),
      copy_output_to_user_(copy_output_to_user) {
  // 1. Allocate and initialize flags memory
  size_t flagsSize = npes_ * sizeof(uint64_t);
  void* flags = shmem::ShmemMalloc(flagsSize);
  if (flags == nullptr) {
    throw std::runtime_error("Failed to allocate flags memory");
  }
  flags_.reset(static_cast<uint64_t*>(flags));
  ZeroDevice(flags_.get(), flagsSize);
  flagsObj_ = shmem::ShmemQueryMemObjPtr(flags_.get());
  if (!flagsObj_.IsValid()) {
    throw std::runtime_error("Failed to get valid flags memory object");
  }

  // 1b. Generation counter. Only ever touched by our own kernels, so it needs
  // no symmetric memory object; it lives in its own allocation to keep it off
  // the cacheline the peers AMO_SET into.
  void* gen = shmem::ShmemMalloc(kGenCounterBytes);
  if (gen == nullptr) {
    throw std::runtime_error("Failed to allocate generation counter");
  }
  gen_.reset(static_cast<uint64_t*>(gen));
  ZeroDevice(gen_.get(), kGenCounterBytes);

  // 2. Allocate input transit buffer
  input_transit_buffer_ = shmem::ShmemMalloc(input_transit_buffer_size_);
  if (input_transit_buffer_ == nullptr) {
    throw std::runtime_error("Failed to allocate input transit buffer");
  }
  input_transit_buffer_ptr_.reset(input_transit_buffer_);

  // Register input transit buffer
  input_transit_buffer_obj_ =
      shmem::ShmemSymmetricRegister(input_transit_buffer_, input_transit_buffer_size_);
  if (!input_transit_buffer_obj_.IsValid()) {
    throw std::runtime_error("Failed to register input transit buffer");
  }

  // 3. Allocate output transit buffer
  output_transit_buffer_ = shmem::ShmemMalloc(output_transit_buffer_size_);
  if (output_transit_buffer_ == nullptr) {
    throw std::runtime_error("Failed to allocate output transit buffer");
  }
  output_transit_buffer_ptr_.reset(output_transit_buffer_);

  // Register output transit buffer
  output_transit_buffer_obj_ =
      shmem::ShmemSymmetricRegister(output_transit_buffer_, output_transit_buffer_size_);
  if (!output_transit_buffer_obj_.IsValid()) {
    throw std::runtime_error("Failed to register output transit buffer");
  }

  // 4. Print initialization information
  printf("AllgatherSdma initialized: PE %d of %d\n", myPe_, npes_);
  printf("  Flags allocated: %zu bytes at %p\n", flagsSize, flags_.get());
  printf("  Generation counter at %p\n", gen_.get());
  printf("  Input transit buffer: %.2f MB at %p\n", input_transit_buffer_size_ / (1024.0 * 1024.0),
         input_transit_buffer_);
  printf("  Output transit buffer: %.2f MB at %p\n",
         output_transit_buffer_size_ / (1024.0 * 1024.0), output_transit_buffer_);
}

// Destructor
template <typename T>
AllgatherSdma<T>::~AllgatherSdma() {
  if (async_in_progress_) {
    cancel_async();
  }
  // Finalize already released the memory and registrations of an earlier session.
  if (!flags_.get_deleter().Live()) {
    registered_output_buffers_.clear();
    flags_.release();
    gen_.release();
    input_transit_buffer_ptr_.release();
    output_transit_buffer_ptr_.release();
    return;
  }
  for (auto& [addr, entry] : registered_output_buffers_) {
    shmem::ShmemSymmetricDeregister(reinterpret_cast<void*>(addr), entry.size);
  }
  registered_output_buffers_.clear();
  if (flags_) {
    printf("AllgatherSdma destroyed: PE %d\n", myPe_);
  }
}

template <typename T>
std::pair<application::SymmMemObjPtr, size_t> AllgatherSdma<T>::find_registered(void* ptr) const {
  if (ptr == nullptr) {
    return {application::SymmMemObjPtr{}, 0};
  }
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  auto it = registered_output_buffers_.upper_bound(addr);
  if (it != registered_output_buffers_.begin()) {
    --it;
    uintptr_t base = it->first;
    if (addr >= base && addr < base + it->second.size) {
      size_t offset = addr - base;
      return {it->second.obj, offset};
    }
  }
  return {application::SymmMemObjPtr{}, 0};
}

template <typename T>
void AllgatherSdma<T>::register_output_buffer(void* ptr, size_t size) {
  uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
  if (find_registered(ptr).first.IsValid()) {
    return;
  }
  auto obj = shmem::ShmemSymmetricRegister(ptr, size);
  if (!obj.IsValid()) {
    throw std::runtime_error("Failed to register external output buffer");
  }
  registered_output_buffers_[key] = {obj, size};
  printf("PE %d: Registered output buffer %p (%.2f MB)\n", myPe_, ptr, size / (1024.0 * 1024.0));
}

template <typename T>
void AllgatherSdma<T>::deregister_output_buffer(void* ptr) {
  uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
  auto it = registered_output_buffers_.find(key);
  if (it == registered_output_buffers_.end()) {
    return;
  }
  shmem::ShmemSymmetricDeregister(ptr, it->second.size);
  registered_output_buffers_.erase(it);
  printf("PE %d: Deregistered output buffer %p\n", myPe_, ptr);
}

template <typename T>
bool AllgatherSdma<T>::is_output_registered(void* ptr) const {
  return find_registered(ptr).first.IsValid();
}

// ================ NEW: Async API Implementations ================

template <typename T>
bool AllgatherSdma<T>::start_async(T* input, T* output, size_t total_count, hipStream_t stream) {
  // Check if another async operation is in progress
  bool expected = false;
  if (!async_in_progress_.compare_exchange_strong(expected, true)) {
    printf("PE %d: Another async operation is already in progress\n", myPe_);
    return false;
  }

  (void)input;
  (void)output;
  (void)total_count;
  (void)stream;
  async_in_progress_ = false;
  throw std::runtime_error("Use Python JIT launch path");
}

template <typename T>
double AllgatherSdma<T>::wait_async(hipStream_t stream) {
  if (!async_in_progress_) {
    printf("PE %d: No async operation in progress\n", myPe_);
    return -1.0;
  }

  (void)stream;
  throw std::runtime_error("Use Python JIT launch path");
}

template <typename T>
void AllgatherSdma<T>::cancel_async() {
  if (async_in_progress_) {
    printf("PE %d: Cancelling async operation\n", myPe_);

    // Reset async state
    async_in_progress_ = false;
    async_input_ = nullptr;
    async_output_ = nullptr;
    async_total_count_ = 0;
    async_stream_ = nullptr;
    async_dst_obj_ = {};
    async_start_time_ = 0.0;

    // Reset flags
    // resetFlags();
  }
}

// ================ END: Async API Implementations ================

// ensure_buffer_size implementation (unchanged)
template <typename T>
bool AllgatherSdma<T>::ensure_buffer_size(void*& buffer,
                                          std::unique_ptr<void, ShmemDeleter>& buffer_ptr,
                                          size_t& current_size,
                                          application::SymmMemObjPtr& buffer_obj,
                                          size_t required_size, const char* buffer_name) {
  if (required_size <= current_size) {
    return true;
  }

  // If buffer is not large enough, reallocate
  printf("PE %d: %s too small: required %.2f MB, current %.2f MB\n", myPe_, buffer_name,
         required_size / (1024.0 * 1024.0), current_size / (1024.0 * 1024.0));

  // First release the old one
  buffer_ptr.reset();

  // Allocate new one
  current_size = required_size;
  buffer = shmem::ShmemMalloc(current_size);
  if (buffer == nullptr) {
    fprintf(stderr, "PE %d: Failed to reallocate %s of size %.2f MB\n", myPe_, buffer_name,
            current_size / (1024.0 * 1024.0));
    return false;
  }
  buffer_ptr.reset(buffer);

  // Re-register
  buffer_obj = shmem::ShmemSymmetricRegister(buffer, current_size);
  if (!buffer_obj.IsValid()) {
    fprintf(stderr, "PE %d: Failed to re-register %s\n", myPe_, buffer_name);
    return false;
  }

  printf("PE %d: %s reallocated to %.2f MB\n", myPe_, buffer_name,
         current_size / (1024.0 * 1024.0));
  return true;
}

// copy_input_to_transit implementation (unchanged)
template <typename T>
void AllgatherSdma<T>::copy_input_to_transit(T* input, size_t total_count, hipStream_t stream) {
  size_t input_bytes = total_count * dtype_size_;

  // Verify pointer validity
  if (input == nullptr) {
    fprintf(stderr, "PE %d: Input pointer is null\n", myPe_);
    throw std::runtime_error("Input pointer is null");
  }

  if (input_transit_buffer_ == nullptr) {
    fprintf(stderr, "PE %d: Input transit buffer is null\n", myPe_);
    throw std::runtime_error("Input transit buffer is null");
  }

  // Copy from user input buffer to input transit buffer
  hipError_t err = hipSuccess;
  if (stream != nullptr) {
    err =
        hipMemcpyAsync(input_transit_buffer_, input, input_bytes, hipMemcpyDeviceToDevice, stream);
    // Immediately synchronize to ensure copy completes
    hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
      fprintf(stderr, "PE %d: Stream synchronization failed: %s\n", myPe_,
              hipGetErrorString(sync_err));
    }
  } else {
    err = hipMemcpy(input_transit_buffer_, input, input_bytes, hipMemcpyDeviceToDevice);
  }

  if (err != hipSuccess) {
    fprintf(stderr, "PE %d: Failed to copy input to transit buffer: %s\n", myPe_,
            hipGetErrorString(err));
    throw std::runtime_error("Input copy failed");
  }
}

// copy_output_to_user implementation (unchanged)
template <typename T>
void AllgatherSdma<T>::copy_output_to_user(T* output, size_t total_count, hipStream_t stream) {
  size_t total_elements = total_count * npes_;
  size_t output_bytes = total_elements * dtype_size_;

  // Verify pointer validity
  if (output == nullptr) {
    fprintf(stderr, "PE %d: Output pointer is null\n", myPe_);
    throw std::runtime_error("Output pointer is null");
  }

  if (output_transit_buffer_ == nullptr) {
    fprintf(stderr, "PE %d: Output transit buffer is null\n", myPe_);
    throw std::runtime_error("Output transit buffer is null");
  }

  // Copy from output transit buffer to user output buffer
  // Note: Synchronization is handled by caller (Python layer or wait_async)
  // Do NOT synchronize here to avoid blocking and double synchronization
  hipError_t err = hipSuccess;
  if (stream != nullptr) {
    err = hipMemcpyAsync(output, output_transit_buffer_, output_bytes, hipMemcpyDeviceToDevice,
                         stream);
    // Do NOT synchronize here - let caller handle synchronization
  } else {
    err = hipMemcpy(output, output_transit_buffer_, output_bytes, hipMemcpyDeviceToDevice);
  }

  if (err != hipSuccess) {
    fprintf(stderr, "PE %d: Failed to copy from transit buffer to output: %s\n", myPe_,
            hipGetErrorString(err));
    throw std::runtime_error("Output copy failed");
  }
}

// operator() implementation (modified to check async status)
// Returns true on success, false on failure
// Synchronization must be done by caller
template <typename T>
bool AllgatherSdma<T>::operator()(T* input, T* output, size_t total_count, hipStream_t stream) {
  // Check if async operation is in progress
  if (async_in_progress_) {
    printf("PE %d: Cannot execute sync operation while async is in progress\n", myPe_);
    printf("  Call cancel_async() first or wait for async to complete\n");
    return false;
  }

  (void)input;
  (void)output;
  (void)total_count;
  (void)stream;
  throw std::runtime_error("Use Python JIT launch path");
}

// ================ JIT prepare/finish methods ================

template <typename T>
int64_t AllgatherSdma<T>::prepare_sync(T* input, T* output, size_t total_count,
                                       hipStream_t stream) {
  (void)stream;
  auto [regObj, byteOffset] = find_registered(output);
  bool direct = regObj.IsValid();

  jit_args_.myPe = myPe_;
  jit_args_.npes = npes_;
  jit_args_.input = input;
  jit_args_.srcMemObj = input_transit_buffer_obj_;
  jit_args_.dstMemObj = direct ? regObj : output_transit_buffer_obj_;
  jit_args_.flagsMemObj = flagsObj_;
  jit_args_.elementCount = total_count;
  jit_args_.dstBaseOffset = direct ? byteOffset : 0;
  jit_args_.genCounter = gen_.get();
  jit_args_.splitSizes = nullptr;
  jit_args_.splitOffsets = nullptr;
  jit_args_.splitCount = 0;

  return (int64_t)&jit_args_;
}

template <typename T>
int64_t AllgatherSdma<T>::prepare_sync_param_contiguous(T* input, T* output, size_t total_count,
                                                        const size_t* split_sizes,
                                                        const size_t* split_offsets,
                                                        size_t split_count, hipStream_t stream) {
  (void)stream;
  auto [regObj, byteOffset] = find_registered(output);
  bool direct = regObj.IsValid();

  jit_args_.myPe = myPe_;
  jit_args_.npes = npes_;
  jit_args_.input = input;
  jit_args_.srcMemObj = input_transit_buffer_obj_;
  jit_args_.dstMemObj = direct ? regObj : output_transit_buffer_obj_;
  jit_args_.flagsMemObj = flagsObj_;
  jit_args_.elementCount = total_count;
  jit_args_.dstBaseOffset = direct ? byteOffset : 0;
  jit_args_.genCounter = gen_.get();
  jit_args_.splitSizes = split_sizes;
  jit_args_.splitOffsets = split_offsets;
  jit_args_.splitCount = split_count;

  return (int64_t)&jit_args_;
}

template <typename T>
double AllgatherSdma<T>::finish_sync(T* output, size_t total_count, hipStream_t stream,
                                     bool capturing) {
  // See the header: the fused kernel already blocks on every peer's flag
  // before it retires, so these syncs are not what makes the result visible.
  if (!capturing) {
    hipError_t err = stream ? hipStreamSynchronize(stream) : hipDeviceSynchronize();
    if (err != hipSuccess) {
      fprintf(stderr, "PE %d: Synchronization failed: %s\n", myPe_, hipGetErrorString(err));
      throw std::runtime_error("Synchronization failed");
    }
  }

  bool direct = find_registered(output).first.IsValid();
  if (!direct && copy_output_to_user_) {
    copy_output_to_user(output, total_count, stream);
    if (!capturing) {
      (void)(stream ? hipStreamSynchronize(stream) : hipDeviceSynchronize());
    }
  }

  return 0.0;
}

template <typename T>
int64_t AllgatherSdma<T>::prepare_async_start(T* input, T* output, size_t total_count,
                                              hipStream_t stream) {
  bool expected = false;
  if (!async_in_progress_.compare_exchange_strong(expected, true)) {
    throw std::runtime_error("Another async operation is already in progress");
  }

  async_input_ = input;
  async_output_ = output;
  async_total_count_ = total_count;
  async_stream_ = stream;
  async_start_time_ = CollectiveWallTime();

  auto [regObj, byteOffset] = find_registered(output);
  bool direct = regObj.IsValid();
  auto& dst_obj = direct ? regObj : output_transit_buffer_obj_;
  async_dst_obj_ = dst_obj;

  jit_args_.myPe = myPe_;
  jit_args_.npes = npes_;
  jit_args_.input = input;
  jit_args_.srcMemObj = input_transit_buffer_obj_;
  jit_args_.dstMemObj = dst_obj;
  jit_args_.flagsMemObj = flagsObj_;
  jit_args_.elementCount = total_count;
  jit_args_.dstBaseOffset = direct ? byteOffset : 0;
  // The PUT kernel never touches the flags, so it ignores this; the paired WAIT
  // kernel is where the generation is derived and advanced.
  jit_args_.genCounter = gen_.get();
  jit_args_.splitSizes = nullptr;
  jit_args_.splitOffsets = nullptr;
  jit_args_.splitCount = 0;

  return (int64_t)&jit_args_;
}

template <typename T>
int64_t AllgatherSdma<T>::prepare_async_start_param_contiguous(
    T* input, T* output, size_t total_count, const size_t* split_sizes, const size_t* split_offsets,
    size_t split_count, hipStream_t stream) {
  bool expected = false;
  if (!async_in_progress_.compare_exchange_strong(expected, true)) {
    throw std::runtime_error("Another async operation is already in progress");
  }

  async_input_ = input;
  async_output_ = output;
  async_total_count_ = total_count;
  async_stream_ = stream;
  async_start_time_ = CollectiveWallTime();

  auto [regObj, byteOffset] = find_registered(output);
  bool direct = regObj.IsValid();
  auto& dst_obj = direct ? regObj : output_transit_buffer_obj_;
  async_dst_obj_ = dst_obj;

  jit_args_.myPe = myPe_;
  jit_args_.npes = npes_;
  jit_args_.input = input;
  jit_args_.srcMemObj = input_transit_buffer_obj_;
  jit_args_.dstMemObj = dst_obj;
  jit_args_.flagsMemObj = flagsObj_;
  jit_args_.elementCount = total_count;
  jit_args_.dstBaseOffset = direct ? byteOffset : 0;
  jit_args_.genCounter = gen_.get();
  jit_args_.splitSizes = split_sizes;
  jit_args_.splitOffsets = split_offsets;
  jit_args_.splitCount = split_count;

  return (int64_t)&jit_args_;
}

template <typename T>
void AllgatherSdma<T>::after_async_start() {}

template <typename T>
int64_t AllgatherSdma<T>::prepare_async_wait(hipStream_t stream) {
  if (!async_in_progress_) {
    throw std::runtime_error("No async operation in progress");
  }
  (void)stream;

  jit_args_.myPe = myPe_;
  jit_args_.npes = npes_;
  jit_args_.input = nullptr;
  jit_args_.srcMemObj = {};
  jit_args_.dstMemObj = async_dst_obj_.IsValid() ? async_dst_obj_ : output_transit_buffer_obj_;
  jit_args_.flagsMemObj = flagsObj_;
  jit_args_.elementCount = 0;
  jit_args_.dstBaseOffset = 0;
  jit_args_.genCounter = gen_.get();
  jit_args_.splitSizes = nullptr;
  jit_args_.splitOffsets = nullptr;
  jit_args_.splitCount = 0;

  return (int64_t)&jit_args_;
}

template <typename T>
double AllgatherSdma<T>::finish_async_wait(hipStream_t stream, bool capturing) {
  if (!async_in_progress_) {
    throw std::runtime_error("No async operation in progress");
  }

  hipStream_t wait_stream = (stream != nullptr) ? stream : async_stream_;

  // Under `capturing` the stream already carries the ordering: the wait kernel
  // does not retire until every peer's flag is set, and the copy-out below is
  // enqueued behind it. Only the returned duration becomes meaningless.
  if (!capturing) {
    hipError_t err = wait_stream ? hipStreamSynchronize(wait_stream) : hipDeviceSynchronize();
    if (err != hipSuccess) {
      fprintf(stderr, "PE %d: Synchronization failed: %s\n", myPe_, hipGetErrorString(err));
      cancel_async();
      throw std::runtime_error("Synchronization failed");
    }
  }

  bool direct = find_registered(async_output_).first.IsValid();
  if (!direct && copy_output_to_user_) {
    copy_output_to_user(async_output_, async_total_count_, wait_stream);
    if (!capturing) {
      (void)(wait_stream ? hipStreamSynchronize(wait_stream) : hipDeviceSynchronize());
    }
  }

  double end_time = CollectiveWallTime();
  // Nothing waited for the transfer under `capturing`; see finish_sync.
  double duration = capturing ? -1.0 : end_time - async_start_time_;

  async_in_progress_ = false;
  async_input_ = nullptr;
  async_output_ = nullptr;
  async_total_count_ = 0;
  async_stream_ = nullptr;
  async_dst_obj_ = {};
  async_start_time_ = 0.0;

  return duration;
}

// ================ END: JIT prepare/finish methods ================

template <typename T>
void AllgatherSdma<T>::resetFlags() {
  // Flags and generation counter must go back together: a zeroed counter next
  // to surviving flag values makes the next kernel derive generation 1, find
  // every peer already above it and skip the wait entirely.
  if (flags_) {
    size_t flagsSize = npes_ * sizeof(uint64_t);
    ZeroDevice(flags_.get(), flagsSize);
  }
  if (gen_) {
    ZeroDevice(gen_.get(), kGenCounterBytes);
  }
}

// Explicit instantiation of common types
template class AllgatherSdma<uint32_t>;
template class AllgatherSdma<uint64_t>;
template class AllgatherSdma<int32_t>;
template class AllgatherSdma<int64_t>;
template class AllgatherSdma<float>;
template class AllgatherSdma<double>;

}  // namespace collective
}  // namespace mori
