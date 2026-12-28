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
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <utility>
#include <vector>

#include "umbp/common/aligned_buffer.h"
#include "umbp/local/tiers/ssd_tier.h"
#include "umbp/storage/io/storage_io_driver.h"

using namespace mori::umbp;

void test_segmented_recovery() {
  std::cout << "test_segmented_recovery... ";
  const std::string dir = "/tmp/umbp_test_segmented_recovery";

  UMBPConfig cfg;
  cfg.ssd.enabled = true;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;

  {
    SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);
    std::vector<char> payload(4096, 'R');
    assert(tier.Write("recover_key", payload.data(), payload.size()));
  }

  {
    SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);
    std::vector<char> buf(4096, 0);
    assert(tier.ReadIntoPtr("recover_key", reinterpret_cast<uintptr_t>(buf.data()), buf.size()));
    assert(buf == std::vector<char>(4096, 'R'));
    tier.Clear();
  }
  std::cout << "PASSED" << std::endl;
}

void test_segmented_overwrite_generation() {
  std::cout << "test_segmented_overwrite_generation... ";
  const std::string dir = "/tmp/umbp_test_segmented_overwrite";

  UMBPConfig cfg;
  cfg.ssd.enabled = true;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;

  SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);
  std::vector<char> a(1024, 'A');
  std::vector<char> b(1024, 'B');
  assert(tier.Write("gen_key", a.data(), a.size()));
  assert(tier.Write("gen_key", b.data(), b.size()));

  std::vector<char> out(1024, 0);
  assert(tier.ReadIntoPtr("gen_key", reinterpret_cast<uintptr_t>(out.data()), out.size()));
  assert(out == b);
  tier.Clear();
  std::cout << "PASSED" << std::endl;
}

void test_segmented_io_uring_backend() {
  std::cout << "test_segmented_io_uring_backend... ";
  const std::string dir = "/tmp/umbp_test_segmented_io_uring";

  UMBPConfig cfg;
  cfg.ssd.enabled = true;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;

  cfg.ssd.io.backend = UMBPIoBackend::IoUring;
  cfg.ssd.durability.mode = UMBPDurabilityMode::Strict;
  cfg.ssd.io.queue_depth = 128;

  std::unique_ptr<SSDTier> tier_ptr;
  try {
    tier_ptr = std::make_unique<SSDTier>(dir, cfg.ssd.capacity_bytes, cfg.ssd);
  } catch (const std::runtime_error& e) {
    std::cout << "SKIPPED (io_uring unavailable: " << e.what() << ")" << std::endl;
    return;
  }
  auto& tier = *tier_ptr;
  std::vector<char> payload(4096, 'U');
  assert(tier.Write("uring_key", payload.data(), payload.size()));

  std::vector<char> out(4096, 0);
  assert(tier.ReadIntoPtr("uring_key", reinterpret_cast<uintptr_t>(out.data()), out.size()));
  assert(out == payload);
  tier.Clear();
  std::cout << "PASSED" << std::endl;
}

void test_ssd_batch_read() {
  std::cout << "test_ssd_batch_read... ";
  const std::string dir = "/tmp/umbp_test_ssd_batch_read";

  UMBPConfig cfg;
  cfg.ssd.enabled = true;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;

  SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);

  constexpr size_t kNumKeys = 10;
  constexpr size_t kValueSize = 4096;
  std::vector<std::vector<char>> payloads(kNumKeys);
  std::vector<std::string> keys(kNumKeys);
  for (size_t i = 0; i < kNumKeys; ++i) {
    keys[i] = "batch_read_key_" + std::to_string(i);
    payloads[i].assign(kValueSize, static_cast<char>('A' + i));
    assert(tier.Write(keys[i], payloads[i].data(), payloads[i].size()));
  }

  auto* ssd = &tier;

  std::vector<std::vector<char>> buffers(kNumKeys, std::vector<char>(kValueSize, 0));
  std::vector<uintptr_t> ptrs(kNumKeys);
  std::vector<size_t> sizes(kNumKeys, kValueSize);
  for (size_t i = 0; i < kNumKeys; ++i) {
    ptrs[i] = reinterpret_cast<uintptr_t>(buffers[i].data());
  }

  auto results = ssd->ReadBatchIntoPtr(keys, ptrs, sizes);
  for (size_t i = 0; i < kNumKeys; ++i) {
    assert(results[i]);
    assert(buffers[i] == payloads[i]);
  }

  tier.Clear();
  std::cout << "PASSED" << std::endl;
}

void test_ssd_batch_read_partial() {
  std::cout << "test_ssd_batch_read_partial... ";
  const std::string dir = "/tmp/umbp_test_ssd_batch_read_partial";

  UMBPConfig cfg;
  cfg.ssd.enabled = true;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;

  SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);

  constexpr size_t kExist = 5;
  constexpr size_t kTotal = 7;
  constexpr size_t kValueSize = 2048;
  std::vector<std::string> keys(kTotal);
  std::vector<std::vector<char>> payloads(kExist);
  for (size_t i = 0; i < kTotal; ++i) {
    keys[i] = "partial_key_" + std::to_string(i);
  }
  for (size_t i = 0; i < kExist; ++i) {
    payloads[i].assign(kValueSize, static_cast<char>('X' + i));
    assert(tier.Write(keys[i], payloads[i].data(), payloads[i].size()));
  }

  auto* ssd = &tier;

  std::vector<std::vector<char>> buffers(kTotal, std::vector<char>(kValueSize, 0));
  std::vector<uintptr_t> ptrs(kTotal);
  std::vector<size_t> sizes(kTotal, kValueSize);
  for (size_t i = 0; i < kTotal; ++i) {
    ptrs[i] = reinterpret_cast<uintptr_t>(buffers[i].data());
  }

  auto results = ssd->ReadBatchIntoPtr(keys, ptrs, sizes);
  for (size_t i = 0; i < kExist; ++i) {
    assert(results[i]);
    assert(buffers[i] == payloads[i]);
  }
  for (size_t i = kExist; i < kTotal; ++i) {
    assert(!results[i]);
  }

  tier.Clear();
  std::cout << "PASSED" << std::endl;
}

void test_ssd_batch_read_io_uring() {
  std::cout << "test_ssd_batch_read_io_uring... ";
  const std::string dir = "/tmp/umbp_test_ssd_batch_read_uring";

  UMBPConfig cfg;
  cfg.ssd.enabled = true;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;
  cfg.ssd.io.backend = UMBPIoBackend::IoUring;
  cfg.ssd.io.queue_depth = 128;

  std::unique_ptr<SSDTier> tier_ptr;
  try {
    tier_ptr = std::make_unique<SSDTier>(dir, cfg.ssd.capacity_bytes, cfg.ssd);
  } catch (const std::runtime_error& e) {
    std::cout << "SKIPPED (io_uring unavailable: " << e.what() << ")" << std::endl;
    return;
  }
  auto& tier = *tier_ptr;

  constexpr size_t kNumKeys = 8;
  constexpr size_t kValueSize = 8192;
  std::vector<std::vector<char>> payloads(kNumKeys);
  std::vector<std::string> keys(kNumKeys);
  for (size_t i = 0; i < kNumKeys; ++i) {
    keys[i] = "uring_batch_" + std::to_string(i);
    payloads[i].assign(kValueSize, static_cast<char>('0' + i));
    assert(tier.Write(keys[i], payloads[i].data(), payloads[i].size()));
  }

  auto* ssd = &tier;

  std::vector<std::vector<char>> buffers(kNumKeys, std::vector<char>(kValueSize, 0));
  std::vector<uintptr_t> ptrs(kNumKeys);
  std::vector<size_t> sizes(kNumKeys, kValueSize);
  for (size_t i = 0; i < kNumKeys; ++i) {
    ptrs[i] = reinterpret_cast<uintptr_t>(buffers[i].data());
  }

  auto results = ssd->ReadBatchIntoPtr(keys, ptrs, sizes);
  for (size_t i = 0; i < kNumKeys; ++i) {
    assert(results[i]);
    assert(buffers[i] == payloads[i]);
  }

  tier.Clear();
  std::cout << "PASSED" << std::endl;
}

// A failed completion fails only the call it belongs to: the call reaps all of
// its own requests before it returns, so the next call on the same io_uring
// driver does not read them as its own.
void test_io_uring_error_fails_only_its_call() {
  std::cout << "test_io_uring_error_fails_only_its_call... ";
  auto driver = CreateStorageIoDriver(UMBPIoBackend::IoUring, 8);
  if (!driver->Capabilities().native_async) {
    std::cout << "SKIPPED (io_uring unavailable)" << std::endl;
    return;
  }
  const std::string path = "/tmp/umbp_test_io_uring_error";
  int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  int read_only = ::open(path.c_str(), O_RDONLY);  // writes through it fail with EBADF
  int pipe_fds[2];
  assert(fd >= 0 && read_only >= 0 && ::pipe(pipe_fds) == 0);
  std::vector<char> data(4096, 'D'), out(4096, 0), piped(4096, 0);

  // Before Linux 5.18 the first write fails while it is prepared and the kernel
  // stops submitting there, so the second write is still in the SQ ring.
  std::vector<IoWriteOp> failing = {{read_only, data.data(), data.size(), 0},
                                    {fd, data.data(), data.size(), 0}};
  assert(!driver->WriteBatch(failing).ok());
  assert(driver->WriteBatch({{fd, data.data(), data.size(), 0}}).ok());

  // The pipe read is still in flight when the read past EOF fails the call, so
  // the call returns only after the writer thread has fed the pipe.
  std::atomic<bool> fed{false};
  std::thread writer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    fed = true;
    if (::write(pipe_fds[1], "x", 1) != 1) std::abort();
  });
  std::vector<IoReadOp> short_read = {{pipe_fds[0], piped.data(), piped.size(), 0},
                                      {fd, out.data(), out.size(), 8192}};
  assert(!driver->ReadBatch(short_read).ok());
  assert(fed);
  writer.join();
  assert(driver->ReadBatch({{fd, out.data(), out.size(), 0}}).ok());
  assert(out == data);

  assert(!driver->WriteAt(read_only, data.data(), data.size(), 0).ok());
  assert(driver->WriteAt(fd, data.data(), data.size(), 0).ok());

  for (int f : {read_only, fd, pipe_fds[0], pipe_fds[1]}) ::close(f);
  ::unlink(path.c_str());
  std::cout << "PASSED" << std::endl;
}

// A request the kernel answers with EAGAIN did not run, so the driver submits it
// again and the call succeeds.  One that keeps answering EAGAIN past the retry
// bound fails its call, and the next call on the driver still works.
void test_io_uring_eagain_is_retried() {
  std::cout << "test_io_uring_eagain_is_retried... ";
  if (!CreateIoUringStorageIoDriverForTest(8, 0)->Capabilities().native_async) {
    std::cout << "SKIPPED (io_uring unavailable)" << std::endl;
    return;
  }
  const std::string path = "/tmp/umbp_test_io_uring_eagain";
  int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  assert(fd >= 0);
  // Three 1 MiB requests per call; two of them answer EAGAIN once.
  std::vector<char> data(3 << 20), out(3 << 20, 0);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<char>(i * 131 + 7);
  const size_t mib = 1 << 20;

  std::vector<IoWriteOp> writes = {{fd, data.data(), mib, 0},
                                   {fd, data.data() + mib, mib, mib},
                                   {fd, data.data() + 2 * mib, mib, 2 * mib}};
  assert(CreateIoUringStorageIoDriverForTest(8, 2)->WriteBatch(writes).ok());

  std::vector<IoReadOp> reads = {{fd, out.data(), mib, 0},
                                 {fd, out.data() + mib, mib, mib},
                                 {fd, out.data() + 2 * mib, mib, 2 * mib}};
  assert(CreateIoUringStorageIoDriverForTest(8, 2)->ReadBatch(reads).ok());
  assert(out == data);

  out.assign(out.size(), 0);
  assert(CreateIoUringStorageIoDriverForTest(8, 2)->ReadAt(fd, out.data(), out.size(), 0).ok());
  assert(out == data);

  // One EAGAIN more than the driver retries: the read fails with EAGAIN.
  auto driver = CreateIoUringStorageIoDriverForTest(8, 4);
  std::vector<char> small(4096, 0);
  IoStatus failed = driver->ReadAt(fd, small.data(), small.size(), 0);
  assert(!failed.ok() && failed.os_errno() == EAGAIN);
  assert(driver->ReadAt(fd, small.data(), small.size(), 0).ok());
  assert(std::equal(small.begin(), small.end(), data.begin()));

  ::close(fd);
  ::unlink(path.c_str());
  std::cout << "PASSED" << std::endl;
}

// A reserved record is invisible until committed; an aborted one mid-log is
// skipped on reopen without hiding the records after it.
void test_reserved_records() {
  std::cout << "test_reserved_records... ";
  const std::string dir = "/tmp/umbp_test_reserved_records";
  UMBPConfig cfg;
  cfg.ssd.storage_dir = dir;
  cfg.ssd.capacity_bytes = 64 * 1024 * 1024;
  const std::vector<char> kept(5000, 'K'), after(3000, 'A');
  {
    SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);
    auto r = tier.ReserveRecord("kept", kept.size());
    auto dropped = tier.ReserveRecord("dropped", 4096);
    assert(r && dropped);
    assert(tier.Write("after", after.data(), after.size()));
    AlignedBuffer value(kept.size());  // O_DIRECT-legal when the tier runs direct
    std::memcpy(value.data(), kept.data(), kept.size());
    assert(::pwrite(r->location.fd, value.data(), value.padded_size(), r->location.value_offset) ==
           static_cast<ssize_t>(value.padded_size()));
    assert(tier.CommitRecord("kept", *r));
    tier.AbortRecord("dropped", *dropped);
    assert(!tier.Exists("dropped"));
  }
  SSDTier tier(dir, cfg.ssd.capacity_bytes, cfg.ssd);
  std::vector<char> out(kept.size());
  assert(tier.ReadIntoPtr("kept", reinterpret_cast<uintptr_t>(out.data()), out.size()));
  assert(out == kept);
  out.assign(after.size(), 0);
  assert(tier.ReadIntoPtr("after", reinterpret_cast<uintptr_t>(out.data()), out.size()));
  assert(out == after);
  assert(!tier.Exists("dropped"));
  tier.Clear();
  std::cout << "PASSED" << std::endl;
}

// A read op with a tail fills two buffers from consecutive file bytes, wherever
// the 1 MiB request boundaries fall, writes nothing past either buffer, and
// fails when the file ends inside the tail.
void test_read_batch_tail(UMBPIoBackend backend) {
  const bool uring = backend == UMBPIoBackend::IoUring;
  std::cout << "test_read_batch_tail(" << (uring ? "io_uring" : "posix") << ")... ";
  auto driver = CreateStorageIoDriver(backend, 8);
  if (uring && !driver->Capabilities().native_async) {
    std::cout << "SKIPPED (io_uring unavailable)" << std::endl;
    return;
  }
  const std::string path = "/tmp/umbp_test_read_batch_tail";
  int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  assert(fd >= 0);
  const size_t kib = 1 << 10, mib = 1 << 20;
  std::vector<char> file(4 * mib);
  // The MiB index is mixed in, so a read a whole io_uring request off differs.
  for (size_t i = 0; i < file.size(); ++i)
    file[i] = static_cast<char>((i * 131) ^ (i >> 12) ^ ((i >> 20) * 37));
  assert(driver->WriteAt(fd, file.data(), file.size(), 0).ok());

  // {size, tail_size}: both in one request; the tail ends a request; the tail is
  // a request of its own; the tail spans requests; only a tail; no tail.
  const std::vector<std::pair<size_t, size_t>> shapes = {
      {648 * kib, 4 * kib}, {mib - 4 * kib, 4 * kib},
      {mib, 4 * kib},       {mib / 2, 2 * mib},
      {0, 4 * kib},         {8 * kib, 0}};
  const uint64_t offset = 4 * kib;
  std::vector<std::vector<char>> heads, tails;
  auto make_ops = [&] {
    heads.clear();
    tails.clear();
    std::vector<IoReadOp> ops;
    for (const auto& [size, tail_size] : shapes) {
      heads.emplace_back(size + 1, 'G');
      tails.emplace_back(tail_size + 1, 'G');
    }
    for (size_t i = 0; i < shapes.size(); ++i) {
      ops.push_back(
          {fd, heads[i].data(), shapes[i].first, offset, tails[i].data(), shapes[i].second});
    }
    return ops;
  };
  auto check = [&] {
    for (size_t i = 0; i < shapes.size(); ++i) {
      const auto [size, tail_size] = shapes[i];
      assert(std::memcmp(heads[i].data(), file.data() + offset, size) == 0);
      assert(std::memcmp(tails[i].data(), file.data() + offset + size, tail_size) == 0);
      assert(heads[i][size] == 'G' && tails[i][tail_size] == 'G');
    }
  };
  assert(driver->ReadBatch(make_ops()).ok());
  check();
  if (uring) {  // requests answered with EAGAIN are read again into both buffers
    assert(CreateIoUringStorageIoDriverForTest(8, 3)->ReadBatch(make_ops()).ok());
    check();
  }

  // 8 KiB before the end of the file: the head fits, the tail does not.
  std::vector<char> head(4 * kib), tail(8 * kib);
  assert(!driver
              ->ReadBatch(
                  {{fd, head.data(), head.size(), file.size() - 8 * kib, tail.data(), tail.size()}})
              .ok());
  assert(driver->ReadAt(fd, head.data(), head.size(), 0).ok());

  ::close(fd);
  ::unlink(path.c_str());
  std::cout << "PASSED" << std::endl;
}

// A write op with a head and a tail writes three buffers to consecutive file
// bytes, wherever the 1 MiB request boundaries fall, and nothing around them.
void test_write_batch_parts(UMBPIoBackend backend) {
  const bool uring = backend == UMBPIoBackend::IoUring;
  std::cout << "test_write_batch_parts(" << (uring ? "io_uring" : "posix") << ")... ";
  auto driver = CreateStorageIoDriver(backend, 8);
  if (uring && !driver->Capabilities().native_async) {
    std::cout << "SKIPPED (io_uring unavailable)" << std::endl;
    return;
  }
  const std::string path = "/tmp/umbp_test_write_batch_parts";
  const size_t kib = 1 << 10, mib = 1 << 20;
  // {head, data, tail} sizes: all in one request; the tail ends a request; the
  // tail is a request of its own; data spans four requests; every part spans
  // requests; no head; no tail; neither; no data.
  struct Shape {
    size_t head, data, tail;
  };
  const std::vector<Shape> shapes = {{4 * kib, 648 * kib, 4 * kib},
                                     {4 * kib, mib - 8 * kib, 4 * kib},
                                     {4 * kib, mib - 4 * kib, 4 * kib},
                                     {4 * kib, 3 * mib + 100, 4 * kib},
                                     {mib + 4 * kib, mib, 2 * mib},
                                     {0, 8 * kib, 4 * kib},
                                     {4 * kib, 8 * kib, 0},
                                     {0, 8 * kib, 0},
                                     {4 * kib, 0, 4 * kib}};
  const size_t slot = 6 * mib;  // each op has its own stretch of the file
  const uint64_t lead = 4 * kib;
  std::vector<std::vector<char>> bufs;  // three per shape
  std::vector<IoWriteOp> ops;
  for (size_t i = 0; i < shapes.size(); ++i) {
    size_t at = 0;
    for (size_t len : {shapes[i].head, shapes[i].data, shapes[i].tail}) {
      std::vector<char> buf(len);
      for (size_t b = 0; b < len; ++b, ++at)
        buf[b] = static_cast<char>((at * 131) ^ (at >> 12) ^ ((at >> 20) * 37) ^ (i * 29 + 1));
      bufs.push_back(std::move(buf));
    }
  }
  for (size_t i = 0; i < shapes.size(); ++i) {
    IoWriteOp op{-1, bufs[3 * i + 1].data(), shapes[i].data, i * slot + lead};
    if (shapes[i].head > 0) op.head = bufs[3 * i].data();
    op.head_size = shapes[i].head;
    if (shapes[i].tail > 0) op.tail = bufs[3 * i + 2].data();
    op.tail_size = shapes[i].tail;
    ops.push_back(op);
  }

  auto run = [&](StorageIoDriver& io) {
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0);
    std::vector<char> file(shapes.size() * slot, 'G');
    assert(::pwrite(fd, file.data(), file.size(), 0) == static_cast<ssize_t>(file.size()));
    for (auto& op : ops) op.fd = fd;
    assert(io.WriteBatch(ops).ok());
    assert(::pread(fd, file.data(), file.size(), 0) == static_cast<ssize_t>(file.size()));
    for (size_t i = 0; i < shapes.size(); ++i) {
      const char* p = file.data() + i * slot;
      assert(std::all_of(p, p + lead, [](char c) { return c == 'G'; }));
      p += lead;
      for (size_t k = 0; k < 3; ++k) {
        const auto& buf = bufs[3 * i + k];
        assert(buf.empty() || std::memcmp(p, buf.data(), buf.size()) == 0);
        p += buf.size();
      }
      const char* end = file.data() + (i + 1) * slot;
      assert(std::all_of(p, end, [](char c) { return c == 'G'; }));
    }
    ::close(fd);
  };
  run(*driver);
  if (uring) {  // requests answered with EAGAIN are written again from every buffer
    auto retried = CreateIoUringStorageIoDriverForTest(8, 3);
    run(*retried);
  }

  // A write that fails ends its call, and the next call on the driver works.
  int fd = ::open(path.c_str(), O_RDWR);
  int read_only = ::open(path.c_str(), O_RDONLY);
  assert(fd >= 0 && read_only >= 0);
  IoWriteOp bad = ops[0], good = ops[0];
  bad.fd = read_only;
  good.fd = fd;
  assert(!driver->WriteBatch({bad, good}).ok());
  assert(driver->WriteBatch({good}).ok());
  ::close(read_only);
  ::close(fd);
  ::unlink(path.c_str());
  std::cout << "PASSED" << std::endl;
}

int main() {
  std::cout << "=== Segmented SSD Tier Tests ===" << std::endl;
  test_reserved_records();
  test_segmented_recovery();
  test_segmented_overwrite_generation();
  test_segmented_io_uring_backend();
  test_ssd_batch_read();
  test_ssd_batch_read_partial();
  test_ssd_batch_read_io_uring();
  test_io_uring_error_fails_only_its_call();
  test_io_uring_eagain_is_retried();
  test_read_batch_tail(UMBPIoBackend::Posix);
  test_read_batch_tail(UMBPIoBackend::IoUring);
  test_write_batch_parts(UMBPIoBackend::Posix);
  test_write_batch_parts(UMBPIoBackend::IoUring);
  std::cout << "All Segmented SSD Tier tests passed!" << std::endl;
  return 0;
}
