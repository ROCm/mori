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
//
// Covers the direct-I/O SSD path and the two knobs added alongside it
// (verify_crc, tier_io_threads).  The point of direct I/O here is measurement
// honesty: with buffered I/O the tier reads back out of the page cache at many
// times device bandwidth, so any drive-scaling or DRAM-vs-SSD number taken from
// it is meaningless.  These tests pin the correctness properties that make the
// unbuffered path usable, not its speed.

#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "umbp/common/aligned_buffer.h"
#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/local/tiers/ssd_tier.h"
#include "umbp/storage/io/storage_io_driver.h"
#include "umbp/storage/io/vectored_io.h"

namespace fs = std::filesystem;
using mori::umbp::AlignedBuffer;
using mori::umbp::IoCapabilities;
using mori::umbp::IoReadOp;
using mori::umbp::IoStatus;
using mori::umbp::IoStatusCode;
using mori::umbp::IoWriteOp;
using mori::umbp::IsDirectIoCompatible;
using mori::umbp::PreadvFull;
using mori::umbp::PwritevFull;
using mori::umbp::SSDTier;
using mori::umbp::StorageIoDriver;
using mori::umbp::UMBPIoBackend;
using mori::umbp::UMBPSsdConfig;
using mori::umbp::UMBPSsdLayoutMode;
using namespace mori::umbp::segment;

#define CHECK(cond)                                                                     \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::cerr << "FAILED: " #cond " at " << __FILE__ << ":" << __LINE__ << std::endl; \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

// The posix driver's preadv goes through here, so a test can count the reads,
// make them come back short, or make them fail with EINTR first.
static int g_preadv_calls = 0;
static size_t g_preadv_cap = SIZE_MAX;  // most bytes one call returns
static int g_preadv_eintr = 0;          // the next this many calls fail with EINTR

extern "C" ssize_t preadv(int fd, const struct iovec* iov, int count, off_t offset) {
  ++g_preadv_calls;
  if (g_preadv_eintr > 0) {
    --g_preadv_eintr;
    errno = EINTR;
    return -1;
  }
  std::vector<iovec> capped(iov, iov + count);
  size_t room = g_preadv_cap;
  for (auto& v : capped) {
    v.iov_len = std::min(v.iov_len, room);
    room -= v.iov_len;
  }
  return syscall(SYS_preadv, fd, capped.data(), count, offset, 0);
}

// The posix driver's pwritev goes through here, so a test can see what a write
// is made of, count the writes, make them come back short, or make them fail
// with EINTR first.
static int g_pwritev_calls = 0;
static size_t g_pwritev_cap = SIZE_MAX;     // most bytes one call writes
static int g_pwritev_eintr = 0;             // the next this many calls fail with EINTR
static std::vector<iovec> g_pwritev_first;  // the buffers of the first counted call

extern "C" ssize_t pwritev(int fd, const struct iovec* iov, int count, off_t offset) {
  if (g_pwritev_calls++ == 0) g_pwritev_first.assign(iov, iov + count);
  if (g_pwritev_eintr > 0) {
    --g_pwritev_eintr;
    errno = EINTR;
    return -1;
  }
  std::vector<iovec> capped(iov, iov + count);
  size_t room = g_pwritev_cap;
  for (auto& v : capped) {
    v.iov_len = std::min(v.iov_len, room);
    room -= v.iov_len;
  }
  return syscall(SYS_pwritev, fd, capped.data(), count, offset, 0);
}

namespace {

std::string MakeDir(const std::string& name) {
  const std::string dir = "/tmp/umbp_test_directio_" + name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

UMBPSsdConfig BaseConfig(const std::string& dir, bool direct_io, bool verify_crc,
                         int tier_io_threads = 4) {
  UMBPSsdConfig cfg;
  cfg.enabled = true;
  cfg.storage_dir = dir;
  cfg.capacity_bytes = 64ULL * 1024 * 1024;
  cfg.segment_size_bytes = 16ULL * 1024 * 1024;
  cfg.io.backend = UMBPIoBackend::Posix;  // no io_uring dependency in unit tests
  cfg.direct_io = direct_io;
  cfg.verify_crc = verify_crc;
  cfg.tier_io_threads = tier_io_threads;
  return cfg;
}

// A value whose size is an exact kRecordAlign multiple, like the KV pages this
// tier actually stores — the case that reads straight into the caller's buffer
// with no bounce.
std::vector<char> AlignedValue(char fill, size_t blocks = 2) {
  return std::vector<char>(static_cast<size_t>(kRecordAlign) * blocks, fill);
}

}  // namespace

// The v3 layout must put every record and every value on an alignment boundary,
// regardless of key length — that is the property O_DIRECT depends on, and it
// has to hold for the buffered path too so one directory works either way.
void test_layout_is_aligned() {
  std::cout << "test_layout_is_aligned... ";
  for (size_t key_len : {1u, 9u, 31u, 32u, 33u, 100u, 4063u, 4064u, 4065u, 9000u}) {
    for (size_t value : {1u, 512u, 4095u, 4096u, 4097u, 1u << 20}) {
      CHECK(PrefixBytes(key_len) % kRecordAlign == 0);
      CHECK(PrefixBytes(key_len) >= sizeof(RecordHeader) + key_len);
      CHECK(PaddedValueBytes(value) % kRecordAlign == 0);
      CHECK(PaddedValueBytes(value) >= value);
      CHECK(RecordBytes(key_len, value) % kRecordAlign == 0);
    }
  }
  std::cout << "OK\n";
}

void test_aligned_buffer() {
  std::cout << "test_aligned_buffer... ";
  AlignedBuffer buf(100);
  CHECK(reinterpret_cast<uintptr_t>(buf.data()) % kRecordAlign == 0);
  CHECK(buf.size() == 100);
  CHECK(buf.padded_size() == kRecordAlign);
  // Padding must be zeroed, so record padding never leaks heap bytes to disk.
  for (size_t i = buf.size(); i < buf.padded_size(); ++i) CHECK(buf.data()[i] == 0);

  CHECK(IsDirectIoCompatible(buf.data(), static_cast<size_t>(kRecordAlign)));
  CHECK(!IsDirectIoCompatible(buf.data(), 100));               // length unaligned
  CHECK(!IsDirectIoCompatible(buf.data() + 1, kRecordAlign));  // address unaligned

  AlignedBuffer moved(std::move(buf));
  CHECK(reinterpret_cast<uintptr_t>(moved.data()) % kRecordAlign == 0);
  std::cout << "OK\n";
}

// Round-trip through a tier, once buffered and once unbuffered.  Both must
// return byte-identical data and survive a reopen (which exercises the scanner's
// aligned prefix reads on an O_DIRECT fd).
void test_round_trip(bool direct_io) {
  std::cout << "test_round_trip(direct_io=" << direct_io << ")... ";
  const std::string dir = MakeDir(direct_io ? "rt_direct" : "rt_buffered");
  auto cfg = BaseConfig(dir, direct_io, /*verify_crc=*/true);

  const std::vector<std::string> keys = {"k/aligned", "k/odd", "k/big"};
  std::vector<std::vector<char>> values = {AlignedValue('A'), std::vector<char>(1234, 'B'),
                                           AlignedValue('C', 5)};

  {
    SSDTier tier(dir, cfg.capacity_bytes, cfg);
    if (direct_io && !tier.direct_io_active()) {
      std::cout << "SKIPPED (filesystem rejects O_DIRECT)\n";
      return;
    }
    std::vector<const void*> ptrs;
    std::vector<size_t> sizes;
    for (auto& v : values) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
    }
    CHECK(tier.WriteBatch(keys, ptrs, sizes));

    // Read back into an aligned destination (the no-bounce path) and into a
    // deliberately misaligned one (the bounce path); both must be exact.
    AlignedBuffer aligned_dst(values[0].size());
    CHECK(tier.ReadIntoPtr(keys[0], reinterpret_cast<uintptr_t>(aligned_dst.data()),
                           values[0].size()));
    CHECK(std::memcmp(aligned_dst.data(), values[0].data(), values[0].size()) == 0);

    std::vector<char> odd_dst(values[1].size());
    CHECK(tier.ReadIntoPtr(keys[1], reinterpret_cast<uintptr_t>(odd_dst.data()), values[1].size()));
    CHECK(std::memcmp(odd_dst.data(), values[1].data(), values[1].size()) == 0);

    // Batch read, mixing aligned and unaligned destinations in one call.
    AlignedBuffer b0(values[0].size());
    std::vector<char> b1(values[1].size());
    AlignedBuffer b2(values[2].size());
    std::vector<uintptr_t> dsts = {reinterpret_cast<uintptr_t>(b0.data()),
                                   reinterpret_cast<uintptr_t>(b1.data()),
                                   reinterpret_cast<uintptr_t>(b2.data())};
    auto ok =
        tier.ReadBatchIntoPtr(keys, dsts, {values[0].size(), values[1].size(), values[2].size()});
    CHECK(ok.size() == 3);
    for (bool r : ok) CHECK(r);
    CHECK(std::memcmp(b0.data(), values[0].data(), values[0].size()) == 0);
    CHECK(std::memcmp(b1.data(), values[1].data(), values[1].size()) == 0);
    CHECK(std::memcmp(b2.data(), values[2].data(), values[2].size()) == 0);

    CHECK(tier.Read(keys[1]) == values[1]);
  }

  // Reopen: the scanner has to rebuild the index from the padded records, over
  // an O_DIRECT fd when direct I/O is on.  A regression here shows up as a
  // silent empty tier, not an error, so assert every key came back.
  {
    SSDTier tier(dir, cfg.capacity_bytes, cfg);
    for (size_t i = 0; i < keys.size(); ++i) {
      CHECK(tier.Exists(keys[i]));
      CHECK(tier.Read(keys[i]) == values[i]);
    }
  }

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// Values whose length is not a block multiple, read into an aligned buffer: the
// whole blocks land straight in the buffer and only the last, partial block goes
// through a bounce.  Every byte must come back, nothing may be written past the
// value, and a corrupted byte in either part must still fail the CRC check.  A
// misaligned buffer (the full bounce) is checked alongside.  The io_uring
// backend runs the batched path; posix reads key by key.
void test_unaligned_length_reads(bool direct_io, UMBPIoBackend backend) {
  const bool uring = backend == UMBPIoBackend::IoUring;
  std::cout << "test_unaligned_length_reads(direct_io=" << direct_io
            << ", backend=" << (uring ? "io_uring" : "posix") << ")... ";
  const std::string dir = MakeDir(std::string(direct_io ? "odd_len_direct" : "odd_len_buffered") +
                                  (uring ? "_uring" : "_posix"));
  auto cfg = BaseConfig(dir, direct_io, /*verify_crc=*/true);
  cfg.io.backend = backend;
  SSDTier tier(dir, cfg.capacity_bytes, cfg);
  if (direct_io && !tier.direct_io_active()) {
    std::cout << "SKIPPED (filesystem rejects O_DIRECT)\n";
    return;
  }
  if (uring && !tier.native_async_io()) {
    std::cout << "SKIPPED (io_uring unavailable)\n";
    return;
  }

  const size_t B = static_cast<size_t>(kRecordAlign);
  // 1 and B-1: under one block, bounce whole.  64B: an exact block multiple, no
  // bounce, in the same batch.  667392: a GLM-5.2 indexer page.  1 MiB - 100:
  // the bounced block ends the io_uring driver's 1 MiB request; 3 MiB + 48: it
  // is a request of its own.
  const std::vector<size_t> lengths = {
      1,           B - 1,  B + 1,  2 * B + 16,       4 * B - 1,
      64 * B + 16, 64 * B, 667392, (1u << 20) - 100, (3u << 20) + 48};
  std::vector<std::string> keys;
  std::vector<std::vector<char>> values;
  for (size_t i = 0; i < lengths.size(); ++i) {
    keys.push_back("k/odd/" + std::to_string(i));
    std::vector<char> v(lengths[i]);
    // The block and MiB indexes are mixed in, so bytes read from the wrong block,
    // or a whole io_uring request off, differ.
    for (size_t b = 0; b < v.size(); ++b)
      v[b] = static_cast<char>((b * 131 + (b / B) * 89 + (b >> 20) * 37 + i * 7 + 1) & 0xff);
    values.push_back(std::move(v));
  }
  {
    std::vector<const void*> ptrs;
    for (auto& v : values) ptrs.push_back(v.data());
    CHECK(tier.WriteBatch(keys, ptrs, lengths));
  }

  constexpr char kGuard = static_cast<char>(0xEE);
  // An aligned destination with one guard block after the value; `shift` 1
  // makes it misaligned (and puts one guard byte before it).
  struct Dst {
    AlignedBuffer buf;
    size_t shift;
    size_t len;
    char* data() { return buf.data() + shift; }
  };
  auto make_dst = [&](size_t len, size_t shift) {
    Dst d{AlignedBuffer(len + shift + B), shift, len};
    std::memset(d.buf.data(), kGuard, d.buf.padded_size());
    return d;
  };
  auto dst_exact = [&](Dst& d, const std::vector<char>& want) {
    if (std::memcmp(d.data(), want.data(), want.size()) != 0) return false;
    for (size_t b = 0; b < d.shift; ++b)
      if (d.buf.data()[b] != kGuard) return false;
    for (size_t b = d.shift + d.len; b < d.buf.padded_size(); ++b)
      if (d.buf.data()[b] != kGuard) return false;
    return true;
  };

  for (size_t shift : {size_t{0}, size_t{1}}) {
    // One key at a time.
    for (size_t i = 0; i < keys.size(); ++i) {
      Dst d = make_dst(lengths[i], shift);
      CHECK(tier.ReadIntoPtr(keys[i], reinterpret_cast<uintptr_t>(d.data()), lengths[i]));
      CHECK(dst_exact(d, values[i]));
    }
    // All keys in one batch.
    std::vector<Dst> ds;
    std::vector<uintptr_t> ptrs;
    for (size_t i = 0; i < keys.size(); ++i) ds.push_back(make_dst(lengths[i], shift));
    for (auto& d : ds) ptrs.push_back(reinterpret_cast<uintptr_t>(d.data()));
    auto ok = tier.ReadBatchIntoPtr(keys, ptrs, lengths);
    for (size_t i = 0; i < keys.size(); ++i) {
      CHECK(ok[i]);
      CHECK(dst_exact(ds[i], values[i]));
    }
  }

  // One read per value, and the rest of a read that comes back short (inside the
  // whole blocks, or right before the bounced one) lands where it belongs.
  if (direct_io && !uring) {
    const size_t i = 7;
    const size_t blocks = lengths[i] / B;
    for (size_t cap : {SIZE_MAX, 100 * B, blocks * B}) {
      Dst d = make_dst(lengths[i], 0);
      g_preadv_calls = 0;
      g_preadv_cap = cap;
      const bool ok = tier.ReadIntoPtr(keys[i], reinterpret_cast<uintptr_t>(d.data()), lengths[i]);
      g_preadv_cap = SIZE_MAX;
      CHECK(ok);
      CHECK(g_preadv_calls == (cap == SIZE_MAX ? 1 : 2));
      CHECK(dst_exact(d, values[i]));
    }
  }

  // Corrupt one byte in the directly-read blocks of one key and one byte in the
  // bounced tail of another, through a second, buffered descriptor of the same
  // segment file (a direct read flushes those pages first).  Both must fail,
  // alone and in a batch with a good key; the good key must still be exact.
  auto corrupt = [&](const std::string& key, size_t at) {
    auto loc = tier.LocateRecord(key);
    CHECK(loc.has_value());
    const std::string path = "/proc/self/fd/" + std::to_string(loc->fd);
    const int fd = ::open(path.c_str(), O_RDWR);
    CHECK(fd >= 0);
    char byte = 0;
    CHECK(::pread(fd, &byte, 1, static_cast<off_t>(loc->value_offset + at)) == 1);
    byte = static_cast<char>(~byte);
    CHECK(::pwrite(fd, &byte, 1, static_cast<off_t>(loc->value_offset + at)) == 1);
    CHECK(::fsync(fd) == 0);
    ::close(fd);
  };
  const size_t in_head = 9;  // byte 5 is read straight into the buffer
  const size_t in_tail = 8;  // the last byte is in the bounced block
  corrupt(keys[in_head], 5);
  corrupt(keys[in_tail], lengths[in_tail] - 1);
  for (size_t bad : {in_head, in_tail}) {
    Dst d = make_dst(lengths[bad], 0);
    CHECK(!tier.ReadIntoPtr(keys[bad], reinterpret_cast<uintptr_t>(d.data()), lengths[bad]));
  }
  {
    const size_t good = 2;
    std::vector<std::string> ks = {keys[in_head], keys[good], keys[in_tail]};
    std::vector<size_t> ls = {lengths[in_head], lengths[good], lengths[in_tail]};
    std::vector<Dst> ds;
    std::vector<uintptr_t> ptrs;
    for (size_t l : ls) ds.push_back(make_dst(l, 0));
    for (auto& d : ds) ptrs.push_back(reinterpret_cast<uintptr_t>(d.data()));
    auto ok = tier.ReadBatchIntoPtr(ks, ptrs, ls);
    CHECK(!ok[0]);
    CHECK(ok[1]);
    CHECK(dst_exact(ds[1], values[good]));
    CHECK(!ok[2]);
  }

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// Values written from an aligned buffer: the whole blocks go to the device
// straight from the buffer, and only the prefix and the last, partial block are
// assembled in a buffer of the record's own.  What reaches the disk must be what
// a full copy writes: the header and key, every value byte, zeroed padding, and
// a CRC that verifies.  A misaligned buffer (the full copy) is checked
// alongside, one key at a time and batched.
void test_writes_from_caller_buffer(bool direct_io, UMBPIoBackend backend,
                                    UMBPSsdLayoutMode layout = UMBPSsdLayoutMode::SegmentedLog) {
  const bool uring = backend == UMBPIoBackend::IoUring;
  const bool per_key = layout == UMBPSsdLayoutMode::OffsetAllocator;
  std::cout << "test_writes_from_caller_buffer(direct_io=" << direct_io
            << ", backend=" << (uring ? "io_uring" : "posix")
            << (per_key ? ", offset_allocator" : "") << ")... ";
  const std::string dir = MakeDir(std::string(direct_io ? "wr_direct" : "wr_buffered") +
                                  (uring ? "_uring" : "_posix") + (per_key ? "_offset" : ""));
  auto cfg = BaseConfig(dir, direct_io, /*verify_crc=*/true);
  cfg.capacity_bytes = 256ULL * 1024 * 1024;
  cfg.io.backend = backend;
  cfg.layout_mode = layout;

  const size_t B = static_cast<size_t>(kRecordAlign);
  // 1 and B-1: under one block, copied whole.  B and 64B: exact block multiples,
  // nothing copied.  667392: a GLM-5.2 indexer page.  With the one-block prefix,
  // 254B+100 puts the copied block at the end of the io_uring driver's first
  // 1 MiB request and 255B+100 makes it a request of its own; 3 MiB + 48 spans
  // four requests.
  const std::vector<size_t> lengths = {
      1,           B - 1,          B,      B + 1,         2 * B + 16,
      4 * B - 1,   64 * B,         667392, 254 * B + 100, 255 * B + 100,
      64 * B + 16, (3u << 20) + 48};
  auto pattern = [&](size_t i, size_t b) {
    // The block and the MiB are mixed in, so bytes written from the wrong block
    // or the wrong 1 MiB request differ.
    return static_cast<char>((b * 131 + (b / B) * 89 + (b >> 20) * 53 + i * 7 + 1) & 0xff);
  };
  // An aligned source; `shift` 1 makes it misaligned.
  struct Src {
    AlignedBuffer buf;
    size_t shift;
    const char* data() const { return buf.data() + shift; }
  };
  auto make_src = [&](size_t i, size_t shift) {
    Src s{AlignedBuffer(lengths[i] + shift), shift};
    for (size_t b = 0; b < lengths[i]; ++b) s.buf.data()[shift + b] = pattern(i, b);
    return s;
  };
  auto src_intact = [&](const Src& s, size_t i) {
    for (size_t b = 0; b < lengths[i]; ++b)
      if (s.data()[b] != pattern(i, b)) return false;
    return true;
  };

  // Heap blocks of the sizes a record buffer takes, left dirty: padding that is
  // not zeroed would carry these bytes to the disk.
  {
    std::vector<AlignedBuffer> dirty;
    for (int round = 0; round < 4; ++round)
      for (size_t len : {B, 2 * B, 3 * B, 4 * B, 5 * B}) dirty.emplace_back(len);
    for (auto& d : dirty) std::memset(d.data(), 0xEE, d.padded_size());
  }

  std::vector<std::string> all_keys;
  std::vector<size_t> all_index;  // into lengths
  {
    SSDTier tier(dir, cfg.capacity_bytes, cfg);
    if (direct_io && !tier.direct_io_active()) {
      std::cout << "SKIPPED (filesystem rejects O_DIRECT)\n";
      fs::remove_all(dir);
      return;
    }
    if (uring && !tier.native_async_io()) {
      std::cout << "SKIPPED (io_uring unavailable)\n";
      fs::remove_all(dir);
      return;
    }

    // The record of `key` as it is on disk, read through a second, buffered
    // descriptor of the same segment file.
    auto on_disk_exact = [&](const std::string& key, size_t i) {
      auto loc = tier.LocateRecord(key);
      if (!loc.has_value() || loc->value_size != lengths[i]) return false;
      const size_t prefix = static_cast<size_t>(PrefixBytes(key.size()));
      std::vector<char> raw(prefix + static_cast<size_t>(loc->readable_size));
      const std::string path = "/proc/self/fd/" + std::to_string(loc->fd);
      const int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) return false;
      const ssize_t n =
          ::pread(fd, raw.data(), raw.size(), static_cast<off_t>(loc->value_offset - prefix));
      ::close(fd);
      if (n != static_cast<ssize_t>(raw.size())) return false;
      RecordHeader hdr;
      std::memcpy(&hdr, raw.data(), sizeof(hdr));
      if (hdr.magic != kRecordMagic || hdr.key_len != key.size() || hdr.value_size != lengths[i])
        return false;
      if (std::memcmp(raw.data() + sizeof(hdr), key.data(), key.size()) != 0) return false;
      for (size_t b = sizeof(hdr) + key.size(); b < prefix; ++b)
        if (raw[b] != 0) return false;
      for (size_t b = 0; b < lengths[i]; ++b)
        if (raw[prefix + b] != pattern(i, b)) return false;
      for (size_t b = prefix + lengths[i]; b < raw.size(); ++b)
        if (raw[b] != 0) return false;
      return true;
    };
    auto reads_back = [&](const std::string& key, size_t i) {
      AlignedBuffer dst(lengths[i]);
      std::memset(dst.data(), 0, dst.padded_size());
      if (!tier.ReadIntoPtr(key, reinterpret_cast<uintptr_t>(dst.data()), lengths[i])) return false;
      for (size_t b = 0; b < lengths[i]; ++b)
        if (dst.data()[b] != pattern(i, b)) return false;
      return true;
    };

    for (size_t shift : {size_t{0}, size_t{1}}) {
      for (bool batch : {false, true}) {
        std::vector<std::string> keys;
        std::vector<Src> srcs;
        std::vector<const void*> ptrs;
        for (size_t i = 0; i < lengths.size(); ++i) {
          keys.push_back("k/w/" + std::to_string(shift) + (batch ? "/b/" : "/s/") +
                         std::to_string(i));
          srcs.push_back(make_src(i, shift));
        }
        for (auto& s : srcs) ptrs.push_back(s.data());
        if (batch) {
          CHECK(tier.WriteBatch(keys, ptrs, lengths));
        } else {
          for (size_t i = 0; i < keys.size(); ++i) CHECK(tier.Write(keys[i], ptrs[i], lengths[i]));
        }
        for (size_t i = 0; i < keys.size(); ++i) {
          CHECK(src_intact(srcs[i], i));
          CHECK(on_disk_exact(keys[i], i));
          CHECK(reads_back(keys[i], i));
          all_keys.push_back(keys[i]);
          all_index.push_back(i);
        }
      }
    }

    // A key longer than one block makes the prefix two blocks; the value must
    // still start right after it.
    {
      const size_t i = 10;
      const std::string key = "k/long/" + std::string(5000, 'x');
      CHECK(PrefixBytes(key.size()) == 2 * B);
      Src s = make_src(i, 0);
      g_pwritev_calls = 0;
      g_pwritev_cap = B;  // posix: the first write ends inside the prefix
      const bool ok = tier.Write(key, s.data(), lengths[i]);
      g_pwritev_cap = SIZE_MAX;
      CHECK(ok);
      if (!uring) {
        CHECK(g_pwritev_calls > 2);
        CHECK(g_pwritev_first[0].iov_len == 2 * B);
        CHECK(g_pwritev_first[1].iov_base == s.data());
      }
      CHECK(on_disk_exact(key, i));
      CHECK(reads_back(key, i));
      all_keys.push_back(key);
      all_index.push_back(i);
    }

    // On posix a record is one write, and the whole blocks in it are the
    // caller's own memory.  The rest of a write that comes back short (inside
    // the caller's blocks, or right before the copied block) still lands where
    // it belongs.
    if (!uring) {
      const size_t i = 7;
      const size_t blocks = lengths[i] / B;
      int n = 0;
      for (size_t cap : {SIZE_MAX, 100 * B, (1 + blocks) * B}) {
        const std::string key = "k/one/" + std::to_string(n++);
        const size_t prefix = static_cast<size_t>(PrefixBytes(key.size()));
        CHECK(prefix == B);
        Src s = make_src(i, 0);
        g_pwritev_calls = 0;
        g_pwritev_cap = cap;
        const bool ok = tier.Write(key, s.data(), lengths[i]);
        g_pwritev_cap = SIZE_MAX;
        CHECK(ok);
        CHECK(g_pwritev_calls == (cap == SIZE_MAX ? 1 : 2));
        CHECK(g_pwritev_first.size() == 3);
        CHECK(g_pwritev_first[0].iov_len == prefix);
        CHECK(g_pwritev_first[1].iov_base == s.data());
        CHECK(g_pwritev_first[1].iov_len == blocks * B);
        CHECK(g_pwritev_first[2].iov_len == B);
        CHECK(on_disk_exact(key, i));
        CHECK(reads_back(key, i));
        all_keys.push_back(key);
        all_index.push_back(i);
      }
      // A block multiple has no copied block.  A value under one block, and a
      // value in a buffer that is off a block boundary by one byte or by 512,
      // are one plain write of the record's buffer.
      struct Shape {
        size_t index, shift;
        int writes;
      };
      for (const Shape& shape :
           {Shape{6, 0, 1}, Shape{2, 0, 1}, Shape{1, 0, 0}, Shape{7, 1, 0}, Shape{7, 512, 0}}) {
        const std::string key = "k/one/" + std::to_string(n++);
        Src s = make_src(shape.index, shape.shift);
        g_pwritev_calls = 0;
        CHECK(tier.Write(key, s.data(), lengths[shape.index]));
        CHECK(g_pwritev_calls == shape.writes);
        if (shape.writes == 1) {
          CHECK(g_pwritev_first[1].iov_base == s.data());
          CHECK(g_pwritev_first[1].iov_len == lengths[shape.index]);
          CHECK(g_pwritev_first[2].iov_len == 0);
        }
        CHECK(on_disk_exact(key, shape.index));
        all_keys.push_back(key);
        all_index.push_back(shape.index);
      }
    }
  }

  // A reopen parses every record from the disk and must find them all.  (The
  // offset_allocator layout starts empty instead.)
  if (!per_key) {
    SSDTier tier(dir, cfg.capacity_bytes, cfg);
    for (size_t k = 0; k < all_keys.size(); ++k) {
      const size_t i = all_index[k];
      AlignedBuffer dst(lengths[i]);
      CHECK(tier.ReadIntoPtr(all_keys[k], reinterpret_cast<uintptr_t>(dst.data()), lengths[i]));
      for (size_t b = 0; b < lengths[i]; ++b) CHECK(dst.data()[b] == pattern(i, b));
    }
  }

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// A read that loses only its bounced last block must fail, even with checksums
// off, and must not fail its neighbours in a batch.  The segment file is cut
// right after the bad value's whole blocks, so the read comes back short by
// exactly the bounced block.
void test_unaligned_read_fails_on_short_tail(UMBPIoBackend backend) {
  const bool uring = backend == UMBPIoBackend::IoUring;
  std::cout << "test_unaligned_read_fails_on_short_tail(backend=" << (uring ? "io_uring" : "posix")
            << ")... ";
  const std::string dir = MakeDir(uring ? "short_tail_uring" : "short_tail_posix");
  auto cfg = BaseConfig(dir, /*direct_io=*/true, /*verify_crc=*/false);
  cfg.io.backend = backend;
  SSDTier tier(dir, cfg.capacity_bytes, cfg);
  if (!tier.direct_io_active()) {
    std::cout << "SKIPPED (filesystem rejects O_DIRECT)\n";
    return;
  }
  if (uring && !tier.native_async_io()) {
    std::cout << "SKIPPED (io_uring unavailable)\n";
    return;
  }
  const size_t B = static_cast<size_t>(kRecordAlign);
  const std::vector<char> good(64 * B + 100, 'g');  // written first: before the cut
  const std::vector<char> bad(64 * B + 100, 'b');   // 64 whole blocks + a tail
  CHECK(tier.Write("k/good", good.data(), good.size()));
  CHECK(tier.Write("k/bad", bad.data(), bad.size()));
  auto loc_good = tier.LocateRecord("k/good");
  auto loc_bad = tier.LocateRecord("k/bad");
  CHECK(loc_good.has_value() && loc_bad.has_value());
  CHECK(loc_good->fd == loc_bad->fd);  // one segment, the good value before the bad
  CHECK(loc_good->value_offset + loc_good->readable_size <= loc_bad->value_offset);
  {
    const std::string path = "/proc/self/fd/" + std::to_string(loc_bad->fd);
    const int fd = ::open(path.c_str(), O_RDWR);
    CHECK(fd >= 0);
    CHECK(::ftruncate(fd, static_cast<off_t>(loc_bad->value_offset + 64 * B)) == 0);
    ::close(fd);
  }

  // The whole blocks are read straight into the buffer, so they are there even
  // though the read fails; a full bounce would have left the buffer alone.
  // (posix only: io_uring fails the request without saying what landed.)
  AlignedBuffer d0(bad.size()), d1(good.size()), d2(bad.size());
  auto whole_blocks_landed = [&] {
    return uring || std::memcmp(d0.data(), bad.data(), 64 * B) == 0;
  };
  std::memset(d0.data(), 0, d0.size());
  CHECK(!tier.ReadIntoPtr("k/bad", reinterpret_cast<uintptr_t>(d0.data()), bad.size()));
  CHECK(whole_blocks_landed());
  std::memset(d0.data(), 0, d0.size());
  auto one =
      tier.ReadBatchIntoPtr({"k/bad"}, {reinterpret_cast<uintptr_t>(d0.data())}, {bad.size()});
  CHECK(one.size() == 1 && !one[0]);
  CHECK(whole_blocks_landed());
  auto two = tier.ReadBatchIntoPtr(
      {"k/good", "k/bad"},
      {reinterpret_cast<uintptr_t>(d1.data()), reinterpret_cast<uintptr_t>(d2.data())},
      {good.size(), bad.size()});
  CHECK(two.size() == 2 && two[0] && !two[1]);
  CHECK(std::memcmp(d1.data(), good.data(), good.size()) == 0);

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// A driver that brings only WriteAt gets WriteBatch from the base class.  That
// must write a head and a tail through WriteAt too (no syscall of its own), in
// file order, and stop at the first write that fails.
void test_default_write_batch_writes_parts() {
  std::cout << "test_default_write_batch_writes_parts... ";
  struct WriteAtOnly final : StorageIoDriver {
    int calls = 0;
    int fail_call = -1;  // this WriteAt call (from 0) fails
    IoStatus WriteAt(int fd, const void* data, size_t size, uint64_t offset) override {
      if (calls++ == fail_call) return IoStatus::IoError("injected", EIO);
      const ssize_t n = ::pwrite(fd, data, size, static_cast<off_t>(offset));
      return n == static_cast<ssize_t>(size) ? IoStatus::Ok() : IoStatus::IoError("pwrite", EIO);
    }
    IoStatus ReadAt(int, void*, size_t, uint64_t) override { return IoStatus::Ok(); }
    IoStatus Sync(int) override { return IoStatus::Ok(); }
    IoCapabilities Capabilities() const override { return {}; }
  };

  const std::string dir = MakeDir("default_write_batch");
  const std::string path = dir + "/file";
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  CHECK(fd >= 0);

  std::vector<char> head(4096, 'h'), data(8192, 'd'), tail(4096, 't'), plain(100, 'p');
  IoWriteOp parts{fd, data.data(), data.size(), 4096};
  parts.head = head.data();
  parts.head_size = head.size();
  parts.tail = tail.data();
  parts.tail_size = tail.size();
  IoWriteOp no_tail{fd, data.data(), data.size(), 32768};
  no_tail.head = head.data();
  no_tail.head_size = head.size();
  const std::vector<IoWriteOp> ops = {parts, {fd, plain.data(), plain.size(), 50}, no_tail};

  WriteAtOnly driver;
  g_pwritev_calls = 0;
  CHECK(driver.WriteBatch(ops).ok());
  CHECK(driver.calls == 6);
  CHECK(g_pwritev_calls == 0);
  std::vector<char> file(32768 + 4096 + 8192);
  CHECK(::pread(fd, file.data(), file.size(), 0) == static_cast<ssize_t>(file.size()));
  auto all = [&](size_t from, size_t count, char c) {
    return std::all_of(file.begin() + from, file.begin() + from + count,
                       [c](char got) { return got == c; });
  };
  CHECK(all(50, 100, 'p'));
  CHECK(all(4096, 4096, 'h') && all(8192, 8192, 'd') && all(16384, 4096, 't'));
  CHECK(all(20480, 12288, 0));  // nothing written between the ops
  CHECK(all(32768, 4096, 'h') && all(36864, 8192, 'd'));

  for (int fail : {0, 1, 2}) {
    WriteAtOnly failing;
    failing.fail_call = fail;
    CHECK(!failing.WriteBatch(ops).ok());
    CHECK(failing.calls == fail + 1);
  }
  ::close(fd);
  fs::remove_all(dir);
  std::cout << "OK\n";
}

// LocateRecord must hand back an fd and offset that, pread'd directly, yield the
// stored value — the contract GdsEngine relies on to hipFileRead a segment range
// straight into GPU memory.
void test_locate_record() {
  std::cout << "test_locate_record... ";
  const std::string dir = MakeDir("locate");
  auto cfg = BaseConfig(dir, /*direct_io=*/false, /*verify_crc=*/true);
  SSDTier tier(dir, cfg.capacity_bytes, cfg);

  const std::string key = "k/locate";
  const auto value = AlignedValue('L', 3);
  CHECK(tier.Write(key, value.data(), value.size()));

  auto loc = tier.LocateRecord(key);
  CHECK(loc.has_value());
  CHECK(loc->fd >= 0);
  CHECK(loc->value_size == value.size());
  CHECK(loc->readable_size == PaddedValueBytes(value.size()));
  CHECK(loc->value_offset % kRecordAlign == 0);
  CHECK(loc->direct_io == tier.direct_io_active());

  std::vector<char> got(loc->value_size, 0);
  const ssize_t n = ::pread(loc->fd, got.data(), got.size(), static_cast<off_t>(loc->value_offset));
  CHECK(n == static_cast<ssize_t>(got.size()));
  CHECK(std::memcmp(got.data(), value.data(), value.size()) == 0);

  CHECK(!tier.LocateRecord("k/missing").has_value());

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// verify_crc=0 must round-trip, and — the part that is easy to get wrong — a
// store written with checksums off must stay readable by a tier with checksums
// on.  Without the kFlagNoCrc marker every such key would read back as corrupt.
void test_crc_disabled_round_trip() {
  std::cout << "test_crc_disabled_round_trip... ";
  const std::string dir = MakeDir("crc_off");
  const std::string key = "k/nocrc";
  const auto value = AlignedValue('Z');

  {
    auto cfg = BaseConfig(dir, /*direct_io=*/false, /*verify_crc=*/false);
    SSDTier tier(dir, cfg.capacity_bytes, cfg);
    CHECK(tier.Write(key, value.data(), value.size()));
    CHECK(tier.Read(key) == value);
  }

  // Same directory, checksums back on.
  {
    auto cfg = BaseConfig(dir, /*direct_io=*/false, /*verify_crc=*/true);
    SSDTier tier(dir, cfg.capacity_bytes, cfg);
    CHECK(tier.Exists(key));
    CHECK(tier.Read(key) == value);

    // A record written *with* a checksum is still verified by this tier.
    const std::string key2 = "k/withcrc";
    const auto value2 = AlignedValue('Y');
    CHECK(tier.Write(key2, value2.data(), value2.size()));
    CHECK(tier.Read(key2) == value2);
  }

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// tier_io_threads only changes how the CPU phases are scheduled; results must be
// identical at any thread count.  1 vs 8 also exercises the ParallelFor
// boundary between the inline loop and the worker path.
void test_tier_threads_are_result_invariant() {
  std::cout << "test_tier_threads_are_result_invariant... ";
  std::vector<std::string> keys;
  std::vector<std::vector<char>> values;
  for (int i = 0; i < 17; ++i) {  // deliberately not a multiple of any thread count
    keys.push_back("k/" + std::to_string(i));
    values.push_back(AlignedValue(static_cast<char>('a' + i % 26)));
  }

  for (int threads : {1, 2, 8}) {
    const std::string dir = MakeDir("threads_" + std::to_string(threads));
    auto cfg = BaseConfig(dir, /*direct_io=*/false, /*verify_crc=*/true, threads);
    SSDTier tier(dir, cfg.capacity_bytes, cfg);

    std::vector<const void*> ptrs;
    std::vector<size_t> sizes;
    for (auto& v : values) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
    }
    CHECK(tier.WriteBatch(keys, ptrs, sizes));

    std::vector<AlignedBuffer> dst_bufs(keys.size());
    std::vector<uintptr_t> dsts;
    for (size_t i = 0; i < keys.size(); ++i) {
      dst_bufs[i].Resize(values[i].size());
      dsts.push_back(reinterpret_cast<uintptr_t>(dst_bufs[i].data()));
    }
    auto ok = tier.ReadBatchIntoPtr(keys, dsts, sizes);
    for (size_t i = 0; i < keys.size(); ++i) {
      CHECK(ok[i]);
      CHECK(std::memcmp(dst_bufs[i].data(), values[i].data(), values[i].size()) == 0);
    }
    fs::remove_all(dir);
  }
  std::cout << "OK\n";
}

// Capacity is charged in padded on-disk bytes, so a store of small values cannot
// admit more than the drive can hold.  Before v3 this was accounted in raw value
// bytes, which for a 512 B value under-counted the footprint by 16x.
void test_capacity_charges_padded_bytes() {
  std::cout << "test_capacity_charges_padded_bytes... ";
  const std::string dir = MakeDir("capacity");
  const std::string key_a = "a";
  const size_t value_size = 512;
  const size_t per_record = static_cast<size_t>(RecordBytes(key_a.size(), value_size));
  CHECK(per_record == 2 * kRecordAlign);  // 4 KiB prefix + 4 KiB padded value

  auto cfg = BaseConfig(dir, /*direct_io=*/false, /*verify_crc=*/true);
  cfg.capacity_bytes = 2 * per_record;
  SSDTier tier(dir, cfg.capacity_bytes, cfg);

  const std::vector<char> value(value_size, 'q');
  CHECK(tier.Write("a", value.data(), value.size()));
  CHECK(tier.Write("b", value.data(), value.size()));
  // Third write must be refused: the tier is full in on-disk terms even though
  // only 1536 raw value bytes have been stored.
  CHECK(!tier.Write("c", value.data(), value.size()));
  CHECK(tier.Capacity().first == 2 * per_record);

  fs::remove_all(dir);
  std::cout << "OK\n";
}

// A driver that brings only ReadAt gets ReadBatch from the base class.  That
// must fill a tail through ReadAt too (no syscall of its own), and stop at the
// first read that fails.
void test_default_read_batch_reads_tail() {
  std::cout << "test_default_read_batch_reads_tail... ";
  struct ReadAtOnly final : StorageIoDriver {
    int calls = 0;
    int fail_call = -1;  // this ReadAt call (from 0) fails
    IoStatus WriteAt(int, const void*, size_t, uint64_t) override { return IoStatus::Ok(); }
    IoStatus ReadAt(int fd, void* data, size_t size, uint64_t offset) override {
      if (calls++ == fail_call) return IoStatus::IoError("injected", EIO);
      const ssize_t n = ::pread(fd, data, size, static_cast<off_t>(offset));
      return n == static_cast<ssize_t>(size) ? IoStatus::Ok() : IoStatus::IoError("pread", EIO);
    }
    IoStatus Sync(int) override { return IoStatus::Ok(); }
    IoCapabilities Capabilities() const override { return {}; }
  };

  const std::string dir = MakeDir("default_read_batch");
  const std::string path = dir + "/file";
  std::vector<char> file(3 * 4096);
  for (size_t i = 0; i < file.size(); ++i) file[i] = static_cast<char>(i * 7 + i / 4096 * 101 + 3);
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  CHECK(fd >= 0);
  CHECK(::pwrite(fd, file.data(), file.size(), 0) == static_cast<ssize_t>(file.size()));

  std::vector<char> head(4096), tail(4096), plain(100);
  const std::vector<IoReadOp> ops = {{fd, head.data(), head.size(), 4096, tail.data(), tail.size()},
                                     {fd, plain.data(), plain.size(), 50}};
  ReadAtOnly driver;
  g_preadv_calls = 0;
  CHECK(driver.ReadBatch(ops).ok());
  CHECK(driver.calls == 3);
  CHECK(g_preadv_calls == 0);
  CHECK(std::equal(head.begin(), head.end(), file.begin() + 4096));
  CHECK(std::equal(tail.begin(), tail.end(), file.begin() + 8192));
  CHECK(std::equal(plain.begin(), plain.end(), file.begin() + 50));

  for (int fail : {0, 1}) {
    ReadAtOnly failing;
    failing.fail_call = fail;
    CHECK(!failing.ReadBatch(ops).ok());
    CHECK(failing.calls == fail + 1);
  }
  ::close(fd);
  fs::remove_all(dir);
  std::cout << "OK\n";
}

// PreadvFull and PwritevFull move every byte through more than IOV_MAX entries,
// some empty, across EINTR and short returns, and report EOF and OS errors.
void test_vectored_full() {
  std::cout << "test_vectored_full... ";
  const std::string dir = MakeDir("vectored_full");
  const int fd = ::open((dir + "/file").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  CHECK(fd >= 0);
  // IOV_MAX + 476 pieces of 0 to 12 bytes, one buffer each.
  const size_t pieces = IOV_MAX + 476;
  std::vector<std::vector<char>> out(pieces), in(pieces);
  size_t total = 0;
  for (size_t k = 0; k < pieces; ++k) {
    out[k].resize(k % 13);
    in[k].assign(k % 13, 0);
    for (size_t j = 0; j < out[k].size(); ++j) out[k][j] = static_cast<char>(k * 31 + j * 7 + 1);
    total += out[k].size();
  }
  std::vector<iovec> w, r;
  for (size_t k = 0; k < pieces; ++k) {
    w.push_back({out[k].data(), out[k].size()});
    r.push_back({in[k].data(), in[k].size()});
  }
  g_pwritev_calls = 0;
  g_pwritev_cap = 1000;
  g_pwritev_eintr = 2;
  const IoStatus written = PwritevFull(fd, w.data(), w.size(), 100);
  g_pwritev_cap = SIZE_MAX;
  CHECK(written.ok());
  CHECK(g_pwritev_eintr == 0);
  CHECK(g_pwritev_calls == 2 + static_cast<int>((total + 999) / 1000));

  g_preadv_calls = 0;
  g_preadv_cap = 1000;
  g_preadv_eintr = 2;
  const IoStatus read = PreadvFull(fd, r.data(), r.size(), 100);
  g_preadv_cap = SIZE_MAX;
  CHECK(read.ok());
  CHECK(g_preadv_eintr == 0);
  CHECK(g_preadv_calls == 2 + static_cast<int>((total + 999) / 1000));
  for (size_t k = 0; k < pieces; ++k) CHECK(in[k] == out[k]);

  // Uncapped, the read is cut once at IOV_MAX entries.
  for (size_t k = 0; k < pieces; ++k) {
    std::fill(in[k].begin(), in[k].end(), 0);
    r[k] = {in[k].data(), in[k].size()};
  }
  g_preadv_calls = 0;
  CHECK(PreadvFull(fd, r.data(), r.size(), 100).ok());
  CHECK(g_preadv_calls == 2);
  for (size_t k = 0; k < pieces; ++k) CHECK(in[k] == out[k]);

  // Empty entries only: nothing to move, no call.
  std::vector<iovec> empty = {{in[0].data(), 0}, {in[13].data(), 0}};
  g_preadv_calls = 0;
  CHECK(PreadvFull(fd, empty.data(), empty.size(), 0).ok());
  CHECK(g_preadv_calls == 0);

  // Past the end of the file: what is there, then EOF.
  std::vector<char> big(64);
  iovec past = {big.data(), big.size()};
  const IoStatus eof = PreadvFull(fd, &past, 1, 100 + total - 10);
  CHECK(eof.code() == IoStatusCode::ShortRead);
  CHECK(past.iov_len == big.size() - 10);

  iovec bad = {big.data(), big.size()};
  const IoStatus err = PreadvFull(-1, &bad, 1, 0);
  CHECK(err.code() == IoStatusCode::IoError);
  CHECK(err.os_errno() == EBADF);
  ::close(fd);
  fs::remove_all(dir);
  std::cout << "OK\n";
}

int main() {
  test_layout_is_aligned();
  test_aligned_buffer();
  test_round_trip(/*direct_io=*/false);
  test_round_trip(/*direct_io=*/true);
  test_unaligned_length_reads(/*direct_io=*/false, UMBPIoBackend::Posix);
  test_unaligned_length_reads(/*direct_io=*/true, UMBPIoBackend::Posix);
  test_unaligned_length_reads(/*direct_io=*/true, UMBPIoBackend::IoUring);
  test_unaligned_read_fails_on_short_tail(UMBPIoBackend::Posix);
  test_unaligned_read_fails_on_short_tail(UMBPIoBackend::IoUring);
  test_default_read_batch_reads_tail();
  test_vectored_full();
  test_writes_from_caller_buffer(/*direct_io=*/false, UMBPIoBackend::Posix);
  test_writes_from_caller_buffer(/*direct_io=*/true, UMBPIoBackend::Posix);
  test_writes_from_caller_buffer(/*direct_io=*/false, UMBPIoBackend::IoUring);
  test_writes_from_caller_buffer(/*direct_io=*/true, UMBPIoBackend::IoUring);
  test_writes_from_caller_buffer(/*direct_io=*/true, UMBPIoBackend::Posix,
                                 UMBPSsdLayoutMode::OffsetAllocator);
  test_writes_from_caller_buffer(/*direct_io=*/true, UMBPIoBackend::IoUring,
                                 UMBPSsdLayoutMode::OffsetAllocator);
  test_default_write_batch_writes_parts();
  test_locate_record();
  test_crc_disabled_round_trip();
  test_tier_threads_are_result_invariant();
  test_capacity_charges_padded_bytes();
  std::cout << "All direct-IO SSD tests passed\n";
  return 0;
}
