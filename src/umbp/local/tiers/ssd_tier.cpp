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
#include "umbp/local/tiers/ssd_tier.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/aligned_buffer.h"
#include "umbp/common/device_copy.h"
#include "umbp/common/parallel_for.h"
#include "umbp/common/range_utils.h"
#include "umbp/common/ssd_perf.h"
#include "umbp/local/tiers/segment/segment_format.h"

namespace fs = std::filesystem;

namespace mori::umbp {

namespace {

// Disk comes back a whole segment at a time, so a segment must be a small
// slice of the tier: one as large as the tier could never be emptied by
// evicting part of it.  Eight keeps a pass between the default watermarks
// (0.9 -> 0.7) to a couple of segments' worth of keys.
constexpr uint64_t kMinSegmentsPerTier = 8;

// The scanner reads only segment_<id>.log files, so the lock file needs no
// special case anywhere else.
constexpr char kDirLockFile[] = "umbp_ssd.lock";
// How long a new tier waits for a previous process that still closes the
// directory, for example a restart right after a SIGTERM.  Tests shorten it.
std::atomic<int64_t> dir_lock_wait_ms{10000};
// Tests only: runs in ~DirLock right after the registry lock is released.
std::atomic<void (*)()> dir_lock_release_hook{nullptr};
// Tests only: replaces flock() in LockDir.
std::atomic<int (*)(int, int)> dir_lock_flock{&::flock};

// The lock fds of the live tiers.  A flock belongs to the open file, and a
// child that fork() makes shares that file.  The child closes these fds, so
// that a child that outlives its parent does not keep a directory locked.
struct LockFds {
  std::mutex mu;
  std::unordered_set<int*> fds;  // guarded by mu
};

LockFds& Locks() {
  // Never deleted: a tier can close after the static destructors ran.
  static LockFds* locks = new LockFds;
  return *locks;
}

// The library registers the fork handlers when it loads, before the first tier.
// A fork() skips a handler that another thread registers while the fork runs
// (glibc 2.36 and later).  A registration at the first tier can thus miss a
// fork, and the child of that fork keeps the lock.  The value is 0 or an error
// number.
//
// Two narrow cases stay open.  A thread loads the library with dlopen() while
// another thread forks, and the library makes its first tier before that fork
// ends.  Or a static initializer in another file makes a tier before this
// initializer runs (UMBP has no such object).  In both cases the child of the
// fork keeps the lock.  Linux has no close-on-fork flag, so only a fork handler
// can close the lock file in the child.
const int fork_handlers_error =
    pthread_atfork([] { Locks().mu.lock(); }, [] { Locks().mu.unlock(); },
                   [] {
                     for (int* fd : Locks().fds) {
                       if (*fd >= 0) close(*fd);
                       *fd = -1;
                     }
                     Locks().mu.unlock();
                   });

template <typename Fn>
class ScopeExit {
 public:
  explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
  ~ScopeExit() { fn_(); }
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;

 private:
  Fn fn_;
};

}  // namespace

SSDTier::SSDTier(const std::string& dir, size_t capacity, const UMBPSsdConfig& ssd_config,
                 bool discard_existing)
    : TierBackend(StorageTier::LOCAL_SSD),
      dir_(dir),
      capacity_(capacity),
      ssd_config_(ssd_config),
      io_driver_(CreateStorageIoDriver(ssd_config.io.backend,
                                       static_cast<uint32_t>(ssd_config.io.queue_depth))),
      index_(capacity) {
  std::string error_message;
  if (!ssd_config_.Validate(&error_message)) {
    throw std::runtime_error("invalid UMBP SSD config: " + error_message);
  }
  if (ssd_config_.io.backend == UMBPIoBackend::IoUring &&
      !io_driver_->Capabilities().native_async) {
    MORI_UMBP_WARN(
        "SSDTier: io_uring backend requested but unavailable (kernel missing io_uring "
        "support or restricted by seccomp/capabilities); falling back to POSIX backend");
  }
  if (!io_driver_->Capabilities().thread_safe && ssd_config_.io.read_rings > 1) {
    for (size_t i = 0; i < ssd_config_.io.read_rings; ++i) {
      auto ring = std::make_unique<ReadRing>();
      ring->driver = CreateStorageIoDriver(ssd_config_.io.backend,
                                           static_cast<uint32_t>(ssd_config_.io.queue_depth));
      read_rings_.push_back(std::move(ring));
    }
  }
  writer_ = std::make_unique<segment::Writer>(*io_driver_, ssd_config_.verify_crc);
  fs::create_directories(dir_);
  LockDir();
  if (discard_existing) UnlinkSegmentFiles();

  // The data file is one segment the size of the tier, never rolled.
  segment_size_ = offset_allocator_layout() ? capacity_ : ssd_config_.segment_size_bytes;
  const uint64_t slice = (capacity_ / kMinSegmentsPerTier) & ~(segment::kRecordAlign - 1);
  if (!offset_allocator_layout() && slice >= segment::kRecordAlign && slice < segment_size_) {
    MORI_UMBP_INFO(
        "[SSDTier] {}: segment size {}B capped to {}B (1/{} of capacity {}B) so eviction can "
        "free disk a segment at a time",
        dir_, segment_size_, slice, kMinSegmentsPerTier, capacity_);
    segment_size_ = slice;
  }

  if (ssd_config_.direct_io) {
    direct_io_ = ProbeDirectIo();
    if (!direct_io_) {
      MORI_UMBP_WARN(
          "[SSDTier] {}: direct I/O requested but this filesystem rejects O_DIRECT at {}B "
          "alignment (tmpfs/overlayfs cannot do it); falling back to buffered I/O. Reads will "
          "be served from the page cache, so reported tier bandwidth will NOT be the device's",
          dir_, segment::kRecordAlign);
    }
  }
  MORI_UMBP_INFO("[SSDTier] {}: direct_io={} verify_crc={} tier_io_threads={} io_backend={}", dir_,
                 direct_io_, ssd_config_.verify_crc, TierThreads(),
                 ssd_config_.io.backend == UMBPIoBackend::IoUring ? "io_uring" : "posix");
  if (direct_io_ && ssd_config_.io.backend != UMBPIoBackend::IoUring) {
    MORI_UMBP_WARN(
        "[SSDTier] {}: direct I/O on the POSIX backend issues one blocking pread per key "
        "(queue depth 1). Every read is now a synchronous device round trip, which will look "
        "far slower than it needs to — prefer ssd.io.backend=io_uring for direct I/O",
        dir_);
  }

  if (offset_allocator_layout()) {
    std::lock_guard<std::mutex> lock(mu_);
    OpenOffsetAllocatorFileLocked();
    return;
  }

  // A data file left by the offset_allocator layout holds this drive's whole
  // share, so new segments could find no room.  That layout discards the file
  // contents at each start, so nothing in it is usable.  Remove it.
  if (const std::string stale = dir_ + "/offset_allocator.dat"; fs::exists(stale)) {
    std::error_code ec;
    if (fs::remove(stale, ec)) {
      MORI_UMBP_WARN("[SSDTier] {}: removed {}, the data file of the offset_allocator layout", dir_,
                     stale);
    } else {
      MORI_UMBP_ERROR(
          "[SSDTier] {}: cannot remove {}, the data file of the offset_allocator "
          "layout: {}; it still holds disk",
          dir_, stale, ec.message());
    }
  }

  std::vector<segment::Meta> doomed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ScanDiskLocked();
    DropUnparsedTailsLocked();
    if (index_.Segments().empty()) {
      OpenOrCreateSegmentLocked(0);
    }
    // A segment the scan found no live record in -- every record superseded by
    // a later one, or dropped as an unreadable tail -- is dead weight.
    std::vector<uint64_t> ids;
    ids.reserve(index_.Segments().size());
    for (const auto& kv : index_.Segments()) ids.push_back(kv.first);
    for (uint64_t id : ids) CollectReclaimableLocked(id, &doomed);
  }
  DisposeSegments(&doomed);
}

int SSDTier::TierThreads() const { return EffectiveParallelThreads(ssd_config_.tier_io_threads); }

int SSDTier::SegmentOpenFlags() const { return direct_io_ ? O_DIRECT : 0; }

bool SSDTier::ProbeDirectIo() const {
  const std::string path = dir_ + "/.umbp_odirect_probe";
  // O_DIRECT is rejected at open() time on filesystems that cannot do it, but a
  // successful open does not prove the alignment is accepted, so round-trip one
  // real block before believing it.
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
  if (fd < 0) return false;

  bool ok = false;
  try {
    AlignedBuffer block(static_cast<size_t>(segment::kRecordAlign));
    std::memset(block.data(), 0xA5, block.padded_size());
    const ssize_t w = pwrite(fd, block.data(), block.padded_size(), 0);
    if (w == static_cast<ssize_t>(block.padded_size())) {
      AlignedBuffer back(static_cast<size_t>(segment::kRecordAlign));
      const ssize_t r = pread(fd, back.data(), back.padded_size(), 0);
      ok = r == static_cast<ssize_t>(back.padded_size()) &&
           std::memcmp(block.data(), back.data(), block.padded_size()) == 0;
    }
  } catch (const std::bad_alloc&) {
    ok = false;
  }

  close(fd);
  unlink(path.c_str());
  return ok;
}

void SSDTier::DropUnparsedTailsLocked() {
  for (auto& kv : index_.MutableSegments()) {
    auto& seg = kv.second;
    if (seg.fd < 0) continue;

    struct stat st;
    if (fstat(seg.fd, &st) != 0) continue;
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (seg.scanned_offset >= file_size) continue;  // fully parsed, nothing to do

    // Bytes past the last parsed record boundary are permanently unreachable:
    // the scanner stops at the first header it cannot read and every later
    // restart stops at the same place.  Two ways to get here --
    //   * records written by an older kRecordVersion (e.g. the CRC-32/ISO-HDLC
    //     v1 format that preceded CRC-32C), and
    //   * a torn tail record from a crash mid-write.
    // Either way, appending after them silently loses the new records on the
    // next restart, so truncate instead.  Safe by construction: the SSD tier is
    // a cache whose contents are re-fetchable.
    const uint64_t dropped = file_size - seg.scanned_offset;
    MORI_UMBP_WARN(
        "[SSDTier] {}: dropping {}B of unreadable tail (stale record version or torn write); "
        "segment truncated to the last valid record at offset {}",
        seg.path, dropped, seg.scanned_offset);
    if (ftruncate(seg.fd, static_cast<off_t>(seg.scanned_offset)) != 0) {
      MORI_UMBP_ERROR("[SSDTier] {}: ftruncate to {} failed; segment left as-is", seg.path,
                      seg.scanned_offset);
      continue;
    }
    // Reset the append cursor too, otherwise the next write leaves a hole that
    // the scanner would stop at all over again.
    seg.write_offset = seg.scanned_offset;
  }
  index_.RecomputeDiskBytes();
}

SSDTier::DirLock::~DirLock() {
  {
    // The erase and the close are one critical section.  A fork() between
    // them would give the child an open lock file that its fork handler does
    // not find, and the child would keep the directory locked.
    std::lock_guard<std::mutex> lock(Locks().mu);
    Locks().fds.erase(&fd);
    if (fd >= 0) close(fd);  // releases the flock
    fd = -1;
  }
  if (auto* hook = dir_lock_release_hook.load()) hook();
}

void SSDTier::SetDirLockReleaseHookForTest(void (*hook)()) { dir_lock_release_hook.store(hook); }

void SSDTier::SetDirLockFlockForTest(int (*flock_fn)(int fd, int operation)) {
  dir_lock_flock.store(flock_fn != nullptr ? flock_fn : &::flock);
}

void SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds wait) {
  dir_lock_wait_ms.store(wait.count());
}

// flock() locks belong to the open file, so a second SSDTier on dir_ is refused
// in this process as well as in another one.
void SSDTier::LockDir() {
  const std::string path = dir_ + "/" + kDirLockFile;
  if (fork_handlers_error != 0) {
    throw std::runtime_error("[SSDTier] " + dir_ +
                             ": cannot register the fork handlers of the directory lock: " +
                             std::strerror(fork_handlers_error));
  }
  int open_errno = 0;
  {
    // Under the registry lock, so that a fork cannot come between the open and
    // the registration.  The registration comes first.  If it throws, no lock
    // file is open.
    std::lock_guard<std::mutex> lock(Locks().mu);
    Locks().fds.insert(&dir_lock_.fd);
    dir_lock_.fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    open_errno = errno;
  }
  if (dir_lock_.fd < 0) {
    throw std::runtime_error("[SSDTier] " + dir_ + ": cannot open lock file " + path + ": " +
                             std::strerror(open_errno));
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(dir_lock_wait_ms.load());
  while (dir_lock_flock.load()(dir_lock_.fd, LOCK_EX | LOCK_NB) != 0) {
    const int err = errno;
    // The flock() error sets what the tier does (Linux v6.8 references):
    // * EWOULDBLOCK: another store holds the lock.  Wait.
    // * EACCES: wait.  SMB reports a lock that another client holds as EACCES
    //   (fs/smb/client/smb2maperror.c, fs/smb/client/file.c).  An LSM or an ACL
    //   can also deny the lock.
    // * EINTR: try again until the deadline.
    // * ENOLCK, EOPNOTSUPP, ENOSYS, EINVAL: the filesystem or its server cannot
    //   lock.  Examples are NFSv3 without rpc.statd, an SMB server or a FUSE
    //   daemon without locks, a kernel without CONFIG_FILE_LOCKING, Lustre with
    //   noflock, and an NLM server without the protocol version
    //   (fs/lockd/clntproc.c).  The tier starts without the lock, as a tier did
    //   before the lock.
    // * Another error (EIO, ESTALE, ETIMEDOUT, and kernel-internal values that
    //   NFS can return) stops the startup at once.
    switch (err) {
      case EWOULDBLOCK:
      case EACCES:
      case EINTR:
        break;
      case ENOLCK:
      case EOPNOTSUPP:
      case ENOSYS:
      case EINVAL:
        MORI_UMBP_WARN(
            "[SSDTier] {}: cannot lock {} ({}). The tier starts without the lock. It does not "
            "detect a second store on this directory. The startup of one store can delete the "
            "segment files of the other store",
            dir_, path, std::strerror(err));
        return;
      default:
        // strerror() gives only "Unknown error" for a kernel-internal value.
        throw std::runtime_error("[SSDTier] " + dir_ + ": cannot lock " + path + ": " +
                                 std::strerror(err) + " (errno " + std::to_string(err) + ")");
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      if (err == EINTR) {
        throw std::runtime_error("[SSDTier] " + dir_ + ": the lock of " + path +
                                 " was interrupted (EINTR) until the end of the lock wait");
      }
      if (err == EACCES) {
        throw std::runtime_error(
            "[SSDTier] " + dir_ + ": the lock of " + path +
            " failed with EACCES until the end of the lock wait. Another store can hold the "
            "lock (SMB reports a held lock as EACCES), or access to the lock file is denied "
            "(an LSM or an ACL)");
      }
      throw std::runtime_error("[SSDTier] " + dir_ + ": another UMBP store uses this directory (" +
                               path +
                               " is locked). Give each store its own ssd.storage_dir (for "
                               "example, one for each TP rank), or run one standalone server "
                               "for each node");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

void SSDTier::UnlinkSegmentFiles() {
  size_t unlinked = 0;
  for (const auto& entry : fs::directory_iterator(dir_)) {
    uint64_t id = 0;
    if (!entry.is_regular_file() ||
        !segment::ParseFileName(entry.path().filename().string(), &id)) {
      continue;
    }
    std::error_code ec;
    if (fs::remove(entry.path(), ec)) {
      ++unlinked;
    } else if (ec) {
      // The scan that follows then loads the file, and the caller's discard
      // clears it with everything else.
      MORI_UMBP_WARN("[SSDTier] {}: cannot unlink {}: {}", dir_, entry.path().string(),
                     ec.message());
    }
  }
  if (unlinked > 0) {
    MORI_UMBP_INFO("[SSDTier] {}: startup discard unlinked {} segment files without a scan", dir_,
                   unlinked);
  }
}

SSDTier::~SSDTier() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : index_.MutableSegments()) {
      if (kv.second.fd >= 0) {
        close(kv.second.fd);
        kv.second.fd = -1;
      }
    }
  }
  // The hook's owner may already be gone; nothing can read these fds now.
  SweepGraveyard(/*all=*/true, /*run_hook=*/false);
}

segment::Meta* SSDTier::GetSegmentLocked(uint64_t segment_id) {
  return index_.FindSegment(segment_id);
}

const segment::Meta* SSDTier::GetSegmentLocked(uint64_t segment_id) const {
  return index_.FindSegment(segment_id);
}

bool SSDTier::OpenOrCreateSegmentLocked(uint64_t segment_id) {
  segment::Meta seg;
  seg.id = segment_id;
  seg.path = dir_ + "/" + segment::BuildFileName(segment_id);

  int flags = O_RDWR | O_CREAT | SegmentOpenFlags();
  seg.fd = open(seg.path.c_str(), flags, 0644);
  if (seg.fd < 0) {
    // Every write that needed this segment now fails, and the caller sees only
    // "write failed" -- so name the cause.  EMFILE here means the process ran
    // out of descriptors (each segment holds one for the tier's lifetime).
    const int err = errno;
    static std::atomic<uint64_t> failures{0};
    const uint64_t n = failures.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || n % 1000 == 0) {
      MORI_UMBP_ERROR("[SSDTier] {}: cannot open segment {} ({}): {} [{} so far]", dir_, segment_id,
                      seg.path, std::strerror(err), n);
    }
    return false;
  }

  struct stat st;
  if (fstat(seg.fd, &st) != 0) {
    close(seg.fd);
    return false;
  }

  seg.write_offset = static_cast<uint64_t>(st.st_size);
  index_.InsertSegment(seg);
  index_.AdvanceNextSegmentId(segment_id + 1);
  index_.set_active_segment_id(std::max(index_.active_segment_id(), segment_id));
  return true;
}

void SSDTier::OpenOffsetAllocatorFileLocked() {
  const std::string path = dir_ + "/offset_allocator.dat";
  // The layout keeps no index on disk.  So the tier can trust nothing from a
  // previous run (an allocation may have been freed and half rewritten).  Start
  // empty.
  if (fs::exists(path)) {
    MORI_UMBP_WARN(
        "[SSDTier] {}: offset_allocator layout starts empty; discarding the contents of {}", dir_,
        path);
  }
  // Segment files left by the segment layout hold disk that the data file needs,
  // and this layout cannot read them.  Remove them, as the segment layout removes
  // this layout's data file.
  size_t old_segments = 0, removed = 0;
  for (const auto& e : fs::directory_iterator(dir_)) {
    const std::string name = e.path().filename().string();
    if (name.rfind("segment_", 0) != 0 || name.size() <= 12 ||
        name.compare(name.size() - 4, 4, ".log") != 0) {
      continue;
    }
    std::error_code ec;
    if (fs::remove(e.path(), ec)) {
      ++removed;
    } else {
      ++old_segments;
      MORI_UMBP_ERROR("[SSDTier] {}: cannot remove {}, a file of the segment layout: {}", dir_,
                      e.path().string(), ec.message());
    }
  }
  if (removed > 0) {
    MORI_UMBP_WARN("[SSDTier] {}: removed {} segment files of the segment layout", dir_, removed);
  }

  const auto fail = [&](const char* what) {
    const std::string msg = "[SSDTier] " + dir_ + ": cannot " + what + " " + path + " (" +
                            std::to_string(capacity_) + "B): " + std::strerror(errno) +
                            (old_segments > 0 ? "; " + std::to_string(old_segments) +
                                                    " segment files of the segment layout in "
                                                    "this directory still hold disk"
                                              : "");
    MORI_UMBP_ERROR("{}", msg);
    throw std::runtime_error(msg);
  };
  const int fd = open(path.c_str(), O_RDWR | O_CREAT | SegmentOpenFlags(), 0644);
  if (fd < 0) fail("open data file");
  // Allocate every block now, so a write can never hit ENOSPC halfway through
  // a record.  The truncate drops a tail left by a larger capacity.
  if (fallocate(fd, 0, 0, static_cast<off_t>(capacity_)) != 0 ||
      ftruncate(fd, static_cast<off_t>(capacity_)) != 0) {
    const int err = errno;
    close(fd);
    unlink(path.c_str());  // its contents are discarded anyway, so return what it got
    errno = err;
    fail("preallocate data file");
  }
  InstallOffsetAllocatorFileLocked(fd, path);
}

void SSDTier::InstallOffsetAllocatorFileLocked(int fd, const std::string& path) {
  segment::Meta seg;
  seg.id = 0;
  seg.path = path;
  seg.fd = fd;
  seg.write_offset = capacity_;
  index_.InsertSegment(seg);
  index_.AdvanceNextSegmentId(1);
  index_.set_active_segment_id(0);

  std::chrono::milliseconds grace{0};
  {
    std::lock_guard<std::mutex> lock(graveyard_mu_);
    grace = retired_grace_;
  }
  records_ = std::make_unique<offset::RecordAllocator>(dir_, capacity_, grace);
  MORI_UMBP_INFO(
      "[SSDTier] {}: layout=offset_allocator file={} size={}B direct_io={} (starts empty)", dir_,
      path, capacity_, direct_io_);
}

bool SSDTier::ReserveLocked(const std::string& key, size_t size, segment::Meta* seg,
                            segment::PreparedRecord* pr) {
  if (!offset_allocator_layout()) return writer_->Reserve(key, size, seg, index_, pr);
  if (!records_) return false;
  DrainHoldReleasesLocked();
  auto allocation = records_->Allocate(segment::RecordBytes(key.size(), size));
  if (!allocation) return false;
  const uint64_t address = allocation->handle.address();
  // The allocation frees itself if the index refuses the record.
  if (!writer_->Reserve(key, size, seg, index_, pr, address)) return false;
  records_->Adopt(pr->reservation.meta.value_offset, key, std::move(*allocation));
  return true;
}

void SSDTier::PinLocked(uint64_t segment_id, uint64_t value_offset, std::vector<uint64_t>* pinned) {
  if (offset_allocator_layout()) {
    if (records_) records_->Pin(value_offset);
    pinned->push_back(value_offset);
    return;
  }
  index_.PinSegment(segment_id);
  pinned->push_back(segment_id);
}

void SSDTier::FreeAllocationIfDeadLocked(uint64_t value_offset) {
  if (records_) records_->FreeIfDead(value_offset, IsLiveLocked());
}

void SSDTier::DrainHoldReleasesLocked() const {
  if (hold_releases_->count.load(std::memory_order_acquire) == 0) return;
  std::vector<uint64_t> offsets;
  {
    std::lock_guard<std::mutex> lock(hold_releases_->mu);
    offsets.swap(hold_releases_->offsets);
    hold_releases_->count.store(0, std::memory_order_relaxed);
  }
  if (!records_) return;
  const auto is_live = IsLiveLocked();
  for (uint64_t value_offset : offsets) records_->Unpin(value_offset, is_live);
}

offset::RecordAllocator::IsLive SSDTier::IsLiveLocked() const {
  return [this](const std::string& key, uint64_t value_offset) {
    const auto* meta = index_.FindKey(key);
    return meta != nullptr && meta->value_offset == value_offset;
  };
}

bool SSDTier::EnsureActiveSegment(size_t need_bytes, std::vector<segment::Meta>* doomed) {
  if (offset_allocator_layout()) return GetSegmentLocked(index_.active_segment_id()) != nullptr;
  auto* seg = GetSegmentLocked(index_.active_segment_id());
  if (!seg) {
    if (!HasRoomForNewSegment()) return false;
    if (!OpenOrCreateSegmentLocked(index_.next_segment_id())) return false;
    index_.set_active_segment_id(index_.next_segment_id() - 1);
    seg = GetSegmentLocked(index_.active_segment_id());
  }
  if (!seg) return false;

  // An empty segment takes any record, even one larger than a segment.
  if (seg->write_offset == 0 || seg->write_offset + need_bytes <= segment_size_) return true;

  const uint64_t sealed = seg->id;
  if (!RollActiveSegmentLocked()) return false;
  // The segment just sealed may hold nothing live: every record in it was
  // overwritten or evicted while it was still being appended to.
  CollectReclaimableLocked(sealed, doomed);
  return true;
}

bool SSDTier::RollActiveSegmentLocked() {
  if (!HasRoomForNewSegment()) return false;
  const uint64_t new_id = index_.next_segment_id();
  if (!OpenOrCreateSegmentLocked(new_id)) return false;
  index_.set_active_segment_id(new_id);
  return true;
}

bool SSDTier::HasRoomForNewSegment() const {
  struct statvfs vfs{};
  if (statvfs(dir_.c_str(), &vfs) != 0) return true;  // cannot tell; let open() decide
  const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * vfs.f_frsize;
  if (free_bytes >= segment_size_) return true;
  // The tier itself stays within capacity_bytes, so either something else is
  // filling this filesystem or capacity_bytes is more than it can hold.
  const uint64_t n = no_room_refusals_.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n <= 16 || n % 1000 == 0) {
    MORI_UMBP_ERROR(
        "[SSDTier] {}: not opening a new segment: the filesystem has {}B free, less than one "
        "segment ({}B); writes to this drive fail until space comes back [{} so far]",
        dir_, free_bytes, segment_size_, n);
  }
  return false;
}

void SSDTier::CollectReclaimableLocked(uint64_t segment_id, std::vector<segment::Meta>* doomed) {
  if (offset_allocator_layout() || doomed == nullptr) return;
  if (segment_id == index_.active_segment_id()) {
    // Still being appended to, so it cannot go -- unless everything written to
    // it is already gone, in which case roll past it and let it go.
    if (!index_.ActiveSegmentEmptied() || !RollActiveSegmentLocked()) return;
  }
  segment::Meta seg;
  if (index_.TakeSegment(segment_id, &seg)) doomed->push_back(std::move(seg));
}

void SSDTier::UnpinLocked(const std::vector<uint64_t>& pinned, std::vector<segment::Meta>* doomed) {
  if (offset_allocator_layout()) {
    if (!records_) return;
    const auto is_live = IsLiveLocked();
    for (uint64_t value_offset : pinned) records_->Unpin(value_offset, is_live);
    return;
  }
  for (uint64_t id : pinned) index_.UnpinSegment(id);
  for (uint64_t id : pinned) CollectReclaimableLocked(id, doomed);
}

void SSDTier::ReleasePins(const std::vector<uint64_t>& pinned) {
  if (pinned.empty()) return;
  std::vector<segment::Meta> doomed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    UnpinLocked(pinned, &doomed);
  }
  DisposeSegments(&doomed);
}

void SSDTier::DisposeSegments(std::vector<segment::Meta>* doomed) {
  if (doomed == nullptr) return;
  for (auto& seg : *doomed) {
    // Unlink now, so a restart never rescans the file; the blocks themselves
    // are freed when its fd closes.
    if (unlink(seg.path.c_str()) != 0 && errno != ENOENT) {
      MORI_UMBP_WARN("[SSDTier] {}: unlink of empty segment failed: {}", seg.path,
                     std::strerror(errno));
    }
    const uint64_t n = segments_reclaimed_.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t total =
        bytes_reclaimed_.fetch_add(seg.write_offset, std::memory_order_relaxed) + seg.write_offset;
    if (n <= 16 || n % 256 == 0) {
      MORI_UMBP_INFO(
          "[SSDTier] {}: deleted segment {} ({}B on disk, no live record left) [{} segments, {}B "
          "reclaimed so far]",
          dir_, seg.id, seg.write_offset, n, total);
    }
    if (seg.fd >= 0) RetireFd(seg.fd);
  }
  doomed->clear();
  SweepGraveyard(/*all=*/false);
}

void SSDTier::RetireFd(int fd) {
  std::function<void(int)> hook;
  {
    std::lock_guard<std::mutex> lock(graveyard_mu_);
    if (retired_grace_.count() > 0) {
      graveyard_.push_back({fd, std::chrono::steady_clock::now() + retired_grace_});
      return;
    }
    hook = retired_hook_;
  }
  if (hook) hook(fd);
  close(fd);
}

void SSDTier::SweepGraveyard(bool all, bool run_hook) const {
  std::vector<int> due;
  std::function<void(int)> hook;
  {
    std::lock_guard<std::mutex> lock(graveyard_mu_);
    if (graveyard_.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    while (!graveyard_.empty() && (all || graveyard_.front().close_at <= now)) {
      due.push_back(graveyard_.front().fd);
      graveyard_.pop_front();
    }
    if (run_hook) hook = retired_hook_;
  }
  for (int fd : due) {
    if (hook) hook(fd);
    close(fd);
  }
}

void SSDTier::SetRetiredFileHook(std::function<void(int fd)> on_close,
                                 std::chrono::milliseconds grace) {
  if (grace.count() < 0) grace = std::chrono::milliseconds{0};
  {
    std::lock_guard<std::mutex> lock(graveyard_mu_);
    retired_hook_ = std::move(on_close);
    retired_grace_ = grace;
  }
  // The offset_allocator layout frees an allocation after the same grace.
  // The lock order is mu_, then graveyard_mu_, so mu_ is taken here, after.
  std::lock_guard<std::mutex> lock(mu_);
  if (records_) records_->SetGrace(grace);
}

bool SSDTier::ScanDiskLocked() {
  std::string error_message;
  bool ok = scanner_.ScanDisk(dir_, *io_driver_, index_, &error_message, SegmentOpenFlags());
  index_.RecomputeDiskBytes();  // the scanner sets segment cursors directly
  return ok;
}

bool SSDTier::Write(const std::string& key, const void* data, size_t size) {
  const size_t record_size = static_cast<size_t>(segment::RecordBytes(key.size(), size));
  segment::PreparedRecord pr;

  // Phase 1a (no lock): checksum + assemble, same rationale as WriteBatch.
  writer_->Build(key, data, size, &pr);

  int write_fd = -1;
  // Segments this write needs kept: the one it appends to, and the one holding
  // the record it replaces, which a failed write restores.
  std::vector<uint64_t> pinned;
  std::vector<segment::Meta> doomed;
  {
    // Phase 1b: reserve index space under mu_
    std::lock_guard<std::mutex> lock(mu_);
    auto* seg = EnsureActiveSegment(record_size, &doomed)
                    ? GetSegmentLocked(index_.active_segment_id())
                    : nullptr;
    if (seg && ReserveLocked(key, size, seg, &pr)) {
      write_fd = seg->fd;
      PinLocked(seg->id, pr.reservation.meta.value_offset, &pinned);
      const auto& prev = pr.reservation.previous_meta;
      if (pr.reservation.had_previous) PinLocked(prev.segment_id, prev.value_offset, &pinned);
    }
  }
  DisposeSegments(&doomed);
  if (pinned.empty()) return false;

  // Phase 2: perform I/O outside mu_ (io_mu_ serializes non-thread-safe backends)
  const bool needs_io_lock = !io_driver_->Capabilities().thread_safe;
  IoStatus status;
  if (needs_io_lock) {
    std::lock_guard<std::mutex> io_lock(io_mu_);
    status = writer_->WriteRecord(write_fd, pr, ShouldSyncOnWrite());
  } else {
    status = writer_->WriteRecord(write_fd, pr, ShouldSyncOnWrite());
  }

  const bool ok = status.ok();
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ok) index_.RollbackWrite(pr.reservation);
    UnpinLocked(pinned, &doomed);
  }
  DisposeSegments(&doomed);
  return ok;
}

bool SSDTier::WriteBatch(const std::vector<std::string>& keys,
                         const std::vector<const void*>& data_ptrs,
                         const std::vector<size_t>& sizes) {
  const auto results = BatchWrite(keys, data_ptrs, sizes);
  return std::all_of(results.begin(), results.end(), [](bool ok) { return ok; });
}

std::vector<bool> SSDTier::BatchWrite(const std::vector<std::string>& keys,
                                      const std::vector<const void*>& data_ptrs,
                                      const std::vector<size_t>& sizes) {
  std::vector<bool> results(keys.size(), false);
  if (keys.empty()) return results;

  // Padded size: what the batch will actually occupy on disk, and therefore what
  // the segment-roll check has to be made against.
  size_t total_bytes = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    total_bytes += static_cast<size_t>(segment::RecordBytes(keys[i].size(), sizes[i]));
  }
  if (total_bytes > segment_size_) {
    for (size_t i = 0; i < keys.size(); ++i) results[i] = Write(keys[i], data_ptrs[i], sizes[i]);
    return results;
  }

  // Stage timers for the [SsdPerf/tier] PUT breakdown (no-ops unless
  // UMBP_SSD_TIMING is set). `build` covers lock-free CRC + record assembly;
  // `reserve` covers metadata work under mu_.
  const auto t_begin = ssdperf::Now();
  double build_ms = 0.0, lock_ms = 0.0, reserve_ms = 0.0, io_ms = 0.0, sync_ms = 0.0;

  // Build records outside mu_ so checksum and copy work cannot block readers.
  std::vector<segment::PreparedRecord> built(keys.size());
  ParallelFor(keys.size(), TierThreads(),
              [&](size_t i) { writer_->Build(keys[i], data_ptrs[i], sizes[i], &built[i]); });
  build_ms = ssdperf::MsSince(t_begin);

  std::vector<segment::PreparedRecord> prepared;
  std::vector<size_t> prepared_index;  // prepared[j] is keys[prepared_index[j]]
  // The segment appended to, plus those holding records this batch replaces
  // (a failed batch restores them).  See Write.
  std::vector<uint64_t> pinned;
  std::vector<segment::Meta> doomed;
  int write_fd = -1;
  {
    // Phase 1b: reserve index/segment space under mu_ (cheap: no CRC, no copy).
    const auto t_lock = ssdperf::Now();
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_locked = ssdperf::Now();
    lock_ms = ssdperf::MsBetween(t_lock, t_locked);
    auto* seg = EnsureActiveSegment(total_bytes, &doomed)
                    ? GetSegmentLocked(index_.active_segment_id())
                    : nullptr;
    if (seg) {
      write_fd = seg->fd;
      prepared.reserve(keys.size());
      prepared_index.reserve(keys.size());
      // A key that does not fit is left false and the rest still go.
      for (size_t i = 0; i < keys.size(); ++i) {
        if (!ReserveLocked(keys[i], sizes[i], seg, &built[i])) continue;
        const auto& res = built[i].reservation;
        if (res.had_previous) {
          PinLocked(res.previous_meta.segment_id, res.previous_meta.value_offset, &pinned);
        }
        // Each record has its own allocation.  A segment is pinned once, below.
        if (offset_allocator_layout()) PinLocked(seg->id, res.meta.value_offset, &pinned);
        prepared.push_back(std::move(built[i]));
        prepared_index.push_back(i);
      }
      if (!prepared.empty() && !offset_allocator_layout()) PinLocked(seg->id, 0, &pinned);
    }
    reserve_ms = ssdperf::MsSince(t_locked);
  }
  DisposeSegments(&doomed);

  if (prepared.empty()) return results;

  // Phase 2: perform I/O outside mu_
  const bool needs_io_lock = !io_driver_->Capabilities().thread_safe;
  const auto t_io = ssdperf::Now();
  IoStatus status;
  if (needs_io_lock) {
    std::lock_guard<std::mutex> io_lock(io_mu_);
    status = writer_->WriteRecords(write_fd, prepared, ShouldSyncOnWrite(), &sync_ms);
  } else {
    status = writer_->WriteRecords(write_fd, prepared, ShouldSyncOnWrite(), &sync_ms);
  }
  io_ms = ssdperf::MsSince(t_io) - sync_ms;

  if (ssdperf::Enabled()) {
    const double total_ms = ssdperf::MsSince(t_begin);
    MORI_UMBP_INFO(
        "[SsdPerf/tier] PUT dir={} keys={} bytes={} total_ms={:.3f} GB_s={:.2f} | "
        "build_crc_memcpy={:.3f}ms ({:.0f}%, lock-free) mu_wait={:.3f}ms reserve={:.3f}ms "
        "({:.0f}%, under mu_) dev_write={:.3f}ms ({:.0f}%) fsync={:.3f}ms ({:.0f}%) | "
        "crc_GB_s={:.2f} dev_GB_s={:.2f} sync_on_write={}",
        dir_, prepared.size(), total_bytes, total_ms, ssdperf::GbPerSec(total_bytes, total_ms),
        build_ms, ssdperf::Pct(build_ms, total_ms), lock_ms, reserve_ms,
        ssdperf::Pct(reserve_ms, total_ms), io_ms, ssdperf::Pct(io_ms, total_ms), sync_ms,
        ssdperf::Pct(sync_ms, total_ms), ssdperf::GbPerSec(total_bytes, build_ms),
        ssdperf::GbPerSec(total_bytes, io_ms), ShouldSyncOnWrite());
  }

  const bool ok = status.ok();
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ok) {
      // Newest first, so each rollback finds its record at the segment's tail
      // and can give the bytes back.
      for (auto it = prepared.rbegin(); it != prepared.rend(); ++it) {
        index_.RollbackWrite(it->reservation);
      }
    }
    UnpinLocked(pinned, &doomed);
  }
  DisposeSegments(&doomed);
  if (ok) {
    for (size_t i : prepared_index) results[i] = true;
  }
  if (payload_timing_observer_ && ssdperf::Enabled()) {
    const auto cleanup_started = ssdperf::Now();
    prepared.clear();
    built.clear();
    const double cleanup_ms = ssdperf::MsSince(cleanup_started);
    payload_timing_observer_(
        static_cast<uint64_t>((build_ms + io_ms + sync_ms + cleanup_ms) * 1e6));
  }
  return results;
}

namespace {

// The read of one value: `direct` leading bytes into `dst` and the rest of the
// padded value into `bounce`, which is empty when dst takes the whole value.
IoReadOp ValueReadOp(int fd, uint64_t offset, void* dst, size_t direct, AlignedBuffer& bounce) {
  if (bounce.empty()) return {fd, dst, direct, offset};
  if (direct == 0) return {fd, bounce.data(), bounce.padded_size(), offset};
  return {fd, dst, direct, offset, bounce.data(), bounce.padded_size()};
}

}  // namespace

IoStatus SSDTier::ReadValueInto(int fd, void* dst, size_t size, uint64_t value_offset) const {
  // Value offsets are alignment multiples by construction in the v3 layout, so
  // only the caller's buffer and length can disqualify a direct read.  When they
  // do, read the padded value (always present on disk) and bounce only what
  // cannot land in the buffer: the last, partial block when the buffer is
  // aligned, everything when it is not.  It is one read either way.  The blocks
  // that land in the buffer need memory direct I/O can pin, as a read of whole
  // blocks always has.
  if (direct_io_ && !IsDirectIoCompatible(dst, size)) {
    const size_t direct = DirectIoAlignedPrefix(dst, size);
    AlignedBuffer bounce(size - direct);
    IoStatus status = io_driver_->ReadBatch({ValueReadOp(fd, value_offset, dst, direct, bounce)});
    if (!status.ok()) return status;
    std::memcpy(static_cast<char*>(dst) + direct, bounce.data(), size - direct);
    return IoStatus::Ok();
  }
  return io_driver_->ReadAt(fd, dst, size, value_offset);
}

bool SSDTier::ReadRecordLocked(const std::string& key, void* dst, size_t size,
                               uint32_t expected_crc, uint64_t value_offset, int read_fd,
                               bool crc_valid) const {
  const bool needs_external_lock = !io_driver_->Capabilities().thread_safe;
  IoStatus status;
  if (needs_external_lock) {
    std::lock_guard<std::mutex> io_lock(io_mu_);
    status = ReadValueInto(read_fd, dst, size, value_offset);
  } else {
    status = ReadValueInto(read_fd, dst, size, value_offset);
  }
  if (!status.ok()) {
    return false;
  }

  if (ShouldVerifyCrc(crc_valid) && segment::ComputeRecordCrc32(key, dst, size) != expected_crc) {
    return false;
  }
  return true;
}

bool SSDTier::ReadIntoPtr(const std::string& key, uintptr_t dst_ptr, size_t size) {
  int read_fd = -1;
  uint64_t value_offset = 0;
  uint32_t expected_crc = 0;
  bool crc_valid = true;
  // The segment's fd is used below without mu_, so the segment must not be
  // deleted (and its fd closed, and the number reused) until the read is done.
  std::vector<uint64_t> pinned;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto* meta = index_.FindKey(key);
    if (!meta) return false;
    if (size != meta->size) return false;
    auto* seg = GetSegmentLocked(meta->segment_id);
    if (!seg || seg->fd < 0) return false;
    read_fd = seg->fd;
    value_offset = meta->value_offset;
    expected_crc = meta->crc32;
    crc_valid = meta->crc_valid;
    PinLocked(seg->id, meta->value_offset, &pinned);
    index_.TouchLRU(key);
  }
  ScopeExit release([&] { ReleasePins(pinned); });
  return ReadRecordLocked(key, reinterpret_cast<void*>(dst_ptr), size, expected_crc, value_offset,
                          read_fd, crc_valid);
}

std::vector<bool> SSDTier::ReadBatchIntoPtr(const std::vector<std::string>& keys,
                                            const std::vector<uintptr_t>& dst_ptrs,
                                            const std::vector<size_t>& sizes) {
  std::vector<bool> results(keys.size(), false);
  if (keys.empty()) return results;

  // Per-key lookup result for Phase 2/3.
  struct ReadLookup {
    size_t orig_idx;
    uint64_t segment_id;
    int fd;
    uint64_t offset;
    uint32_t expected_crc;
    size_t size;
    void* dst;           // final destination (caller's buffer)
    size_t direct_size;  // leading bytes read straight into dst
    bool crc_valid;
    // The value bytes after direct_size, read with the record's padding when
    // direct I/O cannot land them in dst; empty when nothing needs a bounce.
    AlignedBuffer bounce;
  };

  std::vector<ReadLookup> lookups;
  lookups.reserve(keys.size());
  // One pin per lookup, held until the reads land (see ReadIntoPtr).
  std::vector<uint64_t> pinned;
  ScopeExit release([&] { ReleasePins(pinned); });

  // Stage timers for the [SsdPerf/tier] GET breakdown (no-ops unless
  // UMBP_SSD_TIMING is set).  The three stages are disjoint and cover the whole
  // call, so their percentages answer "device or CPU?" directly.
  const auto t_begin = ssdperf::Now();
  double lock_ms = 0.0, lookup_ms = 0.0, io_ms = 0.0, crc_ms = 0.0;

  // Phase 1 (mu_ held): batch index lookup + metadata extraction.
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_locked = ssdperf::Now();
    lock_ms = ssdperf::MsBetween(t_begin, t_locked);

    for (size_t i = 0; i < keys.size(); ++i) {
      auto* meta = index_.FindKey(keys[i]);
      if (!meta) continue;
      if (sizes[i] != meta->size) continue;
      auto* seg = GetSegmentLocked(meta->segment_id);
      if (!seg || seg->fd < 0) continue;
      index_.TouchLRU(keys[i]);
      PinLocked(seg->id, meta->value_offset, &pinned);

      ReadLookup lk;
      lk.orig_idx = i;
      lk.segment_id = seg->id;
      lk.fd = seg->fd;
      lk.offset = meta->value_offset;
      lk.expected_crc = meta->crc32;
      lk.size = sizes[i];
      lk.dst = reinterpret_cast<void*>(dst_ptrs[i]);
      lk.crc_valid = meta->crc_valid;
      lk.direct_size = lk.size;
      // Direct I/O demands an aligned buffer and length.  KV page buffers are
      // normally both (page sizes here are exact 4 KiB multiples out of
      // hugepage-backed allocations), so this bounce is the exception, not the
      // rule — but it has to exist, because the failure mode without it is an
      // EINVAL that the per-key fallback below would simply repeat, surfacing as
      // a silent 100% miss rather than an error.  When only the length is off,
      // the whole blocks still land in dst and only the last, partial one bounces.
      if (direct_io_ && !IsDirectIoCompatible(lk.dst, lk.size)) {
        lk.direct_size = DirectIoAlignedPrefix(lk.dst, lk.size);
        lk.bounce.Resize(lk.size - lk.direct_size);
      }
      lookups.push_back(std::move(lk));
    }
    lookup_ms = ssdperf::MsSince(t_locked);
  }

  if (lookups.empty()) return results;

  // Phase 2 (a read ring, or io_mu_ if needed): batch I/O.
  const bool use_batch = io_driver_->Capabilities().batch_read && lookups.size() > 1;
  const auto t_io = ssdperf::Now();
  double io_wait_ms = 0.0;

  std::vector<bool> io_ok(lookups.size(), false);

  auto read_op = [](ReadLookup& lk) {
    return ValueReadOp(lk.fd, lk.offset, lk.dst, lk.direct_size, lk.bounce);
  };
  auto read_one = [&](ReadLookup& lk) {
    const std::vector<IoReadOp> op = {read_op(lk)};
    return BatchRead([&](StorageIoDriver& io) { return io.ReadBatch(op); }, &io_wait_ms).ok();
  };

  if (use_batch) {
    std::vector<IoReadOp> ops;
    ops.reserve(lookups.size());
    for (auto& lk : lookups) ops.push_back(read_op(lk));

    IoStatus status =
        BatchRead([&](StorageIoDriver& io) { return io.ReadBatch(ops); }, &io_wait_ms);

    if (status.ok()) {
      // All I/O succeeded; mark all as ok for CRC check.
      std::fill(io_ok.begin(), io_ok.end(), true);
    } else {
      // Batch failed — fall back to per-key reads.
      for (size_t j = 0; j < lookups.size(); ++j) io_ok[j] = read_one(lookups[j]);
    }
  } else {
    // Serial path (single key or no batch_read capability).
    for (size_t j = 0; j < lookups.size(); ++j) io_ok[j] = read_one(lookups[j]);
  }

  io_ms = ssdperf::MsSince(t_io);

  // Copy bounced data and verify checksums in parallel across disjoint indices outside the lock.
  const auto t_crc = ssdperf::Now();
  uint64_t verified_bytes = 0;
  for (size_t j = 0; j < lookups.size(); ++j) {
    if (io_ok[j]) verified_bytes += lookups[j].size;
  }

  std::vector<char> key_ok(lookups.size(), 0);
  ParallelFor(lookups.size(), TierThreads(), [&](size_t j) {
    if (!io_ok[j]) return;
    auto& lk = lookups[j];
    if (!lk.bounce.empty()) {
      std::memcpy(static_cast<char*>(lk.dst) + lk.direct_size, lk.bounce.data(),
                  lk.size - lk.direct_size);
    }
    // CRC covers exactly the value, never the record's alignment padding.
    if (ShouldVerifyCrc(lk.crc_valid) &&
        segment::ComputeRecordCrc32(keys[lk.orig_idx], lk.dst, lk.size) != lk.expected_crc) {
      return;  // key_ok stays 0
    }
    key_ok[j] = 1;
  });

  for (size_t j = 0; j < lookups.size(); ++j) {
    if (!io_ok[j]) continue;
    if (!key_ok[j]) continue;
    results[lookups[j].orig_idx] = true;
  }
  crc_ms = ssdperf::MsSince(t_crc);

  if (ssdperf::Enabled()) {
    const double total_ms = lock_ms + lookup_ms + io_ms + crc_ms;
    MORI_UMBP_INFO(
        "[SsdPerf/tier] GET dir={} keys={} served={} bytes={} total_ms={:.3f} GB_s={:.2f} | "
        "mu_wait={:.3f}ms index={:.3f}ms ({:.0f}%) dev_read={:.3f}ms ({:.0f}%) io_wait={:.3f}ms "
        "crc={:.3f}ms ({:.0f}%) | dev_GB_s={:.2f} crc_GB_s={:.2f} batched={}",
        dir_, keys.size(), lookups.size(), verified_bytes, total_ms,
        ssdperf::GbPerSec(verified_bytes, total_ms), lock_ms, lookup_ms,
        ssdperf::Pct(lookup_ms, total_ms), io_ms, ssdperf::Pct(io_ms, total_ms), io_wait_ms, crc_ms,
        ssdperf::Pct(crc_ms, total_ms), ssdperf::GbPerSec(verified_bytes, io_ms),
        ssdperf::GbPerSec(verified_bytes, crc_ms), use_batch);
  }

  if (payload_timing_observer_ && ssdperf::Enabled())
    payload_timing_observer_(static_cast<uint64_t>((io_ms + crc_ms) * 1e6));

  return results;
}

std::vector<bool> SSDTier::BatchReadIntoPtr(const std::vector<std::string>& keys,
                                            const std::vector<uintptr_t>& dst_ptrs,
                                            const std::vector<size_t>& sizes) {
  return ReadBatchIntoPtr(keys, dst_ptrs, sizes);
}

namespace {

// One caller range to lift out of a run's bounce buffer once the read lands.
// `device_id` is -1 for ordinary host memory; anything else means the caller
// handed us GPU memory (the tree connector registers its device KV buffers over
// IPC, so the resolved destination really is a device pointer) and the lift has
// to be a hipMemcpy rather than a memcpy.
struct BounceCopy {
  void* dst = nullptr;
  size_t bounce_offset = 0;
  size_t size = 0;
  int device_id = -1;
};

// One device read.  A run is a maximal set of ranges that are contiguous *in
// the object*, which is the shape a layer-group load produces: consecutive
// layers of one component sit next to each other in the stored object.
// Collapsing them into a single pread is the whole reason ranged SSD beats
// whole-object SSD -- it trades N device round trips for one read plus a host
// memcpy, and on this tier a device round trip costs orders of magnitude more
// than the memcpy does.
struct RunRead {
  size_t key_index = 0;
  int fd = -1;
  uint64_t io_offset = 0;
  size_t io_size = 0;
  void* io_dst = nullptr;
  AlignedBuffer bounce;            // unused when reading straight into the caller
  std::vector<BounceCopy> copies;  // empty when reading straight into the caller
};

}  // namespace

std::vector<bool> SSDTier::ReadBatchRangesIntoPtr(
    const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dst_ptrs,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets) {
  const size_t n = keys.size();
  std::vector<bool> results(n, false);
  if (n == 0 || !RangeBatchShapeValid(n, dst_ptrs, sizes, src_offsets)) return results;

  const auto t_begin = ssdperf::Now();
  double lock_ms = 0.0, plan_ms = 0.0, io_ms = 0.0, copy_ms = 0.0;

  // What Phase 1 needs out of the index, so run planning can happen without mu_.
  struct KeyLocation {
    size_t key_index;
    int fd;
    uint64_t value_offset;
    size_t object_size;
  };
  std::vector<KeyLocation> located;
  located.reserve(n);
  // Held until the reads land (see ReadIntoPtr).
  std::vector<uint64_t> pinned;
  ScopeExit release([&] { ReleasePins(pinned); });

  // Phase 1 (mu_ held): resolve every key to a segment fd + value offset.
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_locked = ssdperf::Now();
    lock_ms = ssdperf::MsBetween(t_begin, t_locked);

    for (size_t i = 0; i < n; ++i) {
      if (sizes[i].empty()) continue;  // asked for nothing; stays false
      auto* meta = index_.FindKey(keys[i]);
      if (!meta) continue;
      auto* seg = GetSegmentLocked(meta->segment_id);
      if (!seg || seg->fd < 0) continue;
      index_.TouchLRU(keys[i]);
      PinLocked(seg->id, meta->value_offset, &pinned);
      located.push_back({i, seg->fd, meta->value_offset, meta->size});
    }
    plan_ms = ssdperf::MsSince(t_locked);
  }

  if (located.empty()) return results;

  // Phase 2 (no lock): validate ranges and plan the runs.
  const auto t_plan = ssdperf::Now();
  std::vector<RunRead> runs;
  std::vector<size_t> expected(n, 0);
  std::vector<size_t> order;
  for (const auto& loc : located) {
    const size_t i = loc.key_index;
    const size_t count = sizes[i].size();

    bool valid = true;
    for (size_t j = 0; j < count; ++j) {
      if (sizes[i][j] == 0 ||
          IsObjectRangeOverflow(src_offsets[i][j], sizes[i][j], loc.object_size)) {
        valid = false;
        break;
      }
    }
    if (!valid) continue;  // a caller bug, reported as this key's failure only

    order.resize(count);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return src_offsets[i][a] < src_offsets[i][b]; });

    size_t start = 0;
    while (start < count) {
      // Extend while the next range begins exactly where this one ends.
      // Overlapping ranges simply do not merge; they become separate reads.
      size_t end = start + 1;
      size_t span_end = src_offsets[i][order[start]] + sizes[i][order[start]];
      while (end < count && src_offsets[i][order[end]] == span_end) {
        span_end += sizes[i][order[end]];
        ++end;
      }

      const uint64_t file_begin = loc.value_offset + src_offsets[i][order[start]];
      const uint64_t file_end = loc.value_offset + span_end;
      const size_t span = static_cast<size_t>(file_end - file_begin);
      void* first_dst = reinterpret_cast<void*>(dst_ptrs[i][order[start]]);

      // A device destination cannot receive a read() at all, so it always
      // bounces through host memory.  Classification costs one
      // hipPointerGetAttributes per range, the same toll the DRAM tier pays.
      bool any_device = false;
      for (size_t j = start; j < end; ++j) {
        if (DetectPointerLocation(reinterpret_cast<const void*>(dst_ptrs[i][order[j]]))
                .IsDevice()) {
          any_device = true;
          break;
        }
      }

      RunRead run;
      run.key_index = i;
      run.fd = loc.fd;

      // Straight into the caller's buffer when nothing forbids it: one host
      // range, and (under O_DIRECT) an aligned file offset, buffer and length.
      // Value offsets are aligned by construction, so only the range's own
      // offset can break the file side.
      const bool aligned_ok = !direct_io_ || ((file_begin % segment::kRecordAlign) == 0 &&
                                              IsDirectIoCompatible(first_dst, span));
      if (end - start == 1 && aligned_ok && !any_device) {
        run.io_offset = file_begin;
        run.io_size = span;
        run.io_dst = first_dst;
      } else {
        // Bounce.  Under O_DIRECT widen to the enclosing aligned window; the
        // value is padded to kRecordAlign on disk, so the widened read cannot
        // escape this record.
        uint64_t io_begin = file_begin;
        size_t io_len = span;
        if (direct_io_) {
          io_begin = file_begin & ~(segment::kRecordAlign - 1);
          io_len = static_cast<size_t>(segment::AlignUp(file_end - io_begin));
        }
        run.bounce.Resize(io_len);
        run.io_offset = io_begin;
        run.io_size = io_len;
        run.io_dst = run.bounce.data();
        run.copies.reserve(end - start);
        for (size_t j = start; j < end; ++j) {
          const size_t idx = order[j];
          void* dst = reinterpret_cast<void*>(dst_ptrs[i][idx]);
          const auto where = DetectPointerLocation(dst);
          run.copies.push_back(
              {dst, static_cast<size_t>(loc.value_offset + src_offsets[i][idx] - io_begin),
               sizes[i][idx], where.IsDevice() ? where.device_id : -1});
        }
      }

      runs.push_back(std::move(run));
      ++expected[i];
      start = end;
    }
  }
  plan_ms += ssdperf::MsSince(t_plan);

  if (runs.empty()) return results;

  // Phase 3: issue every run as one batch, falling back per run if the driver
  // rejects the batch as a whole.
  const bool use_batch = io_driver_->Capabilities().batch_read && runs.size() > 1;
  const auto t_io = ssdperf::Now();
  std::vector<char> run_ok(runs.size(), 0);
  uint64_t io_bytes = 0;
  double io_wait_ms = 0.0;  // queued behind other batches for this drive's ring

  auto read_one = [&](size_t j) {
    const auto& run = runs[j];
    const IoStatus status = BatchRead(
        [&](StorageIoDriver& io) {
          return io.ReadAt(run.fd, run.io_dst, run.io_size, run.io_offset);
        },
        &io_wait_ms);
    run_ok[j] = status.ok() ? 1 : 0;
  };

  if (use_batch) {
    std::vector<IoReadOp> ops;
    ops.reserve(runs.size());
    for (const auto& run : runs) ops.push_back({run.fd, run.io_dst, run.io_size, run.io_offset});

    const IoStatus status =
        BatchRead([&](StorageIoDriver& io) { return io.ReadBatch(ops); }, &io_wait_ms);
    if (status.ok()) {
      std::fill(run_ok.begin(), run_ok.end(), 1);
    } else {
      for (size_t j = 0; j < runs.size(); ++j) read_one(j);
    }
  } else {
    for (size_t j = 0; j < runs.size(); ++j) read_one(j);
  }
  io_ms = ssdperf::MsSince(t_io);
  for (size_t j = 0; j < runs.size(); ++j) {
    if (run_ok[j]) io_bytes += runs[j].io_size;
  }

  // Phase 4 (no lock): lift the bounced runs out to their caller buffers.
  // Disjoint destinations, so this fans out across tier_io_threads.
  const auto t_copy = ssdperf::Now();
  ParallelFor(runs.size(), TierThreads(), [&](size_t j) {
    if (!run_ok[j]) return;
    auto& run = runs[j];
    for (const auto& copy : run.copies) {
      const void* src = run.bounce.data() + copy.bounce_offset;
      if (copy.device_id < 0) {
        std::memcpy(copy.dst, src, copy.size);
        continue;
      }
      // One synchronous hipMemcpy per range.  The DRAM tier merges and pipelines
      // these; here the device copy sits behind a device read that costs orders
      // of magnitude more, so the simple form is not the bottleneck yet.
      if (!DeviceCopy(copy.dst, src, copy.size, hipMemcpyHostToDevice, copy.device_id)) {
        run_ok[j] = 0;  // distinct index per worker; no race
        return;
      }
    }
  });
  copy_ms = ssdperf::MsSince(t_copy);

  std::vector<size_t> done(n, 0);
  for (size_t j = 0; j < runs.size(); ++j) {
    if (run_ok[j]) ++done[runs[j].key_index];
  }
  uint64_t served_bytes = 0;
  for (size_t i = 0; i < n; ++i) {
    if (expected[i] == 0 || done[i] != expected[i]) continue;
    results[i] = true;
    for (size_t size : sizes[i]) served_bytes += size;
  }

  if (ssdperf::Enabled()) {
    const double total_ms = lock_ms + plan_ms + io_ms + copy_ms;
    MORI_UMBP_INFO(
        "[SsdPerf/tier] RANGED_GET dir={} keys={} located={} runs={} served_bytes={} "
        "read_bytes={} total_ms={:.3f} GB_s={:.2f} | mu_wait={:.3f}ms plan={:.3f}ms ({:.0f}%) "
        "dev_read={:.3f}ms ({:.0f}%) io_wait={:.3f}ms bounce_copy={:.3f}ms ({:.0f}%) | "
        "dev_GB_s={:.2f} amplification={:.2f}x batched={}",
        dir_, keys.size(), located.size(), runs.size(), served_bytes, io_bytes, total_ms,
        ssdperf::GbPerSec(served_bytes, total_ms), lock_ms, plan_ms,
        ssdperf::Pct(plan_ms, total_ms), io_ms, ssdperf::Pct(io_ms, total_ms), io_wait_ms, copy_ms,
        ssdperf::Pct(copy_ms, total_ms), ssdperf::GbPerSec(io_bytes, io_ms),
        served_bytes ? static_cast<double>(io_bytes) / static_cast<double>(served_bytes) : 0.0,
        use_batch);
  }

  return results;
}

bool SSDTier::Exists(const std::string& key) const {
  std::lock_guard<std::mutex> lock(mu_);
  return index_.HasKey(key);
}

bool SSDTier::Evict(const std::string& key) {
  std::vector<segment::Meta> doomed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto* meta = index_.FindKey(key);
    if (!meta) return false;
    const uint64_t segment_id = meta->segment_id;
    const uint64_t value_offset = meta->value_offset;
    index_.EraseKey(key);
    if (offset_allocator_layout()) {
      // This frees the allocation now, or when the last read or write on it ends.
      FreeAllocationIfDeadLocked(value_offset);
      // Eviction ran: a refused record got its pass.
      if (records_) records_->NoteEviction();
    } else {
      // Nothing on disk changes for the key itself.  Its bytes return with
      // the whole segment, once this was the segment's last live record.
      CollectReclaimableLocked(segment_id, &doomed);
    }
  }
  DisposeSegments(&doomed);
  return true;
}

std::pair<size_t, size_t> SSDTier::Capacity() const {
  SweepGraveyard(/*all=*/false);
  std::lock_guard<std::mutex> lock(mu_);
  if (offset_allocator_layout()) {
    if (!records_) return {0, capacity_};
    DrainHoldReleasesLocked();
    // Freed allocations that wait for the retired grace count as free (see
    // offset::RecordAllocator::UsedBytes()).
    return {records_->UsedBytes(), capacity_};
  }
  return index_.Capacity();
}

uint64_t SSDTier::ContiguousNeedBytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return offset_allocator_layout() && records_ ? records_->ContiguousNeedBytes() : 0;
}

uint64_t SSDTier::LargestPlaceableBytes() const {
  if (!offset_allocator_layout()) return TierBackend::LargestPlaceableBytes();
  std::lock_guard<std::mutex> lock(mu_);
  DrainHoldReleasesLocked();
  return records_ ? records_->LargestFreeRange() : 0;
}

uint64_t SSDTier::ChargedBytes(const std::string& key, size_t size) const {
  return segment::RecordBytes(key.size(), size);
}

TierSpaceStats SSDTier::SpaceStats() const {
  TierSpaceStats out;
  {
    std::lock_guard<std::mutex> lock(mu_);
    out.live_bytes = index_.live_bytes();
    out.files = index_.Segments().size();
    if (offset_allocator_layout() && records_) {
      DrainHoldReleasesLocked();
      records_->FillSpaceStats(&out);
    }
  }
  out.files_deleted = segments_reclaimed_.load(std::memory_order_relaxed);
  out.bytes_deleted = bytes_reclaimed_.load(std::memory_order_relaxed);
  out.no_room = no_room_refusals_.load(std::memory_order_relaxed);
  return out;
}

std::vector<EvictionHint> SSDTier::EvictionOrder(size_t max_keys) {
  if (offset_allocator_layout()) return {};
  std::vector<std::pair<std::string, uint64_t>> picks;
  {
    std::lock_guard<std::mutex> lock(mu_);
    picks = index_.EvictionOrder(max_keys);
  }
  std::vector<EvictionHint> out;
  out.reserve(picks.size());
  for (auto& [key, bytes] : picks) out.push_back(EvictionHint{std::move(key), bytes});
  return out;
}

void SSDTier::Touch(const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& key : keys) {
    if (index_.FindKey(key) != nullptr) index_.TouchLRU(key);
  }
}

void SSDTier::Clear() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    // The offset_allocator layout keeps its data file: a fresh allocator
    // discards the contents, and reopening could fail and leave no tier.
    std::optional<segment::Meta> data_file;
    for (auto& kv : index_.MutableSegments()) {
      if (offset_allocator_layout()) {
        data_file = kv.second;  // its only segment
        continue;
      }
      if (kv.second.fd >= 0) {
        close(kv.second.fd);
        kv.second.fd = -1;
      }
      std::remove(kv.second.path.c_str());
    }
    index_.ResetAll();
    pending_records_.clear();
    records_.reset();  // a new one comes with the data file
    // A hold handed out before now pins the old allocator, so its release must
    // not reach the new one.
    hold_releases_ = std::make_shared<HoldReleases>();
    if (offset_allocator_layout()) {
      if (data_file) InstallOffsetAllocatorFileLocked(data_file->fd, data_file->path);
    } else {
      OpenOrCreateSegmentLocked(0);
    }
  }
  // Callers quiesce I/O before a Clear and drop per-fd reader state themselves.
  SweepGraveyard(/*all=*/true, /*run_hook=*/false);
}

std::vector<char> SSDTier::Read(const std::string& key) {
  int read_fd = -1;
  uint64_t value_offset = 0;
  uint32_t read_size = 0;
  uint32_t expected_crc = 0;
  bool crc_valid = true;
  std::vector<uint64_t> pinned;  // see ReadIntoPtr
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto* meta = index_.FindKey(key);
    if (!meta) return {};
    auto* seg = GetSegmentLocked(meta->segment_id);
    if (!seg || seg->fd < 0) return {};
    read_fd = seg->fd;
    value_offset = meta->value_offset;
    read_size = meta->size;
    expected_crc = meta->crc32;
    crc_valid = meta->crc_valid;
    PinLocked(seg->id, meta->value_offset, &pinned);
    index_.TouchLRU(key);
  }
  ScopeExit release([&] { ReleasePins(pinned); });

  // The returned vector is only max_align_t-aligned, so under direct I/O
  // ReadValueInto bounces it; that is the whole cost of keeping this API's
  // std::vector<char> return type.
  std::vector<char> out(read_size);
  if (!ReadRecordLocked(key, out.data(), out.size(), expected_crc, value_offset, read_fd,
                        crc_valid))
    return {};
  return out;
}

TierCapabilities SSDTier::Capabilities() const {
  TierCapabilities caps;
  caps.batch_write = true;
  caps.batch_read = true;
  caps.ranged_read = true;
  // Each key frees its own allocation, so the caller's per-key LRU is the right order.
  caps.orders_eviction = !offset_allocator_layout();
  return caps;
}

std::string SSDTier::GetLRUKey() const {
  std::lock_guard<std::mutex> lock(mu_);
  return index_.GetLRUKey();
}

std::vector<std::string> SSDTier::GetLRUCandidates(size_t max_candidates) const {
  std::lock_guard<std::mutex> lock(mu_);
  return index_.GetLRUCandidates(max_candidates);
}

// Segment layout: the fd handed out is not pinned.  A deleted segment's fd
// stays open for the retired-file grace (SetRetiredFileHook), and the bytes
// under it are never rewritten meanwhile.  offset_allocator layout: a freed
// range can hold another key after the grace, and a late zero-copy read would
// then return that key's bytes.  So pin the allocation until the reader
// releases RecordLocation::hold.
std::optional<RecordLocation> SSDTier::LocateRecord(const std::string& key) {
  std::lock_guard<std::mutex> lock(mu_);
  DrainHoldReleasesLocked();
  const auto* meta = index_.FindKey(key);
  if (!meta) return std::nullopt;
  const auto* seg = GetSegmentLocked(meta->segment_id);
  if (!seg || seg->fd < 0) return std::nullopt;
  // A zero-copy read is still a read; without this EvictionOrder never sees it.
  index_.TouchLRU(key);
  RecordLocation loc;
  loc.fd = seg->fd;
  loc.value_offset = meta->value_offset;
  // v3 pads every value to kRecordAlign, so the padded length is what a GDS read
  // must move; the reader trims to value_size afterwards.
  loc.readable_size = segment::AlignUp(meta->size);
  loc.value_size = meta->size;
  loc.direct_io = direct_io_;
  if (offset_allocator_layout() && records_) {
    records_->Pin(meta->value_offset);
    struct Release {
      Release(std::shared_ptr<HoldReleases> sink, uint64_t offset)
          : to(std::move(sink)), value_offset(offset) {}
      Release(const Release&) = delete;
      Release& operator=(const Release&) = delete;
      std::shared_ptr<HoldReleases> to;
      uint64_t value_offset;
      ~Release() {
        std::lock_guard<std::mutex> lock(to->mu);
        to->offsets.push_back(value_offset);
        to->count.fetch_add(1, std::memory_order_release);
      }
    };
    loc.hold = std::make_shared<Release>(hold_releases_, meta->value_offset);
  }
  return loc;
}

IoStatus SSDTier::BatchRead(const std::function<IoStatus(StorageIoDriver&)>& read,
                            double* wait_ms) const {
  const auto t_wait = ssdperf::Now();
  if (read_rings_.empty()) {
    if (io_driver_->Capabilities().thread_safe) return read(*io_driver_);
    std::lock_guard<std::mutex> lock(io_mu_);
    *wait_ms += ssdperf::MsSince(t_wait);
    return read(*io_driver_);
  }
  // A free ring if any, else queue on the round-robin pick.
  const size_t first = next_read_ring_.fetch_add(1, std::memory_order_relaxed);
  for (size_t k = 0; k < read_rings_.size(); ++k) {
    ReadRing& ring = *read_rings_[(first + k) % read_rings_.size()];
    std::unique_lock<std::mutex> lock(ring.mu, std::try_to_lock);
    if (lock.owns_lock()) {
      *wait_ms += ssdperf::MsSince(t_wait);
      return read(*ring.driver);
    }
  }
  ReadRing& ring = *read_rings_[first % read_rings_.size()];
  std::lock_guard<std::mutex> lock(ring.mu);
  *wait_ms += ssdperf::MsSince(t_wait);
  return read(*ring.driver);
}

IoStatus SSDTier::WritePrepared(int fd, const segment::PreparedRecord& pr, bool sync) const {
  if (io_driver_->Capabilities().thread_safe) return writer_->WriteRecord(fd, pr, sync);
  std::lock_guard<std::mutex> io_lock(io_mu_);
  return writer_->WriteRecord(fd, pr, sync);
}

std::optional<RecordReservation> SSDTier::ReserveRecord(const std::string& key, size_t size) {
  if (size == 0) return std::nullopt;
  PendingRecord pending;
  writer_->BuildPrefix(key, size, &pending.prefix);
  std::vector<segment::Meta> doomed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto need = static_cast<size_t>(segment::RecordBytes(key.size(), size));
    auto* seg =
        EnsureActiveSegment(need, &doomed) ? GetSegmentLocked(index_.active_segment_id()) : nullptr;
    if (seg && ReserveLocked(key, size, seg, &pending.prefix)) {
      pending.fd = seg->fd;
      const auto& res = pending.prefix.reservation;
      PinLocked(seg->id, res.meta.value_offset, &pending.pinned);
      if (res.had_previous) {
        PinLocked(res.previous_meta.segment_id, res.previous_meta.value_offset, &pending.pinned);
      }
    }
  }
  DisposeSegments(&doomed);
  if (pending.pinned.empty()) return std::nullopt;

  IoStatus status = WritePrepared(pending.fd, pending.prefix, /*sync=*/false);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (status.ok()) {
      const segment::KeyMeta& meta = pending.prefix.reservation.meta;
      RecordReservation r;
      r.location.fd = pending.fd;
      r.location.value_offset = meta.value_offset;
      r.location.readable_size = segment::AlignUp(size);
      r.location.value_size = size;
      r.location.direct_io = direct_io_;
      r.token = meta.generation;
      pending_records_.emplace(r.token, std::move(pending));
      return r;
    }
    index_.RollbackWrite(pending.prefix.reservation);
    UnpinLocked(pending.pinned, &doomed);
  }
  DisposeSegments(&doomed);
  return std::nullopt;
}

bool SSDTier::CommitRecord(const std::string& /*key*/, const RecordReservation& r) {
  PendingRecord pending;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = pending_records_.find(r.token);
    if (it == pending_records_.end()) return false;
    pending = std::move(it->second);
    pending_records_.erase(it);
  }
  const uint16_t flags = segment::kFlagCommitted | segment::kFlagNoCrc;
  std::memcpy(pending.prefix.record.data() + offsetof(segment::RecordHeader, flags), &flags,
              sizeof(flags));
  IoStatus status = WritePrepared(pending.fd, pending.prefix, ShouldSyncOnWrite());
  const bool ok = status.ok();
  std::vector<segment::Meta> doomed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ok) {
      index_.RollbackWrite(pending.prefix.reservation);
    }
    UnpinLocked(pending.pinned, &doomed);
  }
  DisposeSegments(&doomed);
  return ok;
}

void SSDTier::AbortRecord(const std::string& /*key*/, const RecordReservation& r) {
  std::vector<segment::Meta> doomed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = pending_records_.find(r.token);
    if (it == pending_records_.end()) return;
    index_.RollbackWrite(it->second.prefix.reservation);
    UnpinLocked(it->second.pinned, &doomed);
    pending_records_.erase(it);
  }
  DisposeSegments(&doomed);
}

}  // namespace mori::umbp
