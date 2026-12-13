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

// A tier move carries the object's checksum from source to target.  Fault
// injection on both ends: a source whose bytes went bad is withdrawn and not
// moved; a target whose bytes differ from what was sent (corrupted after the
// copy, before the commit) publishes nothing and the source stays.  Covers
// DRAM -> SSD in place (through the file) and staged, and SSD -> DRAM.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "umbp/common/checksum.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/backend/ssd_backend.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/pool/tier_transition.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/posix_engine.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kPage = 64 * 1024;

// Flip one byte of `path`'s file at `offset` through a fresh, buffered fd: the
// tier's own fd may be O_DIRECT, which refuses a one-byte write.
void FlipFileByte(int fd, uint64_t offset) {
  const int raw = ::open(("/proc/self/fd/" + std::to_string(fd)).c_str(), O_RDWR);
  ASSERT_GE(raw, 0);
  char c = 0;
  ASSERT_EQ(::pread(raw, &c, 1, static_cast<off_t>(offset)), 1);
  c ^= 0x01;
  ASSERT_EQ(::pwrite(raw, &c, 1, static_cast<off_t>(offset)), 1);
  ::fsync(raw);
  ::close(raw);
}

// A backend that corrupts the first byte of the slot it handed out last, after
// the bytes have landed and before its commit checks them.
template <class Base>
class CorruptOnCommit final : public Base {
 public:
  using Base::Base;
  bool corrupt = false;

  std::vector<AllocateResult> BatchAllocate(const std::vector<AllocateRequest>& reqs) override {
    auto out = Base::BatchAllocate(reqs);
    if (!out.empty()) last_ = out.front();
    return out;
  }
  std::vector<CommitResult> BatchCommit(const std::vector<CommitRequest>& reqs) override {
    if (corrupt && last_.outcome == AllocateOutcome::kSuccessAllocated) {
      if (last_.file_ref.IsFile()) {
        FlipFileByte(last_.file_ref.file_fd, last_.file_ref.file_offset);
      } else {
        const auto& page = last_.pages.front();
        static_cast<char*>(this->BufferRef(page.buffer_index).host_ptr)[page.page_index * kPage] ^=
            0x01;
      }
    }
    return Base::BatchCommit(reqs);
  }

 private:
  AllocateResult last_;
};

// Process-local refs only, as in test_ssd_backend: the SSD staging arena is
// host memory this process reads and writes directly.
class LocalOnlyRegistrar final : public MemoryRegistrar {
 public:
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
};

std::map<std::string, uint64_t> Events(const MediumBackend& backend) {
  std::map<std::string, uint64_t> out;
  for (const auto& m : backend.SampleMetrics()) {
    if (std::string(m.name) == MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL) {
      out[m.labels.at(0).second] = m.value;
    }
  }
  return out;
}

class TierMoveIntegrityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> counter{0};
    dir_ = fs::temp_directory_path() / ("umbp_tier_move_integrity_" + std::to_string(::getpid()) +
                                        "_" + std::to_string(counter.fetch_add(1)));
    fs::remove_all(dir_);
    files_.AddEngine(std::make_unique<LocalCopyEngine>());
    files_.AddEngine(std::make_unique<PosixEngine>());
    memory_only_.AddEngine(std::make_unique<LocalCopyEngine>());
  }
  void TearDown() override {
    if (ssd_ != nullptr) ssd_->Shutdown();
    registry_.reset();
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }

  SsdBackend::Config SsdConfig() const {
    SsdBackend::Config cfg;
    cfg.page_size = kPage;
    cfg.staging_pages = 8;
    cfg.read_lease_ttl = std::chrono::milliseconds{500};
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = dir_.string();
    cfg.ssd.ssd.capacity_bytes = 64ULL * 1024 * 1024;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
    cfg.ssd.ssd.verify_crc = ssd_record_crcs_;
    return cfg;
  }
  bool ssd_record_crcs_ = true;  // UMBP_SSD_VERIFY_CRC
  static PageBackend::OwnershipConfig DramConfig() {
    PageBackend::OwnershipConfig cfg;
    cfg.buffer_sizes = {8 * kPage};
    return cfg;
  }

  // One DRAM and one SSD backend in a registry; either may be a corrupting one.
  template <class Dram = PageBackend, class Ssd = SsdBackend>
  void Build(TransferEngine& engine) {
    auto dram = std::make_unique<Dram>(TierType::DRAM, kPage, DramConfig(), std::chrono::seconds{30},
                                       std::chrono::seconds{30});
    ASSERT_TRUE(dram->Init(&engine));
    auto ssd = std::make_unique<Ssd>(SsdConfig());
    ASSERT_TRUE(ssd->Init(&registrar_));
    dram_ = dram.get();
    ssd_ = ssd.get();
    registry_ = std::make_unique<BackendRegistry>();
    ASSERT_TRUE(registry_->Register("dram", std::move(dram)));
    ASSERT_TRUE(registry_->Register("ssd", std::move(ssd)));
    dram_id_ = registry_->BackendId(dram_);
    ssd_id_ = registry_->BackendId(ssd_);
  }

  static std::vector<char> Payload(char seed) {
    std::vector<char> v(10000);
    std::iota(v.begin(), v.end(), seed);
    return v;
  }

  // As a writer with checksums on puts it: with its checksum over the source.
  void Put(MediumBackend* backend, TransferEngine& engine, const std::string& key,
           const std::vector<char>& payload) {
    const auto slot = backend->BatchAllocate({AllocateRequest{key, payload.size()}})[0];
    ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
    TransferItem put;
    put.src = TransferRef::HostBytes(const_cast<char*>(payload.data()), payload.size());
    put.dst = backend->BufferRef(slot.pages[0].buffer_index);
    put.dst_offset = static_cast<uint64_t>(slot.pages[0].page_index) * kPage;
    put.size = payload.size();
    ASSERT_TRUE(engine.Transfer({put}, nullptr));
    const uint32_t checksum = ObjectChecksum(key, payload.data(), payload.size());
    ASSERT_TRUE(backend->BatchCommit({CommitRequest{slot.slot_id, key, checksum}})[0].success);
  }

  // The checksum a medium reports for `key` through a migration read.
  static std::optional<uint32_t> StoredChecksum(MediumBackend* backend, const std::string& key) {
    ResolvedEntry entry;
    if (!backend->AcquireMigrationRead(key, &entry, /*allow_file_ref=*/true)) return std::nullopt;
    backend->ReleaseMigrationRead(key);
    return entry.checksum;
  }

  fs::path dir_;
  LocalOnlyRegistrar registrar_;
  CompositeTransferEngine files_;        // memory + file: DRAM <-> SSD in place
  CompositeTransferEngine memory_only_;  // memory only: DRAM <-> SSD staged
  std::unique_ptr<BackendRegistry> registry_;
  MediumBackend* dram_ = nullptr;
  MediumBackend* ssd_ = nullptr;
  uint32_t dram_id_ = 0;
  uint32_t ssd_id_ = 0;
};

// The source's checksum arrives with its bytes, on both media and both ways.
TEST_F(TierMoveIntegrityTest, MovesCarryTheChecksum) {
  ASSERT_NO_FATAL_FAILURE(Build(files_));
  const auto payload = Payload(3);
  const uint32_t expected = ObjectChecksum("k", payload.data(), payload.size());
  ASSERT_NO_FATAL_FAILURE(Put(dram_, files_, "k", payload));
  EXPECT_EQ(StoredChecksum(dram_, "k"), expected);

  TierTransitionExecutor executor(registry_.get(), &files_);
  ASSERT_TRUE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
  // Written in place: before this change the record carried no CRC at all.
  EXPECT_EQ(StoredChecksum(ssd_, "k"), expected);
  ASSERT_TRUE(executor.Execute("k", ssd_id_, {dram_id_}, /*remove_source=*/true).success);
  EXPECT_EQ(StoredChecksum(dram_, "k"), expected);
  EXPECT_EQ(Events(*dram_)["checksum_commit_mismatch"], 0u);
  EXPECT_EQ(Events(*ssd_)["checksum_commit_mismatch"], 0u);
}

// The DRAM copy went bad before the move: it is withdrawn and nothing moves.
TEST_F(TierMoveIntegrityTest, BadSourceIsWithdrawnAndNotMoved) {
  ASSERT_NO_FATAL_FAILURE(Build(files_));
  ASSERT_NO_FATAL_FAILURE(Put(dram_, files_, "k", Payload(3)));
  ResolvedEntry where;
  ASSERT_TRUE(dram_->AcquireMigrationRead("k", &where, false));
  dram_->ReleaseMigrationRead("k");
  static_cast<char*>(dram_->BufferRef(where.pages[0].buffer_index)
                         .host_ptr)[where.pages[0].page_index * kPage + 17] ^= 0x10;

  TierTransitionExecutor executor(registry_.get(), &files_);
  const auto result = executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true);
  EXPECT_FALSE(result.success);
  EXPECT_FALSE(result.retryable);
  EXPECT_FALSE(ssd_->Contains("k"));
  EXPECT_FALSE(dram_->Contains("k"));
  EXPECT_EQ(Events(*dram_)["checksum_move_source_mismatch"], 1u);
}

// DRAM -> SSD through the file: the value read back differs from the source.
TEST_F(TierMoveIntegrityTest, BadInPlaceSsdTargetIsNotPublished) {
  ASSERT_NO_FATAL_FAILURE((Build<PageBackend, CorruptOnCommit<SsdBackend>>(files_)));
  auto* ssd = static_cast<CorruptOnCommit<SsdBackend>*>(ssd_);
  ASSERT_NO_FATAL_FAILURE(Put(dram_, files_, "k", Payload(3)));

  TierTransitionExecutor executor(registry_.get(), &files_);
  ssd->corrupt = true;
  const auto result = executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true);
  EXPECT_FALSE(result.success);
  EXPECT_TRUE(result.retryable);
  EXPECT_FALSE(ssd_->Contains("k"));
  EXPECT_TRUE(dram_->Contains("k"));  // the verified source stays
  EXPECT_EQ(Events(*ssd_)["checksum_commit_mismatch"], 1u);

  ssd->corrupt = false;
  EXPECT_TRUE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
}

// DRAM -> SSD through staging: the staged bytes differ from the source.
TEST_F(TierMoveIntegrityTest, BadStagedSsdTargetIsNotPublished) {
  ASSERT_NO_FATAL_FAILURE((Build<PageBackend, CorruptOnCommit<SsdBackend>>(memory_only_)));
  auto* ssd = static_cast<CorruptOnCommit<SsdBackend>*>(ssd_);
  ASSERT_NO_FATAL_FAILURE(Put(dram_, memory_only_, "k", Payload(3)));

  TierTransitionExecutor executor(registry_.get(), &memory_only_);
  ssd->corrupt = true;
  const auto result = executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true);
  EXPECT_FALSE(result.success);
  EXPECT_FALSE(ssd_->Contains("k"));
  EXPECT_TRUE(dram_->Contains("k"));
  EXPECT_EQ(Events(*ssd_)["checksum_commit_mismatch"], 1u);

  ssd->corrupt = false;
  EXPECT_TRUE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
}

// UMBP_SSD_VERIFY_CRC=0 turns off the SSD tier's own record CRCs, not the
// checks a writer asks for: a move that brings its checksum is still held to
// it, staged and in place alike.
TEST_F(TierMoveIntegrityTest, SsdRecordCrcsOffStillCheckAStagedMovesChecksum) {
  ssd_record_crcs_ = false;
  ASSERT_NO_FATAL_FAILURE((Build<PageBackend, CorruptOnCommit<SsdBackend>>(memory_only_)));
  auto* ssd = static_cast<CorruptOnCommit<SsdBackend>*>(ssd_);
  ASSERT_NO_FATAL_FAILURE(Put(dram_, memory_only_, "k", Payload(3)));
  TierTransitionExecutor executor(registry_.get(), &memory_only_);
  ssd->corrupt = true;
  EXPECT_FALSE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
  EXPECT_FALSE(ssd_->Contains("k"));
  EXPECT_TRUE(dram_->Contains("k"));
  EXPECT_EQ(Events(*ssd_)["checksum_commit_mismatch"], 1u);
  ssd->corrupt = false;
  EXPECT_TRUE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
}

TEST_F(TierMoveIntegrityTest, SsdRecordCrcsOffStillCheckAnInPlaceMovesChecksum) {
  ssd_record_crcs_ = false;
  ASSERT_NO_FATAL_FAILURE((Build<PageBackend, CorruptOnCommit<SsdBackend>>(files_)));
  auto* ssd = static_cast<CorruptOnCommit<SsdBackend>*>(ssd_);
  ASSERT_NO_FATAL_FAILURE(Put(dram_, files_, "k", Payload(3)));
  TierTransitionExecutor executor(registry_.get(), &files_);
  ssd->corrupt = true;
  EXPECT_FALSE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
  EXPECT_FALSE(ssd_->Contains("k"));
  EXPECT_TRUE(dram_->Contains("k"));
  EXPECT_EQ(Events(*ssd_)["checksum_commit_mismatch"], 1u);
  ssd->corrupt = false;
  EXPECT_TRUE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);
}

// SSD -> DRAM: the bytes that land in DRAM differ from the SSD record.
TEST_F(TierMoveIntegrityTest, BadDramTargetIsNotPublished) {
  ASSERT_NO_FATAL_FAILURE((Build<CorruptOnCommit<PageBackend>, SsdBackend>(files_)));
  auto* dram = static_cast<CorruptOnCommit<PageBackend>*>(dram_);
  ASSERT_NO_FATAL_FAILURE(Put(ssd_, files_, "k", Payload(3)));

  TierTransitionExecutor executor(registry_.get(), &files_);
  dram->corrupt = true;
  const auto result = executor.Execute("k", ssd_id_, {dram_id_}, /*remove_source=*/true);
  EXPECT_FALSE(result.success);
  EXPECT_FALSE(dram_->Contains("k"));
  EXPECT_TRUE(ssd_->Contains("k"));
  EXPECT_EQ(Events(*dram_)["checksum_commit_mismatch"], 1u);

  dram->corrupt = false;
  EXPECT_TRUE(executor.Execute("k", ssd_id_, {dram_id_}, /*remove_source=*/true).success);
}

// A record written in place now carries its CRC, so a later SSD read catches
// a flipped bit instead of serving it.
TEST_F(TierMoveIntegrityTest, InPlaceRecordIsVerifiedOnLaterReads) {
  ASSERT_NO_FATAL_FAILURE(Build(files_));
  ASSERT_NO_FATAL_FAILURE(Put(dram_, files_, "k", Payload(3)));
  TierTransitionExecutor executor(registry_.get(), &files_);
  ASSERT_TRUE(executor.Execute("k", dram_id_, {ssd_id_}, /*remove_source=*/true).success);

  ResolvedEntry where;
  ASSERT_TRUE(ssd_->AcquireMigrationRead("k", &where, /*allow_file_ref=*/true));
  ssd_->ReleaseMigrationRead("k");
  ASSERT_TRUE(where.file_ref.IsFile());
  ASSERT_NO_FATAL_FAILURE(FlipFileByte(where.file_ref.file_fd, where.file_ref.file_offset + 5));

  const auto got = ssd_->BatchResolve({"k"}, /*include_descs=*/false)[0];
  EXPECT_NE(EffectiveResolveOutcome(got), ResolveOutcome::kFound);
}

}  // namespace
}  // namespace mori::umbp
