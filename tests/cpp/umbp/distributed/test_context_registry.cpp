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
#include <gtest/gtest.h>

#include <initializer_list>
#include <thread>

#include "umbp/distributed/pool/context_registry.h"

namespace mori::umbp {
namespace {

class ContextRetentionTest : public ::testing::Test {
 protected:
  using R = ContextResult;
  ContextRegistry::Clock::time_point now{};
  ContextRegistry registry{[this] { return now; }};
  LifetimeCapabilities caps = registry.Capabilities();
  ContextRevision a{caps.owner_epoch, "engine", "parent", 1};
  ContextRevision b{caps.owner_epoch, "engine", "child", 1};

  void ExpectReferences(std::initializer_list<const char*> active,
                        std::initializer_list<const char*> inactive) {
    for (auto key : active) EXPECT_TRUE(registry.IsReferenced(key)) << key;
    for (auto key : inactive) EXPECT_FALSE(registry.IsReferenced(key)) << key;
  }
};

TEST_F(ContextRetentionTest, SharedKeysAndReplacementAreBranchScoped) {
  EXPECT_EQ(registry.Replace(a, {"shared", "old"}, 80), R::kApplied);
  EXPECT_EQ(registry.Replace(b, {"shared", "child"}, 100), R::kApplied);
  ++a.revision;
  EXPECT_EQ(registry.Replace(a, {"new", "shared"}, 80), R::kApplied);
  ExpectReferences({"new", "child", "shared"}, {"old"});
  const auto last_snapshot = a;
  ++a.revision;
  EXPECT_EQ(registry.End(a), R::kApplied);
  ExpectReferences({"child", "shared"}, {"old", "new"});
  EXPECT_EQ(registry.End(a), R::kDuplicate);
  ExpectReferences({"child", "shared"}, {"old", "new"});
  EXPECT_EQ(registry.Replace(last_snapshot, {"new", "shared"}, 80), R::kStaleRevision);
  ++a.revision;
  EXPECT_EQ(registry.Replace(a, {"new", "shared"}, 80), R::kEnded);
  ExpectReferences({"child", "shared"}, {"old", "new"});
  ++b.revision;
  EXPECT_EQ(registry.End(b), R::kApplied);
  ExpectReferences({}, {"old", "new", "child", "shared"});
}

TEST_F(ContextRetentionTest, RetryDoesNotRenewAndConflictPreservesTheOriginal) {
  EXPECT_EQ(registry.Replace(a, {"a", "b"}, 10), R::kApplied);
  now += std::chrono::milliseconds(9);
  EXPECT_EQ(registry.Replace(a, {"b", "a", "a"}, 10), R::kDuplicate);
  EXPECT_EQ(registry.Replace(a, {"a", "b"}, 11), R::kConflict);
  EXPECT_EQ(registry.Replace(a, {"c"}, 10), R::kConflict);
  ExpectReferences({"a", "b"}, {"c"});
  now += std::chrono::milliseconds(1);
  ExpectReferences({}, {"a", "b", "c"});
  ++a.revision;
  EXPECT_EQ(registry.Replace(a, {"a"}, 10), R::kApplied);
  ++a.revision;
  EXPECT_EQ(registry.Replace(a, {}, 10), R::kApplied);
  ExpectReferences({}, {"a", "b"});
}

TEST_F(ContextRetentionTest, EndBeforeReplaceFencesLateMessages) {
  a.revision = 2;
  EXPECT_EQ(registry.End(a), R::kApplied);
  EXPECT_EQ(registry.End(a), R::kDuplicate);
  EXPECT_EQ(registry.Replace(a, {"a"}, 10), R::kConflict);
  --a.revision;
  EXPECT_EQ(registry.Replace(a, {"a"}, 10), R::kStaleRevision);
  a.revision = 3;
  EXPECT_EQ(registry.Replace(a, {"a"}, 10), R::kEnded);
  ExpectReferences({}, {"a"});
  auto reopened = a;
  reopened.branch = "parent-2";
  reopened.revision = 1;
  EXPECT_EQ(registry.Replace(reopened, {"new"}, 10), R::kApplied);
  a.adapter_epoch = "restarted";
  EXPECT_EQ(registry.Replace(a, {"a"}, 10), R::kApplied);
}

TEST_F(ContextRetentionTest, SharedDeadlinesSurviveReplacementExpiryAndEnd) {
  ASSERT_EQ(registry.Replace(a, {"shared"}, 20), R::kApplied);
  ASSERT_EQ(registry.Replace(b, {"shared"}, 20), R::kApplied);
  ++a.revision;
  ASSERT_EQ(registry.Replace(a, {"a"}, 30), R::kApplied);
  now += std::chrono::milliseconds(19);
  ExpectReferences({"a", "shared"}, {});
  ++b.revision;
  ASSERT_EQ(registry.Replace(b, {"a", "shared"}, 5), R::kApplied);
  now += std::chrono::milliseconds(5);
  ExpectReferences({"a"}, {"shared"});
  ++b.revision;
  EXPECT_EQ(registry.End(b), R::kApplied);
  ExpectReferences({"a"}, {"shared"});
}

TEST_F(ContextRetentionTest, NewerFullSnapshotRenewsPastTheOriginalDeadline) {
  ASSERT_EQ(registry.Replace(a, {"shared", "old"}, 10), R::kApplied);
  now += std::chrono::milliseconds(9);
  ++a.revision;
  ASSERT_EQ(registry.Replace(a, {"shared", "new"}, 10), R::kApplied);
  now += std::chrono::milliseconds(1);
  ExpectReferences({"shared", "new"}, {"old"});
  now += std::chrono::milliseconds(9);
  ExpectReferences({}, {"old", "shared", "new"});
}

TEST_F(ContextRetentionTest, InvalidOrOversizedReplacementLeavesOldRevisionIntact) {
  EXPECT_EQ(registry.Replace(a, {"first"}, 60), R::kApplied);
  ++a.revision;
  EXPECT_EQ(registry.Replace(a, {""}, 10), R::kInvalid);
  EXPECT_EQ(registry.Replace(a, {"next"}, 0), R::kInvalid);
  EXPECT_EQ(registry.Replace(a, {"next"}, caps.max_lease_ms + 1), R::kLimit);
  EXPECT_EQ(registry.Replace(a, {std::string(caps.max_bytes + 1, 'x')}, 10), R::kLimit);
  EXPECT_EQ(registry.Replace(a, std::vector<std::string>(caps.max_keys + 1, "k"), 10), R::kLimit);
  ExpectReferences({"first"}, {"next", "k"});
  EXPECT_EQ(registry.Replace(a, {"next"}, 10), R::kApplied);
}

TEST_F(ContextRetentionTest, EpochRotationKeepsLiveBranchesAndBoundsReplayState) {
  EXPECT_EQ(registry.Replace(a, {"live"}, caps.max_lease_ms), R::kApplied);
  for (uint32_t i = 1; i < caps.max_branches; ++i) {
    b.branch = std::to_string(i);
    ASSERT_EQ(registry.End(b), R::kApplied);
  }
  ContextRevision reclaimed = b;
  b.branch = "extra";
  EXPECT_EQ(registry.End(b), R::kLimit);
  now += std::chrono::minutes(2);
  b.owner_epoch = registry.Capabilities().owner_epoch;
  EXPECT_NE(b.owner_epoch, a.owner_epoch);
  EXPECT_EQ(registry.End(b), R::kApplied);
  EXPECT_EQ(registry.End(reclaimed), R::kStaleEpoch);
  ++reclaimed.revision;
  EXPECT_EQ(registry.Replace(reclaimed, {"resurrect"}, 10), R::kStaleEpoch);
  ExpectReferences({"live"}, {"resurrect"});
  ++a.revision;
  EXPECT_EQ(registry.Replace(a, {"renewed"}, 100), R::kApplied);
}

TEST_F(ContextRetentionTest, FullLeaseStartsWhenTheSnapshotIsPublished) {
  using namespace std::chrono_literals;
  bool delay_publication = false;
  ContextRegistry owner([&] {
    const auto sample = now;
    if (delay_publication) {
      now += 12ms;  // elapse between validation and publication, without a wall-clock race
      delay_publication = false;
    }
    return sample;
  });
  const auto old = owner.Capabilities();
  for (uint32_t i = 0; i < old.max_branches; ++i) {
    ContextRevision expired{old.owner_epoch, "engine", std::to_string(i), 1};
    ASSERT_EQ(owner.Replace(expired, {"shared"}, 1), R::kApplied);
  }
  now += 3min;
  a.owner_epoch = owner.Capabilities().owner_epoch;
  for (int revision : {1, 2}) {
    SCOPED_TRACE(revision);
    a.revision = revision;
    delay_publication = true;
    ASSERT_EQ(owner.Replace(a, {"key", "shared"}, 5), R::kApplied);
    now += 4ms;
    EXPECT_TRUE(owner.IsReferenced("key"));
    EXPECT_TRUE(owner.IsReferenced("shared"));
    EXPECT_EQ(owner.Replace(a, {"shared", "key"}, 5), R::kDuplicate);
    now += 1ms;
    EXPECT_FALSE(owner.IsReferenced("key"));
    EXPECT_FALSE(owner.IsReferenced("shared"));
  }
}

TEST_F(ContextRetentionTest, AdmissionAndReplayWindowsAreIndependent) {
  using namespace std::chrono_literals;
  ContextRegistry owner([this] { return now; }, 7ms, 23ms);
  a.owner_epoch = owner.Capabilities().owner_epoch;
  ASSERT_EQ(owner.Replace(a, {"key"}, 1), R::kApplied);
  now += 6ms;
  EXPECT_EQ(owner.Capabilities().owner_epoch, a.owner_epoch);
  now += 1ms;
  EXPECT_NE(owner.Capabilities().owner_epoch, a.owner_epoch);
  b.owner_epoch = a.owner_epoch;
  EXPECT_EQ(owner.End(b), R::kStaleEpoch);
  now += 16ms;
  ++a.revision;
  EXPECT_EQ(owner.Replace(a, {"key"}, 1), R::kApplied);
  now += 24ms;
  ++a.revision;
  EXPECT_EQ(owner.Replace(a, {"key"}, 1), R::kStaleEpoch);
}

TEST_F(ContextRetentionTest, ClearInvalidatesOldEpochAndConcurrentUpdatesKeepHighestRevision) {
  auto update = [&](uint64_t rev) {
    auto id = a;
    id.revision = rev;
    registry.Replace(id, {std::to_string(rev)}, 100);
  };
  std::thread older(update, 1);
  std::thread newer(update, 2);
  older.join();
  newer.join();
  ExpectReferences({"2"}, {"1"});
  registry.Reset();
  ExpectReferences({}, {"1", "2"});
  EXPECT_EQ(registry.Replace(a, {"stale"}, 100), R::kStaleEpoch);
  a.owner_epoch = registry.Capabilities().owner_epoch;
  EXPECT_EQ(registry.Replace(a, {"new"}, 100), R::kApplied);
}
}  // namespace
}  // namespace mori::umbp
