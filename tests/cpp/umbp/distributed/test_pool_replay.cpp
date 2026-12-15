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

// PoolReplay: UMBP's pool code played on a clock the test moves, with no
// payload and no thread, over a DRAM tier and the segment-log SSD tier.
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "umbp/sim/pool_replay.h"

namespace mori::umbp {
namespace {

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * kKiB;
constexpr uint64_t kObject = 256 * kKiB;  // four pages

// DRAM takes 32 objects; the SSD's segments are capacity / 8.
PoolReplay::Config TwoTiers(uint64_t dram_bytes = 8 * kMiB, uint64_t ssd_bytes = 32 * kMiB) {
  PoolReplay::Config config;
  config.tiers = {{"dram", TierType::DRAM, dram_bytes}, {"ssd", TierType::SSD, ssd_bytes}};
  return config;
}

std::string Key(int i) {
  char name[32];
  std::snprintf(name, sizeof(name), "key-%05d", i);
  return name;
}

std::vector<std::string> Keys(int from, int to) {
  std::vector<std::string> keys;
  for (int i = from; i < to; ++i) keys.push_back(Key(i));
  return keys;
}

size_t Threads() {
  const std::filesystem::directory_iterator tasks("/proc/self/task");
  return static_cast<size_t>(std::distance(begin(tasks), end(tasks)));
}

google::protobuf::Struct Parsed(const std::string& json) {
  google::protobuf::Struct document;
  EXPECT_TRUE(google::protobuf::util::JsonStringToMessage(json, &document).ok()) << json;
  return document;
}

// The state document with the keys of every object in one order: the text
// PoolRules::StateJson() writes has them in an order that is not kept.
std::string Canonical(const std::string& json) {
  std::string out;
  google::protobuf::io::StringOutputStream stream(&out);
  google::protobuf::io::CodedOutputStream coded(&stream);
  coded.SetSerializationDeterministic(true);
  Parsed(json).SerializeToCodedStream(&coded);
  return out;
}

// state["pools"]["kv"]["classes"][tag][path...]: a counter of one class.
double Class(const PoolReplay& replay, int tag, std::vector<std::string> path) {
  path.insert(path.begin(), {"kv", "classes", std::to_string(tag)});
  const google::protobuf::Struct state = Parsed(replay.State());
  const google::protobuf::Value* value = &state.fields().at("pools");
  for (const std::string& name : path) {
    const auto& fields = value->struct_value().fields();
    if (fields.count(name) == 0) return 0;
    value = &fields.at(name);
  }
  return value->number_value();
}

// One object a second: 50 MiB through 8 MiB of DRAM and 32 MiB of SSD.
TEST(PoolReplay, FillsAndEvictsThroughBothTiers) {
  const size_t threads = Threads();
  PoolReplay replay(TwoTiers());
  EXPECT_EQ(Threads(), threads) << "making the store started a thread";
  for (int i = 0; i < 200; ++i) {
    replay.SetTime(i);
    ASSERT_EQ(replay.Put({Key(i)}, {kObject}, "kv"), std::vector<int>{PoolReplay::kStored});
    replay.Settle();
  }
  EXPECT_EQ(replay.Now(), 199.0);

  const auto usage = replay.Usage();
  ASSERT_EQ(usage.size(), 2u);
  EXPECT_EQ(usage[0].name, "dram");
  EXPECT_EQ(usage[0].capacity_bytes, 8 * kMiB);
  EXPECT_EQ(usage[1].capacity_bytes, 32 * kMiB);
  for (const auto& tier : usage) {
    EXPECT_LT(tier.used_bytes, 0.95 * static_cast<double>(tier.capacity_bytes)) << tier.name;
    EXPECT_GT(tier.used_bytes, 0.80 * static_cast<double>(tier.capacity_bytes)) << tier.name;
  }

  // The oldest keys are gone, the next are on the SSD, the newest in DRAM.
  const auto where = replay.Where(Keys(0, 200));
  const auto count = [&where](int tier) { return std::count(where.begin(), where.end(), tier); };
  EXPECT_GT(count(-1), 0);
  EXPECT_GT(count(1), 0);
  EXPECT_GT(count(0), 0);
  const auto depth = [](int tier) { return tier < 0 ? 2 : tier; };  // gone, SSD, DRAM
  EXPECT_TRUE(std::is_sorted(where.begin(), where.end(),
                             [&depth](int a, int b) { return depth(a) > depth(b); }));
  EXPECT_EQ(replay.ExistsPrefix(Keys(0, 200)), 0u);
  EXPECT_EQ(replay.ExistsPrefix(Keys(static_cast<int>(count(-1)), 200)),
            static_cast<size_t>(200 - count(-1)));

  // Every key left DRAM by a write to the SSD, and the SSD dropped the rest.
  EXPECT_EQ(Class(replay, 0, {"admitted"}), 200);
  EXPECT_EQ(Class(replay, 0, {"demoted"}), static_cast<double>(count(1) + count(-1)));
  EXPECT_EQ(Class(replay, 0, {"dropped"}), static_cast<double>(count(-1)));
  EXPECT_EQ(Class(replay, 0, {"live", "DRAM", "keys"}), static_cast<double>(count(0)));
  EXPECT_EQ(Class(replay, 0, {"live", "SSD", "bytes"}), static_cast<double>(count(1) * kObject));

  // A read is served by the tier that holds the key and counted for its class.
  EXPECT_EQ(replay.Read(Keys(0, 200)), where);
  EXPECT_EQ(Class(replay, 0, {"reads_by_tier", "DRAM"}), static_cast<double>(count(0)));
  EXPECT_EQ(Class(replay, 0, {"reads_by_tier", "SSD"}), static_cast<double>(count(1)));
  EXPECT_EQ(Threads(), threads) << "the store started a thread";
}

// Puts `keys` one at a time, with the background work after each: every key
// enters DRAM and pushes out the least recent ones there.
void PutEach(PoolReplay* replay, const std::vector<std::string>& keys, uint32_t tag) {
  for (const auto& key : keys) {
    ASSERT_EQ(replay->Put({key}, {kObject}, "kv", {tag}), std::vector<int>{PoolReplay::kStored});
    replay->Settle();
  }
}

// retain_s is decided on the replay's clock, by the table in force when the
// key leaves its tier.
TEST(PoolReplay, RetainSFollowsTheReplayClock) {
  PoolReplay replay(TwoTiers(8 * kMiB, 128 * kMiB));
  const auto first = Keys(1000, 1008), second = Keys(2000, 2008), third = Keys(3000, 3008);

  // No table: evicted after a minute idle, the keys are written to the SSD.
  PutEach(&replay, first, 2);
  replay.SetTime(60);
  PutEach(&replay, Keys(0, 40), 0);
  EXPECT_EQ(replay.Where(first), std::vector<int>(8, 1));

  // retain_s 30, and ten seconds idle: still written to the SSD.
  replay.SetRules("kv", R"({"rules": {"2": {"retain_s": 30}}})");
  PutEach(&replay, second, 2);
  replay.SetTime(70);
  PutEach(&replay, Keys(40, 80), 0);
  EXPECT_EQ(replay.Where(second), std::vector<int>(8, 1));
  EXPECT_EQ(Class(replay, 2, {"dropped"}), 0);

  // A minute idle under the same table: dropped where DRAM evicts them.
  PutEach(&replay, third, 2);
  replay.SetTime(130);
  PutEach(&replay, Keys(80, 120), 0);
  EXPECT_EQ(replay.Where(third), std::vector<int>(8, -1));
  EXPECT_EQ(Class(replay, 2, {"demoted"}), 16);
  EXPECT_EQ(Class(replay, 2, {"dropped"}), 8);
}

struct Played {
  std::string state;
  std::vector<int> reads;
  std::vector<uint64_t> used;
};

// 400 turns of 40 conversations: a turn reads its conversation's chain, puts
// again what was dropped and adds three keys, in three classes.  The puts go
// two at a time: a put never evicts, so a batch has to fit the room the
// background work left.
Played Play(PoolReplay* replay) {
  Played out;
  replay->SetRules("kv", R"({"rules": {"1": {"weight": 4}, "2": {"retain_s": 20}}})");
  std::mt19937 random(20261215);
  std::vector<std::vector<std::string>> chains(40);
  for (int turn = 0; turn < 400; ++turn) {
    replay->SetTime(turn * 0.5);
    const size_t conversation = random() % chains.size();
    auto& chain = chains[conversation];
    std::vector<std::string> put;
    const auto read = replay->Read(chain);
    for (size_t i = 0; i < read.size(); ++i) {
      if (read[i] < 0) put.push_back(chain[i]);
    }
    out.reads.insert(out.reads.end(), read.begin(), read.end());
    for (int i = 0; i < 3; ++i) {
      chain.push_back("c" + std::to_string(conversation) + "/" + std::to_string(chain.size()));
      put.push_back(chain.back());
    }
    for (size_t i = 0; i < put.size(); i += 2) {
      const std::vector<std::string> two(put.begin() + i,
                                         put.begin() + std::min(i + 2, put.size()));
      std::vector<uint32_t> tags;
      for (const auto& key : two) tags.push_back(static_cast<uint32_t>(key.back() % 3));
      replay->Put(two, {kObject}, "kv", tags);
      replay->Settle();
    }
  }
  out.state = Canonical(replay->State());
  for (const auto& tier : replay->Usage()) out.used.push_back(tier.used_bytes);
  return out;
}

// Two stores played alike agree to the last counter; they live side by side
// with a third of another size, which does not.
TEST(PoolReplay, TwoPlaysAgree) {
  PoolReplay one(TwoTiers()), two(TwoTiers()), smaller(TwoTiers(4 * kMiB, 16 * kMiB));
  const Played first = Play(&one);
  const Played other = Play(&smaller);
  const Played second = Play(&two);
  EXPECT_EQ(first.state, second.state);
  EXPECT_EQ(first.reads, second.reads);
  EXPECT_EQ(first.used, second.used);
  EXPECT_NE(first.state, other.state);
  // The play turned both tiers over.
  EXPECT_GT(std::count(first.reads.begin(), first.reads.end(), 1), 100);
  EXPECT_GT(std::count(first.reads.begin(), first.reads.end(), -1), 100);
  EXPECT_GT(Class(one, 0, {"dropped"}), 100);
}

// The SSD frees a segment at a time, in the order of its segments' last use:
// one read keeps a whole segment, and the next one goes whole.
TEST(PoolReplay, SsdEvictsBySegment) {
  PoolReplay::Config config = TwoTiers();
  config.ssd_segment_bytes = 4 * kMiB;
  PoolReplay replay(config);
  const auto put_on_ssd = [&replay](int i) {
    return replay.Put({Key(i)}, {kObject}, "", {0}, {}, "ssd").front();
  };
  const auto used = [&replay] { return replay.Usage()[1].used_bytes; };
  ASSERT_EQ(put_on_ssd(0), PoolReplay::kStored);
  const uint64_t record = used();  // the object and its record header
  const int per_segment = static_cast<int>(4 * kMiB / record);
  ASSERT_GT(per_segment, 4);

  // Up to just under the high watermark: nothing to evict yet.
  const auto high = static_cast<uint64_t>(0.95 * 32 * kMiB);
  int keys = 1;
  while (used() + 2 * record < high) ASSERT_EQ(put_on_ssd(keys++), PoolReplay::kStored);
  ASSERT_GT(keys, 4 * per_segment);
  EXPECT_EQ(replay.Settle(), 0u);

  ASSERT_EQ(replay.Read({Key(0)}), std::vector<int>{1});  // the first segment is in use again
  const uint64_t before = used() + 2 * record;
  ASSERT_EQ(put_on_ssd(keys++), PoolReplay::kStored);
  ASSERT_EQ(put_on_ssd(keys++), PoolReplay::kStored);
  EXPECT_EQ(replay.Settle(), static_cast<size_t>(per_segment));

  const auto where = replay.Where(Keys(0, keys));
  for (int i = 0; i < keys; ++i) {
    const bool second_segment = i >= per_segment && i < 2 * per_segment;
    EXPECT_EQ(where[i], second_segment ? -1 : 1) << "key " << i;
  }
  EXPECT_EQ(before - used(), per_segment * record);
}

TEST(PoolReplay, PutAnswersAndRejectedInput) {
  PoolReplay replay(TwoTiers());
  replay.SetRules("kv", R"({"rules": {"9": {"admit": false}}})");
  EXPECT_EQ(replay.Put({"a", "b", "a", "big"}, {kObject, kObject, kObject, 64 * kMiB}, "kv",
                       {0, 9, 0, 0}),
            (std::vector<int>{PoolReplay::kStored, PoolReplay::kDeclined, PoolReplay::kAlreadyThere,
                              PoolReplay::kNotStored}));
  EXPECT_EQ(replay.Put({"a"}, {kObject}, "kv"), std::vector<int>{PoolReplay::kAlreadyThere});
  EXPECT_EQ(replay.Put({"cold"}, {kObject}, "kv", {0}, {}, "ssd"),
            std::vector<int>{PoolReplay::kStored});
  EXPECT_EQ(replay.Where({"a", "cold", "b"}), (std::vector<int>{0, 1, -1}));
  EXPECT_EQ(replay.Retag("kv", {"a", "b"}, {5}), 1u);
  EXPECT_EQ(Class(replay, 5, {"live", "DRAM", "keys"}), 1);
  EXPECT_EQ(replay.Remove({"a", "b"}), 1u);
  EXPECT_EQ(replay.Where({"a"}), std::vector<int>{-1});

  replay.SetTime(5);
  replay.SetTime(3);  // time does not go back
  EXPECT_EQ(replay.Now(), 5.0);
  // What a read staged from the SSD holds the key until the reaper has run.
  EXPECT_EQ(replay.Read({"cold"}), std::vector<int>{1});
  EXPECT_EQ(replay.Remove({"cold"}), 0u);
  replay.SetTime(6);
  EXPECT_EQ(replay.Remove({"cold"}), 1u);

  // Lower watermarks take effect at the next Settle.
  replay.Put(Keys(0, 24), {kObject});
  EXPECT_EQ(replay.Settle(), 0u);
  replay.SetWatermarks("dram", 0.5, 0.25);
  EXPECT_GT(replay.Settle(), 0u);
  EXPECT_LE(replay.Usage()[0].used_bytes, 2 * kMiB);

  EXPECT_THROW(replay.SetRules("kv", R"({"rules": {"1": {"weight": 0}}})"), std::invalid_argument);
  EXPECT_THROW(replay.SetWatermarks("dram", 0.5, 0.9), std::invalid_argument);
  EXPECT_THROW(replay.SetWatermarks("tape", 0.9, 0.5), std::invalid_argument);
  EXPECT_THROW(replay.Put({"x"}, {kObject}, "", {0}, {}, "tape"), std::invalid_argument);
  EXPECT_THROW(replay.Put({"x", "y"}, {kObject, kObject, kObject}), std::invalid_argument);
  EXPECT_THROW(PoolReplay(PoolReplay::Config{}), std::invalid_argument);
  PoolReplay::Config odd = TwoTiers();
  odd.ssd_segment_bytes = 1000;  // not a multiple of the record alignment
  EXPECT_THROW(PoolReplay{odd}, std::invalid_argument);
}

}  // namespace
}  // namespace mori::umbp
