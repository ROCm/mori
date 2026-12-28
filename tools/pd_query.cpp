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

// Read publisher-owned MoRI-IO counters without injecting code or polling a transfer.
// Build: c++ -std=c++17 -O2 -I. tools/pd_query.cpp -o pd_query
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "src/io/fabric/pd_shared.hpp"

namespace {
using namespace mori::io::fabric::pd;
namespace fs = std::filesystem;
constexpr Word kSecond = 1000000000;
constexpr Word kMax = (Word{1} << 53) - 1;

void Check(bool good, const char* reason) {
  if (!good) throw std::runtime_error(reason);
}

struct Mapping {
  const File* file;
  explicit Mapping(const fs::path& name) {
    int fd = open(name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    Check(fd >= 0, "cannot open publisher");
    struct stat s{};
    const bool ok = fstat(fd, &s) == 0 && S_ISREG(s.st_mode) && s.st_size == sizeof(File) &&
                    s.st_uid == geteuid() && s.st_nlink == 1 && (s.st_mode & 07777) == 0600;
    void* p = ok ? mmap(nullptr, sizeof(File), PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    Check(p != MAP_FAILED, "unavailable or unsafe publisher");
    file = static_cast<const File*>(p);
  }
  Mapping(const Mapping&) = delete;
  ~Mapping() { munmap(const_cast<File*>(file), sizeof(File)); }
};

struct Bucket {
  Word done{}, payload{}, failed{}, queued{}, sent{}, unknown{}, settled{};
};
using Group = std::array<Bucket, 4>;
struct Sample {
  Word pp = 2, first{}, end{};
  std::map<Word, Group> bins;
};
Word Count(const File& f) {
  Word n = f.attempts.load(std::memory_order_acquire);
  Check(n && n <= kCapacity && !f.skippedSessions.load() && !f.invalid.load(),
        "empty, incomplete or invalid publisher");
  return n;
}
Sample Read(const File& f, const std::string& run) {
  std::array<char, 32> label{};
  std::copy(run.begin(), run.end(), label.begin());
  Check(f.version.load(std::memory_order_acquire) == kFormat && f.run == label &&
            f.capacity == kCapacity,
        "unready, incompatible or wrong run");
  Check(f.before && f.before <= f.after && f.after - f.before <= 1000000 && f.unixNs >= kSecond &&
            f.unixNs < (Word{1} << 62),
        "bad clock anchor");
  auto second = [&](Word stamp) {
    Check(stamp >= f.after && stamp - f.after <= 86400 * kSecond, "bad publisher timestamp");
    return (stamp - f.before - (f.after - f.before) / 2 + f.unixNs) / kSecond;
  };

  // Take a conservative producer watermark *before* acquiring the slot count
  // again. Later reservations and future callbacks cannot backfill a sealed
  // second. A producer which goes quiet supplies no synthetic trailing zeros.
  Word seal = f.after;
  for (Word i = 0, n = Count(f); i < n; ++i)
    seal = std::max(seal, f.entries[i].returnedNs.load(std::memory_order_acquire));

  Sample out;
  out.first = second(f.after) + 1;
  std::set<Word> ids;
  for (Word i = 0, n = Count(f); i < n; ++i) {
    const Entry& e = f.entries[i];
    Word begin = e.beginNs.load(std::memory_order_acquire);
    Check(begin >= f.after, "reservation in progress or bad time");
    Word ret = e.returnedNs.load(std::memory_order_acquire);
    if (!ret) {
      // Do not touch mutable fields of a call in progress.
      seal = std::min(seal, begin);
      continue;
    }
    Word code = e.result.load(std::memory_order_acquire);
    Check(code <= Word(Result::Empty), "busy or invalid terminal state");
    auto outcome = static_cast<Result>(code);
    if (out.pp == 2) out.pp = e.src;
    Check(out.pp < 2 && out.pp == e.src && e.dst < 4 && ids.insert(e.uid).second,
          "invalid alias or duplicate producer UID");
    Check(begin <= ret && e.bytes <= kMax && Word(e.path) <= Word(Path::Sdma) &&
              bool(e.submittedNs) == (code <= Word(Result::Failed)) &&
              bool(e.submittedNs) == (e.path != Path::None),
          "inconsistent batch");
    if (e.submittedNs) {
      Check(e.submittedNs >= begin && e.submittedNs <= ret && e.segments && e.bytes,
            "invalid publication");
      auto& b = out.bins[second(e.submittedNs)][e.dst];
      Check(b.sent <= kMax - e.bytes, "submitted byte overflow");
      ++b.queued;
      b.sent += e.bytes;
    }
    if (outcome == Result::Pending) continue;  // finishedNs not yet safe to read
    Check(e.finishedNs >= (e.submittedNs ? e.submittedNs : begin), "early completion");
    auto& b = out.bins[second(e.finishedNs)][e.dst];
    if (e.submittedNs) ++b.settled;
    if (outcome == Result::Success) {
      Check(b.payload <= kMax - e.bytes, "completed byte overflow");
      ++b.done;
      b.payload += e.bytes;
    } else if (outcome == Result::Unknown) {
      ++b.unknown;
    } else if (outcome == Result::Empty) {
      Check(!e.bytes, "nonempty no-op");
    } else {
      ++b.failed;
    }
  }
  out.end = second(seal);
  Check(out.pp < 2, "producer not yet identified");
  Count(f);
  return out;
}

std::vector<fs::path> Publishers(const fs::path& dir) {
  struct stat s{};
  Check(lstat(dir.c_str(), &s) == 0 && S_ISDIR(s.st_mode) && s.st_uid == geteuid() &&
            (s.st_mode & 07777) == 0700,
        "need a private producer directory");
  std::vector<fs::path> names;
  for (const auto& item : fs::directory_iterator(dir)) {
    if (!item.path().filename().string().compare(0, 3, "pd-")) {
      Check(names.size() < 2, "unexpected extra prefill producer");
      names.push_back(item.path());
    }
  }
  Check(names.size() == 2, "expected exactly two prefill producers");
  std::sort(names.begin(), names.end());
  return names;
}

std::string Query(const fs::path& dir, const std::string& run) {
  Check(ValidRun(run), "invalid run");
  auto names = Publishers(dir);
  Mapping a(names[0]), b(names[1]);
  Sample pp[] = {Read(*a.file, run), Read(*b.file, run)};
  if (pp[0].pp == 1) std::swap(pp[0], pp[1]);
  Check(pp[0].pp == 0 && pp[1].pp == 1, "duplicate prefill rank");
  Word first = std::max(pp[0].first, pp[1].first), end = std::min(pp[0].end, pp[1].end);
  Check(first < end && end - first <= 7200 && end <= kMax / 1000000, "no usable common interval");
  std::ostringstream out;
  out << R"({"schema":1,"provider":"mori.io.fabric","run":")" << run
      << R"(","source":"P0","destination":"D0","senders":[0,1],"receivers":[0,1,2,3],)"
      << R"("period_us":1000000,"frames":[)";
  Word pending[2][4]{};
  auto account = [&](Word p, Word d, const Bucket& z) {
    auto& gauge = pending[p][d];
    Check(gauge + z.queued >= z.settled, "impossible pending count");
    gauge += z.queued;
    gauge -= z.settled;
    return gauge;
  };
  for (const auto& p : pp)
    for (const auto& [stamp, group] : p.bins) {
      if (stamp >= first) break;
      for (Word d = 0; d < 4; ++d) account(p.pp, d, group[d]);
    }
  for (Word stamp = first; stamp < end; ++stamp)
    for (auto& p : pp) {
      if (stamp != first || p.pp) out << ',';
      out << '[' << stamp * 1000000 << ',' << (stamp + 1) * 1000000 << ',' << p.pp << ",1000000,[";
      for (Word d = 0; d < 4; ++d) {
        if (d) out << ',';
        const auto& z = p.bins[stamp][d];
        out << '[' << d << ',' << z.done << ',' << z.payload << ',' << z.failed << ','
            << account(p.pp, d, z) << ',' << z.queued << ',' << z.sent << ',' << z.unknown << ']';
      }
      out << "]]";
    }
  Count(*a.file);
  Count(*b.file);
  Check(names == Publishers(dir), "producer files changed during query");
  return out.str() + "]}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 3, "usage: pd_query PRIVATE_DIRECTORY RUN");
    std::cout << Query(argv[1], argv[2]);
    return std::cout ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "MoRI-IO data unavailable: " << e.what() << '\n';
    return 1;
  }
}
