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
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <thread>
#include <vector>

#include "umbp/storage/io/storage_io_driver.h"

namespace {

using namespace mori::umbp;

void Check(bool ok, const char* message) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", message);
  std::abort();
}

void TestReadWait(const std::vector<int>& wait_errors, int expected_error) {
  // Each real CQ wait releases exactly one read. The writer cannot make
  // either request complete during the injected syscall errors.
  std::array<std::promise<bool>, 2> allow_write;
  std::array<std::future<bool>, 2> write_ready = {allow_write[0].get_future(),
                                                 allow_write[1].get_future()};
  size_t waits = 0;
  size_t released = 0;
  auto driver = CreateIoUringStorageIoDriverForTest(8, 0, [&](uint32_t&, uint32_t wait) {
    if (wait == 0) return 0;
    if (waits < wait_errors.size()) return wait_errors[waits++];
    if (released < allow_write.size()) allow_write[released++].set_value(true);
    return 0;
  });
  Check(driver->Capabilities().native_async, "native io_uring ring must be available");

  std::array<std::array<int, 2>, 2> pipes;
  for (auto& pipe : pipes) Check(::pipe(pipe.data()) == 0, "pipe creation failed");
  const std::array<char, 2> payload{'a', 'b'};
  std::thread writer([&] {
    for (size_t i = 0; i < pipes.size(); ++i) {
      if (write_ready[i].get()) {
        Check(::write(pipes[i][1], &payload[i], 1) == 1, "pipe write failed");
      }
    }
  });

  std::array<char, 2> actual{};
  const IoStatus status = driver->ReadBatch(
      {{pipes[0][0], &actual[0], 1, 0}, {pipes[1][0], &actual[1], 1, 0}});
  // If the driver returned early, stop the writer without dropping the read
  // buffers or starting another batch on the ring.
  const size_t released_at_return = released;
  const bool read_all = released_at_return == allow_write.size() && actual == payload;
  for (; released < allow_write.size(); ++released) allow_write[released].set_value(false);
  writer.join();
  Check(released_at_return == allow_write.size(), "read returned before draining both CQEs");
  Check(waits == wait_errors.size(), "read did not go through the requested waits");
  Check(status.ok() == (expected_error == 0) && status.os_errno() == expected_error,
        "read wait returned the wrong status");
  Check(read_all, "accepted reads did not finish before ReadBatch returned");
  for (const auto& pipe : pipes) {
    ::close(pipe[0]);
    ::close(pipe[1]);
  }

  FILE* file = std::tmpfile();
  Check(file != nullptr, "temporary file creation failed");
  const int fd = ::fileno(file);
  const std::array<char, 2> next_payload{'c', 'd'};
  Check(::write(fd, next_payload.data(), next_payload.size()) ==
            static_cast<ssize_t>(next_payload.size()),
        "temporary file write failed");
  actual.fill(0);
  Check(driver->ReadBatch({{fd, &actual[0], 1, 0}, {fd, &actual[1], 1, 1}}).ok(),
        "next batch failed on the same io_uring driver");
  Check(actual == next_payload, "next batch did not return its own bytes");
  std::fclose(file);
}

void TestPartialSubmission(int expected_error) {
  size_t submissions = 0;
  auto driver = CreateIoUringStorageIoDriverForTest(
      8, 0, [&](uint32_t& submit, uint32_t) {
        if (submit == 0) return 0;
        ++submissions;
        if (submissions == 1) submit = 1;
        return submissions == 2 ? expected_error : 0;
      });
  FILE* file = std::tmpfile();
  Check(file != nullptr, "temporary file creation failed");
  const int fd = ::fileno(file);
  const std::array<char, 4> payload{'a', 'b', 'c', 'd'};
  Check(::write(fd, payload.data(), payload.size()) == static_cast<ssize_t>(payload.size()),
        "temporary file write failed");

  std::array<char, 2> actual{};
  const IoStatus status = driver->ReadBatch({{fd, &actual[0], 1, 0}, {fd, &actual[1], 1, 1}});
  Check(submissions == 2, "short submission did not separate queued from accepted SQEs");
  Check(status.ok() == (expected_error == 0) && status.os_errno() == expected_error,
        "submission returned the wrong status");
  Check(actual[0] == payload[0], "the accepted read did not finish");
  const char second = expected_error == 0 ? payload[1] : 0;
  Check(actual[1] == second, "the unaccepted SQE was not handled according to submission status");

  actual.fill(0);
  Check(driver->ReadBatch({{fd, &actual[0], 1, 2}, {fd, &actual[1], 1, 3}}).ok(),
        "next batch failed after a short submission");
  Check(actual[0] == payload[2] && actual[1] == payload[3],
        "next batch did not return its own bytes after a short submission");
  std::fclose(file);
}

}  // namespace

int main() {
  if (!CreateIoUringStorageIoDriverForTest(8, 0)->Capabilities().native_async) {
    std::puts("SKIPPED (native io_uring unavailable)");
    return 77;
  }
  TestReadWait({EINTR, EINTR}, 0);
  std::puts("read wait retries interruptions and preserves the ring");
  TestReadWait({EIO, EINTR}, EIO);
  std::puts("failed read wait drains all accepted reads and preserves the ring");
  TestPartialSubmission(0);
  TestPartialSubmission(EIO);
  std::puts("short submissions resume or drain accepted reads before ring reuse");
}
