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
#include "umbp/local/tiers/segment/segment_writer.h"

#include <cstddef>

#include "umbp/common/ssd_perf.h"

namespace mori::umbp::segment {

void Writer::Build(const std::string& key, const void* data, size_t size,
                   PreparedRecord* out) const {
  if (!out) return;

  out->crc_valid = compute_crc_;
  out->crc32 = compute_crc_ ? ComputeRecordCrc32(key, data, size) : 0;

  RecordHeader hdr;
  hdr.magic = kRecordMagic;
  hdr.version = kRecordVersion;
  hdr.flags = kFlagCommitted | (compute_crc_ ? 0 : kFlagNoCrc);
  hdr.key_len = static_cast<uint32_t>(key.size());
  hdr.value_size = static_cast<uint32_t>(size);
  hdr.crc32 = out->crc32;
  hdr.generation = 0;  // stamped by Reserve, which allocates the generation

  // v3 layout: [header|key|pad] [value|pad], both parts alignment multiples, so
  // the value lands on an aligned offset and the next record starts aligned.
  // The whole blocks of a value in an aligned buffer go to the device straight
  // from that buffer (see RecordWriteOp), so only the prefix and the value's
  // last, partial block are assembled here.  A value in a misaligned buffer is
  // copied whole: direct I/O could not write from it.  The padding of both
  // parts is zeroed, so no heap contents reach the device.
  const size_t prefix = static_cast<size_t>(PrefixBytes(key.size()));
  const size_t used = sizeof(hdr) + key.size();
  const size_t direct = DirectIoAlignedPrefix(data, size);
  const size_t rest = size - direct;
  out->direct = direct > 0 ? data : nullptr;
  out->direct_size = direct;
  out->prefix_size = prefix;
  out->record.Resize(prefix + static_cast<size_t>(PaddedValueBytes(rest)));
  char* record = out->record.data();
  std::memcpy(record, &hdr, sizeof(hdr));
  std::memcpy(record + sizeof(hdr), key.data(), key.size());
  std::memset(record + used, 0, prefix - used);
  std::memcpy(record + prefix, static_cast<const char*>(data) + direct, rest);
  std::memset(record + prefix + rest, 0, out->record.size() - prefix - rest);
}

void Writer::BuildPrefix(const std::string& key, size_t size, PreparedRecord* out) const {
  if (!out) return;
  out->crc_valid = false;
  out->crc32 = 0;

  RecordHeader hdr;
  hdr.magic = kRecordMagic;
  hdr.version = kRecordVersion;
  hdr.flags = kFlagNoCrc;
  hdr.key_len = static_cast<uint32_t>(key.size());
  hdr.value_size = static_cast<uint32_t>(size);

  const size_t used = sizeof(hdr) + key.size();
  out->record.Resize(static_cast<size_t>(PrefixBytes(key.size())));
  out->direct = nullptr;
  out->direct_size = 0;
  out->prefix_size = out->record.size();
  std::memcpy(out->record.data(), &hdr, sizeof(hdr));
  std::memcpy(out->record.data() + sizeof(hdr), key.data(), key.size());
  std::memset(out->record.data() + used, 0, out->record.size() - used);
}

bool Writer::Reserve(const std::string& key, size_t size, Meta* segment_meta, Index& index,
                     PreparedRecord* out, std::optional<uint64_t> at) const {
  if (!segment_meta || !out) return false;
  if (out->record.size() < sizeof(RecordHeader)) return false;  // Build() not run

  if (!index.PrepareWrite(key, size, key.size(), out->crc32, segment_meta, &out->reservation,
                          out->crc_valid, at))
    return false;

  // Patch the one header field the reservation produces, in place, instead of
  // rebuilding the whole record.
  const uint64_t generation = out->reservation.meta.generation;
  std::memcpy(out->record.data() + offsetof(RecordHeader, generation), &generation,
              sizeof(generation));
  return true;
}

bool Writer::Prepare(const std::string& key, const void* data, size_t size, Meta* segment_meta,
                     Index& index, PreparedRecord* out) const {
  if (!segment_meta || !out) return false;
  Build(key, data, size, out);
  return Reserve(key, size, segment_meta, index, out);
}

namespace {

// The write of what Build or BuildPrefix assembled.  padded_size(), not size():
// under O_DIRECT every length must be an alignment multiple.  Both already
// sized `record` to one, so these agree — the explicit call documents the
// requirement.  With no direct part, `record` goes out as it is.  With one, the
// record on disk is `record`'s prefix, the caller's whole blocks and the rest
// of `record` (the value's last block, or nothing), written in file order as
// one op.
IoWriteOp RecordWriteOp(int fd, const PreparedRecord& pr) {
  IoWriteOp op{fd, pr.record.data(), pr.record.padded_size(), pr.reservation.record_offset};
  if (pr.direct_size == 0) return op;
  op.head = pr.record.data();
  op.head_size = pr.prefix_size;
  op.data = pr.direct;
  op.size = pr.direct_size;
  op.tail = pr.record.data() + pr.prefix_size;
  op.tail_size = pr.record.padded_size() - pr.prefix_size;
  return op;
}

}  // namespace

IoStatus Writer::WriteRecord(int fd, const PreparedRecord& pr, bool should_sync,
                             double* sync_ms_out) const {
  const IoWriteOp op = RecordWriteOp(fd, pr);
  IoStatus status = op.head_size > 0 ? io_driver_.WriteBatch({op})
                                     : io_driver_.WriteAt(fd, op.data, op.size, op.offset);
  if (!status.ok()) return status;
  if (!should_sync) return IoStatus::Ok();
  const auto t_sync = ssdperf::Now();
  status = io_driver_.Sync(fd);
  if (sync_ms_out) *sync_ms_out += ssdperf::MsSince(t_sync);
  return status;
}

IoStatus Writer::WriteRecords(int fd, const std::vector<PreparedRecord>& records, bool should_sync,
                              double* sync_ms_out) const {
  std::vector<IoWriteOp> ops;
  ops.reserve(records.size());
  for (const auto& pr : records) ops.push_back(RecordWriteOp(fd, pr));

  IoStatus status = io_driver_.WriteBatch(ops);
  if (!status.ok()) return status;
  if (!should_sync) return IoStatus::Ok();
  const auto t_sync = ssdperf::Now();
  status = io_driver_.SyncMany({fd});
  if (sync_ms_out) *sync_ms_out += ssdperf::MsSince(t_sync);
  return status;
}

}  // namespace mori::umbp::segment
