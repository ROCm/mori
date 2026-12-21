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

// Plain data shared by the host side of the M2N executor and its kernels: the
// per-call tables and the staging window's layout. No HIP dependency, so the
// host-only schedule library and its tests use the same definitions.
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define M2N_HD __host__ __device__
#else
#define M2N_HD
#endif
// For the copy loop's functions: a call the inliner leaves in place costs a GPU the
// calling convention's saved registers and a scratch stack frame in the hot loop.
#define M2N_ALWAYS_INLINE __attribute__((always_inline)) inline

namespace mori::m2n::executor {

// Independent chunk streams per (peer, direction), each with its own slots and
// counters, so several blocks move one pair's bytes at once.
inline constexpr int kMaxChannels = 8;
// Every staging slot starts with this header (tag, length), then the payload.
inline constexpr uint64_t kSlotHeaderBytes = 64;

enum Role : int32_t { kRoleSend = 0, kRoleRecv = 1 };

// One fragment's local side, in the order both ends stream it: count0 x count1
// runs of `inner` bytes starting at `addr` (the source tile on a sender, the
// destination tile on a receiver), the outer level first, at stream bytes
// [streamOffset, streamOffset + bytes).
struct SegDesc {
  uint64_t addr;
  uint64_t inner;
  uint64_t count0;
  uint64_t count1;
  uint64_t stride0;
  uint64_t stride1;
  uint64_t streamOffset;
  uint64_t bytes;
  uint32_t unit;  // copy width: the largest power of two up to 16 dividing every offset
  uint32_t reserved;
};

// One direction with one peer in one call. Chunk j of the stream travels on channel
// j % channels.
struct PairDesc {
  int32_t peer;     // world rank
  int32_t peerLsa;  // its index in this node's LSA team
  int32_t role;     // kRoleSend or kRoleRecv
  uint32_t segBegin;
  uint32_t segEnd;
  uint32_t gda;         // 1: through the NIC (a peer on another node, or kTransportGda)
  uint64_t bytes;       // the stream's length
  uint64_t chunkBytes;  // this stream's chunk size, at most the slots' (PairChunkBytes)
  uint64_t chunks;      // ceil(bytes / chunkBytes)
};

// Sequence numbers count every chunk a (direction, peer, channel) has carried since
// attach, so the slot counters are monotonic and never reset between calls. They live
// in device memory, one counter per (role, peer, channel) at this index: the block that
// carries a pair's channel takes its first sequence number from there and advances it
// once its chunks are through. Nothing in a call's tables changes from call to call, so
// a bound plan uploads them once.
M2N_HD inline uint64_t SeqIndex(int role, int peer, int ch, int worldSize) {
  return (static_cast<uint64_t>(role) * static_cast<uint64_t>(worldSize) +
          static_cast<uint64_t>(peer)) *
             static_cast<uint64_t>(kMaxChannels) +
         static_cast<uint64_t>(ch);
}

// Chunks of a `chunks`-chunk stream that channel `ch` of `channels` carries.
// The chunk size of a stream of `bytes`: the slots' size, or less for a stream too
// short to give every channel a chunk of that size, down to kMinChunkBytes. Both ends
// compute it from the same length, so they cut the stream alike.
inline constexpr uint64_t kMinChunkBytes = 64 << 10;
M2N_HD inline uint64_t PairChunkBytes(uint64_t bytes, uint64_t slotBytes, int channels) {
  uint64_t per = (bytes + static_cast<uint64_t>(channels) - 1) / static_cast<uint64_t>(channels);
  per = (per + 4095) / 4096 * 4096;
  if (per < kMinChunkBytes) per = kMinChunkBytes;
  return per < slotBytes ? per : slotBytes;
}

M2N_HD inline uint64_t ChannelChunks(uint64_t chunks, int channels, int ch) {
  return chunks > static_cast<uint64_t>(ch)
             ? (chunks - static_cast<uint64_t>(ch) + static_cast<uint64_t>(channels) - 1) /
                   static_cast<uint64_t>(channels)
             : 0;
}

// SDMA channels per peer, at most: each channel takes one SDMA queue toward each peer,
// and on gfx950 an engine has 8 queue slots, which the HIP runtime's own copy queues
// share; with one engine per peer link (as on SR-IOV parts), 8 channels fail as soon as
// the runtime holds a slot there (and the queue setup ends the process). A peer's
// chunks cross one xGMI link, so a few channels already fill it.
inline constexpr int kMaxSdmaChannels = 4;

// How chunks cross to a same-node peer.
enum Transport : int32_t {
  // The sender's CUs store each chunk into the receiver's slot over xGMI.
  kTransportLsa = 0,
  // The sender's CUs pack each chunk into its own send slot; an SDMA engine copies it
  // into the receiver's slot, and the engine's signal tells the receiver.
  kTransportSdma = 1,
  // Every peer through the NIC (GDA), same-node ones too, over the NIC's loopback: a
  // check of the cross-node path on one node. Cross-node peers take GDA in any case.
  kTransportGda = 2,
};

// The staging window, the same layout on every rank:
//   slot[srcRank][channel][slot]    header + payload, written by srcRank
//   ready[srcRank][channel][slot]   chunks landed in that slot (written by srcRank; LSA)
//   credit[dstRank][channel][slot]  times dstRank has freed that slot of its window
//   send[dstRank][channel][slot]    SDMA or GDA: header + payload packed for dstRank
struct WindowLayout {
  uint64_t chunkBytes;
  uint64_t slotStride;  // kSlotHeaderBytes + chunkBytes
  uint64_t readyBase;
  uint64_t creditBase;
  uint64_t sendBase;  // SDMA or GDA (a cross-node world): the send area
  uint64_t totalBytes;
  int32_t slots;
  int32_t channels;
  int32_t worldSize;
  int32_t transport;

  M2N_HD uint64_t Index(int peer, int ch, int slot) const {
    return (static_cast<uint64_t>(peer) * static_cast<uint64_t>(channels) +
            static_cast<uint64_t>(ch)) *
               static_cast<uint64_t>(slots) +
           static_cast<uint64_t>(slot);
  }
  M2N_HD uint64_t SlotOffset(int peer, int ch, int slot) const {
    return Index(peer, ch, slot) * slotStride;
  }
  M2N_HD uint64_t ReadyOffset(int peer, int ch, int slot) const {
    return readyBase + sizeof(uint64_t) * Index(peer, ch, slot);
  }
  M2N_HD uint64_t CreditOffset(int peer, int ch, int slot) const {
    return creditBase + sizeof(uint64_t) * Index(peer, ch, slot);
  }
  M2N_HD uint64_t SendSlotOffset(int peer, int ch, int slot) const {
    return sendBase + Index(peer, ch, slot) * slotStride;
  }
};

// The first failure a kernel saw, for the host to read after the stream synced.
enum DeviceError : int32_t { kDevOk = 0, kDevTimeout = 1, kDevBadHeader = 2, kDevBadPayload = 3 };
struct DeviceStatus {
  int32_t error;
  int32_t peer;
  int32_t role;
  int32_t channel;
  uint64_t seq;
  uint64_t
      got;  // the counter at a timeout, the tag of a bad header, or a bad payload's first zero unit
};

}  // namespace mori::m2n::executor
