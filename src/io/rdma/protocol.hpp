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
#pragma once

#include <cstddef>
#include <msgpack.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "mori/io/common.hpp"
#include "mori/io/msgpack_adaptor.hpp"
#include "src/io/rdma/backend_impl.hpp"

namespace mori {
namespace io {
/* ---------------------------------------------------------------------------------------------- */
/*                                             Message                                            */
/* ---------------------------------------------------------------------------------------------- */
enum class MessageType : uint8_t {
  RegEndpoint = 0,
  AskMemoryRegion = 1,
  // Reply to RegEndpoint from an engine that has fenced the sender. No body.
  Fenced = 2,
  // From an engine that has just unfenced the receiver: the receiver's QP failures toward it
  // were the fence, not the path, so it may rebuild without waiting out its backoff.
  Unfenced = 3,
};

struct MessageHeader {
  MessageType type;
  uint32_t len;
};

struct MessageRegEndpoint {
  EngineKey ekey;
  TopoKeyPair topo;
  int devId;
  application::RdmaEndpointHandle eph;
  int nicRank{0};
  int railId{-1};  // index in availDevices for rail affinity; -1 = unset (backward compat)
  // Sender's RDMA device, netdev and host label, for metrics. Appended: empty from an older peer.
  std::string ibdev;
  std::string netdev;
  std::string metricsHost;
  MSGPACK_DEFINE(ekey, topo, devId, eph, nicRank, railId, ibdev, netdev, metricsHost);
};

struct MessageAskMemoryRegion {
  EngineKey ekey;
  int devId;
  MemoryUniqueId id;
  application::RdmaMemoryRegion mr;
  MSGPACK_DEFINE(ekey, devId, id, mr);
};

struct MessageUnfenced {
  EngineKey ekey;  // the engine that lifted its fence
  // The connections its fences cut, as parallel lists of QP numbers: the receiver's
  // and the sender's.
  std::vector<uint32_t> yourQpns;
  std::vector<uint32_t> myQpns;
  MSGPACK_DEFINE(ekey, yourQpns, myQpns);
};

struct MessageBuildConn {
  EngineKey key;
  MSGPACK_DEFINE(key);
};

inline constexpr size_t kMaxControlMessageBytes = 1 << 20;

class ProtocolError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The peer answered a handshake with Fenced: it has fenced this engine
// (IOEngine::FenceRemoteEngine). That is deliberate and says nothing about the network path.
class FencedByPeerError : public ProtocolError {
 public:
  using ProtocolError::ProtocolError;
};

// This engine has fenced the peer, so it refuses a connection with it.
class PeerIsFencedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

const char* MessageTypeName(MessageType type);
void ExpectMessage(const MessageHeader& hdr, MessageType expected, const std::string& context = {});

/* ---------------------------------------------------------------------------------------------- */
/*                                            Protocol                                            */
/* ---------------------------------------------------------------------------------------------- */
class Protocol {
 public:
  Protocol(application::TCPEndpointHandle);
  ~Protocol();

  MessageHeader ReadMessageHeader();
  void WriteMessageHeader(const MessageHeader&);

  MessageRegEndpoint ReadMessageRegEndpoint(size_t len);
  void WriteMessageRegEndpoint(const MessageRegEndpoint&);
  void WriteMessageFenced();

  MessageUnfenced ReadMessageUnfenced(size_t len);
  void WriteMessageUnfenced(const MessageUnfenced&);

  MessageAskMemoryRegion ReadMessageAskMemoryRegion(size_t len);
  void WriteMessageAskMemoryRegion(const MessageAskMemoryRegion&);

 private:
  application::TCPEndpoint ep;
};

}  // namespace io
}  // namespace mori
