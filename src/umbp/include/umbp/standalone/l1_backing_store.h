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

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "mori/io/enum.hpp"
#include "umbp/l1/l1_pool.h"
#include "umbp/umbp_client.h"

namespace mori::umbp::standalone {

// Store all fragments of a slot as ranges of one object so placement, eviction and lookup preserve
// the whole slot across GPUs.
// The pools' memory is registered with the store when a pool attaches it,
// `kLocalCopyOnly`: recorded, so that a range is planned against its
// allocation and the store knows which GPU it is on, but neither pinned nor
// exported to the NIC. That is the rule the standalone server follows for
// every allocation it imports over HIP IPC -- the dmabuf fallback is unsafe
// for such a mapping -- and it costs nothing however large the pool is. A put
// the master routes to another node is therefore staged: gathered into the
// store's registered scratch arena, then sent from there.
//
// RegisterFabricMemory adopts the owner descriptor for imported FABRIC arenas.
//
// `location` is where the pools' memory is: GPU in the server, CPU for a test
// that runs the pools over host memory.
//
// `client` must outlive the returned object; calls after the client is closed
// fail and store nothing. No locking is added: the caller serializes against
// the client's lifecycle the way it does for its other data-path calls.
std::shared_ptr<l1::BackingStore> MakeL1BackingStore(
    IUMBPClient* client, mori::io::MemoryLocationType location = mori::io::MemoryLocationType::GPU,
    MemoryRegistration registration = MemoryRegistration::kLocalCopyOnly);

// The key a slot's content is stored under. Store keys are text; the pools'
// are opaque bytes, so one that is not printable is written in hex.
std::string L1StoreKey(const std::string& space, const std::string& key);

// The pools' key behind a store key of one of `spaces`, and which space: the
// reverse of `L1StoreKey`. False for a key that is in none of them: another
// user's, or one of a key space a Clear left behind.
bool SplitL1StoreKey(const std::string& store_key, const std::vector<std::string>& spaces,
                     size_t* space, std::string* key);
// The same for more spaces than can be gone through for every key: `is_space`
// says whether a name is one. Both a space and a key may have slashes: the
// longest space there is.
bool SplitL1StoreKey(const std::string& store_key,
                     const std::function<bool(const std::string& space)>& is_space,
                     std::string* space, std::string* key);
// Whether a store key is of the pools at all, in whatever space.
bool IsL1StoreKey(const std::string& store_key);

// Wire the eviction of the store behind `client` to the pools: the store tells
// them what it is about to drop and what it dropped (`PoolManager::StoreWillDrop`
// / `StoreDropped` / `StoreCleared`), and when it has to evict it asks them for
// the keys they still hold, to drop those first (`PoolManager::ReleaseToStore`).
// The store's watermarks, its eviction thread and the drops themselves are
// unchanged; nothing is asked of a store placed on another node by a master.
// False when the client has no store in this process to wire. The pools may go
// before the client: the hooks then do nothing.
bool ConnectL1StoreEviction(IUMBPClient* client, const std::shared_ptr<l1::PoolManager>& pools);

}  // namespace mori::umbp::standalone
