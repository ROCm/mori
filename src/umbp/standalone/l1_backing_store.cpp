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
#include "umbp/standalone/l1_backing_store.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "umbp/distributed/transfer/transfer_engine.h"
#include "umbp/l1/l1_fabric.h"

namespace mori::umbp::standalone {
namespace {

class ClientL1BackingStore final : public l1::BackingStore {
 public:
  ClientL1BackingStore(IUMBPClient* client, mori::io::MemoryLocationType location,
                       MemoryRegistration registration)
      : client_(client), location_(location), registration_(registration) {}

  bool AddMemory(void* base, uint64_t bytes, int device, std::string* error,
                 const l1::ExternalMemory* external = nullptr) override {
    std::lock_guard<std::mutex> lock(mutex_);
    // Two pools over one allocation register it once and keep it until both
    // have gone: the store holds one region per base address.
    auto known = regions_.find(base);
    if (known != regions_.end()) {
      if (bytes > known->second.bytes) {
        *error = "the allocation is already registered with the store, with fewer bytes";
        return false;
      }
      ++known->second.users;
      return true;
    }
    const bool gpu = location_ == mori::io::MemoryLocationType::GPU;
    bool registered = false;
    if (gpu && external && external->kind == "hip_fabric") {
      mori::io::MemoryDesc exported;
      if (!l1::DescribeFabricMemory(*external, bytes, &exported, error)) return false;
      registered =
          client_->RegisterFabricMemory(reinterpret_cast<uintptr_t>(base), bytes, device, exported);
    } else {
      registered = client_->RegisterMemory(reinterpret_cast<uintptr_t>(base), bytes, location_,
                                           gpu ? device : -1, registration_);
    }
    if (!registered) {
      *error = "the store refused the registration";
      return false;
    }
    regions_.emplace(base, Region{bytes, 1});
    return true;
  }

  void RemoveMemory(void* base) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto known = regions_.find(base);
    if (known == regions_.end() || --known->second.users != 0) return;
    regions_.erase(known);
    client_->DeregisterMemory(reinterpret_cast<uintptr_t>(base));
  }

  std::vector<bool> Write(const std::string& space, const std::vector<Block>& blocks,
                          std::vector<bool>* existed) override {
    Ranges ranges(space, blocks);
    try {
      // `existed`: the puts answered without a copy -- the master's index or
      // the node asked had the key, or another put of it was in flight.
      return client_->BatchPutRangesNotingDuplicates(ranges.keys, ranges.object_sizes,
                                                     ranges.addresses, ranges.sizes, ranges.offsets,
                                                     existed);
    } catch (const TransferCompletionUnknown& error) {
      throw l1::BackingStoreCompletionUnknown(error.what());
    }
  }

  std::vector<bool> WriteCopy(const std::string& space, const std::vector<Block>& blocks) override {
    // Said to be stored, and not held by the node named: copied onto this
    // node, which answers for itself, without asking the master again.
    Ranges ranges(space, blocks);
    try {
      return client_->BatchPutRangesHere(ranges.keys, ranges.object_sizes, ranges.addresses,
                                         ranges.sizes, ranges.offsets);
    } catch (const TransferCompletionUnknown& error) {
      throw l1::BackingStoreCompletionUnknown(error.what());
    }
  }

  std::vector<bool> Read(const std::string& space, const std::vector<Block>& blocks) override {
    Ranges ranges(space, blocks);
    try {
      return client_->BatchGetRanges(ranges.keys, ranges.addresses, ranges.sizes, ranges.offsets);
    } catch (const TransferCompletionUnknown& error) {
      throw l1::BackingStoreCompletionUnknown(error.what());
    }
  }

  std::vector<bool> Contains(const std::string& space,
                             const std::vector<std::string>& keys) override {
    // A fetch reads at once: nothing to lease for.
    return client_->BatchContains(StoreKeys(space, keys));
  }

  std::vector<bool> Recheck(const std::string& space,
                            const std::vector<std::string>& keys) override {
    // Before a last L1 copy goes: the node that holds the object answers for
    // it and counts it as just used; nothing is leased, here or there.
    return client_->BatchRefresh(StoreKeys(space, keys));
  }

  std::vector<bool> Lookup(const std::string& space,
                           const std::vector<std::string>& keys) override {
    // A probe: the fetch that may follow should still find the keys.
    return client_->BatchExists(StoreKeys(space, keys));
  }

  std::vector<bool> Remove(const std::string& space,
                           const std::vector<std::string>& keys) override {
    return client_->BatchDiscard(StoreKeys(space, keys));
  }

 private:
  static std::vector<std::string> StoreKeys(const std::string& space,
                                            const std::vector<std::string>& keys) {
    std::vector<std::string> store_keys;
    store_keys.reserve(keys.size());
    for (const std::string& key : keys) store_keys.push_back(L1StoreKey(space, key));
    return store_keys;
  }

  // The blocks as the store's ranged calls take them: each block one object,
  // its fragments the object's ranges, end to end from offset 0.
  struct Ranges {
    Ranges(const std::string& space, const std::vector<Block>& blocks) {
      keys.reserve(blocks.size());
      object_sizes.reserve(blocks.size());
      addresses.resize(blocks.size());
      sizes.resize(blocks.size());
      offsets.resize(blocks.size());
      for (size_t i = 0; i < blocks.size(); ++i) {
        const std::vector<Fragment>& fragments = blocks[i].fragments;
        keys.push_back(L1StoreKey(space, blocks[i].key));
        addresses[i].reserve(fragments.size());
        sizes[i].reserve(fragments.size());
        offsets[i].reserve(fragments.size());
        size_t offset = 0;
        for (const Fragment& fragment : fragments) {
          addresses[i].push_back(reinterpret_cast<uintptr_t>(fragment.address));
          sizes[i].push_back(static_cast<size_t>(fragment.bytes));
          offsets[i].push_back(offset);
          offset += static_cast<size_t>(fragment.bytes);
        }
        object_sizes.push_back(offset);
      }
    }

    std::vector<std::string> keys;
    std::vector<size_t> object_sizes;
    std::vector<std::vector<uintptr_t>> addresses;
    std::vector<std::vector<size_t>> sizes;
    std::vector<std::vector<size_t>> offsets;
  };

  struct Region {
    uint64_t bytes = 0;
    uint32_t users = 0;
  };

  IUMBPClient* const client_;
  const mori::io::MemoryLocationType location_;
  const MemoryRegistration registration_;
  std::mutex mutex_;
  std::map<void*, Region> regions_;
};

}  // namespace

std::string L1StoreKey(const std::string& space, const std::string& key) {
  bool printable = true;
  for (const char c : key) {
    if (c < 0x21 || c > 0x7E) {
      printable = false;
      break;
    }
  }
  std::string out;
  out.reserve(space.size() + 2 * key.size() + 8);
  out += "l1/";
  out += space;
  // The two spellings cannot name the same key: they differ in this letter.
  out += printable ? "/s/" : "/x/";
  if (printable) {
    out += key;
    return out;
  }
  static const char kHex[] = "0123456789abcdef";
  for (const char c : key) {
    const auto byte = static_cast<unsigned char>(c);
    out += kHex[byte >> 4];
    out += kHex[byte & 0xF];
  }
  return out;
}

std::shared_ptr<l1::BackingStore> MakeL1BackingStore(IUMBPClient* client,
                                                     mori::io::MemoryLocationType location,
                                                     MemoryRegistration registration) {
  return std::make_shared<ClientL1BackingStore>(client, location, registration);
}

bool SplitL1StoreKey(const std::string& store_key, const std::vector<std::string>& spaces,
                     size_t* space, std::string* key) {
  static const std::string kHead = "l1/";
  if (store_key.compare(0, kHead.size(), kHead) != 0) return false;
  for (size_t i = 0; i < spaces.size(); ++i) {
    const std::string& name = spaces[i];
    // "l1/" <space> "/s/" <key>, or "/x/" and the key in hex.
    const size_t at = kHead.size() + name.size();
    if (store_key.size() < at + 3 || store_key.compare(kHead.size(), name.size(), name) != 0 ||
        store_key[at] != '/' || store_key[at + 2] != '/') {
      continue;
    }
    const char spelling = store_key[at + 1];
    if (spelling == 's') {
      *space = i;
      key->assign(store_key, at + 3, std::string::npos);
      return true;
    }
    if (spelling != 'x' || (store_key.size() - at - 3) % 2 != 0) continue;
    const auto nibble = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      return -1;
    };
    std::string bytes;
    bytes.reserve((store_key.size() - at - 3) / 2);
    bool valid = true;
    for (size_t c = at + 3; c + 1 < store_key.size() && valid; c += 2) {
      const int high = nibble(store_key[c]);
      const int low = nibble(store_key[c + 1]);
      valid = high >= 0 && low >= 0;
      if (valid) bytes.push_back(static_cast<char>((high << 4) | low));
    }
    if (!valid) continue;
    *space = i;
    *key = std::move(bytes);
    return true;
  }
  return false;
}

namespace {

// The store's keys sorted into the pools' key spaces: `fn(space, keys,
// positions)` once for each space any of them is in, `positions` being where
// each stood in `store_keys`.
template <typename Fn>
void ForEachL1Space(const l1::PoolManager& pools, const std::vector<std::string>& store_keys,
                    Fn&& fn) {
  const std::vector<std::string> spaces = pools.StoreSpaces();
  if (spaces.empty()) return;
  std::vector<std::vector<std::string>> keys(spaces.size());
  std::vector<std::vector<size_t>> positions(spaces.size());
  std::string key;
  for (size_t i = 0; i < store_keys.size(); ++i) {
    size_t space = 0;
    if (!SplitL1StoreKey(store_keys[i], spaces, &space, &key)) continue;
    keys[space].push_back(std::move(key));
    positions[space].push_back(i);
    key.clear();
  }
  for (size_t space = 0; space < spaces.size(); ++space) {
    if (!keys[space].empty()) fn(spaces[space], keys[space], positions[space]);
  }
}

}  // namespace

bool ConnectL1StoreEviction(IUMBPClient* client, const std::shared_ptr<l1::PoolManager>& pools) {
  if (client == nullptr || pools == nullptr) return false;
  const std::weak_ptr<l1::PoolManager> weak = pools;
  LocalEvictionHooks hooks;
  hooks.candidates = [weak](uint64_t bytes) {
    std::vector<EvictionOffer> offers;
    const auto manager = weak.lock();
    if (manager == nullptr) return offers;
    for (const l1::PoolManager::StoreKeys& released : manager->ReleaseToStore(bytes)) {
      offers.reserve(offers.size() + released.keys.size());
      for (const std::string& key : released.keys) {
        offers.push_back(EvictionOffer{L1StoreKey(released.space, key), released.key_bytes});
      }
    }
    return offers;
  };
  hooks.will_drop = [weak](const std::vector<std::string>& store_keys) {
    const auto manager = weak.lock();
    if (manager == nullptr) return;
    ForEachL1Space(*manager, store_keys,
                   [&](const std::string& space, const std::vector<std::string>& keys,
                       const std::vector<size_t>&) { manager->StoreWillDrop(space, keys); });
  };
  hooks.dropped = [weak](const std::vector<std::string>& store_keys,
                         const std::vector<bool>& gone) {
    const auto manager = weak.lock();
    if (manager == nullptr) return;
    ForEachL1Space(*manager, store_keys,
                   [&](const std::string& space, const std::vector<std::string>& keys,
                       const std::vector<size_t>& positions) {
                     std::vector<bool> space_gone(keys.size(), true);
                     for (size_t i = 0; i < positions.size(); ++i) {
                       if (positions[i] < gone.size()) space_gone[i] = gone[positions[i]];
                     }
                     manager->StoreDropped(space, keys, space_gone);
                   });
  };
  hooks.cleared = [weak] {
    if (const auto manager = weak.lock()) manager->StoreCleared();
  };
  return client->SetLocalEvictionHooks(std::move(hooks));
}

}  // namespace mori::umbp::standalone
