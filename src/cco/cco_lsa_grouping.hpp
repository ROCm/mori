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

// LSA-team grouping: which ranks share a flat VA, decided from every rank's key.
// Pure (no HIP, no I/O) so the rule is unit-tested on the host.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mori {
namespace cco {

// ── LSA-team (vPOD) topology detection ───────────────────────────────────────
// A vPOD is a scale-up fabric domain (AMD UALink) that may span multiple hosts;
// its GPUs are directly flat-VA (P2P) interconnectable. We mirror RCCL's MNNVL
// clique model: group ranks by (ppod_id UUID, vpod_id) read from the per-GPU
// UALink sysfs, gated on the accelerator being ACTIVE/READY. ppod_id (a UUID) is
// what makes the key globally unique — hive_id collides across hosts.
//   Precedence: MORI_CCO_FABRIC_DISABLE=1 -> force host-only LSA
//               MORI_VPOD_ID=<n>          -> explicit override (all-or-none)
//               MORI_CCO_FABRIC_CROSSNODE_LSA=1 -> whole world is one team
//               auto                      -> UALink (ppod_id, vpod_id)
//               else                      -> group by host (default)
enum CcoLsaMode { CCO_LSA_HOST = 0, CCO_LSA_MANUAL = 1, CCO_LSA_FABRIC = 2 };

// One rank's view, allgathered. Plain data: every rank must lay it out the same.
struct CcoLsaKey {
  int mode;                  // CcoLsaMode
  int vpodId;                // manual value or UALink vpod_id
  int vpodSize;              // UALink vpod_size (0 if n/a)
  unsigned char ppodId[16];  // UALink ppod_id UUID (zeros if n/a)
  int hostLead;              // lowest rank on this rank's host: equal iff same host
  int fabricDisabled;        // MORI_CCO_FABRIC_DISABLE set on this rank
  // For messages only; never decide the grouping.
  int ualinkPresent;  // the GPU has a UALink link, ready or not
  char bdf[16];       // the GPU's PCI address
  char ualink[32];    // its UALink state, e.g. "UALoE/active" or "none"
  char host[48];
};

// Two ranks share an LSA team iff their keys match. HOST mode is resolved by the
// sameHost predicate instead (this returns false for it).
inline bool CcoLsaKeySame(const CcoLsaKey& a, const CcoLsaKey& b) {
  if (a.mode != b.mode) return false;
  if (a.mode == CCO_LSA_MANUAL) return a.vpodId == b.vpodId;
  if (a.mode == CCO_LSA_FABRIC)
    return a.vpodId == b.vpodId && memcmp(a.ppodId, b.ppodId, sizeof(a.ppodId)) == 0;
  return false;
}

enum class CcoLsaGrouping {
  kHost,           // one team per host
  kVpod,           // teams follow the keys (manual or UALink vPOD)
  kManualPartial,  // MORI_VPOD_ID on only some ranks: error
  kBrokenVpod,     // a vPOD spans hosts but some ranks are not on a ready fabric: error
};

struct CcoLsaDecision {
  CcoLsaGrouping grouping{CcoLsaGrouping::kHost};
  int manualCnt{0}, fabricCnt{0}, disabledCnt{0}, ualinkCnt{0};
  bool spansHosts{false};
  int vpodRank{-1};  // kBrokenVpod: a ready rank of the vPOD that spans hosts
  // Ranks off the fabric, when some others are on it; for kBrokenVpod, only those on a host
  // of a vPOD that spans hosts.
  std::vector<int> notReady;
};

// The job-wide grouping. Depends only on the allgathered keys, so every rank decides alike.
// A fabric ready on only some ranks is an error only where it was meant to join hosts: a rank
// off the fabric on a host whose ready ranks share a vPOD with another host. A host outside
// every such vPOD, or with no UALink, falls back to host LSA at any host count, as callers that
// need the fabric across hosts check lsa_size themselves.
inline CcoLsaDecision CcoDecideLsaGrouping(const std::vector<CcoLsaKey>& keys) {
  CcoLsaDecision d;
  const int n = static_cast<int>(keys.size());
  for (const CcoLsaKey& k : keys) {
    if (k.mode == CCO_LSA_MANUAL)
      d.manualCnt++;
    else if (k.mode == CCO_LSA_FABRIC)
      d.fabricCnt++;
    d.disabledCnt += k.fabricDisabled;
    d.ualinkCnt += k.ualinkPresent;
    if (k.hostLead != keys[0].hostLead) d.spansHosts = true;
  }
  if (d.manualCnt > 0) {
    d.grouping = d.manualCnt == n ? CcoLsaGrouping::kVpod : CcoLsaGrouping::kManualPartial;
    return d;
  }
  if (d.fabricCnt == n) {
    d.grouping = CcoLsaGrouping::kVpod;
    return d;
  }
  if (d.fabricCnt == 0) return d;
  for (int pe = 0; pe < n; pe++)
    if (keys[pe].mode != CCO_LSA_FABRIC) d.notReady.push_back(pe);
  if (d.disabledCnt > 0 || !d.spansHosts) return d;
  std::vector<char> crossHost(n, 0);  // ready, and its vPOD has a ready rank on another host
  for (int a = 0; a < n; a++) {
    if (keys[a].mode != CCO_LSA_FABRIC) continue;
    for (int b = 0; b < n && !crossHost[a]; b++)
      crossHost[a] = keys[b].hostLead != keys[a].hostLead && CcoLsaKeySame(keys[a], keys[b]);
  }
  std::vector<int> broken;
  for (int pe : d.notReady) {
    for (int a = 0; a < n; a++) {
      if (!crossHost[a] || keys[a].hostLead != keys[pe].hostLead) continue;
      broken.push_back(pe);
      if (d.vpodRank < 0) d.vpodRank = a;
      break;
    }
  }
  if (!broken.empty()) {
    d.grouping = CcoLsaGrouping::kBrokenVpod;
    d.notReady = broken;
  }
  return d;
}

// "ppod 27ec2615... vpod 2" for a fabric key, "manual vPOD 3" for a manual one.
inline std::string CcoLsaKeyName(const CcoLsaKey& k) {
  if (k.mode == CCO_LSA_MANUAL) return "manual vPOD " + std::to_string(k.vpodId);
  char ppod[9];
  for (int i = 0; i < 4; i++) snprintf(ppod + 2 * i, 3, "%02x", k.ppodId[i]);
  return std::string("ppod ") + ppod + "... vpod " + std::to_string(k.vpodId);
}

// "rank 4 (host GPU 0001:01:00.0: UALoE/down), ..." for at most 8 ranks.
inline std::string CcoLsaRankList(const std::vector<CcoLsaKey>& keys,
                                  const std::vector<int>& ranks) {
  std::string s;
  for (size_t i = 0; i < ranks.size(); i++) {
    if (i == 8) return s + ", ...";
    const CcoLsaKey& k = keys[ranks[i]];
    s += (i ? ", rank " : "rank ") + std::to_string(ranks[i]) + " (" + k.host + " GPU " + k.bdf +
         ": " + k.ualink + ")";
  }
  return s;
}

}  // namespace cco
}  // namespace mori
