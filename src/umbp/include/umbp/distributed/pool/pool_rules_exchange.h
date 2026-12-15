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
#include <string>

namespace mori::umbp {

// Pool rules in a cluster: what a node and its master say to each other.
//
// The master holds the cluster's tables under a generation, a number that
// grows with every write (ClusterPoolRules).  A node says which generation it
// runs and the master answers with the tables when the node is behind
// (PoolRulesFollower).  The node's state document goes the same way, so the
// master can give the cluster's as one.  Nothing else is shared: keys, class
// records and eviction stay each node's own, and the master learns of no key
// from this.
//
// One report and one update make an exchange.  It rides on what a node sends
// its master anyway: its registration, every heartbeat, and its calls that
// write a table or read the state.

// A node to the master.
struct PoolRulesReport {
  // The generation of the cluster's tables this node runs; 0: none yet.
  uint64_t generation = 0;
  // The node's own state document (PoolRulesStateJson).  Empty when the node
  // has nothing new to say; the master keeps the last one it was given.
  std::string state_json;
  // The cluster's tables as this node runs them (PoolRuleTablesJson): in the
  // exchange after the master asked for them, or after it gave tables that
  // lack a pool this node has from the cluster.
  std::string tables_json;
};

// The master to a node.
struct PoolRulesUpdate {
  // The generation of the cluster's tables at the master.
  uint64_t generation = 0;
  // The tables (PoolRuleTablesJson), when the node's generation is behind.
  std::string tables_json;
  // The node runs tables this master did not give it (the master was started
  // after they were written): it asks for them, and gives the node none
  // before it has heard.
  bool want_tables = false;
};

}  // namespace mori::umbp
