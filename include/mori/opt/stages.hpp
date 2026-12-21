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

// The plan stages every consumer of mori::opt shares, from what a caller hands over
// to what an executor runs. Each stage's result is cached under a key covering
// everything the stage reads, and a result that enters from outside MORI is
// validated as if MORI had built it (scheduler/coverage.hpp). Shared headers use
// these names and never a bare "plan": EP's ep_plans and JIT v2 already use that
// word for compiled-kernel specs.
#pragma once

#include <cstdint>

namespace mori::opt {

enum class Stage : int {
  kLayouts = 0,  // source and destination descriptors (M2N: TensorLayout)
  kRegionMap,    // caller-supplied regions with their source replicas (M2N: RegionMap)
  // Regions with their source replicas and destination consumers (M2N: SetGeometry).
  kLogicalPlan,
  // An owner per region, its route and leaders, a transport class per hop (M2N:
  // LogicalReshardPlan, owners only so far).
  kRoutedPlan,
  // Chunks, rounds, order, dependencies, in-flight limits, staging slots (M2N:
  // ScheduleTemplate). Still address-free.
  kSchedule,
  kPrepared,   // backend descriptors, ready to bind (M2N: Plan)
  kBinding,    // pointers, windows, registrations (M2N: Binding)
  kExecution,  // progress, completion and the synchronization contract
};
inline constexpr int kNumStages = 8;

const char* StageName(Stage stage);

// What a cached stage reads besides its own inputs. ContextTag folds it into one
// value, the contextTag that M2N's PlanKey takes.
struct PlanContext {
  int commSize = 0;
  uint64_t commEpoch = 0;            // changes when the group's membership does
  uint64_t topologyFingerprint = 0;  // the group view's
  uint64_t profileVersion = 0;       // the performance profile's
  uint64_t policyVersion = 0;        // the planner options and policy
  uint64_t plannerVersion = 0;       // the planner code's
};

// Stable across processes and builds: the same context gives the same tag on every
// participant, and any field changing changes it.
uint64_t ContextTag(const PlanContext& context);

}  // namespace mori::opt
