# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Rank-local sparse KV refill into engine-owned slots."""

from .hot_cache import Set32Cache, Set32Policy
from .placement import PageLayout
from .planner import CompactPlanner, PlanWorkspace
from .refill import SparseRefill, snapshot_plan
from .runtime import Selection, SparseKVRuntime, TorchStreams, WriteReceipt
from .store import SparseKV
from .updates import DeltaBatch, VersionPublisher

__all__ = [
    "CompactPlanner",
    "DeltaBatch",
    "PageLayout",
    "PlanWorkspace",
    "Selection",
    "Set32Cache",
    "Set32Policy",
    "SparseKV",
    "SparseKVRuntime",
    "SparseRefill",
    "TorchStreams",
    "VersionPublisher",
    "WriteReceipt",
    "snapshot_plan",
]
