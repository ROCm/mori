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
# SPDX-License-Identifier: MIT
"""Synchronous SSD validation guard at the output boundary, outside capture.
Never used for DRAM. No I/O or collective is introduced in an attention layer.
"""


def storage_charge(ops, is_tensor):
    """Count persistent worker buffers by storage, excluding the shared PD arena."""
    seen = {}
    owners = {}

    def add(t):
        if not is_tensor(t):
            return
        st = t.untyped_storage()
        key = (str(t.device), st.data_ptr())
        record = (int(st.nbytes()), bool(t.is_cuda))
        if key in seen and seen[key] != record:
            raise ValueError("incoherent storage alias")
        seen[key] = record

    for op in ops:
        owner = getattr(op, "worker", None)
        if owner is not None:
            add(op.sealed)
            owners[id(owner)] = owner
    native_host = native_device = 0
    for owner in owners.values():
        add(owner.dest)
        add(owner.planned)
        q = owner.queue
        if q is None or owner.closed:
            raise RuntimeError("worker is not bound")
        if getattr(q, "flights", None):
            native_host_delta, native_device_delta = q.native_storage()
            native_host += native_host_delta
            native_device += native_device_delta
        for obj in (q, getattr(q, "tier", None), *getattr(q, "flights", ())):
            if obj is not None:
                for t in vars(obj).values():
                    add(t)
    return {
        "native_host_B": native_host,
        "native_device_B": native_device,
        "device_B": native_device + sum(n for n, d in seen.values() if d),
        "host_B": native_host + sum(n for n, d in seen.values() if not d),
    }


def validate_workers(plan, mode, group, width):
    """Once on the first serving step. No worker may skip an SSD completion collective."""
    import torch.distributed as dist

    if group is None or width < 1 or dist.get_world_size(group) != width:
        raise RuntimeError("invalid refill participant group")
    args = (
        plan.name,
        mode,
        plan.pages,
        plan.layers,
        plan.max_pairs,
        plan.grid,
        plan.tile_kib,
        plan.prefetch,
        plan.route,
    )
    rows = [None] * width
    dist.all_gather_object(rows, (plan.rank, args), group=group)
    if sorted(k for k, _ in rows) != list(range(width)) or any(
        v != args for _, v in rows
    ):
        raise RuntimeError("inconsistent refill participants")


def check_completion(fault, group):
    """Reject the whole parallel step before the model output is released.
    CPU collective is intentionally synchronous. No sampling or fault clearing.
    """
    import torch
    import torch.distributed as dist

    if group is None or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("invalid output gate")
    status = fault.detach().to(device="cpu", copy=True, non_blocking=False)
    if status.numel() != 1 or status.dtype != torch.int32:
        raise RuntimeError("incorrect error buffer")
    status.ne_(0)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
    if status.item() != 0:
        raise RuntimeError(
            "collective sparse refill failure, discard output and drain worker"
        )


class StepGate:
    """For live SSD output only, including eager recovery. No collectives during capture/bind."""

    def __init__(self, plan, mode, fault, *, width=8):
        if type(width) is not int or width < 1:
            raise ValueError("expected positive cohort width")
        self.width = width
        self.plan, self.mode, self.fault = plan, mode, fault
        self.group = None
        self.failed = False

    def __call__(self, group):
        import torch

        if (
            torch.cuda.is_current_stream_capturing()
            or self.failed
            or group is None
            or (self.group is not None and group is not self.group)
        ):
            raise RuntimeError("invalid output gate, failed or changed SSD cohort")

        self.failed = True
        # Gloo may update newly allocated collective outputs outside inference mode.
        with torch.inference_mode(False):
            if self.group is None:
                validate_workers(self.plan, self.mode, group, self.width)
                self.group = group
            check_completion(self.fault, group)
        self.failed = False
