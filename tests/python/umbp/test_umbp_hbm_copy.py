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
"""mori.umbp.UMBPHbmCopy: SDMA batch copies between GPUs from Python.

ROCr reads HSA_SDMA_LINEAR_B2B once, at its first HIP call, so every GPU case runs in
a spawned process that has it in its environment from the start.
"""

import os

import pytest

torch = pytest.importorskip("torch")
mp = torch.multiprocessing  # its queues pass CUDA tensors by IPC handle
umbp = pytest.importorskip("mori.umbp")
hbm_copy = umbp.UMBPHbmCopy

# DSv4.1-Flash FP4 expert: w13, w2, w13 scale, w2 scale.
EXPERT_BYTES = [11796480, 5898240, 737280, 368640]


def _gpu_count():
    # Read KFD so the parent makes no HIP call.
    nodes = "/sys/class/kfd/kfd/topology/nodes"
    count = 0
    for node in os.listdir(nodes) if os.path.isdir(nodes) else []:
        try:
            with open(os.path.join(nodes, node, "properties")) as f:
                if any(
                    line.startswith("simd_count ") and int(line.split()[1]) > 0
                    for line in f
                ):
                    count += 1
        except OSError:
            pass
    return count


pytestmark = pytest.mark.skipif(_gpu_count() < 2, reason="needs two GPUs")


def _run(target, *args, nprocs=1):
    env = dict(os.environ)
    os.environ["HSA_SDMA_LINEAR_B2B"] = hbm_copy.sdma_linear_b2b_value()
    try:
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        procs = [
            ctx.Process(target=target, args=(rank, queue, *args))
            for rank in range(nprocs)
        ]
        for p in procs:
            p.start()
        results = [queue.get(timeout=300) for _ in procs]
        for p in procs:
            p.join(timeout=60)
    finally:
        os.environ.clear()
        os.environ.update(env)
    errors = [r for r in results if r != "ok"]
    assert not errors, errors


def _expert_tensors(device, num_experts, fill=None):
    # Tensor i holds fill + i, or zeros without a fill.
    return [
        torch.full(
            (num_experts, n),
            0 if fill is None else fill + i,
            dtype=torch.uint8,
            device=device,
        )
        for i, n in enumerate(EXPERT_BYTES)
    ]


def _single_process(rank, queue, relays):
    try:
        if not hbm_copy.available():
            queue.put("ok")  # no ROCr batch copy on this host
            return
        n = torch.cuda.device_count()
        relays = [r for r in relays if r < n]
        hbm_copy.enable_peer_access([0, 1] + relays)
        src = _expert_tensors("cuda:0", 4, 0x5A)
        dst = _expert_tensors("cuda:1", 4)
        moved = [0, 2, 3]  # rows of every tensor to copy
        srcs, dsts, sizes = [], [], []
        for s, d in zip(src, dst):
            for row in moved:
                srcs.append(s[row].data_ptr())
                dsts.append(d[row].data_ptr())
                sizes.append(s[row].nbytes)
        torch.cuda.synchronize(0)
        relayed = hbm_copy.relay_count()
        status = hbm_copy.batch_copy(0, 1, srcs, dsts, sizes, relays=relays)
        assert status == "done", status
        for i, (s, d) in enumerate(zip(src, dst)):
            for row in range(4):
                want = s[row] if row in moved else torch.zeros_like(s[row])
                assert torch.equal(d[row].cpu(), want.cpu()), (i, row)
        if relays:
            assert hbm_copy.relay_count() == relayed + 1
        queue.put("ok")
    except Exception as e:  # noqa: BLE001
        queue.put(repr(e))


# 12 fragments of 0.35 to 11.25 MiB: with relays every engine's share cuts some of them.
@pytest.mark.parametrize(
    "relays", [[], [1], [1, 2, 3]], ids=["direct", "pull", "relays"]
)
def test_batch_copy(relays):
    _run(_single_process, relays)


def _cross_process(rank, queue, barrier, handles):
    # Rank 0 owns the source on GPU 0; rank 1 opens it by CUDA IPC and pulls it to GPU 1,
    # the way an EPLB receiver would read a peer's expert rows.
    try:
        torch.cuda.set_device(rank)
        if rank == 0:
            src = _expert_tensors("cuda:0", 2, 0x33)
            torch.cuda.synchronize()
            handles.put(src)
            barrier.wait()  # rank 1 has copied
            barrier.wait()  # rank 1 has dropped its references
        else:
            if not hbm_copy.available():
                barrier.wait()
                barrier.wait()
                queue.put("ok")
                return
            hbm_copy.enable_peer_access([0, 1])
            src = handles.get(timeout=120)
            dst = _expert_tensors("cuda:1", 2)
            sizes = [t[1].nbytes for t in src]
            status = hbm_copy.batch_copy(
                0,
                1,
                [t[1].data_ptr() for t in src],
                [t[1].data_ptr() for t in dst],
                sizes,
            )
            ok = status == "done" and all(
                torch.equal(d[1].cpu(), s[1].cpu()) and not d[0].any().item()
                for s, d in zip(src, dst)
            )
            barrier.wait()
            del src
            barrier.wait()
            if not ok:
                queue.put(f"cross-process copy wrong ({status})")
                return
        queue.put("ok")
    except Exception as e:  # noqa: BLE001
        queue.put(repr(e))


def test_batch_copy_from_ipc_tensor():
    ctx = mp.get_context("spawn")
    _run(_cross_process, ctx.Barrier(2), ctx.Queue(), nprocs=2)


def test_length_mismatch_raises():
    with pytest.raises((ValueError, TypeError)):
        hbm_copy.batch_copy(0, 1, [0], [0, 0], [1])
