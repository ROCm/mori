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
"""``PinnedLaunch`` traces its launcher once, whatever the FlyDSL version.

Losing the pin is silent: every call still launches, it just goes back through
FlyDSL's dispatch, and from FlyDSL 0.5 that is a full trace per call. So this
counts the traces. Each call also passes different addresses, which a pinned
launch has to re-read.
"""

import pytest

torch = pytest.importorskip("torch")
flydsl = pytest.importorskip("flydsl")

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr.typing import Int64, T  # noqa: E402

from mori.cco.device.flydsl import buffer  # noqa: E402
from mori.cco.device.flydsl.launch import PinnedLaunch  # noqa: E402

CALLS = 8
_TRACES = []


def _traced():
    _TRACES.append(1)


def _make():
    @flyc.kernel(known_block_size=[64, 1, 1])
    def copy_word(src: Int64, dst: Int64):
        v = buffer.buffer_load(
            buffer.create_buffer_resource_from_addr(fx.Int64(src)),
            0,
            vec_width=1,
            dtype=T.i32,
        )
        buffer.buffer_store(
            v, buffer.create_buffer_resource_from_addr(fx.Int64(dst)), 0
        )

    @flyc.jit
    def run(src: Int64, dst: Int64, stream: fx.Stream = fx.Stream(None)):
        _traced()  # the launcher body runs once per trace
        copy_word(src, dst).launch(grid=(1, 1, 1), block=[64, 1, 1], stream=stream)

    return run


_NO_PIN = pytest.mark.skipif(
    getattr(flydsl, "__version__", "") == "0.5.0",
    reason="flydsl 0.5.0 traces on every call and has no compile-only handle",
)


@_NO_PIN
def test_pinned_launch_traces_once_and_rereads_its_arguments(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))  # force a compile

    _TRACES.clear()
    launch = PinnedLaunch(_make())
    src = torch.arange(1, CALLS + 1, dtype=torch.int32, device="cuda") * 1000
    dst = torch.zeros(CALLS, dtype=torch.int32, device="cuda")
    stream = fx.Stream(torch.cuda.current_stream())
    for i in range(CALLS):
        launch(src.data_ptr() + 4 * i, dst.data_ptr() + 4 * i, stream=stream)
    torch.cuda.synchronize()

    assert dst.tolist() == src.tolist()
    assert launch.pinned
    assert len(_TRACES) == 1


@_NO_PIN
def test_pinned_launch_first_called_inside_a_graph_capture(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # Empty cache: the first call compiles inside the capture.
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))

    _TRACES.clear()
    launch = PinnedLaunch(_make())
    src = torch.tensor([1000], dtype=torch.int32, device="cuda")
    dst = torch.zeros_like(src)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stream = fx.Stream(torch.cuda.current_stream())
        launch(src.data_ptr(), dst.data_ptr(), stream=stream)
    assert launch.pinned

    src.fill_(7)
    graph.replay()
    # A later eager call takes its own addresses; the graph keeps the captured ones.
    src2 = torch.tensor([42], dtype=torch.int32, device="cuda")
    dst2 = torch.zeros_like(src2)
    launch(
        src2.data_ptr(), dst2.data_ptr(), stream=fx.Stream(torch.cuda.current_stream())
    )
    dst.zero_()
    graph.replay()
    torch.cuda.synchronize()

    assert (dst.item(), dst2.item()) == (7, 42)
    assert len(_TRACES) == 1
