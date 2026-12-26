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
"""``UlyssesA2AOp`` on 2, 4 and 8 ranks, checked by ``ulysses_a2a_op_worker.py``."""

from pathlib import Path

import pytest

from . import kfd_settle

pytest.importorskip("flydsl")

WORKER = Path(__file__).with_name("ulysses_a2a_op_worker.py")


@pytest.mark.parametrize(
    "world", [pytest.param(n, marks=kfd_settle.need_gpus(n)) for n in (2, 4, 8)]
)
def test_every_rank_gets_the_exchanged_bytes(world):
    kfd_settle.torchrun(WORKER, world=world, timeout=180)
