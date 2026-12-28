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
"""The 4-wave bf16 GEMMs' accumulators, checked in a gfx950 compile (no GPU).

Their mainloop (``gemm_ar/_gemm_a16w16_4wave.py``) runs its MFMAs as inline asm
on AGPR accumulators that the loop carries, and LLVM inserts no wait states
after an MFMA it cannot see. So a copy of an accumulator at the loop's entry,
back-edge or exit would read it before the MFMA wrote it: a wrong C with no
error. Today's toolchains coalesce every accumulator PHI: no AGPR is copied,
and the store reads the accumulators (``v_accvgpr_read``) only after the last
MFMA and the three ``s_nop 7`` that close the mainloop (``finish``).
:func:`check_accumulators` fails a FlyDSL or LLVM that does otherwise.
"""

import os
import subprocess
import sys


def compile_isa(tmp_path, worker, *argv):
    """The instructions of the kernel that ``worker`` compiles.

    ``worker`` is Python source that builds one kernel and launches it, given
    ``argv``. It runs with the GPUs hidden under FlyDSL's COMPILE_ONLY: FlyDSL
    0.5 returns before the launch, 0.4 dumps the ISA and then fails to load
    the module (the worker catches that)."""
    dump = tmp_path / "dump"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_COMPILE_COMPILE_ONLY="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(dump),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "cache"),
    )
    proc = subprocess.run(
        [sys.executable, "-c", worker, *map(str, argv)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    files = list(dump.rglob("*_final_isa.s"))
    assert len(files) == 1, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = []
    for line in files[0].read_text().splitlines():
        s = line.split(";")[0].strip()
        if s and not s.startswith(".") and not s.endswith(":"):
            out.append(s)
    return out


def check_accumulators(ins):
    """No AGPR copy in ``ins``, and every ``v_accvgpr_read`` after the last
    MFMA and the three ``s_nop 7`` that close the mainloop."""
    mfma = [i for i, s in enumerate(ins) if s.startswith("v_mfma")]
    reads = [i for i, s in enumerate(ins) if s.startswith("v_accvgpr_read")]
    assert mfma and reads, (len(mfma), len(reads))
    copies = [s for s in ins if s.startswith(("v_accvgpr_write", "v_accvgpr_mov"))]
    assert not copies, copies[:8]
    assert reads[0] > mfma[-1], "an accumulator is read before the last MFMA"
    pad = ins[mfma[-1] + 1 : reads[0]]
    assert pad.count("s_nop 7") >= 3, pad
