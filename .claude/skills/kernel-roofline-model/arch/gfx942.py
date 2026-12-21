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
"""Measured ceilings and costs of gfx942 (AMD Instinct MI300X, MI325X, MI308X) for model.py: `from arch.gfx942 import R`."""

from model import Resource

# ---- gfx942 ceilings ----
# This repo records no link, copy-engine, HBM or MFMA ceiling for gfx942: every rate below is None, so the model
# reports a bound that needs it as unknown. Measure it on the box first (benchmark/cco/triton/bench_p2p.py
# --transport sdma for the SDMA rows); do not carry gfx950 values over, not even as a bound. Same conventions as
# gfx950.py: a source per value, paths under python/mori/ops/ shortened to the op.
R = {
    r.name: r
    for r in [
        Resource("xgmi", src="unmeasured"),
        # Copy engines: a peer's queues go to the engines KFD recommends for its link. An MI308X has three xGMI engines
        # (2, 4, 6) of 8 queue slots each for seven peers, so peers share engines (src/application/transport/sdma/
        # anvil.cpp:87-90); the MI300X's count is not recorded here.
        Resource("sdma", src="unmeasured", kind="transport"),
        Resource("lsa_push", src="unmeasured", kind="transport"),
        Resource("lsa_pull", src="unmeasured", kind="transport"),
        Resource("hbm", src="unmeasured"),
        Resource("llc", src="unmeasured"),
        Resource("l2_cu", src="unmeasured"),
        Resource("lds_read", src="unmeasured"),
        Resource("lds_write", src="unmeasured"),
        Resource(
            "mfma_fp8", src="unmeasured: FP8 here is FNUZ (gemm_ar/op.py:539-544)"
        ),
    ]
}

# ---- costs per event (us): name -> (value or (lo, hi), condition, source) ----
COST = {
    "gda_agent_fence": (
        2.0,
        "MI308X: agent-scope acquire/release added to every GDA post",
        "include/mori/cco/cco_scale_out.hpp:706-709",
    ),
    "gda_ready_load": (
        1.0,
        "MI308X: one coherent load of a ready mark",
        "include/mori/cco/cco_scale_out.hpp:795-797",
    ),
}

# ---- capacity (space, not rate), per part ----
# LDS is 64 KB per CU on gfx942 against 160 KB on gfx950 (the ISA documents; not recorded in this repo).
#: Values a fact in gfx942.md contradicts, as gfx950.py's DISPUTED does. Empty: almost
#: nothing is measured on gfx942 yet, so there is little for a fact to disagree with.
DISPUTED = {}

CAPS = {
    "MI300X": {"cus": 304},  # dispatch_combine_v2/tuning_configs/README.md:167
    "MI308X": {"cus": 80},  # dispatch_combine_v2/tuning_configs/README.md:166
}
