#!/usr/bin/env python3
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
"""Check that the installed mori resolves every symbol against this ROCm and glibc.

Loads every packaged library with RTLD_NOW and runs ``ldd -r`` on the packaged
umbp_* executables. mori.io, mori.ops and mori.ccl need torch, so only their
libraries are checked.

    python3 tools/check_wheel_load.py --batch-copy on|off

--batch-copy says whether this ROCm's ROCr has hsa_amd_memory_async_batch_copy
(7.2 has not), so that mori neither needs it nor turns SDMA copies off where it is.
Run it from outside the checkout, so that the installed mori is imported.
"""

import argparse
import ctypes
import glob
import os
import subprocess
import sys


def is_elf(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        return f.read(4) == b"\x7fELF"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-copy", choices=("on", "off"), required=True)
    args = parser.parse_args()

    import mori.cpp
    import mori.cco.cco  # noqa: F401
    import mori.jit  # noqa: F401
    import mori.shmem  # noqa: F401
    import mori.umbp  # noqa: F401

    root = os.path.dirname(mori.__file__)
    libs = sorted(glob.glob(root + "/lib*.so"))
    for path in libs:
        ctypes.CDLL(path, os.RTLD_NOW)

    failed = False
    bins = [p for p in sorted(glob.glob(root + "/umbp_*")) if is_elf(p)]
    for path in bins:
        out = subprocess.run(
            ["ldd", "-r", path], capture_output=True, text=True, check=False
        )
        text = out.stdout + out.stderr
        bad = [s for s in text.splitlines() if "undefined" in s or "not found" in s]
        if out.returncode != 0 or bad:
            failed = True
            print(f"FAIL {os.path.basename(path)}:", *(bad or [text]), sep="\n  ")

    os.environ["UMBP_HBM_COPY_HSA"] = "1"
    umbp = ctypes.CDLL(root + "/libmori_umbp_pybinds.so")
    requested = umbp._ZN4mori4umbp21HsaBatchCopyRequestedEv
    requested.restype = ctypes.c_bool
    if requested() != (args.batch_copy == "on"):
        failed = True
        print(f"FAIL HsaBatchCopyRequested() is {requested()}, want {args.batch_copy}")

    if not libs or not bins:
        failed = True
        print(f"FAIL nothing to check in {root}")
    if not failed:
        print(f"OK {len(libs)} libraries, {len(bins)} executables in {root}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
