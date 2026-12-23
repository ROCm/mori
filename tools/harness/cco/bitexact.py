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
"""Bit-exact check across runs from per-rank output hashes.

    bitexact.py REF.log RUN.log [RUN.log ...]

Each run prints, from every rank, `OUTHASH <tag> rank=<r> <hex>` (e.g. tag `first` after the first call and
`last` after the timed graph loop; hash the output tensor's bytes). Ranks write to one stdout, so lines interleave
and can fuse ("...a3f0OUTHASH last rank=5 ..."): the (tag, rank, hash) triples are taken with a regex over the whole
text, never by pairing lines (pairing once reported a false mismatch). Exit 1 if any run differs from REF or has
a different number of entries.
"""

import re
import sys

TRIPLE = re.compile(r"OUTHASH (\w+) rank=(\d+) ([0-9a-f]{8,})")


def triples(path):
    return set(TRIPLE.findall(open(path, errors="replace").read()))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref = triples(sys.argv[1])
    bad = 0
    for p in sys.argv[2:]:
        t = triples(p)
        same = t == ref
        bad += not same
        diff = sorted(t ^ ref)[:4]
        print(
            f"{p}: {len(t)} entries, {'IDENTICAL' if same else 'DIFFERS ' + str(diff)}"
        )
    print(f"reference {sys.argv[1]}: {len(ref)} entries")
    return 1 if bad or not ref else 0


if __name__ == "__main__":
    sys.exit(main())
