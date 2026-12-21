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
"""The EP knowledge skills name real code.

`ep-intranode-hip-features` is a map of the HIP backend rather than a record of
measurements, so unlike the other EP skills it goes stale when the backend is renamed,
and nothing else would notice. Every file and C++ name it points a session at must exist.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SKILLS = REPO / ".claude" / "skills"
BACKEND = [
    REPO / "include" / "mori" / "ops" / "dispatch_combine_v2",
    REPO / "src" / "ops" / "dispatch_combine_v2",
    REPO / "python" / "mori" / "ops" / "dispatch_combine_v2",
    REPO / "tests" / "python" / "ops" / "dispatch_combine_v2",
]

#: Names the skill gives that this tree does not carry yet, because a branch it was
#: written on is ahead of it. Empty while every name is in the backend or in UNRESOLVED.
BEHIND_MAIN: set = set()

#: Names in no tree: the skill is wrong about them and an EP owner has to say what they
#: were renamed to. Nothing may be added here without a search of main recorded with it.
UNRESOLVED = {
    # searched origin/main for Ep*Publish*, Publish*Slot and Ep*Slot*: only EpSlotMap
    "EpPublishSlot",
}

#: Backticked code names, with any template arguments dropped: `EpScatterCodec<kCfg, T>`
#: is the type EpScatterCodec.
NAME = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.(?:hpp|cpp|py))?)(?:<[^`]*>)?`")


def _named(skill):
    text = (SKILLS / skill / "SKILL.md").read_text(encoding="utf-8")
    out = set()
    for n in NAME.findall(text):
        if n.endswith((".hpp", ".cpp", ".py")) or re.fullmatch(
            r"Ep[A-Z][A-Za-z0-9_]*", n
        ):
            out.add(n)
    return out


def _exists(name):
    if name.endswith((".hpp", ".cpp", ".py")):
        return any((d / name).is_file() for d in BACKEND)
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    return any(
        pattern.search(f.read_text(encoding="utf-8", errors="replace"))
        for d in BACKEND
        if d.is_dir()
        for f in d.rglob("*")
        if f.is_file()
    )


def test_the_hip_feature_map_names_code_that_exists():
    named = _named("ep-intranode-hip-features")
    assert named, "the skill names no file or type: the regex stopped matching"
    missing = {n for n in named if not _exists(n)}
    assert missing <= BEHIND_MAIN | UNRESOLVED, (
        f"the HIP backend map names {sorted(missing - BEHIND_MAIN - UNRESOLVED)}, which the "
        "backend does not have. Either the code was renamed and the skill must follow, or "
        "the name is wrong; a name that only main has goes in BEHIND_MAIN with that noted."
    )


def test_the_allowances_are_still_needed():
    """An allowance that has come true is removed, so the lists cannot grow stale."""
    named = _named("ep-intranode-hip-features")
    for name in sorted(BEHIND_MAIN | UNRESOLVED):
        assert name in named, f"{name} is allowed for but the skill no longer names it"
        assert not _exists(
            name
        ), f"{name} is in the backend now: drop it from BEHIND_MAIN / UNRESOLVED"
