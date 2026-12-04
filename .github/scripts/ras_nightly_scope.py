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
"""Decide whether Nightly needs the RAS sanitizer and fuzz checks."""

import os
import subprocess

from ci_scope import area_of, gh_lines

# The shared RAS group covers code and dependencies. These CI files control
# the sanitizer runs themselves and are outside the regular CI test groups.
RAS_CI_FILES = {
    ".github/scripts/ras_nightly_scope.py",
    ".github/workflows/nightly.yml",
    ".github/workflows/ras-msan.yml",
    ".github/workflows/ras-tsan.yml",
}


def nightly_scope(env):
    """Return whether to run the checks and a reason for the CI log."""
    if env["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        return True, "manual Nightly run"

    repo = env["GITHUB_REPOSITORY"]
    head = env["GITHUB_SHA"]
    run_number = int(env["GITHUB_RUN_NUMBER"])
    previous_runs = gh_lines(
        "--method",
        "GET",
        f"repos/{repo}/actions/workflows/nightly.yml/runs",
        "-f",
        f"branch={env['GITHUB_REF_NAME']}",
        "-f",
        "event=schedule",
        "-f",
        "status=success",
        "-F",
        "per_page=100",
        "--jq",
        f".workflow_runs[] | select(.run_number < {run_number}) | .head_sha",
    )
    if previous_runs:
        base = previous_runs[0]
        # Treat a rename as a deletion and an addition so both paths count.
        command = ["git", "diff", "--name-only", "--no-renames", "-z", base, head, "--"]
        comparison = f"{base[:8]}..{head[:8]}"
    else:
        # A first successful Nightly establishes the baseline for later runs.
        command = ["git", "ls-tree", "-r", "--name-only", "-z", head]
        comparison = "first scheduled baseline"

    files = (
        subprocess.check_output(command).decode("utf-8", "surrogateescape").split("\0")
    )
    changed = any(
        path in RAS_CI_FILES or "ras" in area_of(path)[1] for path in files if path
    )
    reason = "RAS files changed" if changed else "no RAS files changed"
    return changed, f"{reason} ({comparison})"


def main():
    try:
        run_checks, reason = nightly_scope(os.environ)
    except subprocess.CalledProcessError as error:
        print("::error::Could not determine the scope of the nightly RAS checks")
        if error.stderr:
            print(error.stderr.strip())
        raise SystemExit(error.returncode) from None
    print(f"RAS Nightly checks: {'run' if run_checks else 'skip'} ({reason})")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"run_checks={str(run_checks).lower()}\n")


if __name__ == "__main__":
    main()
