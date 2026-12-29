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
"""Bundle already-built RAS tests for execution on a matching Ubuntu host."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess


def output(*command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs)


def package(build, destination):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if not line.startswith(("#", "//")) and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    mode = cache["MORI_RAS_SANITIZE"]
    if mode not in ("thread", "memory"):
        raise ValueError(f"Expected a TSan or MSan build, got {mode!r}")
    tests = [
        test
        for test in json.loads(
            output("ctest", "--test-dir", str(build), "--show-only=json-v1")
        )["tests"]
        if test["name"].startswith("ras_")
    ]
    if not tests:
        raise ValueError("No RAS tests registered")
    destination.mkdir(parents=True, exist_ok=False)
    binaries = destination / "bin"
    libraries = destination / "lib"
    binaries.mkdir()
    libraries.mkdir()
    copied = {}

    def copy(source, directory, name=None):
        source = source.resolve(strict=True)
        target = directory / (name or source.name)
        if target in copied:
            if copied[target] != source:
                raise ValueError(f"Conflicting library name: {target.name}")
            return
        shutil.copy2(source, target)
        copied[target] = source

    # Use the Ubuntu runner's loader/glibc. Preserve the build's other libraries,
    # including ROCm and MSan's instrumented libc++/libc++abi.
    system_library = re.compile(
        r"^(lib(c|m|pthread|dl|rt|resolv|util|anl|BrokenLocale)\.so\.|ld-linux)"
    )

    def dependencies(binary):
        for line in output("ldd", str(binary)).splitlines():
            if "not found" in line:
                raise ValueError(f"Unresolved dependency of {binary}: {line}")
            match = re.match(r"\s*(\S+) => (/\S+) ", line)
            if match and not system_library.match(match[1]):
                copy(Path(match[2]), libraries, match[1])

    ctest = []
    for test in tests:
        name = test["name"]
        command = test.get("command", [])
        if not re.fullmatch(r"ras_\w+", name) or len(command) != 1:
            raise ValueError(f"Unsupported RAS test command: {test}")
        executable = Path(command[0]).resolve(strict=True)
        if not executable.is_relative_to(build):
            raise ValueError(f"Test executable is outside {build}: {executable}")
        copy(executable, binaries)
        dependencies(executable)
        ctest.append(
            f'add_test({name} "$ENV{{MORI_RAS_TEST_ROOT}}/bin/{executable.name}")'
        )
        ctest.append(
            f'set_tests_properties({name} PROPERTIES WORKING_DIRECTORY "$ENV{{MORI_RAS_TEST_ROOT}}")'
        )
        # These suites currently need no input files or command arguments. Keep
        # their CTest properties; fail rather than silently dropping a new one.
        for prop in test.get("properties", []):
            if prop["name"] == "WORKING_DIRECTORY":
                continue
            if prop["name"] not in (
                "ENVIRONMENT",
                "FAIL_REGULAR_EXPRESSION",
                "TIMEOUT",
                "LABELS",
                "RUN_SERIAL",
                "PROCESSORS",
            ):
                raise ValueError(f"Unsupported CTest property: {prop}")
            value = prop["value"]
            if isinstance(value, list):
                value = ";".join(str(item) for item in value)
            value = str(value)
            if "]==]" in value:
                raise ValueError(f"Unsupported CTest property value: {value}")
            ctest.append(
                f'set_tests_properties({name} PROPERTIES {prop["name"]} [==[{value}]==])'
            )

    compiler = cache["CMAKE_CXX_COMPILER"]
    symbolizer = Path(output(compiler, "--print-prog-name=llvm-symbolizer").strip())
    if not symbolizer.is_absolute():
        symbolizer = Path(shutil.which(str(symbolizer)) or str(symbolizer))
    copy(symbolizer, binaries, "llvm-symbolizer")
    dependencies(symbolizer)
    (destination / "CTestTestfile.cmake").write_text("\n".join(ctest) + "\n")
    (destination / "toolchain.txt").write_text(
        f"Sanitizer: {mode}\nRAS test targets: {len(tests)}\n"
        + output(compiler, "--version")
        + "\nBuild OS:\n"
        + Path("/etc/os-release").read_text()
    )
    runner = destination / "run.sh"
    runner.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)\n'
        'export MORI_RAS_TEST_ROOT="$root"\n'
        'export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
        'export LLVM_SYMBOLIZER_PATH="$root/bin/llvm-symbolizer"\n'
        'export PATH="$root/bin:$PATH"\n'
        + (
            "export TSAN_OPTIONS=die_after_fork=0\n"
            if mode == "thread"
            else 'export MSAN_OPTIONS="${MSAN_OPTIONS:-halt_on_error=1:exit_code=86}"\n'
        )
        + 'cat "$root/toolchain.txt"\n'
        + 'ctest --test-dir "$root" --no-tests=error --output-on-failure "$@"\n'
    )
    runner.chmod(0o755)
    print(
        f"Packaged {len(tests)} {mode} targets and {len(list(libraries.iterdir()))} "
        f"runtime libraries in {destination}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.build.resolve(), args.destination.resolve())


if __name__ == "__main__":
    main()
