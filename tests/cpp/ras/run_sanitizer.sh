#!/usr/bin/env bash
# From the MORI root: bash tests/cpp/ras/run_sanitizer.sh address,undefined
set -euo pipefail
mode=${1:?pass address,undefined or thread}
case "$mode" in address,undefined|thread) ;; *) echo "Unsupported sanitizer: $mode" >&2; exit 2 ;; esac
shift
build="build_ras_${mode//,/_}"
cmake -S . -B "$build" \
  -DBUILD_RAS=ON -DBUILD_IO=ON -DBUILD_TESTS=ON -DMORI_RAS_SANITIZE="$mode" \
  -DBUILD_EXAMPLES=OFF -DBUILD_PYBINDS=OFF -DBUILD_OPS=OFF -DBUILD_SHMEM=OFF \
  -DBUILD_CCO=OFF -DBUILD_COLLECTIVE=OFF -DBUILD_METRICS=OFF
cmake --build "$build" -j "${CMAKE_BUILD_PARALLEL_LEVEL:-8}" --target ras_tests
# CI can build here, then run the same tests on a hosted Ubuntu worker.
if [[ "${MORI_RAS_BUILD_ONLY:-0}" == 1 ]]; then
  exit 0
fi

if [[ "$mode" == thread ]]; then
  export TSAN_OPTIONS=die_after_fork=0
fi
ctest --test-dir "$build" -R '^ras_' --no-tests=error --output-on-failure "$@"
