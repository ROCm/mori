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
runner=()
if [[ "$mode" == thread ]]; then
  export TSAN_OPTIONS=die_after_fork=0
  if (( $(cat /proc/sys/vm/mmap_rnd_bits) > 28 )); then
    runner=(setarch "$(uname -m)" -R)
  fi
fi
"${runner[@]}" ctest --test-dir "$build" -R '^ras_' --no-tests=error --output-on-failure "$@"
