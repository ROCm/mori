#!/usr/bin/env bash
# From the MORI root: bash tests/cpp/ras/run_msan.sh
set -euo pipefail

build=build_ras_msan
mkdir -p "$build"
build=$(cd "$build" && pwd)
libcxx_source="$build/llvm-project"
libcxx_build="$build/libcxx-build"
libcxx_prefix="$build/libcxx-msan"

cmake_args=(
  -DBUILD_RAS=ON -DBUILD_TESTS=ON -DBUILD_IO=OFF
  -DBUILD_EXAMPLES=OFF -DBUILD_PYBINDS=OFF -DBUILD_OPS=OFF
  -DBUILD_SHMEM=OFF -DBUILD_CCO=OFF -DBUILD_COLLECTIVE=OFF
  -DBUILD_METRICS=OFF
)

# Let MORI's normal CMake configuration select the host compiler, then use that
# same compiler for libc++ and the test binaries.
cmake -S . -B "$build" "${cmake_args[@]}" -DMORI_RAS_SANITIZE=
cxx=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
cc=$(sed -n 's/^CMAKE_C_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
if [[ -z "$cxx" || -z "$cc" ]]; then
  echo "Could not read C and C++ compilers from $build/CMakeCache.txt" >&2
  exit 2
fi
compiler_version=$("$cxx" --version)
if [[ "${compiler_version,,}" != *clang* ]]; then
  echo "MemorySanitizer requires Clang; MORI selected: $cxx" >&2
  exit 2
fi
llvm_major=$(
  printf '%s\n' "$compiler_version" |
    sed -nE 's/.*clang version ([0-9]+)\..*/\1/ip' |
    head -1
)
if [[ -z "$llvm_major" ]]; then
  echo "Could not determine the LLVM major version from $cxx" >&2
  exit 2
fi

llvm_tag="llvmorg-${llvm_major}.1.0"
llvm_repo=https://github.com/llvm/llvm-project.git
# ROCm can ship a development Clang whose upstream release tag doesn't exist.
# Build its runtimes from the exact source revision recorded by the compiler.
if [[ "$compiler_version" =~ (https://github.com/[^\ ]+/llvm-project.git)\ ([a-f0-9]{40}) ]]; then
  llvm_repo=${BASH_REMATCH[1]}
  llvm_tag=${BASH_REMATCH[2]}
fi
if [[ ! -d "$libcxx_source/runtimes" ]]; then
  git init "$libcxx_source"
  git -C "$libcxx_source" remote add origin "$llvm_repo"
  git -C "$libcxx_source" sparse-checkout set runtimes cmake libcxx libcxxabi llvm/cmake llvm/include llvm/utils
  git -C "$libcxx_source" fetch --depth 1 --filter=blob:none origin "$llvm_tag"
  git -C "$libcxx_source" checkout --detach FETCH_HEAD
fi
git -C "$libcxx_source" sparse-checkout add libc

cmake -S "$libcxx_source/runtimes" -B "$libcxx_build" \
  -DLLVM_ENABLE_RUNTIMES='libcxx;libcxxabi' \
  -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$libcxx_prefix" \
  -DLLVM_USE_SANITIZER=Memory \
  -DCMAKE_C_FLAGS='-fsanitize=memory -fno-omit-frame-pointer' \
  -DCMAKE_CXX_FLAGS='-fsanitize=memory -fno-omit-frame-pointer' \
  -DLIBCXX_INCLUDE_TESTS=OFF -DLIBCXX_INCLUDE_BENCHMARKS=OFF \
  -DLIBCXXABI_INCLUDE_TESTS=OFF \
  -DLIBCXX_ENABLE_STATIC=OFF -DLIBCXXABI_ENABLE_STATIC=OFF \
  -DLIBCXXABI_USE_LLVM_UNWINDER=OFF
cmake --build "$libcxx_build" --target install-cxx install-cxxabi \
  -j "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"

cmake -S . -B "$build" "${cmake_args[@]}" \
  -DMORI_RAS_SANITIZE=memory \
  -DMORI_RAS_MSAN_LIBCXX_ROOT="$libcxx_prefix"
cmake --build "$build" --target ras_tests -j "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"

# CI can build here, then run the same tests on a hosted Ubuntu worker.
if [[ "${MORI_RAS_BUILD_ONLY:-0}" == 1 ]]; then
  exit 0
fi

export MSAN_OPTIONS="${MSAN_OPTIONS:-halt_on_error=1:exit_code=86}"
ctest --test-dir "$build" -R '^ras_' --no-tests=error --output-on-failure "$@"
