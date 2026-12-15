#!/bin/bash
#
# Build this CMake project remotely against AMD's Buildbarn RBE cluster
# (bb-rbe.amd.com -- the same cluster XLA's `rocm_rbe_internal` Bazel config
# talks to, see openxla/xla's build_tools/rocm/rocm_xla.bazelrc), instead of
# compiling locally.
#
# CMake has no native Remote Execution API client (unlike Bazel), so this
# wraps the compiler with `recc` (github.com/bloomberg/recc, now developed in
# the BuildGrid/buildbox monorepo), a ccache/distcc-like client that turns
# each compiler invocation into a remote-execution Action. recc has no
# prebuilt binary/package for any Linux distro (confirmed: the standalone
# recc GitLab repo is now archived/"Obsolete, merged into buildbox", and
# upstream's own install docs are "build it with CMake from source" -- the
# only prebuilt packaging anywhere is a macOS Homebrew formula), so
# tools/rbe_build_tools.sh builds it from source on first use and caches it.
# That's a separate script -- see its own header -- so the RBE client
# tooling (recc + its from-source abseil dependency) can be provisioned,
# debugged, or rebuilt independently of mori's own cmake configure/build; a
# cmake error during that step (e.g. "Could NOT find Protobuf"/"tomlplusplus
# not found") is a tools/rbe_build_tools.sh problem, not a mori one. Run both
# inside mori's own dev container (docker/Dockerfile.dev via
# docker/ci_run.sh) rather than on bare metal -- recc's build pulls in a pile
# of extra -dev packages and a from-source abseil build that you don't want
# polluting a host.
#
# Auth is via short-lived JWS bearer tokens from the internal
# token.bb-rbe.amd.com service (recc's RECC_ACCESS_TOKEN_PATH), the same
# scheme as XLA's `rocm_rbe_internal` config -- no local client certs needed,
# but this only reaches the cluster from the AMD internal network.
#
# ONLY REMOTE COMPILATION is covered here. `ctest` still runs locally on real
# GPU hardware afterward -- a real HIP compile (test_l2_flush.cpp, the full
# flag set CMake actually generates: project/ROCm -I/-isystem paths, HIP
# defines, GoogleTest from a FetchContent _deps dir) was hand-verified against
# a real bb-rbe.amd.com worker on the `linux_x64_gpu` pool end to end, so
# remote *compilation* is confirmed to work, not just theorized. Remote *test*
# execution was separately piloted and hits a different problem: a test
# binary dynamically links libamdhip64.so.7 etc. at runtime, and raw/generic
# command execution on this cluster does not reliably get real file content
# out of RBE_DOCKER_IMAGE (see note below) -- unresolved.
#
# KNOWN GAP, CLOSED: mori_application's RDMA code
# (src/application/transport/rdma/..., ibv_shim, the mlx5 provider,
# proxy_thread.cpp) used to fail remotely against rocm/tensorflow-build
# (the original RBE_DOCKER_IMAGE default): it needs libibverbs-dev's
# /usr/include/infiniband/*.h and openmpi's mpi.h, which that image doesn't
# have (it's a plain ROCm build image, no InfiniBand/MPI packages), and recc
# doesn't upload for you (see the toolchain-path note below for why).
#
# Fix: RBE_DOCKER_IMAGE now defaults to alekstheod/mori-ci:rocm10.1.0-ubuntu24.04
# -- mori's own CI image (docker/Dockerfile.dev +
# BASE_IMAGE=rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0,
# the exact recipe .github/workflows/ci.yml uses for its primary job), built
# and pushed public to Docker Hub since mori's CI never publishes it anywhere
# itself (confirmed via exhaustive grep of every workflow file: it builds
# `rocm/mori:ci` fresh/ephemerally every run). It has both missing headers.
#
# Simply swapping the image regressed *worse* at first though: EVERY file in
# mori_application_objs failed with "/opt/rocm-7.2.3/llvm/bin/clang++: No
# such file or directory", not just the ibverbs-dependent ones. Root cause
# (confirmed by direct inspection, not guessed): recc does not upload the
# compiler binary -- it treats absolute toolchain paths like
# /opt/rocm-7.2.3/... as something the *worker's own image* is expected to
# already provide, and just ships the path string. That path only existed
# on rocm/tensorflow-build because it's the exact same image this project's
# local dev container is built from, and CMake's own HIP-language detection
# had resolved+cached the real, versioned path
# (/opt/rocm-7.2.3/llvm/bin/clang++, reached locally via an
# update-alternatives symlink chain: /opt/rocm -> /etc/alternatives/rocm ->
# /opt/rocm-7.2.3) rather than the portable unversioned one. alekstheod/mori-ci
# only has ROCm at /opt/rocm directly (no /opt/rocm-7.2.3), so that exact
# resolved path didn't exist there -- every compile failed identically to a
# wrong $PATH, for a completely unrelated reason to the original gap.
#
# Real fix (see ROCM_CMAKE_ARGS in the main section below): force CMake onto
# the portable /opt/rocm path explicitly at configure time
# (-DROCM_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/amdclang++
# -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
# -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang), matching how mori's own CI
# images lay ROCm out (unversioned, directly under /opt/rocm -- see
# CMakeLists.txt's own MORI_ROCM_PATH default and its -DROCM_PATH= override,
# which this script's flags are just pre-filling). This path resolves on
# BOTH rocm/tensorflow-build (via the alternatives symlink) and
# alekstheod/mori-ci (as the real location), so it works for either image.
# Hand-verified end to end on a fresh build dir against alekstheod/mori-ci:
# mori_ibv_shim and mori_application (rdma.cpp, mlx5.cpp, mlx5_abi_parity.cpp,
# proxy_thread.cpp included) all compiled remotely with zero "No such file"
# errors. NOTE: this requires a *fresh* build dir -- CMake won't silently
# re-point an existing cache's already-resolved compiler path.
#
# WITH_MPI/BUILD_EXAMPLES note: alekstheod/mori-ci's openmpi mpi.h is at the
# standard Debian path (/usr/lib/x86_64-linux-gnu/openmpi/include/mpi.h, not
# /usr/include -- CMake's find_package(MPI) locates it via mpicc/pkg-config
# either way) and was NOT part of this gap. A WITH_MPI=OFF + BUILD_EXAMPLES=ON
# combination fails remotely on this image with "mpi.h file not found" /
# unknown MPI_COMM_WORLD -- but that's a self-inflicted CMake flag
# contradiction (mori's own CMakeLists.txt makes every example require MPI
# regardless of WITH_MPI), not an image or recc problem. Pass
# -DBUILD_EXAMPLES=OFF if you don't want MPI, or leave WITH_MPI on its
# default (which mori's CMakeLists.txt already turns on automatically
# whenever BUILD_EXAMPLES/BUILD_BENCHMARK are on).
#
# SECOND GAP, ALSO CLOSED: BUILD_PYBINDS (default ON) hit the exact same
# local-vs-remote toolchain-path problem, for Python instead of ROCm:
# src/pybind/CMakeLists.txt auto-detects Python via
# `python3 -c "import sys; print(sys.executable)"`. This dev pilot container
# has a second, from-source Python 3.11 under /usr/local that shadows the
# system package's python3.12 on $PATH, so CMake cached
# `-I/usr/local/include/python3.11` -- a path unique to this one container.
# alekstheod/mori-ci has no such from-source Python, so every mori_pybinds
# file failed remotely with "Python.h file not found". mori's own CI never
# hits this: its containers only ever have the one, system Python. Fix (see
# PYTHON_CMAKE_ARGS/detect_portable_python() below): walk /usr/bin/python3*
# for one whose sysconfig include dir is a real system path
# (/usr/include/pythonX.Y, not /usr/local/...) with Python.h actually there,
# skipping any whose symlink secretly resolves outside /usr/bin. Also needed
# `python3.12 -m pip install --break-system-packages pybind11` locally (the
# from-source Python had it; the system one didn't) -- that's a one-time
# container setup step, not something this script automates. Hand-verified
# end to end: a full build (application/RDMA, tests, pybinds, io, collective)
# against alekstheod/mori-ci exits 0 with both fixes in place.
#
# Pool/image notes (hand-verified, not guesses):
#   - Pool=default is this cluster's host-only ROCm-less compile pool
#     (ghcr.io/rocm/jax-build-ubu24.rocmless) -- real and reachable, but no
#     ROCm at all, so it cannot compile this project's HIP/AMDGCN device
#     kernels (`project(mori LANGUAGES HIP CXX C)`). Pool=linux_x64_gpu is a
#     separate, real GPU pool (confirmed by the user, not from any bazelrc)
#     and is what this script uses.
#   - RBE_DOCKER_IMAGE (below) is Buildbarn's actual knob for picking the
#     worker's container image -- found in XLA's own
#     build_tools/rocm/rocm_xla.bazelrc as `--action_env=RBE_DOCKER_IMAGE=...`
#     on its Buildbarn (`rocm_rbe_bb`) config. It's an *action environment
#     variable* (RECC_REMOTE_ENV_RBE_DOCKER_IMAGE here), not a platform
#     property -- unlike `container-image`, which XLA only sets on its
#     EngFlow (`linux_x64`) platform and which empirically makes every
#     linux_x64_gpu worker refuse to match ("No workers exist...") if set.
#     Do not resurrect `container-image` for this cluster.
#   - RBE_DOCKER_IMAGE does make the worker `docker pull` the given image
#     (confirmed: real pull logs from a `buildbarn-build-bb-worker-gpu-*`
#     pod), but raw/generic command execution of a path inside that image
#     (e.g. just running `rocminfo` or `/usr/bin/env` with no compile
#     involved) reproducibly fails with "No such file or directory" even
#     though directory/symlink structure resolves correctly -- true even for
#     XLA's own default rocmless image, so it's not an image problem.
#   - IMPORTANT, CORRECTING AN EARLIER WRONG CLAIM IN THIS FILE: a real
#     compile's compiler binary (/opt/rocm-7.2.3/llvm/bin/clang++ etc.) is
#     NOT actually uploaded by recc regardless of RECC_PROJECT_ROOT -- that
#     was a guess based on compiles happening to work, never confirmed by
#     actually swapping the image. Confirmed instead (see the
#     alekstheod/mori-ci paragraph above): recc treats toolchain paths like
#     /opt/rocm-7.2.3/... as something the worker's *image* is expected to
#     already provide, and does not upload their content -- so
#     RBE_DOCKER_IMAGE must actually contain the exact same toolchain path
#     CMAKE_CXX_COMPILER/CMAKE_HIP_COMPILER were configured with (which is
#     whatever local container built this project's CMakeCache.txt), or
#     every compile fails with "No such file or directory" for the
#     compiler itself, not just missing headers.
#
# RECC_PROJECT_ROOT is set to $SRC_DIR (not left default, not "/"): recc only
# includes a detected dependency (source file, project header) in the
# uploaded action if it falls inside RECC_PROJECT_ROOT -- anything outside is
# silently skipped (confirmed: compiling with an out-of-root source path
# fails remotely with clang++'s own "no such file" for the source, since it
# was never uploaded). RECC_PROJECT_ROOT is set to cover exactly the
# project's own tree (source + build dir, which the build dir setup below
# keeps nested under $SRC_DIR), deliberately leaving ROCm's /opt/rocm-*
# install outside it -- it doesn't need to be uploaded since, per the
# RBE_DOCKER_IMAGE note above, the worker's image is relied on to already
# have it at the identical path.
#
# Usage:
#   tools/rbe_build_tools.sh                                     builds/caches recc (optional -- rbe_build.sh does this itself if needed)
#   tools/rbe_build.sh [build] [-- <extra cmake args>]            builds mori (`build` is optional; no subcommand does the same thing)
#   tools/rbe_build.sh test <path-to-test-binary> [-- <args for the test binary>]
#   tools/rbe_build.sh test-all [build-dir] [-- <extra `ctest --show-only` args, e.g. -R <regex>>]
#
# The `test` form runs one already-built test binary on the cluster instead
# of building -- see the "remote test execution" section below for why this
# needs its own, different handling from a compile (recc's automatic
# dependency upload and toolchain-path handling are compile-only features).
# Hand-verified against alekstheod/mori-ci on linux_x64_gpu: both a pure-CPU
# test (test_flat_yaml) and a real GPU test (test_l2_flush) ran remotely and
# passed this way.
#
# The `test-all` form runs every CTest-registered test in a build dir
# (default: the one `build`/no-subcommand would use) remotely, one `test`-
# style run per test, and prints a pass/fail summary -- ctest itself is only
# used locally to enumerate tests (--show-only=json-v1), never to execute
# them.
#
# Env vars (all optional):
#   MORI_RBE_BUILD_DIR      Build directory, relative to the repo root
#                           (default: build_rbe)
#   MORI_RBE_JOBS           Parallel build jobs (default: nproc)
#   MORI_RBE_CACHE_DIR      Where recc/abseil are built/cached and the token
#                           is kept (default: ~/.cache/mori-rbe)
#   MORI_RBE_INSTANCE       Buildbarn instance name (default: "")
#   MORI_RBE_POOL           RECC_REMOTE_PLATFORM_Pool (default:
#                           "linux_x64_gpu", a real GPU pool -- see notes
#                           above)
#   MORI_RBE_OSFAMILY       RECC_REMOTE_PLATFORM_OSFamily (default: "Linux")
#   MORI_RBE_DOCKER_IMAGE   RECC_REMOTE_ENV_RBE_DOCKER_IMAGE, the worker's
#                           container image (default:
#                           alekstheod/mori-ci:rocm10.1.0-ubuntu24.04, a public
#                           rebuild of mori's own CI image -- see the KNOWN
#                           GAP note above, and ROCM_CMAKE_ARGS below for why
#                           the compiler path keeps resolving against it).
#                           Set empty to leave the worker's own default image
#                           in place (e.g. for Pool=default).
#   BB_RBE_TOKEN_URL        Token service URL
#                           (default: https://token.bb-rbe.amd.com/token)
#   MORI_RBE_NO_BES         Set to disable dashboard (BES) reporting of this
#                           build's start/finish on portal.bb-rbe.amd.com --
#                           see the BES section below. Best-effort either
#                           way; never fails the build.

set -euo pipefail

# Usage says `[-- <extra cmake args>]`, so strip a leading `--` -- cmake
# itself doesn't understand it as a bare argument.
if [[ "${1:-}" == "--" ]]; then
  shift
fi

# ============================ config ============================

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Kept under $SRC_DIR deliberately, so RECC_PROJECT_ROOT=$SRC_DIR (below)
# covers both the source tree and the build dir's generated deps (e.g.
# FetchContent'd googletest headers) in one shot.
BUILD_DIR="$SRC_DIR/${MORI_RBE_BUILD_DIR:-build_rbe}"
TOKEN_URL="${BB_RBE_TOKEN_URL:-https://token.bb-rbe.amd.com/token}"
TOKEN_REFRESH_SECONDS=1200 # 20 min; tokens are valid 3h

RBE_POOL="${MORI_RBE_POOL:-linux_x64_gpu}"
RBE_OSFAMILY="${MORI_RBE_OSFAMILY:-Linux}"
RBE_INSTANCE="${MORI_RBE_INSTANCE:-}"
RBE_DOCKER_IMAGE="${MORI_RBE_DOCKER_IMAGE:-alekstheod/mori-ci:rocm10.1.0-ubuntu24.04}"

log() { echo "[rbe_build] $*" >&2; }
die() {
  echo "[rbe_build] error: $*" >&2
  exit 1
}

# Provisions recc (builds/caches it from source if not already built) --
# defines build_recc, RECC_BIN, CACHE_DIR, JOBS, etc. See that script's own
# header for why this is split out: recc/abseil provisioning is independent
# of mori's own cmake configure/build and is the thing most likely to break
# on a host missing one of its -dev package dependencies.
source "$SRC_DIR/tools/rbe_build_tools.sh"

TOKEN_FILE="$CACHE_DIR/token"

# ============================ BES (dashboard visibility) ============================
#
# Optional, best-effort: reports each build's start/finish to the BES (Build
# Event Service) stream at bes.bb-rbe.amd.com so it shows up as an
# "invocation" on portal.bb-rbe.amd.com -- confirmed working end to end
# against that cluster's real, unmodified buildbarn/bb-portal instance (see
# tools/rbe_bes_wrapper.py's own docstring for the full story, including
# what bb-portal's own source turned out to actually require). recc itself
# has zero BES support -- rbe_bes_wrapper.py is a separate component this
# just shells out to around the real build.
#
# This never fails the build: proto-stub setup and every BES RPC are
# best-effort -- any failure just logs a warning and the actual remote
# compile proceeds regardless. Disable entirely with MORI_RBE_NO_BES=1.

BES_PROTO_PATH="$CACHE_DIR/bes_pb_out"
BES_STATE_FILE="$CACHE_DIR/bes_state.json"
BES_WRAPPER="$SRC_DIR/tools/rbe_bes_wrapper.py"
BES_ENABLED=

build_bes_protos() {
  [[ -f "$BES_PROTO_PATH/google/devtools/build/v1/publish_build_event_pb2.py" ]] && return 0

  python3 -c "import grpc, grpc_tools.protoc" >/dev/null 2>&1 \
    || python3 -m pip install --quiet grpcio grpcio-tools \
    || { log "BES: couldn't install grpcio/grpcio-tools, skipping dashboard reporting"; return 1; }

  # Mirrors tools/rbe_bes_wrapper.py's documented one-time setup exactly.
  local src="$CACHE_DIR/bes_proto_src"
  local gapi="https://raw.githubusercontent.com/googleapis/googleapis/master"
  local bazel="https://raw.githubusercontent.com/bazelbuild/bazel/master"
  local fetch_gapi=(
    google/devtools/build/v1/publish_build_event.proto
    google/devtools/build/v1/build_status.proto
    google/devtools/build/v1/build_events.proto
    google/api/annotations.proto google/api/http.proto
    google/api/client.proto google/api/field_behavior.proto
    google/api/launch_stage.proto google/rpc/status.proto
  )
  local fetch_bazel=(
    src/main/java/com/google/devtools/build/lib/buildeventstream/proto/build_event_stream.proto
    src/main/protobuf/command_line.proto
    src/main/protobuf/invocation_policy.proto
    src/main/protobuf/option_filters.proto
    src/main/protobuf/action_cache.proto
    src/main/protobuf/failure_details.proto
    src/main/protobuf/strategy_policy.proto
    src/main/java/com/google/devtools/build/lib/packages/metrics/package_load_metrics.proto
    src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis/proto/analysis_cache_service_metadata_status.proto
  )
  mkdir -p "$src"
  local f
  for f in "${fetch_gapi[@]}"; do
    [[ -f "$src/$f" ]] && continue
    mkdir -p "$src/$(dirname "$f")"
    curl -fsSL "$gapi/$f" -o "$src/$f" || { log "BES: failed to fetch $f, skipping dashboard reporting"; return 1; }
  done
  for f in "${fetch_bazel[@]}"; do
    [[ -f "$src/$f" ]] && continue
    mkdir -p "$src/$(dirname "$f")"
    curl -fsSL "$bazel/$f" -o "$src/$f" || { log "BES: failed to fetch $f, skipping dashboard reporting"; return 1; }
  done

  mkdir -p "$BES_PROTO_PATH"
  (
    cd "$src" && python3 -m grpc_tools.protoc -I. \
      --python_out="$BES_PROTO_PATH" --grpc_python_out="$BES_PROTO_PATH" \
      google/devtools/build/v1/publish_build_event.proto \
      google/devtools/build/v1/build_status.proto \
      google/devtools/build/v1/build_events.proto \
      src/main/java/com/google/devtools/build/lib/buildeventstream/proto/build_event_stream.proto \
      src/main/protobuf/command_line.proto src/main/protobuf/invocation_policy.proto \
      src/main/protobuf/option_filters.proto src/main/protobuf/action_cache.proto \
      src/main/protobuf/failure_details.proto src/main/protobuf/strategy_policy.proto \
      src/main/java/com/google/devtools/build/lib/packages/metrics/package_load_metrics.proto \
      src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis/proto/analysis_cache_service_metadata_status.proto \
      google/api/annotations.proto google/api/http.proto google/api/client.proto \
      google/api/field_behavior.proto google/api/launch_stage.proto
  ) || { log "BES: protoc compile failed, skipping dashboard reporting"; return 1; }
}

report_bes_start() {
  [[ -n "${MORI_RBE_NO_BES:-}" ]] && return 0
  [[ -f "$BES_WRAPPER" ]] || return 0
  command -v python3 >/dev/null 2>&1 || { log "BES: python3 not found, skipping dashboard reporting"; return 0; }
  build_bes_protos || return 0
  if BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
      python3 "$BES_WRAPPER" start; then
    BES_ENABLED=1
  else
    log "BES: failed to start dashboard reporting (continuing build without it)"
  fi
}

report_bes_finish() {
  [[ -n "$BES_ENABLED" ]] || return 0
  local flag=--success
  [[ "$1" -eq 0 ]] || flag=--failure
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    python3 "$BES_WRAPPER" finish "$flag" \
    || log "BES: failed to report build finish (non-fatal)"
}

# Sends the real cmake invocation(s) as the invocation's displayed command
# line -- see tools/rbe_bes_wrapper.py's docstring/`cmdline` subcommand for
# why this (an OptionsParsed bazel_event) is what bb-portal actually reads
# for that, as opposed to BuildStarted's own (unused by bb-portal) fields.
report_bes_cmdline() {
  [[ -n "$BES_ENABLED" ]] || return 0
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    python3 "$BES_WRAPPER" cmdline "$@" \
    || log "BES: failed to report command line (non-fatal)"
}

# Relays a captured build-log file (real cmake configure+build stdout/stderr)
# as the invocation's build log -- see tools/rbe_bes_wrapper.py's docstring/
# `log` subcommand for the Progress/opaque_count mechanism this uses.
report_bes_log() {
  [[ -n "$BES_ENABLED" ]] || return 0
  local file="$1"
  [[ -s "$file" ]] || return 0
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    python3 "$BES_WRAPPER" log "$file" \
    || log "BES: failed to report build log (non-fatal)"
}

# ============================ auth token ============================

refresh_token() {
  local response token
  response=$(curl -fsS "$TOKEN_URL") || die "failed to fetch RBE token from $TOKEN_URL"
  token=$(printf '%s' "$response" \
    | grep -o '"token"[[:space:]]*:[[:space:]]*"[^"]*"' \
    | sed -E 's/.*:[[:space:]]*"([^"]*)"/\1/')
  [[ -n "$token" ]] || die "no token in response from $TOKEN_URL"
  # recc reads this file raw (trims whitespace, prepends "Bearer " itself) --
  # see buildboxcommon_reloadtokenauthenticator.cpp. No JSON, no prefix.
  printf '%s' "$token" >"$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
}

start_token_refresh_loop() {
  (
    while sleep "$TOKEN_REFRESH_SECONDS"; do
      refresh_token || log "token refresh failed, keeping the old one"
    done
  ) &
  TOKEN_REFRESH_PID=$!
}

cleanup() {
  [[ -n "${TOKEN_REFRESH_PID:-}" ]] && kill "$TOKEN_REFRESH_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ============================ remote test execution ============================
#
# `tools/rbe_build.sh test <binary>` runs one already-built test binary on
# the cluster. This is a separate code path from the build above because
# recc's automatic dependency upload and toolchain-path handling are
# compile-only features -- running a plain binary is a "generic command" to
# recc, which:
#   - runs it LOCALLY by default (RECC_FORCE_REMOTE=1 below overrides that)
#   - uploads NOTHING automatically: every project-local input (the binary
#     itself, and any project-local .so it links) must be listed by hand via
#     RECC_DEPS_OVERRIDE
#   - does not fix up the binary's baked-in RUNPATH. CMake sets that to an
#     ABSOLUTE path under $BUILD_DIR (confirmed via readelf -d), which
#     doesn't exist on the remote worker, so LD_LIBRARY_PATH has to be
#     overridden with a path *relative* to the binary's own directory --
#     that's what the Merkle tree reconstructs the project's relative layout
#     under, since RECC_PROJECT_ROOT-relative paths (not absolute ones) are
#     what actually survives the trip to the worker (see the
#     RECC_PROJECT_ROOT note at the top of this file). /opt/rocm/lib is
#     assumed already present in RBE_DOCKER_IMAGE, same as the compiler
#     toolchain -- not something this function needs to upload or relocate.
# Hand-verified end to end against alekstheod/mori-ci on linux_x64_gpu: both
# a pure-CPU test (test_flat_yaml) and a real GPU test (test_l2_flush,
# L2Flush.OnlyUncachedAndOnlyWhenEnabled) ran remotely and passed this way.
#
# Dependency discovery below walks `readelf -d` NEEDED entries and searches
# the binary's own build tree by filename, rather than asking `ldd`/the live
# dynamic linker to resolve the binary's baked-in RUNPATH. That RUNPATH is an
# ABSOLUTE, build-time path (e.g. /workspace/mori/..., the container mount
# point that built this binary) -- if this script is run from somewhere else
# where the project happens to sit at a different absolute path (confirmed:
# running it directly on the bare host, where the same tree is at
# /home/atheodor/projects/mori instead of /workspace/mori), `ldd` can't
# resolve that path at all and prints "=> not found", silently dropping the
# dependency instead of erroring -- it looked like a fully-working detection
# step as long as every verification happened to run inside the one
# container whose mount point matched the RUNPATH.
is_assumed_remote_lib() {
  local soname="$1" d
  ldconfig -p 2>/dev/null | awk -v s="$soname" '$1==s{f=1} END{exit !f}' && return 0
  # Also check well-known system/ROCm/amdgpu dirs directly by soname (not by
  # resolving the binary's own RUNPATH): covers a host whose ldconfig cache
  # doesn't list one of these for some reason. Mirrors what RBE_DOCKER_IMAGE
  # is assumed to already provide, same spirit as the compiler-toolchain-path
  # note at the top of this file.
  for d in /opt/rocm/lib /opt/rocm/lib64 /opt/amdgpu/lib/x86_64-linux-gnu \
    /opt/amdgpu/lib64 /usr/lib/x86_64-linux-gnu /usr/lib /usr/lib64 /lib /lib64; do
    [[ -e "$d/$soname" ]] && return 0
  done
  return 1
}
needed_sonames() {
  readelf -d "$1" 2>/dev/null | sed -n 's/.*(NEEDED)[^][]*\[\(.*\)\]/\1/p'
}
run_remote_test() {
  local binary="${1:-}"
  [[ -n "$binary" ]] || die "usage: tools/rbe_build.sh test <path-to-test-binary> [-- <args for the test binary>]"
  shift
  if [[ "${1:-}" == "--" ]]; then
    shift
  fi

  local resolved_binary
  resolved_binary="$(realpath -e "$binary" 2>/dev/null)" || die "test binary not found: $binary"
  binary="$resolved_binary"
  [[ -x "$binary" ]] || die "not an executable: $binary"
  local binary_dir
  binary_dir="$(dirname "$binary")"

  mkdir -p "$CACHE_DIR"
  build_recc
  refresh_token

  export RECC_SERVER="https://exec.bb-rbe.amd.com"
  export RECC_CAS_SERVER="https://cas.bb-rbe.amd.com"
  export RECC_ACTION_CACHE_SERVER="https://cas.bb-rbe.amd.com"
  export RECC_INSTANCE="$RBE_INSTANCE"
  export RECC_CAS_INSTANCE="$RBE_INSTANCE"
  export RECC_ACTION_CACHE_INSTANCE="$RBE_INSTANCE"
  export RECC_ACCESS_TOKEN_PATH="$TOKEN_FILE"
  export RECC_REMOTE_PLATFORM_Pool="$RBE_POOL"
  export RECC_REMOTE_PLATFORM_OSFamily="$RBE_OSFAMILY"
  if [[ -n "$RBE_DOCKER_IMAGE" ]]; then
    export RECC_REMOTE_ENV_RBE_DOCKER_IMAGE="$RBE_DOCKER_IMAGE"
  fi
  export RECC_PROJECT_ROOT="$SRC_DIR"
  export RECC_FORCE_REMOTE=1

  # Discover project-local shared-library deps by walking NEEDED entries
  # (transitively) and searching this binary's own build dir by filename --
  # see the function comment above for why this doesn't use ldd/RUNPATH
  # resolution. test_build_dir is the top-level build directory the binary
  # lives under (first path component under $SRC_DIR).
  local rel_to_src test_build_dir
  rel_to_src="${binary#"$SRC_DIR"/}"
  test_build_dir="$SRC_DIR/${rel_to_src%%/*}"

  local -A seen_soname=()
  local queue=("$binary") deps="$binary" ld_path="/opt/rocm/lib"
  local cur soname depfile rel
  while ((${#queue[@]})); do
    cur="${queue[0]}"
    queue=("${queue[@]:1}")
    while IFS= read -r soname; do
      [[ -n "$soname" ]] || continue
      [[ -n "${seen_soname[$soname]:-}" ]] && continue
      seen_soname[$soname]=1
      is_assumed_remote_lib "$soname" && continue
      depfile=$(find "$test_build_dir" -name "$soname" -print -quit 2>/dev/null)
      if [[ -z "$depfile" ]]; then
        log "warning: couldn't locate '$soname' (not in ldconfig/known system" \
          "dirs, not found under $test_build_dir) -- remote run may fail"
        continue
      fi
      depfile="$(realpath -e "$depfile")"
      deps="$deps,$depfile"
      rel="$(realpath --relative-to="$binary_dir" "$(dirname "$depfile")")"
      case ":$ld_path:" in *":$rel:"*) ;; *) ld_path="$ld_path:$rel" ;; esac
      queue+=("$depfile")
    done < <(needed_sonames "$cur")
  done
  export RECC_DEPS_OVERRIDE="$deps"
  export RECC_REMOTE_ENV_LD_LIBRARY_PATH="$ld_path"

  log "recc: $RECC_BIN"
  log "running remotely: $binary $* (pool=$RBE_POOL${RBE_DOCKER_IMAGE:+ image=$RBE_DOCKER_IMAGE})"
  log "deps: $deps"
  log "LD_LIBRARY_PATH: $ld_path"

  # recc rewrites an absolute argv[0] under RECC_PROJECT_ROOT into a path
  # relative to cwd for the remote command -- once that cwd is $binary_dir
  # itself, the rewritten path is a bare filename with no "/" in it, which a
  # plain exec() won't find without an explicit "./" (the remote worker's
  # $PATH correctly has no "." in it). Pass it pre-relativized instead.
  cd "$binary_dir"
  "$RECC_BIN" "./$(basename "$binary")" "$@"
}

# `tools/rbe_build.sh test-all [build-dir] [-- <extra ctest --show-only args,
# e.g. -R <regex>>]` runs every CTest-registered test in a build dir
# remotely, one run_remote_test() call per test (same mechanism as `test`
# above, including its dependency discovery) -- ctest itself is only used
# locally to *enumerate* tests (--show-only=json-v1 just reads
# CTestTestfile.cmake, no execution), never to run them. Each test runs in
# its own subshell so one die()/exit (e.g. a stale/missing binary) only
# drops that test, not the whole run -- failures are collected and reported
# in a summary at the end, matching ctest's own pass/fail-count style.
run_all_remote_tests() {
  local build_dir="$BUILD_DIR"
  if [[ -n "${1:-}" && "$1" != "--" ]]; then
    build_dir="$(realpath -e "$1" 2>/dev/null)" || die "build directory not found: $1"
    shift
  fi
  if [[ "${1:-}" == "--" ]]; then
    shift
  fi
  [[ -d "$build_dir" ]] || die "build directory not found: $build_dir"
  command -v ctest >/dev/null 2>&1 || die "ctest not found (needed locally just to enumerate tests, not to run them)"

  local json
  json="$(cd "$build_dir" && ctest --show-only=json-v1 "$@" 2>/dev/null)" \
    || die "ctest --show-only=json-v1 failed in $build_dir"

  local lines
  lines="$(python3 -c '
import json, sys, base64
d = json.load(sys.stdin)
for t in d.get("tests", []):
    name = t.get("name", "")
    cmd = t.get("command", [])
    fields = [base64.b64encode(name.encode()).decode()]
    fields += [base64.b64encode(c.encode()).decode() for c in cmd]
    print("\t".join(fields))
' <<<"$json")" || die "failed to parse ctest --show-only=json-v1 output"

  [[ -n "$lines" ]] || die "no tests found in $build_dir (ctest --show-only=json-v1 returned none)"

  local total=0 passed=0 failed_names=()
  local line field name cmd status
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    local -a fields=() cmd=()
    IFS=$'\t' read -r -a fields <<<"$line"
    name="$(base64 -d <<<"${fields[0]}")"
    for field in "${fields[@]:1}"; do
      cmd+=("$(base64 -d <<<"$field")")
    done
    [[ ${#cmd[@]} -gt 0 ]] || { log "skip $name: empty command"; continue; }

    total=$((total + 1))
    log "=== [$total] $name ==="
    if (run_remote_test "${cmd[@]}"); then
      passed=$((passed + 1))
    else
      failed_names+=("$name")
    fi
  done <<<"$lines"

  log ""
  log "$passed/$total tests passed"
  if ((${#failed_names[@]} > 0)); then
    log "failed: ${failed_names[*]}"
    return 1
  fi
  return 0
}

# ============================ main ============================

if [[ "${1:-}" == "test" ]]; then
  shift
  run_remote_test "$@"
  exit $?
fi

if [[ "${1:-}" == "test-all" ]]; then
  shift
  run_all_remote_tests "$@"
  exit $?
fi

# `build` is an explicit, optional spelling of the default action (no
# subcommand does the same thing) -- exists for symmetry with `test`/
# `test-all` so a caller can always name what it wants to do.
if [[ "${1:-}" == "build" ]]; then
  shift
  # Same "--" stripping the top-of-file one does for the no-subcommand form
  # (cmake doesn't understand a bare "--" argument).
  if [[ "${1:-}" == "--" ]]; then
    shift
  fi
fi

mkdir -p "$CACHE_DIR"
build_recc
refresh_token
start_token_refresh_loop

# NOTE: recc's own URL normalizer (recc/env.cpp Env::backwardsCompatibleURL)
# only recognizes http://, https:// and unix: prefixes -- unlike Bazel's
# grpc(s):// convention. Using grpcs:// here gets silently double-prefixed
# into "http://grpcs://..." and fails. https:// gets recc the same TLS
# channel Bazel's grpcs:// does (verified by hand against this cluster).
export RECC_SERVER="https://exec.bb-rbe.amd.com"
export RECC_CAS_SERVER="https://cas.bb-rbe.amd.com"
export RECC_ACTION_CACHE_SERVER="https://cas.bb-rbe.amd.com"
export RECC_INSTANCE="$RBE_INSTANCE"
export RECC_CAS_INSTANCE="$RBE_INSTANCE"
export RECC_ACTION_CACHE_INSTANCE="$RBE_INSTANCE"
export RECC_ACCESS_TOKEN_PATH="$TOKEN_FILE"
# Pool/OSFamily: Pool=linux_x64_gpu is a real GPU pool on this cluster
# (confirmed reachable and schedulable, not from any bazelrc -- see the pool
# notes at the top of this file). OSFamily=Linux comes from this cluster's
# actual @local_config_rocm//rocm:linux_x64_bb platform() exec_properties.
export RECC_REMOTE_PLATFORM_Pool="$RBE_POOL"
export RECC_REMOTE_PLATFORM_OSFamily="$RBE_OSFAMILY"
if [[ -n "$RBE_DOCKER_IMAGE" ]]; then
  # An *action env var*, not a platform property -- see the RBE_DOCKER_IMAGE
  # note at the top of this file for why (and why `container-image` doesn't
  # work here). Hand-verified end to end: a real HIP compile executed on a
  # linux_x64_gpu worker running this image.
  export RECC_REMOTE_ENV_RBE_DOCKER_IMAGE="$RBE_DOCKER_IMAGE"
fi
# See the RECC_PROJECT_ROOT note at the top of this file: must cover the
# source tree and build dir (both under $SRC_DIR -- see BUILD_DIR above) so
# recc doesn't silently skip project sources/headers. /opt/rocm-* is
# deliberately left outside it -- the worker's image is relied on to already
# have the toolchain at the identical path (see ROCM_CMAKE_ARGS below for how
# that path is kept portable between the local container and the worker).
export RECC_PROJECT_ROOT="$SRC_DIR"

log "recc: $RECC_BIN"
log "executor: $RECC_SERVER  cas: $RECC_CAS_SERVER  instance: '${RBE_INSTANCE}'"
log "platform: Pool=$RBE_POOL OSFamily=$RBE_OSFAMILY${RBE_DOCKER_IMAGE:+ RBE_DOCKER_IMAGE=$RBE_DOCKER_IMAGE}"

report_bes_start

# Captured so `log` can relay the real cmake output to the dashboard
# afterward -- tee'd rather than plain-redirected so it still shows up live
# on the user's own terminal exactly as before.
BUILD_LOG="$CACHE_DIR/last_build.log"
mkdir -p "$CACHE_DIR" "$BUILD_DIR"
: >"$BUILD_LOG"

# ROCM_CMAKE_ARGS: force CMake onto the portable, unversioned /opt/rocm path
# (see the KNOWN GAP note at the top of this file) instead of whatever
# absolute, possibly-versioned path its own HIP-language detection would
# otherwise resolve and cache (e.g. /opt/rocm-7.2.3/llvm/bin/clang++ on a
# container that reaches ROCm through an update-alternatives symlink). recc
# ships that exact path string to the remote worker, so it only resolves
# there if RBE_DOCKER_IMAGE's own ROCm also lives at /opt/rocm -- true both
# for rocm/tensorflow-build (via the same alternatives symlink) and for
# alekstheod/mori-ci (as the real, unversioned install location). Guarded on
# the local path actually existing so this is a no-op off a ROCm-less
# container (e.g. Pool=default).
ROCM_CMAKE_ARGS=()
if [[ -x /opt/rocm/llvm/bin/amdclang++ ]]; then
  ROCM_CMAKE_ARGS=(
    -DROCM_PATH=/opt/rocm
    -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/amdclang++
    -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
    -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang
  )
fi

# PYTHON_CMAKE_ARGS: same portable-path problem as ROCM_CMAKE_ARGS above, for
# BUILD_PYBINDS. src/pybind/CMakeLists.txt auto-detects Python via
# `python3 -c "import sys; print(sys.executable)"`, i.e. whatever `python3`
# resolves to first on $PATH -- hand-verified to matter: this dev pilot
# container has a second, from-source Python 3.11 under /usr/local (shadowing
# the system package's /usr/bin/python3.12 on $PATH), and CMake happily
# detected and cached that one, baking in `-I/usr/local/include/python3.11`.
# That path is specific to this one container; alekstheod/mori-ci has no such
# from-source Python at all, so every mori_pybinds file failed remotely with
# "Python.h file not found" -- not an image or recc problem, same
# local-vs-remote path mismatch as the ROCm one. mori's own CI never hits
# this because its containers only ever have the one, system Python.
#
# Fix: walk /usr/bin/python3* for one whose sysconfig include dir is an
# actual portable system path (/usr/include/pythonX.Y, as opposed to e.g.
# /usr/local/include/pythonX.Y) and has Python.h there, skipping any that's
# secretly a symlink resolving outside /usr/bin (that's what shadowed us
# here). Hand-verified end to end against alekstheod/mori-ci: resolves to
# /usr/bin/python3.12 on both this container and that image, with matching
# /usr/include/python3.12 on both sides.
detect_portable_python() {
  local cand resolved inc
  for cand in /usr/bin/python3 /usr/bin/python3.*; do
    [[ -x "$cand" ]] || continue
    resolved=$(readlink -f "$cand") || continue
    [[ "$resolved" == /usr/bin/* ]] || continue
    inc=$("$cand" -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null) || continue
    [[ "$inc" == /usr/include/* && -f "$inc/Python.h" ]] || continue
    echo "$cand"
    return 0
  done
  return 1
}
PYTHON_CMAKE_ARGS=()
if PORTABLE_PYTHON=$(detect_portable_python); then
  PYTHON_CMAKE_ARGS=(-DPYTHON_EXECUTABLE="$PORTABLE_PYTHON")
fi

CONFIGURE_CMDLINE="cmake -S $SRC_DIR -B $BUILD_DIR -DCMAKE_C_COMPILER_LAUNCHER=$RECC_BIN -DCMAKE_CXX_COMPILER_LAUNCHER=$RECC_BIN -DCMAKE_HIP_COMPILER_LAUNCHER=$RECC_BIN ${ROCM_CMAKE_ARGS[*]} ${PYTHON_CMAKE_ARGS[*]} $*"
BUILD_CMDLINE="cmake --build $BUILD_DIR -j $JOBS"
report_bes_cmdline "$CONFIGURE_CMDLINE" "$BUILD_CMDLINE"

BUILD_STATUS=0
# set +e/-e around each piped command: under `pipefail` (set at the top of
# this script), `set -e` would abort on a non-zero pipeline exit status
# before PIPESTATUS could be read, taking the cmake exit code with it.
set +e
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_C_COMPILER_LAUNCHER="$RECC_BIN" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$RECC_BIN" \
  -DCMAKE_HIP_COMPILER_LAUNCHER="$RECC_BIN" \
  "${ROCM_CMAKE_ARGS[@]}" \
  "${PYTHON_CMAKE_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$BUILD_LOG"
BUILD_STATUS=${PIPESTATUS[0]}
set -e

if [[ "$BUILD_STATUS" -eq 0 ]]; then
  set +e
  cmake --build "$BUILD_DIR" -j "$JOBS" 2>&1 | tee -a "$BUILD_LOG"
  BUILD_STATUS=${PIPESTATUS[0]}
  set -e
fi

report_bes_log "$BUILD_LOG"
report_bes_finish "$BUILD_STATUS"

if [[ "$BUILD_STATUS" -ne 0 ]]; then
  exit "$BUILD_STATUS"
fi

log "done. Binaries are in $BUILD_DIR; run tests locally, e.g.:  cd $BUILD_DIR && ctest --output-on-failure"
