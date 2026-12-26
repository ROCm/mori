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
#   tools/rbe_build.sh trace [build-dir]                          converts a Ninja build's .ninja_log into a Perfetto/Chrome trace.json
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
# style run per test -- concurrently, bounded by $MORI_RBE_TEST_JOBS (default
# 4), each with its own log file under $CACHE_DIR/test_logs/ -- and prints a
# pass/fail summary at the end. ctest itself is only used locally to
# enumerate tests (--show-only=json-v1), never to execute them.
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
#   MORI_RBE_TEST_JOBS      How many `test-all` tests to run concurrently
#                           (default: 4). Each is an independent remote call
#                           on $MORI_RBE_POOL, so this is really "how many
#                           GPU test slots to use on that pool at once", not
#                           a local-CPU knob like MORI_RBE_JOBS above --
#                           raise it cautiously if the pool is shared.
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
# Name of the per-action worker-identity log recc's patched build writes into
# the build dir (see tools/rbe_build_tools.sh's RECC_WORKER_LOG_FILE patch,
# and run_trace's merge step below) -- shared between the main build flow
# (which sets $RECC_WORKER_LOG_FILE to this, under $BUILD_DIR) and run_trace
# (which looks for it under whatever build-dir it was given).
RECC_WORKER_LOG_BASENAME=".recc_worker_log.tsv"
TOKEN_URL="${BB_RBE_TOKEN_URL:-https://token.bb-rbe.amd.com/token}"
TOKEN_REFRESH_SECONDS=1200 # 20 min; tokens are valid 3h

RBE_POOL="${MORI_RBE_POOL:-linux_x64_multigpu_2}"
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
# Every report_bes_* call below is prefixed with `flock "$BES_LOCK_FILE"`:
# each one is a one-shot `python3 rbe_bes_wrapper.py <subcommand>` process
# that reads $BES_STATE_FILE, bumps its sequence counters, and writes it back
# -- fine when callers are strictly sequential (the old test-all loop), but
# run_all_remote_tests below now runs tests concurrently, so without a lock,
# two of these processes could race on that read-modify-write and corrupt
# the sequence counters -- the exact class of bug tools/rbe_bes_wrapper.py's
# cmd_finish had (see its own comment) before it was fixed to save state.
# flock serializes just this cheap bookkeeping call, not the slow remote
# test run itself, so parallelism is unaffected.
BES_LOCK_FILE="$BES_STATE_FILE.lock"
BES_WRAPPER="$SRC_DIR/tools/rbe_bes_wrapper.py"
BES_ENABLED=

build_bes_protos() {
  [[ -f "$BES_PROTO_PATH/google/devtools/build/v1/publish_build_event_pb2.py" \
    && -f "$BES_PROTO_PATH/google/bytestream/bytestream_pb2.py" ]] && return 0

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
    google/bytestream/bytestream.proto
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
      google/api/field_behavior.proto google/api/launch_stage.proto \
      google/bytestream/bytestream.proto
  ) || { log "BES: protoc compile failed, skipping dashboard reporting"; return 1; }
}

report_bes_start() {
  [[ -n "${MORI_RBE_NO_BES:-}" ]] && return 0
  [[ -f "$BES_WRAPPER" ]] || return 0
  command -v python3 >/dev/null 2>&1 || { log "BES: python3 not found, skipping dashboard reporting"; return 0; }
  build_bes_protos || return 0
  if BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
      flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" start; then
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
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" finish "$flag" \
    || log "BES: failed to report build finish (non-fatal)"
}

# Sends the real cmake invocation(s) as the invocation's displayed command
# line -- see tools/rbe_bes_wrapper.py's docstring/`cmdline` subcommand for
# why this (an OptionsParsed bazel_event) is what bb-portal actually reads
# for that, as opposed to BuildStarted's own (unused by bb-portal) fields.
report_bes_cmdline() {
  [[ -n "$BES_ENABLED" ]] || return 0
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" cmdline "$@" \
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
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" log "$file" \
    || log "BES: failed to report build log (non-fatal)"
}

# Attaches a Chrome/Perfetto trace (e.g. the trace.json `tools/rbe_build.sh
# trace` produces) to an invocation as a BuildToolLogs event, so bb-portal's
# CriticalPath/"Performance" view renders it -- confirmed by reading
# bb-portal's own source (buildeventrecorder/saveBuildToolLogs.go): it
# matches a BuildToolLogs log entry named exactly "command.profile.json" (or
# ".gz"), stores only a `bytestream://` digest reference from its `uri`
# field (never inline `contents`, despite the File proto supporting that),
# and the frontend fetches the real bytes from CAS on render. See
# tools/rbe_bes_wrapper.py's `profile` subcommand docstring for the CAS
# upload + exact resource-name format (confirmed from buildbarn/bb-storage's
# own digest.go, not guessed).
#
# Unlike the other report_bes_* functions, this does NOT gate on
# $BES_ENABLED -- `trace` runs as its own, separate invocation of this
# script (after a prior `build` already started and finished the BES
# invocation), so BES_ENABLED from that earlier process isn't available
# here. Instead it checks that a BES state file already exists (i.e. some
# prior `build` actually started an invocation to attach this to).
report_bes_profile() {
  [[ -n "${MORI_RBE_NO_BES:-}" ]] && return 0
  [[ -f "$BES_WRAPPER" ]] || return 0
  local file="$1"
  [[ -s "$file" ]] || return 0
  if [[ ! -f "$BES_STATE_FILE" ]]; then
    log "BES: no existing invocation ($BES_STATE_FILE not found) -- run a build first so there's an invocation to attach the profile to"
    return 0
  fi
  command -v python3 >/dev/null 2>&1 || return 0
  build_bes_protos || return 0
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    CAS_BACKEND="${CAS_BACKEND:-cas.bb-rbe.amd.com:443}" RECC_CAS_INSTANCE="$RBE_INSTANCE" \
    BB_RBE_TOKEN_URL="$TOKEN_URL" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" profile "$file" \
    || log "BES: failed to attach profile to invocation (non-fatal)"
}

# Required once per invocation, before any target-configured/
# target-completed/test-result/test-summary call -- save_target_completed.go
# looks up a `configurations` row by (bazel_invocation_id, configuration_id)
# and errors FailedPrecondition without it, and save_test_result.go's bulk
# insert joins against the same row.
report_bes_configuration() {
  [[ -n "$BES_ENABLED" ]] || return 0
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" configuration \
    || log "BES: failed to report configuration (non-fatal)"
}

# Required before report_bes_test_result/report_bes_test_summary for a given
# label -- bb-portal's save_test_result.go/save_test_summary.go join against
# the Target/TargetKindMapping rows save_target_configured.go creates, and
# silently insert/update 0 rows without it (confirmed by hitting exactly
# that server-side error before this function existed).
report_bes_target_configured() {
  [[ -n "$BES_ENABLED" ]] || return 0
  local label="$1"
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" target-configured "$label" test \
    || log "BES: failed to report target-configured for $label (non-fatal)"
}

# Required before report_bes_test_result/report_bes_test_summary for a given
# label -- save_target_completed.go is what creates the InvocationTarget and
# TestSummary rows those two join against/update (confirmed by hitting the
# "Expected to insert/update ... but 0 were" server errors before this
# function existed, even with configuration+target-configured already sent).
report_bes_target_completed() {
  [[ -n "$BES_ENABLED" ]] || return 0
  local label="$1" success="$2"
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" target-completed "$label" "$success" \
    || log "BES: failed to report target-completed for $label (non-fatal)"
}

# Sends one TestResult event for a single test run -- see
# tools/rbe_bes_wrapper.py's `test-result` subcommand docstring. Unlike
# report_bes_profile, this always runs in the same process as
# report_bes_start (run_remote_test/run_all_remote_tests own their BES
# lifecycle directly), so it's safe to gate on $BES_ENABLED like the other
# in-process report_bes_* functions.
report_bes_test_result() {
  [[ -n "$BES_ENABLED" ]] || return 0
  local label="$1" status="$2" duration_ms="$3" exit_code="$4" log_file="${5:-}"
  local -a extra=()
  [[ -n "$log_file" && -s "$log_file" ]] && extra=("$log_file")
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    CAS_BACKEND="${CAS_BACKEND:-cas.bb-rbe.amd.com:443}" RECC_CAS_INSTANCE="$RBE_INSTANCE" \
    BB_RBE_TOKEN_URL="$TOKEN_URL" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" test-result "$label" "$status" "$duration_ms" "$exit_code" "${extra[@]}" \
    || log "BES: failed to report test result for $label (non-fatal)"
}

# Sends one TestSummary event aggregating a label's run(s) -- see
# tools/rbe_bes_wrapper.py's `test-summary` subcommand docstring.
report_bes_test_summary() {
  [[ -n "$BES_ENABLED" ]] || return 0
  local label="$1" status="$2" total_run_count="${3:-1}"
  BES_PROTO_PATH="$BES_PROTO_PATH" BES_STATE_FILE="$BES_STATE_FILE" \
    flock "$BES_LOCK_FILE" python3 "$BES_WRAPPER" test-summary "$label" "$status" "$total_run_count" \
    || log "BES: failed to report test summary for $label (non-fatal)"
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

  # test_label lets a caller (run_all_remote_tests) report the ctest-given
  # test name to BES instead of the raw binary basename -- falls back to the
  # basename for a standalone `test <binary>` invocation. test_log similarly
  # lets run_all_remote_tests give each concurrently-running test its own
  # log file -- this single shared default path is only safe for a
  # standalone `test <binary>` call (one process, nothing else writing it).
  local test_label="${BES_TEST_LABEL:-$(basename "$binary")}"
  local test_log="${BES_TEST_LOG:-$CACHE_DIR/last_test_output.log}"
  mkdir -p "$CACHE_DIR" "$(dirname "$test_log")"

  local start_ms end_ms duration_ms status_code test_status
  start_ms=$(date +%s%3N)
  set +e
  "$RECC_BIN" "./$(basename "$binary")" "$@" 2>&1 | tee "$test_log"
  status_code=${PIPESTATUS[0]}
  set -e
  end_ms=$(date +%s%3N)
  duration_ms=$((end_ms - start_ms))

  test_status=PASSED
  [[ "$status_code" -eq 0 ]] || test_status=FAILED
  report_bes_target_configured "$test_label"
  report_bes_target_completed "$test_label" "$([[ "$status_code" -eq 0 ]] && echo true || echo false)"
  report_bes_test_result "$test_label" "$test_status" "$duration_ms" "$status_code" "$test_log"

  return "$status_code"
}

# `tools/rbe_build.sh test-all [build-dir] [-- <extra ctest --show-only args,
# e.g. -R <regex>>]` runs every CTest-registered test in a build dir
# remotely, one run_remote_test() call per test (same mechanism as `test`
# above, including its dependency discovery) -- ctest itself is only used
# locally to *enumerate* tests (--show-only=json-v1 just reads
# CTestTestfile.cmake, no execution), never to run them.
#
# Tests run concurrently, bounded by $MORI_RBE_TEST_JOBS (default 4) -- each
# is an independent remote call on $RBE_POOL, so there's no reason to wait
# for one to finish before dispatching the next. Two things that were fine
# for the old strictly-sequential loop needed to change to make that safe:
#   - Each test now gets its own log file under $CACHE_DIR/test_logs/
#     (run_remote_test's test_log used to be one fixed shared path --
#     concurrent tests would have stomped on each other's output).
#   - Every report_bes_* call is wrapped in `flock "$BES_LOCK_FILE"` (see
#     that var's own comment) -- they all read-modify-write the same
#     $BES_STATE_FILE sequence counters for this one shared invocation, and
#     unlocked concurrent writers would corrupt them exactly like the
#     cmd_finish bug tools/rbe_bes_wrapper.py was fixed for. The lock only
#     serializes that cheap bookkeeping call, not the slow remote test run.
#
# Each test runs in its own subshell (now backgrounded) so one die()/exit
# (e.g. a stale/missing binary) only drops that test, not the whole run --
# results are collected via a small per-test status file (background jobs'
# own exit codes aren't otherwise recoverable once more than one is in
# flight) and a pass/fail summary is printed at the end, matching ctest's
# own pass/fail-count style.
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

  # Build recc and grab a token once, up front -- each run_remote_test call
  # below does this too (both are no-ops once already done: build_recc
  # returns immediately if $RECC_BIN exists, refresh_token is cheap), but
  # without this, running test-all before recc has ever been built would
  # let several parallel jobs race to `git clone`/`cmake --build` it at once.
  mkdir -p "$CACHE_DIR"
  build_recc
  refresh_token

  report_bes_start
  report_bes_configuration
  report_bes_cmdline "ctest --show-only=json-v1 (test-all) in $build_dir"

  local test_jobs="${MORI_RBE_TEST_JOBS:-4}"
  (( test_jobs >= 1 )) || test_jobs=1

  local log_dir status_dir
  log_dir="$CACHE_DIR/test_logs"
  mkdir -p "$log_dir"
  status_dir="$(mktemp -d "$CACHE_DIR/test_status.XXXXXX")"
  # Belt-and-suspenders cleanup of the per-run status_dir -- RETURN fires
  # when this function returns, covering both the pass and fail exit paths
  # below without needing a second trap/cleanup helper.
  trap 'rm -rf "$status_dir"' RETURN

  # Runs one test in the background: isolates it in a subshell (same
  # die()/exit containment the old sequential version relied on), gives it
  # its own log file, and drops its outcome into $status_dir/$idx.result so
  # the main loop can tally results after everything completes -- a
  # background job's own exit status can only be read once, by the specific
  # `wait` call for its PID, which doesn't fit this bounded-concurrency loop.
  run_one_test() {
    local idx="$1" name="$2"
    shift 2
    local safe_name
    safe_name="$(printf '%s' "$name" | tr -c 'A-Za-z0-9._-' '_')"
    local test_log="$log_dir/${idx}_${safe_name}.log"
    local exit_code=0
    (
      BES_TEST_LABEL="$name"
      BES_TEST_LOG="$test_log"
      run_remote_test "$@"
    ) || exit_code=$?
    local test_status=PASSED
    [[ "$exit_code" -eq 0 ]] || test_status=FAILED
    report_bes_test_summary "$name" "$test_status" 1
    printf '%s\t%s\n' "$exit_code" "$test_log" >"$status_dir/$idx.result"
  }

  local total=0 running=0
  local -a all_names=()
  local line field name cmd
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
    all_names+=("$name")
    log "=== [$total] $name (dispatched) ==="
    if (( running >= test_jobs )); then
      wait -n || true
      running=$((running - 1))
    fi
    run_one_test "$total" "$name" "${cmd[@]}" &
    running=$((running + 1))
  done <<<"$lines"

  wait || true

  local passed=0 failed_names=()
  local i exit_code test_log
  for ((i = 1; i <= total; i++)); do
    if [[ -f "$status_dir/$i.result" ]]; then
      IFS=$'\t' read -r exit_code test_log <"$status_dir/$i.result"
    else
      exit_code=1
      test_log="(no result file -- job crashed before reporting)"
    fi
    if [[ "$exit_code" -eq 0 ]]; then
      passed=$((passed + 1))
    else
      failed_names+=("${all_names[$((i - 1))]} (log: $test_log)")
    fi
  done

  log ""
  log "$passed/$total tests passed"

  local overall_exit=0
  if ((${#failed_names[@]} > 0)); then overall_exit=1; fi
  report_bes_finish "$overall_exit"

  if ((${#failed_names[@]} > 0)); then
    log "failed: ${failed_names[*]}"
    return 1
  fi
  return 0
}

# ============================ perfetto / build trace ============================
#
# `tools/rbe_build.sh trace [build-dir]` converts a Ninja-generated
# .ninja_log (see GENERATOR_CMAKE_ARGS below -- the build must have been
# configured with -G Ninja) into a Chrome/Perfetto trace via ninjatracing
# (github.com/nico/ninjatracing, Apache-2.0, single-file script, fetched once
# and cached). This gives one slice per compile action with real start/end
# wall-clock time -- works for remote (recc-wrapped) actions the same as
# local ones, since ninja only times how long each subprocess (i.e. each
# recc invocation) took, not where it actually ran. It does NOT break down a
# single remote action's own queue-wait/CAS-upload/execution time -- that
# would need recc to surface REAPI's ExecutedActionMetadata timestamps,
# which this does not attempt. Open the resulting trace.json by
# drag-and-drop at https://ui.perfetto.dev or chrome://tracing.
#
# Each slice's thread (tid) lane is still just ninja's own internal
# parallel-slot assignment, not a remote worker -- ninja has no concept of
# "which worker" at all. To show that too, tools/rbe_build_tools.sh's
# build_recc() patches our own recc build to log each action's
# ExecutedActionMetadata.worker (the one REAPI field recc normally discards --
# confirmed by reading its source, see that patch's own comment) to
# $RECC_WORKER_LOG_FILE during the build, and run_trace below merges it into
# trace.json's per-event `args` via tools/rbe_trace_workers.py, matched by
# output path. Click a slice in the Perfetto UI and its worker shows up under
# Arguments.
NINJATRACING_URL="https://raw.githubusercontent.com/nico/ninjatracing/main/ninjatracing"
NINJATRACING_PATH="$CACHE_DIR/ninjatracing"

fetch_ninjatracing() {
  [[ -f "$NINJATRACING_PATH" ]] && return
  mkdir -p "$CACHE_DIR"
  curl -fsSL "$NINJATRACING_URL" -o "$NINJATRACING_PATH" \
    || die "failed to fetch ninjatracing from $NINJATRACING_URL"
}

run_trace() {
  local build_dir="${1:-$BUILD_DIR}"
  build_dir="$(realpath -e "$build_dir" 2>/dev/null)" || die "build directory not found: ${1:-$BUILD_DIR}"
  local log_file="$build_dir/.ninja_log"
  [[ -f "$log_file" ]] || die "$log_file not found -- this build dir wasn't configured with" \
    "-G Ninja (see GENERATOR_CMAKE_ARGS), or hasn't been built yet"
  command -v python3 >/dev/null 2>&1 || die "python3 not found (needed by ninjatracing)"
  fetch_ninjatracing

  local out="$build_dir/trace.json"
  python3 "$NINJATRACING_PATH" --showall "$log_file" >"$out"

  local worker_log="$build_dir/$RECC_WORKER_LOG_BASENAME"
  if [[ -s "$worker_log" ]]; then
    python3 "$SRC_DIR/tools/rbe_trace_workers.py" "$out" "$worker_log" \
      || log "warning: failed to merge per-action worker info into $out (non-fatal)"
  fi

  log "wrote $out -- open it at https://ui.perfetto.dev (drag-and-drop) or chrome://tracing"
  report_bes_profile "$out"
}

# Called automatically at the end of every successful `build` run (see
# "main" below) -- unlike run_trace, this is silent (not a die()) when the
# build dir has no .ninja_log, since non-Ninja generators have no trace to
# produce and that's not an error in this automatic context.
auto_trace_and_profile() {
  local build_dir="$1"
  [[ -f "$build_dir/.ninja_log" ]] || return 0
  command -v python3 >/dev/null 2>&1 || return 0
  run_trace "$build_dir" || log "automatic trace/profile upload failed (non-fatal)"
}

# ============================ main ============================

if [[ "${1:-}" == "test" ]]; then
  shift
  test_label="$(basename "${1:-test}")"
  report_bes_start
  report_bes_configuration
  report_bes_cmdline "tools/rbe_build.sh test $*"
  test_exit=0
  run_remote_test "$@" || test_exit=$?
  test_status=PASSED
  [[ "$test_exit" -eq 0 ]] || test_status=FAILED
  report_bes_test_summary "$test_label" "$test_status" 1
  report_bes_finish "$test_exit"
  exit "$test_exit"
fi

if [[ "${1:-}" == "test-all" ]]; then
  shift
  run_all_remote_tests "$@"
  exit $?
fi

if [[ "${1:-}" == "trace" ]]; then
  shift
  run_trace "$@"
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

# Truncated fresh for every build (not appended across builds) so run_trace's
# merge step only ever sees this build's own actions -- see the
# RECC_WORKER_LOG_BASENAME comment above and tools/rbe_build_tools.sh's
# RECC_WORKER_LOG_FILE patch for what writes into this.
export RECC_WORKER_LOG_FILE="$BUILD_DIR/$RECC_WORKER_LOG_BASENAME"
: >"$RECC_WORKER_LOG_FILE"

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
# GENERATOR_CMAKE_ARGS: use Ninja instead of CMake's default Unix Makefiles
# generator when it's available, purely so the build dir gets a .ninja_log
# (written automatically on every `cmake --build`/`ninja` run) -- that log is
# what `tools/rbe_build.sh trace` (see below) converts into a Chrome/Perfetto
# trace via ninjatracing. No effect on recc/remote compilation itself: the
# compiler-launcher flags work identically under either generator. NOTE:
# like ROCM_CMAKE_ARGS below, this only takes effect on a *fresh* build dir
# -- CMake refuses to silently switch an existing cache's generator
# ("does not match the generator used previously"), so delete/recreate
# $BUILD_DIR if it was already configured with Makefiles.
GENERATOR_CMAKE_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  # Don't add a second -G if the caller already passed their own (cmake
  # rejects multiple -G options outright).
  has_own_generator=
  for arg in "$@"; do
    [[ "$arg" == "-G" || "$arg" == -G* ]] && has_own_generator=1
  done
  [[ -n "$has_own_generator" ]] || GENERATOR_CMAKE_ARGS=(-G Ninja)
fi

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

CONFIGURE_CMDLINE="cmake -S $SRC_DIR -B $BUILD_DIR -DCMAKE_C_COMPILER_LAUNCHER=$RECC_BIN -DCMAKE_CXX_COMPILER_LAUNCHER=$RECC_BIN -DCMAKE_HIP_COMPILER_LAUNCHER=$RECC_BIN ${GENERATOR_CMAKE_ARGS[*]} ${ROCM_CMAKE_ARGS[*]} ${PYTHON_CMAKE_ARGS[*]} $*"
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
  "${GENERATOR_CMAKE_ARGS[@]}" \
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

if [[ "$BUILD_STATUS" -eq 0 ]]; then
  auto_trace_and_profile "$BUILD_DIR"
fi

if [[ "$BUILD_STATUS" -ne 0 ]]; then
  exit "$BUILD_STATUS"
fi

log "done. Binaries are in $BUILD_DIR; run tests locally, e.g.:  cd $BUILD_DIR && ctest --output-on-failure"
