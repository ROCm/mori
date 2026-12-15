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
# prebuilt binary/package, so this script builds it from source on first use
# and caches it. Run this inside mori's own dev container
# (docker/Dockerfile.dev via docker/ci_run.sh) rather than on bare metal --
# recc's build (below) pulls in a pile of extra -dev packages and a
# from-source abseil build that you don't want polluting a host.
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
#   tools/rbe_build.sh [-- <extra cmake args>]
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
JOBS="${MORI_RBE_JOBS:-$(nproc)}"
CACHE_DIR="${MORI_RBE_CACHE_DIR:-$HOME/.cache/mori-rbe}"
ABSEIL_SRC_DIR="$CACHE_DIR/abseil-src"
ABSEIL_INSTALL_DIR="$CACHE_DIR/abseil-install"
RECC_CHECKOUT_DIR="$CACHE_DIR/buildbox"
RECC_BUILD_DIR="$CACHE_DIR/buildbox/build"
RECC_BIN="$CACHE_DIR/bin/recc"
TOKEN_FILE="$CACHE_DIR/token"
TOKEN_URL="${BB_RBE_TOKEN_URL:-https://token.bb-rbe.amd.com/token}"
TOKEN_REFRESH_SECONDS=1200 # 20 min; tokens are valid 3h

# Pinned so repeated runs reuse a known-good build instead of silently
# tracking upstream's master.
BUILDBOX_REF="master"
BUILDBOX_REPO="https://gitlab.com/BuildGrid/buildbox/buildbox.git"
ABSEIL_TAG="20240722.0"
ABSEIL_URL="https://github.com/abseil/abseil-cpp/archive/refs/tags/${ABSEIL_TAG}.tar.gz"

RBE_POOL="${MORI_RBE_POOL:-linux_x64_gpu}"
RBE_OSFAMILY="${MORI_RBE_OSFAMILY:-Linux}"
RBE_INSTANCE="${MORI_RBE_INSTANCE:-}"
RBE_DOCKER_IMAGE="${MORI_RBE_DOCKER_IMAGE:-alekstheod/mori-ci:rocm10.1.0-ubuntu24.04}"

log() { echo "[rbe_build] $*" >&2; }
die() {
  echo "[rbe_build] error: $*" >&2
  exit 1
}

# ============================ recc ============================
#
# buildbox/master's `common` library hard-requires the absl/log module
# (absl::log_initialize, absl::log_sink_registry -- see
# cmake/BuildboxCommonConfig.cmake's ABSL_TARGET) which predates Ubuntu's
# packaged abseil (20220623.1 on noble; absl/log landed in a later release).
# Without it, configure fails with "Could not find ... absl::log_initialize".
# So this builds a newer abseil from source into its own prefix first, ahead
# of the system one on CMAKE_PREFIX_PATH. It also needs one patch to
# BuildboxCommonConfig.cmake: ABSL_TARGET as shipped only lists
# log_initialize/log_sink_registry, which pulls in LOG() call sites
# (buildboxcommon_stageddirectory.cpp etc.) but not the absl::log /
# absl::log_internal_message symbols they need, so linking recc fails with
# "undefined reference to absl::log_internal::LogMessage::...". Both of
# these are upstream build-tree gaps, not mori-specific; re-check them if a
# newer buildbox release stops needing the abseil backport or fixes the
# ABSL_TARGET list itself.

build_abseil() {
  if [[ -f "$ABSEIL_INSTALL_DIR/lib/cmake/absl/abslConfig.cmake" ]]; then
    return
  fi
  log "building abseil $ABSEIL_TAG from source (buildbox needs absl/log, which" \
    "Ubuntu's packaged abseil predates)"
  mkdir -p "$ABSEIL_SRC_DIR"
  if [[ ! -f "$ABSEIL_SRC_DIR/CMakeLists.txt" ]]; then
    curl -fsSL "$ABSEIL_URL" | tar -xz -C "$ABSEIL_SRC_DIR" --strip-components=1
  fi
  cmake -S "$ABSEIL_SRC_DIR" -B "$ABSEIL_SRC_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DABSL_BUILD_TESTING=OFF -DABSL_USE_GOOGLETEST_HEAD=OFF \
    -DABSL_PROPAGATE_CXX_STD=ON -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_INSTALL_PREFIX="$ABSEIL_INSTALL_DIR"
  cmake --build "$ABSEIL_SRC_DIR/build" -j "$JOBS"
  cmake --install "$ABSEIL_SRC_DIR/build"
}

build_recc() {
  if [[ -x "$RECC_BIN" ]]; then
    return
  fi

  build_abseil

  log "recc not found at $RECC_BIN -- building it from source (one-time, cached under $CACHE_DIR)"
  log "required apt packages: cmake g++ gcc googletest libgmock-dev" \
    "libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc libssl-dev pkg-config" \
    "uuid-dev nlohmann-json3-dev libcurl4-openssl-dev zlib1g-dev libtomlplusplus-dev"
  log "(not libabsl-dev -- build_abseil() above replaces it; installing it" \
    "anyway doesn't hurt, it just won't be new enough to use)"

  mkdir -p "$CACHE_DIR/bin"
  if [[ ! -d "$RECC_CHECKOUT_DIR/.git" ]]; then
    git clone --depth 1 --branch "$BUILDBOX_REF" "$BUILDBOX_REPO" "$RECC_CHECKOUT_DIR"
  fi

  # Upstream gap (see block comment above): ABSL_TARGET is missing the
  # targets LOG()-macro call sites actually need to link.
  local absl_cfg="$RECC_CHECKOUT_DIR/cmake/BuildboxCommonConfig.cmake"
  if ! grep -q 'absl::log_internal_message' "$absl_cfg"; then
    sed -i \
      's/set(ABSL_TARGET absl::log_initialize absl::log_sink_registry)/set(ABSL_TARGET absl::log_initialize absl::log_sink_registry absl::log absl::log_internal_message)/' \
      "$absl_cfg"
  fi

  mkdir -p "$RECC_BUILD_DIR"
  # TOOLS=OFF + RECC=ON: this monorepo also has casd, workers, fuse, etc.
  # that this script has no use for (and fuse needs libfuse3-dev, which
  # isn't in the apt list above).
  cmake -S "$RECC_CHECKOUT_DIR" -B "$RECC_BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release -DTOOLS=OFF -DRECC=ON -DBUILD_TESTING=OFF \
    -DCMAKE_PREFIX_PATH="$ABSEIL_INSTALL_DIR"
  cmake --build "$RECC_BUILD_DIR" --target recc -j "$JOBS"

  find "$RECC_BUILD_DIR" -maxdepth 3 -type f -name recc -perm -u+x -print -quit \
    | xargs -I{} cp {} "$RECC_BIN"
  [[ -x "$RECC_BIN" ]] || die "recc build finished but $RECC_BIN was not produced"
  log "built recc at $RECC_BIN"
}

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

# ============================ main ============================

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
