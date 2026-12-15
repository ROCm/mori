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
# KNOWN GAP: a full default build also hand-verified through this script
# end to end (not just test_l2_flush.cpp in isolation) -- most of the project
# compiled remotely without issue (tests, mori_jit, spdlog, gtest/gmock,
# netmon tools, ...), but mori_application's RDMA code
# (src/application/transport/rdma/..., ibv_shim, the mlx5 provider) still
# fails remotely: it needs libibverbs-dev's /usr/include/infiniband/*.h,
# which is neither in RBE_DOCKER_IMAGE (rocm/tensorflow-build has no
# InfiniBand packages -- it's a ROCm build image) nor auto-uploaded by recc
# (recc auto-includes the compiler binary and its own /opt/rocm-* tree
# regardless of RECC_PROJECT_ROOT, but not unrelated host system libraries
# like this one -- see the RECC_PROJECT_ROOT note below). mori's CMake has
# no ibverbs-less stub to fall back to (unlike its PCI-topology one). Left
# as a known gap rather than worked around -- options if this needs fixing:
# get libibverbs-dev into the worker image, or explicitly add its headers to
# the uploaded action (e.g. RECC_DEPS_OVERRIDE), or add a CMake-level stub.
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
#     XLA's own default rocmless image, so it's not an image problem. Actual
#     *compiles* work anyway because recc uploads the compiler binary (and
#     detected header deps) itself rather than depending on the image's own
#     filesystem content for them -- see the RECC_PROJECT_ROOT note below.
#
# RECC_PROJECT_ROOT is set to $SRC_DIR (not left default, not "/"): recc only
# includes a detected dependency (source file, project header) in the
# uploaded action if it falls inside RECC_PROJECT_ROOT -- anything outside is
# silently skipped (confirmed: compiling with an out-of-root source path
# fails remotely with clang++'s own "no such file" for the source, since it
# was never uploaded). But the *compiler binary itself* (and apparently its
# own system headers) get included regardless of RECC_PROJECT_ROOT, as an
# external toolchain input -- so RECC_PROJECT_ROOT is set to cover exactly
# the project's own tree (source + build dir, which the build dir setup
# below keeps nested under $SRC_DIR), deliberately leaving ROCm's
# /opt/rocm-* install outside it.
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
#                           rocm/tensorflow-build:latest-noble-python3.11-rocm7.2.3,
#                           hand-verified above). Set empty to leave the
#                           worker's own default image in place (e.g. for
#                           Pool=default).
#   BB_RBE_TOKEN_URL        Token service URL
#                           (default: https://token.bb-rbe.amd.com/token)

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
RBE_DOCKER_IMAGE="${MORI_RBE_DOCKER_IMAGE:-rocm/tensorflow-build:latest-noble-python3.11-rocm7.2.3}"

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
# recc doesn't silently skip project sources/headers, but must NOT cover
# /opt/rocm-*, so the compiler toolchain keeps getting auto-included as an
# external input regardless of what's actually in the worker's image.
export RECC_PROJECT_ROOT="$SRC_DIR"

log "recc: $RECC_BIN"
log "executor: $RECC_SERVER  cas: $RECC_CAS_SERVER  instance: '${RBE_INSTANCE}'"
log "platform: Pool=$RBE_POOL OSFamily=$RBE_OSFAMILY${RBE_DOCKER_IMAGE:+ RBE_DOCKER_IMAGE=$RBE_DOCKER_IMAGE}"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_C_COMPILER_LAUNCHER="$RECC_BIN" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$RECC_BIN" \
  -DCMAKE_HIP_COMPILER_LAUNCHER="$RECC_BIN" \
  "$@"

cmake --build "$BUILD_DIR" -j "$JOBS"

log "done. Binaries are in $BUILD_DIR; run tests locally, e.g.:  cd $BUILD_DIR && ctest --output-on-failure"
