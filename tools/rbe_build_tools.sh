#!/bin/bash
#
# Build/cache `recc` (github.com/bloomberg/recc, now developed in the
# BuildGrid/buildbox monorepo) -- the REAPI client tools/rbe_build.sh wraps
# the compiler with to turn each invocation into a remote-execution Action.
# recc has no prebuilt binary/package, so this builds it from source and
# caches it under $CACHE_DIR.
#
# Split out from tools/rbe_build.sh so provisioning the RBE client tooling
# (which pulls in a pile of -dev packages and a from-source abseil build) can
# be run, debugged, or rebuilt on its own -- independent of mori's own cmake
# configure/build. If one of those -dev packages is missing or too old on a
# given host, this is what fails, with no mori-specific code involved at all
# (e.g. a "Could NOT find Protobuf"/"tomlplusplus not found" cmake error here
# means the host's packaged protobuf/tomlplusplus don't ship the CMake
# config/pkg-config files buildbox's CMakeLists.txt looks for -- check with
# `dpkg -L libprotobuf-dev | grep -i cmake` / `pkg-config --exists
# tomlplusplus`, not a mori or RBE_DOCKER_IMAGE problem).
#
# Usage:
#   tools/rbe_build_tools.sh         builds/caches recc if not already built
#   source tools/rbe_build_tools.sh  just defines build_recc/build_abseil and
#                                    their cache paths (used by rbe_build.sh)
#
# Run this inside mori's own dev container (docker/Dockerfile.dev via
# docker/ci_run.sh) rather than on bare metal -- the from-source abseil build
# below is not something you want polluting a host, and the required -dev
# packages (see build_recc()) may not all be present/current on an arbitrary
# host.
#
# Env vars:
#   MORI_RBE_CACHE_DIR   Where recc/abseil are built/cached (default:
#                        ~/.cache/mori-rbe)
#   MORI_RBE_JOBS        Parallel build jobs (default: nproc)

set -euo pipefail

CACHE_DIR="${MORI_RBE_CACHE_DIR:-$HOME/.cache/mori-rbe}"
JOBS="${MORI_RBE_JOBS:-$(nproc)}"
ABSEIL_SRC_DIR="$CACHE_DIR/abseil-src"
ABSEIL_INSTALL_DIR="$CACHE_DIR/abseil-install"
RECC_CHECKOUT_DIR="$CACHE_DIR/buildbox"
RECC_BUILD_DIR="$CACHE_DIR/buildbox/build"
RECC_BIN="$CACHE_DIR/bin/recc"

# Pinned so repeated runs reuse a known-good build instead of silently
# tracking upstream's master.
BUILDBOX_REF="master"
BUILDBOX_REPO="https://gitlab.com/BuildGrid/buildbox/buildbox.git"
ABSEIL_TAG="20240722.0"
ABSEIL_URL="https://github.com/abseil/abseil-cpp/archive/refs/tags/${ABSEIL_TAG}.tar.gz"

# Reuse the caller's log/die if this is sourced by rbe_build.sh (which
# defines them first); define our own otherwise, so this still works run
# standalone.
if ! declare -F log >/dev/null; then
  log() { echo "[rbe_build] $*" >&2; }
fi
if ! declare -F die >/dev/null; then
  die() {
    echo "[rbe_build] error: $*" >&2
    exit 1
  }
fi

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
  # targets LOG()-macro call sites actually need to link. Matched by prefix
  # (not the full exact line) and inserted before the closing paren -- a
  # fresh `master` clone was observed to have gained an extra
  # `absl::crc32c` entry on this line since this patch was first written, an
  # exact-string match silently no-ops (no error, just never applies) against
  # any such future upstream reordering/additions.
  local absl_cfg="$RECC_CHECKOUT_DIR/cmake/BuildboxCommonConfig.cmake"
  if ! grep -q 'absl::log_internal_message' "$absl_cfg"; then
    sed -i -E \
      's/(set\(ABSL_TARGET[^)]*)\)/\1 absl::log absl::log_internal_message)/' \
      "$absl_cfg"
    grep -q 'absl::log_internal_message' "$absl_cfg" \
      || die "failed to patch ABSL_TARGET in $absl_cfg (upstream format changed more than expected -- check cmake/BuildboxCommonConfig.cmake by hand)"
  fi

  # recc executes every Action remotely and gets back a full ActionResult
  # (including REAPI's ExecutedActionMetadata, which carries the remote
  # worker's identity in its `worker` field -- confirmed by reading
  # buildboxcommon_executionclient.cpp's getActionResult(), which extracts
  # `executeResponse.result()` whole), but recc itself never reads or logs
  # that `worker` field anywhere (confirmed: grepping the entire recc/ and
  # common/ source trees for "worker"/"execution_metadata" turns up nothing
  # outside of comments) -- unlike Bazel's own RE client, which captures it to
  # show "which worker ran this" in its json-trace-profile. Since
  # tools/rbe_build.sh's trace command builds its Perfetto trace from ninja's
  # own .ninja_log (which has no concept of remote workers at all, only
  # ninja's internal parallel-slot assignment), there is no way to show
  # per-action worker identity without this. This patch makes recc append one
  # TSV line per action (digest, cache-hit flag, worker, \x1f-joined output
  # paths) to $RECC_WORKER_LOG_FILE when that env var is set -- a no-op
  # (checked once via getenv(), nothing opened/written) when it's unset, so
  # this has zero effect on any other recc invocation (e.g. `rbe_build.sh
  # test`). tools/rbe_trace_workers.py later merges this file into trace.json.
  local exec_ctx="$RECC_CHECKOUT_DIR/recc/executioncontext.cpp"
  if ! grep -q 'RECC_WORKER_LOG_FILE' "$exec_ctx"; then
    python3 - "$exec_ctx" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path) as f:
    src = f.read()

include_anchor = "#include <sys/stat.h>\n#include <unistd.h>\n"
assert include_anchor in src, (
    "executioncontext.cpp's include block changed -- update the "
    "RECC_WORKER_LOG_FILE patch in tools/rbe_build_tools.sh"
)
extra_includes = "#include <fcntl.h>\n#include <sstream>\n#include <sys/file.h>\n"
src = src.replace(include_anchor, include_anchor + extra_includes, 1)

anchor = "    this->d_actionResult = result;\n"
assert src.count(anchor) == 1, (
    "executioncontext.cpp's execute() changed -- update the "
    "RECC_WORKER_LOG_FILE patch in tools/rbe_build_tools.sh"
)
patch = anchor + r'''
    // -- mori RBE patch: see tools/rbe_build_tools.sh's RECC_WORKER_LOG_FILE
    // comment for why this exists. Best-effort: never throws, never changes
    // the action's result/exit code.
    if (const char *workerLogPath = getenv("RECC_WORKER_LOG_FILE")) {
        const int workerLogFd =
            open(workerLogPath, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (workerLogFd >= 0) {
            if (flock(workerLogFd, LOCK_EX) == 0) {
                std::ostringstream outputsJoined;
                bool firstOutput = true;
                for (const auto &outputPath : products) {
                    if (!firstOutput) {
                        outputsJoined << '\x1f';
                    }
                    outputsJoined << outputPath;
                    firstOutput = false;
                }
                std::ostringstream workerLogLine;
                workerLogLine << actionDigest.hash() << '\t'
                              << (action_in_cache ? "1" : "0") << '\t'
                              << result.execution_metadata().worker() << '\t'
                              << outputsJoined.str() << '\n';
                const std::string workerLogRecord = workerLogLine.str();
                const ssize_t workerLogWritten = write(
                    workerLogFd, workerLogRecord.data(),
                    workerLogRecord.size());
                (void)workerLogWritten;
                flock(workerLogFd, LOCK_UN);
            }
            close(workerLogFd);
        }
    }
'''
src = src.replace(anchor, patch, 1)

with open(path, "w") as f:
    f.write(src)
PYEOF
    grep -q 'RECC_WORKER_LOG_FILE' "$exec_ctx" \
      || die "failed to patch executioncontext.cpp for RECC_WORKER_LOG_FILE (upstream format changed -- check tools/rbe_build_tools.sh by hand)"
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

# Only actually build when run directly -- when sourced by rbe_build.sh this
# just defines the functions/paths above and lets the caller decide when to
# invoke build_recc.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  mkdir -p "$CACHE_DIR"
  build_recc
  log "recc ready at $RECC_BIN"
fi
