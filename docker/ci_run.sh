#!/bin/bash
set -euo pipefail

# ci_run.sh — Launch a container with automatic NIC detection and
# bind-mount of out-of-tree RDMA userspace libraries.
#
# Usage: ci_run.sh [docker-run-args...] IMAGE [cmd...]
#   e.g.: ./docker/ci_run.sh --name mori_ci rocm/mori:ci
#         ./docker/ci_run.sh --name mori_ci -v /home:/home rocm/mori:ci bash
#
# Environment:
#   MORI_NIC_TYPE        — Override auto-detection (mlx5 | bnxt | ionic)
#   CONTAINER_RUNTIME    — Override runtime (docker | podman); auto-detected
#   MORI_CI_NO_PRIVILEGED — Set to 1 to swap --privileged for the narrower
#                          caps MORI actually needs (IPC_LOCK for RDMA memory
#                          pinning, NET_ADMIN). Required on hosts whose docker
#                          daemon runs an authorization plugin that rejects
#                          --privileged. nicctl needs CAP_SYS_ADMIN/SYS_RAWIO
#                          for PCI config/BAR access, so `mori check` skips its
#                          firmware/QoS/DCQCN steps under this mode.
#   MORI_CI_ALLOW_IO_URING — Set to 1 to let the container use io_uring when
#                          MORI_CI_NO_PRIVILEGED=1. The runtime's default
#                          seccomp profile denies io_uring_setup/enter/register,
#                          so the UMBP io_uring storage driver cannot start and
#                          its tests fall back to POSIX or skip, and still pass.
#                          This lifts the whole seccomp filter, so the NUMA
#                          calls it denies (mbind, move_pages) work as well;
#                          it adds no capability. A --privileged container
#                          has no filter to lift.
#   MORI_CI_CACHE_VOLUME — Named volume for the build caches that outlive the
#                          container (default mori_ci_cache); empty disables it.
#   MORI_CI_IONIC_COMPAT_DIR — On ionic hosts, mount the libionic that
#                          tools/make_ainic_compat.sh wrote to this directory
#                          over the image's, and keep the image's libibverbs,
#                          instead of mounting the host's. The host libs need
#                          the host's glibc, so an image older than the host
#                          (ubuntu22.04 on an ubuntu24.04 host) cannot load
#                          them and sees no RDMA device.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── NIC detection ────────────────────────────────────────────────────────────

detect_nic_type() {
    if [[ -n "${MORI_NIC_TYPE:-}" ]]; then
        echo "$MORI_NIC_TYPE"
        return
    fi
    local bnxt=0 mlx5=0 ionic=0
    if [[ -d /sys/class/infiniband ]]; then
        for dev in /sys/class/infiniband/*; do
            local name
            name=$(basename "$dev")
            case "$name" in
                bnxt_re*) ((bnxt++)) ;;
                mlx5*)    ((mlx5++)) ;;
                ionic*)   ((ionic++)) ;;
                *)
                    local drv
                    drv=$(readlink -f "$dev/device/driver" 2>/dev/null || true)
                    drv=$(basename "$drv" 2>/dev/null || true)
                    case "$drv" in
                        bnxt*) ((bnxt++)) ;;
                        mlx5*) ((mlx5++)) ;;
                        ionic*) ((ionic++)) ;;
                    esac
                    ;;
            esac
        done
    fi
    if (( bnxt >= mlx5 && bnxt >= ionic && bnxt > 0 )); then
        echo "bnxt"
    elif (( ionic >= mlx5 && ionic > 0 )); then
        echo "ionic"
    else
        echo "mlx5"
    fi
}

# ── Build bind-mount flags for OOT RDMA libs ────────────────────────────────

find_host_ibverbs() {
    local candidates=(
        /usr/lib64/libibverbs.so.1
        /lib/x86_64-linux-gnu/libibverbs.so.1
        /usr/lib/x86_64-linux-gnu/libibverbs.so.1
    )
    for c in "${candidates[@]}"; do
        local resolved
        resolved=$(readlink -f "$c" 2>/dev/null || true)
        if [[ -f "$resolved" ]]; then
            echo "$resolved"
            return
        fi
    done
}

nic_mount_flags() {
    local nic_type="$1"
    local flags=()

    case "$nic_type" in
        bnxt)
            local host_ibverbs
            host_ibverbs=$(find_host_ibverbs)
            if [[ -n "$host_ibverbs" ]]; then
                flags+=(-v "$host_ibverbs:/lib/x86_64-linux-gnu/libibverbs.so.1")
            fi
            local bnxt_dir=""
            for dir in /usr/local/lib/x86_64-linux-gnu /usr/local/lib /usr/lib/x86_64-linux-gnu; do
                if compgen -G "$dir/libbnxt_re-rdmav*.so" >/dev/null 2>&1; then
                    bnxt_dir="$dir"
                    break
                fi
            done
            if [[ -n "$bnxt_dir" ]]; then
                for lib in "$bnxt_dir"/libbnxt_re-rdmav*.so; do
                    [[ -e "$lib" ]] || continue
                    local real
                    real=$(readlink -f "$lib")
                    flags+=(-v "$real:/usr/lib/x86_64-linux-gnu/libibverbs/$(basename "$lib")")
                done
                if [[ -e "$bnxt_dir/libbnxt_re.so" ]]; then
                    local real
                    real=$(readlink -f "$bnxt_dir/libbnxt_re.so")
                    flags+=(-v "$real:/usr/lib/x86_64-linux-gnu/libbnxt_re.so")
                fi
            fi
            if [[ -d /etc/libibverbs.d ]]; then
                flags+=(-v /etc/libibverbs.d:/etc/libibverbs.d:ro)
            fi
            ;;
        ionic)
            local compat="${MORI_CI_IONIC_COMPAT_DIR:-}"
            if [[ -n "$compat" ]]; then
                local libdir=/usr/lib/x86_64-linux-gnu
                # mori dlopens the direct-verbs library as exactly libionic.so.
                flags+=(-v "$compat/libionic.so.1:$libdir/libionic.so.1:ro")
                flags+=(-v "$compat/libionic.so.1:$libdir/libionic.so:ro")
                flags+=(-v "$compat/libionic.so.1:$libdir/libibverbs/libionic-rdmav34.so:ro")
                if [[ -f "$compat/libionic_glibc.so" ]]; then
                    flags+=(-v "$compat/libionic_glibc.so:$libdir/libionic_glibc.so:ro")
                fi
                if [[ -f /etc/libibverbs.d/ionic.driver ]]; then
                    flags+=(-v /etc/libibverbs.d/ionic.driver:/etc/libibverbs.d/ionic.driver:ro)
                fi
                echo "${flags[@]}"
                return
            fi
            local host_ibverbs
            host_ibverbs=$(find_host_ibverbs)
            if [[ -n "$host_ibverbs" ]]; then
                flags+=(-v "$host_ibverbs:/lib/x86_64-linux-gnu/libibverbs.so.1")
            fi
            local ionic_dirs=(/usr/local/lib /usr/lib/x86_64-linux-gnu)
            for dir in "${ionic_dirs[@]}"; do
                for lib in "$dir"/libionic*.so; do
                    if [[ -f "$lib" ]]; then
                        local real
                        real=$(readlink -f "$lib")
                        if [[ -f "$real" ]]; then
                            flags+=(-v "$real:$real")
                        fi
                        flags+=(-v "$lib:/usr/lib/x86_64-linux-gnu/$(basename "$lib")")
                    fi
                done
            done
            local provider_dir=/usr/lib/x86_64-linux-gnu/libibverbs
            if [[ -d "$provider_dir" ]]; then
                for lib in "$provider_dir"/libionic-rdmav*.so; do
                    if [[ -f "$lib" ]]; then
                        flags+=(-v "$lib:$lib")
                    fi
                done
            fi
            if [[ -d /etc/libibverbs.d ]]; then
                flags+=(-v /etc/libibverbs.d:/etc/libibverbs.d:ro)
            fi
            ;;
        mlx5)
            ;;
    esac

    echo "${flags[@]}"
}

# ── Container runtime detection ───────────────────────────────────────────────

detect_runtime() {
    if [[ -n "${CONTAINER_RUNTIME:-}" ]]; then
        echo "$CONTAINER_RUNTIME"
        return
    fi
    if docker info &>/dev/null; then
        echo "docker"
    elif command -v podman &>/dev/null; then
        echo "podman"
    elif command -v docker &>/dev/null; then
        echo "docker"
    else
        echo "docker"
    fi
}

# ── Main ─────────────────────────────────────────────────────────────────────

RUNTIME=$(detect_runtime)
NIC_TYPE=$(detect_nic_type)
echo "[ci_run] Runtime: $RUNTIME | NIC type: $NIC_TYPE"

read -ra NIC_MOUNTS <<< "$(nic_mount_flags "$NIC_TYPE")"

# --init (tini/catatonit as PID 1) reaps exited child processes so zombies don't
# keep KFD contexts / VRAM alive, and forwards SIGTERM from `stop` to the group.
EXTRA_ARGS=()
if [[ "$RUNTIME" == "podman" ]]; then
    EXTRA_ARGS+=(--security-opt label=disable)
    # podman's --init needs catatonit; skip it if the host lacks the binary
    # (avoids "container-init binary not found: .../catatonit"). ci_stop.sh
    # still pkills/reaps on teardown.
    if [[ -x /usr/libexec/podman/catatonit ]] || command -v catatonit &>/dev/null; then
        EXTRA_ARGS+=(--init)
    elif command -v tini &>/dev/null; then
        EXTRA_ARGS+=(--init --init-path "$(command -v tini)")
    fi
else
    EXTRA_ARGS+=(--ulimit nproc=100000:100000 --pids-limit=-1 --init)
fi

PRIV_ARGS=(--privileged)
if [[ "${MORI_CI_NO_PRIVILEGED:-0}" == "1" ]]; then
    PRIV_ARGS=(--cap-add=IPC_LOCK --cap-add=NET_ADMIN)
    if [[ "${MORI_CI_ALLOW_IO_URING:-0}" == "1" ]]; then
        PRIV_ARGS+=(--security-opt seccomp=unconfined)
    fi
    echo "[ci_run] MORI_CI_NO_PRIVILEGED=1 | args: ${PRIV_ARGS[*]}"
fi

# Every CI job starts a fresh container and builds mori in it. ccache (setup.py
# uses it when it is on PATH) and pip's cache (build isolation reinstalls the
# build requirements on every build) live in one volume per host, so a job reuses
# what the jobs before it on this runner compiled and downloaded.
CACHE_VOLUME="${MORI_CI_CACHE_VOLUME-mori_ci_cache}"
CACHE_ARGS=()
if [[ -n "$CACHE_VOLUME" ]]; then
    CACHE_ARGS=(-v "$CACHE_VOLUME:/root/.cache/mori-ci"
                -e CCACHE_DIR=/root/.cache/mori-ci/ccache
                -e PIP_CACHE_DIR=/root/.cache/mori-ci/pip)
fi

exec "$RUNTIME" run \
    --group-add video \
    --network=host \
    --device=/dev/kfd \
    --device=/dev/dri \
    --device=/dev/infiniband \
    -d --ipc=host "${PRIV_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${NIC_MOUNTS[@]}" \
    "${CACHE_ARGS[@]}" \
    "$@"
