#!/bin/bash
# Entrypoint of the umbp-server image (docker/umbp/Dockerfile).
#
# A master-backed umbp_standalone_server refuses to start without
# UMBP_NODE_ID, UMBP_NODE_ADDRESS and UMBP_IO_ENGINE_HOST. Every server must
# advertise a distinct id and an address its peers can reach, so a deployment
# of many servers cannot hardcode them. When unset, they are derived here:
#
#   UMBP_NODE_ID         $NODE_NAME, else $POD_NAME, else the hostname, plus a
#                        random suffix new on every start (<name>-<8 hex digits>):
#                        a restarted server is an empty store, and the other
#                        servers know a peer by its id, so under its old id
#                        they would keep addressing the process that is gone
#                        (and the master would refuse it until the old record
#                        expires). Set UMBP_NODE_ID to keep one fixed id.
#   UMBP_NODE_ADDRESS    $POD_IP, else the first address of `hostname -I`; a
#                        loopback address is refused (peers cannot dial it)
#   UMBP_IO_ENGINE_HOST  UMBP_NODE_ADDRESS
#
# Set any of them explicitly to override. Arguments are passed through to
# umbp_standalone_server (its first argument is the client listen address;
# default unix:///run/umbp/standalone/<node id>.grpc.sock).
set -euo pipefail

if [[ -n "${UMBP_MASTER_ADDRESS:-}" ]]; then
    if [[ -z "${UMBP_NODE_ID:-}" ]]; then
        UMBP_NODE_ID="${NODE_NAME:-${POD_NAME:-$(hostname)}}-$(od -An -N4 -tx4 /dev/urandom | tr -d ' ')"
    fi
    export UMBP_NODE_ID
    if [[ -z "${UMBP_NODE_ADDRESS:-}" ]]; then
        # Not `hostname -i`: with the host network it resolves the hostname
        # through /etc/hosts, which on many hosts maps it to 127.0.0.1/127.0.1.1.
        UMBP_NODE_ADDRESS="${POD_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
        export UMBP_NODE_ADDRESS
    fi
    # Loopback, "any" and empty addresses reach no other server.
    case "${UMBP_NODE_ADDRESS}" in
        "" | 127.* | ::1 | localhost | 0.0.0.0 | :: | "[::1]" | "[::]") unroutable=1 ;;
        *) unroutable=0 ;;
    esac
    if ((unroutable)); then
        echo "[umbp-server] no routable address (got '${UMBP_NODE_ADDRESS}'): set POD_IP" \
             "or UMBP_NODE_ADDRESS to an address the other servers can reach" >&2
        exit 1
    fi
    export UMBP_IO_ENGINE_HOST="${UMBP_IO_ENGINE_HOST:-${UMBP_NODE_ADDRESS}}"
    echo "[umbp-server] node_id=${UMBP_NODE_ID} address=${UMBP_NODE_ADDRESS}" \
         "io_engine=${UMBP_IO_ENGINE_HOST}:${UMBP_IO_ENGINE_PORT:-?}" \
         "peer_port=${UMBP_PEER_SERVICE_PORT:-?} master=${UMBP_MASTER_ADDRESS}"
fi

exec umbp_standalone_server "$@"
