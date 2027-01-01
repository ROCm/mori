#!/bin/bash

# NIC version requirements for cross-node MORI over IBGDA.
# The wrong NIC firmware/driver version is a common blocker, so `mori check`
# validates the detected version against these known-good/known-bad ranges and
# WARNS on anything that is not known-good -- including firmware on a branch that
# has never been validated. It warns rather than fails because the host-proxy
# backend (MORI_ENABLE_HOST_PROXY=1) does cross-node RDMA without IBGDA, so an
# old firmware still runs; only IBGDA needs the minimum.
#   - AINIC     : IBGDA needs >= 1.117.5-a-45. The 1.117.1 major does NOT support it.
#                 1.117.5 builds can mishandle retransmitted RDMA READs (seen on
#                 a-45, a-77 and a-196; Known Issues in docs/MORI-IO-GUIDE.md).
#   - Broadcom  : solid on 237.1.137.x (official release) and 235.2.86.x
#                 (customer-specific build). Known bad: 231.x and 232.x are too
#                 old for IBGDA.
#   - Mellanox  : good backward compatibility, no known minimum version.
# For all NICs, the userspace library must match the corresponding kernel driver.
#
# AINIC inside a KVM guest (SR-IOV VF) needs newer firmware than bare metal:
# below 1.117.5-a-230, RDMA atomics into GPU (dma-buf) memory fail even though
# RDMA writes into the same memory work, so the ib_write_bw meshes pass while
# MORI's atomic signalling hangs. `mori check` warns on the firmware and runs an
# ib_atomic_bw step against GPU memory to catch it directly.

set -uo pipefail

# ============================ config ============================

# Set by parse_args() below (it runs after the logging helpers are defined, so
# that a bad flag can die() with a formatted message).
PEER_IP=""
USE_GPU_MEM=true         # --no-gpu-mem: force the mesh onto host memory
ASSUME_YES=false         # --yes: the traffic tests were agreed to, do not ask
# First place resolve_perftest() looks, ahead of $PATH. Point this at a
# ROCm-capable perftest build if one is not already on $PATH.
MORI_PERFTEST_PREFIX="${MORI_PERFTEST_PREFIX:-$HOME/.local/mori-perftest}"
# Upstream perftest carries ROCm support (--enable-rocm / --use_rocm) and is
# actively maintained; ROCm/rdma-perftest has the same flags but has not moved
# since 2025-05. Referenced only in the build hint printed when perftest is
# missing -- the check never builds it.
PERFTEST_REPO="https://github.com/linux-rdma/perftest.git"
BW_THRESHOLD=300    # Gbps
LAT_THRESHOLD=10    # microseconds
# A single QP tops out around half of line rate on the ionic GPUDirect path
# (measured ~162 Gbps vs ~340 Gbps at 4 QPs on GPU memory); the fabric is fine,
# one QP just cannot fill the pipe. Fan the bandwidth test across a few QPs so
# the per-rail numbers reflect what MORI actually achieves.
BW_QP=4             # -q for ib_write_bw (>1 to saturate the ionic NIC)
MSG_SIZE=65536      # 64K
LAT_MSG_SIZE=2      # bytes (small message for latency)
IB_PORT=18515       # base port for ib_write_bw / ib_write_lat
AINIC_MIN_VER="1.117.5-a-45"       # minimum recommended AINIC firmware for IBGDA
AINIC_KVM_MIN_VER="1.117.5-a-230"  # minimum AINIC firmware in a KVM guest (GPU dma-buf atomics)
# ib_atomic_bw runs per rail and memory type. A broken rail can still pass a
# single run: on affected firmware the outcome depends on which QP slot the run
# lands on, and that changes from run to run. Three runs catch a slot-dependent
# rail ~7 times in 8.
ATOMIC_RUNS="${MORI_CHECK_ATOMIC_RUNS:-3}"
BNXT_MIN_VER_235="235.2.86.0"      # minimum solid version on the 235.x branch
BNXT_MIN_VER_237="237.1.137.0"     # minimum solid version on the 237.x branch
# Kept <= sshd MaxSessions (default 10): all remote servers multiplex over one
# ssh master connection, so too many concurrent exec sessions would be refused.
MESH_PARALLEL=8     # max concurrent pair probes for mesh tests
MESH_CLI_TIMEOUT=3  # per-pair client timeout (s); unreachable pair -> fail
MESH_SRV_TIMEOUT=6  # per-pair server timeout (s); must exceed client timeout
MESH_SRV_WAIT_REMOTE=0.5  # wait (s) for ssh-launched remote server to bind (master is warm)
MESH_SRV_WAIT_LOCAL=0.5   # same, for a server started locally (no ssh round trip)
MESH_RETRIES=2      # extra attempts for a pair when the server wasn't ready (anti false-negative)
# GPU-memory runs pay a HIP init per process (~1s idle, considerably more with
# tens of pairs contending), on top of the RDMA setup a host-memory run does.
# The host-memory timeouts are too tight for that, so scale them in GPU mode --
# otherwise every pair times out and gets reported as an unreachable NIC.
MESH_GPU_TIME_SCALE=4
_MESH_CLI_TIMEOUT0=$MESH_CLI_TIMEOUT
_MESH_SRV_TIMEOUT0=$MESH_SRV_TIMEOUT
_MESH_SRV_WAIT_LOCAL0=$MESH_SRV_WAIT_LOCAL
_MESH_SRV_WAIT_REMOTE0=$MESH_SRV_WAIT_REMOTE
MORI_RDMA_SL=0      # overwritten by check_qos()
MORI_RDMA_TC=0      # overwritten by check_qos()

# ========================== logging / ui ========================

STEP=0
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# Aggregate verdict. log_fail is the single choke point for "a check found
# something wrong", so counting here gives the script an exit status without
# auditing thirty call sites. Until now it exited 0 no matter how many [FAIL]
# lines it printed, which made it unusable as a gate: CI could run it and always
# go green. die() still exits 1 immediately for fatal prerequisites.
# A plain variable is enough -- every log_fail runs in the main shell. The
# parallel niccli and mesh work writes to temp files and reports after `wait`,
# so no increment happens in a subshell where it would be lost.
FAIL_COUNT=0

step()      { STEP=$((STEP + 1)); echo ""; echo -e "${CYAN}=== Step $STEP: $* ===${NC}"; }
log_ok()    { echo -e "${GREEN}[OK]${NC}   $*"; }
log_fail()  { FAIL_COUNT=$((FAIL_COUNT + 1)); echo -e "${RED}[FAIL]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_skip()  { echo -e "${YELLOW}[SKIP]${NC} $*"; }

die() { log_fail "$@"; exit 1; }

# result <table> <from> <to> <value> [limit]: a number for mori_probe.py (--traffic)
result() { [[ -z "${MORI_CHECK_RESULTS:-}" ]] || printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "${5:-}" >> "$MORI_CHECK_RESULTS"; }

# ============================ arguments =========================

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [peer_ip]

  peer_ip                 run the inter-node bandwidth/atomic/latency checks
                          against this host as well. Local-only if omitted (the
                          atomic check then loops back on each local NIC).

Read-only, no load on the network (AINIC only; see --json --help):
  --json                  check this host, or compare it with one or more peers
                          and test which NICs reach each other (a few small messages).
                          Text and a JSON file on a terminal, JSON on a pipe.
                          --only, --qps, --no-local and --from-json select this too.
  --json --traffic        and the checks below, which load the network, in the JSON.
  --schema                print the options, output fields and errors as JSON.

Options:
  --no-gpu-mem            run the bandwidth/latency mesh on host memory instead
                          of GPU memory. The mesh uses GPU memory by default,
                          since that is the path MORI actually transfers over.
  --yes                   do not ask before sending traffic: the users of the
                          hosts agreed. Needed wherever there is no terminal to
                          ask (a script, ssh without a tty, an agent).
  -h, --help              show this help

Environment:
  MORI_PERFTEST_PREFIX    where to find perftest (searched before \$PATH)
  MORI_CHECK_ATOMIC_RUNS  ib_atomic_bw runs per rail and memory type (default 3)
  SSH_USER                user for peer access (default \$SUDO_USER, else \$(whoami))

Exit status:
  0   every check passed, or was skipped for a missing tool
  1   at least one check FAILed, or a fatal prerequisite was missing
  2   not confirmed (see --yes): nothing was checked and no traffic was sent

  A skipped check is not a failure: a missing perftest or nicctl leaves the
  status at 0, since the check could not run rather than having found a fault.
EOF
}

# Any read-only option hands the whole command line to mori_probe.py.
for _arg in "$@"; do
    case "$_arg" in
        --json|--traffic|--schema|--qps|--no-local|--only|--only=*|--from-json|--from-json=*)
            exec python3 "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/mori_probe.py" "$@" ;;
    esac
done

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --no-gpu-mem)       USE_GPU_MEM=false ;;
            --yes)              ASSUME_YES=true ;;
            -h|--help)          usage; exit 0 ;;
            -*)                 usage >&2; die "unknown option: $1" ;;
            *)
                [[ -z "$PEER_IP" ]] || { usage >&2; die "unexpected extra argument: $1"; }
                PEER_IP="$1"
                ;;
        esac
        shift
    done
}
parse_args "$@"

# Everything below ends in bandwidth, atomic and latency tests that saturate the NICs for
# minutes. They never start unasked: a terminal is asked, anything else (a script, an agent)
# has to pass --yes. The exit is 2, not 1: nothing was found, because nothing was checked.
confirm_traffic() {
    $ASSUME_YES && return 0
    local where="this host" answer=""
    [[ -z "$PEER_IP" ]] || where+=" and $PEER_IP"
    echo "This sends traffic that saturates the NICs of $where for minutes and slows down any job there." >&2
    echo "The read-only checks (--json) send none." >&2
    if [[ -t 0 ]]; then
        read -r -p "Go on? [y/N] " answer
        [[ "$answer" == [yY] ]] && return 0
        echo "Nothing was sent." >&2
    else
        echo "Nothing was sent: there is no terminal to ask. Ask the users of the hosts, then repeat with --yes." >&2
    fi
    exit 2
}
confirm_traffic

require_cmd() {
    command -v "$1" > /dev/null 2>&1 || die "$1 not found. Please install it first."
}

# module_state <kernel_module>
#   Echoes one of: built-in | loaded | absent.
#   `lsmod` alone is not enough to answer "is this driver active?": a driver
#   compiled into the kernel never appears there (nor in /proc/modules), yet it
#   is very much loaded. Treating that as absent produces a false FAIL on a
#   perfectly healthy host.
module_state() {
    local m="$1"
    # For a built-in, `modinfo -F <field>` prints "name: <mod>" followed by
    # "(builtin)" regardless of the field asked for -- so the filename field is
    # the reliable discriminator, and `-F version` cannot be trusted (see below).
    if [[ "$(modinfo -F filename "$m" 2>/dev/null)" == *"(builtin)"* ]]; then
        echo "built-in"
    elif [[ -d "/sys/module/$m" ]]; then
        echo "loaded"
    else
        echo "absent"
    fi
}

# report_driver_version <kernel_module>
#   Reports a kernel driver's version and logs ok/warn/fail. Shared by any
#   vendor check that needs a "driver version sane?" line (bnxt_re/bnxt_en,
#   mlx5_core, mlx5_ib).
#
#   Three states are kept distinct, because collapsing the last two into
#   "not loaded" is a false FAIL:
#     - absent                -> fail
#     - active, version known -> ok (+ warn if on-disk and loaded disagree)
#     - active, no version    -> ok; plenty of in-tree drivers (bnxt_re among
#                                them) simply export no version anywhere.
report_driver_version() {
    local m="$1" state disk_ver="" load_ver=""
    state=$(module_state "$m")

    if [[ "$state" == "absent" ]]; then
        log_fail "$m : not loaded"; return 1
    fi

    [[ -r "/sys/module/$m/version" ]] && load_ver=$(cat "/sys/module/$m/version")
    # Only meaningful for a real .ko; for a built-in this returns the bogus
    # "name: <mod>" string described above, so don't even ask.
    [[ "$state" != "built-in" ]] && disk_ver=$(modinfo -F version "$m" 2>/dev/null || true)

    if [[ -n "$load_ver" ]]; then
        log_ok "$m driver : $load_ver ($state)"
        [[ -n "$disk_ver" && "$disk_ver" != "$load_ver" ]] \
            && log_warn "$m on-disk ($disk_ver) differs from loaded ($load_ver) — reboot needed?"
    elif [[ -n "$disk_ver" ]]; then
        log_ok "$m driver (on-disk) : $disk_ver ($state)"
    else
        log_ok "$m driver : $state (exports no version)"
    fi
    return 0
}

# report_uniform <label> <value...>
#   Logs ok if every value is identical, warn listing the distinct values
#   otherwise. No-op if no values are given. Shared by any "same config
#   across all NICs?" check (firmware versions, CNP DSCP, ...).
report_uniform() {
    local label="$1"; shift
    [[ $# -gt 0 ]] || return 0
    local uniq; uniq=$(printf '%s\n' "$@" | sort -u)
    if [[ $(grep -c . <<<"$uniq") -gt 1 ]]; then
        log_warn "$label inconsistent across NICs:"; printf '         %s\n' $uniq
    else
        log_ok "$label : $uniq (consistent across all $# NICs)"
    fi
}

# =============== ssh: identity + connection multiplexing ========

# SSH identity for peer access. Under sudo, $(whoami) is root (no authorized key),
# so prefer the invoking user ($SUDO_USER). Override with SSH_USER=... if needed.
SSH_USER="${SSH_USER:-${SUDO_USER:-$(whoami)}}"
# Connection multiplexing: a single persistent master carries every ssh in the mesh,
# so per-pair runs skip the TCP+auth handshake (~0.5-1s each) and don't hit sshd
# MaxStartups. The socket must be writable by the user that actually runs ssh.
SSH_MUX_DIR="${TMPDIR:-/tmp}/.envcheck_sshmux.${SUDO_USER:-${USER:-$(id -un)}}"
# %C, a hash, not %r@%h:%p: a socket path holds ~100 characters, and with a peer named in
# full (52 characters on the AMD clusters) ssh refused to start, for every test with the peer.
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR \
-o ControlMaster=auto -o ControlPath=$SSH_MUX_DIR/%C -o ControlPersist=60"
# When running under sudo (HOME=/root), ssh would use root's keys. Drop back to the
# invoking user so their ~/.ssh key is used. SSH_PREFIX is empty otherwise.
if [[ "$EUID" -eq 0 && -n "${SUDO_USER:-}" ]]; then
    SSH_PREFIX=(sudo -u "$SUDO_USER")
    install -d -o "$SUDO_USER" -m 700 "$SSH_MUX_DIR" 2>/dev/null
else
    SSH_PREFIX=()
    mkdir -p -m 700 "$SSH_MUX_DIR" 2>/dev/null
fi

# Open one master connection up front so the first mesh pairs reuse it immediately.
# Every test with the peer starts its servers over it: without ssh, stop and say why
# (it used to go on, find no perftest "on the peer", and end with "no failures").
ssh_warm() {
    local host="$1" said
    # $( ) does not wait for the master left behind: ssh points its stderr at /dev/null
    said=$("${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" true 2>&1) \
        || die "cannot ssh to $SSH_USER@$host, which the tests with it need: ${said:-ssh said nothing}"
}
ssh_cleanup() {
    [[ -d "$SSH_MUX_DIR" ]] || return 0
    local s
    for s in "$SSH_MUX_DIR"/*; do
        [[ -S "$s" ]] || continue
        "${SSH_PREFIX[@]}" ssh $SSH_OPTS -O exit -o ControlPath="$s" x 2>/dev/null
    done
    rm -rf "$SSH_MUX_DIR" 2>/dev/null
}
trap ssh_cleanup EXIT

# ================== rdma device & gid discovery =================

# query_rdma_devices [host]
#   prints one RDMA device name per line; empty host = local
query_rdma_devices() {
    local host="${1:-}"
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        ibv_devices 2>/dev/null | awk 'NR>2 && NF {print $1}'
    else
        # A login banner (e.g. Conductor MOTD) can precede the command output, so
        # emit a sentinel and parse only the ibv_devices table after it.
        "${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" 'echo __IBV__; ibv_devices 2>/dev/null' 2>/dev/null \
            | sed -n '/^__IBV__$/,$p' | awk 'NR>3 && NF {print $1}'
    fi
}

# Self-contained snippet printing "<dev> <state> <phys_state> <link_layer>" for
# every local IB device. `state` reads as "4: ACTIVE" and phys_state as
# "5: LinkUp", hence the cut on the second space-separated field. Like the other
# snippets here it is embedded in a single-quoted ssh command line, so it must
# stay free of single quotes.
_LINK_STATE_SNIPPET='for d in /sys/class/infiniband/*; do
[ -d "$d" ] || continue; n=${d##*/}; p="$d/ports/1";
s=$(cut -d" " -f2 "$p/state" 2>/dev/null); y=$(cut -d" " -f2 "$p/phys_state" 2>/dev/null);
l=$(cat "$p/link_layer" 2>/dev/null);
echo "$n ${s:-unknown} ${y:-unknown} ${l:-unknown}"; done'

# query_link_states <assoc_name> [host]
#   fills the named assoc array: dev -> "<state> <phys_state> <link_layer>".
#   One round trip for all devices, not one per device.
#   The nameref is __qls_st, not _st: bash rejects `local -n x="x"` as a circular
#   reference, and a caller naturally wants to name its own array _st. That
#   failure is silent -- the array stays empty and every device looks unknown --
#   so keep this name distinct from anything a caller would pick.
query_link_states() {
    local -n __qls_st="$1"; local host="${2:-}" out n s y l
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        out=$(bash -c "$_LINK_STATE_SNIPPET" 2>/dev/null)
    else
        out=$("${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
              "echo __LNK__; bash -c '$_LINK_STATE_SNIPPET'" 2>/dev/null \
              | sed -n '/^__LNK__$/,$p' | tail -n +2)
    fi
    while read -r n s y l; do
        [[ -n "$n" ]] && __qls_st["$n"]="$s $y $l"
    done <<< "$out"
}

# filter_fabric_devs <out_array_name> <host> <dev...>
#   Keeps only the devices that can actually carry mesh traffic. ibv_devices
#   already excludes non-RDMA interfaces, but says nothing about whether a port
#   is up: a DOWN port still entered the mesh and contributed a whole row and
#   column of ✗, inflating the "N/M reachable" warning on a host where every
#   live rail worked. Step 1 computes the same liveness and then discards it.
#
#   Every exclusion is reported. Shrinking the mesh silently would turn a dead
#   fabric NIC into a clean-looking matrix covering fewer pairs than the reader
#   assumes -- the opposite failure, and the harder one to notice.
#
#   Not covered: a NIC that is ACTIVE but not on the fabric (a management port
#   of the same vendor). No sysfs field distinguishes it; that needs the subnet
#   reasoning in intra_reachable(), deliberately left out here.
filter_fabric_devs() {
    local -n _out="$1"; local host="$2"; shift 2
    local -A _st=(); query_link_states _st "$host"
    local where="local"; [[ -n "$host" ]] && where="$host"
    local d state phys link
    local -a alive=()

    for d in "$@"; do
        # No sysfs row for it: keep it. An actual mesh probe is a better
        # authority than a file we could not read.
        [[ -n "${_st[$d]:-}" ]] || { alive+=("$d"); continue; }
        read -r state phys link <<< "${_st[$d]}"
        if [[ "$state" != "ACTIVE" ]]; then
            log_warn "$d ($where) excluded from mesh: port state=$state"; continue
        fi
        if [[ "$phys" != "LinkUp" && "$phys" != "unknown" ]]; then
            log_warn "$d ($where) excluded from mesh: phys_state=$phys"; continue
        fi
        alive+=("$d")
    done

    # ib_write_bw cannot pair an InfiniBand port with a RoCE one, so keep the
    # majority link layer and drop the rest rather than filling the matrix with
    # pairs that were never going to work.
    local -A _ll=(); local -a _ll_order=(); local best="" bc=0
    for d in "${alive[@]}"; do
        read -r state phys link <<< "${_st[$d]:-unknown unknown unknown}"
        [[ -n "${_ll[$link]:-}" ]] || _ll_order+=("$link")
        _ll["$link"]=$(( ${_ll[$link]:-0} + 1 ))
    done
    # First-seen order with a strict >, so a tie goes to whichever link layer
    # appeared first in the caller's device list. Iterating "${!_ll[@]}" would
    # decide ties in bash hash order: on a 1-1 split the winner flips between
    # runs, and the run that picks InfiniBand drops every RoCE fabric NIC.
    for link in "${_ll_order[@]}"; do
        (( ${_ll[$link]} > bc )) && { bc=${_ll[$link]}; best="$link"; }
    done

    _out=()
    for d in "${alive[@]}"; do
        read -r state phys link <<< "${_st[$d]:-unknown unknown unknown}"
        if [[ -n "$best" && "$link" != "unknown" && "$link" != "$best" ]]; then
            log_warn "$d ($where) excluded from mesh: link_layer=$link, mesh is $best"
            continue
        fi
        _out+=("$d")
    done
}

# Self-contained snippet ($1=ib device) that prints the best GID index for that
# device, mirroring MORI's ScoreGidCandidate (rdma.cpp): RoCEv2 (+1000) over
# RoCEv1 (+500); IPv4-mapped (+200) over global IPv6 (+100) over link-local (+0);
# smaller index wins ties. Hardcoding "-x 1" picks the RoCEv2 *link-local* GID
# (fe80::), which is NOT routable through the ToR and makes QPs fail at RTR.
_GID_PICK_SNIPPET='dev="$1"; g="/sys/class/infiniband/$dev/ports/1"; best=""; bs=-1;
for tf in "$g/gid_attrs/types/"*; do
  [ -e "$tf" ] || continue; i=$(basename "$tf");
  t=$(cat "$g/gid_attrs/types/$i" 2>/dev/null); gid=$(cat "$g/gids/$i" 2>/dev/null);
  [ -z "$gid" ] && continue;
  [ "$gid" = "0000:0000:0000:0000:0000:0000:0000:0000" ] && continue;
  s=0; case "$t" in *v2*) s=$((s+1000));; *) s=$((s+500));; esac;
  case "$gid" in 0000:0000:0000:0000:0000:ffff:*) s=$((s+200));; fe80:*) : ;; *) s=$((s+100));; esac;
  s=$((s-i)); if [ "$s" -gt "$bs" ]; then bs=$s; best=$i; fi;
done; echo "$best"'

# gid_index <dev> [host]   -> best GID index (default 1 if detection fails)
gid_index() {
    local dev="$1" host="${2:-}" idx
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        idx=$(bash -c "$_GID_PICK_SNIPPET" _ "$dev" 2>/dev/null)
    else
        idx=$("${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
              "echo __GID__; bash -c '$_GID_PICK_SNIPPET' _ $dev" 2>/dev/null \
              | sed -n '/^__GID__$/,$p' | sed -n '2p')
    fi
    echo "${idx:-1}"
}

# build_gid_map <assoc_name> <host> <dev...>
#   fills the named assoc array with each device's best GID index.
build_gid_map() {
    local -n _m="$1"; local host="$2"; shift 2
    # gid_index is expensive (scans hundreds of sysfs GID entries, or an ssh round
    # trip per device). Probe all devices in parallel; throttle to MESH_PARALLEL so
    # remote probes stay under sshd MaxSessions.
    local d tmpd running=0
    tmpd=$(mktemp -d)
    for d in "$@"; do
        ( gid_index "$d" "$host" > "$tmpd/$d" ) &
        running=$(( running + 1 ))
        if (( running >= MESH_PARALLEL )); then wait -n 2>/dev/null; running=$(( running - 1 )); fi
    done
    wait
    for d in "$@"; do
        _m["$d"]=$(cat "$tmpd/$d" 2>/dev/null)
        [[ -n "${_m[$d]}" ]] || _m["$d"]=1
    done
    rm -rf "$tmpd"
}

# ================== perftest: resolve / gpu pairing =============

# NOTE for every snippet below: it is embedded into an ssh command line wrapped
# in single quotes, so it must not itself contain a single quote (that includes
# apostrophes in comments -- hence none here).

# Echo an absolute path to <tool>, or nothing. Absolute matters: the mesh server
# leg runs over non-interactive ssh, whose PATH is a bare
# /usr/local/bin:/usr/bin:/usr/local/sbin:/usr/sbin -- a bare tool name can never
# resolve there even when the local shell finds it fine.
#
# $MORI_PERFTEST_PREFIX wins over $PATH. Distros ship a perftest built without
# ROCm, and it sits on PATH: searching PATH first would pick that host-only
# binary over a ROCm-capable build placed in the prefix, and the GPU pass would
# be skipped even though a usable perftest is installed. The prefix is only
# populated deliberately, so treat it as the stronger signal.
_PERFTEST_RESOLVE_SNIPPET='t="$1"; p="$2";
if [ -x "$p/bin/$t" ]; then echo "$p/bin/$t";
else c=$(command -v "$t" 2>/dev/null); if [ -n "$c" ]; then readlink -f "$c"; fi; fi'

# Pair every RDMA device with its PCIe-closest GPU, printing "<ib_dev> <hip_id>"
# per line. Mirrors the ordering MORI itself uses in MatchGpuAndNic
# (src/application/topology/system.cpp): NUMA locality first, then PCIe
# proximity. Proximity is approximated by how many leading components two
# devices share in their /sys/devices PCI path, which is a direct stand-in for
# PCIe hop count and needs no libpci.
#
# HIP device i is the i-th KFD topology node (ascending numeric order) whose
# gpu_id is non-zero -- gpu_id is its own file, not a line in properties, and
# the zero ones are CPU nodes. Verified against rocm-smi --showbus.
_GPU_PAIR_SNIPPET='kfd=/sys/class/kfd/kfd/topology/nodes;
[ -d "$kfd" ] || exit 0;
gbdf=(); gnuma=(); n=0;
for d in $(ls "$kfd" 2>/dev/null | sort -n); do
  gid=$(cat "$kfd/$d/gpu_id" 2>/dev/null);
  [ -z "$gid" ] || [ "$gid" = "0" ] && continue;
  loc=""; dom="";
  while read -r k v _; do
    [ "$k" = "location_id" ] && loc="$v";
    [ "$k" = "domain" ] && dom="$v";
  done < "$kfd/$d/properties";
  [ -z "$loc" ] && continue;
  [ -z "$dom" ] && dom=0;
  bdf=$(printf "%04x:%02x:%02x.%d" "$dom" $(( (loc>>8)&255 )) $(( (loc>>3)&31 )) $(( loc&7 )));
  [ -d "/sys/bus/pci/devices/$bdf" ] || continue;
  gbdf[$n]="$bdf";
  gnuma[$n]=$(cat "/sys/bus/pci/devices/$bdf/numa_node" 2>/dev/null);
  n=$((n+1));
done;
[ "$n" -eq 0 ] && exit 0;
for nd in /sys/class/infiniband/*; do
  [ -e "$nd" ] || continue;
  dev=$(basename "$nd");
  nb=$(basename "$(readlink -f "$nd/device" 2>/dev/null)" 2>/dev/null);
  [ -d "/sys/bus/pci/devices/$nb" ] || continue;
  np=$(readlink -f "/sys/bus/pci/devices/$nb" 2>/dev/null);
  nn=$(cat "/sys/bus/pci/devices/$nb/numa_node" 2>/dev/null);
  IFS=/ read -ra pa <<< "$np";
  best=-1; bs=-1; g=0;
  while [ "$g" -lt "$n" ]; do
    gp=$(readlink -f "/sys/bus/pci/devices/${gbdf[$g]}" 2>/dev/null);
    IFS=/ read -ra pb <<< "$gp";
    s=0; k=0;
    while [ "$k" -lt "${#pa[@]}" ] && [ "$k" -lt "${#pb[@]}" ]; do
      [ "${pa[$k]}" = "${pb[$k]}" ] || break;
      s=$((s+1)); k=$((k+1));
    done;
    if [ -n "$nn" ] && [ "$nn" != "-1" ] && [ "${gnuma[$g]}" = "$nn" ]; then s=$((s+100)); fi;
    if [ "$s" -gt "$bs" ]; then bs="$s"; best="$g"; fi;
    g=$((g+1));
  done;
  [ "$best" -ge 0 ] && echo "$dev $best";
done'

# resolve_perftest <tool> [host]  -> absolute path, or empty if not found.
#   Search order: $MORI_PERFTEST_PREFIX/bin, then $PATH -- the prefix is only
#   ever populated deliberately, so it outranks a distro perftest on $PATH
#   that was built without ROCm support. Resolved per host,
#   since a peer may have it installed somewhere else.
resolve_perftest() {
    local tool="$1" host="${2:-}"
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        bash -c "$_PERFTEST_RESOLVE_SNIPPET" _ "$tool" "$MORI_PERFTEST_PREFIX" 2>/dev/null
    else
        "${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
            "echo __BIN__; bash -c '$_PERFTEST_RESOLVE_SNIPPET' _ $tool '$MORI_PERFTEST_PREFIX'" 2>/dev/null \
            | sed -n '/^__BIN__$/,$p' | sed -n '2p'
    fi
}

# perftest_has_rocm <abs_bin> [host]
#   True if the binary was built with ROCm support. Probe the help text, not the
#   exit status: a non-ROCm build given --use_rocm prints "Unsupported memory
#   type" but its exit code is easily masked in a pipeline.
perftest_has_rocm() {
    local bin="$1" host="${2:-}" help=""
    [[ -n "$bin" ]] || return 1
    # Capture first, match second. perftest exits non-zero from --help, and this
    # script runs under `set -o pipefail`, so piping --help straight into grep
    # reports "no ROCm support" even when the binary clearly has it.
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        help=$("$bin" --help 2>&1 || true)
    else
        help=$("${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
               "$bin --help 2>&1 || true" 2>/dev/null)
    fi
    grep -q -- '--use_rocm' <<<"$help"
}

# perftest_has_rocm_dmabuf <abs_bin> [host]
#   True if the binary was also built with --enable-rocm-dmabuf. perftest only
#   advertises --use_rocm_dmabuf in --help when that build option was on.
perftest_has_rocm_dmabuf() {
    local bin="$1" host="${2:-}" help=""
    [[ -n "$bin" ]] || return 1
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        help=$("$bin" --help 2>&1 || true)
    else
        help=$("${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
               "$bin --help 2>&1 || true" 2>/dev/null)
    fi
    grep -q -- '--use_rocm_dmabuf' <<<"$help"
}

# mori_dmabuf_reg_preferred
#   True when MORI_ENABLE_DMABUF_REG makes MORI try dma-buf before ibv_reg_mr
#   for GPU memory. Parsed the way MORI parses it (env::IsEnvVarEnabled): unset,
#   empty, 0, false, off and no are off; anything else is on.
mori_dmabuf_reg_preferred() {
    local v="${MORI_ENABLE_DMABUF_REG:-}"
    [[ -n "$v" ]] || return 1
    case "${v,,}" in 0|false|off|no) return 1 ;; esac
    return 0
}

# gpu_reg_order
#   The order every GPU-memory test tries the registration paths in: MORI's
#   (RegisterRdmaMemoryRegionAuto), so each test exercises the path MORI would
#   end up on. ibv_reg_mr (peer_mem) first and dma-buf as the fallback, or the
#   other way round with MORI_ENABLE_DMABUF_REG set.
gpu_reg_order() {
    if mori_dmabuf_reg_preferred; then echo "dma-buf peer_mem"; else echo "peer_mem dma-buf"; fi
}

# gpu_loopback_ok <variant> <dev> <hip_id> <gid> <port> [host]
#   One tiny ib_write loopback with both ends on GPU memory registered via
#   <variant>, on this host or, with a host, entirely on that host (one ssh
#   session runs both ends, so it proves that host's registration path).
gpu_loopback_ok() {
    local variant="$1" dev="$2" gpu="$3" gid="$4" port="$5" host="${6:-}" extra=""
    [[ "$variant" == "dma-buf" ]] && extra=" --use_rocm_dmabuf"
    local args="-d $dev -p $port -x $gid -s 4096 -n 5 --use_rocm=$gpu$extra"
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        local sp rc=0
        timeout "$MESH_SRV_TIMEOUT" $MESH_CLI_BIN $args &>/dev/null &
        sp=$!
        sleep "$MESH_SRV_WAIT_LOCAL"
        timeout "$MESH_CLI_TIMEOUT" $MESH_CLI_BIN $args localhost &>/dev/null || rc=$?
        kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
        (( rc == 0 ))
    else
        "${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
            "timeout $MESH_SRV_TIMEOUT $MESH_SRV_BIN $args >/dev/null 2>&1 & sp=\$!;
             sleep $MESH_SRV_WAIT_LOCAL;
             timeout $MESH_CLI_TIMEOUT $MESH_SRV_BIN $args localhost >/dev/null 2>&1; rc=\$?;
             kill \$sp 2>/dev/null; wait \$sp 2>/dev/null; exit \$rc" &>/dev/null
    fi
}

# probe_gpu_mem_mode <dev> <hip_id> [<peer> <peer_dev> <peer_hip_id>]
#   Works out how perftest can actually reach GPU memory, by trying it rather
#   than inferring it, and sets MESH_GPU_MODE / MESH_GPU_DMABUF. Tries the
#   paths in gpu_reg_order and takes the first that works on this host and,
#   when a peer is given, on the peer too: the GPU meshes put GPU memory on
#   both ends, so a path only one side has (peer_mem needs a kernel
#   peer-memory client a heterogeneous peer may lack) would fail every pair.
#   Returns 1 if no path works on both.
#
#   --use_rocm alone does hipMalloc + ordinary ibv_reg_mr, which needs a
#   peer-memory client in the kernel; --use_rocm_dmabuf registers via
#   ibv_reg_dmabuf_mr instead and needs none. Which one is available cannot be
#   detected reliably: /sys/kernel/mm/memory_peers is a Mellanox-OFED artefact
#   that the in-tree AMD peer-memory client never creates (amdgpu registers
#   through ib_uverbs with no sysfs trace), and /proc/kallsyms is routinely
#   restricted inside containers. One tiny loopback transfer settles it.
#
#   Sets globals rather than echoing: a $(...) capture would run this in a
#   subshell and throw the result away.
probe_gpu_mem_mode() {
    local dev="$1" gpu="$2" peer="${3:-}" pdev="${4:-}" pgpu="${5:-}"
    local gid pgid="" port=$(( IB_PORT + 900 )) variant
    MESH_GPU_MODE=""; MESH_GPU_DMABUF=""
    gid=$(gid_index "$dev" "")
    [[ -n "$peer" ]] && pgid=$(gid_index "$pdev" "$peer")
    for variant in $(gpu_reg_order); do
        [[ "$variant" == "dma-buf" && -z "$MESH_GPU_DMABUF_OK" ]] && continue
        port=$(( port + 1 ))
        gpu_loopback_ok "$variant" "$dev" "$gpu" "$gid" "$port" || continue
        [[ -z "$peer" ]] || gpu_loopback_ok "$variant" "$pdev" "$pgpu" "$pgid" "$port" "$peer" || continue
        MESH_GPU_MODE="$variant"
        [[ "$variant" == "dma-buf" ]] && MESH_GPU_DMABUF=1
        return 0
    done
    return 1
}

# build_gpu_map <assoc_name> [host]
#   Fills the named assoc array: ib_dev -> HIP device id. One round trip per
#   host (not per device pair), so calling it per mesh step is cheap.
build_gpu_map() {
    local -n _g="$1"; local host="${2:-}" out dev gid
    if [[ -z "$host" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        out=$(bash -c "$_GPU_PAIR_SNIPPET" 2>/dev/null)
    else
        # Same login-banner sentinel guard as query_rdma_devices.
        out=$("${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$host" \
              "echo __GPU__; bash -c '$_GPU_PAIR_SNIPPET'" 2>/dev/null \
              | sed -n '/^__GPU__$/,$p' | tail -n +2)
    fi
    [[ -n "$out" ]] || return 1
    while read -r dev gid; do
        [[ -n "$dev" && -n "$gid" ]] && _g["$dev"]="$gid"
    done <<< "$out"
    (( ${#_g[@]} > 0 ))
}

# perftest_hint -- printed when a ROCm-capable perftest is missing. The check
# reports state and points at how to get one; it never builds software itself.
# Install into $MORI_PERFTEST_PREFIX (searched ahead of $PATH) so the GPU-memory
# pass finds it, and do the same on the peer -- steps 5/6 skip otherwise.
perftest_hint() {
    log_warn "  build a ROCm-capable perftest on this host and the peer:"
    log_warn "    git clone $PERFTEST_REPO && cd perftest && ./autogen.sh &&"
    log_warn "    ./configure --enable-rocm --enable-rocm-dmabuf --with-rocm=${ROCM_PATH:-/opt/rocm} \\"
    log_warn "                --prefix=$MORI_PERFTEST_PREFIX &&"
    log_warn "    make -j && make install     (drop --enable-rocm-dmabuf if configure rejects it)"
}

# State shared with mesh_execute. Set by mesh_prepare, read in the pair loop.
MESH_CLI_BIN=""          # absolute path to the client-side binary (this host)
MESH_SRV_BIN=""          # absolute path to the server-side binary (may be remote)
MESH_USE_GPU=""          # per-run toggle: non-empty => append --use_rocm
MESH_GPU_READY=""        # non-empty => GPU memory is *available* (capability + maps)
MESH_GPU_DMABUF_OK=""    # non-empty => binary was built with --enable-rocm-dmabuf
MESH_GPU_DMABUF=""       # non-empty => reach GPU memory via dma-buf, not peer_mem
MESH_GPU_MODE=""         # "peer_mem" | "dma-buf", as proven by probe_gpu_mem_mode
MESH_GPU_PEER_PROVEN=""  # non-empty => MESH_GPU_MODE was also proven on the peer
declare -A MESH_RGPU=()  # row/client  ib_dev -> HIP id
declare -A MESH_CGPU=()  # col/server  ib_dev -> HIP id

# mesh_gpu_on / mesh_gpu_off
#   Toggle GPU memory for the next mesh_execute. Only the GPU run needs the
#   longer budget: each process pays a HIP init (~1s idle, more under contention)
#   on top of the RDMA setup, which the host-memory timeouts are too tight for.
mesh_gpu_on() {
    MESH_USE_GPU=1
    MESH_CLI_TIMEOUT=$(( _MESH_CLI_TIMEOUT0 * MESH_GPU_TIME_SCALE ))
    MESH_SRV_TIMEOUT=$(( _MESH_SRV_TIMEOUT0 * MESH_GPU_TIME_SCALE ))
    MESH_SRV_WAIT_LOCAL=$(awk "BEGIN{print $_MESH_SRV_WAIT_LOCAL0 * $MESH_GPU_TIME_SCALE}")
    MESH_SRV_WAIT_REMOTE=$(awk "BEGIN{print $_MESH_SRV_WAIT_REMOTE0 * $MESH_GPU_TIME_SCALE}")
}
mesh_gpu_off() {
    MESH_USE_GPU=""
    MESH_CLI_TIMEOUT=$_MESH_CLI_TIMEOUT0
    MESH_SRV_TIMEOUT=$_MESH_SRV_TIMEOUT0
    MESH_SRV_WAIT_LOCAL=$_MESH_SRV_WAIT_LOCAL0
    MESH_SRV_WAIT_REMOTE=$_MESH_SRV_WAIT_REMOTE0
}

# mesh_prepare <tool> [peer_host] [want_gpu]
#   Resolves the binary on both sides and, when want_gpu is true, works out
#   whether GPU memory is usable (setting MESH_GPU_READY). Returns 1 if the step
#   cannot run at all (binary missing on either side), having already logged why.
#   Every degrade path warns exactly once here rather than once per pair.
#
#   Runs always start on host memory; callers opt into GPU memory per run via
#   mesh_gpu_on. Intra-node (step 4) passes want_gpu=false: it is a fabric
#   reachability probe, and MORI moves data intra-node over XGMI, not RDMA.
mesh_prepare() {
    local tool="$1" peer="${2:-}" want_gpu="${3:-true}"
    MESH_CLI_BIN=""; MESH_SRV_BIN=""; MESH_GPU_READY=""
    MESH_GPU_DMABUF_OK=""; MESH_GPU_DMABUF=""; MESH_GPU_MODE=""; MESH_GPU_PEER_PROVEN=""
    MESH_RGPU=(); MESH_CGPU=()
    mesh_gpu_off

    MESH_CLI_BIN=$(resolve_perftest "$tool")
    if [[ -z "$MESH_CLI_BIN" ]]; then
        log_warn "$tool not found (searched $MORI_PERFTEST_PREFIX/bin and \$PATH), skipping"
        perftest_hint; return 1
    fi
    if [[ -n "$peer" ]]; then
        # Resolve on the peer too. Previously only the local side was checked, so a
        # peer without perftest showed up as every pair being unreachable.
        MESH_SRV_BIN=$(resolve_perftest "$tool" "$peer")
        if [[ -z "$MESH_SRV_BIN" ]]; then
            log_warn "$tool not found on $peer (searched $MORI_PERFTEST_PREFIX/bin and \$PATH), skipping"
            perftest_hint; return 1
        fi
    else
        MESH_SRV_BIN="$MESH_CLI_BIN"
    fi

    [[ "$want_gpu" == "true" && "$USE_GPU_MEM" == "true" ]] || return 0

    # _GPU_PAIR_SNIPPET numbers GPUs by KFD topology node (every physical GPU),
    # but perftest reads --use_rocm=<id> in the process-visible HIP ordinal
    # space. If HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES restricts or reorders
    # the set, those two numbering schemes diverge and the ids select the wrong
    # GPU or run out of range -- false failures. Clear the filter for the probe
    # so the two agree; a diagnostic wants every rail anyway, not a subset.
    if [[ -n "${HIP_VISIBLE_DEVICES:-}${ROCR_VISIBLE_DEVICES:-}${CUDA_VISIBLE_DEVICES:-}" ]]; then
        log_warn "clearing HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES for the GPU-memory pass (KFD ordinals must match HIP's)"
        unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
    fi

    # Both ends must agree on memory type, so a one-sided capability is useless.
    local rocm_ok=true
    perftest_has_rocm "$MESH_CLI_BIN" || rocm_ok=false
    if [[ "$rocm_ok" == "true" && -n "$peer" ]]; then
        perftest_has_rocm "$MESH_SRV_BIN" "$peer" || rocm_ok=false
    fi
    if [[ "$rocm_ok" != "true" ]]; then
        log_warn "perftest lacks ROCm support -- skipping the GPU-memory pass"
        perftest_hint; return 0
    fi

    if ! build_gpu_map MESH_RGPU; then
        log_warn "no GPUs found via KFD topology -- skipping the GPU-memory pass"
        return 0
    fi
    if [[ -n "$peer" ]] && ! build_gpu_map MESH_CGPU "$peer"; then
        log_warn "no GPUs found on $peer -- skipping the GPU-memory pass"
        MESH_RGPU=(); return 0
    fi

    # How to reach GPU memory: the first path in gpu_reg_order that works.
    perftest_has_rocm_dmabuf "$MESH_CLI_BIN" && MESH_GPU_DMABUF_OK=1
    if [[ -n "$peer" && -n "$MESH_GPU_DMABUF_OK" ]] && \
       ! perftest_has_rocm_dmabuf "$MESH_SRV_BIN" "$peer"; then
        MESH_GPU_DMABUF_OK=""   # both ends must agree on the registration path
    fi
    # Probe with a NIC the mesh actually tests. MESH_RGPU covers every device
    # under /sys/class/infiniband, which on a mixed host includes management
    # NICs carrying no RDMA traffic; iterating ${!assoc[@]} picks one in bash
    # hash order, so the loopback could fail on an untested NIC and skip the
    # whole GPU pass on a host where every rail works.
    local pdev="" pgpu="" _d
    for _d in "${LOCAL_DEVS[@]}"; do
        if [[ -n "${MESH_RGPU[$_d]:-}" ]]; then pdev="$_d"; pgpu="${MESH_RGPU[$_d]}"; break; fi
    done
    if [[ -z "$pdev" ]]; then
        log_warn "none of the tested NICs has a paired GPU -- skipping the GPU-memory pass"
        MESH_RGPU=(); MESH_CGPU=(); return 0
    fi
    # Against a peer, prove the path there too, on the NIC of the same name (the
    # rail partner on a rail-aligned fabric): a path only this host has would
    # fail every pair. Without that NIC the proof is this host's alone.
    local rdev="" rgpu=""
    if [[ -n "$peer" ]]; then
        if [[ -n "${MESH_CGPU[$pdev]:-}" ]]; then
            rdev="$pdev"; rgpu="${MESH_CGPU[$pdev]}"; MESH_GPU_PEER_PROVEN=1
        else
            log_warn "$peer has no $pdev with a paired GPU -- GPU registration path proven on this host only"
        fi
    fi
    mesh_gpu_on                 # probe under the GPU timeout budget (HIP init)
    if ! probe_gpu_mem_mode "$pdev" "$pgpu" ${rdev:+"$peer" "$rdev" "$rgpu"}; then
        mesh_gpu_off
        # A ROCm-capable perftest and a paired GPU are both present, so this is
        # not a missing prerequisite we can skip past: the GPUDirect path this
        # check exists to validate is genuinely unusable. Fail rather than warn,
        # or `mori check` goes green on a host where GPU transfers cannot run.
        if [[ -n "$MESH_GPU_DMABUF_OK" ]]; then
            log_fail "GPU memory unreachable via peer_mem or dma-buf${rdev:+ on both this host and $peer} -- GPUDirect RDMA unusable"
        else
            log_fail "GPU memory unreachable via peer_mem${rdev:+ on both this host and $peer}, and this perftest has no dma-buf support"
            log_warn "  rebuild perftest with --enable-rocm-dmabuf"
        fi
        MESH_RGPU=(); MESH_CGPU=(); return 0
    fi
    mesh_gpu_off
    if [[ "$MESH_GPU_MODE" == "dma-buf" ]] && ! mori_dmabuf_reg_preferred; then
        log_warn "peer_mem unavailable${rdev:+ on this host or $peer} -- using dma-buf (ibv_reg_dmabuf_mr) for GPU memory, as MORI would"
    fi
    MESH_GPU_READY=1
    return 0
}

# Fabric topology, derived from the inter-node host-memory mesh. Set by
# assess_fabric_topology() and reported once at the end of the run, because it
# is a property of the cluster rather than of any single step.
FABRIC_TOPOLOGY=""      # "" (unknown) | rail-only | partial | full
FABRIC_TOPO_DETAIL=""

# assess_fabric_topology <cell_assoc> <nrows> <ncols>
#   Classify the fabric from which cells carried traffic. On a rail-only cluster
#   NIC i reaches only NIC i on the peer, so the mesh is diagonal: that is the
#   expected shape there, not a fault, and mesh_report already declines to fail
#   on it. What it cannot do is tell the reader what the shape *means* for MORI.
assess_fabric_topology() {
    local -n _c="$1"; local nr="$2" nc="$3"
    local i j n=$nr diag_ok=0 off_ok=0 off_total=0
    (( nc < n )) && n=$nc
    (( n > 0 )) || return 0
    for (( i=0; i<nr; i++ )); do
        for (( j=0; j<nc; j++ )); do
            if (( i == j )); then
                [[ "${_c[$i,$j]:-x}" =~ ^[0-9.]+$ ]] && diag_ok=$(( diag_ok + 1 ))
            else
                off_total=$(( off_total + 1 ))
                [[ "${_c[$i,$j]:-x}" =~ ^[0-9.]+$ ]] && off_ok=$(( off_ok + 1 ))
            fi
        done
    done
    (( off_total > 0 )) || return 0
    if (( off_ok == 0 && diag_ok == 0 )); then
        # Nothing carried traffic at all. Distinct from rail-only, which needs
        # the rails to actually be up -- calling this "partially connected" would
        # tell the reader some pairs work when none do.
        FABRIC_TOPOLOGY="none"
        FABRIC_TOPO_DETAIL="0/$n rails up, 0/$off_total cross-rail pairs reachable"
    elif (( off_ok == 0 && diag_ok > 0 )); then
        FABRIC_TOPOLOGY="rail-only"
        FABRIC_TOPO_DETAIL="$diag_ok/$n rails up, 0/$off_total cross-rail pairs reachable"
    elif (( off_ok == off_total )); then
        FABRIC_TOPOLOGY="full"
        FABRIC_TOPO_DETAIL="all $off_total cross-rail pairs reachable"
    else
        FABRIC_TOPOLOGY="partial"
        FABRIC_TOPO_DETAIL="$diag_ok/$n rails up, $off_ok/$off_total cross-rail pairs reachable"
    fi
}

# report_fabric_topology
#   One line at the end of the run. MORI-EP v1 does not support a rail-only
#   fabric today, and that is invisible in the per-step output: every step
#   passes, because a rail-only fabric is not broken -- it just is not what
#   MORI-EP v1 needs. A WARN, not a FAIL: the check reports what the fabric is,
#   and whether that suits a given consumer is a fact about the consumer.
report_fabric_topology() {
    [[ -n "$FABRIC_TOPOLOGY" ]] || return 0
    case "$FABRIC_TOPOLOGY" in
        full)
            # Say so rather than staying silent: a reader cannot tell "classified
            # as fully routed" from "the classifier never ran", and this is the
            # line that tells them MORI-EP has the paths it needs.
            log_ok "fabric is fully routed ($FABRIC_TOPO_DETAIL) — MORI-EP v1 cross-rail paths present"
            ;;
        none)
            # A completely dead fabric is a failure, not a topology note: no MORI
            # cross-node workload can run. Fail so the script's exit status
            # reflects it even when firmware/QoS pass (mesh_report only warns on
            # unreachable pairs, so nothing else fails the run here).
            log_fail "no inter-node RDMA path on any NIC pair ($FABRIC_TOPO_DETAIL)"
            log_warn "  neither MORI-EP nor MORI-IO can run cross-node here. Step 5 shows the"
            log_warn "  whole matrix failing, which is a fabric or QoS problem, not a topology."
            ;;
        rail-only)
            log_warn "fabric looks rail-only ($FABRIC_TOPO_DETAIL)"
            log_warn "  MORI-EP v1 does not support rail-only clusters currently: dispatch/combine"
            log_warn "  sends cross-rail (NIC i -> NIC j), which has no path here. Rail-only"
            log_warn "  support for the internode-v1 and v1_ll kernels is in progress."
            log_warn "  MORI-IO with MORI_IO_RAIL_AFFINITY=1 stays on-rail and is expected to work."
            ;;
        partial)
            log_warn "fabric is partially connected ($FABRIC_TOPO_DETAIL)"
            log_warn "  neither a clean rail-only nor a fully routed fabric -- cross-rail traffic"
            log_warn "  works for some NIC pairs and not others. Check the x cells in Step 5;"
            log_warn "  MORI-EP v1 needs cross-rail paths and will fail on the missing ones."
            ;;
    esac
}

# rail_pairs <cell_assoc> <row_arr> <col_arr> <out_rows> <out_cols>
#   Fills out_rows/out_cols with the rail-aligned pairs of a host-memory mesh.
#   A rail is the reachable pair for local NIC i, not blindly local[i] <->
#   remote[i]: if the two nodes enumerate their devices in different orders the
#   physical rail is a permuted pair, and the diagonal would either skip a good
#   rail (rail-only fabric) or measure a cross-rail pair as if it were on-rail
#   (fully routed). So take the diagonal when it is reachable, else fall back to
#   the single reachable pair in that row -- which on a rail-only fabric is the
#   actual rail. When a row has several reachable pairs (fully routed) the
#   diagonal is reachable too, so the ambiguous case never reaches the fallback.
#   Namerefs carry a __rp_ prefix so a caller's own names cannot alias them.
rail_pairs() {
    local -n __rp_cell="$1" __rp_rows="$2" __rp_cols="$3" __rp_or="$4" __rp_oc="$5"
    __rp_or=(); __rp_oc=()
    local i jj jsel jreach nreach
    for (( i=0; i<${#__rp_rows[@]}; i++ )); do
        jsel=-1
        if [[ "${__rp_cell[$i,$i]:-x}" =~ ^[0-9.]+$ ]]; then
            jsel=$i
        else
            jreach=-1; nreach=0
            for (( jj=0; jj<${#__rp_cols[@]}; jj++ )); do
                [[ "${__rp_cell[$i,$jj]:-x}" =~ ^[0-9.]+$ ]] || continue
                jreach=$jj; nreach=$(( nreach + 1 ))
            done
            (( nreach == 1 )) && jsel=$jreach
        fi
        (( jsel >= 0 )) || continue
        __rp_or+=("${__rp_rows[$i]}"); __rp_oc+=("${__rp_cols[$jsel]}")
    done
}

# gpu_mesh_check <tool> <peer> <row_arr> <col_arr> <rgid_assoc> <cgid_assoc>
#                <host_cell_assoc> <label> <unit> <fmt>
#   Full NxM GPU-memory mesh, mirroring the host-memory mesh that just ran.
#   host_cell_assoc is that host matrix, keyed "<row>,<col>": a GPU failure only
#   implicates GPUDirect if the same pair passed on host memory.
#
#   This used to probe the rail-aligned diagonal only, on the argument that the
#   host mesh had already established reachability and GPU memory only needed to
#   confirm the rails MORI transfers over. That assumed cross-NIC GPUDirect
#   follows from the diagonal, which nothing verifies -- peer-memory registration
#   and the ToR path are not the same question. The full mesh costs NxM HIP inits
#   instead of N; that is the price of measuring it rather than assuming it.
#   mesh_execute already keys the GPU per cell (MESH_RGPU[row] / MESH_CGPU[col]),
#   so off-diagonal pairs use each side's own NIC-local GPU with no extra work.
gpu_mesh_check() {
    local tool="$1" peer="$2"
    local -n _rr="$3" _cc="$4" _rg="$5" _cg="$6" _hc="$7"
    local hc_name="$7"
    local label="$8" unit="$9" fmt="${10}"

    [[ -n "$MESH_GPU_READY" ]] || return 0
    local nr=${#_rr[@]} nc=${#_cc[@]}
    (( nr > 0 && nc > 0 )) || return 0
    local n=$nr; (( nc < n )) && n=$nc

    # Probe only what host memory already proved. A pair with no fabric path
    # cannot say anything about GPUDirect, and re-probing it costs a full GPU
    # timeout (MESH_CLI_TIMEOUT x MESH_GPU_TIME_SCALE) to rediscover Step 5's
    # answer. On a rail-only cluster that is 56 of 64 pairs, ~84s of pure
    # timeout. Gating also means every failure below genuinely implicates
    # GPUDirect, so the verdict needs no "unless the fabric was already broken"
    # caveat.
    local i j gated=0 gated_off=0
    for (( i=0; i<nr; i++ )); do
        for (( j=0; j<nc; j++ )); do
            if [[ "${_hc[$i,$j]:-x}" =~ ^[0-9.]+$ ]]; then
                gated=$(( gated + 1 )); (( i != j )) && gated_off=$(( gated_off + 1 ))
            fi
        done
    done
    if (( gated == 0 )); then
        log_warn "$label: no pair reachable on host memory, skipping the GPU-memory pass"
        return 0
    fi

    # ---- Phase A: cross-rail coverage, concurrent ----------------------------
    # Skipped when host memory only proved the diagonal (a rail-only fabric):
    # Phase B covers those same pairs, and serially, so running both would just
    # measure the diagonal twice.
    if (( gated_off > 0 )); then
        log_ok "$label: GPU-memory mesh over the $gated pair(s) reachable on host memory, via ${MESH_GPU_MODE:-unknown}, timeouts x$MESH_GPU_TIME_SCALE for HIP init"
        mesh_gpu_on
        local -A GCELL=()
        mesh_execute GCELL "$tool" "$peer" false "$( [[ "$tool" == ib_write_bw ]] && echo 1000 )" \
                     _rg _cg _rr _cc false "$hc_name"
        mesh_gpu_off
        mesh_report GCELL _rr _cc "$label GPU memory" "$unit" "$fmt" no

        # Reachability only -- no threshold. Concurrent probes do not produce
        # numbers worth judging: measured on cv350, the same healthy fabric
        # flagged 10/64 then 6/64 pairs below BW_THRESHOLD across two runs, a
        # different set each time, while reachability stayed 64/64. Contention
        # moves the numbers, not the connectivity. Phase B does the judging.
        local bad=0
        for (( i=0; i<nr; i++ )); do
            for (( j=0; j<nc; j++ )); do
                [[ "${_hc[$i,$j]:-x}" =~ ^[0-9.]+$ ]] || continue
                [[ "${GCELL[$i,$j]:-x}" =~ ^[0-9.]+$ ]] || bad=$(( bad + 1 ))
            done
        done
        if (( bad == 0 )); then
            log_ok "$label GPU memory: all $gated pair(s) reachable on GPU memory"
        else
            log_fail "$label GPU memory: $bad/$gated pair(s) reachable on host memory but not on GPU -- GPUDirect RDMA problem"
            # When the peer could not be probed, the mode was proven by a
            # loopback on THIS host only, so a peer missing the same
            # registration path looks identical from here.
            [[ -n "$peer" && -z "$MESH_GPU_PEER_PROVEN" ]] && \
                log_warn "  $MESH_GPU_MODE was proven on this host only; a peer without it fails the same way"
        fi
    fi

    # ---- Phase B: the numbers, serially --------------------------------------
    # The rail-aligned pairs are what MORI actually transfers over, and these are
    # the figures a user would quote, so they run one at a time: 8 rails at once
    # oversubscribes the host badly enough that some land at a third of line rate
    # (69a3027b). n probes at a few seconds each is a cheap price for numbers
    # that mean something -- and unlike Phase A, these are worth judging.
    local -a R=() C=(); local diag_gated
    rail_pairs "$hc_name" "$3" "$4" R C
    diag_gated=${#R[@]}
    if (( diag_gated == 0 )); then
        log_warn "$label GPU memory: no rail-aligned pair reachable on host memory, skipping the serial pass"
        return 0
    fi

    log_ok "$label: GPU-memory serial pass over $diag_gated rail-aligned pair(s) for per-rail numbers"
    local MESH_PARALLEL=1
    mesh_gpu_on
    local -A RCELL=()
    mesh_execute RCELL "$tool" "$peer" false "$( [[ "$tool" == ib_write_bw ]] && echo 1000 )" \
                 _rg _cg R C true
    mesh_gpu_off

    local thr dir
    if [[ "$tool" == "ib_write_bw" ]]; then thr="$BW_THRESHOLD"; dir=min
    else                                    thr="$LAT_THRESHOLD"; dir=max; fi

    local ok=0 slow=0 dead=0 v gpu
    for (( i=0; i<diag_gated; i++ )); do
        v="${RCELL[$i,$i]:-x}"; gpu="${MESH_RGPU[${R[$i]}]:-?}"
        result "$label GPU memory serial" "${R[$i]}" "${C[$i]}" "$v" "$thr"
        if [[ "$v" =~ ^[0-9.]+$ ]]; then
            if awk -v v="$v" -v t="$thr" -v d="$dir" \
                   'BEGIN{exit !((d=="min" && v<t) || (d=="max" && v>t))}'; then
                slow=$(( slow + 1 ))
                printf "  %-12s <-> %-12s (gpu %s) : %s %s  <-- %s threshold %s %s\n" \
                       "${R[$i]}" "${C[$i]}" "$gpu" "$v" "$unit" \
                       "$( [[ $dir == min ]] && echo below || echo above )" "$thr" "$unit"
            else
                ok=$(( ok + 1 ))
                printf "  %-12s <-> %-12s (gpu %s) : %s %s\n" "${R[$i]}" "${C[$i]}" "$gpu" "$v" "$unit"
            fi
        else
            dead=$(( dead + 1 ))
            printf "  %-12s <-> %-12s (gpu %s) : FAILED (host memory passed)\n" \
                   "${R[$i]}" "${C[$i]}" "$gpu"
        fi
    done
    if (( slow == 0 && dead == 0 )); then
        log_ok "$label GPU memory: all $ok rail(s) passed (threshold $dir $thr $unit)"
        return 0
    fi
    (( slow )) && log_fail \
        "$label GPU memory: $slow/$diag_gated rail(s) completed but missed the $thr $unit threshold"
    (( dead )) && log_fail \
        "$label GPU memory: $dead/$diag_gated rail(s) passed on host memory but failed on GPU -- GPUDirect RDMA problem"
    return 0
}

# nic_ipv4 <dev>   -> first IPv4 of the device's netdev (empty if none)
nic_ipv4() {
    local dev="$1" nd
    nd=$(ls "/sys/class/infiniband/$dev/device/net" 2>/dev/null | head -1)
    [[ -n "$nd" ]] || { echo ""; return; }
    ip -o -4 addr show dev "$nd" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1
}

# intra_reachable <src_dev> <dst_dev>
#   0 if src can route to dst on this host (same backend fabric), 1 otherwise.
#   Uses the per-source policy routing table (the same path RoCEv2 traffic takes
#   when it hairpins through the ToR), so it matches what ib_write_bw will do.
intra_reachable() {
    local sip dip stable
    sip=$(nic_ipv4 "$1"); dip=$(nic_ipv4 "$2")
    [[ -n "$sip" && -n "$dip" ]] || return 0   # can't tell -> don't skip
    stable=$(ip rule show 2>/dev/null | awk -v ip="$sip" \
        '$0 ~ ("from "ip"[ /]") {for(i=1;i<=NF;i++) if($i=="lookup") print $(i+1)}' | head -1)
    [[ -n "$stable" ]] || return 0             # no policy table -> don't skip
    # dst is reachable if it falls inside any prefix present in src's table
    local pfx
    while read -r pfx; do
        [[ -n "$pfx" ]] || continue
        if python3 -c "import ipaddress,sys; sys.exit(0 if ipaddress.ip_address('$dip') in ipaddress.ip_network('$pfx',strict=False) else 1)" 2>/dev/null; then
            return 0
        fi
    done < <(ip route show table "$stable" 2>/dev/null | awk '$1 ~ /\//{print $1}')
    return 1
}

# ==================== parallel full-mesh runner =================

# mesh_execute fills <cell_assoc>[i,j] with a numeric metric, "x" (fail) or "-" (self).
#   mesh_execute <cell_assoc> <tool> <server_host> <self_skip> <iters> \
#                <row_gid_assoc> <col_gid_assoc> <row_arr> <col_arr>
#   tool=ib_write_bw -> BW avg (Gbps);  tool=ib_write_lat -> avg latency (us);
#   tool=ib_atomic_bw -> BW avg (Gbps) of the 8-byte atomic stream.
#   iters: empty = ib_* default; otherwise "-n <iters>".
#   Probes run in parallel, throttled to MESH_PARALLEL. Each pair uses a unique
#   port so concurrent runs don't collide.
mesh_execute() {
    local -n _cell="$1" _rgid="$6" _cgid="$7" _row="$8" _col="$9"
    local tool="$2" shost="$3" self_skip="$4" iters="$5"
    local diag_only="${10:-false}"   # true => probe only row[i] <-> col[i]
    # Optional: name of an assoc array keyed "<i>,<j>". When given, probe only
    # the cells that hold a number there. Used to run the GPU pass over exactly
    # the pairs host memory already proved, so a pair with no fabric path is not
    # re-probed at the GPU timeout budget to learn what Step 5 already reported.
    local gate_name="${11:-}"
    local nr=${#_row[@]} nc=${#_col[@]}
    local extra key col
    if [[ "$tool" == "ib_write_bw" ]]; then
        extra="-s $MSG_SIZE --report_gbits"; key="$MSG_SIZE"; col='$(NF-1)'
        [[ "$BW_QP" -gt 1 ]] && extra="$extra -q $BW_QP"
    elif [[ "$tool" == "ib_atomic_bw" ]]; then
        # Atomics are always 8 bytes; -F keeps the cpufreq warning off the result.
        extra="-F --report_gbits"; key="8[[:space:]]"; col='$(NF-1)'
    else
        extra="-s $LAT_MSG_SIZE"; key="$LAT_MSG_SIZE"; col='$6'
    fi
    [[ -n "$iters" ]] && extra="$extra -n $iters"

    local tmpd; tmpd=$(mktemp -d)
    local i j k port running=0
    # One diagonal after the other (row i with column i+k), not row by row: the probes
    # of a diagonal use different NICs on both sides (only where two diagonals meet can
    # a NIC serve two). Row by row, those that ran at once were the probes of one client
    # NIC and shared its line rate, the first row most: between two AINIC hosts, 3 to 6
    # of its 8 pairs came out at half speed in every run.
    for (( k=0; k<nc; k++ )); do
        for (( i=0; i<nr; i++ )); do
            j=$(( (i + k) % nc ))
            if [[ "$self_skip" == "true" && "${_row[$i]}" == "${_col[$j]}" ]] \
               || [[ "$diag_only" == "true" && $i -ne $j ]]; then
                printf -- '-' > "$tmpd/$i.$j"; continue
            fi
            if [[ -n "$gate_name" ]]; then
                local _gk="${gate_name}[$i,$j]"
                [[ "${!_gk:-x}" =~ ^[0-9.]+$ ]] || { printf -- '-' > "$tmpd/$i.$j"; continue; }
            fi
            port=$(( IB_PORT + i * nc + j ))   # unique per pair
            (
                local is_local=false base_wait="$MESH_SRV_WAIT_REMOTE"
                [[ "$shost" == "localhost" || "$shost" == "127.0.0.1" ]] && { is_local=true; base_wait="$MESH_SRV_WAIT_LOCAL"; }
                local result="x" try sp out rc m tport sw
                # Retry only transient "server not ready yet" races (client couldn't
                # open the out-of-band socket because the server hadn't bound the port).
                # A genuine unreachable pair connects on TCP but the RDMA QP never comes
                # up -> the client hits its timeout (rc=124); those are NOT retried, so
                # dead NICs don't waste attempts.
                # GPU memory: each side binds the GPU paired with its own NIC, so
                # the two ids normally differ. Empty when running on host memory.
                local sgpu="" cgpu="" dmabuf=""
                if [[ -n "$MESH_USE_GPU" ]]; then
                    # --use_rocm_dmabuf modifies --use_rocm, it does not replace
                    # it: the device id still comes from --use_rocm.
                    [[ -n "$MESH_GPU_DMABUF" ]] && dmabuf=" --use_rocm_dmabuf"
                    [[ -n "${MESH_CGPU[${_col[$j]}]:-}" ]] && sgpu=" --use_rocm=${MESH_CGPU[${_col[$j]}]}$dmabuf"
                    [[ -n "${MESH_RGPU[${_row[$i]}]:-}" ]] && cgpu=" --use_rocm=${MESH_RGPU[${_row[$i]}]}$dmabuf"
                fi
                for (( try=0; try<=MESH_RETRIES; try++ )); do
                    tport=$(( port + try * nr * nc ))   # fresh port each try (old server may linger)
                    # SL and traffic class, as a MORI job sets them. With --sl alone the
                    # probes were not in MORI's class: of two into one NIC, two packets in
                    # three were retransmissions, with no ECN mark. With the class there
                    # were none, and ECN marks instead (AINIC, 2026-12-28).
                    local cls="--sl $MORI_RDMA_SL --tclass $MORI_RDMA_TC"
                    local sa="-p $tport -x ${_cgid[${_col[$j]}]} $cls $extra$sgpu"
                    local ca="-p $tport -x ${_rgid[${_row[$i]}]} $cls $extra$cgpu"
                    # Server is wrapped in `timeout` so an unreachable pair can never make
                    # `wait` block forever (no client ever connects -> server self-exits).
                    if $is_local; then
                        timeout "$MESH_SRV_TIMEOUT" $MESH_SRV_BIN -d "${_col[$j]}" $sa &>/dev/null &
                    else
                        "${SSH_PREFIX[@]}" ssh $SSH_OPTS "$SSH_USER@$shost" \
                            "timeout $MESH_SRV_TIMEOUT $MESH_SRV_BIN -d ${_col[$j]} $sa" &>/dev/null &
                    fi
                    sp=$!
                    sw=$(awk "BEGIN{print $base_wait + $try*0.8}")   # wait longer on later tries
                    sleep "$sw"
                    rc=0
                    out=$(timeout "$MESH_CLI_TIMEOUT" $MESH_CLI_BIN -d "${_row[$i]}" $ca "$shost" 2>&1) || rc=$?
                    kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
                    if (( rc == 0 )); then
                        m=$(echo "$out" | grep "^[[:space:]]*$key" | awk "{print $col}" | head -1)
                        [[ "$m" =~ ^[0-9.]+$ ]] && { result="$m"; break; }
                    fi
                    # stop unless this looks like a server-not-ready race
                    grep -qiE "couldn'?t connect|unable to (init|open).*socket|connection refused|read.*server" <<<"$out" || break
                done
                echo "$result" > "$tmpd/$i.$j"
            ) &
            running=$(( running + 1 ))
            if (( running >= MESH_PARALLEL )); then wait -n 2>/dev/null; running=$(( running - 1 )); fi
        done
    done
    wait

    for (( i=0; i<nr; i++ )); do
        for (( j=0; j<nc; j++ )); do
            local v; v=$(cat "$tmpd/$i.$j" 2>/dev/null)
            [[ "$v" =~ ^[0-9.]+$ || "$v" == "-" ]] || v="x"
            _cell["$i,$j"]="$v"
        done
    done
    rm -rf "$tmpd"
}

# mesh_report prints a reachability matrix + a value matrix + summary.
#   mesh_report <cell_assoc> <row_arr> <col_arr> <title> <unit> <fmt> [show_reach]
#   fmt: "int" (round) or "f1" (1 decimal) for the value matrix.
#   show_reach: "no" skips the reachability matrix (e.g. inter-node latency, where
#   the BW step already reported it); the summary line is still printed. Default "yes".
mesh_report() {
    local -n _cell="$1" _row="$2" _col="$3"
    local title="$4" unit="$5" fmt="$6" show_reach="${7:-yes}"
    local nr=${#_row[@]} nc=${#_col[@]}
    local i j ok=0 fail=0
    local hdr; hdr=$(printf "  %-10s" "")
    for (( j=0; j<nc; j++ )); do hdr+=$(printf " %6s" "$(echo "${_col[$j]}" | sed 's/bnxt_//')"); done

    if [[ "$show_reach" != "no" ]]; then
        echo ""
        echo -e "  $title reachability  (${GREEN}✓${NC}=ok ${RED}✗${NC}=fail '-'=self)  rows=client cols=server"
        echo "$hdr"
    fi
    for (( i=0; i<nr; i++ )); do
        local row; row=$(printf "  %-10s" "$(echo "${_row[$i]}" | sed 's/bnxt_//')")
        for (( j=0; j<nc; j++ )); do
            local c="${_cell[$i,$j]}"
            result "$title" "${_row[$i]}" "${_col[$j]}" "$c"
            # 6 spaces + 1 glyph = 7 cols, matching the header's `printf " %6s"`
            # columns. Color escapes have zero display width, so pad by hand.
            if [[ "$c" == "-" ]]; then row+="      -"
            elif [[ "$c" == "x" ]]; then row+="      ${RED}✗${NC}"; (( fail++ ))
            else row+="      ${GREEN}✓${NC}"; (( ok++ )); fi
        done
        [[ "$show_reach" != "no" ]] && echo -e "$row"
    done

    echo ""
    # Qualify the numbers when they were measured concurrently. Up to
    # MESH_PARALLEL pairs run at once, which moves the throughput a lot: the same
    # healthy fabric measured 84-386 Gbps in one run and 243-386 in the next,
    # against 345-387 serially. Reachability survives contention -- that is what
    # the mesh is for, and nothing here judges the figures -- but a bare "Gbps
    # matrix" invites the reader to quote them. Serial callers get no qualifier.
    local qual=""
    (( MESH_PARALLEL > 1 )) && qual="   (concurrent x$MESH_PARALLEL — reachability probe, not a benchmark)"
    echo "  $title $unit matrix$qual"
    echo "$hdr"
    for (( i=0; i<nr; i++ )); do
        local row; row=$(printf "  %-10s" "$(echo "${_row[$i]}" | sed 's/bnxt_//')")
        for (( j=0; j<nc; j++ )); do
            local c="${_cell[$i,$j]}"
            if [[ "$c" =~ ^[0-9.]+$ ]]; then
                if [[ "$fmt" == "int" ]]; then c=$(printf "%.0f" "$c"); else c=$(printf "%.1f" "$c"); fi
            fi
            row+=$(printf " %6s" "$c")
        done
        echo "$row"
    done

    echo ""
    local total=$(( ok + fail ))
    if (( fail == 0 )); then log_ok "$title: all $total ordered pairs reachable"
    else log_warn "$title: $ok/$total reachable, $fail unreachable (see ✗ cells)"; fi
}

# version_ge <candidate> <min>
#   true if <candidate> >= <min>, comparing dotted/hyphenated version strings
#   (e.g. "1.117.5-a-45", "237.1.145.0") via `sort -V`.
version_ge() {
    local cand="$1" min="$2"
    [[ "$cand" == "$min" ]] && return 0
    [[ "$(printf '%s\n%s\n' "$cand" "$min" | sort -V | head -1)" == "$min" ]]
}

# check_ainic_version_recommendation <fw_version>
#   warns if the AINIC firmware is on the IBGDA-incapable 1.117.1 branch, or
#   below the required minimum for cross-node IBGDA. It is a warning, not a
#   failure: IBGDA needs the minimum, but the host-proxy backend
#   (MORI_ENABLE_HOST_PROXY=1) does cross-node RDMA without IBGDA, so an old
#   firmware still runs. An *undetectable* version also warns. So does a 1.117.5
#   build from a-45 on, which can mishandle retransmitted RDMA READs (Known Issues in
#   docs/MORI-IO-GUIDE.md; MORI-IO avoids it with MORI_IO_QP_MAX_RD_ATOMIC=1).
check_ainic_version_recommendation() {
    local ver="$1"
    [[ -n "$ver" ]] || { log_warn "cannot verify AINIC firmware version against requirement (empty)"; return; }
    # Same reasoning as the Broadcom path: unparseable means undetectable.
    [[ "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+ ]] || {
        log_warn "cannot parse AINIC firmware version '$ver' against requirement"; return; }
    if [[ "$ver" =~ ^1\.117\.1([.-]|$) ]]; then
        log_warn "AINIC firmware $ver is on the 1.117.1 branch, which does NOT support IBGDA — upgrade to >= $AINIC_MIN_VER for IBGDA, or use MORI_ENABLE_HOST_PROXY=1"
    elif version_ge "$ver" "$AINIC_MIN_VER"; then
        log_ok "AINIC firmware $ver meets the required minimum (>= $AINIC_MIN_VER) for cross-node IBGDA"
    else
        log_warn "AINIC firmware $ver is below the minimum (>= $AINIC_MIN_VER) for cross-node IBGDA — upgrade for IBGDA, or use MORI_ENABLE_HOST_PROXY=1"
    fi
    if [[ "$ver" =~ ^1\.117\.5-a-?([0-9]+)$ ]] && (( 10#${BASH_REMATCH[1]} >= 45 )); then
        log_warn "AINIC firmware $ver can mishandle retransmitted RDMA READs (seen on 1.117.5-a-45, a-77 and a-196): MORI-IO transfers may fail with flush errors or return incomplete data — set MORI_IO_QP_MAX_RD_ATOMIC=1 (Known Issues in docs/MORI-IO-GUIDE.md)"
    fi
}

# check_bnxt_version_recommendation <fw_version>
#   classifies Broadcom firmware by major branch against known-good/known-bad
#   ranges for cross-node IBGDA. Firmware that is not known-good warns rather
#   than fails, including an unverified branch: IBGDA wants the minimum, but the
#   host-proxy backend (MORI_ENABLE_HOST_PROXY=1) does cross-node RDMA without
#   IBGDA, so an old firmware still runs. An *undetectable* version also warns.
check_bnxt_version_recommendation() {
    local ver="$1" major="${1%%.*}" min=""
    [[ -n "$ver" ]] || { log_warn "cannot verify Broadcom firmware version against requirement (empty)"; return; }
    # An unparseable string (niccli reports "N/A" for RoCE firmware on some
    # cards) is an undetectable version, not a bad one -- warn, do not fail.
    [[ "$ver" =~ ^[0-9]+(\.[0-9]+)+$ ]] || {
        log_warn "cannot parse Broadcom firmware version '$ver' against requirement"; return; }
    case "$major" in
        231|232) log_warn "Broadcom firmware $ver is on the $major.x branch, which is too old for IBGDA — upgrade to >= $BNXT_MIN_VER_235 or >= $BNXT_MIN_VER_237 for IBGDA, or use MORI_ENABLE_HOST_PROXY=1"; return ;;
        235) min="$BNXT_MIN_VER_235" ;;
        237) min="$BNXT_MIN_VER_237" ;;
        *)   log_warn "Broadcom firmware $ver is on an unverified branch ($major.x) — known-good: >= $BNXT_MIN_VER_235 on 235.x or >= $BNXT_MIN_VER_237 on 237.x; known-bad: 231.x, 232.x. Use MORI_ENABLE_HOST_PROXY=1 if IBGDA is unavailable"; return ;;
    esac
    if version_ge "$ver" "$min"; then
        log_ok "Broadcom firmware $ver is solid (>= $min on the $major.x branch)"
    else
        log_warn "Broadcom firmware $ver is below the minimum on the $major.x branch (>= $min) for IBGDA — upgrade for IBGDA, or use MORI_ENABLE_HOST_PROXY=1"
    fi
}

# dominant_group <out_array_name> <dev...>
#   sets the named array to the largest same-vendor-prefix subset of the inputs
#   (prefix = name minus trailing digits: ionic_, mlx5_, bnxt_re_bond).
dominant_group() {
    local -n _out="$1"; shift
    local -A _pref=(); local d p best="" bc=0
    for d in "$@"; do p=$(echo "$d" | sed 's/[0-9]*$//'); _pref["$p"]+="$d "; done
    for p in "${!_pref[@]}"; do
        local g=(); read -ra g <<< "${_pref[$p]}"
        (( ${#g[@]} > bc )) && { bc=${#g[@]}; best="$p"; }
    done
    read -ra _out <<< "${_pref[$best]}"
}

# ======================== check functions =======================

# check_kernel_p2p_dmabuf
#   cco windows (every dispatch_combine_v2 EpDispatchCombineOp registers one) are
#   shared between ranks as dma-bufs. Without CONFIG_PCI_P2PDMA a peer import is
#   pinned in system memory instead of mapped peer-to-peer, and KFD may keep every
#   rank's queues evicted. p2pdma.c is built only with that option,
#   so its symbol in /proc/kallsyms tells, with or without a readable kernel config
#   (a container has none). dma_buf_attach is always built: finding it shows the
#   names are listed at all. WARN, not FAIL: the kernel is a proxy for the amdgpu driver.
check_kernel_p2p_dmabuf() {
    step "check kernel PCI P2PDMA support (cco / EPv2)"
    if ! grep -q ' dma_buf_attach$' /proc/kallsyms 2>/dev/null; then
        log_skip "/proc/kallsyms not readable — cannot check CONFIG_PCI_P2PDMA"
    elif grep -q ' pci_p2pdma_distance_many$' /proc/kallsyms; then
        log_ok "CONFIG_PCI_P2PDMA=y"
    else
        log_warn "CONFIG_PCI_P2PDMA is not set — cco register_window (and so EPv2) may leave KFD queues evicted; rebuild the kernel with it"
    fi
}

# Rail-aligned inter-node pairs (local dev, remote dev) the host-memory mesh in
# check_inter_node_bw proved reachable. Reused by check_atomic, so the atomic
# step runs over the same rails without probing the mesh again.
INTER_RAIL_L=()
INTER_RAIL_R=()

# Hypervisor this host runs under ("kvm", ...), empty on bare metal. Set by
# detect_virt.
HOST_VIRT=""

# detect_virt
#   systemd-detect-virt answers directly ("kvm" under Cloud Hypervisor and
#   QEMU/KVM alike); --vm keeps a container on bare metal from reading as
#   virtualized. Without systemd, the CPUID hypervisor bit still says "a VM",
#   just not which one.
detect_virt() {
    HOST_VIRT=""
    local v=""
    if command -v systemd-detect-virt >/dev/null 2>&1; then
        v=$(systemd-detect-virt --vm 2>/dev/null) || v=""
        [[ "$v" == "none" ]] && v=""
    fi
    if [[ -z "$v" ]] && grep -qw hypervisor /proc/cpuinfo 2>/dev/null; then
        v="vm"
    fi
    HOST_VIRT="$v"
}

# check_ainic_sysfs_versions <ibgda_check:true|false>
#   AINIC firmware and driver from sysfs, for hosts where nicctl cannot report
#   them: nicctl needs root, and inside a VM it finds no card at all (it manages
#   the physical NIC; a guest only has the SR-IOV VF). Both files are readable
#   unprivileged.
#   ibgda_check=true applies the IBGDA minimum as well -- check_versions did not
#   run, so nothing else has. On a virtualized host it also applies the guest
#   minimum, which check_versions knows nothing about.
#   Warns, does not fail: firmware below the guest minimum still does RDMA
#   writes, and MORI-EP runs with MORI_EP_DISABLE_RDMA_ATOMICS=1. The atomic step
#   reports whether atomics actually work.
check_ainic_sysfs_versions() {
    local ibgda_check="$1" title="check AINIC firmware and driver version (sysfs)"
    [[ -n "$HOST_VIRT" ]] && title+=", $HOST_VIRT guest"
    step "$title"

    local d fw; local -a fws=()
    for d in /sys/class/infiniband/*; do
        [[ "$(ib_pci_vendor "$d")" == "0x1dd8" ]] || continue
        fw=$(cat "$d/fw_ver" 2>/dev/null)
        [[ -n "$fw" ]] && fws+=("$fw")
    done
    if (( ${#fws[@]} == 0 )); then
        log_warn "cannot read AINIC firmware from /sys/class/infiniband/*/fw_ver"
    else
        report_uniform "AINIC firmware" "${fws[@]}"
        local v
        while read -r v; do
            [[ "$ibgda_check" == "true" ]] && check_ainic_version_recommendation "$v"
            [[ -n "$HOST_VIRT" ]] || continue
            if [[ ! "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+ ]]; then
                log_warn "cannot parse AINIC firmware version '$v' against the $HOST_VIRT guest minimum"
            elif version_ge "$v" "$AINIC_KVM_MIN_VER"; then
                log_ok "AINIC firmware $v meets the $HOST_VIRT guest minimum (>= $AINIC_KVM_MIN_VER)"
            else
                log_warn "AINIC firmware $v is below the $HOST_VIRT guest minimum (>= $AINIC_KVM_MIN_VER)"
                log_warn "  RDMA atomics into GPU (dma-buf) memory fail on this firmware in a VM, while"
                log_warn "  RDMA writes work -- so the bandwidth meshes pass and MORI-EP's atomic"
                log_warn "  signalling hangs. Upgrade the host firmware, or run MORI-EP (InterNodeV1/V1LL, v2/v2_ll)"
                log_warn "  with MORI_EP_DISABLE_RDMA_ATOMICS=1. The atomic step below tests it directly."
            fi
        done < <(printf '%s\n' "${fws[@]}" | sort -u)
    fi

    # Loaded vs on-disk, which nicctl's "ionic driver" line never compared: a
    # driver installed but not in the initramfs keeps the old one running.
    [[ "$ibgda_check" == "true" ]] && report_driver_version ionic
    return 0
}

check_versions() {
    step "check ainic firmware and driver version"

    local fw_output sw_output
    fw_output=$("${NICCTL[@]}" show version firmware)
    sw_output=$("${NICCTL[@]}" show version host-software)

    local fw_versions fw_count
    fw_versions=$(echo "$fw_output" | grep -i "firmware" | awk '{print $NF}' | sort -u)
    fw_count=$(echo "$fw_versions" | wc -l)
    if [[ $fw_count -ne 1 ]]; then
        log_warn "firmware versions not consistent across NICs:"
        echo "$fw_versions"
        local v
        while read -r v; do check_ainic_version_recommendation "$v"; done <<< "$fw_versions"
    else
        log_ok "firmware         : $fw_versions"
        check_ainic_version_recommendation "$fw_versions"
    fi

    local nicctl_ver
    nicctl_ver=$(echo "$sw_output" | grep "nicctl" | awk '{print $NF}')
    [[ -n "$nicctl_ver" ]] && log_ok "nicctl           : $nicctl_ver" \
                           || log_fail "cannot determine nicctl version"

    local ionic_ver
    ionic_ver=$(echo "$sw_output" | grep "ionic driver" | awk '{print $NF}')
    [[ -n "$ionic_ver" ]] && log_ok "ionic driver     : $ionic_ver" \
                           || log_fail "cannot determine ionic driver version"
}

check_qos() {
    step "check QoS and derive SL/TC"

    local qos_output
    qos_output=$("${NICCTL[@]}" show qos)

    # classification type
    local class_type
    class_type=$(echo "$qos_output" | grep "Classification type" | head -1 | awk '{print $NF}')
    [[ "$class_type" == "DSCP" ]] || die "classification type is '$class_type', expected 'DSCP'"
    log_ok "classification type : DSCP"

    # no-drop priorities (may be a comma-separated list, e.g. "0,3")
    local nd_prio_raw
    nd_prio_raw=$(echo "$qos_output" | grep "PFC no-drop priorities" | head -1 | awk '{print $NF}')
    [[ -n "$nd_prio_raw" ]] || die "cannot find PFC no-drop priority"
    local nd_prios=()
    IFS=',' read -ra nd_prios <<< "$nd_prio_raw"
    log_ok "no-drop priorities : ${nd_prios[*]}"

    # PFC bitmap must cover every no-drop priority
    local pfc_bitmap
    pfc_bitmap=$(echo "$qos_output" | grep "PFC priority bitmap" | head -1 | awk '{print $NF}')
    [[ -n "$pfc_bitmap" && "$pfc_bitmap" != "0x0" ]] || die "PFC is not enabled (bitmap=$pfc_bitmap)"
    local p
    for p in "${nd_prios[@]}"; do
        (( pfc_bitmap & (1 << p) )) || die "PFC bitmap $pfc_bitmap does not cover priority $p"
    done
    log_ok "PFC enabled for priorities ${nd_prios[*]} (bitmap=$pfc_bitmap)"

    # For each no-drop priority, look up scheduling info and the DSCP list,
    # then pick the priority with the largest bandwidth share as our RDMA SL.
    local best_prio="" best_bw=-1 best_dscp=""
    for p in "${nd_prios[@]}"; do
        # Scheduling table rows look like:  "    3         DWRR        90        N/A"
        local sched_line sched_type sched_bw
        sched_line=$(echo "$qos_output" \
            | grep -E "^[[:space:]]+${p}[[:space:]]+(DWRR|SP|STRICT)[[:space:]]+" \
            | head -1)
        if [[ -z "$sched_line" ]]; then
            log_warn "cannot find scheduling info for priority $p"
            continue
        fi
        sched_type=$(echo "$sched_line" | awk '{print $2}')
        sched_bw=$(echo "$sched_line"   | awk '{print $3}')
        log_ok "scheduling for priority $p : $sched_type bw=${sched_bw}%"

        # DSCP list lines look like:  "    DSCP                      : 24, 46 ==> priority : 0"
        # (skip the "DSCP bitmap ..." variant)
        local dscp_line dscp_list first_dscp
        dscp_line=$(echo "$qos_output" \
            | grep -E "^[[:space:]]+DSCP[[:space:]]+:" \
            | grep -E "==>[[:space:]]+priority[[:space:]]+:[[:space:]]+${p}[[:space:]]*$" \
            | head -1)
        if [[ -z "$dscp_line" ]]; then
            log_warn "cannot find DSCP list for priority $p"
            continue
        fi
        # extract the chunk between "DSCP : " and " ==>"
        dscp_list=$(echo "$dscp_line" | sed -E 's/.*DSCP[[:space:]]+:[[:space:]]*//; s/[[:space:]]*==>.*//')

        # Pick a DSCP for this priority. Preference order:
        #   1) DSCP 26 (RoCEv2 convention; also what env_setup.sh explicitly maps)
        #   2) first concrete (non-range) token
        #   3) first range's lower bound
        local picked="" tok lo hi _toks=()
        IFS=',' read -ra _toks <<< "$dscp_list"
        for tok in "${_toks[@]}"; do
            tok=$(echo "$tok" | tr -d ' ')
            if [[ "$tok" == *-* ]]; then
                lo=${tok%-*}; hi=${tok#*-}
                if (( 26 >= lo && 26 <= hi )); then picked=26; break; fi
            elif [[ "$tok" == "26" ]]; then
                picked=26; break
            fi
        done
        if [[ -z "$picked" ]]; then
            for tok in "${_toks[@]}"; do
                tok=$(echo "$tok" | tr -d ' ')
                if [[ "$tok" != *-* && -n "$tok" ]]; then picked="$tok"; break; fi
            done
        fi
        if [[ -z "$picked" ]]; then
            tok=$(echo "$dscp_list" | awk -F',' '{print $1}' | tr -d ' ')
            picked=${tok%-*}
        fi
        first_dscp="$picked"
        if [[ -z "$first_dscp" ]]; then
            log_warn "cannot parse DSCP list '$dscp_list' for priority $p"
            continue
        fi
        log_ok "priority $p : DSCPs=[$dscp_list] -> picking DSCP $first_dscp"

        if (( sched_bw > best_bw )); then
            best_bw="$sched_bw"
            best_prio="$p"
            best_dscp="$first_dscp"
        fi
    done

    [[ -n "$best_prio" ]] || die "could not derive SL/TC from QoS info"

    # TC = DSCP << 2 (DSCP occupies the upper 6 bits of the 8-bit TC/TOS field)
    MORI_RDMA_SL="$best_prio"
    MORI_RDMA_TC=$(( best_dscp * 4 ))
    log_ok "selected SL=$MORI_RDMA_SL  TC=$MORI_RDMA_TC  (priority $best_prio, DSCP $best_dscp, bw=${best_bw}%)"
}

# A NIC whose driver gave up on it still has an ACTIVE port, its GID and its place in
# ibv_devices; only using it shows (known-issues skill, Issue 11). Before the DCQCN step, which
# reads such a NIC as "Disabled" and stops there.
check_nic_register() {
    step "check that every NIC registers memory"

    local out status text note
    out=$(python3 "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/mori_probe.py" --json --only rdma.register |
        python3 -c 'import json, sys
c = json.load(sys.stdin)["checks"][0]
print(c["status"], c["summary"], c.get("next", {}).get("note", ""), sep="\n")' 2>/dev/null)
    { read -r status; read -r text; read -r note; } <<< "$out"
    case "$status" in
        pass) log_ok "$text" ;;
        fail) log_fail "$text"; echo "       $note" ;;
        *)    log_skip "${text:-mori_probe.py gave no result}" ;;
    esac
}

check_dcqcn() {
    step "check DCQCN"

    local dcqcn_output
    dcqcn_output=$("${NICCTL[@]}" show dcqcn)

    local total
    total=$(echo "$dcqcn_output" | grep -c "ROCE device")
    [[ $total -gt 0 ]] || die "no ROCE devices found in dcqcn output"

    local disabled
    disabled=$(echo "$dcqcn_output" | grep "Status" | grep -v "Enabled" || true)
    [[ -z "$disabled" ]] || { log_fail "some ROCE devices have DCQCN disabled:"; echo "$disabled"; exit 1; }
    log_ok "DCQCN enabled on all $total ROCE devices"

    local cnp_values cnp_count
    cnp_values=$(echo "$dcqcn_output" | grep "DSCP value used for CNP" | awk '{print $NF}' | sort -u)
    cnp_count=$(echo "$cnp_values" | wc -l)
    [[ $cnp_count -eq 1 ]] || die "CNP DSCP not consistent across NICs: $cnp_values"
    log_ok "CNP DSCP = $cnp_values (consistent across all NICs)"
}

check_intra_node_bw() {
    step "intra-node bandwidth check (full mesh)"

    # want_gpu=false: this mesh is a fabric reachability probe between local NICs
    # (hairpinning through the ToR). MORI moves data intra-node over XGMI, not
    # RDMA, so a HIP init per pair here would buy nothing.
    mesh_prepare ib_write_bw "" false || return 0

    local all_devs=()
    mapfile -t all_devs < <(query_rdma_devices)
    [[ ${#all_devs[@]} -gt 0 ]] || { log_fail "no local RDMA devices found (check ibv_devices)"; return 1; }
    log_ok "local RDMA devices (${#all_devs[@]}): ${all_devs[*]}"

    # Group by name prefix, like the remote side below.
    # Exported via LOCAL_DEVS for inter-node tests.
    dominant_group LOCAL_DEVS "${all_devs[@]}"
    # Drop ports that cannot carry traffic before the mesh sees them. LOCAL_DEVS
    # is global and reused by steps 5 and 6, so filtering once here covers all
    # three mesh steps.
    filter_fabric_devs LOCAL_DEVS "" "${LOCAL_DEVS[@]}"
    if (( ${#all_devs[@]} != ${#LOCAL_DEVS[@]} )); then
        log_warn "mixed NIC vendors detected; using ${#LOCAL_DEVS[@]} devices for tests: ${LOCAL_DEVS[*]}"
    fi
    [[ ${#LOCAL_DEVS[@]} -ge 2 ]] || { log_skip "only 1 device in dominant group, skipping"; return 0; }

    local n=${#LOCAL_DEVS[@]}
    # RDMA writes per pair scales with the test size (number of devices squared).
    local iters=$(( n * n ))
    # Intra-node pairs are all local (no ssh), so they aren't bound by sshd
    # MaxSessions -- but they are bound by the host. This used to run at
    # MESH_PARALLEL * 4 on the theory that reachability survives contention the
    # way 69a3027b argued for the rail pass. It does not: 32 concurrent
    # ib_write_bw server+client pairs on one host push server bind past
    # MESH_SRV_WAIT_LOCAL, the client times out, and the cell is recorded
    # unreachable. Measured on cv350 gfx950 -- 7/56 "reachable" at x4, every one
    # of the 49 failures a false negative (the same pairs run serially at
    # ~312 Gbps, and all 56 IP paths ping clean). MESH_RETRIES=2 did not absorb
    # it. Contention degrades the rail pass into bad numbers; here it degrades
    # into wrong answers, which is worse.
    log_ok "full mesh over $n devices ($((n*(n-1))) ordered pairs, ${iters} writes/pair, parallel=$MESH_PARALLEL)"

    local -A GID=(); build_gid_map GID "" "${LOCAL_DEVS[@]}"
    local -A CELL=()
    mesh_execute CELL ib_write_bw localhost true "$iters" GID GID LOCAL_DEVS LOCAL_DEVS
    mesh_report CELL LOCAL_DEVS LOCAL_DEVS "intra-node BW" "Gbps" int
}

check_inter_node_bw() {
    step "inter-node bandwidth check (full mesh)"

    if [[ -z "$PEER_IP" ]]; then
        log_skip "no peer IP provided (usage: $0 <peer_ip>)"; return 0
    fi
    ping -c 2 -W 2 "$PEER_IP" > /dev/null 2>&1 || die "cannot ping $PEER_IP, skip inter-node bandwidth test"
    log_ok "ping $PEER_IP reachable"
    ssh_warm "$PEER_IP"
    # After ssh_warm: resolving the binary and the GPU map on the peer both need ssh.
    mesh_prepare ib_write_bw "$PEER_IP" || return 0

    local all_remote=()
    mapfile -t all_remote < <(query_rdma_devices "$PEER_IP")
    [[ ${#all_remote[@]} -gt 0 ]] || { log_fail "no RDMA devices on $PEER_IP (check ibv_devices / ssh)"; return 1; }
    local REMOTE_DEVS=(); dominant_group REMOTE_DEVS "${all_remote[@]}"
    # A down port on the peer costs a whole column of ✗, exactly as a local one
    # costs a row. Filter both ends.
    filter_fabric_devs REMOTE_DEVS "$PEER_IP" "${REMOTE_DEVS[@]}"
    [[ ${#REMOTE_DEVS[@]} -gt 0 ]] || { log_fail "no usable RDMA devices on $PEER_IP after filtering"; return 1; }
    [[ ${#LOCAL_DEVS[@]} -gt 0 ]] || { log_fail "no local RDMA devices available"; return 1; }
    log_ok "local ${#LOCAL_DEVS[@]} x remote ${#REMOTE_DEVS[@]} mesh (parallel=$MESH_PARALLEL): ${REMOTE_DEVS[*]}"

    local -A LGID=(); build_gid_map LGID "" "${LOCAL_DEVS[@]}"
    local -A RGID=(); build_gid_map RGID "$PEER_IP" "${REMOTE_DEVS[@]}"
    local -A CELL=()
    # 1000 writes is plenty for a reachability + rough-BW probe; the default (5000)
    # just makes each working pair ~5x slower. no self-skip (distinct hosts).
    mesh_execute CELL ib_write_bw "$PEER_IP" false 1000 LGID RGID LOCAL_DEVS REMOTE_DEVS
    mesh_report CELL LOCAL_DEVS REMOTE_DEVS "inter-node BW" "Gbps" int
    assess_fabric_topology CELL "${#LOCAL_DEVS[@]}" "${#REMOTE_DEVS[@]}"
    rail_pairs CELL LOCAL_DEVS REMOTE_DEVS INTER_RAIL_L INTER_RAIL_R

    # The mesh above ran on host memory. MORI transfers VRAM-to-VRAM, so repeat
    # it on GPU memory: a pair that passed on host memory and fails here is a
    # GPUDirect fault, not a fabric one.
    gpu_mesh_check ib_write_bw "$PEER_IP" LOCAL_DEVS REMOTE_DEVS LGID RGID CELL \
                   "inter-node BW" "Gbps" int
}

# check_atomic
#   ib_atomic_bw per rail with the responder's buffer in GPU memory, registered
#   the way MORI registers it (ibv_reg_mr or dma-buf, probed per rail in MORI's
#   order) -- the path MORI's atomic signalling (IBGDA, MORI-EP) takes. The
#   write meshes cannot stand in for it: on an AINIC KVM guest below
#   AINIC_KVM_MIN_VER every rail passes ib_write_bw on GPU memory and fails
#   every atomic into its dma-buf memory.
#
#   With a peer, the rails are the rail-aligned pairs the inter-node BW step
#   proved on host memory, with the server on the peer. Without one, each local
#   NIC loops back to itself, which exercises the same responder path.
#
#   Only the server side uses GPU memory. The atomic executes at the responder,
#   so that is where the GPU buffer belongs; keeping the client on host memory
#   stops a client-side registration problem from being blamed on atomics. A
#   host-memory pass runs first, so a GPU-only failure points at the GPU
#   target rather than atomics as a whole. Each pass repeats ATOMIC_RUNS times:
#   the AINIC failure is QP-slot dependent and a single run can miss it.
check_atomic() {
    step "RDMA atomic check (ib_atomic_bw, responder on GPU memory)"

    local shost srv_host="" where noun
    local -a AR=() AC=()
    if [[ -n "$PEER_IP" ]]; then
        if (( ${#INTER_RAIL_L[@]} == 0 )); then
            log_skip "no rail-aligned inter-node pair reachable on host memory, nothing to test"; return 0
        fi
        AR=("${INTER_RAIL_L[@]}"); AC=("${INTER_RAIL_R[@]}")
        shost="$PEER_IP"; srv_host="$PEER_IP"; where="inter-node atomics"; noun="rail"
    else
        # The intra-node step fills LOCAL_DEVS, unless it bailed out first.
        if (( ${#LOCAL_DEVS[@]} == 0 )); then
            local all_devs=(); mapfile -t all_devs < <(query_rdma_devices)
            (( ${#all_devs[@]} > 0 )) || { log_fail "no local RDMA devices found (check ibv_devices)"; return 0; }
            dominant_group LOCAL_DEVS "${all_devs[@]}"
            filter_fabric_devs LOCAL_DEVS "" "${LOCAL_DEVS[@]}"
        fi
        (( ${#LOCAL_DEVS[@]} > 0 )) || { log_fail "no usable local RDMA devices"; return 0; }
        AR=("${LOCAL_DEVS[@]}"); AC=("${LOCAL_DEVS[@]}")
        shost=localhost; where="loopback atomics"; noun="NIC"
    fi
    local n=${#AR[@]}

    # A non-number would abort the arithmetic under `set -u`; 0 would run
    # nothing and then report every rail as failed.
    if [[ ! "$ATOMIC_RUNS" =~ ^[1-9][0-9]*$ ]]; then
        log_warn "MORI_CHECK_ATOMIC_RUNS='$ATOMIC_RUNS' is not a positive integer, using 3"
        ATOMIC_RUNS=3
    fi

    MESH_CLI_BIN=$(resolve_perftest ib_atomic_bw)
    if [[ -z "$MESH_CLI_BIN" ]]; then
        log_warn "ib_atomic_bw not found (searched $MORI_PERFTEST_PREFIX/bin and \$PATH), skipping"
        perftest_hint; return 0
    fi
    MESH_SRV_BIN="$MESH_CLI_BIN"
    if [[ -n "$srv_host" ]]; then
        MESH_SRV_BIN=$(resolve_perftest ib_atomic_bw "$srv_host")
        if [[ -z "$MESH_SRV_BIN" ]]; then
            log_warn "ib_atomic_bw not found on $srv_host (searched $MORI_PERFTEST_PREFIX/bin and \$PATH), skipping"
            perftest_hint; return 0
        fi
    fi

    local -A AGL=() AGR=()
    build_gid_map AGL "" "${AR[@]}"
    build_gid_map AGR "$srv_host" "${AC[@]}"

    # One rail at a time, like the serial BW pass: these are per-rail verdicts.
    # Every run gets its own port block (mesh_execute derives ports from
    # IB_PORT): a hung atomic leaves its server running until its own timeout,
    # and on a peer killing the local ssh does not stop it, so reusing the port
    # in the next run would connect to that stale server.
    local probe_parallel=$MESH_PARALLEL MESH_PARALLEL=1 port0=$(( IB_PORT + 3000 )) pblock=0
    local IB_PORT=$port0
    local i run
    MESH_RGPU=(); MESH_CGPU=(); MESH_GPU_DMABUF=""
    mesh_gpu_off

    # Host memory, every rail, every run. Not a clean control on affected
    # AINIC firmware: there host-memory atomics hang too whenever the QP pair
    # lands on the bad slot, so one passing run proves the rail is reachable,
    # not that its atomics work.
    local -A HPASS=() HVAL=() HGATE=()
    for (( run=0; run<ATOMIC_RUNS; run++ )); do
        IB_PORT=$(( port0 + pblock * 4 * n * n )); pblock=$(( pblock + 1 ))
        local -A HCELL=()
        mesh_execute HCELL ib_atomic_bw "$shost" false "" AGL AGR AR AC true
        for (( i=0; i<n; i++ )); do
            [[ "${HCELL[$i,$i]:-x}" =~ ^[0-9.]+$ ]] || continue
            HPASS[$i]=$(( ${HPASS[$i]:-0} + 1 )); HVAL[$i]="${HCELL[$i,$i]}"; HGATE[$i,$i]=1
        done
    done

    # GPU memory on the server side only, registered the way MORI registers it
    # (gpu_reg_order). On an AINIC guest ibv_reg_mr cannot pin GPU memory, so
    # MORI's atomics land in dma-buf memory there; on bare metal with a
    # peer-memory client they land in ibv_reg_mr memory, and a dma-buf-only pass
    # would fail every rail on a host where dma-buf registration is broken but
    # MORI runs fine.
    local gpu_ok="" wcli="" wsrv="" m dmabuf_missing=""
    local -a gmodes=()
    if [[ "$USE_GPU_MEM" != "true" ]]; then
        log_skip "--no-gpu-mem: GPU-memory atomic pass skipped"
    elif ! perftest_has_rocm "$MESH_SRV_BIN" "$srv_host"; then
        log_warn "ib_atomic_bw on ${srv_host:-this host} lacks ROCm support -- GPU-memory atomic pass skipped"
        perftest_hint
    else
        # Same KFD-vs-HIP ordinal reasoning as mesh_prepare; only matters when
        # the server (and so the GPU) is on this host.
        if [[ -z "$srv_host" && -n "${HIP_VISIBLE_DEVICES:-}${ROCR_VISIBLE_DEVICES:-}${CUDA_VISIBLE_DEVICES:-}" ]]; then
            log_warn "clearing HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES for the GPU-memory pass (KFD ordinals must match HIP's)"
            unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
        fi
        # The registration probe below is a write, so it needs ib_write_bw too.
        wcli=$(resolve_perftest ib_write_bw); wsrv="$wcli"
        [[ -n "$srv_host" && -n "$wcli" ]] && wsrv=$(resolve_perftest ib_write_bw "$srv_host")
        if [[ -n "$wsrv" ]] && perftest_has_rocm "$wsrv" "$srv_host"; then
            for m in $(gpu_reg_order); do
                if [[ "$m" == "peer_mem" ]]; then
                    gmodes+=("$m")
                elif perftest_has_rocm_dmabuf "$MESH_SRV_BIN" "$srv_host" && \
                     perftest_has_rocm_dmabuf "$wsrv" "$srv_host"; then
                    gmodes+=("$m")
                else
                    dmabuf_missing=1
                fi
            done
        fi
        if [[ -z "$wcli" || -z "$wsrv" ]]; then
            log_warn "ib_write_bw not found${srv_host:+ on $srv_host} -- cannot tell how MORI would register GPU memory, GPU-memory atomic pass skipped"
            perftest_hint
        elif (( ${#gmodes[@]} == 0 )); then
            log_warn "ib_write_bw on ${srv_host:-this host} lacks ROCm support -- GPU-memory atomic pass skipped"
            perftest_hint
        elif build_gpu_map MESH_CGPU "$srv_host"; then
            gpu_ok=1
        else
            log_warn "no GPUs found via KFD topology on ${srv_host:-this host} -- GPU-memory atomic pass skipped"
        fi
    fi

    # The registration MORI would end up with on each rail: the first mode, in
    # MORI's order, that an ib_write_bw into that rail's GPU succeeds with. A
    # write rather than an atomic, since an atomic probe would fail on exactly
    # the rails this step exists to catch, and they would be skipped instead of
    # reported. Reachability only, so the rails run side by side, as in
    # gpu_mesh_check's Phase A. Only rails host memory reached at least once: a
    # rail with no path at all says nothing about GPU memory.
    local -A GMODE=() SGPU=()
    if [[ -n "$gpu_ok" ]]; then
        for (( i=0; i<n; i++ )); do SGPU[$i]="${MESH_CGPU[${AC[$i]}]:-?}"; done
        local -A PGATE=()
        for (( i=0; i<n; i++ )); do [[ -n "${HGATE[$i,$i]:-}" ]] && PGATE[$i,$i]=1; done
        local abin_cli="$MESH_CLI_BIN" abin_srv="$MESH_SRV_BIN"
        MESH_CLI_BIN="$wcli"; MESH_SRV_BIN="$wsrv"; MESH_PARALLEL=$probe_parallel
        mesh_gpu_on
        for m in "${gmodes[@]}"; do
            (( ${#PGATE[@]} > 0 )) || break
            MESH_GPU_DMABUF=""; [[ "$m" == "dma-buf" ]] && MESH_GPU_DMABUF=1
            IB_PORT=$(( port0 + pblock * 4 * n * n )); pblock=$(( pblock + 1 ))
            local -A PCELL=()
            mesh_execute PCELL ib_write_bw "$shost" false 5 AGL AGR AR AC true PGATE
            for (( i=0; i<n; i++ )); do
                [[ -n "${PGATE[$i,$i]:-}" && "${PCELL[$i,$i]:-x}" =~ ^[0-9.]+$ ]] || continue
                GMODE[$i]="$m"; unset "PGATE[$i,$i]"
            done
        done
        mesh_gpu_off
        MESH_CLI_BIN="$abin_cli"; MESH_SRV_BIN="$abin_srv"; MESH_PARALLEL=1
        MESH_GPU_DMABUF=""
    fi

    # GPU memory: each rail in the mode the probe found, one mesh_execute per
    # mode since that is a per-call setting. A rail leaves the gate at its first
    # failure -- one failed atomic is the verdict, and every further run on it
    # would only burn a timeout.
    local -A GPASS=() GVAL=() GFAILRUN=()
    if [[ -n "$gpu_ok" ]]; then
        local -A GGATE=()
        for (( i=0; i<n; i++ )); do [[ -n "${GMODE[$i]:-}" ]] && GGATE[$i,$i]=1; done
        # The full GPU budget even though the client is on host memory: perftest
        # accepts the connection before it allocates and registers its buffer,
        # so the server's HIP init and registration run inside the client's
        # timeout. A rail leaves the gate at its first failure, so a broken host
        # pays this timeout once per rail, not once per run.
        mesh_gpu_on
        for (( run=0; run<ATOMIC_RUNS; run++ )); do
            (( ${#GGATE[@]} > 0 )) || break
            for m in "${gmodes[@]}"; do
                local -A MGATE=()
                for (( i=0; i<n; i++ )); do
                    [[ -n "${GGATE[$i,$i]:-}" && "${GMODE[$i]:-}" == "$m" ]] && MGATE[$i,$i]=1
                done
                (( ${#MGATE[@]} > 0 )) || continue
                MESH_GPU_DMABUF=""; [[ "$m" == "dma-buf" ]] && MESH_GPU_DMABUF=1
                IB_PORT=$(( port0 + pblock * 4 * n * n )); pblock=$(( pblock + 1 ))
                local -A GCELL=()
                mesh_execute GCELL ib_atomic_bw "$shost" false "" AGL AGR AR AC true MGATE
                for (( i=0; i<n; i++ )); do
                    [[ -n "${MGATE[$i,$i]:-}" ]] || continue
                    if [[ "${GCELL[$i,$i]:-x}" =~ ^[0-9.]+$ ]]; then
                        GPASS[$i]=$(( ${GPASS[$i]:-0} + 1 )); GVAL[$i]="${GCELL[$i,$i]}"
                    else
                        GFAILRUN[$i]=$(( run + 1 )); unset "GGATE[$i,$i]"
                    fi
                done
            done
        done
        mesh_gpu_off
        MESH_GPU_DMABUF=""; MESH_CGPU=()
    fi

    # No bandwidth threshold: 8-byte atomics measure op latency, not the fabric,
    # and loopback numbers are not comparable to inter-node ones. Pass/fail only.
    local hdead=0 hflaky=0 gfail=0 gpass=0 gskip=0 hp line v
    for (( i=0; i<n; i++ )); do
        hp=${HPASS[$i]:-0}
        result "atomic host" "${AR[$i]}" "${AC[$i]}" "$hp/$ATOMIC_RUNS"
        if [[ -n "$gpu_ok" ]] && (( hp > 0 )); then
            v=ok; [[ -n "${GMODE[$i]:-}" ]] || v=skip; [[ -z "${GFAILRUN[$i]:-}" ]] || v=fail
            result "atomic gpu" "${AR[$i]}" "${AC[$i]}" "$v"
        fi
        line=$(printf "  %-12s <-> %-12s :" "${AR[$i]}" "${AC[$i]}")
        if (( hp == 0 )); then
            hdead=$(( hdead + 1 ))
            echo "$line host memory FAILED (0/$ATOMIC_RUNS runs)"; continue
        elif (( hp < ATOMIC_RUNS )); then
            hflaky=$(( hflaky + 1 ))
            line+=" host FAILED $(( ATOMIC_RUNS - hp ))/$ATOMIC_RUNS runs"
        else
            line+=" host ${HVAL[$i]} Gbps"
        fi
        if [[ -z "$gpu_ok" ]]; then
            :
        elif [[ -z "${GMODE[$i]:-}" ]]; then
            gskip=$(( gskip + 1 ))
            line+=" | gpu ${SGPU[$i]} not registrable via $(IFS=/; echo "${gmodes[*]}"), skipped"
        elif [[ -n "${GFAILRUN[$i]:-}" ]]; then
            gfail=$(( gfail + 1 ))
            line+=" | gpu ${SGPU[$i]} ${GMODE[$i]} FAILED on run ${GFAILRUN[$i]}/$ATOMIC_RUNS"
        else
            gpass=$(( gpass + 1 ))
            line+=" | gpu ${SGPU[$i]} ${GMODE[$i]} ${GVAL[$i]} Gbps"
        fi
        echo "$line"
    done

    (( hdead )) && log_fail "$where: $hdead/$n $noun(s) failed every ib_atomic_bw run on host memory"
    # A rail that fails some runs is as broken as one that fails all of them:
    # MORI-EP hangs on the first atomic that does not complete.
    (( hflaky )) && log_fail "$where: $hflaky/$n $noun(s) failed some host-memory runs -- RDMA atomics are unreliable there"
    if [[ -n "$gpu_ok" ]]; then
        # Not an atomics verdict: MORI cannot register GPU memory there either,
        # which is a GPUDirect problem, not an atomics one.
        if (( gskip )); then
            log_warn "$where: $gskip/$(( n - hdead )) $noun(s) could not register GPU memory via $(IFS=/; echo "${gmodes[*]}") -- GPU-memory atomic pass skipped there"
            [[ -n "$dmabuf_missing" ]] && \
                log_warn "  ib_atomic_bw/ib_write_bw lack --use_rocm_dmabuf, so the dma-buf fallback MORI would use was not tried"
        fi
        (( gfail )) && log_fail "$where: $gfail/$(( n - hdead )) $noun(s) failed into GPU memory"
        (( gfail + gskip == 0 && hdead + hflaky == 0 && gpass > 0 )) && \
            log_ok "$where: all $gpass $noun(s) passed on host and GPU memory ($ATOMIC_RUNS runs each)"
    elif (( hdead + hflaky == 0 )); then
        log_ok "$where: all $n $noun(s) passed on host memory ($ATOMIC_RUNS runs each; GPU-memory pass not run)"
    fi
    if (( hdead + hflaky + gfail > 0 )); then
        log_warn "  MORI-EP signals with RDMA atomics by default and hangs on these ${noun}s;"
        log_warn "  MORI_EP_DISABLE_RDMA_ATOMICS=1 switches InterNodeV1/V1LL and v2/v2_ll to write-based signalling."
        if [[ "$_dominant_vendor" == "ionic" && -n "$HOST_VIRT" ]]; then
            log_warn "  On an AINIC $HOST_VIRT guest this is the firmware: it needs >= $AINIC_KVM_MIN_VER."
        fi
    fi
    return 0
}

# =================== bnxt_re (Broadcom) checks =================
# All three functions below skip gracefully on non-bnxt hosts.
# They share the BNXT_DEVS / BNXT_ETH_DEVS arrays populated by
# check_bnxt_versions(); call that one first.

BNXT_DEVS=()        # bnxt_re IB device names      (e.g. bnxt_re_bond0)
BNXT_ETH_DEVS=()    # corresponding net devices    (e.g. enp30s0f0np0)
BNXT_NICCLI_IDX=1   # niccli index for first bond  (resolved in check_bnxt_versions)

# Populate BNXT_DEVS and BNXT_ETH_DEVS, check fw/driver/lib versions.
check_bnxt_versions() {
    step "check bnxt_re firmware and driver version (Broadcom NICs)"

    local ib_root="/sys/class/infiniband"
    if [[ ! -d "$ib_root" ]]; then
        log_skip "RDMA stack not loaded ($ib_root absent)"; return 0
    fi

    mapfile -t BNXT_DEVS < <(
        find "$ib_root" -maxdepth 1 -mindepth 1 -type l -printf '%f\n' \
        | grep '^bnxt_re' | sort -V)

    if [[ ${#BNXT_DEVS[@]} -eq 0 ]]; then
        log_skip "no bnxt_re devices found, skipping Broadcom checks"; return 0
    fi
    log_ok "bnxt_re devices (${#BNXT_DEVS[@]}): ${BNXT_DEVS[*]}"

    # --- kernel modules ---
    local m
    for m in bnxt_re bnxt_en; do
        report_driver_version "$m"
    done

    # --- RoCE userspace library ---
    # Two provider shapes exist and both are valid:
    #   - Broadcom out-of-tree: libbnxt_re-<fw-style ver>.so, usually in
    #     /usr/local/lib; its version is expected to track the kernel driver.
    #   - rdma-core in-tree   : libbnxt_re-rdmav<abi>.so in a libibverbs
    #     provider dir; versioned by rdma-core ABI, not by firmware.
    # Searching only /usr/local/lib for only the first shape reported a
    # perfectly functional in-tree provider as missing.
    local lib_dirs=() d
    for d in /usr/local/lib /usr/lib64/libibverbs \
             /usr/lib/x86_64-linux-gnu/libibverbs /usr/lib/libibverbs; do
        [[ -d "$d" ]] && lib_dirs+=("$d")
    done
    # Containers commonly stage the host provider somewhere non-standard and
    # point at it with LD_LIBRARY_PATH; honour that rather than hardcoding paths.
    local _ldp=()
    IFS=: read -ra _ldp <<< "${LD_LIBRARY_PATH:-}"
    for d in "${_ldp[@]}"; do
        [[ -n "$d" && -d "$d" ]] && lib_dirs+=("$d")
        [[ -n "$d" && -d "$d/libibverbs" ]] && lib_dirs+=("$d/libibverbs")
    done

    if [[ ${#lib_dirs[@]} -eq 0 ]]; then
        log_warn "no library directory to search for a libbnxt_re provider"
    else
        local oot_ver intree
        oot_ver=$(find "${lib_dirs[@]}" -maxdepth 2 -name 'libbnxt_re-[0-9]*.so' 2>/dev/null \
            | sed -n 's|.*libbnxt_re-\([0-9][0-9.]*\)\.so$|\1|p' | sort -V | tail -1)
        intree=$(find "${lib_dirs[@]}" -maxdepth 2 -name 'libbnxt_re-rdmav*.so' 2>/dev/null \
            | sort -u | head -1)
        if [[ -n "$oot_ver" ]]; then
            log_ok "libbnxt_re userspace : $oot_ver (Broadcom out-of-tree)"
        elif [[ -n "$intree" ]]; then
            local core_ver
            core_ver=$(rpm -q --qf '%{VERSION}-%{RELEASE}' rdma-core 2>/dev/null \
                    || dpkg-query -W -f='${Version}' rdma-core 2>/dev/null || true)
            log_ok "libbnxt_re userspace : $(basename "$intree") (rdma-core in-tree${core_ver:+ $core_ver})"
        else
            log_warn "no libbnxt_re provider found (searched: ${lib_dirs[*]})"
        fi
    fi

    # --- firmware version via niccli -i <idx> show per NIC ---
    # Use the running "Firmware Version" / "RoCE Firmware Version" reported by
    # `niccli -i <idx> show` (the actual FW the NIC is running, e.g. 236.1.173.0),
    # NOT the "Active Package Version" from `show -p` (the NVM bundle version,
    # e.g. 36.11.73.00) which is a different identifier and confusing for RoCE.
    if ! command -v niccli >/dev/null 2>&1; then
        log_fail "niccli not found — cannot check firmware version"; return 1
    fi

    # One "niccli --list" call, reused below both for the index list and for
    # the PCI->niccli_index map (used to be fetched twice).
    local niccli_list
    niccli_list=$(sudo niccli --list 2>/dev/null || true)

    # Build a PCI->niccli_index map from the "niccli --list" output fetched above:
    #   "  1) BCM57608  <mac>  235.2.40.0  0000:06:00.0  NIC  PCI"
    declare -A _pci2idx=()
    while IFS= read -r line; do
        local _idx _pci
        _idx=$(echo "$line" | awk '/^[[:space:]]*[0-9]+\)/{gsub(/[^0-9]/,"",$1); print $1}')
        _pci=$(echo "$line" | grep -oiE '[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]' | tr '[:upper:]' '[:lower:]')
        [[ -n "$_idx" && -n "$_pci" ]] && _pci2idx["$_pci"]="$_idx"
    done < <(echo "$niccli_list")

    # Poll only the NICs that actually back a bnxt_re device. niccli lists every
    # Broadcom NIC in the box, including ones with no RoCE: those report
    # "RoCE Firmware Version: 0.0.0.0", which is a well-shaped version string, so
    # it slips past the N/A guard from 7a7c8f7e and gets classified as an
    # unverified 0.x branch -- a FAIL, plus a bogus "RoCE firmware inconsistent"
    # warning. Measured on cv350: 12 NICs listed, 8 with bnxt_re; the 4 without
    # (two dual-port cards) all read 0.0.0.0. Restricting the set also drops 12
    # slow per-NIC firmware round trips to 8.
    local nic_indices=() _d _pci
    for _d in "${BNXT_DEVS[@]}"; do
        _pci=$(basename "$(readlink -f "$ib_root/$_d/device")" 2>/dev/null || true)
        [[ -n "${_pci2idx[$_pci]+x}" ]] && nic_indices+=("${_pci2idx[$_pci]}")
    done
    if [[ ${#nic_indices[@]} -eq 0 ]]; then
        # No PCI matched (unexpected niccli --list format): fall back to every
        # listed index rather than checking nothing at all.
        mapfile -t nic_indices < <(awk 'NR>1 && /^[[:space:]]*[0-9]/{gsub(/[^0-9]/,"",$1); print $1}' <<< "$niccli_list")
        (( ${#nic_indices[@]} )) && log_warn "could not map any bnxt_re device to a niccli index; checking all ${#nic_indices[@]} listed NICs"
    fi
    if [[ ${#nic_indices[@]} -eq 0 ]]; then
        log_warn "niccli --list returned no devices; defaulting to index 1"
        nic_indices=(1)
    fi

    # field <output> <label> -> value after the ':' for the line starting with <label>
    _niccli_field() { awk -F: -v k="$2" 'index($0,k)==1 {gsub(/^[ \t]+|[ \t]+$/,"",$2); print $2; exit}' <<<"$1"; }

    # `niccli -i <idx> show` has no "all NICs at once" form (unlike nicctl for
    # ionic), so query every index in parallel instead of one-by-one; each call
    # is a slow round trip to the NIC's firmware. Throttled like the mesh tests.
    local fw_versions=() roce_versions=() failed_idxs=()
    local idx tmpd running=0
    tmpd=$(mktemp -d)
    for idx in "${nic_indices[@]}"; do
        (
            show_out=$(sudo niccli -i "$idx" show 2>/dev/null || true)
            printf '%s\n%s\n' "$(_niccli_field "$show_out" "Firmware Version")" \
                               "$(_niccli_field "$show_out" "RoCE Firmware Version")" > "$tmpd/$idx"
        ) &
        running=$(( running + 1 ))
        if (( running >= MESH_PARALLEL )); then wait -n 2>/dev/null; running=$(( running - 1 )); fi
    done
    wait

    for idx in "${nic_indices[@]}"; do
        local fw_ver roce_ver
        fw_ver=$(sed -n '1p' "$tmpd/$idx" 2>/dev/null)
        roce_ver=$(sed -n '2p' "$tmpd/$idx" 2>/dev/null)
        if [[ -n "$fw_ver" ]]; then
            fw_versions+=("$fw_ver"); roce_versions+=("${roce_ver:-$fw_ver}")
        else
            failed_idxs+=("$idx")
        fi
    done
    rm -rf "$tmpd"

    _report_fw() {  # <label> <versions...>
        local label="$1"; shift
        [[ $# -gt 0 ]] || return 0
        local uniq; uniq=$(printf '%s\n' "$@" | sort -u)
        if [[ $(grep -c . <<<"$uniq") -gt 1 ]]; then
            log_warn "$label inconsistent across NICs:"; printf '         %s\n' $uniq
        else
            log_ok "$label : $uniq (consistent across all ${#nic_indices[@]} NICs)"
        fi
    }
    _report_fw "firmware" "${fw_versions[@]}"
    [[ ${#failed_idxs[@]} -gt 0 ]] && log_warn "could not read firmware from NIC(s): ${failed_idxs[*]}"

    if [[ ${#roce_versions[@]} -gt 0 ]]; then
        local roce_uniq; roce_uniq=$(printf '%s\n' "${roce_versions[@]}" | sort -u)
        if [[ $(grep -c . <<<"$roce_uniq") -gt 1 ]]; then
            log_warn "RoCE firmware inconsistent across NICs:"; printf '         %s\n' $roce_uniq
        fi
        local v
        while read -r v; do check_bnxt_version_recommendation "$v"; done <<< "$roce_uniq"
    fi

    # --- port state, net device, and niccli index mapping via sysfs ---
    # _pci2idx was built above, before the firmware query used it to pick which
    # NICs to poll.
    local first_idx_set=false
    local dev state link eth_dev pci_addr
    local active_count=0 inactive_devs=()
    for dev in "${BNXT_DEVS[@]}"; do
        state=$(awk -F': *' '{print $2}' "$ib_root/$dev/ports/1/state" 2>/dev/null || true)
        link=$(cat "$ib_root/$dev/ports/1/link_layer" 2>/dev/null || true)
        pci_addr=$(basename "$(readlink -f "$ib_root/$dev/device")" 2>/dev/null || true)
        eth_dev=$(basename "$(readlink -f "$ib_root/$dev/device/net/"* 2>/dev/null)" 2>/dev/null || true)

        if [[ -n "${_pci2idx[$pci_addr]+x}" ]]; then
            local dev_idx="${_pci2idx[$pci_addr]}"
            [[ "$first_idx_set" == "false" ]] && { BNXT_NICCLI_IDX="$dev_idx"; first_idx_set=true; }
        fi

        local idx_label=""
        [[ -n "${_pci2idx[$pci_addr]+x}" ]] && idx_label="  niccli_idx=${_pci2idx[$pci_addr]}"

        if [[ "${state:-}" == "ACTIVE" ]]; then
            (( active_count++ ))
            log_ok "$dev : pci=$pci_addr  eth=${eth_dev:-?}  state=$state  link=${link:-?}$idx_label"
        else
            inactive_devs+=("$dev")
            log_warn "$dev : pci=$pci_addr  eth=${eth_dev:-?}  state=${state:-?}  link=${link:-?}$idx_label"
        fi
        [[ -n "$eth_dev" ]] && BNXT_ETH_DEVS+=("$eth_dev")
    done

    local total=${#BNXT_DEVS[@]}
    if [[ ${#inactive_devs[@]} -eq 0 ]]; then
        log_ok "all $total bnxt_re ports ACTIVE"
    else
        log_fail "$active_count/$total ports ACTIVE; not active: ${inactive_devs[*]}"
    fi
}

# Check PFC and DSCP-based QoS for bnxt_re via niccli; derive MORI_RDMA_SL / MORI_RDMA_TC.
check_bnxt_qos() {
    step "check bnxt_re QoS / PFC (Broadcom NICs)"

    if [[ ${#BNXT_DEVS[@]} -eq 0 ]]; then
        log_skip "no bnxt_re devices, run check_bnxt_versions first"; return 0
    fi

    if ! command -v niccli >/dev/null 2>&1; then
        log_warn "niccli not found, cannot check QoS/PFC"; return 0
    fi

    local fail=0

    # Use the first bond as the representative (QoS config is homogeneous across NICs).
    local rep_dev="${BNXT_DEVS[0]}"
    local nic_idx="$BNXT_NICCLI_IDX"

    # --- lossless TC check: ingress CoSQ ---
    # Output format:  TC   State     Mode
    #                  0   Enabled   Lossy
    #                  1   Enabled   Lossless
    local ingress_out lossless_tcs=()
    ingress_out=$(sudo niccli -i "$nic_idx" qos --ingress --cosq --show 2>/dev/null || true)
    if [[ -z "$ingress_out" ]]; then
        log_fail "$rep_dev : niccli qos --ingress --cosq --show returned nothing"; return 1
    fi
    while IFS= read -r line; do
        local tc mode
        tc=$(echo "$line"   | awk '/^[[:space:]]+[0-9]+[[:space:]]+Enabled/{print $1}')
        mode=$(echo "$line" | awk '/^[[:space:]]+[0-9]+[[:space:]]+Enabled/{print $3}')
        [[ -n "$tc" && "${mode,,}" == "lossless" ]] && lossless_tcs+=("$tc")
    done < <(echo "$ingress_out")

    if [[ ${#lossless_tcs[@]} -eq 0 ]]; then
        log_fail "$rep_dev : no lossless TC configured — PFC not active on NIC"; fail=1
    else
        log_ok "$rep_dev : lossless TC(s): ${lossless_tcs[*]}"
    fi

    # --- lossless bandwidth check: ETS TC Bandwidth ---
    local ets_out
    ets_out=$(sudo niccli -i "$nic_idx" qos --ets --show 2>/dev/null || true)
    if [[ -n "$ets_out" && ${#lossless_tcs[@]} -gt 0 ]]; then
        local bw_line
        bw_line=$(echo "$ets_out" | grep -i "TC Bandwidth")
        if [[ -n "$bw_line" ]]; then
            local bw_vals=()
            mapfile -t bw_vals < <(echo "$bw_line" | grep -oE '[0-9]+%' | tr -d '%')

            local total_bw=0 lossless_bw=0
            for tc in "${lossless_tcs[@]}"; do
                local bw="${bw_vals[$tc]:-0}"
                (( lossless_bw += bw ))
            done
            for bw in "${bw_vals[@]}"; do
                (( total_bw += bw ))
            done

            if [[ $total_bw -eq 0 ]]; then
                log_ok "$rep_dev : all TCs strict priority (ETS BW = 0%) — lossless TC has absolute precedence"
            else
                local pct=$(( lossless_bw * 100 / total_bw ))
                if (( pct >= 90 )); then
                    log_ok "$rep_dev : lossless TC bandwidth ${lossless_bw}% / ${total_bw}% total (${pct}% >= 90%)"
                else
                    log_warn "$rep_dev : lossless TC bandwidth ${lossless_bw}% / ${total_bw}% total (${pct}% < 90%)"
                fi
            fi
        fi

        # PFC status from ETS output
        local pfc_line
        pfc_line=$(echo "$ets_out" | grep -i "PFC enabled")
        if [[ "$pfc_line" == *none* ]]; then
            log_warn "$rep_dev : DCBx PFC = none"
        else
            local pfc_prios
            pfc_prios=$(echo "$pfc_line" | grep -oE '[0-9]+' | tr '\n' ' ')
            log_ok "$rep_dev : DCBx PFC enabled on priorities: ${pfc_prios% }"
        fi
    fi

    [[ $fail -eq 0 ]]
}


check_bnxt_dcqcn() {
    step "check bnxt_re DCQCN (Broadcom NICs)"

    if [[ ${#BNXT_DEVS[@]} -eq 0 ]]; then
        log_skip "no bnxt_re devices, run check_bnxt_versions first"; return 0
    fi

    local fail=0

    for dev in "${BNXT_DEVS[@]}"; do
        # Method 1: configfs (CNP_SERVICE_TYPE=0, driver-managed CC)
        # sudo'd like the niccli/nicctl calls above: configfs/debugfs are root-only
        # on most distros, and this script isn't required to run as root itself.
        local cc_path="/sys/kernel/config/bnxt_re/$dev/ports/1/cc"
        if sudo mkdir -p "/sys/kernel/config/bnxt_re/$dev" 2>/dev/null && [[ -d "$cc_path" ]]; then
            local ecn_enable cc_mode
            ecn_enable=$(sudo cat "$cc_path/ecn_enable" 2>/dev/null || true)
            cc_mode=$(sudo cat    "$cc_path/cc_mode"    2>/dev/null || true)
            sudo rmdir -p "/sys/kernel/config/bnxt_re/$dev" 2>/dev/null || true

            if [[ "$ecn_enable" == "0x1" || "$ecn_enable" == "1" ]] && \
               [[ "$cc_mode"    == "0x1" || "$cc_mode" == "1" ]]; then
                log_ok "$dev : DCQCN enabled (ecn_enable=$ecn_enable cc_mode=$cc_mode) [configfs]"
            else
                log_fail "$dev : DCQCN not enabled (ecn_enable=${ecn_enable:-?} cc_mode=${cc_mode:-?}) [configfs]"
                fail=1
            fi
            continue
        fi

        # Method 2: debugfs (CNP_SERVICE_TYPE=1, firmware-managed CC)
        local debug_info="/sys/kernel/debug/bnxt_re/$dev/info" debug_out
        debug_out=$(sudo cat "$debug_info" 2>/dev/null || true)
        if [[ -n "$debug_out" ]]; then
            local prof_type
            prof_type=$(echo "$debug_out" | grep "fw_service_prof_type_sup" | awk '{print $3}')
            if [[ "$prof_type" == "1" ]]; then
                log_ok "$dev : DCQCN managed by firmware (fw_service_prof_type_sup=1) [debugfs]"
            else
                log_warn "$dev : cannot confirm DCQCN via debugfs (fw_service_prof_type_sup=${prof_type:-?})"
            fi
            continue
        fi

        log_warn "$dev : cannot determine DCQCN status (no configfs or debugfs access)"
    done

    [[ $fail -eq 0 ]]
}

# =================== mlx5 (Mellanox/NVIDIA) checks ==================
# QoS/DCQCN only apply to Ethernet/RoCE ports (native IB uses its own CC).
# Call check_mlx5_versions() first; it populates the arrays below.

MLX5_DEVS=()        # all mlx5 IB device names (IB + Ethernet link layer)
MLX5_ROCE_DEVS=()   # subset running as Ethernet (RoCE-capable)
MLX5_ROCE_ETH=()    # corresponding net devices, same order as MLX5_ROCE_DEVS

# dscp2prio + PFC-enabled map from mlnx_qos, filled by check_mlx5_qos() and
# reused by check_mlx5_dcqcn() to resolve a DSCP's priority/PFC state.
declare -A MLX5_QOS_PRIO_DSCP=()   # priority -> comma-list of DSCPs
MLX5_QOS_PFC_ENABLED=()            # index=priority, "1"/"0"

# mlx5_prio_pfc_for_dscp <dscp> -> prints "<priority> <enabled|disabled>".
# Fails if check_mlx5_qos() hasn't populated the maps above.
mlx5_prio_pfc_for_dscp() {
    local dscp="$1" p
    for p in "${!MLX5_QOS_PRIO_DSCP[@]}"; do
        [[ ",${MLX5_QOS_PRIO_DSCP[$p]}," == *",$dscp,"* ]] || continue
        local pfc="disabled"
        [[ "${MLX5_QOS_PFC_ENABLED[$p]:-0}" == "1" ]] && pfc="enabled"
        echo "$p $pfc"
        return 0
    done
    return 1
}

# mlx5_report_dscp_prio <label> <dscp> -> logs the priority/PFC state for a
# DSCP (via mlx5_prio_pfc_for_dscp) and sets MLX5_LAST_PFC to "enabled" /
# "disabled" (empty if unresolvable) for the caller to act on. Must be
# called directly (not via $(...)) so its log_* output isn't captured.
mlx5_report_dscp_prio() {
    local label="$1" dscp="$2" lookup
    MLX5_LAST_PFC=""
    if lookup=$(mlx5_prio_pfc_for_dscp "$dscp"); then
        MLX5_LAST_PFC="${lookup#* }"
        log_ok "$(printf '%-4s' "$label") DSCP=$dscp : priority ${lookup% *}, PFC $MLX5_LAST_PFC"
    else
        log_warn "$(printf '%-4s' "$label") DSCP=$dscp : priority/PFC unknown (check_mlx5_qos didn't run or has no dscp2prio mapping)"
    fi
}

# Populate MLX5_DEVS / MLX5_ROCE_DEVS / MLX5_ROCE_ETH, check fw/driver versions.
check_mlx5_versions() {
    step "check mlx5 firmware and driver version (Mellanox/NVIDIA NICs)"
    log_ok "Mellanox ConnectX (mlx5) — good backward compatibility, no known minimum version for IBGDA"

    local ib_root="/sys/class/infiniband"
    if [[ ! -d "$ib_root" ]]; then
        log_skip "RDMA stack not loaded ($ib_root absent)"; return 0
    fi

    mapfile -t MLX5_DEVS < <(
        find "$ib_root" -maxdepth 1 -mindepth 1 -type l -printf '%f\n' \
        | grep '^mlx5_' | sort -V)

    if [[ ${#MLX5_DEVS[@]} -eq 0 ]]; then
        log_skip "no mlx5 devices found, skipping Mellanox checks"; return 0
    fi
    log_ok "mlx5 devices (${#MLX5_DEVS[@]}): ${MLX5_DEVS[*]}"

    report_driver_version mlx5_core
    # mlx5_ib ships in the same package as mlx5_core, so its version adds
    # nothing over the line above -- only presence matters. Ask module_state
    # rather than lsmod: mlx5_ib is built into the kernel on some distros.
    local mlx5_ib_state; mlx5_ib_state=$(module_state mlx5_ib)
    if [[ "$mlx5_ib_state" == "absent" ]]; then
        log_fail "mlx5_ib : not loaded"
    else
        log_ok "mlx5_ib driver : $mlx5_ib_state (same package as mlx5_core)"
    fi

    local rdma_core_ver
    rdma_core_ver=$(dpkg-query -W -f='${Version}' rdma-core 2>/dev/null || true)
    [[ -n "$rdma_core_ver" ]] && log_ok "rdma-core (libmlx5) userspace : $rdma_core_ver" \
                              || log_warn "rdma-core package not found (libmlx5 version unknown)"

    # Only Ethernet/RoCE ports must be ACTIVE; native IB ports may legitimately
    # be Down on a RoCE-only host.
    local dev state link fw_ver eth_dev devid rate inactive_devs=()
    local -A fw_by_model=()    # PCI device id -> space-separated fw versions
    local -A devs_by_model=()  # PCI device id -> space-separated device names
    local -A rate_by_model=()  # PCI device id -> link rate of the last dev seen
    for dev in "${MLX5_DEVS[@]}"; do
        state=$(awk -F': *' '{print $2}' "$ib_root/$dev/ports/1/state" 2>/dev/null)
        link=$(cat "$ib_root/$dev/ports/1/link_layer" 2>/dev/null)
        fw_ver=$(cat "$ib_root/$dev/fw_ver" 2>/dev/null)
        eth_dev=$(basename "$(readlink -f "$ib_root/$dev/device/net/"* 2>/dev/null)" 2>/dev/null)
        devid=$(cat "$ib_root/$dev/device/device" 2>/dev/null)

        rate=$(awk '{print $1" "$2}' "$ib_root/$dev/ports/1/rate" 2>/dev/null)
        [[ -n "$fw_ver" ]] && fw_by_model["${devid:-?}"]+="$fw_ver "
        devs_by_model["${devid:-?}"]+="$dev "
        [[ -n "$rate" ]] && rate_by_model["${devid:-?}"]="$rate"
        if [[ "$link" == "Ethernet" ]]; then
            MLX5_ROCE_DEVS+=("$dev")
            [[ -n "$eth_dev" ]] && MLX5_ROCE_ETH+=("$eth_dev")
            [[ "$state" == "ACTIVE" ]] || inactive_devs+=("$dev")
        fi

        if [[ "$state" == "ACTIVE" ]]; then
            log_ok   "$dev : fw=${fw_ver:-?}  link=${link:-?}  eth=${eth_dev:-none}  state=$state"
        else
            log_warn "$dev : fw=${fw_ver:-?}  link=${link:-?}  eth=${eth_dev:-none}  state=${state:-?}"
        fi
    done

    # Different card models legitimately run different firmware, so only check
    # consistency within a model (PCI device id).
    [[ ${#fw_by_model[@]} -gt 0 ]] || log_warn "could not read firmware version from any mlx5 device"
    local model devname fws
    for model in "${!fw_by_model[@]}"; do
        devname=$(lspci -d "15b3:$model" -mm 2>/dev/null | head -1 | awk -F'"' '{print $6}')
        read -ra fws <<< "${fw_by_model[$model]}"
        report_uniform "mlx5 firmware (${devname:-PCI id $model})" "${fws[@]}"
    done

    # More than one card model on the host. Legitimate -- the usual layout is a
    # fast fabric NIC plus a slower management NIC -- but every step from here on
    # meshes all mlx5 devices together, so the slow ones show up as unreachable
    # cells and as rails that miss the bandwidth threshold. Name them once, up
    # front, so those later failures read as expected rather than as faults.
    if (( ${#devs_by_model[@]} > 1 )); then
        log_warn "host has ${#devs_by_model[@]} mlx5 card models -- they are meshed together below:"
        local m dname
        for m in "${!devs_by_model[@]}"; do
            dname=$(lspci -d "15b3:$m" -mm 2>/dev/null | head -1 | awk -F'"' '{print $6}')
            log_warn "  ${dname:-PCI id $m} @ ${rate_by_model[$m]:-unknown rate} : ${devs_by_model[$m]% }"
        done
        log_warn "  a lower-rate model is usually the management NIC, not fabric: expect it to"
        log_warn "  fail the ${BW_THRESHOLD} Gbps rail threshold and to show x cells in steps 4-6"
    fi

    # If native IB ports outnumber RoCE ports, the RoCE port(s) are likely an
    # incidental management NIC, not MORI's fabric. Clear MLX5_ROCE_DEVS so
    # QoS/DCQCN are skipped rather than failing on a port that doesn't matter.
    local ib_count=$(( ${#MLX5_DEVS[@]} - ${#MLX5_ROCE_DEVS[@]} ))
    if [[ ${#MLX5_ROCE_DEVS[@]} -eq 0 ]]; then
        log_warn "no mlx5 ports running as Ethernet/RoCE — skipping QoS/DCQCN checks (native IB uses its own CC)"
    elif (( ib_count > ${#MLX5_ROCE_DEVS[@]} )); then
        log_skip "native IB ports ($ib_count) outnumber RoCE ports (${#MLX5_ROCE_DEVS[@]}: ${MLX5_ROCE_DEVS[*]}) — treating RoCE port(s) as incidental, not MORI's RDMA fabric; skipping QoS/DCQCN"
        MLX5_ROCE_DEVS=()
        MLX5_ROCE_ETH=()
    else
        log_ok "RoCE-capable mlx5 ports (${#MLX5_ROCE_DEVS[@]}): ${MLX5_ROCE_DEVS[*]}"
        if [[ ${#inactive_devs[@]} -gt 0 ]]; then
            log_fail "${#inactive_devs[@]} RoCE port(s) not ACTIVE: ${inactive_devs[*]}"
        else
            log_ok "all ${#MLX5_ROCE_DEVS[@]} RoCE ports ACTIVE"
        fi
    fi
}

# Check PFC and DSCP-based QoS on every mlx5 RoCE port via mlnx_qos, cross-
# checking they all agree. Derives MORI_RDMA_SL/TC and publishes the
# dscp2prio/PFC maps (MLX5_QOS_*) that check_mlx5_dcqcn() reuses.
check_mlx5_qos() {
    step "check mlx5 QoS / PFC (Mellanox/NVIDIA NICs)"

    if [[ ${#MLX5_ROCE_DEVS[@]} -eq 0 ]]; then
        log_skip "no RoCE-capable mlx5 devices, run check_mlx5_versions first"; return 0
    fi

    if ! command -v mlnx_qos >/dev/null 2>&1; then
        log_warn "mlnx_qos not found, cannot check QoS/PFC"; return 0
    fi

    local fail=0 sl_derived=0
    local trust_vals=() pfc_prio_vals=() data_map_vals=()
    local i dev eth line
    for i in "${!MLX5_ROCE_DEVS[@]}"; do
        dev="${MLX5_ROCE_DEVS[$i]}"
        eth="${MLX5_ROCE_ETH[$i]:-}"
        if [[ -z "$eth" ]]; then
            log_fail "$dev : cannot resolve underlying net device"; fail=1; continue
        fi

        # mlnx_qos wants the net device (not the RDMA name), else it errors as
        # "not supported on your system".
        local qos_output trust pfc_line data_dscp data_prio dl p pp
        local -a enabled_arr=() nd_prios=()
        local -A prio_dscp=()
        # The DCB netlink getters mlnx_qos reads are unprivileged, so query
        # without sudo first. Where sudo needs a password -- a Slurm step, CI,
        # an unprivileged container -- the sudo call fails outright, every port
        # parses trust as '?', and the step fails for want of a password rather
        # than for a real fault. Keep a fallback for hosts that do gate the
        # netlink getters, with -n so a missing password never blocks on a
        # prompt (sudo would otherwise try to read a TTY that is not there).
        qos_output=$(mlnx_qos -i "$eth" 2>&1)
        if ! grep -q "Priority trust state" <<< "$qos_output"; then
            qos_output=$(sudo -n mlnx_qos -i "$eth" 2>&1)
        fi

        trust=$(echo "$qos_output" | grep "Priority trust state" | head -1 | awk '{print $NF}')
        if [[ "$trust" != "dscp" ]]; then
            log_fail "$dev ($eth) : trust state is '${trust:-?}', expected 'dscp'"; fail=1; continue
        fi

        # PFC config table: "priority 0 1 2.." / "enabled 0 0 1.."
        pfc_line=$(echo "$qos_output" | grep -A2 "PFC configuration" | tail -1)
        read -ra enabled_arr <<< "$(echo "$pfc_line" | awk '{$1=""; print}')"
        for p in "${!enabled_arr[@]}"; do
            [[ "${enabled_arr[$p]}" == "1" ]] && nd_prios+=("$p")
        done
        if [[ ${#nd_prios[@]} -eq 0 ]]; then
            log_fail "$dev ($eth) : PFC is not enabled on any priority"; fail=1; continue
        fi

        # dscp2prio, e.g. "prio:3 dscp:24,26,46"
        while IFS= read -r line; do
            [[ "$line" =~ prio:([0-9]+)[[:space:]]+dscp:([0-9,]+) ]] || continue
            prio_dscp["${BASH_REMATCH[1]}"]+="${BASH_REMATCH[2]}"
        done < <(echo "$qos_output" | grep -E "^[[:space:]]*prio:[0-9]+[[:space:]]+dscp:")

        # Discover this card's data lane: the PFC no-drop priority, and the
        # DSCP mapped to it. dscp2prio is many-to-one (a whole DSCP block
        # shares one priority), so when several DSCPs sit on the lossless
        # priority we break the tie toward 26 (RoCEv2 data convention, and
        # what env_setup programs); otherwise we take whatever is actually
        # there. Nothing is assumed -- absent 26, the real DSCP is reported.
        data_dscp=""; data_prio="unmapped"
        for p in "${nd_prios[@]}"; do
            dl="${prio_dscp[$p]:-}"; [[ -z "$dl" ]] && continue
            if [[ ",$dl" == *",26,"* ]]; then data_prio="$p"; data_dscp=26; break; fi
            [[ -z "$data_dscp" ]] && { data_prio="$p"; data_dscp="${dl%%,*}"; }
        done

        log_ok "$dev ($eth) : trust=dscp, PFC prio ${nd_prios[*]}, data DSCP ${data_dscp:-?}->prio ${data_prio}"

        trust_vals+=("$trust")
        pfc_prio_vals+=("${nd_prios[*]}")
        data_map_vals+=("${data_dscp}->${data_prio}")

        # Adopt the first usable card's mapping as MORI_RDMA_SL/TC and the
        # MLX5_QOS_* maps (homogeneity is verified below via report_uniform).
        if [[ $sl_derived -eq 0 ]]; then
            for pp in "${!prio_dscp[@]}"; do MLX5_QOS_PRIO_DSCP["$pp"]="${prio_dscp[$pp]%,}"; done
            MLX5_QOS_PFC_ENABLED=("${enabled_arr[@]}")
            MORI_RDMA_SL="$data_prio"
            MORI_RDMA_TC=$(( data_dscp * 4 ))  # TC = DSCP << 2
            sl_derived=1
        fi
    done

    report_uniform "trust state"     "${trust_vals[@]}"
    report_uniform "PFC priorities"  "${pfc_prio_vals[@]}"
    report_uniform "data DSCP->prio" "${data_map_vals[@]}"

    if [[ $sl_derived -eq 0 ]]; then
        log_fail "could not derive SL/TC from QoS info on any RoCE port"; return 1
    fi
    log_ok "selected SL=$MORI_RDMA_SL  TC=$MORI_RDMA_TC  (priority $MORI_RDMA_SL, DSCP $(( MORI_RDMA_TC / 4 )))"

    [[ $fail -eq 0 ]]
}

# DCQCN state from the mlx5 driver's ECN sysfs (/sys/class/net/<eth>/ecn/),
# the unprivileged counterpart to the mlxconfig query below. Prefer it: it is
# world-readable and instant, where mlxconfig refuses outright unless it is
# uid 0 -- it checks geteuid() and exits with "Failed to open the device"
# without opening anything, so no file permission can be relaxed to allow it.
# Inside a Slurm step or an unprivileged container the firmware query is simply
# unavailable and the check degrades to one WARN per port. sysfs is also the
# better answer: it reports the setting the driver is running with, while
# ROCE_CC_PRIO_MASK_P1 is only what the firmware will boot with next time.
#
# Prints "<mask> <cnp_dscp>" with mask in ROCE_CC_PRIO_MASK_P1 form: bit p set
# when roce_rp is on for priority p and roce_np is on for the port.
# NVIDIA: NP (send CNP) is global per port -- any enable file set turns it on;
# only RP (cut rate on CNP) is per priority. AND-ing the same index on both
# trees false-fails a host with NP on prio 3 and RP on prio 5.
# A value that is not a literal 0/1 means we failed to read, not that DCQCN
# is off -- return 1 so the caller falls back to mlxconfig rather than FAIL.
# Returns 1 if the tree is absent (pre-ECN-sysfs driver, or a non-mlx5 netdev).
mlx5_dcqcn_sysfs() {
    local eth="$1"
    local base="/sys/class/net/$eth/ecn"
    [[ -d "$base/roce_np/enable" && -d "$base/roce_rp/enable" ]] || return 1

    local np_any=0 mask=0 p v
    for p in 0 1 2 3 4 5 6 7; do
        v=$(cat "$base/roce_np/enable/$p" 2>/dev/null) || return 1
        [[ "$v" == "0" || "$v" == "1" ]] || return 1
        [[ "$v" == "1" ]] && np_any=1
    done
    for p in 0 1 2 3 4 5 6 7; do
        v=$(cat "$base/roce_rp/enable/$p" 2>/dev/null) || return 1
        [[ "$v" == "0" || "$v" == "1" ]] || return 1
        [[ $np_any -eq 1 && "$v" == "1" ]] && mask=$(( mask | (1 << p) ))
    done

    echo "$mask $(cat "$base/roce_np/cnp_dscp" 2>/dev/null)"
}

# Check DCQCN (ECN-based congestion control) for mlx5 RoCE ports, from the ECN
# sysfs where the driver exposes it and from the firmware NV config
# (ROCE_CC_PRIO_MASK_P1 / CNP_DSCP_P1) otherwise. The latter needs NVIDIA MFT
# and root; both are optional, and a port with neither only WARNs.
check_mlx5_dcqcn() {
    step "check mlx5 DCQCN (Mellanox/NVIDIA NICs)"

    if [[ ${#MLX5_ROCE_DEVS[@]} -eq 0 ]]; then
        log_skip "no RoCE-capable mlx5 devices, run check_mlx5_versions first"; return 0
    fi

    # mlxconfig is the fallback rather than the only source now, so a host
    # without MFT is no longer a dead end for the whole step. It and "mst start"
    # both want root, so defer them until a port actually has no sysfs to read.
    local have_mlxconfig=0 mst_tried=0
    command -v mlxconfig >/dev/null 2>&1 && have_mlxconfig=1

    local fail=0 cnp_dscps=() i dev eth pci q mask cnp_dscp sysfs
    for i in "${!MLX5_ROCE_DEVS[@]}"; do
        dev="${MLX5_ROCE_DEVS[$i]}"
        eth="${MLX5_ROCE_ETH[$i]:-}"
        mask=""; cnp_dscp=""

        if [[ -n "$eth" ]] && sysfs=$(mlx5_dcqcn_sysfs "$eth"); then
            read -r mask cnp_dscp <<< "$sysfs"
            if [[ "$mask" == "0" ]]; then
                log_fail "$dev ($eth) : DCQCN disabled (NP off for the port, or no priority has roce_rp enabled)"; fail=1
            else
                log_ok "$dev ($eth) : DCQCN enabled (live prio mask=$mask, CNP_DSCP=${cnp_dscp:-?})"
            fi
        else
            # No ECN sysfs: fall back to the firmware NV config. Query each
            # device serially -- mlxconfig is slow (~4s/device, mostly /dev/mst
            # re-enumeration), and running the queries in parallel barely
            # helped. </dev/null keeps mlxconfig from switching the TTY to raw
            # mode for its progress display.
            if [[ $have_mlxconfig -eq 0 ]]; then
                log_warn "$dev (${eth:-no netdev}) : no ECN sysfs, and mlxconfig not found (NVIDIA MFT not installed), cannot check DCQCN"; continue
            fi
            pci=$(basename "$(readlink -f "/sys/class/infiniband/$dev/device")" 2>/dev/null)
            if [[ -z "$pci" ]]; then
                log_warn "$dev : cannot resolve PCI address"; continue
            fi
            if [[ $mst_tried -eq 0 ]]; then
                mst_tried=1
                command -v mst >/dev/null 2>&1 && sudo mst start >/dev/null 2>&1 </dev/null
            fi
            q=$(sudo mlxconfig -d "$pci" q 2>/dev/null </dev/null)
            mask=$(echo "$q" | grep -i "ROCE_CC_PRIO_MASK_P1" | awk '{print $NF}')
            cnp_dscp=$(echo "$q" | grep -i "CNP_DSCP_P1" | awk '{print $NF}')
            if [[ -z "$mask" ]]; then
                log_warn "$dev (pci=$pci) : no ECN sysfs, and mlxconfig cannot query ROCE_CC_PRIO_MASK_P1 (needs root)"; continue
            fi
            if [[ "$mask" == "0" ]]; then
                log_fail "$dev (pci=$pci) : DCQCN disabled (ROCE_CC_PRIO_MASK_P1=0)"; fail=1
            else
                log_ok "$dev (pci=$pci) : DCQCN enabled (ROCE_CC_PRIO_MASK_P1=$mask, CNP_DSCP=${cnp_dscp:-?})"
            fi
        fi

        [[ -n "$cnp_dscp" ]] && cnp_dscps+=("$cnp_dscp")
    done

    report_uniform "CNP DSCP" "${cnp_dscps[@]}"

    # Data and CNP should normally sit on different priorities: CNP must
    # get back to the sender fast, so sharing data's PFC (lossless) queue
    # would let backpressure delay the very signal meant to relieve it.
    mlx5_report_dscp_prio data "$(( MORI_RDMA_TC / 4 ))"
    if [[ ${#cnp_dscps[@]} -gt 0 ]]; then
        mlx5_report_dscp_prio CNP "${cnp_dscps[0]}"
        [[ "$MLX5_LAST_PFC" == "enabled" ]] && \
            log_warn "CNP shares a PFC (lossless) priority with data — congestion signal could be delayed by backpressure on that same queue"
    fi

    [[ $fail -eq 0 ]]
}

check_inter_node_lat() {
    step "inter-node latency check (full mesh)"

    if [[ -z "$PEER_IP" ]]; then
        log_skip "no peer IP provided (usage: $0 <peer_ip>)"; return 0
    fi
    ping -c 1 -W 2 "$PEER_IP" > /dev/null 2>&1 || die "cannot ping $PEER_IP, skip inter-node latency test"
    ssh_warm "$PEER_IP"
    mesh_prepare ib_write_lat "$PEER_IP" || return 0

    local all_remote=()
    mapfile -t all_remote < <(query_rdma_devices "$PEER_IP")
    [[ ${#all_remote[@]} -gt 0 ]] || { log_fail "no RDMA devices on $PEER_IP"; return 1; }
    local REMOTE_DEVS=(); dominant_group REMOTE_DEVS "${all_remote[@]}"
    filter_fabric_devs REMOTE_DEVS "$PEER_IP" "${REMOTE_DEVS[@]}"
    [[ ${#REMOTE_DEVS[@]} -gt 0 ]] || { log_fail "no usable RDMA devices on $PEER_IP after filtering"; return 1; }
    [[ ${#LOCAL_DEVS[@]} -gt 0 ]]  || { log_fail "no local RDMA devices available"; return 1; }
    log_ok "local ${#LOCAL_DEVS[@]} x remote ${#REMOTE_DEVS[@]} latency mesh (parallel=$MESH_PARALLEL)"

    local -A LGID=(); build_gid_map LGID "" "${LOCAL_DEVS[@]}"
    local -A RGID=(); build_gid_map RGID "$PEER_IP" "${REMOTE_DEVS[@]}"
    local -A CELL=()
    # latency uses ib_write_lat default iterations. Skip the reachability matrix
    # here: Step 5 (inter-node BW) already reported inter-node reachability.
    mesh_execute CELL ib_write_lat "$PEER_IP" false "" LGID RGID LOCAL_DEVS REMOTE_DEVS
    mesh_report CELL LOCAL_DEVS REMOTE_DEVS "inter-node latency" "us" f1 no

    # No GPU-memory pass here. Step 5 already answers whether GPUDirect works on
    # every NIC pair, and it answers it on bandwidth, where the signal is large
    # and the threshold is meaningful. Repeating it on latency measured the same
    # registration path again and added only LAT_THRESHOLD, which does not hold
    # up: measured serially on cv350 every rail sits at 10.9-11.7 us against a
    # 10 us bar, so the pass failed a fabric running at line rate. 69a3027b read
    # 6.77-7.10 us on different hardware and concluded the threshold was usable;
    # it is not portable, and a bar that fires on healthy clusters trains readers
    # to ignore the check.
}

# ============================= main =============================

# ionic checks require nicctl AND real AMD/ionic NICs on this host.
# nicctl exits 0 even when no NIC is present, so check the output.
# [[ $EUID -eq 0 ]] || die "please run as root"

LOCAL_DEVS=()

# Detect NICs by PCI vendor id (stable), not IB device name (ionic cards may
# show up as ionic_*, roceensp*, etc.). On mixed-vendor hosts, run the checks
# for whichever vendor has the most devices ("dominant"), so e.g. one stray
# bnxt_re management NIC can't steal the checks away from 8x mlx5 GPU NICs.
_VENDOR_IDS=(ionic:0x1dd8 bnxt:0x14e4 mlx:0x15b3)

# <dev sysfs dir> -> its PCI vendor id. "device" can be an auxiliary device
# (.../0000:c1:00.0/ionic.rdma.0) with no "vendor" node, so walk up to the PCI one.
ib_pci_vendor() {
    local p; p=$(readlink -f "$1/device" 2>/dev/null) || return
    local i
    for (( i = 0; i < 6; i++ )); do
        [[ "$p" == /sys/devices/* ]] || return
        [[ -r "$p/vendor" ]] && { cat "$p/vendor"; return; }
        p=$(dirname "$p")
    done
}

ib_count_vendor() {   # <pci_vendor_id> -> number of matching IB devices
    local vid="$1" d n=0
    for d in /sys/class/infiniband/*; do
        [[ "$(ib_pci_vendor "$d")" == "$vid" ]] && (( n++ ))
    done
    echo "$n"
}

declare -A _VENDOR_COUNT=()
_dominant_vendor="none"; _dominant_count=0; _dominant_vid=""
for _nv in "${_VENDOR_IDS[@]}"; do
    _name="${_nv%%:*}"; _vid="${_nv#*:}"
    _VENDOR_COUNT[$_name]=$(ib_count_vendor "$_vid")
    if (( _VENDOR_COUNT[$_name] > _dominant_count )); then
        _dominant_vendor="$_name"; _dominant_count=${_VENDOR_COUNT[$_name]}; _dominant_vid="$_vid"
    fi
done

# ionic checks shell out to nicctl, which needs root (unprivileged it only
# prints "nicctl requires root privileges"). sudo is the default; rootless is
# the fallback when it is not available. In order:
#   1. already root            -> nicctl
#   2. passwordless sudo       -> sudo -n nicctl
#   3. sudo with a password    -> ask once (sudo true) on the terminal; sudo caches
#                                 the credential, so the later nicctl calls in
#                                 check_qos / check_dcqcn do not prompt again
#   4. none of those           -> rootless: no nicctl, firmware and driver from
#                                 sysfs (check_ainic_sysfs_versions)
# Step 3 needs a terminal: sudo reads the password from /dev/tty, and in a Slurm
# step, CI, or a container there is none, so it would only fail or hang. It
# authenticates with `sudo true`, not `sudo -v`: under a sudoers `verifypw`
# policy -v exits 0 without asking for anything, which proves nothing about
# whether sudo will run a command.
NICCTL=(); _nicctl_why=""

# _have_tty -- true if /dev/tty can be opened, i.e. sudo has somewhere to prompt.
_have_tty() { ( exec </dev/tty ) 2>/dev/null; }

_nicctl_ok=false
if (( ${_VENDOR_COUNT[ionic]} > 0 )); then
    if ! command -v nicctl >/dev/null 2>&1; then
        _nicctl_why="nicctl is not installed"
    elif [[ $EUID -eq 0 ]]; then
        NICCTL=(nicctl)
    elif ! command -v sudo >/dev/null 2>&1; then
        _nicctl_why="nicctl needs root and sudo is not installed"
    elif sudo -n true 2>/dev/null; then
        NICCTL=(sudo -n nicctl)
    elif _have_tty; then
        echo "nicctl needs root for the AINIC firmware/QoS/DCQCN checks."
        echo "Enter your sudo password, or press Ctrl-D to continue rootless."
        if sudo -p "[sudo] password for %u: " true; then
            NICCTL=(sudo nicctl)
        else
            _nicctl_why="sudo authentication failed or not permitted for $(id -un)"
        fi
    else
        _nicctl_why="nicctl needs root: not root, no passwordless sudo, and no terminal to ask for a password"
    fi

    # Probe that nicctl actually reports a firmware version, the same field
    # check_versions parses, rather than grepping for known failure strings: a
    # sudo password error matched none of those, so the probe passed, every
    # nicctl step then read empty output, and check_qos died -- ending the run
    # before the later steps.
    if (( ${#NICCTL[@]} > 0 )); then
        _nicctl_out=$("${NICCTL[@]}" show version firmware 2>&1 || true)
        # Capture, then match: under pipefail a `grep -q` at the end of the
        # pipe can SIGPIPE awk and turn a match into a failure.
        _nicctl_fw=$(grep -i "firmware" <<<"$_nicctl_out" | awk '{print $NF}')
        if grep -qE '^[0-9]+\.[0-9]+' <<<"$_nicctl_fw"; then
            _nicctl_ok=true
        elif grep -qiE 'password is required|terminal is required|not in the sudoers|requires root' <<<"$_nicctl_out"; then
            _nicctl_why="nicctl could not get root via ${NICCTL[*]}"
        elif grep -qiE 'No AMD NICs|Invalid card handle|Failed to get NIC' <<<"$_nicctl_out"; then
            _nicctl_why="nicctl sees no AINIC card (expected in a VM, where the host owns the card)"
        else
            _nicctl_why="nicctl reported no firmware version"
        fi
    fi
fi

# warn about non-dominant vendors present but not checked above
minority_note() {
    local nv name
    for nv in "${_VENDOR_IDS[@]}"; do
        name="${nv%%:*}"
        [[ "$name" == "$_dominant_vendor" || "${_VENDOR_COUNT[$name]}" -eq 0 ]] && continue
        log_warn "also detected ${_VENDOR_COUNT[$name]} $name NIC(s) (not the dominant vendor) — skipping their firmware/QoS/DCQCN checks"
    done
}

check_kernel_p2p_dmabuf
detect_virt

case "$_dominant_vendor" in
    ionic)
        if [[ "$_nicctl_ok" == "true" ]]; then
            check_versions
            check_nic_register
            check_qos
            check_dcqcn
            # check_versions already covered the IBGDA minimum and the driver;
            # a guest still needs its own firmware minimum.
            [[ -n "$HOST_VIRT" ]] && check_ainic_sysfs_versions false
        else
            check_ainic_sysfs_versions true
            check_nic_register
            log_warn "skipping nicctl-based QoS/DCQCN checks: $_nicctl_why"
            log_warn "  SL/TC cannot be derived without nicctl; the meshes run with SL=$MORI_RDMA_SL"
        fi
        ;;
    bnxt)
        check_bnxt_versions
        check_bnxt_qos
        check_bnxt_dcqcn
        ;;
    mlx)
        check_mlx5_versions
        check_mlx5_qos
        check_mlx5_dcqcn
        ;;
    *)
        log_warn "no ionic, bnxt_re, or mlx5 NICs detected — skipping NIC-specific checks"
        ;;
esac
minority_note

check_intra_node_bw
check_inter_node_bw
check_atomic
check_inter_node_lat

# Cluster-level findings the per-step output cannot express, reported once here.
report_fabric_topology

echo ""
if (( FAIL_COUNT > 0 )); then
    echo -e "=== All checks completed — ${RED}${FAIL_COUNT} failure(s)${NC} ==="
    exit 1
fi
echo -e "=== All checks completed — ${GREEN}no failures${NC} ==="
