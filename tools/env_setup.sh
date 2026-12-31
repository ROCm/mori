#!/bin/bash
#
# env_setup.sh — setup the RDMA NIC environment for mori.
#
# Supports three NIC families with parallel, independent function sets selected
# by vendor at the bottom (if vendor == bnxt ... elif vendor == ionic ...):
#
#   ionic (AMD Pollara), via nicctl:
#     ionic_setup_pfc / ionic_setup_dcqcn / ionic_mori_env_setup
#   bnxt (Broadcom NetXtreme-E), via dcb + configfs:
#     bnxt_setup_pfc  / bnxt_setup_dcqcn  / bnxt_mori_env_setup
#   mlx5 (Mellanox/NVIDIA ConnectX), via mlnx_qos + mlxconfig:
#     mlx5_setup_pfc  / mlx5_setup_dcqcn  / mlx5_mori_env_setup
#
# Ionic reads its QoS/DCQCN settings from ~/.mori/mori.conf. The bnxt and mlx5
# paths retain their existing constants for now.
#
# Usage:
#   mori setup                         # uses ~/.mori/mori.conf
#   mori setup --config /path/to/conf  # explicit config
#   mori setup --dry-run               # list what would be written, what that changes, and
#                                      # to which NICs and ports; changes nothing
#   source env_setup.sh                # also exports MORI_RDMA_SL / MORI_RDMA_TC
#
# Requires: ionic -> nicctl, sudo; bnxt -> dcb (iproute2), ethtool, configfs,
#           sudo; mlx5 -> mlnx_qos (mlnx-tools), mlxconfig/mst (NVIDIA MFT), sudo

# --dry-run puts its own sudo and nicctl in place (below). Sourced, it therefore
# runs in a shell of its own: they must never be left behind in the caller's.
for _arg in "$@"; do
    if [[ "$_arg" == --dry-run ]] && (return 0 2>/dev/null); then
        unset _arg
        MORI_QOS_CONFIG="${MORI_QOS_CONFIG:-}" bash "${BASH_SOURCE[0]}" "$@"
        return
    fi
done
unset _arg

IONIC_VENDOR_ID="0x1dd8"
BNXT_VENDOR_ID="0x14e4"   # Broadcom
MLX_VENDOR_ID="0x15b3"    # Mellanox/NVIDIA

# RoCE QoS constants — shared by the ionic/bnxt/mlx5 paths so MORI_RDMA_SL / TC
# come out identical regardless of NIC vendor.
#
# NOTE: reference defaults only. PFC is hop-by-hop — the switch must use the same
# priority / DSCP / trust mode, or align these constants with the switch.
ROCE_PRIO=3        # RoCE packet priority (lossless / PFC no-drop)
ROCE_DSCP=26       # RoCE DSCP
CNP_PRIO=6         # CNP packet priority
CNP_DSCP=48        # CNP DSCP
ROCE_BW=90         # % link bandwidth for the RoCE TC (lossless)
NON_RDMA_BW=$((100 - ROCE_BW))   # % for non-RDMA traffic on TC0

GREEN='\033[0;32m' RED='\033[0;31m' YELLOW='\033[0;33m' NC='\033[0m'

log_ok()   { echo -e "${GREEN}[OK]${NC}   $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
die()      { echo -e "${RED}[FAIL]${NC} $*"; return 1; }

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_CONFIG="$SCRIPT_DIR/mori.conf"
MORI_CONFIG_PATH="${MORI_QOS_CONFIG:-${HOME:-}/.mori/mori.conf}"
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            [[ $# -ge 2 ]] || { die "--config requires a path"; return 1 2>/dev/null || exit 1; }
            MORI_CONFIG_PATH="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            die "unknown argument: $1"
            return 1 2>/dev/null || exit 1
            ;;
    esac
done

_validate_uint_range() {
    local name="$1" min="$2" max="$3" value="${!1}"
    [[ "$value" =~ ^[0-9]+$ ]] || { die "$name must be an integer (got '$value')"; return 1; }
    (( value >= min && value <= max )) || {
        die "$name must be in [$min, $max] (got '$value')"
        return 1
    }
}

_load_ionic_config() {
    local path="$1" line key value required
    local -A seen=()

    if [[ -z "$path" ]]; then
        die "HOME is unset; pass --config PATH or set MORI_QOS_CONFIG"
        return 1
    fi
    if $DRY_RUN && [[ ! -f "$path" && -f "$DEFAULT_CONFIG" ]]; then
        # not created by a dry run: show the template it would be copied from
        CONFIG_FROM="$DEFAULT_CONFIG (the template: \`mori setup\` copies it to $path first)"
        path="$DEFAULT_CONFIG"
    fi
    if [[ ! -f "$path" ]]; then
        [[ -f "$DEFAULT_CONFIG" ]] || {
            die "default config not found: $DEFAULT_CONFIG"
            return 1
        }
        mkdir -p "$(dirname "$path")" || return 1
        cp "$DEFAULT_CONFIG" "$path" || {
            die "failed to create config: $path"
            return 1
        }
        log_ok "created editable config: $path"
    fi

    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ "$line" =~ ^[[:space:]]*$ || "$line" =~ ^[[:space:]]*# ]] && continue
        if [[ ! "$line" =~ ^[[:space:]]*([A-Z][A-Z0-9_]*)[[:space:]]*=[[:space:]]*([0-9]+)[[:space:]]*(#.*)?$ ]]; then
            die "invalid config line in $path: $line"
            return 1
        fi
        key="${BASH_REMATCH[1]}"
        value="${BASH_REMATCH[2]}"
        case "$key" in
            IONIC_ROCE_PRIO|IONIC_ROCE_DSCP|IONIC_CNP_PRIO|IONIC_CNP_DSCP|\
            IONIC_ROCE_BW|IONIC_CNP_RATE_LIMIT|IONIC_DCQCN_INDEX|\
            IONIC_DCQCN_TOKEN_BUCKET_SIZE|IONIC_DCQCN_AI_RATE|\
            IONIC_DCQCN_ALPHA_UPDATE_INTERVAL|IONIC_DCQCN_ALPHA_UPDATE_G|\
            IONIC_DCQCN_INITIAL_ALPHA_VALUE|IONIC_DCQCN_RATE_INCREASE_BYTE_COUNT|\
            IONIC_DCQCN_HAI_RATE|IONIC_DCQCN_RATE_REDUCE_MONITOR_PERIOD|\
            IONIC_DCQCN_RATE_INCREASE_THRESHOLD|IONIC_DCQCN_RATE_INCREASE_INTERVAL)
                printf -v "$key" '%s' "$value"
                seen["$key"]=1
                ;;
            *)
                die "unknown config key in $path: $key"
                return 1
                ;;
        esac
    done < "$path"

    for required in \
        IONIC_ROCE_PRIO IONIC_ROCE_DSCP IONIC_CNP_PRIO IONIC_CNP_DSCP \
        IONIC_ROCE_BW IONIC_CNP_RATE_LIMIT IONIC_DCQCN_INDEX \
        IONIC_DCQCN_TOKEN_BUCKET_SIZE IONIC_DCQCN_AI_RATE \
        IONIC_DCQCN_ALPHA_UPDATE_INTERVAL IONIC_DCQCN_ALPHA_UPDATE_G \
        IONIC_DCQCN_INITIAL_ALPHA_VALUE IONIC_DCQCN_RATE_INCREASE_BYTE_COUNT \
        IONIC_DCQCN_HAI_RATE IONIC_DCQCN_RATE_REDUCE_MONITOR_PERIOD \
        IONIC_DCQCN_RATE_INCREASE_THRESHOLD IONIC_DCQCN_RATE_INCREASE_INTERVAL; do
        [[ -n "${seen[$required]:-}" ]] || {
            die "missing required config key in $path: $required"
            return 1
        }
    done

    _validate_uint_range IONIC_ROCE_PRIO 1 7 &&
    _validate_uint_range IONIC_ROCE_DSCP 0 63 &&
    _validate_uint_range IONIC_CNP_PRIO 1 7 &&
    _validate_uint_range IONIC_CNP_DSCP 0 63 &&
    _validate_uint_range IONIC_ROCE_BW 1 99 &&
    _validate_uint_range IONIC_CNP_RATE_LIMIT 1 100 &&
    [[ "$IONIC_ROCE_PRIO" != "$IONIC_CNP_PRIO" ]] || {
        die "IONIC_ROCE_PRIO and IONIC_CNP_PRIO must be different"
        return 1
    }
}

if (( EUID == 0 )); then
    SUDO=()
else
    SUDO=(sudo)
fi

if $DRY_RUN; then
    # The code below runs as it is, with these in place of sudo and nicctl: what only
    # reads is run, everything else is listed instead. The call sites send stdout and
    # stderr away, so the list goes to a descriptor of its own.
    exec {LIST_FD}>&1
    _would_run() {  # [-w VALUE] CMD...: list a command; -w: with what is piped into it
        local a line=""
        [[ "$1" != -w ]] || { printf -v line ' echo %q |' "$2"; shift 2; }
        for a in "$@"; do
            [[ "$a" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]] || printf -v a '%q' "$a"
            line+=" $a"
        done
        echo "   $line" >&"$LIST_FD"
    }
    sudo() {
        case "$*" in
            "nicctl show "*|"dcb app show "*|"awk "*|"mlxconfig -d "*" q") command sudo "$@" ;;
            "tee "*) _would_run -w "$(cat)" sudo "$@" ;;
            *)       _would_run sudo "$@" ;;
        esac
    }
    # as root the ionic path calls nicctl without sudo
    (( EUID == 0 )) && type -P nicctl >/dev/null && nicctl() {
        if [[ "$1" == show ]]; then command nicctl "$@"; else _would_run nicctl "$@"; fi
    }
    log_ok() { :; }                   # nothing is configured, so nothing is done
    log_warn() { echo "    # $*"; }   # what a real run would warn of, between its commands
fi

# <RDMA device> -> its PCI vendor id, as in env_check.sh: "device" can be an auxiliary device
# (.../0000:c1:00.0/ionic.rdma.0) with no "vendor" node, so walk up to the PCI one.
ib_pci_vendor() {
    local p; p=$(readlink -f "/sys/class/infiniband/$1/device" 2>/dev/null)
    while [[ "$p" == /sys/devices/* ]]; do
        cat "$p/vendor" 2>/dev/null && return
        p=${p%/*}
    done
}

query_by_vendor() {
    local vid="$1" dev
    for dev in $(ibv_devices 2>/dev/null | awk 'NR>2 && NF {print $1}'); do
        [[ "$(ib_pci_vendor "$dev")" == "$vid" ]] && echo "$dev"
    done
}
query_ionic_devices() { query_by_vendor "$IONIC_VENDOR_ID"; }
query_bnxt_devices()  { query_by_vendor "$BNXT_VENDOR_ID"; }

# Only Ethernet/RoCE mlx5 ports use mlnx_qos/mlxconfig (native IB has its own
# flow control), so filter those in.
query_mlx5_devices() {
    local dev
    for dev in $(query_by_vendor "$MLX_VENDOR_ID"); do
        [[ "$(cat "/sys/class/infiniband/$dev/ports/1/link_layer" 2>/dev/null)" == "Ethernet" ]] && echo "$dev"
    done
}

IONIC_DEVS=$(query_ionic_devices)
BNXT_DEVS=$(query_bnxt_devices)
MLX5_ROCE_DEVS=$(query_mlx5_devices)

# Configure the vendor with the most devices, as `mori check` does; a tie keeps this order.
SETUP_VENDOR="" SETUP_COUNT=0
for _nv in "ionic $IONIC_DEVS" "bnxt $BNXT_DEVS" "mlx5 $MLX5_ROCE_DEVS"; do
    _n=$(( $(wc -w <<<"$_nv") - 1 ))
    (( _n > SETUP_COUNT )) && { SETUP_VENDOR="${_nv%% *}"; SETUP_COUNT=$_n; }
done

if [[ "$SETUP_VENDOR" == ionic ]]; then
    _load_ionic_config "$MORI_CONFIG_PATH" || { return 1 2>/dev/null || exit 1; }
    IONIC_NON_RDMA_BW=$((100 - IONIC_ROCE_BW))
    log_ok "using Ionic QoS config: $MORI_CONFIG_PATH"
fi

# Wipe all QoS configuration back to a clean "best-effort only" state.
# Idiom adapted from the AMD Pollara 400 ops guide.
# Self-contained — safe to call after `source env_setup.sh` has unset its helpers.
ionic_reset_qos() {
    local p
    local -a sudo_cmd=()
    (( EUID != 0 )) && sudo_cmd=(sudo)
    # 1) disable PFC no-drop on all 8 priorities (silently — some are already off)
    for p in 0 1 2 3 4 5 6 7; do
        "${sudo_cmd[@]}" nicctl update qos pfc --priority "$p" --no-drop disable &>/dev/null
    done
    # 2) toggle classification type pcp <-> dscp to flush stale DSCP state
    "${sudo_cmd[@]}" nicctl update qos --classification-type pcp  &>/dev/null
    "${sudo_cmd[@]}" nicctl update qos --classification-type dscp &>/dev/null
    # 3) collapse every DSCP back to priority 0 in a single call (range syntax)
    if ! "${sudo_cmd[@]}" nicctl update qos dscp-to-priority --dscp 0-63 --priority 0; then
        echo -e "\033[0;31m[FAIL]\033[0m reset DSCP 0-63 -> priority 0 failed" >&2
        return 1
    fi
    # 4) collapse scheduling so priority 0 owns the link
    "${sudo_cmd[@]}" nicctl update qos scheduling --priority 0,1,2,3,4,5,6,7 \
        --dwrr 100,0,0,0,0,0,0,0 --rate-limit 0,0,0,0,0,0,0,0 &>/dev/null \
        || echo -e "\033[0;33m[WARN]\033[0m reset scheduling failed (continuing)" >&2
    echo -e "\033[0;32m[OK]\033[0m   QoS reset: all DSCPs -> priority 0, PFC no-drop disabled, scheduling collapsed"
}

ionic_setup_pfc() {
    command -v nicctl &>/dev/null || { die "ionic devices found but nicctl not available"; return 1; }
    "${SUDO[@]}" nicctl update qos --classification-type dscp                          || { die "set classification-type failed"; return 1; }
    "${SUDO[@]}" nicctl update port --all --pause-type pfc --rx-pause enable --tx-pause enable || { die "set pause failed"; return 1; }
    # DSCP-to-priority mapping MUST be done before scheduling — the firmware
    # rejects scheduling updates for priorities that have no DSCP entries yet
    # (nicctl returns "Invalid input" for priority N if N has no DSCP mapping).
    "${SUDO[@]}" nicctl update qos dscp-to-priority --dscp "$IONIC_ROCE_DSCP" --priority "$IONIC_ROCE_PRIO" \
        || { die "map DSCP $IONIC_ROCE_DSCP -> priority $IONIC_ROCE_PRIO failed"; return 1; }
    "${SUDO[@]}" nicctl update qos dscp-to-priority --dscp "$IONIC_CNP_DSCP" --priority "$IONIC_CNP_PRIO" \
        || { die "map DSCP $IONIC_CNP_DSCP -> priority $IONIC_CNP_PRIO failed"; return 1; }
    # The CNP lane uses strict scheduling with a configured rate limit.
    # (matches the AMD Pollara reference recipe; bare dwrr=0/rate-limit=0
    # is rejected as "Invalid input").
    "${SUDO[@]}" nicctl update qos scheduling \
        --priority "0,$IONIC_ROCE_PRIO,$IONIC_CNP_PRIO" \
        --dwrr "$IONIC_NON_RDMA_BW,$IONIC_ROCE_BW,0" \
        --rate-limit "0,0,$IONIC_CNP_RATE_LIMIT" \
        || { die "set scheduling failed"; return 1; }
    "${SUDO[@]}" nicctl update qos pfc --priority "$IONIC_ROCE_PRIO" --no-drop enable \
        || { die "enable PFC no-drop on priority $IONIC_ROCE_PRIO failed"; return 1; }
    "${SUDO[@]}" nicctl update port --all --admin-state up                     || { die "set admin-state up failed"; return 1; }
    log_ok "PFC / DSCP / scheduling configured; every port is switched on, with PFC pause"
}

ionic_setup_dcqcn() {
    local dev
    for dev in $IONIC_DEVS; do
        "${SUDO[@]}" nicctl update dcqcn -r "$dev" -i "$IONIC_DCQCN_INDEX" \
            --token-bucket-size "$IONIC_DCQCN_TOKEN_BUCKET_SIZE" \
            --ai-rate "$IONIC_DCQCN_AI_RATE" \
            --alpha-update-interval "$IONIC_DCQCN_ALPHA_UPDATE_INTERVAL" \
            --alpha-update-g "$IONIC_DCQCN_ALPHA_UPDATE_G" \
            --initial-alpha-value "$IONIC_DCQCN_INITIAL_ALPHA_VALUE" \
            --rate-increase-byte-count "$IONIC_DCQCN_RATE_INCREASE_BYTE_COUNT" \
            --hai-rate "$IONIC_DCQCN_HAI_RATE" \
            --rate-reduce-monitor-period "$IONIC_DCQCN_RATE_REDUCE_MONITOR_PERIOD" \
            --rate-increase-threshold "$IONIC_DCQCN_RATE_INCREASE_THRESHOLD" \
            --rate-increase-interval "$IONIC_DCQCN_RATE_INCREASE_INTERVAL" \
            --cnp-dscp "$IONIC_CNP_DSCP" \
            || { die "DCQCN setup failed for $dev"; return 1; }
        log_ok "DCQCN configured on $dev"
    done
}

ionic_mori_env_setup() {
    local qos
    qos=$("${SUDO[@]}" nicctl show qos) || { die "nicctl show qos failed"; return 1; }

    local class_type
    class_type=$(echo "$qos" | grep "Classification type" | head -1 | awk '{print $NF}')
    [[ "$class_type" == "DSCP" ]] || { die "classification type is '$class_type', expected 'DSCP'"; return 1; }

    local nd_prio
    nd_prio=$(echo "$qos" | grep "PFC no-drop priorities" | head -1 | awk '{print $NF}')
    [[ -n "$nd_prio" ]] || { die "cannot find PFC no-drop priority"; return 1; }

    local pfc_bitmap
    pfc_bitmap=$(echo "$qos" | grep "PFC priority bitmap" | head -1 | awk '{print $NF}')
    if [[ -z "$pfc_bitmap" || "$pfc_bitmap" == "0x0" ]]; then
        log_warn "PFC not enabled (bitmap=$pfc_bitmap)"
    elif ! (( pfc_bitmap & (1 << nd_prio) )); then
        log_warn "PFC bitmap $pfc_bitmap does not cover priority $nd_prio"
    fi

    local dscp_line nd_dscp
    dscp_line=$(echo "$qos" | grep "DSCP" | grep "==>" | grep -v "bitmap" | grep ": ${nd_prio}$" | head -1)
    nd_dscp=$(echo "$dscp_line" | awk -F': ' '{print $2}' | grep -o '[0-9]*' | head -1)
    [[ -n "$nd_dscp" ]] || { die "cannot find DSCP mapped to no-drop priority $nd_prio"; return 1; }

    local tc=$(( nd_dscp * 4 ))

    export MORI_RDMA_SL="$nd_prio"
    export MORI_RDMA_TC="$tc"

    log_ok "export MORI_RDMA_SL=$MORI_RDMA_SL"
    log_ok "export MORI_RDMA_TC=$MORI_RDMA_TC"
}

# ============================================================================
# bnxt (Broadcom NetXtreme-E) path — independent function set, parallel to the
# ionic_* functions above. Selected by vendor in the run section below.
# ============================================================================

_bnxt_cc_write() {  # <configfs_file> <value>
    local f="$1" v="$2"
    # a dry run has not created the directory, so it lists every file
    [[ -e "$f" ]] || $DRY_RUN || return 0
    echo -n "$v" | sudo tee "$f" >/dev/null 2>&1 || log_warn "bnxt: write $v -> ${f##*/} failed"
}

# Detect the firmware CNP service-profile support (-> 0 or 1). When 1, CNP gets
# its own strict TC2 and the configfs prio/dscp fields are owned by firmware.
_bnxt_cnp_service_type() {  # <ib_dev>
    local info="/sys/kernel/debug/bnxt_re/$1/info" st=""
    [[ -f "$info" ]] && st=$(sudo awk '/fw_service_prof_type_sup/{print $3}' "$info" 2>/dev/null)
    [[ "$st" == "1" ]] && echo 1 || echo 0
}

# Remove any stale dcb app TLVs so a reconfigure doesn't accumulate entries.
_bnxt_dcb_clear_app() {  # <netdev>
    local nd="$1" line sel entry
    while IFS= read -r line; do
        [[ "$line" == *:* ]] || continue
        sel=$(awk '{print $1}' <<<"$line")
        for entry in $(awk '{$1=""; print}' <<<"$line"); do
            sudo dcb app del dev "$nd" "$sel" "$entry" 2>/dev/null
        done
    done < <(sudo dcb app show dev "$nd" 2>/dev/null)
    sudo dcb pfc set dev "$nd" prio-pfc all:off 2>/dev/null
}

# Configure PFC / ETS / DSCP on every bnxt_re port via `dcb`.
bnxt_setup_pfc() {
    command -v dcb &>/dev/null || { die "bnxt devices found but dcb not available"; return 1; }

    local dev ndev cnp_st prio_tc p
    for dev in $BNXT_DEVS; do
        ndev=$(cat "/sys/class/infiniband/$dev/ports/1/gid_attrs/ndevs/0" 2>/dev/null)
        [[ -n "$ndev" ]] || { log_warn "bnxt: no netdev for $dev, skipping"; continue; }
        cnp_st=$(_bnxt_cnp_service_type "$dev")

        # priority -> TC map: ROCE_PRIO -> lossless TC1; with CNP service type,
        # CNP_PRIO -> strict TC2; everything else -> best-effort TC0.
        prio_tc=""
        for p in 0 1 2 3 4 5 6 7; do
            if   [[ "$p" -eq "$ROCE_PRIO" ]];                          then prio_tc+=" $p:1"
            elif [[ "$cnp_st" == "1" && "$p" -eq "$CNP_PRIO" ]];       then prio_tc+=" $p:2"
            else                                                            prio_tc+=" $p:0"
            fi
        done

        # PFC replaces global link pause; clear stale app TLVs before reconfig
        sudo ethtool -A "$ndev" rx off tx off 2>/dev/null
        _bnxt_dcb_clear_app "$ndev"

        if [[ "$cnp_st" == "1" ]]; then
            # 3 TCs preferred; some firmware only accepts the full 8-TC form
            sudo dcb ets set dev "$ndev" tc-tsa 0:ets 1:ets 2:strict tc-bw 0:$NON_RDMA_BW 1:$ROCE_BW prio-tc$prio_tc 2>/dev/null \
                || sudo dcb ets set dev "$ndev" tc-tsa 0:ets 1:ets 2:strict 3:strict 4:strict 5:strict 6:strict 7:strict tc-bw 0:$NON_RDMA_BW 1:$ROCE_BW prio-tc$prio_tc \
                || { die "bnxt: dcb ets failed on $ndev"; return 1; }
        else
            sudo dcb ets set dev "$ndev" tc-tsa 0:ets 1:ets tc-bw 0:$NON_RDMA_BW 1:$ROCE_BW prio-tc$prio_tc \
                || { die "bnxt: dcb ets failed on $ndev"; return 1; }
        fi

        sudo dcb pfc set dev "$ndev" prio-pfc all:off "$ROCE_PRIO":on \
            || { die "bnxt: dcb pfc failed on $ndev"; return 1; }
        # RoCEv2 UDP 4791 and the RoCE DSCP both map to the RoCE priority
        sudo dcb app add dev "$ndev" dgram-port-prio 4791:"$ROCE_PRIO" 2>/dev/null
        sudo dcb app add dev "$ndev" dscp-prio "$ROCE_DSCP":"$ROCE_PRIO" 2>/dev/null
        [[ "$cnp_st" == "1" ]] && sudo dcb app add dev "$ndev" dscp-prio "$CNP_DSCP":"$CNP_PRIO" 2>/dev/null
        log_ok "bnxt PFC/ETS on $dev ($ndev): prio $ROCE_PRIO lossless, DSCP $ROCE_DSCP, bw RoCE/$ROCE_BW non-RDMA/$NON_RDMA_BW, cnp_service_type=$cnp_st"
    done
}

# Enable DCQCN (ECN + congestion control) on every bnxt_re device via configfs,
# and set the default RoCEv2 mode + ToS.
bnxt_setup_dcqcn() {
    local dev cc cnp_st tos=$(( ROCE_DSCP << 2 ))
    for dev in $BNXT_DEVS; do
        cnp_st=$(_bnxt_cnp_service_type "$dev")
        sudo mkdir -p "/sys/kernel/config/bnxt_re/$dev" 2>/dev/null
        cc="/sys/kernel/config/bnxt_re/$dev/ports/1/cc"
        if [[ ! -d "$cc" ]] && ! $DRY_RUN; then
            log_warn "bnxt: configfs cc dir missing for $dev, skipping"
            sudo rmdir "/sys/kernel/config/bnxt_re/$dev" 2>/dev/null
            continue
        fi
        _bnxt_cc_write "$cc/disable_prio_vlan_tx" 0x1     # use DSCP-based PFC
        _bnxt_cc_write "$cc/ecn_marking"          0x1
        _bnxt_cc_write "$cc/ecn_enable"           0x1
        _bnxt_cc_write "$cc/cc_mode"              1       # DCQCN
        # With CNP service type the firmware owns the prio/dscp fields, so only
        # program them ourselves when service type is 0 (matches bnxt_setupcc.sh).
        if [[ "$cnp_st" != "1" ]]; then
            _bnxt_cc_write "$cc/roce_prio"        "$ROCE_PRIO"
            _bnxt_cc_write "$cc/cnp_prio"         "$CNP_PRIO"
            _bnxt_cc_write "$cc/roce_dscp"        "$ROCE_DSCP"
            _bnxt_cc_write "$cc/cnp_dscp"         "$CNP_DSCP"
        fi
        _bnxt_cc_write "$cc/apply"                0x1
        sudo rmdir "/sys/kernel/config/bnxt_re/$dev" 2>/dev/null

        # default RoCEv2 + ToS (bnxt needs this explicitly; ionic does not)
        sudo mkdir -p "/sys/kernel/config/rdma_cm/$dev" 2>/dev/null
        echo "RoCE v2" | sudo tee "/sys/kernel/config/rdma_cm/$dev/ports/1/default_roce_mode" >/dev/null 2>&1
        echo -n "$tos" | sudo tee "/sys/kernel/config/rdma_cm/$dev/ports/1/default_roce_tos"  >/dev/null 2>&1
        sudo rmdir "/sys/kernel/config/rdma_cm/$dev" 2>/dev/null

        log_ok "bnxt DCQCN on $dev: cc_mode=1, ecn on, roce_dscp=$ROCE_DSCP cnp_dscp=$CNP_DSCP, RoCEv2 tos=$tos"
    done
}

# Export MORI_RDMA_SL / MORI_RDMA_TC for the bnxt path (constants — bnxt has no
# nicctl to read back from, so we use the values we just programmed).
bnxt_mori_env_setup() {
    export MORI_RDMA_SL="$ROCE_PRIO"
    export MORI_RDMA_TC="$(( ROCE_DSCP << 2 ))"
    log_ok "export MORI_RDMA_SL=$MORI_RDMA_SL"
    log_ok "export MORI_RDMA_TC=$MORI_RDMA_TC"
}

# ============================================================================
# mlx5 (Mellanox/NVIDIA ConnectX) path — parallel to the ionic_*/bnxt_*
# functions above. Only Ethernet/RoCE ports are touched (query_mlx5_devices).
# ============================================================================

# Configure trust/DSCP/PFC on every mlx5 RoCE port via `mlnx_qos`. TC
# arbitration is left to the NIC's "vendor" algorithm (no bandwidth split);
# only PFC no-drop on the RoCE priority is set up.
mlx5_setup_pfc() {
    command -v mlnx_qos &>/dev/null || { die "mlx5 devices found but mlnx_qos not available"; return 1; }

    local p pfc_bits=""
    for p in 0 1 2 3 4 5 6 7; do
        [[ "$p" -eq "$ROCE_PRIO" ]] && pfc_bits+="1," || pfc_bits+="0,"
    done
    pfc_bits="${pfc_bits%,}"

    local dev eth
    for dev in $MLX5_ROCE_DEVS; do
        eth=$(basename "$(readlink -f "/sys/class/infiniband/$dev/device/net/"* 2>/dev/null)" 2>/dev/null)
        [[ -n "$eth" ]] || { log_warn "mlx5: no netdev for $dev, skipping"; continue; }

        sudo mlnx_qos -i "$eth" --trust=dscp                              &>/dev/null \
            || { die "mlx5: set trust dscp failed on $eth"; return 1; }
        sudo mlnx_qos -i "$eth" --dscp2prio=set,"$ROCE_DSCP","$ROCE_PRIO"  &>/dev/null \
            || { die "mlx5: map DSCP $ROCE_DSCP -> priority $ROCE_PRIO failed on $eth"; return 1; }
        sudo mlnx_qos -i "$eth" --pfc="$pfc_bits"                          &>/dev/null \
            || { die "mlx5: set PFC bitmap failed on $eth"; return 1; }
        sudo mlnx_qos -i "$eth" --tsa=vendor,vendor,vendor,vendor,vendor,vendor,vendor,vendor &>/dev/null \
            || log_warn "mlx5: set vendor TSA failed on $eth (continuing)"

        log_ok "mlx5 PFC/DSCP on $dev ($eth): trust=dscp, DSCP $ROCE_DSCP -> priority $ROCE_PRIO (no-drop), TSA=vendor"
    done
}

# Enable DCQCN on every mlx5 RoCE port via `mlxconfig` (NV config
# ROCE_CC_PRIO_MASK_P1); CNP DSCP and the CC algorithm stay at firmware
# default. NV config needs a firmware reset (mlxfwreset) or reboot to take
# effect — we only warn, since a reset drops the link and can disrupt traffic.
mlx5_setup_dcqcn() {
    command -v mlxconfig &>/dev/null || { die "mlx5 devices found but mlxconfig (NVIDIA MFT) not available"; return 1; }
    command -v mst &>/dev/null && sudo mst start &>/dev/null

    local dev pci mask reset_needed=0
    for dev in $MLX5_ROCE_DEVS; do
        pci=$(basename "$(readlink -f "/sys/class/infiniband/$dev/device")" 2>/dev/null)
        [[ -n "$pci" ]] || { log_warn "mlx5: cannot resolve PCI address for $dev, skipping"; continue; }

        mask=$(sudo mlxconfig -d "$pci" q 2>/dev/null | grep -i "ROCE_CC_PRIO_MASK_P1" | awk '{print $NF}')
        if [[ -n "$mask" && "$mask" != "0" ]]; then
            log_ok "mlx5 DCQCN already enabled on $dev (pci=$pci, ROCE_CC_PRIO_MASK_P1=$mask)"
            continue
        fi

        sudo mlxconfig -d "$pci" -y set ROCE_CC_PRIO_MASK_P1=0xff &>/dev/null \
            || { die "mlx5: mlxconfig set ROCE_CC_PRIO_MASK_P1 failed on $dev (pci=$pci)"; return 1; }
        log_ok "mlx5 DCQCN enabled on $dev (pci=$pci, ROCE_CC_PRIO_MASK_P1=0xff)"
        reset_needed=1
    done

    [[ "$reset_needed" == "1" ]] && \
        log_warn "mlx5: DCQCN NV config changed — run 'mlxfwreset -d <pci> -y reset' (or reboot) to apply"
}

# Export MORI_RDMA_SL / MORI_RDMA_TC for the mlx5 path (constants — same
# rationale as bnxt_mori_env_setup: we just programmed these values ourselves).
mlx5_mori_env_setup() {
    export MORI_RDMA_SL="$ROCE_PRIO"
    export MORI_RDMA_TC="$(( ROCE_DSCP << 2 ))"
    log_ok "export MORI_RDMA_SL=$MORI_RDMA_SL"
    log_ok "export MORI_RDMA_TC=$MORI_RDMA_TC"
}

# --dry-run: the ports `nicctl update port --all` finds, and what changes for each.
ionic_list_ports() {
    local ports dev paths=""
    ports=$("${SUDO[@]}" nicctl show port 2>/dev/null)
    if [[ "$ports" != *"Admin state"* ]]; then
        echo "    not readable (nicctl show port needs root): expect every port to be switched on"
        return
    fi
    # nicctl names a card by a PCI address on the way to its RDMA device, `mori check` by the device
    for dev in $IONIC_DEVS; do
        paths+="$dev $(readlink -f "/sys/class/infiniband/$dev/device")/"$'\n'
    done
    awk -v paths="$paths" '
        function value() { sub(/^[^:]*: */, ""); return $0 }
        function name()  { sub(/^[^(]*\(/, ""); sub(/\).*/, ""); return $0 }
        function rdma(pci,   i, f, devs) {
            for (i = 1; i in path; i++) {
                split(path[i], f, " ")
                if (index(f[2], "/" pci "/")) devs = devs (devs == "" ? "" : ",") f[1]
            }
            return devs == "" ? pci : devs " (" pci ")"
        }
        function show(   change) {
            if (port == "") return
            if (admin != "UP") change = "IS SWITCHED ON"
            if (pause != "PFC" || rx != "enabled" || tx != "enabled")
                change = change (change == "" ? "" : ", ") "gets PFC pause"
            printf "    %s %s  admin %s, pause %s (rx %s, tx %s)  ->  %s\n", nic, port, admin,
                   pause, rx, tx, (change == "" ? "no change" : change)
            port = ""
        }
        BEGIN    { split(paths, path, "\n") }
        /^NIC /  { show(); nic = rdma(name()) }
        /^Port / { show(); port = name(); admin = pause = rx = tx = "?" }
        /^ +Admin state / { admin = value() }
        /^ +Pause type /  { pause = value() }
        /^ +RX pause /    { rx = value() }
        /^ +TX pause /    { tx = value() }
        END { show() }' <<<"$ports"
}

# --dry-run: what the NICs have now, where `mori setup` writes something else.
ionic_list_changes() {
    local now dcqcn known="ROCE device|profile id [0-9]+ not found"
    now=$("${SUDO[@]}" nicctl show dcqcn -i "$IONIC_DCQCN_INDEX" 2>&1
        "${SUDO[@]}" nicctl show qos 2>/dev/null)
    if [[ "$now" != *"Classification type"* || ! "$now" =~ $known ]]; then
        echo "    not readable (nicctl show needs root): unknown what changes"
        return
    fi
    # nicctl's name of a DCQCN value = the value after `mori setup`
    dcqcn="Status=Enabled
DSCP value used for CNP=$IONIC_CNP_DSCP
Rate increase in AI phase=$IONIC_DCQCN_AI_RATE
Rate increase in HAI phase=$IONIC_DCQCN_HAI_RATE
Rate increase byte count=$IONIC_DCQCN_RATE_INCREASE_BYTE_COUNT
Rate increase threshold=$IONIC_DCQCN_RATE_INCREASE_THRESHOLD
Rate increase interval=$IONIC_DCQCN_RATE_INCREASE_INTERVAL
Rate reduce monitor period=$IONIC_DCQCN_RATE_REDUCE_MONITOR_PERIOD
Alpha update G value=$IONIC_DCQCN_ALPHA_UPDATE_G
Alpha update interval=$IONIC_DCQCN_ALPHA_UPDATE_INTERVAL
Initial alpha value=$IONIC_DCQCN_INITIAL_ALPHA_VALUE
Token bucket size=$IONIC_DCQCN_TOKEN_BUCKET_SIZE"
    awk -v devs="$(echo $IONIC_DEVS)" -v dcqcn="$dcqcn" \
        -v rd="$IONIC_ROCE_DSCP" -v rp="$IONIC_ROCE_PRIO" -v rbw="$IONIC_ROCE_BW" \
        -v cd="$IONIC_CNP_DSCP" -v cp="$IONIC_CNP_PRIO" -v climit="$IONIC_CNP_RATE_LIMIT" '
        function value() { sub(/^[^:]*: */, ""); return $0 }
        # "48 -> 46", with the NICs that have the 48 unless all do; "" where nothing changes
        function change(kind, key, new, unset,   i, n, v, all, old, nics, many, out) {
            for (i = 1; i <= last; i++) if (is[i] == kind) {
                all++
                v = ((i, key) in now) ? now[i, key] : unset
                if (v "" == new "") continue
                if (!(v in many)) old[++n] = v
                nics[v] = nics[v] (many[v]++ ? ", " : "") nic[i]
            }
            for (i = 1; i <= n; i++)
                out = out (i > 1 ? "; " : "") old[i] (many[old[i]] < all ? " (" nics[old[i]] ")" : "")
            return n ? out " -> " new : ""
        }
        function show(name, text) {
            if (text == "") return
            printf "    %-32s  %s\n", name, text
            some = 1
        }
        # now[k, name]: k is an RDMA device for the DCQCN values, a port for the QoS
        BEGIN {
            last = split(devs, nic, " ")
            for (i = 1; i <= last; i++) { is[i] = "dcqcn"; at[nic[i]] = i }
        }
        /^NIC /         { sub(/^[^(]*\(/, ""); sub(/\).*/, ""); pci = $0; next }
        /^ROCE device / { card[pci] = value(); k = at[card[pci]]; next }
        /^Port /        { k = ++last; is[k] = "qos"; nic[k] = pci in card ? card[pci] : pci; next }
        /^ +DSCP +:/ {
            prio = $NF; sub(/ *==>.*/, "")
            for (n = split(value(), part, /, */); n > 0; n--) {
                split(part[n] "-" part[n], ends, "-")
                for (d = ends[1]; d <= ends[2]; d++) now[k, "DSCP " d] = prio
            }
            next
        }
        /^ +[0-7] +[A-Za-z]+ / {
            now[k, "priority " $1] = $2 == "DWRR" ? "DWRR " $3 " %" : "strict " $4 " Gb/s"
        }
        /^ +[A-Z].* : / { name = $0; gsub(/^ +| *:.*/, "", name); now[k, name] = value() }
        END {
            show("classification", change("qos", "Classification type", "DSCP", "unknown"))
            for (d = 0; d <= 64; d++) {  # neighbours that change alike in one line
                text = d < 64 ? change("qos", "DSCP " d, d == cd ? cp : d == rd ? rp : 0, "none") : ""
                if (text == was) continue
                if (was != "") {
                    if (!(was in list)) order[++m] = was
                    list[was] = list[was] (list[was] == "" ? "" : ", ") from (from < d - 1 ? "-" (d - 1) : "")
                }
                was = text; from = d
            }
            for (i = 1; i <= m; i++) show("priority of DSCP " list[order[i]], order[i])
            for (p = 0; p < 8; p++)
                show("bandwidth of priority " p, change("qos", "priority " p, p == 0 ? \
                    "DWRR " (100 - rbw) " %" : p == rp ? "DWRR " rbw " %" : p == cp ? \
                    "strict " climit " Gb/s" : "unused", "unused"))
            show("PFC no-drop priority", change("qos", "PFC no-drop priorities", rp, "none"))
            show("PFC bitmap", change("qos", "PFC priority bitmap", sprintf("0x%x", 2 ^ rp), "none"))
            n = split(dcqcn, row, "\n")
            for (i = 1; i <= n; i++) {
                split(row[i], f, "=")
                name = "DCQCN " tolower(substr(f[1], 1, 1)) substr(f[1], 2)
                if (f[1] == "Status") name = "DCQCN"
                if (f[1] ~ /CNP/) name = "CNP DSCP"
                show(name, change("dcqcn", f[1], f[2], "none"))
            }
            if (!some) print "    none: the NICs have these values already"
        }' <<<"$now"
}

# --dry-run: what is about to change and where, for a person to check against the switch.
# The commands follow; they are the ones the functions above would run.
preview_header() {
    local name devs left="" prio="$ROCE_PRIO" dscp="$ROCE_DSCP"
    for name in ionic bnxt mlx5; do
        case "$name" in
            ionic) devs=$IONIC_DEVS ;; bnxt) devs=$BNXT_DEVS ;; *) devs=$MLX5_ROCE_DEVS ;;
        esac
        [[ "$name" == "$SETUP_VENDOR" || -z "$devs" ]] || left+=" $(echo $devs)"
    done
    case "$SETUP_VENDOR" in
        ionic) devs=$IONIC_DEVS prio="$IONIC_ROCE_PRIO" dscp="$IONIC_ROCE_DSCP" ;;
        bnxt)  devs=$BNXT_DEVS ;;
        *)     devs=$MLX5_ROCE_DEVS ;;
    esac

    echo "mori setup --dry-run on $(hostname): nothing is changed. \`mori setup\` would do this."
    echo
    echo "Vendor: $SETUP_VENDOR, the one with the most RDMA devices here. All $SETUP_COUNT of them are configured:"
    echo "    $(echo $devs)"
    [[ -z "$left" ]] || echo "    left as they are:$left"
    echo
    case "$SETUP_VENDOR" in
    ionic)
        echo "Values, from ${CONFIG_FROM:-$MORI_CONFIG_PATH}:"
        echo "    RoCE   DSCP $IONIC_ROCE_DSCP -> priority $IONIC_ROCE_PRIO, lossless (PFC), $IONIC_ROCE_BW % of the bandwidth"
        echo "    CNP    DSCP $IONIC_CNP_DSCP -> priority $IONIC_CNP_PRIO, strict, at most $IONIC_CNP_RATE_LIMIT Gb/s"
        echo "    other  every other DSCP -> priority 0, $IONIC_NON_RDMA_BW % of the bandwidth"
        echo "    DCQCN  profile $IONIC_DCQCN_INDEX of each device; its parameters are in the commands"
        echo
        echo "Changes in the values (now -> after):"
        ionic_list_changes
        echo
        echo "Ports of every AINIC, each switched on and set to PFC pause:"
        ionic_list_ports
        ;;
    bnxt)
        echo "Values, built in (mori.conf is for AINIC only):"
        echo "    RoCE   DSCP $ROCE_DSCP and UDP port 4791 -> priority $ROCE_PRIO, lossless (PFC), $ROCE_BW % of the bandwidth"
        echo "    CNP    DSCP $CNP_DSCP, priority $CNP_PRIO"
        echo "    other  $NON_RDMA_BW % of the bandwidth; link pause is switched off"
        echo "    DCQCN  on, with ECN; RoCE v2 with ToS $(( ROCE_DSCP << 2 )) by default"
        ;;
    *)
        echo "Values, built in (mori.conf is for AINIC only):"
        echo "    RoCE   trust DSCP; DSCP $ROCE_DSCP -> priority $ROCE_PRIO, lossless (PFC)"
        echo "    DCQCN  on for every priority where it is off: takes a firmware reset or a reboot"
        ;;
    esac
    [[ "$SETUP_VENDOR" == ionic ]] || echo "    not compared with what the NICs have now: AINIC only"
    echo
    echo "A job then has to set MORI_RDMA_SL=$prio MORI_RDMA_TC=$(( dscp * 4 )) itself."
    echo "The switch must keep DSCP $dscp / priority $prio lossless too: that cannot be read from this host."
    echo
    if [[ "$SETUP_VENDOR" == ionic ]]; then
        echo "Commands, in this order. They reset the QoS first: a job that runs meanwhile has no"
        echo "lossless class until they are done."
    else
        echo "Commands, in this order:"
    fi
}

# Dispatch by vendor.
SETUP_FAILED=0
if $DRY_RUN; then
    if [[ -n "$SETUP_VENDOR" ]]; then
        preview_header
        case "$SETUP_VENDOR" in
            # not ionic_mori_env_setup: nothing was written that it could read back. The
            # reset ends with an [OK] of its own.
            ionic) ionic_reset_qos >/dev/null && ionic_setup_pfc && ionic_setup_dcqcn ;;
            bnxt)  bnxt_setup_pfc && bnxt_setup_dcqcn ;;
            *)     mlx5_setup_pfc && mlx5_setup_dcqcn ;;
        esac || { die "the list is incomplete: \`mori setup\` would stop here"; exit 1; }
        echo
        echo "Nothing was changed."
    else
        echo "No ionic, bnxt or mlx5 RoCE device here: \`mori setup\` would change nothing."
    fi
    exit 0
elif [[ "$SETUP_VENDOR" == bnxt ]]; then
    bnxt_setup_pfc  && bnxt_setup_dcqcn  && bnxt_mori_env_setup || SETUP_FAILED=1
elif [[ "$SETUP_VENDOR" == ionic ]]; then
    log_warn "resetting existing Ionic QoS before applying $MORI_CONFIG_PATH"
    ionic_reset_qos || { die "Ionic QoS reset failed"; return 1 2>/dev/null || exit 1; }
    ionic_setup_pfc && ionic_setup_dcqcn && ionic_mori_env_setup || SETUP_FAILED=1
elif [[ "$SETUP_VENDOR" == mlx5 ]]; then
    mlx5_setup_pfc  && mlx5_setup_dcqcn  && mlx5_mori_env_setup || SETUP_FAILED=1
else
    log_warn "no ionic, bnxt, or mlx5 RoCE devices found"
fi

unset -f ionic_setup_pfc ionic_setup_dcqcn ionic_mori_env_setup \
         bnxt_setup_pfc bnxt_setup_dcqcn bnxt_mori_env_setup \
         mlx5_setup_pfc mlx5_setup_dcqcn mlx5_mori_env_setup \
         _bnxt_cc_write _bnxt_cnp_service_type _bnxt_dcb_clear_app \
         _validate_uint_range _load_ionic_config \
         ib_pci_vendor query_by_vendor query_ionic_devices query_bnxt_devices query_mlx5_devices \
         ionic_list_ports ionic_list_changes preview_header log_ok log_warn die
unset IONIC_VENDOR_ID BNXT_VENDOR_ID MLX_VENDOR_ID IONIC_DEVS BNXT_DEVS MLX5_ROCE_DEVS \
      IONIC_ROCE_PRIO IONIC_ROCE_DSCP IONIC_CNP_PRIO IONIC_CNP_DSCP \
      IONIC_ROCE_BW IONIC_NON_RDMA_BW IONIC_CNP_RATE_LIMIT IONIC_DCQCN_INDEX \
      IONIC_DCQCN_TOKEN_BUCKET_SIZE IONIC_DCQCN_AI_RATE IONIC_DCQCN_ALPHA_UPDATE_INTERVAL \
      IONIC_DCQCN_ALPHA_UPDATE_G IONIC_DCQCN_INITIAL_ALPHA_VALUE \
      IONIC_DCQCN_RATE_INCREASE_BYTE_COUNT IONIC_DCQCN_HAI_RATE \
      IONIC_DCQCN_RATE_REDUCE_MONITOR_PERIOD IONIC_DCQCN_RATE_INCREASE_THRESHOLD \
      IONIC_DCQCN_RATE_INCREASE_INTERVAL \
      SCRIPT_DIR DEFAULT_CONFIG MORI_CONFIG_PATH SUDO GREEN RED YELLOW NC \
      SETUP_VENDOR SETUP_COUNT _nv _n DRY_RUN

if (( SETUP_FAILED )); then
    unset SETUP_FAILED
    echo "[FAIL] NIC setup did not complete; the QoS may be partly configured" >&2
    return 1 2>/dev/null || exit 1
fi
unset SETUP_FAILED
