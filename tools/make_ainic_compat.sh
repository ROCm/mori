#!/bin/bash
# Make the host's AINIC userspace provider (libionic) loadable in this image.
#
# Usage (inside the image the provider is for):
#   make_ainic_compat.sh <ainic-deb-repo> <out-dir>
#   e.g. podman run --rm -v /opt/amd/ainic/deb-repo:/opt/amd/ainic/deb-repo:ro \
#          -v $PWD:$PWD -w $PWD rocm/mori:ci-py3.10 \
#          bash tools/make_ainic_compat.sh /opt/amd/ainic/deb-repo $PWD/_ionic_compat
#
# docker/ci_run.sh normally mounts the host's libibverbs and libionic into the
# container, which needs the host's glibc. An image older than the host
# (ubuntu22.04 on an ubuntu24.04 host) cannot load them, and the public AINIC
# repo only has older libionic builds for it, whose event-mode CQ does not work
# with a newer host driver. This takes the libionic1 .deb the host was installed
# from instead and, if the image's glibc lacks a version it needs, provides the
# missing C23 strto* functions from a small shim library and marks those version
# needs weak. Any other missing glibc symbol is an error.
#
# Writes <out-dir>/libionic.so.1 and, when a shim is needed, libionic_glibc.so;
# ci_run.sh mounts them with MORI_CI_IONIC_COMPAT_DIR=<out-dir>.

set -euo pipefail

REPO=${1:?usage: make_ainic_compat.sh <ainic-deb-repo> <out-dir>}
OUT=${2:?usage: make_ainic_compat.sh <ainic-deb-repo> <out-dir>}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

DEB=$(ls "$REPO"/libionic1_*.deb 2>/dev/null | sort -V | tail -n1)
[[ -n "$DEB" ]] || { echo "no libionic1_*.deb in $REPO" >&2; exit 1; }
dpkg-deb -x "$DEB" "$WORK/deb"
LIB=$(ls "$WORK"/deb/usr/lib/x86_64-linux-gnu/libionic.so.1.* | head -n1)
cp "$LIB" "$WORK/libionic.so.1"
echo "[make_ainic_compat] $(basename "$DEB")"

LIBC=$(ldconfig -p | awk '$1 == "libc.so.6" && /x86-64/ {print $NF; exit}')
have_versions=$(objdump -T "$LIBC" | grep -oE 'GLIBC_[0-9.]+' | sort -u)
# Version needs libionic has against libc.so.6 that this glibc does not define.
missing=$(objdump -T "$WORK/libionic.so.1" | grep -oE '\(GLIBC_[0-9.]+\)' | tr -d '()' | sort -u \
          | grep -vxF "$have_versions" || true)

if [[ -n "$missing" ]]; then
    shims=""
    map=""
    for ver in $missing; do
        syms=$(objdump -T "$WORK/libionic.so.1" | awk -v v="($ver)" 'NF >= 2 && $(NF-1) == v {print $NF}')
        for sym in $syms; do
            case "$sym" in
                __isoc23_strtol | __isoc23_strtoul | __isoc23_strtoll | __isoc23_strtoull) ;;
                *) echo "[make_ainic_compat] $sym@$ver has no shim" >&2; exit 1 ;;
            esac
            base=${sym#__isoc23_}
            ret=$(case $base in strtol) echo long ;; strtoul) echo "unsigned long" ;;
                  strtoll) echo "long long" ;; strtoull) echo "unsigned long long" ;; esac)
            shims+="$ret $sym(const char *s, char **e, int b) { return $base(s, e, b); }"$'\n'
        done
        map+="$ver { global: $(echo $syms | sed 's/ /; /g'); };"$'\n'
        echo "[make_ainic_compat] shimming $ver: $syms"
    done
    { echo '#include <stdlib.h>'; printf '%s' "$shims"; } > "$WORK/shim.c"
    # The last node takes the local catch-all.
    printf '%s' "$map" | sed '$ s/};$/ local: *; };/' > "$WORK/shim.map"
    gcc -O2 -fPIC -shared -o "$WORK/libionic_glibc.so" -Wl,-soname,libionic_glibc.so \
        -Wl,--version-script="$WORK/shim.map" "$WORK/shim.c"

    command -v patchelf >/dev/null || pip install -q patchelf
    patchelf --add-needed libionic_glibc.so "$WORK/libionic.so.1"

    # Mark the missing libc.so.6 version needs weak, so ld.so does not reject
    # the library for them; the shim then defines the symbols.
    python3 - "$WORK/libionic.so.1" $missing <<'EOF'
import struct
import sys

VER_FLG_WEAK = 0x2
path, versions = sys.argv[1], set(sys.argv[2:])
data = bytearray(open(path, "rb").read())
shoff, = struct.unpack_from("<Q", data, 0x28)
shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
verneed = next(s for s in shdrs if s[1] == 0x6FFFFFFE)  # SHT_GNU_verneed
dynstr = shdrs[verneed[6]][4]


def name(off):
    start = dynstr + off
    return data[start:data.index(b"\0", start)].decode()


done = set()
off = verneed[4]
while True:
    _, cnt, file_, aux, nxt = struct.unpack_from("<HHIII", data, off)
    a = off + aux
    for _ in range(cnt):
        _, flags, _, vname, anxt = struct.unpack_from("<IHHII", data, a)
        if name(file_) == "libc.so.6" and name(vname) in versions:
            struct.pack_into("<H", data, a + 4, flags | VER_FLG_WEAK)
            done.add(name(vname))
        if not anxt:
            break
        a += anxt
    if not nxt:
        break
    off += nxt
if done != versions:
    sys.exit(f"version needs not found: {sorted(versions - done)}")
open(path, "wb").write(bytes(data))
EOF
fi

mkdir -p "$OUT"
rm -f "$OUT"/libionic*.so*
cp "$WORK"/libionic.so.1 "$OUT/"
[[ -f "$WORK/libionic_glibc.so" ]] && cp "$WORK/libionic_glibc.so" "$OUT/"
echo "[make_ainic_compat] wrote $(ls "$OUT" | tr '\n' ' ')to $OUT"
