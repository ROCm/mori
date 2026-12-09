#!/bin/bash
# Build libmori_cco_device.bc ahead of time: the cco device bitcode that FlyDSL
# and Triton kernels link. One bitcode per GPU arch serves every NIC and both
# code object versions (python/mori/cco/device/bitcode.py).
#
# The same command line as `python -m mori.cco.device.aot`, run from a checkout:
# it needs hipcc, but no installed mori, no GPU and no NIC.
#
#   bash tools/build_cco_bitcode.sh --arch gfx942 gfx950 gfx1250
#   bash tools/build_cco_bitcode.sh --arch gfx950 --out /opt/mori-cco
#                                   # then export MORI_CCO_AOT_DIR=/opt/mori-cco
#   bash tools/build_cco_bitcode.sh --arch gfx950 --rocm-path /opt/rocm-7.2.4
#
# Without --out the build goes to python/mori/cco/device/aot/ in this checkout,
# where a wheel built with MORI_CCO_AOT_ARCHS picks it up. PYTHON selects the
# interpreter (default python3).

set -e

MORI_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
exec "${PYTHON:-python3}" - "$MORI_DIR" "$@" <<'LOADER'
import importlib.util
import sys

repo = sys.argv.pop(1)
sys.path.insert(0, repo + "/python")  # mori.jit only: the extension is not needed
spec = importlib.util.spec_from_file_location(
    "_mori_cco_bitcode", repo + "/python/mori/cco/device/bitcode.py"
)
bitcode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bitcode)
sys.exit(bitcode.main(sys.argv[1:]))
LOADER
