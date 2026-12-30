# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""UMBP (Unified Memory/Bandwidth Pool) Python bindings via mori."""
import os
import stat
from pathlib import Path


def _configure_packaged_binary(env_var: str, filename: str) -> None:
    if os.environ.get(env_var):
        return

    path = Path(__file__).resolve().parents[1] / filename
    if not path.is_file():
        return

    try:
        mode = path.stat().st_mode
        exec_bits = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        if (mode & exec_bits) != exec_bits:
            path.chmod(mode | exec_bits)
    except OSError:
        # A read-only installation may already allow the current user to execute it.
        pass

    if os.access(path, os.X_OK):
        os.environ[env_var] = str(path)


_configure_packaged_binary("UMBP_SPDK_PROXY_BIN", "spdk_proxy")
_configure_packaged_binary("UMBP_MASTER_BIN", "umbp_master")
_configure_packaged_binary("UMBP_STANDALONE_BIN", "umbp_standalone_server")

from mori.cpp import _load_umbp

# Says why when UMBP's module cannot load; the names below would only say "cannot import".
_load_umbp()

from mori.cpp import (  # noqa: E402
    CacheRemoteAdmission,
    KvBlockMetadata,
    KvIndexerConfig,
    TransferCompletionUnknown,
    UMBPClient,
    UMBPConfig,
    UMBPSimConfig,
    UMBPCopyPipelineConfig,
    UMBPDeploymentMode,
    UMBPDistributedConfig,
    UMBPDramConfig,
    UMBPDurabilityMode,
    UMBPHbmConfig,
    UMBPHostBufferBacking,
    UMBPHostBufferHandle,
    UMBPHostMemAllocator,
    UMBPIoBackend,
    UMBPIoConfig,
    UMBPMedium,
    UMBPCacheRemoteRangeFetches,
    UMBPRole,
    UMBPStandaloneProcessConfig,
    UMBPSsdConfig,
    UMBPEvictionConfig,
    UMBPDurabilityConfig,
    UMBPTierType,
    UMBPExternalKvMatch,
    UMBPExternalKvHitCountEntry,
)

__all__ = [
    "CacheRemoteAdmission",
    "KvBlockMetadata",
    "KvIndexerConfig",
    "TransferCompletionUnknown",
    "UMBPClient",
    "UMBPConfig",
    "UMBPSimConfig",
    "UMBPCopyPipelineConfig",
    "UMBPDeploymentMode",
    "UMBPDistributedConfig",
    "UMBPDramConfig",
    "UMBPDurabilityConfig",
    "UMBPDurabilityMode",
    "UMBPHbmConfig",
    "UMBPHostBufferBacking",
    "UMBPHostBufferHandle",
    "UMBPHostMemAllocator",
    "UMBPIoBackend",
    "UMBPIoConfig",
    "UMBPMedium",
    "UMBPCacheRemoteRangeFetches",
    "UMBPRole",
    "UMBPStandaloneProcessConfig",
    "UMBPSsdConfig",
    "UMBPEvictionConfig",
    "UMBPTierType",
    "UMBPExternalKvMatch",
    "UMBPExternalKvHitCountEntry",
]
