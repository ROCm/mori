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
# SPDX-License-Identifier: MIT
"""Logical sparse KV placement for a rank-local, ordered decode worker.

The engine supplies physical layer ids and tensor geometry, never controller
addresses. A native owner must separately provision and reserve each queue.
No discovery, mounting or raw device setup takes place in this module.
"""

import json
import os
import stat


def _int(n, lo, hi):
    return type(n) is int and lo <= n <= hi


def _keys(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate configuration key")
        result[k] = v
    return result


def _lease(rank):
    """Keep the private per-rank manifest locked for the full queue lifetime."""
    import fcntl

    name = os.environ.get("MORI_MFLASHKV_GRANTS", "").replace("{rank}", str(rank))
    if not os.path.isabs(name) or os.path.realpath(name) != name:
        raise PermissionError(
            "worker needs an absolute, resolved private grant manifest"
        )
    fd = os.open(name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) not in (0o400, 0o600)
            or info.st_nlink != 1
            or not 0 < info.st_size <= 65536
        ):
            raise PermissionError("expected an owner-only regular manifest")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = os.read(fd, info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError("manifest changed")
        return fd, json.loads(data.decode("utf8"), object_pairs_hook=_keys)
    except BaseException:
        os.close(fd)
        raise


def _validate(doc, rank, device, groups, pages, grant_type):
    expected = {"schema", "rank", "device", "writable", "lanes"}
    if (
        type(doc) is not dict
        or set(doc) != expected
        or not _int(doc["schema"], 1, 1)
        or not _int(doc["rank"], rank, rank)
        or type(doc["device"]) is not str
        or doc["device"] != str(device)
        or doc["writable"] is not True
        or type(doc["lanes"]) is not dict
        or set(doc["lanes"]) != set(map(str, groups))
    ):
        raise PermissionError("worker identity or lane grant mismatch")
    grants = {}
    fields = {"target", "target_index", "queue_id", "first_block", "block_count"}
    for lane, layers in groups.items():
        entry = doc["lanes"][str(lane)]
        if (
            type(entry) is not dict
            or set(entry) != fields | {"layers"}
            or entry["layers"] != layers
            or not all(type(i) is int for i in entry["layers"])
        ):
            raise PermissionError("wrong physical layer assignment")
        grant = grant_type(**{k: entry[k] for k in fields})
        grant.options(pages * 4 * len(layers))
        if "\0" in grant.target or not grant.target.strip():
            raise PermissionError("invalid target")
        for other in grants.values():
            grant.check_disjoint(other)
        grants[lane] = grant
    return grants
