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
"""Rank-local startup configuration. No torch, drivers or I/O on the DRAM path."""

import os
from functools import partial


def select_backend(backend, ssd_backend=None):
    if backend == "dram" and ssd_backend is None:
        return "dram"
    if backend == "ssd":
        if ssd_backend is None:
            return "io_uring"
        if ssd_backend in ("io_uring", "mflashkv"):
            return ssd_backend
    raise ValueError("expected dram, or ssd with io_uring or mflashkv")


def worker_backends(layers, environ=None):
    """Return physical-layer overrides. An empty result keeps the native factories."""
    env = os.environ if environ is None else environ
    name = select_backend(
        env.get("MORI_UMBP_BACKEND", "dram"), env.get("MORI_UMBP_SSD_BACKEND")
    )
    if name == "dram":
        return {}
    return {layer: ("ssd", {"ssd_backend": name}) for layer in layers}


def refill_factories(layers, *, rank, max_requests, max_ctas, tile_kib, backends=None):
    """Map arena indices to constructors. The caller supplies ordered physical IDs."""
    from .page_refill import open_refill

    layers = tuple(layers)
    if len(set(layers)) != len(layers) or any(
        type(i) is not int or i < 0 for i in layers
    ):
        raise ValueError("expected distinct physical layer ids")
    if backends is None:
        backends = worker_backends(layers)
    factories = {}
    drives = {}
    for layer, (backend, options) in backends.items():
        if type(layer) is not int or layer not in layers:
            raise ValueError("unknown cold layer")
        opts = dict(options or {})
        kind = select_backend(backend, opts.pop("ssd_backend", None))
        if kind == "dram":
            opts = {"max_ctas": max_ctas, "tile_kib": tile_kib, **opts}
        elif opts or tile_kib != 4:
            raise ValueError("SSD requires tiled pages and worker-owned resources")
        else:
            drives.setdefault(kind, []).append(layer)
            continue
        factories[layers.index(layer)] = partial(
            open_refill,
            backend=backend,
            rank=rank,
            layer=layer,
            max_requests=max_requests,
            options=opts,
        )
    if drives:
        from .ssd_pages import WorkerStorage

        for name, physical in drives.items():
            worker = WorkerStorage(name, rank, sorted(physical), max_requests)
            for layer in physical:
                factories[layers.index(layer)] = partial(worker.bind, layer)
    return factories


def prepare_planner(main, tail, workspaces):
    """Register the compact planner's (pair buffer, mutable flags) views once."""
    from .page_refill import MappedPages

    if any(type(x) is not MappedPages or x.tile_kib != 4 for x in tail):
        raise ValueError("mutable tails must stay on tiled DRAM")
    bindings = None
    for transport in main:
        if type(transport) is MappedPages and transport.tile_kib == 4:
            continue
        from .ssd_pages import SSDPages

        if type(transport) is not SSDPages:
            raise ValueError("unsupported compact transport")
        if bindings is None:
            bindings = {}
            for pairs, flags in workspaces:
                ptr = pairs.data_ptr()
                if not ptr or ptr in bindings or flags is None:
                    raise ValueError("invalid or aliased planner workspace")
                bindings[ptr] = flags
        transport.bind_workspaces(bindings)
