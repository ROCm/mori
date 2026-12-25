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
"""Host op-layer of the gfx1250 GEMM + all-reduce for any M: one object that routes
each call by its rows to the decode op or the prefill op. See ``README.md``."""

from __future__ import annotations

import torch

from .decode_layout import DEFAULT_CONFIGS as DECODE_CONFIGS
from .decode_layout import DecodeConfig, decode_window_layout
from .layout import GemmConfig

#: The largest M the decode op serves; larger calls go to the prefill op. Measured
#: for ``[M, 2048] x [5120, 2048]`` on gfx1250; measure on the target before changing it.
DEFAULT_CROSSOVER = 768


def padded_rows(m: int, crossover: int, granule: int) -> int:
    """The rows a call with ``m`` logical rows takes: ``m`` up to ``crossover`` (the
    decode op takes any row count), else ``m`` rounded up to whole ``granule``-row
    groups (the prefill op's)."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    return m if m <= crossover else -(-m // granule) * granule


def fitting_crossover(
    crossover: int,
    m_max: int,
    world_size: int,
    n: int,
    configs: dict[int, DecodeConfig],
    cus: int | None,
) -> int:
    """``crossover``, when the decode op for its calls (up to ``min(m_max, crossover)``
    rows) launches no more workgroups than ``cus`` compute units hold at once (the op
    needs its grid resident); else the largest decode bucket below that whose launch
    they hold. ``cus`` None (no device to ask): ``crossover``."""
    top = min(m_max, crossover)

    def fits(m: int) -> bool:
        return decode_window_layout(world_size, m, n, configs).max_wg <= cus

    if cus is None or fits(top):
        return crossover
    for b in sorted(configs, reverse=True):
        if b < top and fits(b):
            return b
    raise ValueError(
        f"the decode op launches more workgroups than the device's {cus} compute units "
        "hold at once in every bucket: pass decode_configs with larger tiles"
    )


class GemmAllReduceAutoGfx1250Op:
    """``out = all_reduce(a @ w.T)`` over the communicator's ranks, on gfx1250, for
    any ``m`` up to ``m_max``: calls of up to ``crossover`` rows go to
    :class:`GemmAllReduceDecodeGfx1250Op`, larger ones to
    :class:`GemmAllReduceGfx1250Op`. Without a ``crossover`` the op takes
    ``DEFAULT_CROSSOVER`` or, where the decode op's launch for it would not be resident
    at once on the device (a wide ``n``), the largest decode bucket below it whose launch
    is (``fitting_crossover``); a given ``crossover`` that does not fit is refused.

    Operands per rank, as both ops take them (one weight preparation serves both):

    ``a``        ``[padded_m(m), k]`` float8 e4m3, row major
    ``a_scale``  ``[padded_m(m), k/32]`` ue8m0 (uint8 or float8_e8m0fnu), row major
    ``w``        ``[n, k]`` float8 e4m3 through :func:`preshuffle_weight`
    ``w_scale``  ``[pad32(n), k/32]`` ue8m0 through :func:`preshuffle_w_scale`

    :meth:`padded_m` is ``m`` itself up to the crossover and the prefill op's whole
    row groups above it: pad the activation to it before quantising (the added rows
    give zero rows) and keep the first ``m`` rows of the result. A call routes on
    ``a.shape[0]`` and returns the routed op's result, a view of that op's window
    that its next call overwrites. Each op keeps its own window, the decode op's
    sized for ``crossover`` rows. Launches go to the current stream; calls to both
    ops can be captured in one graph. One instance must not be used concurrently.
    """

    def __init__(
        self,
        comm,
        *,
        n: int,
        k: int,
        m_max: int,
        crossover: int | None = None,
        decode_configs: dict[int, DecodeConfig] | None = None,
        prefill_config: GemmConfig | None = None,
    ):
        # the ops load FlyDSL: import them here, so the module's helpers import
        # without it (as the package's layout helpers do)
        from .decode import GemmAllReduceDecodeGfx1250Op
        from .op import GemmAllReduceGfx1250Op

        self._closed = True  # so a failed constructor leaves close() a no-op
        self.decode = self.prefill = None
        if crossover is not None and crossover < 1:
            raise ValueError(f"crossover must be >= 1, got {crossover}")
        if m_max < 1:
            raise ValueError(f"m_max must be >= 1, got {m_max}")
        self.comm = comm
        self.world_size, self.rank = comm.nranks, comm.rank
        self.n, self.k = n, k
        cus = None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            cus = props.multi_processor_count
        fit = fitting_crossover(
            crossover or DEFAULT_CROSSOVER,
            m_max,
            self.world_size,
            n,
            dict(decode_configs or DECODE_CONFIGS),
            cus,
        )
        if crossover is not None and fit != crossover:
            raise ValueError(
                f"crossover={crossover}: the decode op for calls of up to "
                f"{min(m_max, crossover)} rows launches more workgroups than the device "
                f"holds at once (its grid must be resident): lower crossover (at most "
                f"{fit}) or pass decode_configs with larger tiles"
            )
        crossover = fit
        self.crossover = crossover
        cfg = prefill_config or GemmConfig()
        self._granule = cfg.tile_m * cfg.cluster_m
        self.m_max = padded_rows(m_max, crossover, self._granule)
        try:
            self.decode = GemmAllReduceDecodeGfx1250Op(
                comm, n=n, k=k, m_max=min(m_max, crossover), configs=decode_configs
            )
            if m_max > crossover:
                self.prefill = GemmAllReduceGfx1250Op(
                    comm, n=n, k=k, m_max=self.m_max, config=cfg
                )
        except Exception:
            self._closed = False
            self.close()
            raise
        self._closed = False

    def padded_m(self, m: int) -> int:
        """Rows a call with ``m`` logical rows must be padded to."""
        return padded_rows(m, self.crossover, self._granule)

    def route(self, m: int):
        """The op a call with ``m`` (padded) rows goes to."""
        if m > self.m_max:
            raise ValueError(f"m={m} exceeds m_max={self.m_max}")
        return self.decode if m <= self.crossover else self.prefill

    def __call__(self, a, a_scale, w, w_scale) -> torch.Tensor:
        op = self.decode if a.shape[0] <= self.crossover else self.prefill
        if op is None:
            raise ValueError(f"m={a.shape[0]} exceeds m_max={self.m_max}")
        return op(a, a_scale, w, w_scale)

    def output(self, m: int) -> torch.Tensor:
        """The ``[m, n]`` result of the last call that went to ``m``'s op."""
        return self.route(self.padded_m(m)).output(m)

    def close(self) -> None:
        """Release both ops' windows. Idempotent.

        Synchronise first if a call may still be in flight. The communicator
        stays the caller's.
        """
        if self._closed:
            return
        self._closed = True
        for op in (self.decode, self.prefill):
            if op is not None:
                op.close()

    def __enter__(self) -> GemmAllReduceAutoGfx1250Op:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
