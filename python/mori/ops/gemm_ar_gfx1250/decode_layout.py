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
"""Configs, buckets and the window layout of the gfx1250 decode GEMM + all-reduce.

Pure Python, no GPU: shared by the op (``decode.py``) and the host-only tests.

**Buckets.** The op picks its GEMM build by M: the config of the smallest bucket
whose bound is at least M. A config is one build of the vendored synchronous WMMA
kernel (``_gemm_decode.py``); M is a run-time value inside a bucket.

**The exchange.** Every workgroup sends the valid rows of its C tile to every
peer as 16-byte lines, each carrying 4 bf16 values and the call's flag twice, so a
tile of ``tile_m x tile_n`` values needs ``tile_m * tile_n * 4`` bytes of inbox.
Rank ``r``'s window holds, per sender ``s`` and bank ``b`` (the flag's parity), one
region per workgroup index: ``inbox + ((s * 2 + b) * max_wg + g) * region_bytes``.
A workgroup's counter (``counters + 4 * g``) holds the flag of its last call.
"""

from __future__ import annotations

from dataclasses import dataclass

#: World sizes the exchange is built for.
WORLD_SIZES = (2, 4, 8)
#: Scale block along K of the mxfp8 operands.
SCALE_BLOCK_K = 32
#: bf16 output.
OUT_BYTES = 2
#: Inbox bytes per output value: a 16-byte line carries 4 bf16 values.
LINE_BYTES_PER_VALUE = 4
#: Alignment of every window region.
REGION_ALIGN = 4096
#: Bytes between two flags of the flag format (one cache line each).
FLAG_STRIDE = 128


@dataclass(frozen=True)
class DecodeConfig:
    """One build of the decode GEMM: a ``tile_m x tile_n x tile_k`` tile computed by
    ``m_warp x n_warp`` waves, ``num_buffers`` pipeline stages."""

    tile_m: int = 16
    tile_n: int = 64
    tile_k: int = 512
    m_warp: int = 1
    n_warp: int = 4
    num_buffers: int = 4
    #: the exchange's format: 0 LL lines (flags in the data), 1 plain packs and a
    #: flag per sender once they are stored, 2 LL lines in two rounds (each rank
    #: sums one part of every tile, then sends the sum to every rank)
    transport: int = 0
    #: read and write the workgroups' flag counters with plain accesses (the kernel
    #: boundary orders them) instead of volatile ones
    plain_counter: bool = True
    #: the one-shot format's payload per 16-byte line: 2 words with the flag twice,
    #: or 3 words and the flag once
    line_words: int = 2
    #: s_sleep units between poll rounds (0: none)
    poll_sleep: int = 0
    #: how many of a thread's exchange lines it polls together, all peers at once
    #: (0: one peer after another)
    poll_group: int = 8

    @property
    def spec(self) -> tuple:
        return (
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.m_warp,
            self.n_warp,
            self.num_buffers,
        )

    @property
    def region_bytes(self) -> int:
        """Inbox bytes one workgroup's tile takes per sender and bank."""
        return self.tile_m * self.tile_n * LINE_BYTES_PER_VALUE

    def grid(self, m: int, n: int) -> int:
        """Workgroups of a call with ``m`` rows."""
        return -(-m // self.tile_m) * (n // self.tile_n)

    def problem(self, n: int, k: int) -> str | None:
        """Why this config cannot serve ``[*, k] x [n, k]``, or None."""
        tm, tn, tk = self.tile_m, self.tile_n, self.tile_k
        if tm not in (16, 32, 64, 128):
            return f"tile_m must be 16, 32, 64 or 128, got {tm}"
        if tn % 32 or not 32 <= tn <= 256:
            return f"tile_n must be a multiple of 32 in 32..256, got {tn}"
        if tk not in (128, 256, 512, 1024):
            return f"tile_k must be 128, 256, 512 or 1024, got {tk}"
        if self.num_buffers not in (2, 3, 4, 5):
            return f"num_buffers must be 2..5, got {self.num_buffers}"
        if self.line_words not in (2, 3):
            return f"line_words must be 2 or 3, got {self.line_words}"
        if self.poll_group < 0:
            return f"poll_group must be >= 0, got {self.poll_group}"
        if self.transport not in (0, 1, 2, 3):
            return (
                f"transport must be 0 (LL), 1 (flag), 2 (two-stage) or 3 (the GEMM "
                f"alone), got {self.transport}"
            )
        waves = self.m_warp * self.n_warp
        if not 2 <= waves <= 8:
            return f"m_warp * n_warp must be 2..8, got {self.m_warp}x{self.n_warp}"
        if tm % (16 * self.m_warp) or tn % (16 * self.n_warp):
            return (
                f"a wave's tile must be whole 16x16 WMMA tiles: {tm}x{tn} over "
                f"{self.m_warp}x{self.n_warp} waves"
            )
        if n % tn:
            return f"n={n} must be a multiple of tile_n={tn}"
        # the pipeline issues num_buffers - 1 K tiles before its first compute, so
        # num_buffers - 1 K tiles (all in flight at once) is the fewest it runs
        if k % tk or k // tk < self.num_buffers - 1:
            return (
                f"k={k} must be a multiple of tile_k={tk} with at least "
                f"num_buffers - 1 = {self.num_buffers - 1} K tiles"
            )
        return None


#: The default build per bucket (the bucket's largest M -> its config): the best
#: configs of aiter's synchronous kernel at these M, with cold weights, from a sweep
#: on gfx1250, and the exchange options the measurements kept per bucket; above 256,
#: the two-stage builds measured up to the handover to the prefill op.
DEFAULT_CONFIGS: dict[int, DecodeConfig] = {
    16: DecodeConfig(16, 64, 512, 1, 4, 4),
    32: DecodeConfig(32, 32, 512, 2, 2, 4),
    64: DecodeConfig(64, 32, 512, 4, 2, 4),
    128: DecodeConfig(128, 32, 512, 4, 1, 3),
    256: DecodeConfig(64, 128, 512, 2, 4, 3, transport=2, plain_counter=False),
    512: DecodeConfig(128, 128, 512, 2, 2, 2, transport=2, poll_group=4),
    768: DecodeConfig(128, 128, 512, 2, 2, 2, transport=2, poll_group=4),
}


def config_for(m: int, configs: dict[int, DecodeConfig]) -> DecodeConfig:
    """The config of the smallest bucket that holds ``m`` rows."""
    for bound in sorted(configs):
        if m <= bound:
            return configs[bound]
    raise ValueError(f"m={m} exceeds the largest bucket ({max(configs)})")


def _align(x: int, a: int = REGION_ALIGN) -> int:
    return (x + a - 1) // a * a


@dataclass(frozen=True)
class DecodeWindowLayout:
    """Byte offsets inside one rank's window.

    ``inbox``     ``world_size`` senders x 2 banks x ``max_wg`` regions of
                  ``region_bytes``: what peers send this rank
    ``counters``  per workgroup index, the flag of its last call (u32)
    ``dflags``    the flag format's flags: per sender, bank and workgroup index, a
                  u32 on a line of its own (``FLAG_STRIDE`` bytes)
    ``out``       the all-reduced ``[m_max, n]`` bf16 result
    """

    world_size: int
    m_max: int
    n: int
    max_wg: int
    region_bytes: int
    inbox: int
    counters: int
    dflags: int
    out: int
    total: int

    def region(self, sender: int, bank: int, wg: int) -> int:
        return self.inbox + ((sender * 2 + bank) * self.max_wg + wg) * self.region_bytes

    def dflag(self, sender: int, bank: int, wg: int) -> int:
        return self.dflags + ((sender * 2 + bank) * self.max_wg + wg) * FLAG_STRIDE


def used_configs(
    m_max: int, configs: dict[int, DecodeConfig]
) -> dict[int, DecodeConfig]:
    """The buckets calls of up to ``m_max`` rows use: every one up to the bucket that
    holds ``m_max``, that one included."""
    bounds = sorted(configs)
    top = next((b for b in bounds if m_max <= b), None)
    if top is None:
        raise ValueError(f"m_max={m_max} exceeds the largest bucket ({bounds[-1]})")
    return {b: configs[b] for b in bounds if b <= top}


def decode_window_layout(
    world_size: int, m_max: int, n: int, configs: dict[int, DecodeConfig]
) -> DecodeWindowLayout:
    """The window one rank allocates for calls of up to ``m_max`` rows."""
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    if m_max < 1 or n < 1:
        raise ValueError(f"bad m_max={m_max} or n={n}")
    used = used_configs(m_max, configs)
    max_wg = max(c.grid(min(b, m_max), n) for b, c in used.items())
    region_bytes = _align(max(c.region_bytes for c in used.values()), 256)
    inbox = 0
    counters = inbox + _align(world_size * 2 * max_wg * region_bytes)
    dflags = counters + _align(max_wg * 4)
    out = dflags + _align(world_size * 2 * max_wg * FLAG_STRIDE)
    total = out + _align(m_max * n * OUT_BYTES)
    return DecodeWindowLayout(
        world_size, m_max, n, max_wg, region_bytes, inbox, counters, dflags, out, total
    )
