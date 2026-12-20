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
"""Every switch ``MegaMoeOp`` reads from the environment, in one place (this file imports nothing heavy).

The op reads them once, when it is constructed (``window_bytes_for`` / ``vmm_bytes_for``: when called). An unset
or empty variable takes its default. Where a constructor kwarg mirrors a switch, a set variable wins over the
kwarg, and the kwarg over the default.

Kind: production (a deployment setting), tuning (A/B and measurement; the defaults are the measured best), test
(diagnostics). Alike: the value must be the same on every rank. The constructor exchanges these
(:meth:`Options.agreement`) and raises ``ValueError`` on every rank, naming the switches that differ.

========================  ===============  ==========  =====  ==========  ================================================
variable                  kwarg            kind        alike  default     meaning
========================  ===============  ==========  =====  ==========  ================================================
``MM_SMALL``              ``small``        production  yes    auto        small-path capacity a rank: ``auto``, ``0``
                                                                          (off), ``256``, ``512``
``MM_COMB_ROWS``          ``comb_rows``    production  yes    ``bf16``    return rows: ``bf16`` or ``fp8`` (1x32)
``MM_FRONT``              ``front_rows``   production  yes    1           bit 0: config FRONT_ROWS (and SH_FRONT_ROWS in
                                                                          shared mode) on the small path's bucket rows
``MM_RET_MERGE``          ``ret_merge``    production  yes    0           R in 2..4: a token's first R rows to one rank
                                                                          return as one row (changes the rounding)
``MM_SPLIT``              ``split_calls``  production  yes    0           1: split decode calls (dispatch kernel, the
                                                                          caller's ``shared_dense``, compute kernel)
``MORI_MM_DECODE_COMM``   ..               production  yes    off         ``engine``: the small path's SDMA dispatch tail
                                                                          (config DC_TAIL)
``MORI_MM_DC_VF``         ..               production  voted  0           1: decode communication on an SR-IOV VF too
``MM_PASS_MAX``           ..               tuning      yes    32768       at most this many tokens a pass (power of 2)
``MM_B16_SEND``           ..               tuning      yes    1.5         bf16 rows: a pass is halved until the return
                                                                          send buffer holds this many times its rows
``MM_RET_MERGE_MIN``      ..               tuning      yes    0           the merge only from this ``max_tokens`` (0: big
                                                                          path from 0, small path config SMALL_MERGE_MIN)
``MM_RET_MERGE_MAX``      ..               tuning      yes    0           the merge only up to this ``max_tokens`` (0: no
                                                                          bound)
``MM_SPLIT_MIN``          ..               tuning      yes    config      the smallest ``max_tokens`` that splits (config
                                                                          SPLIT_MIN)
``MM_SPLIT_PACK``         ..               tuning      yes    config      ``1`` / ``0``: every split call / none sends a
                                                                          peer only its tokens' rows (config SPLIT_PACK)
``MM_SPLIT_GATE``         ..               tuning      no     1           0: split calls post their copies after the rows
``MM_SPLIT_ADD``          ..               tuning      no     1           0: the op adds ``shared_dense``'s rows after the
                                                                          compute kernel
``MM_SPLIT_CTAS``         ..               tuning      no     64          the split dispatch kernel's quantizing
                                                                          workgroups (plus the poster with the gate)
``MM_FX``                 ..               tuning      yes    1279        big path: fixed-cost bits (op.py)
``MM_RULE``               ..               tuning      yes    by layout   big path: bit 1 the wide GEMM2 items and grid
                                                                          layout, bit 2 the streamed weights (op.py)
``MM_SILU_RCP``           ..               tuning      no     0           1: GEMM1's SiLU with a reciprocal (``act="silu"``,
                                                                          1 ulp); 2: in every build
``MM_SPLIT_STAMPS``       ..               test        no     0           1: split calls record both kernels' clocks
                                                                          (``SmallPath.split_stamps``)
========================  ===============  ==========  =====  ==========  ================================================

"voted": a rank that cannot run the decode communication turns it off on every rank. The decode communication
and split calls also need mori's ``MORI_ENABLE_SDMA=1`` and ``MORI_SDMA_ALIGN_DEVICE_DOORBELL=1`` (:func:`mori_flag`).
"""

from __future__ import annotations

import dataclasses
import os
import struct
import zlib

KINDS = ("production", "tuning", "test")


def _raw(name: str) -> str:
    return os.environ.get(name, "").strip()


def mori_flag(name: str) -> bool:
    """Whether the mori variable ``name`` (not a switch of this table) is ``1``."""
    return _raw(name) == "1"


def _small(v):
    return None if v == "auto" else int(v)


def _comb_rows(v):
    if v not in ("fp8", "bf16"):
        raise ValueError(f"comb_rows / MM_COMB_ROWS must be 'fp8' or 'bf16', got {v!r}")
    return v


def _is(want):
    return lambda v: v == want


def _not(off):
    return lambda v: v != off


def _pack(v):
    return {"0": 0, "1": 1}.get(v)


def _sw(env, default, parse, kind, alike, kwarg=None, conv=int, queues=False):
    """A switch: its variable, default and parser, kind, whether every rank must agree, its kwarg (None: env only)
    and the kwarg's conversion, and whether it sets the SDMA queues a peer the op's first device communicator
    asks."""
    assert kind in KINDS
    meta = dict(
        env=env,
        parse=parse,
        kind=kind,
        alike=alike,
        kwarg=kwarg,
        conv=conv,
        queues=queues,
    )
    return dataclasses.field(default=default, metadata=meta)


@dataclasses.dataclass(frozen=True)
class Options:
    """The resolved switches of one op (the table above, in its order)."""

    small: int | None = _sw("MM_SMALL", None, _small, "production", True, "small")
    comb_rows: str = _sw(
        "MM_COMB_ROWS", "bf16", _comb_rows, "production", True, "comb_rows", _comb_rows
    )
    front_rows: int = _sw("MM_FRONT", 1, int, "production", True, "front_rows")
    ret_merge: int = _sw("MM_RET_MERGE", 0, int, "production", True, "ret_merge")
    split_calls: bool = _sw(
        "MM_SPLIT", False, _is("1"), "production", True, "split_calls", bool, True
    )
    decode_comm: bool = _sw(
        "MORI_MM_DECODE_COMM", False, _is("engine"), "production", True, queues=True
    )
    dc_vf: bool = _sw("MORI_MM_DC_VF", False, _is("1"), "production", False)
    pass_max: int = _sw("MM_PASS_MAX", 1 << 15, int, "tuning", True)
    b16_send: float = _sw("MM_B16_SEND", 1.5, float, "tuning", True)
    ret_merge_min: int = _sw("MM_RET_MERGE_MIN", 0, int, "tuning", True)
    ret_merge_max: int = _sw("MM_RET_MERGE_MAX", 0, int, "tuning", True)
    split_min: int | None = _sw("MM_SPLIT_MIN", None, int, "tuning", True)
    split_pack: int | None = _sw("MM_SPLIT_PACK", None, _pack, "tuning", True)
    split_gate: bool = _sw("MM_SPLIT_GATE", True, _not("0"), "tuning", False)
    split_add: bool = _sw("MM_SPLIT_ADD", True, _not("0"), "tuning", False)
    split_ctas: int = _sw("MM_SPLIT_CTAS", 64, int, "tuning", False)
    fx: int = _sw("MM_FX", 1279, int, "tuning", True)
    rule: int | None = _sw("MM_RULE", None, int, "tuning", True)
    silu_rcp: int = _sw("MM_SILU_RCP", 0, int, "tuning", False)
    split_stamps: bool = _sw("MM_SPLIT_STAMPS", False, _is("1"), "test", False)

    @classmethod
    def read(cls, **kwargs) -> Options:
        """The switches from the environment; a kwarg of the table (``None`` = not passed) where its variable is
        unset."""
        vals = {}
        for f in dataclasses.fields(cls):
            m, raw = f.metadata, _raw(f.metadata["env"])
            kw = kwargs.pop(m["kwarg"], None) if m["kwarg"] else None
            if raw:
                vals[f.name] = m["parse"](raw)
            elif kw is not None and kw != "":
                vals[f.name] = m["parse"](kw) if isinstance(kw, str) else m["conv"](kw)
        if kwargs:
            raise TypeError(f"not a switch kwarg: {sorted(kwargs)}")
        return cls(**vals)

    def agreement(self, **resolved) -> list:
        """``(name, i32 word)`` of every switch that must be alike on every rank; ``resolved``: a field's value as
        the op resolved it, in place of the switch's (``small``: the capacity)."""
        out = []
        for f in dataclasses.fields(self):
            m = f.metadata
            if m["alike"]:
                v = resolved.get(f.name, getattr(self, f.name))
                out.append((_label(m), _word(v)))
        return out

    def queue_words(self) -> list:
        """``(name, i32 word)`` of the switches that set the SDMA queues a peer of the op's first device
        communicator."""
        return [
            (_label(f.metadata), _word(getattr(self, f.name)))
            for f in dataclasses.fields(self)
            if f.metadata["queues"]
        ]


def _label(m) -> str:
    return m["env"] + (f" / {m['kwarg']}=" if m["kwarg"] else "")


def _word(v) -> int:
    """``v`` as one signed 32-bit word (None: -1; floats by their bits; strings by their CRC)."""
    if v is None:
        return -1
    if isinstance(v, float):
        return struct.unpack("<i", struct.pack("<f", v))[0]
    if isinstance(v, str):
        v = zlib.crc32(v.encode())
    return (int(v) + (1 << 31)) % (1 << 32) - (1 << 31)


def disagreement(names: list, got: list) -> str:
    """The switches whose words differ between ranks (``got``: every rank's words, in ``names``' order), with
    each rank's word."""
    bad = [i for i in range(len(names)) if len({g[i] for g in got}) != 1]
    return "; ".join(f"{names[i]}: {[g[i] for g in got]}" for i in bad)


def switches() -> list:
    """``(variable, kwarg, kind, alike, default)`` of every switch, in the table's order."""
    return [
        (
            f.metadata["env"],
            f.metadata["kwarg"],
            f.metadata["kind"],
            f.metadata["alike"],
            f.default,
        )
        for f in dataclasses.fields(Options)
    ]


__all__ = ["Options", "disagreement", "mori_flag", "switches"]
