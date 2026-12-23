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
"""GEMM2's row tiles and their ready counters: GEMM2 starts on the row tiles GEMM1 has finished, with no grid barrier
between the two.

A row tile is ``row_tile_m`` rows of one local expert, numbered as in ``gemm2_tables.RowTiles``. It is ready when every
GEMM1 tile over its rows is done: its counter counts them, and the one that completes it sets its ``done`` word.

* GEMM1 writes its rows and scales through to memory, so a retired store is visible to every XCD. After its stores have
  retired a workgroup adds the tile to its row tile's counter (agent atomic).
* GEMM2 takes tickets in row-tile order and spins on the row tile's ``done`` word with system-scope loads. Its rows are
  first read after that, so no stale line of them can be in this XCD's L2 and no acquire is needed.

State (int32 words at a fixed address, zeroed by ``fused`` at the end of a call), ``n`` row tiles at most:
``[counters: n][head | 63 pad][done: n]``; ``head``: GEMM2's ticket counter.
"""

import flydsl.expr as fx

from ._vendor import comm_ops
from ._vendor.waveops import _wave_inclusive_scan_i32
from .device import lane_value

#: LDS words of :func:`store_table`
TABLE_WORDS = 192


def max_row_tiles(rows: int, experts: int, row_tile_m: int) -> int:
    """The most row tiles of ``rows`` rows: every expert's rows are padded to a row tile."""
    return (rows + row_tile_m - 1) // row_tile_m + experts + 1


def state_words(n: int) -> int:
    return 2 * n + 64


def off_head(n: int) -> int:
    return n


def off_done(n: int) -> int:
    return n + 64


def word_addr(base, word):
    """Address of int32 word ``word`` past ``base``."""
    return fx.Int64(base) + fx.Int64(word) * fx.Int64(4)


def state_add(state, word, v):
    """Agent-scope fetch-and-add on a state word."""
    return fx.Int32(comm_ops.atomic_add_agent(word_addr(state, word), fx.Int32(v)))


def state_load(state, word):
    """System-scope load of a state word (a spin's read)."""
    return fx.Int32(comm_ops.load_i32_global_system(word_addr(state, word)))


# --- GEMM1's side: from an m-tile to its row tile -----------------------------------------------------------------


def _expert_tiles(ends, e, ok, *, tile_m, row_tile_m):
    """(first m-tile, m-tiles, row tiles) of local expert ``e`` (nothing unless ``ok``); ``ends``: the address of the
    layout's ``expert_tile_end``."""
    li = ok.select(e, fx.Int32(0))
    lp = (li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))
    end = fx.Int32(comm_ops.load_i32_global_system(word_addr(ends, li)))
    first = (ok & (e > fx.Int32(0))).select(
        fx.Int32(comm_ops.load_i32_global_system(word_addr(ends, lp))), fx.Int32(0)
    )
    tiles = ok.select(end - first, fx.Int32(0))
    row_tiles = (tiles * fx.Int32(tile_m) + fx.Int32(row_tile_m - 1)) >> fx.Int32(
        row_tile_m.bit_length() - 1
    )
    return first, tiles, row_tiles


def store_table(ends, lane, lds, *, experts, tile_m, row_tile_m):
    """One wave, after the layout: every local expert's first m-tile, m-tiles and first row tile, into ``TABLE_WORDS``
    words at LDS address ``lds``: words e, 64 + e, 128 + e; from 65 experts on in 16 bits each, word e = first m-tile |
    m-tiles << 16 and word 128 + l = first row tiles of experts l | 64 + l << 16."""
    kw = dict(tile_m=tile_m, row_tile_m=row_tile_m)
    if experts <= 64:
        first, tiles, row_tiles = _expert_tiles(
            ends, lane, lane < fx.Int32(experts), **kw
        )
        cum = _wave_inclusive_scan_i32(row_tiles, lane)
        comm_ops.store_i32_lds(word_addr(lds, lane), first)
        comm_ops.store_i32_lds(word_addr(lds, fx.Int32(64) + lane), tiles)
        comm_ops.store_i32_lds(word_addr(lds, fx.Int32(128) + lane), cum - row_tiles)
        return
    # lane l: experts l and 64 + l, the scan carried from the first to the second
    carry, first_row_tile = fx.Int32(0), []
    for c in range(2):
        e = lane + fx.Int32(64 * c)
        first, tiles, row_tiles = _expert_tiles(ends, e, e < fx.Int32(experts), **kw)
        cum = _wave_inclusive_scan_i32(row_tiles, lane) + carry
        comm_ops.store_i32_lds(word_addr(lds, e), first | (tiles << fx.Int32(16)))
        first_row_tile.append(cum - row_tiles)
        carry = lane_value(cum, 63)
    comm_ops.store_i32_lds(
        word_addr(lds, fx.Int32(128) + lane),
        first_row_tile[0] | (first_row_tile[1] << fx.Int32(16)),
    )


def row_tile_of(m_tile, expert, lds, *, experts, tile_m, row_tile_m, n_tiles):
    """(the row tile of local expert ``expert``'s m-tile ``m_tile``, the GEMM1 tiles that complete it), from
    :func:`store_table`'s words; ``n_tiles``: GEMM1 tiles an m-tile."""

    def word(i):
        return fx.Int32(comm_ops.load_i32_lds(word_addr(lds, i)))

    if experts <= 64:
        first = word(expert)
        tiles = word(fx.Int32(64) + expert)
        first_row_tile = word(fx.Int32(128) + expert)
    else:
        w = word(expert)
        first, tiles = w & fx.Int32(0xFFFF), w.shrui(fx.Int32(16))
        w = word(fx.Int32(128) + (expert & fx.Int32(63)))
        first_row_tile = (expert < fx.Int32(64)).select(
            w & fx.Int32(0xFFFF), w.shrui(fx.Int32(16))
        )
    g = row_tile_m // tile_m
    at = (m_tile - first) // fx.Int32(g)
    left = tiles - at * fx.Int32(g)
    n_m = (left < fx.Int32(g)).select(left, fx.Int32(g))
    return first_row_tile + at, n_m * fx.Int32(n_tiles)
