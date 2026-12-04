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
"""The cco fusion hooks: the host helpers, the walks' and tails' arithmetic, and
the device hooks against it.

The hooks live in the device bitcode (``src/cco/device/cco_device_wrapper.cpp``).
This file mirrors their index arithmetic in Python and checks what the fused ops
rely on: every walk visits each tile once, in the order its op needs; every
counter's target is the number of tiles that count on it, so the last arrival
posts; and the chunk plan finds every row tile's chunk. With a GPU and the SDMA
bitcode, a Triton kernel evaluates the device hooks over whole grids and must
agree with the mirrors.
"""

import itertools

import pytest

from mori.cco.device import fusion

# ---- mirrors of the pure hooks (cco_device_wrapper.cpp) ----


def ar_tile(linear, nb, ws, rank, mtpp):
    """cco_fusion_ar_tile_m / _n: destination-rotated, chunk-major."""
    rest = linear // nb
    return ((rest % ws + rank) % ws) * mtpp + rest // ws, linear % nb


def rowmajor_tile(linear, nb):
    return linear // nb, linear % nb


def a2a_tile(linear, nbp, ws, rank, stripe):
    """cco_fusion_a2a_tile_m / _n: stripe, destination (rotated), shard, row."""
    s = min(stripe, nbp)
    rest = linear // s
    m = linear // s // ws // (nbp // s)
    n = ((rest % ws + rank) % ws) * nbp + ((rest // ws) % (nbp // s)) * s + linear % s
    return m, n


def agg_tile(t, local_tiles, nb, mtpc, ws, rank, mt_local):
    """cco_fusion_agg_tile_m / _n: own rows first, then (chunk, source)."""
    if t < local_tiles:
        return rank * mt_local + t // nb, t % nb
    rest = (t - local_tiles) // nb
    k = rest // mtpc
    src = (rank + 1 + k % (ws - 1)) % ws
    m = src * mt_local + (k // (ws - 1)) * mtpc + rest % mtpc
    return m, (t - local_tiles) % nb


def agg_walk_band(t, local_tiles, nb, mtpc, ws, rank):
    """(src, chunk) of the band the agg walk visits at position t, in arrival
    order, or None for an own tile."""
    if t < local_tiles:
        return None
    k = (t - local_tiles) // nb // mtpc
    return (rank + 1 + k % (ws - 1)) % ws, k // (ws - 1)


def agg_wait_tile_band(block_m, rank, mt_local, mtpc):
    """(src, chunk) cco_fusion_agg_wait_tile waits on, or None for an own tile."""
    src = block_m // mt_local
    return None if src == rank else (src, (block_m % mt_local) // mtpc)


def a2ag_tile(t, tiles, nb):
    """cco_fusion_a2ag_tile_m / _n: row-major, block 0 on the last tile."""
    u = (t + tiles - 1) % tiles
    return u // nb, u % nb


def plan_chunk(block_m, sizes):
    """cco_fusion_a2a_tile_done's chunk plan lookup: (chunk, rows, first row)."""
    chunk, rows, start, nxt = 0, sizes[0], 0, sizes[0]
    for i in range(1, len(sizes)):
        if block_m >= nxt:
            chunk, rows, start = i, sizes[i], nxt
        nxt += sizes[i]
    return chunk, rows, start


def ar_targets(block_m, m, slice_rows, block_rows, nb, mtpc, fold=True):
    """cco_fusion_ar_tile_done: the (dest, chunk, expected, rows) a tile counts
    on. With whole-tile slices the hook folds both loops to one pass (fold);
    fold=False is the general loop, for checking that the fold is exact."""
    whole = fold and slice_rows % block_rows == 0
    chunk_rows = mtpc * block_rows
    row_lo = block_m * block_rows
    row_hi = min(row_lo + block_rows, m)
    dest_lo = row_lo // slice_rows
    dest_hi = dest_lo if whole else (row_hi - 1) // slice_rows
    out = []
    for dest in range(dest_lo, dest_hi + 1):
        local_lo = max(row_lo - dest * slice_rows, 0)
        local_hi = min(row_hi - dest * slice_rows, slice_rows)
        chunk_lo = local_lo // chunk_rows
        chunk_hi = chunk_lo if whole else (local_hi - 1) // chunk_rows
        for chunk in range(chunk_lo, chunk_hi + 1):
            seg_lo = chunk * chunk_rows
            seg_hi = min(seg_lo + chunk_rows, slice_rows)
            tile_lo = (dest * slice_rows + seg_lo) // block_rows
            tile_hi = (dest * slice_rows + seg_hi + block_rows - 1) // block_rows
            out.append((dest, chunk, (tile_hi - tile_lo) * nb, seg_hi - seg_lo))
    return out


# ---- the walks ----


def _is_permutation(cells, rows, cols):
    return sorted(cells) == [(m, n) for m in range(rows) for n in range(cols)]


@pytest.mark.parametrize("ws,mtpp,nb", [(8, 1, 28), (8, 4, 28), (4, 8, 20), (2, 3, 5)])
def test_ar_walk_visits_every_tile_rotated_and_chunk_major(ws, mtpp, nb):
    for rank in range(ws):
        cells = [ar_tile(i, nb, ws, rank, mtpp) for i in range(ws * mtpp * nb)]
        assert _is_permutation(cells, ws * mtpp, nb)
        # The first ws * nb tiles hold every destination's first row band,
        # starting at this rank's own index and rotating from there.
        firsts = [cells[d * nb][0] // mtpp for d in range(ws)]
        assert firsts == [(rank + d) % ws for d in range(ws)]
        # A destination's row bands come in order, so chunks complete in order.
        for d in range(ws):
            ms = [m for m, _ in cells if m // mtpp == d]
            assert ms == sorted(ms)


@pytest.mark.parametrize("ws,nbp,stripe,mt", [(8, 9, 1, 4), (8, 9, 3, 2), (4, 6, 6, 3)])
def test_a2a_walk_visits_every_tile_rotated(ws, nbp, stripe, mt):
    for rank in range(ws):
        cells = [a2a_tile(i, nbp, ws, rank, stripe) for i in range(mt * ws * nbp)]
        assert _is_permutation(cells, mt, ws * nbp)
        assert cells[0][1] // nbp == rank
        assert [m for m, _ in cells] == sorted(m for m, _ in cells)


@pytest.mark.parametrize(
    "ws,mt_local,chunks,nb", [(8, 4, 1, 50), (8, 4, 2, 7), (4, 6, 3, 5)]
)
def test_agg_walk_own_rows_first_and_gates_agree(ws, mt_local, chunks, nb):
    mtpc = mt_local // chunks
    local = mt_local * nb
    for rank in range(ws):
        tiles = ws * mt_local * nb
        cells = [agg_tile(t, local, nb, mtpc, ws, rank, mt_local) for t in range(tiles)]
        assert _is_permutation(cells, ws * mt_local, nb)
        assert all(m // mt_local == rank for m, _ in cells[:local])
        # The tile-keyed gate waits on the band the walk visits each tile for.
        for t, (m, _) in enumerate(cells):
            assert agg_walk_band(t, local, nb, mtpc, ws, rank) == agg_wait_tile_band(
                m, rank, mt_local, mtpc
            )
        # Remote tiles come in band (arrival) order: chunk-major, then source.
        order = [
            agg_walk_band(t, local, nb, mtpc, ws, rank) for t in range(local, tiles)
        ]
        keys = [(c, (s - rank - 1) % ws) for s, c in order]
        assert keys == sorted(keys)


@pytest.mark.parametrize("tiles,nb", [(64, 8), (7, 7), (30, 5)])
def test_a2ag_walk_gives_block0_the_last_tile(tiles, nb):
    cells = [a2ag_tile(t, tiles, nb) for t in range(tiles)]
    assert _is_permutation(cells, tiles // nb, nb)
    assert cells[0] == ((tiles - 1) // nb, (tiles - 1) % nb)


# ---- the tails' arithmetic ----


@pytest.mark.parametrize(
    "sizes", [(4, 4), (3, 4, 3, 4, 3, 4, 3, 4, 4), (1, 3, 8, 3, 1), (5,)]
)
def test_chunk_plan_lookup_finds_every_row_tiles_chunk(sizes):
    starts = list(itertools.accumulate((0,) + sizes[:-1]))
    for block_m in range(sum(sizes)):
        chunk, rows, start = plan_chunk(block_m, sizes)
        assert start <= block_m < start + rows
        assert (rows, start) == (sizes[chunk], starts[chunk])


@pytest.mark.parametrize("mtpp,mtpc,nb", [(5, 2, 28), (8, 8, 7), (8, 4, 7), (7, 3, 3)])
def test_ar_whole_slices_count_once_with_short_chunks(mtpp, mtpc, nb):
    ws, rank, block_rows = 4, 1, 256
    slice_rows = mtpp * block_rows
    m = ws * slice_rows
    counts, targets = {}, {}
    for i in range(ws * mtpp * nb):
        block_m, _ = ar_tile(i, nb, ws, rank, mtpp)
        hits = ar_targets(block_m, m, slice_rows, block_rows, nb, mtpc)
        # Whole-tile slices: one (dest, chunk) per tile, the folded pass is the
        # general loop's, and it is the tile's own (dest, chunk) ...
        assert hits == ar_targets(block_m, m, slice_rows, block_rows, nb, mtpc, False)
        ((dest, chunk, expected, rows),) = hits
        assert (dest, chunk) == (block_m // mtpp, (block_m % mtpp) // mtpc)
        # ... and the target is the live row tiles of a possibly short chunk.
        live = min(mtpc, mtpp - chunk * mtpc)
        assert (expected, rows) == (live * nb, live * block_rows)
        counts[(dest, chunk)] = counts.get((dest, chunk), 0) + 1
        targets[(dest, chunk)] = expected
    assert counts == targets


@pytest.mark.parametrize(
    "m,ws,block_rows,mtpc",
    [(8200, 8, 256, 1), (8200, 8, 256, 2), (4200, 4, 256, 1), (1000, 2, 64, 3)],
)
def test_ar_relaxed_rows_counters_meet_their_targets(m, ws, block_rows, mtpc):
    slice_rows = m // ws
    nb = 3
    seen, rows_moved = {}, {}
    for block_m in range(-(-m // block_rows)):
        for dest, chunk, expected, rows in ar_targets(
            block_m, m, slice_rows, block_rows, nb, mtpc
        ):
            got = seen.setdefault((dest, chunk), [expected, 0])
            assert got[0] == expected
            got[1] += nb  # every column tile of the row band counts once
            rows_moved[(dest, chunk)] = rows
    # Each counter's target is the number of tiles that count on it ...
    assert all(target == count for target, count in seen.values())
    # ... and the chunks' rows add up to every destination's slice.
    for dest in range(ws):
        assert sum(r for (d, _), r in rows_moved.items() if d == dest) == slice_rows


# ---- host helpers ----


def test_chunk_plan_args_round_trip_and_limits():
    sizes = (3, 7, 7, 4, 3, 4, 4, 3, 4, 3, 4, 3, 4, 3, 6, 2)
    words = fusion.chunk_plan_args(sizes)
    back = [(words[i // 4] >> (16 * (i % 4))) & 0xFFFF for i in range(len(sizes))]
    assert tuple(back) == sizes
    assert fusion.chunk_plan_args((65535,)) == (65535, 0, 0, 0)
    for bad in ((), (1,) * 17, (0, 1), (65536,)):
        with pytest.raises(ValueError):
            fusion.chunk_plan_args(bad)


def test_segment_args_and_validation():
    data = fusion.Segment(src=10, dst=20, width=30, chunk=40, src_peer=50)
    scales = fusion.Segment(src=1, dst=2, width=3, height=4, pitch=5)
    assert fusion.segment_args(data, scales) == (
        10,
        50,
        20,
        40,
        30,
        1,
        0,
        1,
        0,
        2,
        0,
        3,
        4,
        5,
    )
    assert fusion.segment_args(data)[7:] == fusion.NO_SEGMENT.args()
    with pytest.raises(ValueError):
        fusion.Segment(src=0, dst=0, width=8, height=2, pitch=4)
    with pytest.raises(ValueError):
        fusion.segment_args(fusion.NO_SEGMENT)


# ---- the device hooks against the mirrors ----


def _device_available():
    try:
        import torch

        from mori.cco.device.bitcode import _sdma_enabled
    except Exception:  # noqa: BLE001 - no GPU stack here
        return False
    return torch.cuda.is_available() and _sdma_enabled()


@pytest.mark.skipif(not _device_available(), reason="needs a GPU and the SDMA bitcode")
def test_device_walk_hooks_match_the_mirrors():
    import torch
    import triton
    import triton.language as tl

    from mori.ir.triton import cco

    @triton.jit
    def walks(
        out, total, KIND: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
        C: tl.constexpr, D: tl.constexpr, E: tl.constexpr, F: tl.constexpr,
        BLOCK: tl.constexpr,
    ):  # fmt: skip
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = i < total
        if KIND == 0:
            m = cco.fusion_ar_tile_m(i, A, B, C, D)
            n = cco.fusion_ar_tile_n(i, A)
        elif KIND == 1:
            m = cco.fusion_rowmajor_tile_m(i, A)
            n = cco.fusion_rowmajor_tile_n(i, A)
        elif KIND == 2:
            m = cco.fusion_a2a_tile_m(i, A, B, C, D)
            n = cco.fusion_a2a_tile_n(i, A, B, C, D)
        elif KIND == 3:
            m = cco.fusion_agg_tile_m(i, A, B, C, D, E, F)
            n = cco.fusion_agg_tile_n(i, A, B)
        else:
            m = cco.fusion_a2ag_tile_m(i, A, B)
            n = cco.fusion_a2ag_tile_n(i, A, B)
        tl.store(out + 2 * i, m, mask=ok)
        tl.store(out + 2 * i + 1, n, mask=ok)

    def run(kind, total, *p):
        p = (list(p) + [0] * 6)[:6]
        out = torch.full((2 * total,), -1, dtype=torch.int32, device="cuda")
        walks[(triton.cdiv(total, 256),)](
            out, total, kind, *p, BLOCK=256, extern_libs=cco.get_extern_libs()
        )
        torch.cuda.synchronize()
        v = out.view(-1, 2).tolist()
        return [tuple(x) for x in v]

    ws, rank = 8, 3
    nb, mtpp = 28, 4
    total = ws * mtpp * nb
    assert run(0, total, nb, ws, rank, mtpp) == [
        ar_tile(i, nb, ws, rank, mtpp) for i in range(total)
    ]
    assert run(1, 300, 12) == [rowmajor_tile(i, 12) for i in range(300)]
    nbp, stripe, mt = 9, 3, 4
    total = mt * ws * nbp
    assert run(2, total, nbp, ws, rank, stripe) == [
        a2a_tile(i, nbp, ws, rank, stripe) for i in range(total)
    ]
    mt_local, mtpc, nb = 4, 2, 7
    local = mt_local * nb
    total = ws * local
    assert run(3, total, local, nb, mtpc, ws, rank, mt_local) == [
        agg_tile(t, local, nb, mtpc, ws, rank, mt_local) for t in range(total)
    ]
    assert run(4, 64, 64, 8) == [a2ag_tile(t, 64, 8) for t in range(64)]
