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
"""Numerics and layout math for ``mori.ops.gemm_a2a``.

The layout half is pure arithmetic and needs no GPU, which is the point: the
all-to-all's index map is where a mistake is invisible at runtime -- wrong data
still arrives, in the wrong place, and only a value check finds it.

The multi-rank half spawns the benchmark and checks the modes agree.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

from mori.ops.gemm_a2a import layout

from . import kfd_settle

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH = REPO_ROOT / "benchmark" / "cco" / "flydsl" / "gemm_a2a" / "bench_gemm_a2a.py"

# The shape gcnasm's opus_gemm_a2a_lsa reports its 8-rank numbers on, and the
# one this op is aimed at. shard_n = 18432/8 = 2304 = 9 * 256.
MODEL = dict(world_size=8, m=2048, n=18432)


# --------------------------------------------------------------------------
# layout (no GPU)
# --------------------------------------------------------------------------


def test_shard_and_slab_sizes_at_the_model_shape():
    c = layout.a2a_config(**MODEL)
    assert c.shard_n == 2304
    assert c.n_blocks_per_peer == 9  # 2304 / 256
    assert c.m_tiles == 16  # 2048 / 128
    assert c.tiles_per_peer == 16 * 9
    assert c.slab_elems == 2048 * 2304
    # Every rank sends world-1 slabs and keeps one.
    assert c.remote_bytes_per_rank == 7 * c.slab_bytes


def test_recv_region_is_the_whole_output_and_staging_is_opt_in():
    direct = layout.a2a_config(**MODEL)
    staged = layout.a2a_config(**MODEL, staged=True)

    assert direct.staging_bytes == 0
    assert staged.staging_bytes == 8 * staged.slab_bytes
    # recv is the output either way, and identical in both.
    assert direct.recv_bytes == staged.recv_bytes == 8 * direct.slab_bytes
    # Staging costs its own copy of the payload, which is why it is opt-in:
    # 75 MiB per rank at this shape.
    assert staged.window_bytes - direct.window_bytes == staged.staging_bytes

    with pytest.raises(ValueError, match="no staging region"):
        direct.staging_slot_off(0)


def test_every_region_is_disjoint_and_inside_the_window():
    for staged, sched in ((False, 0), (True, 0), (True, 16 * 72)):
        c = layout.a2a_config(
            **MODEL,
            staged=staged,
            counter_chunks=4,
            counter_shape_slots=2,
            counter_shape_index=1,
            sched_capacity=sched,
        )
        regions = [
            ("start", c.start_off, c.end_off),
            ("end", c.end_off, c.end_off),
            ("flag", c.flag_off, c.max_blocks * 4),
            ("counters", c.counter_region_off, c.counter_bytes),
            ("locks", c.lock_off, c.lock_bytes),
            ("credits", c.credit_off, c.credit_bytes),
            ("schedules", c.sched_region_off, c.sched_bytes),
            ("staging", c.staging_off, c.staging_bytes),
            ("recv", c.recv_off, c.recv_bytes),
        ]
        regions = [r for r in regions if r[2] > 0]
        regions.sort(key=lambda r: r[1])
        for (an, ao, asz), (bn, bo, _) in zip(regions, regions[1:]):
            assert ao + asz <= bo, f"staged={staged} sched={sched}: {an} overruns {bn}"
        last_n, last_o, last_sz = regions[-1]
        assert last_o + last_sz <= c.window_bytes, f"{last_n} past the window"


def test_staging_and_recv_index_are_the_same_map_from_the_two_ends():
    """The all-to-all in one line: what I write for ``d`` is what ``d`` reads for me.

    Cross-checked against ``benchmark/cco/triton/gemm_a2a/layout.py`` on branch
    ``xiangch/triton_gemm_a2a``, which states the same two formulas.
    """
    c = layout.a2a_config(**MODEL)
    for rank in (0, 3, 7):
        for row, col in ((0, 0), (1, 5), (2047, 2303)):
            assert c.staging_index(rank, row, col) == c.recv_index(rank, row, col)
    # ...and it is dense: the slab is exactly covered.
    small = layout.a2a_config(world_size=2, m=128, n=1024)
    seen = {
        small.staging_index(d, r, lc)
        for d in range(2)
        for r in range(small.m)
        for lc in range(small.shard_n)
    }
    assert seen == set(range(2 * small.slab_elems))


def test_dest_of_column_partitions_n_into_equal_runs():
    c = layout.a2a_config(**MODEL)
    assert c.dest_of_column(0) == 0
    assert c.dest_of_column(2303) == 0
    assert c.dest_of_column(2304) == 1
    assert c.dest_of_column(18431) == 7
    with pytest.raises(IndexError):
        c.dest_of_column(18432)
    # Each destination's run starts on an N-tile boundary, which is the rule
    # that lets a GEMM tile belong to exactly one destination.
    for d in range(8):
        assert (d * c.shard_n) % c.block_n == 0


def test_recv_slot_offsets_are_source_major_and_stay_in_region():
    c = layout.a2a_config(**MODEL)
    for src in range(8):
        off = c.recv_slot_off(src)
        assert off == c.recv_off + src * c.slab_bytes
        assert off + c.slab_bytes <= c.recv_off + c.recv_bytes
    with pytest.raises(IndexError):
        c.recv_slot_off(8)


def test_n_must_split_into_whole_128_column_granules_per_destination():
    """``n % world == 0`` is not enough, and this is the case that shows why.

    world=8, n=2048+256: 2304/8 = 288 columns each, not whole 128-column
    granules -- so no tile, shifted or not, ends on a shard's last column, and
    one would straddle two destinations. A shard of 1.5 tiles is fine: its last
    tile is shifted back inside it.
    """
    with pytest.raises(ValueError, match="whole 128-column granules"):
        layout.a2a_config(world_size=8, m=128, n=2304).validate()
    with pytest.raises(ValueError, match="narrower than block_n"):
        layout.a2a_config(world_size=8, m=128, n=1024).validate()
    # The neighbouring legal shapes are accepted.
    layout.a2a_config(world_size=8, m=128, n=2048).validate()
    layout.a2a_config(world_size=8, m=128, n=3072).validate()


def test_m_must_be_whole_granules_and_chunks_must_divide_the_row_tiles():
    with pytest.raises(ValueError, match="multiple of 128"):
        layout.a2a_config(world_size=8, m=100, n=2048).validate()
    with pytest.raises(ValueError, match="must divide"):
        # 2048/128 = 16 row tiles; 5 does not divide 16.
        layout.a2a_config(world_size=8, m=2048, n=2048, counter_chunks=5).validate()
    layout.a2a_config(world_size=8, m=2048, n=2048, counter_chunks=8).validate()


def test_chunk_plan_covers_the_row_tiles_in_order():
    # 2048/128 = 16 row tiles; 5 uneven chunks are fine where 5 even ones are not.
    c = layout.a2a_config(
        world_size=8, m=2048, n=2048, counter_chunks=5, chunk_plan=(1, 3, 8, 3, 1)
    )
    assert c.chunk_tiles == (1, 3, 8, 3, 1)
    assert c.chunk_starts == (0, 1, 4, 12, 15)
    even = layout.a2a_config(world_size=8, m=2048, n=2048, counter_chunks=4)
    assert even.chunk_tiles == (4, 4, 4, 4)
    assert even.chunk_starts == (0, 4, 8, 12)


@pytest.mark.parametrize(
    "plan, chunks, match",
    [
        ((1, 3, 8, 3), 4, "covers 15"),
        ((1, 3, 8, 3, 1), 4, "counter_chunks"),
        ((0, 4, 8, 4), 4, "empty chunk"),
    ],
)
def test_chunk_plan_rejects(plan, chunks, match):
    with pytest.raises(ValueError, match=match):
        layout.a2a_config(
            world_size=8, m=2048, n=2048, counter_chunks=chunks, chunk_plan=plan
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(world_size=1, m=128, n=2048), "world_size"),
        (dict(world_size=9, m=128, n=2048), "world_size"),
        (dict(world_size=8, m=0, n=2048), "positive"),
        (dict(world_size=8, m=128, n=2048, block_n=192), "block_n"),
        (dict(world_size=8, m=128, n=2048, block_n=512), "block_n"),
        (dict(world_size=8, m=128, n=2048, block_m=64), "block_m"),
        (dict(world_size=8, m=128, n=2048, counter_chunks=0), "counter_chunks"),
        (
            dict(world_size=8, m=256, n=2048, counter_capacity=1, counter_chunks=2),
            "counter_capacity",
        ),
        (dict(world_size=8, m=128, n=2048, counter_shape_index=1), "shape_index"),
        (dict(world_size=8, m=256, n=2048, capacity_m=128), "capacity_m"),
    ],
)
def test_validate_rejects(kwargs, match):
    with pytest.raises(ValueError, match=match):
        layout.A2aConfig(**kwargs).validate()


def test_a_128_wide_tile_takes_a_shard_that_is_not_whole_256_wide_tiles():
    """MiniMax-H3's qkv projection at Ulysses 8: n=21504 gives each rank 2688
    columns, 10.5 tiles of 256; the bf16 GEMM can tile N by 128 (21 per shard)."""
    c = layout.a2a_config(world_size=8, m=3968, n=21504, block_n=128)
    assert c.shard_n == 2688 and c.n_blocks_per_peer == 21 and not c.ragged_n
    assert c.m_tiles == 31 and not c.partial_m  # 3968 / 128
    for d in range(8):
        assert (d * c.shard_n) % c.block_n == 0
    assert [c.tile_col(b) for b in (0, 20, 21)] == [0, 2560, 2688]


def test_a_ragged_shard_shifts_its_last_tile_back_inside_it():
    """Or by 256 with the shard ragged: 11 tiles, the 11th starting at
    2688 - 256 = 2432 so it ends on the shard's last column, overlapping the
    10th by 128. No tile crosses into the next destination's columns."""
    c = layout.a2a_config(world_size=8, m=3968, n=21504, block_m=256, staged=True)
    assert c.ragged_n and c.n_blocks_per_peer == 11 and c.n_blocks == 88
    assert [c.tile_col(b) for b in (0, 9, 10, 11, 21)] == [
        0,
        2304,
        2432,
        2688,
        2688 + 2432,
    ]
    for b in range(c.n_blocks):
        d = b // c.n_blocks_per_peer
        assert d * c.shard_n <= c.tile_col(b) <= (d + 1) * c.shard_n - c.block_n


def test_a_partial_row_tile_counts_its_chunks_in_granules():
    """3968 rows at block_m=256 are 15.5 tiles: 16, the last half past m. Its
    tail reports granules inside m only, so the plan in granules loses the
    missing half from its last chunk, and each put is the chunk's exact rows."""
    c = layout.a2a_config(
        world_size=8, m=3968, n=21504, block_m=256, staged=True, counter_chunks=4
    )
    assert c.partial_m and c.m_tiles == 16 and c.m_granules == 31
    assert c.chunk_tiles == (4, 4, 4, 4)
    assert c.granule_plan() == (8, 8, 8, 7)
    assert sum(c.granule_plan()) * 128 == c.m
    w = layout.a2a_config(
        world_size=8, m=3968, n=21504, block_m=256, staged=True,
        counter_chunks=3, chunk_plan=(6, 6, 4),
    )  # fmt: skip
    assert w.granule_plan() == (12, 12, 7)


def test_capacity_m_pins_the_offsets_so_two_shapes_cannot_alias():
    """The bug this exists to prevent, in the smallest shape that shows it.

    Without pinning, every payload offset is a running sum of m-sized regions, so
    a smaller m puts *its* recv slot for peer 1 exactly where a larger m puts
    part of its own slab -- and one shape reads the other's payload. Pinning to
    the largest m makes every shape's map identical.
    """
    big = layout.a2a_config(world_size=2, m=1024, n=1024, staged=True)
    small_unpinned = layout.a2a_config(world_size=2, m=512, n=1024, staged=True)
    small_pinned = layout.a2a_config(
        world_size=2, m=512, n=1024, staged=True, capacity_m=1024
    )

    assert small_unpinned.recv_off != big.recv_off  # the trap
    assert small_pinned.recv_off == big.recv_off
    assert small_pinned.staging_slot_off(1) == big.staging_slot_off(1)
    # Recv slots are packed by the call's own m inside the pinned region, so the
    # result is one contiguous [world*m, shard_n] block at any capacity.
    assert small_pinned.recv_slot_off(1) == (
        small_pinned.recv_off + small_pinned.slab_bytes
    )
    assert small_pinned.recv_slot_off(1) + small_pinned.slab_bytes <= (
        big.recv_off + big.recv_bytes
    )
    # Sizes still follow the real m -- pinning moves where, not how much.
    assert small_pinned.slab_bytes == big.slab_bytes // 2


def test_counter_shape_slots_are_disjoint():
    a, b = (
        layout.a2a_config(
            **MODEL, counter_chunks=4, counter_shape_slots=2, counter_shape_index=i
        )
        for i in (0, 1)
    )
    assert a.counter_off + a.counter_set_bytes <= b.counter_off
    assert b.counter_off + b.counter_set_bytes <= b.lock_off
    # The control area is the same size whichever slot a config uses, so the
    # payload does not move between them.
    assert a.signal_bytes == b.signal_bytes
    assert a.recv_off == b.recv_off


@pytest.mark.parametrize(
    "m_tiles, requested, want",
    [(16, 8, 8), (16, 5, 4), (16, 32, 16), (9, 8, 3), (1, 8, 1), (7, 4, 1)],
)
def test_counter_chunks_rounds_down_to_a_divisor(m_tiles, requested, want):
    assert layout.counter_chunks(m_tiles, requested) == want


def test_counter_chunks_reports_the_shape_rather_than_dividing_by_zero():
    with pytest.raises(ValueError, match="m_tiles must be"):
        layout.counter_chunks(0, 8)
    with pytest.raises(ValueError, match="requested chunks"):
        layout.counter_chunks(16, 0)


def test_credit_slots_hold_one_word_per_source_and_precede_the_payload():
    c = layout.a2a_config(**MODEL, staged=True, counter_chunks=4)
    assert c.credit_bytes >= c.world_size * 4
    assert c.credit_off + c.credit_bytes == c.signal_bytes <= c.staging_off


@pytest.mark.parametrize(
    "m, shard_n, block_m, want",
    [
        # The measured best on 8x MI355X (README): c4 where c8's puts would
        # drop below 1 MiB, c8 everywhere else.
        (2048, 1280, 128, 4),
        (4096, 1280, 256, 8),
        (16384, 1280, 256, 8),
        (2048, 2304, 256, 8),
        (16384, 2304, 256, 8),
        # Too small for even one 1 MiB put: one chunk.
        (256, 512, 128, 1),
    ],
)
def test_default_chunks_keeps_every_put_at_least_a_mib(m, shard_n, block_m, want):
    c = layout.default_chunks(m, shard_n, block_m)
    assert c == want
    assert (m // block_m) % c == 0
    assert c == 1 or (m // c) * shard_n * 2 >= layout.MIN_CHUNK_BYTES


@pytest.mark.parametrize(
    "m_tiles, n_blocks, want",
    [
        # 70B (N=10240, 40 N tiles) at M=2048, 128x256: 2.5 waves on 256 CUs.
        # Row 6 straddles the first wave's end, so chunk 0 is rows 0-5, where
        # default_chunks' c4 sends rows 0-3 then and holds 4-5 a wave.
        (16, 40, (6, 6, 4)),
        # 70B at M=8192, 256x256: 5 waves.
        (32, 40, (6, 6, 7, 6, 7)),
        # MiniMax-M3 dense (N=9216 at P=4, 36 N tiles) at M=2048, 128x256.
        (16, 36, (7, 7, 2)),
        # 405B (N=18432, 72 N tiles) at M=2048, 256x256: 2.25 waves.
        (8, 72, (3, 4, 1)),
        # One row tile: one chunk.
        (1, 40, (1,)),
        # A row tile wider than a wave: waves that complete no row add no chunk.
        (4, 600, (1, 1, 1, 1)),
    ],
)
def test_waves_chunk_plan_cuts_where_each_wave_ends(m_tiles, n_blocks, want):
    assert layout.waves_chunk_plan(m_tiles, n_blocks, 256) == want


@pytest.mark.parametrize("num_cus", [256, 304])
def test_waves_chunk_plan_posts_every_complete_row_with_its_wave(num_cus):
    """Without merging: each chunk's last tile is in a later wave than the one
    before, and the row tile after the chunk is not complete when that wave
    ends -- so no complete row waits for a later wave."""
    for m_tiles in (1, 2, 5, 16, 31, 64):
        for n_blocks in (8, 36, 40, 72, 300):
            plan = layout.waves_chunk_plan(m_tiles, n_blocks, num_cus, max_chunks=10**6)
            assert sum(plan) == m_tiles and min(plan) >= 1
            end, prev_wave = 0, -1
            for rows in plan:
                end += rows
                wave = (end * n_blocks - 1) // num_cus
                assert wave > prev_wave, (m_tiles, n_blocks, plan)
                if end < m_tiles:
                    assert (end + 1) * n_blocks > (wave + 1) * num_cus
                prev_wave = wave


def test_waves_chunk_plan_merges_neither_end():
    """405B at M=16384, 256x256: 18 waves, merged down to WAVES_MAX_CHUNKS
    without touching the first chunk (the first put) or the last (the tail)."""
    full = layout.waves_chunk_plan(64, 72, 256, max_chunks=10**6)
    plan = layout.waves_chunk_plan(64, 72, 256)
    assert len(full) == 18 and len(plan) == layout.WAVES_MAX_CHUNKS == 16
    assert sum(plan) == 64
    assert plan[0] == full[0] and plan[-1] == full[-1]
    assert layout.COUNTER_CAPACITY >= max(layout.MAX_CHUNKS, layout.WAVES_MAX_CHUNKS)


@pytest.mark.parametrize(
    "args, match",
    [
        ((0, 40, 256), "m_tiles"),
        ((16, 0, 256), "n_blocks"),
        ((16, 40, 0), "num_cus"),
        ((16, 40, 256, 2), "max_chunks"),
    ],
)
def test_waves_chunk_plan_rejects(args, match):
    with pytest.raises(ValueError, match=match):
        layout.waves_chunk_plan(*args)


@pytest.mark.parametrize(
    "world_size, n, k, link, picks",
    [
        # MiniMax-M3 dense QKV at P=4: link-bound, 128 up to 8 waves of 256x256
        # (M=16384 is 9).
        (4, 9216, 6144, True, (128, 128, 128, 256)),
        # Llama-70B at P=4 (4*8192 = 32768): link-bound; M=16384 is 10 waves.
        (4, 10240, 8192, True, (128, 128, 128, 256)),
        # Llama-405B at P=4 and 70B at P=8: the P=8 rule, unchanged.
        (4, 18432, 16384, False, (256, 256, 256, 256)),
        (8, 10240, 8192, False, (128, 256, 256, 256)),
        # Llama-8B at P=8 (8*4096): link-bound; M=16384 is 6 waves.
        (8, 6144, 4096, True, (128, 128, 128, 128)),
    ],
)
def test_the_tile_rule_takes_128_where_the_link_bounds_the_call(
    world_size, n, k, link, picks
):
    assert layout.link_bound(world_size, k) is link
    got = tuple(
        layout.default_block_m(m, n, num_cus=256, world_size=world_size, k=k)
        for m in (2048, 4096, 8192, 16384)
    )
    assert got == picks
    # Without the world size and K the rule is the P=8 one.
    assert layout.default_block_m(8192, n, num_cus=256) == 256


@pytest.mark.parametrize("m", (1024, 2048, 3968, 16384))
def test_the_tile_rule_gives_bf16_256_rows_at_every_m(m):
    # GemmA2AOp and bench_gemm_a2a.py both take it from here.
    for world_size, k in ((8, 8192), (4, 6144)):
        assert (
            layout.default_block_m(
                m, 18432, "bf16", num_cus=256, world_size=world_size, k=k
            )
            == layout.BF16_BLOCK_M
            == 256
        )


@pytest.mark.parametrize(
    "m_tiles, n_blocks, world_size, k, want",
    [
        # 70B at P=8, 256x256: M=8192 is 5 waves, M=4096 2.5.
        (32, 40, 8, 8192, "boundary"),
        (16, 40, 8, 8192, "rotated"),
        # 405B at P=4 (65536), M=8192: 9 waves.
        (32, 72, 4, 16384, "boundary"),
        # Qwen3-32B at P=8 (40960) and the link-bound shapes: never.
        (64, 40, 8, 5120, "rotated"),
        (128, 36, 4, 6144, "rotated"),
    ],
)
def test_default_schedule_is_boundary_only_where_it_measured_faster(
    m_tiles, n_blocks, world_size, k, want
):
    assert layout.default_schedule(m_tiles, n_blocks, world_size, k, 256) == want


def test_rotated_order_is_the_kernels_destination_rotated_walk():
    order = layout.rotated_order(4, 5, 8, rank=3)
    assert sorted(order) == [(bm, bn) for bm in range(4) for bn in range(40)]
    # Position p = (block_m * npp + n_in) * world + dseq; dest = (dseq + rank) % world.
    for p, (bm, bn) in enumerate(order):
        rest, dseq = divmod(p, 8)
        assert bm == rest // 5 and bn == ((dseq + 3) % 8) * 5 + rest % 5


@pytest.mark.parametrize(
    "m_tiles, npp, world",
    [
        (16, 5, 8),
        (32, 5, 8),
        (64, 5, 8),
        (16, 9, 8),
        (64, 9, 8),
        (32, 9, 4),
        (16, 10, 4),
        (8, 5, 8),
    ],
)
def test_boundary_schedule_leaves_whole_rows_in_the_last_wave(m_tiles, npp, world):
    """A permutation of the kernel's tiles in which the last wave of the XCDs
    serving a remote destination slot (``x % world``; one XCD at P=8, two at
    P=4, which split each row's tiles) holds whole row tiles of that
    destination, the rest of the wave own-destination tiles, and fewer of them
    than the kernel's order leaves there."""
    cus = 256
    wave = cus // layout.XCDS
    for rank in range(world):
        order = layout.boundary_schedule(m_tiles, npp, world, rank, cus)
        base = layout.rotated_order(m_tiles, npp, world, rank)
        assert order is not None and sorted(order) == sorted(base)
        per = len(order) // layout.XCDS
        last = per % wave or wave

        def last_wave_remote(o, slot):
            tiles = [
                o[layout.XCDS * i + x]
                for x in range(slot, layout.XCDS, world)
                for i in range(per - last, per)
            ]
            return [(bm, bn) for bm, bn in tiles if bn // npp != rank]

        for slot in range(1, world):
            remote = last_wave_remote(order, slot)
            rows = {}
            for bm, bn in remote:
                rows.setdefault((bn // npp, bm), set()).add(bn % npp)
            assert all(len(c) == npp for c in rows.values()), (slot, rows)
            assert 0 < len(remote) < len(last_wave_remote(base, slot))


@pytest.mark.parametrize(
    "m_tiles, npp, world",
    [(8, 9, 8), (16, 9, 4), (16, 18, 4)],
)
def test_boundary_schedule_is_none_where_it_does_not_apply(m_tiles, npp, world):
    """One wave per XCD, or more moved tiles than the own XCDs' wave can take."""
    assert all(
        layout.boundary_schedule(m_tiles, npp, world, r, 256) is None
        for r in range(world)
    )


@pytest.mark.parametrize(
    "m_tiles, npp, world", [(16, 5, 8), (32, 9, 4), (64, 9, 8), (128, 9, 4)]
)
def test_order_chunk_plan_on_the_kernels_order_is_the_wave_plan(m_tiles, npp, world):
    for rank in (0, world - 1):
        order = layout.rotated_order(m_tiles, npp, world, rank)
        assert layout.order_chunk_plan(
            order, m_tiles, npp, world, rank, 256
        ) == layout.waves_chunk_plan(m_tiles, npp * world, 256)


def test_order_chunk_plan_under_the_boundary_schedule():
    """70B at M=8192 (256x256): the last chunk is the 4 row tiles the schedule
    leaves in the last wave, where the kernel's order leaves 7."""
    order = layout.boundary_schedule(32, 5, 8, 0, 256)
    plan = layout.order_chunk_plan(order, 32, 5, 8, 0, 256)
    assert plan == (6, 6, 7, 9, 4)
    assert layout.waves_chunk_plan(32, 40, 256)[-1] == 7


# --------------------------------------------------------------------------
# the 4-wave GEMM's ISA (no GPU: compiled for gfx950, never launched)
# --------------------------------------------------------------------------

#: Compiles the 4-wave kernel (argv: fused | local, M, N, K) with the GPUs
#: hidden. FlyDSL 0.5 returns before the launch under COMPILE_ONLY; 0.4 dumps
#: the ISA, then fails to load the module.
_ISA_WORKER = r"""
import sys

import flydsl.expr as fx
import torch

from mori.ops.gemm_a2a.kernels_fused_bf16_4w import compile_bf16_gemm_a2a_4w
from mori.ops.gemm_a2a.layout import a2a_config

fuse = sys.argv[1] == "fused"
m, n, k = map(int, sys.argv[2:5])
cfg = a2a_config(world_size=8, m=m, n=n, block_m=256, block_n=256, staged=fuse)
launch = compile_bf16_gemm_a2a_4w(cfg, 0, K=k, fuse=fuse)
a = torch.empty(m * k, dtype=torch.int16)
b = torch.empty(n * k, dtype=torch.int16)
c = torch.empty(m * n, dtype=torch.bfloat16)
try:
    launch(a, b, c, m, n, 0, 0, stream=fx.Stream(None))
except Exception as e:
    print(f"no launch: {type(e).__name__}")
"""


def _isa_instructions(text):
    """A final_isa.s's instructions: no directives, labels or comments."""
    out = []
    for line in text.splitlines():
        s = line.split(";")[0].strip()
        if s and not s.startswith(".") and not s.endswith(":"):
            out.append(s)
    return out


@pytest.mark.parametrize("mode", ["fused", "local"])
def test_bf16_4w_reads_its_accumulators_only_after_the_finish(tmp_path, mode):
    """The 4-wave mainloop's MFMAs are inline asm on AGPR accumulators the loop
    carries, and LLVM inserts no wait states after an MFMA it cannot see. So a
    copy of an accumulator at the loop's entry, back-edge or exit would read
    it before the MFMA wrote it: a wrong C with no error. Today's toolchains
    coalesce every accumulator PHI: no AGPR is copied, and the store's
    v_accvgpr_reads follow the last MFMA, after _finish's s_nops. A FlyDSL or
    LLVM that does otherwise fails here. K=1024 takes the loop (16 K tiles:
    tile 0, six pairs, three more)."""
    pytest.importorskip("flydsl")
    dump = tmp_path / "dump"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_COMPILE_COMPILE_ONLY="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(dump),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "cache"),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _ISA_WORKER, mode, "640", "4096", "1024"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    files = list(dump.rglob("*_final_isa.s"))
    assert len(files) == 1, proc.stdout[-3000:] + proc.stderr[-3000:]
    ins = _isa_instructions(files[0].read_text())
    mfma = [i for i, s in enumerate(ins) if s.startswith("v_mfma")]
    reads = [i for i, s in enumerate(ins) if s.startswith("v_accvgpr_read")]
    assert mfma and reads, (len(mfma), len(reads))
    copies = [s for s in ins if s.startswith(("v_accvgpr_write", "v_accvgpr_mov"))]
    assert not copies, copies[:8]
    assert reads[0] > mfma[-1], "an accumulator is read before the last MFMA"
    pad = ins[mfma[-1] + 1 : reads[0]]
    assert pad.count("s_nop 7") >= 3, pad


# --------------------------------------------------------------------------
# multi-rank: the modes agree
# --------------------------------------------------------------------------


#: Back-to-back distributed launches outrun SDMA queue teardown: the next
#: process then fails in hsaKmtCreateQueueExt (anvil.cpp:237), or aborts in the
#: bootstrap allgather that follows it. gemm_ar's equivalent file was written
#: without this and three of its cases went red on main; do not remove.
_SETTLE_SECONDS = 20
_QUEUE_EXHAUSTED = "anvil.cpp"


def _run_bench(world_size, mode, m, n, k, extra=()):
    """One benchmark process group, retried once if its queues were not free.

    Returns rank 0's record, with ``outhash`` {rank: sha256} when the launch
    asked for ``--print-hash``."""
    result = _spawn_bench(world_size, mode, m, n, k, extra)
    if result is None:
        time.sleep(_SETTLE_SECONDS * 3)
        result = _spawn_bench(world_size, mode, m, n, k, extra, last=True)
    return result


def _spawn_bench(world_size, mode, m, n, k, extra=(), last=False):
    """One launch. Returns None if it lost the queue race and may be retried."""
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={world_size}",
        str(BENCH),
        "--mode",
        mode,
        "-m",
        str(m),
        "-n",
        str(n),
        "-k",
        str(k),
        "--warmup",
        "1",
        "--iters",
        "3",
        *extra,
    ]
    result = kfd_settle.run(
        command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=1200
    )
    output = result.stdout + result.stderr
    if result.returncode != 0:
        if _QUEUE_EXHAUSTED in output and not last:
            return None
        raise AssertionError(output)
    records = [
        json.loads(line.removeprefix("RESULT_JSON "))
        for line in output.splitlines()
        if line.startswith("RESULT_JSON ")
    ]
    assert len(records) == 1, output
    # Matched anywhere: unbuffered ranks' records can run together on one line.
    hashes = {
        rank: sha
        for rank, sha in re.findall(r"OUTHASH \S+? rank=(\d+) ([0-9a-f]{64})", output)
    }
    if hashes:
        records[0]["outhash"] = hashes
    return records[0]


def _gpus():
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


requires_8_gpus = pytest.mark.skipif(_gpus() < 8, reason="needs 8 GPUs")


@requires_8_gpus
@pytest.mark.parametrize(
    "m, n, block_m, block_n",
    [
        (512, 8 * 384, 128, 128),
        (512, 8 * 512, 128, 256),
        (384, 8 * 384, 256, 256),
        (640, 8 * 512, 256, 256),
    ],
    ids=["bn128", "bn256", "ragged-partial", "partial"],
)
def test_bf16_split_and_fused_land_the_same_bytes(m, n, block_m, block_n):
    """The bf16 GEMM (kernels_fused_bf16.py) in every staging mode. A tile's
    accumulation does not depend on the mode, so split-rccl, split-sdma and
    fused-sdma deliver the same recv bytes on every rank, each within bf16's
    rounding of the fp32 reference. A 384-column shard takes the 128-wide tile
    (8-byte stores), or two 256-wide ones, the second shifted back over the
    first (a ragged shard); a 512-column one the 256-wide pair. 384 and 640
    rows at block_m=256 end in a partial row tile, whose chunks count and post
    in 128-row granules. At 256x256 the 4-wave GEMM (kernels_fused_bf16_4w.py)
    runs each element's MFMAs in the same order, so it lands the same bytes as
    the 8-wave one, plain and fused."""
    by_mode = {}
    runs = [
        (mode, 8) for mode in ("gemm-only", "split-rccl", "split-sdma", "fused-sdma")
    ]
    if (block_m, block_n) == (256, 256):
        runs += [("gemm-only", 4), ("fused-sdma", 4)]
    for mode, waves in runs:
        extra = ["--quant", "bf16", "--print-hash", "--waves", str(waves)]
        extra += ["--block-m", str(block_m), "--block-n", str(block_n)]
        if mode == "fused-sdma":
            extra += ["--chunks", "2"]
        rec = _run_bench(8, mode, m, n, 1024, extra)
        assert rec["validated"] and rec["rel_l2"] < 3e-3, rec
        assert rec["quant"] == "bf16" and rec["waves"] == waves, rec
        by_mode[mode if waves == 8 else f"{mode}/4w"] = rec["outhash"]
    assert len(by_mode["split-rccl"]) == 8, by_mode
    assert by_mode["split-sdma"] == by_mode["split-rccl"], by_mode
    assert by_mode["fused-sdma"] == by_mode["split-rccl"], by_mode
    if (block_m, block_n) == (256, 256):
        assert by_mode["gemm-only/4w"] == by_mode["gemm-only"], by_mode
        assert by_mode["fused-sdma/4w"] == by_mode["fused-sdma"], by_mode


@requires_8_gpus
@pytest.mark.parametrize("k", [128, 192, 256, 320])
def test_bf16_4w_k_paths_land_the_8w_bytes(k):
    """The 4-wave mainloop's K paths that K=1024 (16 K tiles: tile 0, a loop
    of six pairs, three more) does not take: K=128 and 192 (2 and 3 tiles)
    run unrolled whole, K=256 (4) has a zero-trip loop, and K=320 (5) a
    two-tile tail. Fused at M=640, a partial row tile, the 4-wave GEMM lands
    the 8-wave one's bytes on every rank."""
    by_waves = {}
    for waves in (8, 4):
        extra = ["--quant", "bf16", "--print-hash", "--waves", str(waves)]
        extra += ["--block-m", "256", "--block-n", "256", "--chunks", "2"]
        rec = _run_bench(8, "fused-sdma", 640, 8 * 512, k, extra)
        assert rec["validated"] and rec["rel_l2"] < 3e-3, rec
        assert rec["waves"] == waves, rec
        by_waves[waves] = rec["outhash"]
    assert len(by_waves[8]) == 8, by_waves
    assert by_waves[4] == by_waves[8], by_waves
