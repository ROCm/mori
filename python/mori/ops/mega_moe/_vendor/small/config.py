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
# Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License (aiter). Generated from aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py
# (_fused_config + _tune_m31_ep4_small at (8, 16, 6144, 3072), a8w4) and mega_moe_small_m.py (_launcher,
# _kernel_knobs) by ~/tmp/mm1214/design/c13_dport/gen_small_config.py, plus mori's measured OVERRIDES. Do not
# edit by hand.
"""compile_mega_moe_stage1 kwargs of the small-input kernel per (capacity, token bucket), MiniMax M3 EP8."""

from bisect import bisect_left

#: (world, experts per rank, hidden, inter, topk) the table is generated for
LAYOUT = (8, 16, 6144, 3072, 4)
#: per-capacity (direct_done != 0, tok_counters, bf16_head_tokens, local_counts): equal in every bucket
PROTOCOL = {256: (True, True, 4, False), 512: (True, True, 4, False)}
#: {cap: {bucket: kwargs}}; swiglu_limit / act / num_cu are replaced by the op's at runtime
KERNEL_KWARGS = {
    256: {
        1: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=64,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=True,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        4: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=128,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        8: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        16: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=96,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        32: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        64: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        128: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=0,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(2, 2),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        256: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
    },
    512: {
        1: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=64,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=True,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        4: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=128,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        8: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        16: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=96,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        32: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        64: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        128: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=0,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(2, 2),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        256: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        512: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=16,
            fuse_npes=8,
            fuse_topk=4,
            fuse_cap=4096,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 4096, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(2, 8),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
    },
}
#: compile kwargs OVERRIDES may add to aiter's rows (mori's kernel knobs and aiter's comb_flag_first; default off)
EXTRA_KWARGS = (
    "comb_flag_first",
    "plan_fast",
    "prod_lean",
    "comb_lean",
    "prod_ptr",
    "g2_pf",
    "g1_sk",
    "g1_sk_alt",
    "pair_plan",
    "prod_early",
    "g1_rev",
    "w1_touch",
    "pg_touch",
    "sh_wcm",
    "g_deal",
    "g1_hand",
    "front_split",
    "w2s_touch",
)
#: flag / fence kwargs kept equal in every bucket of a capacity, by choice (one flag scheme per capacity; peers and the
#: next call read the same words either way); the others (ring depths, split-K, pairing, num_dispatch_cu) may differ
PROTOCOL_KWARGS = ("comb_flag_first", "plan_fast", "prod_lean", "comb_lean", "prod_ptr")
#: mori's measured changes (M3 EP8, per extra call of back-to-back calls, both build orders): bucket 128 streams W1
#: (-38..-49 us cold at T 96-191); every bucket: one source-flag poll per XCD, lean flag fences, peer bases in the
#: table (plan_fast, prod_lean, comb_lean, comb_flag_first, prod_ptr); buckets 1 / 4: three W2 steps in flight and
#: split-K of the second GEMM1 round (g2_pf, g1_sk); buckets 1-128: the producers send their rows before the
#: entry state's loads, each wave quantizing a share of the row (prod_early 7: front -1.5..-2.2 us; per call
#: -1..-3 cold at T 1-64, -1..-1.6 warm at T 2-8, warm T 16-64 within noise; bucket 256 at cap 256 without the
#: per-wave share, prod_early 3: -0.4..-3.3 at T 192-256, neutral at cap 512); buckets 32-128: more producer
#: CTAs (num_dispatch_cu); buckets 256 / 512 and cap 512's 128: two W2 steps in flight (g2_pf; bucket 512: -10..-12
#: us at T 384-512; bucket 128: the GEMM2 K loop 21-24 -> 17-19 us at T 96-176)
#: and 128-row GEMM1 pairs
#: past one round of units, not on a rank that reads W1 cached (pair_plan; zipf T 192-256: +10..+37 us with pairs
#: there).
#: g1_hand 48 (cap 512 buckets 64 / 128 below) is g1_hand 16 with each unit claimed exactly once whatever the
#: CTA -> XCD dispatch: vs 16, T 64-208 -1.0..+1.2 us a call (mean +0.3; A/A -2.6..+2.5).
#: Cap 512 buckets 64 / 128 (and 176, 128's build): an XCD slice of 32-48 GEMM1 units dealt statically at 1-2 units a
#: CU, none idle (g1_hand 16; chain 8, both orders, warm and cold: T 88-176 -1.1..-6.0 us a call, T 128 -3.0..-4.3 in
#: 10 rounds; T 64 and 192-208 within noise; not bucket 32: +0.7..+2.2).
#: Routed, fewer producer CTAs, each wave a token (prod_early 3): 64 in bucket 256 and (cap 512) 32 in bucket 512, and
#: 64 in bucket 32 (prod_early 7). Chain 8, both orders, warm and cold, against 224 / 224 / 384: cap 512 T 256-376
#: -1.5..-7.7 us a call, T 216 -0.7..-3.7, T 384-512 -3.8..-13.3; cap 256 T 192-208 / 248-256 -0.4..-4.2, T 216-240
#: -2.6..+1.2 (mean -0.6); T 24 -1.0..-3.4, T 32-40 within the A/A spread at both caps. 16 / 48 at bucket 512 and 32 /
#: 48 at 256 lose at some T; buckets 64-176 gain nothing from 64-256 producers. Zipf at cap 512: bucket 512 -5..-9,
#: bucket 256 level (T 288 +1..+3).
#: Together vs aiter's rows + bucket 128's b_nt: T 1-5 -4..-21 us, 8-24 within ~2 (noise), 32-224 -2..-8, 240-256
#: -27..-36 when a rank has more m-tiles than one grid round (21), else -1..-7 (cap 512 T 256-448 -14..-35)
OVERRIDES = {
    256: {
        1: dict(
            g2_pf=3,
            g1_sk=4,
            g1_sk_alt=True,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        4: dict(
            g2_pf=3,
            g1_sk=4,
            g1_sk_alt=True,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        8: dict(
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        16: dict(
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        32: dict(
            num_dispatch_cu=64,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        64: dict(
            num_dispatch_cu=384,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        128: dict(
            b_nt=3,
            num_dispatch_cu=384,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        256: dict(
            pair_plan=497,
            g2_pf=2,
            num_dispatch_cu=64,
            prod_early=3,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
    },
    512: {
        1: dict(
            g2_pf=3,
            g1_sk=4,
            g1_sk_alt=True,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        4: dict(
            g2_pf=3,
            g1_sk=4,
            g1_sk_alt=True,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        8: dict(
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        16: dict(
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        32: dict(
            num_dispatch_cu=64,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        64: dict(
            num_dispatch_cu=384,
            g1_hand=48,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        128: dict(
            b_nt=3,
            g2_pf=2,
            num_dispatch_cu=384,
            g1_hand=48,
            prod_early=7,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        256: dict(
            pair_plan=497,
            g2_pf=2,
            num_dispatch_cu=64,
            prod_early=3,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
        512: dict(
            pair_plan=497,
            g2_pf=2,
            num_dispatch_cu=32,
            prod_early=3,
            plan_fast=3,
            prod_lean=True,
            comb_lean=3,
            comb_flag_first=True,
            prod_ptr=True,
        ),
    },
}


# --- MiniMax M3.1 EP4 (mori) ----------------------------------------------------------------------
# Generated from aiter 66f3ad1ee5 mega_moe_config.py: _fused_config(bucket, cap, 4, 32, 6144, 3072, "a8w4") (aiter's
# native layout of this kernel, with _tune_m31_ep4_small) through _launcher / _kernel_knobs, by
# ~/tmp/mm1214/work/r17e_tools/gen_small_config_ep4.py. Differs from the EP8 rows in the layout fields and bucket 32's
# 32-row m-tiles (aiter: 32 rows up to 128 tokens an EP group).
LAYOUT_EP4 = (4, 32, 6144, 3072, 4)
PROTOCOL_EP4 = {256: (True, True, 4, False), 512: (True, True, 4, False)}
KERNEL_KWARGS_EP4 = {
    256: {
        1: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=64,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=True,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        4: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=128,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        8: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        16: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=96,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        32: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        64: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        128: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=0,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(2, 2),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        256: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=1024,
            fuse_mtpr=256,
            fuse_scale_dim=192,
            fused=(256, 256, 1024, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
    },
    512: {
        1: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=64,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=True,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        4: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=1,
            num_dispatch_cu=128,
            waves_per_eu_hint=1,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=2,
            direct_done=8,
            tok_done=True,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        8: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        16: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=96,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        32: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=32,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=128,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        64: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        128: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=0,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(2, 2),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        256: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(0, 0),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
        512: dict(
            model_dim=6144,
            inter_dim=3072,
            experts_per_rank=32,
            fuse_npes=4,
            fuse_topk=4,
            fuse_cap=2048,
            fuse_mtpr=512,
            fuse_scale_dim=192,
            fused=(256, 256, 2048, 256),
            num_cu=256,
            sort_block_m=64,
            tile_n=256,
            num_waves=4,
            grid_mult=2,
            num_dispatch_cu=224,
            waves_per_eu_hint=2,
            b_nt=3,
            swiglu_limit=7.0,
            a_dtype="fp8",
            act="swigluoai",
            g2_early=(2, 8),
            head_uniform=False,
            g2_epi_lean=0,
            direct_done=8,
            tok_done=False,
            tok_counters=True,
            bf16_head_tokens=4,
            stream_w=False,
            n_major=0,
            comb_fp8_flat=False,
            local_counts=False,
            g1_pair=False,
            g2_wide_fp8=False,
            n_major_halves=False,
            comb_hot_reducers=0,
            bf16_rows_always=True,
        ),
    },
}
#: mori's changes at EP4: EP8's, measured again at EP4 (4 ranks, cap 512, T 1-512, warm and 1 GiB cold, both arm
#: orders; each set dropped alone): split-K + three W2 steps at T 1-4 (-3..-7 us), producers first at T 4-176
#: (-3..-10), streamed W1 in bucket 128 (warm -6..-15, cold -46..-60 us at T 96-176), 128-row pairs + two W2 steps at
#: T 512 (-41..-49), the lean flag set (-2..-8 where it shows); not the extra producer CTAs of buckets 32-128 (no
#: gain in either order: -4..+6 us), so their num_dispatch_cu stays aiter's.
#: EP4 only (4 ranks, cap 512, chain of 4 back-to-back calls, both build orders, warm and 1 GiB cold): in
#: buckets 64-256 every rank has 32 one-expert m-tiles, 1.5 rounds of GEMM1 units over the grid. The producers, the
#: faster CTA of their CU (~48 vs ~77 us a unit), claim last: g1_rev hands them a slice's first m-tiles, and in
#: buckets 64 / 128 every CTA stays in GEMM1 until its slice is claimed (g2_early off), so the producers also run the
#: second round (T 128: the last m-tile's GEMM1 ends ~27 us earlier), with two W2 steps in flight (g2_pf); buckets
#: 64 and 128 are then one build but for bucket 128's front_split (aiter's bucket 64 already has g2_early off).
#: Per call vs without: T 48-95 -2 / -4 us (warm / cold), 96-176 -1..-9 / -7..-14, 192-208 -1..-4 / -3..-7, 256
#: -1..-5, 216 neutral.
#: Buckets 64 and 128 also load the first 6 K steps of each CTA's first GEMM1 unit into L2 while the plan waits,
#: bucket 256 the first 3 (w1_touch; GEMM1's first round streams W1 from HBM; 6 steps change bucket 256's K-loop
#: waits). Per extra call of a chain of 8, both build orders: 6 steps (two rounds) cold T 48-144 -5.2..-7.4 us (5/5
#: rounds), T 160-176 -0.9..-4.4; 3 steps (four rounds) cold T 192-256 +0.6..-3.6, mostly below 0; warm -3.0..+2.3
#: with no common sign (A/A at T 16: up to +2.7). Not at EP8 (+1..+7 us cold) nor bucket 512 (two m-tiles an
#: expert: the guessed unit is wrong).
#: Bucket 128 deals the m-tiles to the XCD slices by row count (g_deal): a slice's GEMM2 end follows its rows
#: (correlation +0.4..+0.8 over the XCDs of a rank at T 128-256), and the expert-order slices of 4 m-tiles hold
#: 48-83 rows at T 128 against 59-70 dealt. Chain of 8, both orders, three runs: warm T 128-160 -1..-4 us, cold
#: T 96-176 -2..-7. Not bucket 64 (T 64-88 -2..+0.7 warm), 256 (+1..+3 warm at T 208-256) nor EP8 (+1..+5).
#: Bucket 128 (T 96-159, and its copy 192 T 160-223) sends the token rows in two K halves
#: (front_split=20: chunks 0-3 of 6 with the scales, counts and slots, a phase-1 source flag, then chunks 4-5 without
#: a producer barrier): the plan and GEMM1 start on the first part, each GEMM1 unit checks the final flags before K
#: step 32. Per call (chain 8, both orders) warm T 112-184 -1.6..-4.7 us, cold T 128-184 -1.5..-5.3; T 96-112 within
#: +-2. Not bucket 64 (sign follows the arm order), bucket 256 (T 192-224 0..+2.8) nor EP8.
#: Bucket 512 (cap 512): 128 producer CTAs, each wave a token (prod_early 3), against 224: T 384-512 -0.5..-7.3 us a
#: call, mean -3 (chain 8, both orders, warm and cold, three runs); 160 / 192 smaller, 64 / 96 / 32 +6..+8 at T 384.
#: Buckets 32-128 lose with fewer producers (bucket 128: +5..+10 us at T 128-176 with 64-176 and prod_early 3); bucket
#: 256 keeps its row (prod_early 3 at 224: -0.1..-3.2, below 1 %).
_EP4_ROWS = {
    64: dict(g1_rev=64, g2_pf=2, w1_touch=6),
    128: dict(
        g1_rev=64, g2_early=(0, 0), g2_pf=2, w1_touch=6, g_deal=1, front_split=20
    ),
    256: dict(g1_rev=64, w1_touch=3),
    512: dict(num_dispatch_cu=128, prod_early=3),
}
#: EP8's overrides EP4 does not take: every bucket's producer CTAs and g1_hand, and cap 512 bucket 256's prod_early
_EP8_ONLY = ("num_dispatch_cu", "g1_hand")
_EP8_ONLY_AT = {(512, 256): ("prod_early",)}
OVERRIDES_EP4 = {
    cap: {
        b: {
            **{
                k: v
                for k, v in o.items()
                if k not in _EP8_ONLY + _EP8_ONLY_AT.get((cap, b), ())
            },
            **_EP4_ROWS.get(b, {}),
        }
        for b, o in rows.items()
    }
    for cap, rows in OVERRIDES.items()
}
#: mori w2s_touch=3 (cap 512): GEMM2 reads the W2 scales through L2 and a cold call misses them (GEMM2 unit median
#: EP8 T 128 20.7 us warm, 24.0 cold); every CTA loads its XCD's share of them while the plan waits. Per call of a
#: chain of 8, both orders, 1 GiB cold: EP8 T 64-88 -5..-7 us, T 256 -3; EP4 T 16-32 -9..-12, T 88-256 -1..-5;
#: warm within +-2. Not EP8 8 / 16 (warm +1..+3) nor 512 (cold -1.4), EP8 128 / 176 (cold 0, warm +1..+3), EP4 8
#: (warm +2.6 in one order) or 512 (two m-tiles an expert: the guess misses).
W2S_BUCKETS = {LAYOUT: (64, 256), LAYOUT_EP4: (16, 32, 64, 128, 256)}
for _rows, _bs in (
    (OVERRIDES[512], W2S_BUCKETS[LAYOUT]),
    (OVERRIDES_EP4[512], W2S_BUCKETS[LAYOUT_EP4]),
):
    for _b in _bs:
        _rows[_b] = {**_rows[_b], "w2s_touch": 3}
#: {layout: (PROTOCOL, KERNEL_KWARGS, OVERRIDES)}
TABLES = {
    LAYOUT: (PROTOCOL, KERNEL_KWARGS, OVERRIDES),
    LAYOUT_EP4: (PROTOCOL_EP4, KERNEL_KWARGS_EP4, OVERRIDES_EP4),
}
LAYOUTS = tuple(TABLES)
#: mori's token buckets past aiter's, {layout: {cap: {bucket: source}}}: the bucket runs its source's row, OVERRIDES
#: included (its own entry on top). EP8 cap 512's 176: T 152-215 on bucket 128's build (prod_early, 384 producer
#: CTAs), so T 192-215 leave bucket 256 (per extra call T 192-208: -1..-3 us, front -1.4, GEMM1 -3..-5). Not T 216+:
#: without pair_plan a rank past 21 m-tiles runs two GEMM1 rounds (+10..+15 us; simulated: 0.45 % of uniform calls at
#: T 216, 6 % at 224), and with it the build loses its gain (+1..+2 us when no pairs form).
#: EP4's 192: T 160-223 on bucket 128's build, so T 192-223 leave bucket 256 for front_split (per call, chain of 8,
#: both orders, caps 256 and 512: uniform warm -1.9..-5.8 us, cold -3.2..-7.7; zipf -2.2..-12.7 as the mean of the
#: two orders; hot within the A/A spread; the build without front_split: -1.6..+0.1). Routed only (SH_SKIP_EXTRA).
EXTRA_BUCKETS = {
    LAYOUT: {512: {176: 128}},
    LAYOUT_EP4: {256: {192: 128}, 512: {192: 128}},
}
#: extra buckets the shared-expert mode does not take: EP4's 192 is for bucket 128's front_split, which shared drops
SH_SKIP_EXTRA = {LAYOUT_EP4: (192,)}


def _extra(cap: int, layout: tuple, shared: bool = False) -> dict:
    extra = EXTRA_BUCKETS.get(tuple(layout), {}).get(cap, {})
    skip = SH_SKIP_EXTRA.get(tuple(layout), ()) if shared else ()
    return {b: src for b, src in extra.items() if b not in skip}


def _row(cap: int, bucket: int, layout: tuple = LAYOUT) -> dict:
    _, rows, ovr = TABLES[tuple(layout)]
    src = _extra(cap, layout).get(bucket, bucket)
    ov = ovr.get(cap, {})
    row = {**rows[cap][src], **ov.get(src, {})}
    return row if src == bucket else {**row, **ov.get(bucket, {})}


def caps(layout: tuple = LAYOUT) -> tuple:
    """The token capacities of a layout's tables."""
    return tuple(TABLES[tuple(layout)][1])


def _rows(cap: int, layout: tuple = LAYOUT) -> dict:
    keys = sorted({*TABLES[tuple(layout)][1][cap], *_extra(cap, layout)})
    return {b: _row(cap, b, layout) for b in keys}


def protocol(kw: dict) -> tuple:
    """A bucket's launch protocol: PROTOCOL's fields, then PROTOCOL_KWARGS (0 when absent)."""
    head = (
        bool(kw["direct_done"]),
        kw["tok_counters"],
        kw["bf16_head_tokens"],
        kw["local_counts"],
    )
    return head + tuple(int(kw.get(k, 0)) for k in PROTOCOL_KWARGS)


def coh0_kwargs(kw: dict) -> dict:
    """The changes a coh-0 runtime makes to a bucket's kwargs: no lean fences (they need written-through stores)."""
    out = {}
    if kw.get("prod_lean"):
        out["prod_lean"] = False
    if int(kw.get("comb_lean", 0)) & 1:
        out["comb_lean"] = int(kw["comb_lean"]) & ~1
    return out


def _check_protocol(layout: tuple):
    # every bucket of a runtime speaks one launch protocol (aiter SM:2318-2326)
    proto, table, ovr = TABLES[layout]
    for cap in table:
        extra = _extra(cap, layout)
        for b, src in extra.items():
            assert b not in table[cap] and src in table[cap], (cap, b, src)
        for b, o in ovr.get(cap, {}).items():
            src = extra.get(b, b)
            assert src in table[cap] and set(o) <= set(table[cap][src]) | set(
                EXTRA_KWARGS
            ), f"OVERRIDES[{cap}][{b}]: {o}"
        rows = _rows(cap, layout)
        assert all(
            kw["grid_mult"] == 1 or kw["waves_per_eu_hint"] >= 2 for kw in rows.values()
        )
        p = {protocol(kw) for kw in rows.values()}
        assert (
            len(p) == 1 and next(iter(p))[:4] == proto[cap]
        ), f"cap {cap}: buckets disagree on the protocol: {p}"
        td = {kw["fused"][0] for kw in rows.values() if kw["tok_done"]}
        assert len(td) <= 1, f"cap {cap}: tok_done buckets disagree on block_n: {td}"


for _lay in LAYOUTS:
    _check_protocol(_lay)


def buckets(cap: int, layout: tuple = LAYOUT, shared: bool = False) -> tuple:
    """Token buckets of a capacity, ascending (``shared``: the shared-expert mode's)."""
    return tuple(sorted({*TABLES[tuple(layout)][1][cap], *_extra(cap, layout, shared)}))


def nearest_token_bucket(tokens: int, bucket_list) -> int:
    """aiter mega_moe_config.nearest_token_bucket (CFG:911-920)."""
    if tokens <= 0:
        raise ValueError(f"tokens must be positive, got {tokens}")
    index = bisect_left(bucket_list, tokens)
    if index == 0:
        return bucket_list[0]
    if index == len(bucket_list):
        return bucket_list[-1]
    lower, upper = bucket_list[index - 1], bucket_list[index]
    return upper if upper - tokens <= tokens - lower else lower


def max_tokens(
    cap: int, bucket: int, layout: tuple = LAYOUT, shared: bool = False
) -> int:
    """The largest token count a rank sends to the bucket (nearest_token_bucket, at most cap)."""
    bl = buckets(cap, layout, shared)
    return max(t for t in range(1, cap + 1) if nearest_token_bucket(t, bl) == bucket)


def check_kwargs(
    cap: int, bucket: int, kw: dict, layout: tuple = LAYOUT, shared: bool = False
) -> None:
    """Host-side limits of a bucket's kwargs: prod_early bit 4 puts every token on its own producer CTA."""
    top = max_tokens(cap, bucket, layout, shared)
    if int(kw.get("prod_early", 0)) & 4 and kw["num_dispatch_cu"] < top:
        raise ValueError(
            f"cap {cap} bucket {bucket}: prod_early bit 4 needs num_dispatch_cu >= {top}, "
            f"got {kw['num_dispatch_cu']}"
        )


for _lay in LAYOUTS:
    for _cap in caps(_lay):
        for _b, _kw in _rows(_cap, _lay).items():
            check_kwargs(_cap, _b, _kw, _lay)


def kernel_kwargs(
    cap: int,
    bucket: int,
    *,
    swiglu_limit: float,
    act: str,
    num_cu: int = 256,
    layout: tuple = LAYOUT,
) -> dict:
    """A copy of the bucket's kwargs (OVERRIDES applied) with the op's activation.

    Not yet the kernel's: SmallPath applies coh0_kwargs on a coh-0 runtime and small.compile_kwargs turns
    prod_ptr=True into the window offsets.
    """
    kw = _row(cap, bucket, layout)
    kw.update(swiglu_limit=float(swiglu_limit), act=act, num_cu=int(num_cu))
    return kw


# --- shared-expert mode (MegaMoeOp(shared_inter=inter)); kept apart from the routed tables above ---------------


#: shared-expert mode, buckets below 128 rows: at most this many producer CTAs, so the GEMM1 units find CTAs
#: without a producer (M3 EP8 chain of 8 layers, T 24-88: -2..-4 us; bucket 128: +3..+6, kept at 384, as its copy 176)
SH_DISPATCH_CU, SH_DISPATCH_CU_BELOW = 224, 128
#: shared-expert mode takes these keys of a bucket back to aiter's row: EP4 bucket 64's g1_rev / g2_pf (_EP4_ROWS)
#: rest on the producers claiming GEMM1 last, which the shared units change (M3 EP4 chain of 8 layers, warm, both
#: orders: T 48-64 -12..-15 us, T 80-88 -4..-6; g2_pf alone -1..-5, g1_rev alone -1..+3); w1_touch (routed
#: 6 / 6 / 3 next to the shared units: cold T 64-128 -1..-6 us, warm T 88-176 +0..+5); and g_deal and
#: front_split, which the kernel refuses next to the shared units; w2s_touch (every bucket: 0), likewise; EP4
#: bucket 256's g1_rev (its 64 producers: T 288-383 -2..-7 us warm and cold, both orders; T 192-256 within +-1.5)
SH_AITER_KEYS = {
    # g1_hand: routed-only (the kernel refuses it next to the shared units)
    LAYOUT: {0: ("g1_hand", "w2s_touch")},
    LAYOUT_EP4: {
        0: ("w2s_touch",),
        64: ("g1_rev", "g2_pf", "w1_touch"),
        128: ("w1_touch", "g_deal", "front_split"),
        256: ("w1_touch", "g1_rev"),
    },
}
#: shared-expert mode adds these compile kwargs to a bucket's row (M3 EP4 chain of 8 layers, both orders, us a call;
#: nearest buckets: 16 = T 12-23, 32 = 24-47, 64 = 48-95, 128 = 96-191, 256 = 192-383, 512 = 384-512). A call has
#: 48 shared GEMM1 units per 64 rows; the 2 x (255 - producers) CTAs on producer-free CUs take them when they fit.
#: - pg_touch=16: in the plan wait the first 48 claimers of each XCD load one dword of every 128 B line of the XCD's
#:   eighth of the shared gate_up and its scales (cold T 16-192 -4..-16, T 256 -1..-4; warm -4..+3; T 512 +0..+5,
#:   so not in bucket 512); bucket 128 17, also one dword a 64 KiB of the shared down weight and its scales (T 96-191
#:   -0.1..-3.2 warm and cold, both orders; buckets 16-64 / 256 -0.9..+1.1, so not there);
#: - sh_wcm=515 in buckets 16 / 32 (one shared m-tile, so each weight line is read once): the shared GEMM1 weights
#:   sc0 nt, GEMM2 nt (T 12-47 cold -3..-6, warm -0.4..-3.7; not bucket 64, whose T 65-95 read them twice: T 88
#:   warm +3..+4);
#: - producer CTAs (num_dispatch_cu; the rows': 96 / 128 / 224 in buckets 16 / 32 / 64-512): bucket 16 160, its rows
#:   sent sooner (T 12-23 -1..-5 warm and cold; bucket 32 at 160 +-1). Fewer elsewhere, so the units fit the
#:   producer-free CTAs and more CTAs take them while the rows are sent: bucket 64 192 (126 CTAs, 96 units: T 65-128;
#:   T 88 -11..-14, T 48-64 +0..+1 with the touch); bucket 128 176 (158, 144 units: T 129-192) with prod_early 3, as
#:   bit 4's token a producer needs 191 (T 144-176 -16..-20, T 96-128 +0..+3; 128 / 96 / 64: +0..+11); bucket 256 64
#:   (382, 288 units: T 383; T 257-383 -18..-24 against 152, T 192-208 -0..+3, T 256 -3..0); bucket 512 32 (446, 384
#:   units: T 512; T 384-512 -21..-40 against 192, which was -0..-7 against 224)
#: EP8 (M3 EP8 cap 512 chain of 8 layers, both orders, warm and cold, us a call against 423ee58fc's shared config;
#: buckets 16 = T 12-23, 32 = 24-47, 64 = 48-95, 128 = 96-151 (cap 256: 96-191), 176 = 152-215, 256 = 216-383,
#: 512 = 384-512);
#: num_dispatch_cu here replaces SH_DISPATCH_CU's cap:
#: - pg_touch=16 in buckets 32-256 (not 16: T 12-23 warm +1..+4, cold -2..-6; not 512: +3..+5);
#: - 128 producers (254 producer-free CTAs hold the 48-240 shared GEMM1 units of T 33-320), prod_early 3 from bucket
#:   64 up: T 32-320 -12..-34 (T 128 165 -> 142 warm); 96 / 112 / 152 / 160 / 192 producers lose 2-30 us to it at
#:   T 64-320 (152 is level at T 192-208), prod_early 7 with 128 loses 13-14 at T 72-88;
#: - bucket 512: 32 producers (T 384-512 -22..-36)
#: - bucket 16: 120 producers (rows' 96): T 12-23 -2..-4 warm and cold, caps 512 and 256 (104 -0..-3, 112 / 128 -1..-4,
#:   160 -2..+3, 192 +5..+11);
#: - fewer line-touch CTAs (pg_touch bits 12-17; 0 = 48): bucket 128 32 (T 128-144 -1..-4, T 96-120 -2..+1; 24 / 16:
#:   cold T 96-112 +1..+2, 8: +8..+12), bucket 176 24 (T 152-208 -2..-4; 16 alike), bucket 256 36 (T 216-320
#:   -1..-4, T 344-383 -2..+2 with the order; 24 / 32 lose 1-4 at T 352-383, 40 gains less); 63 loses (T 128 +6..+10)
#: prod_early 0 in bucket 512 (EP8 and EP4): the shared builds keep the value they were measured with, not the routed
#: rows' 3
SH_KWARGS = {
    LAYOUT: {
        16: {"num_dispatch_cu": 120},
        32: {"pg_touch": 16, "num_dispatch_cu": 128},
        **{
            b: {"pg_touch": 16 | lc << 12, "num_dispatch_cu": 128, "prod_early": 3}
            for b, lc in ((64, 0), (128, 32), (176, 24), (256, 36))
        },
        512: {"num_dispatch_cu": 32, "prod_early": 0},
    },
    LAYOUT_EP4: {
        16: {"pg_touch": 16, "num_dispatch_cu": 160, "sh_wcm": 515},
        32: {"pg_touch": 16, "sh_wcm": 515},
        64: {"pg_touch": 16, "num_dispatch_cu": 192},
        128: {"pg_touch": 17, "num_dispatch_cu": 176, "prod_early": 3},
        256: {"pg_touch": 16, "num_dispatch_cu": 64},
        512: {"num_dispatch_cu": 32, "prod_early": 0},
    },
}

# every capacity's bucket rows stay valid in shared-expert mode (prod_early bit 4 needs a producer a token: EP8 cap
# 256's bucket 128 serves T 96-191, cap 512's T 96-151)
for _lay, _sh in SH_KWARGS.items():
    _bs = {b for c in caps(_lay) for b in buckets(c, _lay)}
    assert set(_sh) <= _bs, f"SH_KWARGS {_lay}: buckets {set(_sh) - _bs}"
    for _cap in caps(_lay):
        for _b in buckets(_cap, _lay):
            _kw = _row(_cap, _b, _lay)
            _bad = set(_sh.get(_b, {})) - set(_kw) - set(EXTRA_KWARGS)
            assert not _bad, f"SH_KWARGS {_lay} {_b}: unknown kwargs {_bad}"
            check_kwargs(_cap, _b, {**_kw, **_sh.get(_b, {})}, _lay)


def shared_kwargs(
    bucket: int, ksplit: int = 1, large_from: int = 0, num_dispatch_cu: int = 0
) -> dict:
    """A bucket's changes in shared-expert mode: the shared expert's tile and rings by the bucket's rows and the
    GEMM1 K split (shared_expert.shared_tile / shared_ring); the GEMM1 units on the CTAs of the CUs without a
    producer when one turn holds them, else on every CTA (``v41_sh_free`` 1; M3 chain of 8 layers: EP8 T 16 -10 us,
    EP4 T 16-40 -6..-11; aiter's 2 turns: +19..+32 us where they take two); below 128 rows at most
    SH_DISPATCH_CU producers (``num_dispatch_cu``: the bucket's); reducers that wait for every flag (no tok_done:
    the combine adds the routed sum to the shared rows once this rank's CTAs are past their shared units). The K
    split (``v41_shared``, 1 or 2) is the call's (SmallPath). ``large_from``: the 64-row tiles' first bucket (0:
    shared_expert's)."""
    from .shared_expert import shared_ring, shared_tile

    lf = {"large_from": large_from} if large_from else {}
    kw = dict(
        v41_shared_tile=tuple(shared_tile(bucket, ksplit, **lf)),
        v41_sh_ring=tuple(shared_ring(bucket, ksplit, **lf)),
        v41_sh_free=1,
        tok_done=False,
    )
    if num_dispatch_cu and bucket < SH_DISPATCH_CU_BELOW:
        kw["num_dispatch_cu"] = min(int(num_dispatch_cu), SH_DISPATCH_CU)
    return kw
