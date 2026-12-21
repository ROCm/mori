# Open conflicts, and claims with no source

Two records of this hardware grew side by side: the facts in `gfx950.md` and `gfx942.md`,
each with an ID and a scope, and the numbers the `cco-fusion` agent and this skill's
`arch/*.py` carried in their own text. Where they disagree, neither is settled. A bound or
a decision that rests on one of these quantities gives both values until the measurement in
the last column is made. The entries below say "the base" for the second record, as they
did when the two lived in separate skills.

## Quantities the two records disagree on

| Quantity | The base | Here | What would settle it |
|---|---|---|---|
| Fixed cost of one SDMA put | `ALPHA_PUT` 5.8 µs serial and `ALPHA_PIPE` 2.94 µs pipelined, at 60.9 GB/s per queue, about 6 and 3 µs at 1 KB (`.claude/skills/kernel-roofline-model/arch/gfx950.py`, `COST["sdma_put"]` and `COST["sdma_put_pipelined"]`, from `benchmark/cco/README.md`); a fixed ~6 µs dispatch cost (`.claude/skills/cco-sdma-api/SKILL.md`, "Transfer size") | 4.4-8.5 µs by how the put is issued (`G950-SDMA-01`); about 2 µs per extra packet (`G950-SDMA-02`); 2.5-3 µs per packet in a busy queue (`G950-SDMA-07`, in `cases.md`); `U-01` | one sweep at 8 ranks of put size against issue mode (a single put with its completion; puts back to back on one queue), fitting time = fixed cost + bytes / rate to each |
| xGMI ceiling per link, and bytes out per GPU with all 7 links busy | a 76.8 GB/s line rate per link and 410-470 GB/s out per GPU (`arch/gfx950.md`, "Topology": 470 from `gemm_ar/README.md`, 410 with no repo line); 470 GB/s out, about 67 per link (`arch/gfx950.py`, `xgmi`) | about 61.5 GB/s per link and direction at most (`G950-SDMA-06`; reads 61.4 in `G950-XGMI-03`); with every GPU at once, SDMA 58.1 per link (`G950-SDMA-06`) and CU stores about 334 GB/s out (`G950-XGMI-04`); `U-02` | every rank writing to all 7 peers at once, by SDMA and by CU stores, with large messages, reporting bytes out per GPU over the slowest rank's time |
| One link alone | about 55 GB/s (`arch/gfx950.py`, `xgmi`; `.claude/skills/known-issues/SKILL.md`, "Issue 1 — VMM peer traffic falls off XGMI onto PCIe / host memory") | CU reads 61.4 GB/s, CU stores 52-56 (`G950-XGMI-03`) | one pair and one direction with nothing else running: an SDMA put, CU reads and CU stores of 64 MiB in one run |
| CU pulls from all 7 peers | 413 GB/s per GPU, 59 per link, at 16-48 blocks (`arch/gfx950.py`, `lsa_pull`) | with every GPU pulling, about 55 per link (388 GB/s in) at 16-32 workgroups; 59.8-61.3 per link only when GPU 0 pulls alone (`G950-XGMI-04`); `U-10` | one loads-only pull kernel run by one GPU and by all eight at once, over block counts, in one run |
| HBM bandwidth | 7.0 TB/s (`arch/gfx950.py`, `hbm`); a local gather at ~7 TB/s (`cco-sdma-api/SKILL.md`, "Many small copies") | own memory, 1 GiB: read 5.2-5.3 TB/s, write 4.6 TB/s (`G950-XGMI-03`); `bound_latency.py`'s floor takes the vendor's 8.0 (`U-07`) | a streaming read, write and copy of 1 GiB on one GPU next to the local gather, counting bytes the same way (a copy's read and write both) |
| FP8 matrix-core peak | not measured, and an assumed peak is not allowed (`arch/gfx950.py`, `mfma_fp8`) | `bound_latency.py` defaults to the vendor's 5000 TFLOPS (`U-07`) | an MFMA-only kernel on gfx950 with every GPU busy, as `G942-MEAS-01` did on gfx942 |
| What releases a `postWaitMem` | a system-scope store, a peer put or signal, or a host write (`cco-fusion.md`, "Core design", rule 5; the flag writers in `cco-sdma-api/SKILL.md`, "postWaitMem / postWaitSignal") | only a plain system-scope store, not an atomic (`U-05`) | a queue parked on a local flag, released in turn by a CU store, a CU atomic, a peer `put` and a peer signal, each under a timeout |
| Which path reaches 53.7 GB/s per link | the SDMA scatter: 53.7 GB/s per link against the 76.8 line rate, CU stores ~44 GB/s, "82% of the SDMA scatter's 53.7" (`arch/gfx950.md`, "Transports"; `python/mori/ops/gemm_ar/README.md`), and CU stores at ~60% of the line rate against ~75% for the copy engine (`arch/gfx950.md`, from `gemm_a2a/README.md`) | 53.7 is CU stores at 64 workgroups, and SDMA reaches 58.1 (`G950-SDMA-06`); CU stores reach 44-48 per link in `G950-XGMI-04`, not reconciled with it | an SDMA scatter and a CU-store scatter of the same bytes in one run, timed the same way |

## Claims with no source in this repository

These were stated in the earlier "Measured on MI355X" section of
`.claude/agents/cco-sdma-fusion.md` (removed since). None was found in `python/`, `examples/`,
`benchmark/`, `docs/` or `.claude/` at `29e0c0868`. Do not use them in a bound or a
decision until each is measured or given a source.

| ID | Claim | Searched for | Nearest sourced fact |
|---|---|---|---|
| U-01 | A put with a signal costs about 4.3 µs + bytes / 59 GB/s on one queue | `4.3 us`, `59 GB/s` | `G950-SDMA-01`, `G950-SDMA-05`; ROCm/mori#859's description fits 5.8 µs + bytes / 60.9 GB/s |
| U-02 | The 7 peer links run concurrently at full rate, about 350 GB/s out per GPU | `3[45]x GB/s` | Measured since (C-004): `G950-XGMI-04`, every GPU at once, CU stores about 334 GB/s out per GPU and pulls 388 in, below one link's rate alone (`G950-XGMI-03`); known-issues' 340-390 GB/s are EP all-to-all figures |
| U-03 | Spreading peers over 8 lanes cuts a cross-device access from 10 µs to 2.5 µs | `10 us ... 2.5 us` | none |
| U-04 | An idle communication workgroup costs 4.6% of a GEMM2 | `4.6%`, idle CU or workgroup | none |
| U-05 | An engine-side wait (`post_wait_mem`) is released only by a plain system-scope store, not by an atomic | `postWaitMem` / `post_wait_mem` near store or atomic | none |
| U-06 | ATOMIC and FENCE signal packets cost the same | `ATOMIC`, `FENCE`, cost | `G950-SDMA-03` (ATOMIC vs COPY) |
| U-07 | MI355X peaks: HBM3E 8 TB/s; FP8 (and MXFP8) dense about 5 PFLOPS (vendor datasheet; `bound_latency.py`'s hardware-floor defaults) | `8 TB/s`, `PFLOPS` | `G950-MEAS-02` (a cold 10.5 MB read runs at 2561 GB/s), `G950-SDMA-06` (61.5 GB/s per link) |
| U-08 | gemm_ar's fp8-scatter epilogue (the bf16 tile stored to the window, re-read, quantised, fp8 stored) costs 75.8 µs at M=16384 over 14 rounds: per round, 3.6 of 5.4 µs are bytes at the HBM ceiling and 0.7 µs round trips. Batching the re-read gave -7.5 µs; staging the tile in LDS (no bf16 store, no re-read) -82 µs, bit-exact; with the wide fp8 reduce, TP8 -7 to -11 %, TP4 no gain | `75.8`, `fp8_lds_epilogue`, `LDS-staged epilogue` | `G950-GAR-09` (per-kernel times, another shape). Stated since by the base's `kernel-roofline-model`: `examples/gemm_ar.py` checks its model against these numbers, from epilogue traces and A/B runs that are not in this repository; still unverified |
| U-09 | gemm_ar's fp8 reduce is count-bound: one 16-byte load per lane instead of several narrow ones cut it by about 30 % | `fp8_wide_reduce`, `30%` | none |
| U-10 | An LSA pull (CUs reading from a peer) tops out at about 413 GB/s per GPU, about 59 GB/s per link, best at 64 blocks. Beside the reduce on the same CUs, the pull slows x1.21 and the reduce x1.55 | `413 GB/s`, `x1.55` | `G950-XGMI-03` (one link alone, 61.4 GB/s), `G950-XGMI-04` (every link at once, about 55 GB/s per link at 16-32 workgroups). Stated since by the base's `kernel-roofline-model`: `arch/gfx950.py` (`lsa_pull`: 413 GB/s at 16-48 blocks, from a loads-only probe of 2026-11-19) and `examples/gemm_ar.py` (the pull and the reduce slowing each other, from a probe); neither probe is in this repository, so still unverified. See "Open conflicts with the base" |
| U-11 | An XCD-affine tile order (an expert's weight slice always on one XCD: per-XCD work lists, steal at the end) keeps the weights in one L2 of eight: -2.4 µs per tile in example 13's GEMM1 | `XCD-affine`, `2.4 us` | none |
| U-12 | Costs too small to optimise: a write-through publish 0.3 µs or less; a flag check 0.21 µs | `0.21 us`, publish | `G950-XGMI-01` (a cross-GPU hop, 0.44-0.90 µs). Stated since by the base's `kernel-roofline-model`, in `arch/gfx950.py`'s comment "Measured 2026-11-19, no record in this repo yet", so still unverified |
| U-13 | No gain, gemm_ar's fp8 gather path (seg2): overlapping reduce and quantise with the pull, also warp-specialised with LDS DMA, saves 5-7 µs of about 55; an LDS-DMA pull alone is slower (293-329 against 264 µs); dropping the per-peer lock +0.5 µs; 16 chunks when the link binds +11 µs; batching the epilogue's re-read -0.9 % | `seg2`, `LDS-DMA pull` | none. The LDS-DMA pull alone (293-329 against 264 µs) is stated since by the base's `kernel-roofline-model`, in `arch/gfx950.py`'s same "no record in this repo yet" comment; still unverified |
| U-14 | No gain, example 13's GEMM1: B prefetched a whole step ahead; A by LDS DMA into two LDS objects (A's cost is the LDS write bytes, not the wait); the activation before the epilogue barrier; tile_n 256 (15 % slower per output, still 2 waves per SIMD) | `tile_n 256`, `LDS DMA` | none |
| U-15 | Staging window stores through LDS so they are coalesced, 16 B per lane, took 114.3 µs to 73.4 µs | `114.3`, `73.4`, `16 B per lane`, `coalesc` over `python/`, `examples/`, `benchmark/`, `docs/` at `88670cf31` | none. The rule it supports (stage window stores through LDS) is in the cco-fusion agent's "Core design" rule 1 without a source; the nearest measured neighbour is `G950-ISA-04`, where removing loads made a kernel slower |
| U-16 | At 8 ranks a one-shot collective wins below about 80 KB and a two-shot above | `80 KB`, `one-shot`, `two-shot` over `python/`, `examples/`, `benchmark/`, `docs/` and the facts files at `88670cf31` | none. Stated by the cco-fusion agent's "Core design" rule 10, carried there from the loop's implementer rules, which gave no source either |

U-08 to U-16 were stated in an earlier revision of the cco-fusion agent's prompt (#16 of the
private repository this work started in; `.claude/agents/cco/cco-fusion.md` at 7e4b78a0, read 2026-11-23), from the work on
ROCm/mori#1054 (gemm_ar's fp8 epilogue) and #1069 (example 13's GEMM1). #16 is merged
into the base (487e7bd0; b6ff85eb now). Its agent keeps the rules of U-08, U-09 and U-11
without their numbers ("Core design", rule 9), and its `kernel-roofline-model` skill states
U-08, U-10, U-12 and U-13 (the rows above). Its sources there are `sdmabw.py` (not in this
repository) and probes, traces and A/B runs that the skill does not include, so these
claims stay unverified. Neither measurement is in
this repository: searched at ff91f1b8 for the terms above. Measure one before a bound or a
decision relies on it, then move it up as a fact.
