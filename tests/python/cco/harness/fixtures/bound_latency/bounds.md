Parts: GEMM `gemm_aiter_cold`, all-reduce `ar_aiter`, quant `quant_aiter`, chain `chain_aiter_cold`; link floor at 58.1 GB/s per link, 8 ranks; go at a fold saving of at least 5%.
Hardware floor T_hw: HBM 8.0 TB/s and 5000 TFLOPS (vendor peaks, unverified here), the link floor, plus a kernel's 1.87 µs in a graph and 0.6 µs per cross-GPU hop (measured, G950-XGMI-01); the GEMM floor is its HBM bytes or FLOPs at those peaks.

| M | T_native | GEMM | AR | quant | boundaries | T_fold (saving) | T_ideal (saving) | T_hw (saving) | GEMM floor | AR link floor | AR regime | go |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 6 | 10.71 | 3.40 | 5.22 | 2.01 | +0.07 | 8.62 (19%) | 5.22 (51%) | 3.14 (71%) | 0.66 (5.2x) | 0.26 | latency | go |
| 48 | 13.97 | 4.02 | 7.56 | 2.03 | +0.37 | 11.58 (17%) | 7.56 (46%) | 5.18 (63%) | 0.66 (6.1x) | 2.11 | latency | go |
| 96 | 19.51 | 6.34 | 10.05 | 2.06 | +1.06 | 16.39 (16%) | 10.05 (48%) | 7.30 (63%) | 0.67 (9.5x) | 4.23 | latency | go |
| 192 | 24.86 | 7.08 | 14.85 | 2.13 | +0.80 | 21.93 (12%) | 14.85 (40%) | 11.53 (54%) | 0.68 (10.4x) | 8.46 | bandwidth | go |
| 384 | 41.22 | 12.59 | 24.01 | 2.35 | +2.27 | 36.60 (11%) | 24.01 (42%) | 19.99 (52%) | 0.81 (15.6x) | 16.92 | bandwidth | go |
| 768 | 58.96 | 12.78 | 42.19 | 2.84 | +1.15 | 54.97 (7%) | 42.19 (28%) | 36.91 (37%) | 1.61 (7.9x) | 33.84 | bandwidth | go |

For a floor target, the contract's `targets.floor.us`: {6: 3.14, 48: 5.18, 96: 7.30, 192: 11.53, 384: 19.99, 768: 36.91}
