# MoRI Maintainers

The roles and the rules are in [GOVERNANCE.md](GOVERNANCE.md). Keep this file and
[.github/CODEOWNERS](.github/CODEOWNERS) the same: a change to one is a change to
the other.

## Lead core maintainers

- [@jhchouuu](https://github.com/jhchouuu)
- [@TianDi101](https://github.com/TianDi101)

## Core maintainers

The lead core maintainers, and:

- [@QizhouZhang97](https://github.com/QizhouZhang97)

Core maintainers also own each path that no module below claims, for example
`src/kiwi`, `src/ras`, `src/metrics`, `src/pybind`, and `src/allocator`.

## Module maintainers

| Module | Directories | Maintainers |
|---|---|---|
| EP (dispatch and combine) | `src/ops`, `include/mori/ops`, `python/mori/ops` | [@jhchouuu](https://github.com/jhchouuu), [@zhangfei829](https://github.com/zhangfei829) |
| SHMEM | `src/shmem`, `include/mori/shmem`, `python/mori/shmem` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| IO | `src/io`, `include/mori/io`, `python/mori/io` | [@maning00](https://github.com/maning00), [@isytwu](https://github.com/isytwu) |
| UMBP | `src/umbp`, `python/mori/umbp`, `python/mori/umbp_l1` | [@TianDi101](https://github.com/TianDi101), [@isytwu](https://github.com/isytwu) |
| JIT | `src/jit`, `include/mori/jit`, `python/mori/jit`, `python/mori/ir` | [@jhchouuu](https://github.com/jhchouuu), [@zhangfei829](https://github.com/zhangfei829), [@kawhil-amd](https://github.com/kawhil-amd), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| Application (bootstrap, topology, transport) | `src/application`, `include/mori/application` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| Build, CI and tools | `.github`, `cmake`, `docker`, `tools`, `CMakeLists.txt`, `setup.py`, `pyproject.toml`, `MANIFEST.in` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| Documentation | `docs`, `README.md` | [@jhchouuu](https://github.com/jhchouuu), [@TianDi101](https://github.com/TianDi101) |
| CCO, collectives and fused ops | `src/cco`, `include/mori/cco`, `python/mori/cco`, `src/collective`, `include/mori/collective`, `python/mori/ccl` | [@jhchouuu](https://github.com/jhchouuu), [@yangyuhuiling](https://github.com/yangyuhuiling) |

Each module also owns its tests (`tests/cpp/<module>`, `tests/python/<module>`),
its `benchmark/<module>`, and its `examples/<module>`, if they exist.

CCO also owns these paths, which are inside the directories of other modules:

- the fused GEMM and collective ops: `python/mori/ops/gemm_ar`, `gemm_ag`,
  `gemm_a2a`, `ag_gemm`, and `a2a_gemm`;
- `python/mori/ir/flydsl` and `python/mori/ir/triton/cco`;
- `examples/collective` and `tests/cpp/proxy`;
- the CCO documents: `docs/cco-*.md`, `docs/fused-*.md`, `docs/MORI-CCO-*.md`,
  and `docs/assets/fused-*`;
- the CCO scripts in `tools`: `tools/*cco*`.

[.github/CODEOWNERS](.github/CODEOWNERS) is the exact list of paths.

## Responsibilities

A maintainer:

- triages and fixes the high-priority issues of their module;
- triages, reviews, and lands the high-priority pull requests of their module;
- answers user questions about their module;
- keeps the user and developer documentation of their module correct.

## Emeritus maintainers

None.
