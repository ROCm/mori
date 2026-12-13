# MoRI Maintainers

The roles and the rules are in [GOVERNANCE.md](GOVERNANCE.md). Keep this file and
[.github/CODEOWNERS](.github/CODEOWNERS) the same: a change to one is a change to
the other.

## Core maintainers

Both core maintainers are lead core maintainers.

- [@jhchouuu](https://github.com/jhchouuu) (lead)
- [@TianDi101](https://github.com/TianDi101) (lead)

Core maintainers own each path that no module below claims. Examples are `docs`,
`README.md`, `src/pybind`, `src/application`, `src/jit`, and the profiler code.

`CODEOWNERS` lists both core maintainers on every folder, with two exceptions:

- [@jhchouuu](https://github.com/jhchouuu) is not on the folders of MORI-IO, MORI-UMBP
  and MORI-CCL.
- [@TianDi101](https://github.com/TianDi101) is not on the folders of MORI-EP, and not
  on the shared folder `python/mori/ops` (see below).

## Module maintainers

The modules are the components that [README.md](README.md) lists. A module owns
every folder with its name, in any directory: `src/io`, `include/mori/io`,
`python/mori/io`, `tests/cpp/io`, `examples/io`, and so on.

| Module | Folders | Maintainers |
|---|---|---|
| MORI-EP | `ops`, `kiwi`, `python/mori/jax` | [@zhangfei829](https://github.com/zhangfei829), [@kawhil-amd](https://github.com/kawhil-amd), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| MORI-IO | `io`, `ras` | [@maning00](https://github.com/maning00), [@isytwu](https://github.com/isytwu) |
| MORI-CCL | `collective`, `ccl` | [@zhangfei829](https://github.com/zhangfei829), [@wuyl1](https://github.com/wuyl1) |
| MORI-UMBP | `umbp`, `umbp_l1`, `metrics` | [@isytwu](https://github.com/isytwu), [@maning00](https://github.com/maning00), [@wuyl1](https://github.com/wuyl1) |
| MORI-SHMEM | `shmem` | [@QizhouZhang97](https://github.com/QizhouZhang97) |
| MORI-CCO and MORI-FUSED | `cco`, `allocator`, `tests/cpp/proxy` | [@yangyuhuiling](https://github.com/yangyuhuiling), [@kawhil-amd](https://github.com/kawhil-amd) |
| Build, CI and tools | `.github`, `cmake`, `docker`, `tools`, `CMakeLists.txt`, `setup.py`, `pyproject.toml`, `MANIFEST.in` | [@QizhouZhang97](https://github.com/QizhouZhang97) |

MORI-FUSED has no folder of its own. Its code is in `python/mori/ops` (the fused
GEMM ops), `python/mori/ir/flydsl`, and `tests/python/cco`, so CCO and FUSED have
the same maintainers.

Two folders hold the code of two modules. The owners of both modules own them:

- `python/mori/ops`: MORI-EP, and the fused GEMM ops and `sdma_allgather` of MORI-CCO.
- `python/mori/ir`: MORI-SHMEM, and `flydsl` and `triton/cco` of MORI-CCO.

[.github/CODEOWNERS](.github/CODEOWNERS) is the exact list of paths.

## Committers

Committers have write access and merge rights. This list has every core maintainer
and every module maintainer, sorted by GitHub handle. It does not replace the
tables above, and it does not replace `CODEOWNERS`: the three complement each other.

- [@isytwu](https://github.com/isytwu): MORI-IO, MORI-UMBP
- [@jhchouuu](https://github.com/jhchouuu): Core maintainer (lead)
- [@kawhil-amd](https://github.com/kawhil-amd): MORI-EP, MORI-CCO and MORI-FUSED
- [@maning00](https://github.com/maning00): MORI-IO, MORI-UMBP
- [@QizhouZhang97](https://github.com/QizhouZhang97): Build, CI and tools; MORI-SHMEM; MORI-EP
- [@TianDi101](https://github.com/TianDi101): Core maintainer (lead)
- [@wuyl1](https://github.com/wuyl1): MORI-UMBP, MORI-CCL
- [@yangyuhuiling](https://github.com/yangyuhuiling): MORI-CCO and MORI-FUSED
- [@zhangfei829](https://github.com/zhangfei829): MORI-EP, MORI-CCL

## Responsibilities

A maintainer:

- triages and fixes the high-priority issues of their module;
- triages, reviews, and lands the high-priority pull requests of their module;
- answers user questions about their module;
- keeps the user and developer documentation of their module correct.

## Emeritus maintainers

None.
