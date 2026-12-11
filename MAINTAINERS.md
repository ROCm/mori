# MoRI Maintainers

The roles and the rules are in [GOVERNANCE.md](GOVERNANCE.md). Keep this file and
[.github/CODEOWNERS](.github/CODEOWNERS) the same: a change to one is a change to
the other.

## Core maintainers

- [@jhchouuu](https://github.com/jhchouuu)
- [@QizhouZhang97](https://github.com/QizhouZhang97)
- [@isytwu](https://github.com/isytwu)

Core maintainers own each path that no module below claims, for example
`src/kiwi`, `src/ras`, `src/metrics`, `src/pybind`, and `src/allocator`.

## Module maintainers

| Module | Directories | Maintainers |
|---|---|---|
| EP (dispatch and combine) | `src/ops`, `include/mori/ops`, `python/mori/ops` | [@jhchouuu](https://github.com/jhchouuu), [@zhangfei829](https://github.com/zhangfei829) |
| SHMEM | `src/shmem`, `include/mori/shmem`, `python/mori/shmem` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| IO | `src/io`, `include/mori/io`, `python/mori/io` | [@maning00](https://github.com/maning00), [@isytwu](https://github.com/isytwu) |
| UMBP | `src/umbp`, `python/mori/umbp`, `python/mori/umbp_l1` | [@TianDi101](https://github.com/TianDi101), [@isytwu](https://github.com/isytwu) |
| CCO and collectives | `src/cco`, `include/mori/cco`, `python/mori/cco`, `src/collective`, `include/mori/collective`, `python/mori/ccl` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| JIT | `src/jit`, `include/mori/jit`, `python/mori/jit`, `python/mori/ir` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| Application (bootstrap, topology, transport) | `src/application`, `include/mori/application` | [@jhchouuu](https://github.com/jhchouuu), [@isytwu](https://github.com/isytwu) |
| Build, CI and tools | `.github`, `cmake`, `docker`, `tools`, `CMakeLists.txt`, `setup.py`, `pyproject.toml`, `MANIFEST.in` | [@jhchouuu](https://github.com/jhchouuu), [@QizhouZhang97](https://github.com/QizhouZhang97) |
| Documentation | `docs`, `README.md` | [@jhchouuu](https://github.com/jhchouuu), [@TianDi101](https://github.com/TianDi101) |

The tests of a module (`tests/cpp/<module>`, `tests/python/<module>`) belong to
the same module.

## Responsibilities

A maintainer:

- triages and fixes the high-priority issues of their module;
- triages, reviews, and lands the high-priority pull requests of their module;
- answers user questions about their module;
- keeps the user and developer documentation of their module correct.

## Emeritus maintainers

None.
