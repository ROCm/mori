# Toolchain traps (FlyDSL, LLVM AMDGPU)

What FlyDSL and the compiler do to a kernel that its source does not show. They apply on AMD Instinct GPUs; each was
seen on gfx950 unless marked, and is `inferred` on another architecture until checked there. Check each in the dumped
ISA (`FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir>`, then `*_final_isa.s`), not by timing.
This file has no `name:` frontmatter on purpose: Claude Code reads every `.md` under `.claude/agents/` as an agent
definition otherwise.

## FlyDSL
- Compile-time switches use `const_expr`. `range(...)` must appear literally in the `for`. A `CachedWindow` cannot
  cross an `scf.if`: compute addresses before the branch.
- The JIT cache key hashes the toolchain, the function source and its same-directory dependencies, and the closure
  scalars, not the kernel name. So put a scalar `repr` of any dict or object config into a closure the kernel reads
  (example 13's `ARENA_KEY`), and bump a scalar version when a helper in another directory changes. Naming the variants
  is still worth it for dumps and profiles; give each its own `FLYDSL_RUNTIME_CACHE_DIR`. A stale cache shows up as
  wrong results or hangs.
- A loader called inside a dynamic `if` or `while` becomes region state ("Cannot extract IR values"): call it
  from a helper defined at kernel scope.
- FlyDSL scales a `buffer_load` / `buffer_store` offset in i32, so one buffer descriptor addresses < 2 GiB: keep each
  buffer-addressed region inside it or rebase the descriptor. (cco window offsets are 64-bit.)

## LLVM AMDGPU, in a GEMM's K loop
- Role code in a GEMM kernel can trigger `UnclusteredHighRPReschedule` and break the K-loop schedule (+8.5% on example
  11's GEMM2 at 16384 tokens per rank, gfx950). Confirm with the K-loop ISA check, then wrap the compile *and the first
  launch* in `llvm_options({"amdgpu-disable-unclustered-high-rp-reschedule": True})`, since FlyDSL emits code on that
  launch. It is a global LLVM option, not a kernel attribute, and the JIT cache key cannot see it, so toggle it only
  with a fresh `FLYDSL_RUNTIME_CACHE_DIR` (on another kernel: no ISA change).
- An LDS DMA in flight makes the step's `ds_read`s wait for it when LLVM cannot prove the buffers disjoint: go through
  registers + `ds_write` instead.
- With VGPRs full, LLVM hoists loop-invariant addresses (folded constants, lane ids) out of the tile loop and reloads
  them from scratch every tile: make such a value opaque (empty inline asm) so it is recomputed. Check: no scratch
  access inside the loop.
