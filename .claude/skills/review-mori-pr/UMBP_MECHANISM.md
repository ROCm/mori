# UMBP mechanism review

For each added function, type, setting, thread, message or fixture, search
for the name, key terms and distinctive operations. Check shared helpers
under `src/umbp/include/umbp/common/`, implementations, protos and tests.

- Identify existing interfaces, registries and shared steps the PR bypasses.
  Check whether the new code duplicates state or makes shared code depend on
  one caller.
- Trace layouts, defaults, limits, accounting and policy across their consumers.
  Compare put/get, single/batch, whole/ranged and local/remote paths for drift.
- For replacements, check the reason and migration of existing callers. For
  removals, check remaining settings, environment variables, tests and docs.

Report only duplication or bypass introduced by this diff. Name the existing
mechanism by path and symbol or cite the other copy by path and line. Explain
the resulting risk or maintenance cost. Exclude style and speculative helpers.

Start each such finding with its level.

- `important` when divergence could cause incorrect behavior or shared code
  now depends on one caller.
- `nit` for duplicated helpers, fixture setup or wording.
