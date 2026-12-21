---
name: ep-knowledge
description: >-
  What is known about the EPv2 dispatch/combine kernels (dispatch_combine_v2)
  on gfx942/gfx950: speed and correctness on one 8-GPU node (HIP and FlyDSL
  backends) and across nodes (InterNodeV2 / InterNodeV2LL); how the HIP
  intranode backend is put together and what a ported feature has to touch and
  prove; and how to triage wrong data, hangs and stalls across nodes. Covers
  where a phase spends its time, the measurement rules, breakdowns and ceiling
  experiments, the correctness checks and how they go vacuous, the tuning
  tables, which levers moved latency and which did not, a roofline script and
  XGMI probes. The ep-kernel agent works from it; read it directly to judge an
  EP number, a tuning row, a test or a failure, or to review a HIP backend
  change. Not gfx1250 / gfx125x.
---

# EPv2 dispatch/combine: what is known

One skill, one file per topic. Read this page, then only the files your
question needs; each is self-contained.

| question | file |
|---|---|
| an intranode number, a tuning row or a `test_op.py` check (one 8-GPU node) | `intranode.md`; effect sizes in `levers-intranode.md` |
| an internode number or tuning row (several nodes): phases, breakdown, ceiling experiments, the wire bound, correctness cases | `internode.md`; effect sizes in `levers-internode.md` |
| wrong data, a hang or `NO RESULT`, or rounds far slower than the rest, across nodes | `triage.md` |
| adding or reviewing a feature in the HIP intranode backend | `hip-features.md` |
| bytes and the floor per token count; XGMI ceilings on one node | `tools/roofline.py`; `tools/xgmi_probe.hip`, `tools/xgmi_gather_probe.hip` |

A bare `tools/` in these files is this skill's own directory
(`.claude/skills/ep-knowledge/tools/`). The commands they name are `ep.py`
subcommands (`tools/harness/ep/` at the repository root, README there) and the
shared `tools/harness/cco/ab.py`.
A box that is slow or hangs with nothing wrong in the code: the `known-issues`
skill.
