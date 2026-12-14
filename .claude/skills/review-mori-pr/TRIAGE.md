# Review triage

After a review, the workflow posts one comment at the top of the PR that tells a
human reviewer how much of their own attention the PR needs and where to spend
it. A reviewer reads it in a few seconds, before opening the diff, and may
decide from it alone whether to skim or to read every line. Write it for that
reader: plain words, no restating of the diff, nothing they cannot act on.

You return the fields below as your final structured output. The workflow
renders them, adds the size and the count of open and resolved findings itself,
and sets the matching `review-effort-*` label. Do not post this comment
yourself.

## Fields

- `verdict` — one line, under 100 characters, saying what a reviewer most needs
  to know. "Contained fix with a test; one open question on node affinity." Not
  a restatement of the title.
- `what_it_does` — two or three sentences on what changes in behaviour, for
  someone who knows MORI but has not seen this PR.
- `areas` — the modules touched, a few words: "UMBP routing, tests".
- `effort` — `low`, `medium` or `high`, by the rules below.
- `effort_reason` — one sentence naming the rule that decided the level. The
  workflow prints the level as the comment's headline, right above it, so do not
  repeat the level.
- `risks` — up to five short bullets: what could go wrong in production and
  what limits it. Say what the PR does not touch when that is the reassuring
  part ("no wire-format or ABI change"). Say whether tests were added and
  whether CI runs them.
- `look_first` — up to five places a human should read first, each as
  `path:line-range — why`. Lead with anything you flagged inline, then code
  whose correctness you could not establish by reading.
- `not_checked` — what this review could not verify. It never builds or runs
  the code, so hardware behaviour, timing, multi-node behaviour and performance
  claims belong here whenever the PR depends on them.

## Effort level

The level is how much a human should do, not how good the PR is. Choose the
highest level whose rule applies.

**high** — a mistake here is expensive or hard to see in review:
- GPU device code, the C++ / bitcode / Python device ABI, or JIT cache keys
- wire formats, protos, shared-memory layouts, or anything marked append-only
  or "keep in sync with"
- locking, lock-free state, leases, eviction, or completion ordering
- a public API or config surface that downstream users (SGLang, vLLM, ATOM)
  call
- `.github/workflows/`, `.github/scripts/` or the build and packaging path
- more than about 800 changed lines of non-test code, or behaviour changes
  with no test
- you have an open finding that describes a wrong result, a hang or data loss

**medium** — behaviour changes on a path real workloads take, but the change is
contained and tested, and none of the rules above applies.

**low** — a human can skim: docs, comments, tests only, pure deletion of unused
code, a mechanical rename or move, or a small fix that comes with a test that
CI runs.

When you are unsure between two levels, take the higher one and say why in
`effort_reason`. A wrong `low` costs more than a wrong `high`.
