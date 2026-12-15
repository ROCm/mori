# UMBP review: mechanism over ad-hoc code

Read by `/review-mori-pr` for any PR that touches UMBP: `src/umbp/`,
`tests/cpp/umbp/`, `tests/python/umbp/`, `python/mori/umbp*` or
`src/pybind/*umbp*`.

UMBP grows by addition. A feature arrives with its own helper, its own flag,
its own copy of a struct; each works, and together they leave several places
that must be changed in step. Review every UMBP change against the principles
below.

## Principles

1. **Reuse before adding.** New code does not re-implement what UMBP already
   has.
2. **One mechanism per job.** A new case goes through the mechanism that
   exists for it: an interface, a registry, the config, a shared step. Shared
   code does not learn who its caller is, and a new structure does not track
   what an existing one already tracks.
3. **One fact, one place.** A layout, default, limit, rule or figure is defined
   once. Every other place derives from it or points at it.
4. **Siblings change together.** Paths that do one job in two shapes (put and
   get, single and batch, whole and ranged, local and remote) stay in step. A
   change to one is made in what they share, not copied by hand.
5. **A new mechanism replaces something.** When a PR adds one, existing call
   sites move to it in the same PR, and the PR says why the existing mechanism
   did not fit.
6. **A removal removes everything.** Code, config, env variables, tests, docs
   and comments go together.

## How to check

For each thing the PR adds (a function, type, constant, setting, thread,
container, message, piece of test set-up):

1. **Search for it.** Grep UMBP for its name, its key words and a distinctive
   line of its body. Look in the shared helpers
   (`src/umbp/include/umbp/common/`), in the rest of `src/umbp/`, in the
   protos, and in the extension contracts (`.claude/skills/umbp-add-*`).
2. **Ask the principle's question.** Does this already exist? Is there a
   mechanism this should go through? Where else is this fact written? What is
   this path's sibling? What does this new mechanism replace?
3. **Report only with evidence** (below).

## What counts as a finding

- It names the existing thing to use, with path and symbol, or the path and
  line of the other copy.
- It says what now has to be kept in step, or what was bypassed.
- It concerns lines the PR adds or changes. Existing duplication counts only
  when the PR adds one more copy to it.

Not a finding: a generalization nothing needs today; a helper that "could"
exist but does not; style.

## Level

Start each finding of this kind with its level, so that it is not left to be
guessed from the wording:

- `important`: the copies can drift into a wrong result (a wire or on-disk
  layout, a default, capacity or usage accounting, an eviction or lease rule),
  or shared code now depends on one caller.
- `nit`: a duplicated helper, test set-up or wording.

## Calibration

- Finding: "This reads `UMBP_X_TIMEOUT_MS` with `getenv` and `strtol`.
  `GetEnvMilliseconds` in `common/env_time.h` does this and warns on a bad
  value."
- Finding: "`FooStats` gains a field here but not in `foo.proto` or the pybind
  struct, which mirror it."
- Not a finding: "This could be made generic for future backends."
