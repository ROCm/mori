# MoRI Governance

This document says who decides what in MoRI, and how a person becomes or stops
being a maintainer. It follows the open governance models of PyTorch and vLLM.

[MAINTAINERS.md](MAINTAINERS.md) lists the people. [.github/CODEOWNERS](.github/CODEOWNERS)
asks them for review automatically.

## Principles

- Membership belongs to a person. No seat is reserved for a company or a team.
- Technical decisions are made in public, in issues and pull requests.
- A maintainer gives the reason for each decision that other people can dispute.

## Roles

**Contributor.** Anyone who files an issue, opens a pull request, or reviews one.
Any contributor can become a maintainer.

**Committer.** A person with write access and merge rights. A committer reviews
pull requests and answers issues and questions. Every core maintainer and every
module maintainer is a committer. [MAINTAINERS.md](MAINTAINERS.md) lists the
committers.

**Module maintainer.** A small group that drives one module. A module maintainer:

- triages and fixes the high-priority issues of the module;
- reviews, and lands, the pull requests of the module;
- keeps the documentation of the module correct;
- answers user questions about the module.

**Core maintainer.** A person who knows the whole code base and sets the direction
of the project. A core maintainer:

- can approve a change to any module;
- decides when a module is added, removed, or has its scope changed;
- decides a dispute that module maintainers cannot resolve;
- confirms and removes module maintainers (see below).

**Lead core maintainer.** A core maintainer that the project names as a lead.
MoRI has two lead core maintainers. A lead core maintainer:

- decides a tie among the core maintainers;
- confirms and removes core maintainers (see below).

The two lead core maintainers act together: a decision of the leads needs both of
them. If they disagree, the proposal does not pass and nothing changes.

A person can hold more than one role.

## Modules

A module is a component that `README.md` lists, for example MORI-EP or MORI-IO.
The folders of each module are in [MAINTAINERS.md](MAINTAINERS.md) and in
[.github/CODEOWNERS](.github/CODEOWNERS). Core maintainers own each path that no
module claims.

## Review and merge

- Changes go in through pull requests. A maintainer does not push to `main`.
- A pull request needs at least one approval from a committer.
- If the pull request changes a path that has a line in
  [.github/CODEOWNERS](.github/CODEOWNERS), the owners of that path review it.
- A committer does not approve their own pull request.
- A lead core maintainer can merge a trivial change or a hotfix directly.
- If CI fails for a reason that is not related to the pull request, a lead core
  maintainer can force merge. That overrides the CI checks.

A substantial change needs a GitHub issue for discussion, before the pull request.
It also needs approval from a core maintainer. A change is substantial when it:

- breaks a public Python or C++ API, or a wire or on-disk format;
- adds a new module, or removes one;
- removes a supported feature, GPU architecture, or platform.

## Become a maintainer

Maintainers are chosen for merit: the depth of their contribution, the quality of
their reviews, and their agreement with the direction of the project.

1. Any maintainer can nominate a contributor. A contributor can also ask.
2. The nomination is a pull request that edits `MAINTAINERS.md` and
   `.github/CODEOWNERS`. It states the evidence: merged work, reviews, and the
   support of current maintainers of the module.
3. The core maintainers decide in that pull request, by majority, and give a reason.

To become a core maintainer, the nominee must be a module maintainer first. The
same process applies, but the lead core maintainers decide, after they hear the
other core maintainers.

## Stop being a maintainer

- A maintainer can resign at any time with a pull request.
- Any person can nominate the removal of a maintainer, and a maintainer can
  nominate their own. The nomination is a pull request that states the reason.
- The core maintainers decide in that pull request, by majority, without the
  person who has a conflict of interest. Accepted reasons are long inactivity,
  a divergence from the direction of the project, a conduct problem, or a conflict
  of interest.
- A maintainer who is inactive for a long time can move to emeritus status. The
  entry stays in `MAINTAINERS.md`, marked `(emeritus)`, and has no review duty.

The lead core maintainers decide the removal of a core maintainer, after they hear
the other core maintainers.

There are no term limits.

## Disputes

Module maintainers resolve a dispute about their module in the issue or pull
request, and write down the arguments and the result. If they cannot resolve it,
the core maintainers decide by majority, and the lead core maintainers decide a
tie. The decision and its reason are public.

## Change this document

A change to `GOVERNANCE.md` is a pull request. It needs approval from a majority
of the core maintainers.

## Scope

This document does not change the GitHub permissions of the `ROCm` organization.
Organization administrators grant write access. A maintainer needs write access
to approve a pull request in a way that GitHub counts.
