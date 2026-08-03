# GitHub automation

The repository uses visible contract tests, held-out issue tests, pull-request
scope enforcement, dependency checks, security scanning, and automatic labels.

## Pull-request behavior

Human challenge submissions must reference `#1` or `#2` in the pull request
title or description.

- Issue #1 permits changes only to `preprocess.py`.
- Issue #2 permits changes only below `submissions/`.
- A pull request referencing both issues may change both scopes and runs both
  held-out tests.

Any other changed file is listed in a failing `PR Policy / policy` check. A
maintainer can explicitly authorize maintenance work with the
`infrastructure-approved` label. Dependabot is also treated as trusted
maintenance.

After applying `infrastructure-approved`, edit the pull request description or
push a commit to refresh the challenge check with the new authorization state.

The policy workflow uses `pull_request_target` but never checks out or executes
contributor code. Code-executing workflows use `pull_request` with read-only
permissions, so forked pull requests cannot access secrets or write to the
repository.

## Test layout

`tests/test_model.py` contains non-spoiler public contract tests. The `tests`
branch owns `tests/test_pr.py`. The challenge workflow checks out the pull
request and then overlays only that file from `origin/tests`, so contributors
cannot weaken held-out tests in their branches.

The `tests` branch is publicly readable. These tests are held out from candidate
branches, not confidential.

## Workflows

| Workflow | Purpose |
|---|---|
| `regular-tests.yml` | Runs public tests on Python 3.10 and 3.12. |
| `pr-tests.yml` | Runs held-out tests for the referenced or affected issues. |
| `pr-policy.yml` | Enforces issue references and candidate file scopes. |
| `pr-labeler.yml` | Labels pull requests from their changed paths. |
| `codeql.yml` | Performs Python static security analysis. |
| `dependency-review.yml` | Rejects newly introduced vulnerable dependencies. |

Dependabot checks Python dependencies and GitHub Actions weekly.

## Repository setup

Create an `infrastructure-approved` label restricted operationally to
maintainers. Protect `main` and require these checks before merging:

- `policy`
- `challenge-tests`
- `tests (3.10)`
- `tests (3.12)`
- `dependency-review`

Require at least one approving review, dismiss stale approvals, require approval
of the latest push, require resolved conversations, and disable force pushes and
branch deletion. Decide separately whether administrators should be allowed to
bypass these rules.

Dependency Review requires the repository dependency graph and the
`ENABLE_DEPENDENCY_REVIEW` Actions variable. Both are enabled for this
repository and must remain enabled while `dependency-review` is required.
