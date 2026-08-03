# GitHub automation

The repository uses visible contract tests, held-out issue tests, pull-request
scope enforcement, and automatic labels. It is deliberately small: the challenge
is published and then left alone, so anything needing a maintainer to intervene
is a liability rather than a safeguard.

## Pull-request behavior

Challenge submissions must reference `#1` or `#2` in the pull request title or
description.

- Issue #1 permits changes only to `preprocess.py`.
- Issue #2 permits changes only below `submissions/`.
- A pull request referencing both issues may change both scopes and runs both
  held-out tests.

Any other changed file is listed in a failing `PR Challenge Tests /
challenge-tests` check. A maintainer can waive the rules for a single pull
request with the `infrastructure-approved` label; the check re-runs on its own
when the label is applied.

Scope is measured from the **merge base**, not from the tip of `main`. Diffing
against the tip attributes every commit landed on `main` since a candidate
branched to that candidate, which fails correct submissions the moment `main`
moves, and inverts add/delete for those files.

Code-executing workflows use `pull_request` with read-only permissions, so
forked pull requests cannot access secrets or write to the repository. The
policy check and the labeler use `pull_request_target`, which is what makes them
tamper-proof, but neither checks out or executes contributor code — they only
read the file list from the API and apply labels.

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
| `pr-tests.yml` | Enforces issue references and file scope, then runs the held-out tests for the referenced or affected issues. |
| `pr-policy.yml` | Enforces the same references and scopes, tamper-proof. |
| `pr-labeler.yml` | Labels pull requests from their changed paths. |
| `dependency-review.yml` | Rejects newly introduced vulnerable dependencies. |

`pr-policy.yml` duplicates the scope check in `pr-tests.yml` on purpose, and the
duplication is the point. A `pull_request` workflow runs from the *merge result*,
so a candidate who deletes `.github/workflows/` in their branch stops it from
running at all — `challenge-tests` and `tests (3.10)/(3.12)` then never report.
A `pull_request_target` workflow runs from the base branch instead and cannot be
switched off from a fork. Pull request #6 did exactly this, and `policy` was the
only check that caught it. Do not consolidate these two into one.

`dependency-review.yml` does little here — candidates cannot change dependencies
at all, since the scope check rejects `pyproject.toml` and `uv.lock` — and it
stays skipped unless the `ENABLE_DEPENDENCY_REVIEW` variable is set. It is kept
because it is listed as a required check, and a required check is cheaper to
leave in place than to remove from branch protection.

CodeQL and Dependabot were removed. CodeQL scanned a plotting script for
intrusions, and Dependabot's weekly pull requests would accumulate unattended in
the middle of the candidates' work. Neither is a required check, so removing
them does not block anything.

## Repository setup

**Forked pull requests need workflow runs enabled.** Candidates fork this
repository, and GitHub's default is to hold workflow runs from first-time
contributors until a maintainer approves each one. Every candidate is a
first-time contributor, so on the default setting nothing runs and no candidate
gets any feedback. Under Settings → Actions → General → "Fork pull request
workflows from outside collaborators", choose the most permissive option
available before publishing, and confirm with a throwaway fork that a pull
request runs unattended.

Create an `infrastructure-approved` label restricted operationally to
maintainers. Protect `main` and require these checks before merging:

- `challenge-tests`
- `policy`
- `tests (3.10)`
- `tests (3.12)`
- `dependency-review`

These five are what branch protection currently requires, and every one of them
has a workflow behind it. Deleting a workflow without removing its check from
this list bricks the repository: the check never reports — not pass, not fail —
and every pull request becomes unmergeable with no way to clear it. Change the
two together or not at all.

Require at least one approving review, dismiss stale approvals, require approval
of the latest push, require resolved conversations, and disable force pushes and
branch deletion. Decide separately whether administrators should be allowed to
bypass these rules.
