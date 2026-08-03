# Contributing to To Vec or Not To Vec

Contributions are submitted through pull requests to `main`. Challenge work must
stay inside the scope of the issue it addresses and pass the repository's public
and held-out tests.

## Before you begin

1. Choose an open issue.
2. Fork the repository and clone your fork.
3. Create a branch for the issue instead of working directly on `main`.
4. Install the project and development dependencies:

   ```bash
   uv sync
   ```

5. Confirm a clean checkout runs before you change anything:

   ```bash
   uv run python -m pytest tests/test_model.py -q
   ```

Keep your change focused on the issue you are solving. The `policy` check lists
any file you changed that falls outside it; restore those from `main` and push
the correction. Infrastructure changes need a maintainer's prior approval and
the `infrastructure-approved` label.

## Issue #1

The pull request description must carry the before-and-after evidence the issue
asks for — the numbers the pipeline prints, not a description of them.

A full run takes about two minutes:

```bash
uv run python main.py
```

Compare what you get against the reference run committed in `expected/`.

## Issue #2

Put everything under `submissions/<your-name>/` in this layout:

```text
submissions/<your-name>/
├── corpus.txt
├── categories.json
├── REPORT.md
└── artifacts/
    ├── embeddings.npz
    ├── embeddings_categories.html
    ├── embeddings_categories.png
    ├── embeddings_frequent.html
    ├── embeddings_frequent.png
    ├── loss_curve.png
    └── training_animation.gif
```

Write the artifacts straight into place rather than copying them by hand:

```bash
uv run python main.py \
  --corpus submissions/<your-name>/corpus.txt \
  --categories submissions/<your-name>/categories.json \
  --clean gutenberg \
  --outdir submissions/<your-name>/artifacts
```

Check your categories survive the vocabulary cutoff *before* spending two
minutes on training:

```bash
uv run python main.py --corpus ... --categories ... --check-vocab
```

The held-out test enforces the following, so check them yourself first:

- `corpus.txt` holds at least **500,000** words
- `categories.json` has a `title` and at least **3** groups of at least **8**
  words each, with no word repeated across groups
- at least **80%** of your labelled words survive into the vocabulary
- the silhouette score beats the random baseline by more than **0.05**
- the loss at the end of training is lower than at the start
- `REPORT.md` names the corpus source with a working `http(s)://` link, and
  states the **silhouette**, the **random baseline**, and the **global mean
  cosine** from your run

## Test your solution

Run the public suite before pushing:

```bash
uv run python -m pytest tests/test_model.py -q
```

## Open the pull request

Open a pull request from your branch to this repository's `main` branch, and
reference the issue in the title or description:

```text
Fixes #1
```

`Fixes #1`, `Closes #1` and `Resolves #1` are all recognised, because the check
looks for the issue number itself. A title and description containing neither
`#1` nor `#2` does not satisfy the policy and the pull request will fail.

Reference only the issue you are solving. Any mention of `#1` or `#2` anywhere
in the title or description counts.

Include in the description:

- What was wrong and what you changed
- The issue number
- How you tested the change
- The before-and-after evidence the issue asks for

Suggested description:

```markdown
Fixes #1

## What changed

Briefly explain the cause and the focused fix.

## Evidence

Before:
    <the numbers the pipeline printed before your change>

After:
    <the numbers it prints now>

## Verification

- `uv run python -m pytest tests/test_model.py -q`
- `uv run python main.py`
```

## Automated checks and review

Every challenge pull request is expected to pass:

- `policy` — issue reference and file scope
- `challenge-tests` — held-out tests for the referenced or affected issues
- `tests (3.10)` and `tests (3.12)` — public tests
- `dependency-review`

## Keep the pull request reviewable

- Avoid unrelated formatting, cleanup, generated files, or dependency updates.
- Do not include secrets, local environments, caches, or editor files.
- Keep commits understandable and use a clear pull request title.
- Respond to review comments and resolve conversations after addressing them.
