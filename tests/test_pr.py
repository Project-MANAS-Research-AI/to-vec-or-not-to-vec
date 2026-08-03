import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from evaluate import cluster_score, global_mean_similarity, load_categories
from preprocess import subsample


ROOT = Path(__file__).resolve().parents[1]


def _changed_files() -> list[tuple[str, Path]]:
    base = os.environ.get("PR_BASE_SHA")
    head = os.environ.get("PR_HEAD_SHA")
    if not base or not head:
        raise AssertionError("PR_BASE_SHA and PR_HEAD_SHA must be set")

    # Diff from the merge base, not from the base tip. `git diff base head`
    # attributes every commit landed on main since the branch point to the
    # candidate, and reports those files with their status inverted — a file
    # added on main comes back as a deletion, and vice versa.
    merge_base = subprocess.check_output(
        ["git", "merge-base", base, head], cwd=ROOT, text=True
    ).strip()

    output = subprocess.check_output(
        ["git", "diff", "--name-status", "-z", merge_base, head],
        cwd=ROOT,
    ).decode()
    fields = output.rstrip("\0").split("\0") if output else []
    changed = []
    index = 0
    while index < len(fields):
        status = fields[index]
        index += 1
        if status.startswith(("R", "C")):
            index += 1
        path = fields[index]
        index += 1
        changed.append((status[0], ROOT / path))
    return changed


def test_issue_01_restores_frequency_filtering() -> None:
    # Ordering only, on purpose. The three buckets land near 3%, 12% and 42%,
    # about twenty standard deviations apart, so no seed can shuffle them and
    # the planted bug reverses them outright. Pinning the exact rates instead
    # would need a tolerance narrower than their natural wobble, which rejects
    # roughly a third of *correct* fixes purely on luck. A fix that is monotone
    # but uses the wrong formula passes here; review catches that, since the
    # whole diff for this issue is a line or two of preprocess.py.
    counts = np.array([90_000, 9_000, 1_000], dtype=np.int64)
    ids = np.repeat(np.arange(3), counts).astype(np.int32)
    kept = subsample(ids, counts, threshold=1e-3, seed=17)

    observed = np.bincount(kept, minlength=3) / counts
    assert observed[0] < observed[1] < observed[2], (
        "frequent words must be discarded harder than rare ones; "
        f"keep rates came out {observed.round(4).tolist()}"
    )


def test_issue_02_submission_meets_contract() -> None:
    added = [path for status, path in _changed_files() if status == "A"]
    submission_paths = [
        path for path in added if path.relative_to(ROOT).parts[:1] == ("submissions",)
    ]
    roots = {
        ROOT.joinpath(*path.relative_to(ROOT).parts[:2])
        for path in submission_paths
        if len(path.relative_to(ROOT).parts) >= 2
    }
    assert len(roots) == 1, "add exactly one submissions/<your-name>/ directory"
    submission = roots.pop()

    corpus_path = submission / "corpus.txt"
    categories_path = submission / "categories.json"
    report_path = submission / "REPORT.md"
    artifacts = submission / "artifacts"
    required_artifacts = {
        "embeddings.npz",
        "embeddings_categories.html",
        "embeddings_categories.png",
        "embeddings_frequent.html",
        "embeddings_frequent.png",
        "loss_curve.png",
        "training_animation.gif",
    }

    for path in (corpus_path, categories_path, report_path):
        assert path.is_file(), f"missing required submission file: {path.name}"
    for name in required_artifacts:
        path = artifacts / name
        assert path.is_file() and path.stat().st_size > 100, f"missing artifact: {name}"

    corpus_words = corpus_path.read_text(encoding="utf-8", errors="ignore").split()
    assert len(corpus_words) >= 500_000, "corpus must contain at least 500,000 words"

    raw_categories = json.loads(categories_path.read_text(encoding="utf-8"))
    categories = load_categories(categories_path)
    assert len(categories.categories) >= 3
    assert all(len(words) >= 8 for words in categories.categories.values())
    labelled_words = [word for words in categories.categories.values() for word in words]
    assert len(labelled_words) == len(set(labelled_words)), "category words must be unique"
    assert raw_categories.get("title"), "categories.json must include a title"

    checkpoint = np.load(artifacts / "embeddings.npz", allow_pickle=False)
    assert {"embeddings", "words", "loss_history"}.issubset(checkpoint.files)
    embeddings = checkpoint["embeddings"]
    words = checkpoint["words"].astype(str)
    losses = checkpoint["loss_history"]
    assert embeddings.ndim == 2 and embeddings.shape[0] == len(words)
    assert embeddings.shape[1] >= 10
    assert np.isfinite(embeddings).all() and np.isfinite(losses).all()
    assert len(losses) >= 2 and losses[-1] < losses[0]

    word_to_idx = {word: index for index, word in enumerate(words)}
    coverage = sum(word in word_to_idx for word in labelled_words) / len(labelled_words)
    assert coverage >= 0.8, "at least 80% of category words must survive the vocabulary"

    score, baseline, _, _ = cluster_score(
        embeddings,
        word_to_idx,
        categories.categories,
    )
    assert np.isfinite(score) and np.isfinite(baseline)
    assert score > baseline + 0.05

    report = report_path.read_text(encoding="utf-8").lower()
    for phrase in ("source", "silhouette", "random baseline", "global mean cosine"):
        assert phrase in report, f"REPORT.md must include {phrase!r}"
    assert re.search(r"https?://", report), "REPORT.md must link to the corpus source"
    assert np.isfinite(global_mean_similarity(embeddings))
