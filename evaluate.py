import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ==============================================================================
# File: evaluate.py
# Purpose: Quantitative checks on a trained embedding matrix.
#
# The point of this module is that a scatter plot cannot tell you whether the
# model learned anything. An untrained model produces a plot that looks much
# like a trained one, because the eye supplies structure that is not there.
# Every similarity number reported here is stated against the global mean
# pairwise cosine, which is the level two arbitrary words already sit at.
# ==============================================================================

# The labelled word groups live in a JSON file rather than in this module, so a
# different corpus needs a new data file rather than a code change. Everything
# that varies with the corpus — the groups, the plot title, the words probed for
# neighbours — sits in that one file.
DEFAULT_CATEGORIES = Path(__file__).parent / "categories" / "shakespeare.json"


@dataclass
class CategorySet:
    """
    Ground truth for a corpus: which words we assert belong together.

    These are labels supplied by hand, not learned. The model only decides where
    the points land; whether the labels agree with the layout is the question
    the silhouette score answers.
    """

    categories: dict[str, list[str]]
    title: str = ""
    probes: list[str] = field(default_factory=list)

    def words(self) -> list[str]:
        return [w for members in self.categories.values() for w in members]


def load_categories(path: str | Path | None = None) -> CategorySet:
    """
    Reads a category spec. Only `categories` is required:

        {
          "title": "Shakespeare",
          "probes": ["king", "love"],
          "categories": {"Royalty": ["king", "queen"], ...}
        }

    Groups need at least two members each and there must be at least two groups,
    otherwise a silhouette score is undefined.
    """
    path = Path(path) if path is not None else DEFAULT_CATEGORIES
    spec = json.loads(path.read_text(encoding="utf-8"))

    if "categories" not in spec:
        raise ValueError(f"{path}: missing a top-level 'categories' object")

    groups = {name: list(words) for name, words in spec["categories"].items()}
    if len(groups) < 2:
        raise ValueError(f"{path}: need at least 2 categories, found {len(groups)}")
    for name, words in groups.items():
        if len(words) < 2:
            raise ValueError(f"{path}: category '{name}' has fewer than 2 words")

    return CategorySet(
        categories=groups,
        title=spec.get("title", path.stem.title()),
        probes=list(spec.get("probes", [])),
    )


def normalize(matrix: np.ndarray) -> np.ndarray:
    """Scales each row to unit length so dot products give cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def global_mean_similarity(embeddings: np.ndarray) -> float:
    """
    Mean cosine similarity between all distinct word pairs.

    This is the reference level for every other similarity figure. Word vectors
    typically share a large common component driven by word frequency, which
    lifts all pairwise cosines well above zero; without this baseline a
    similarity of 0.4 reads as meaningful when it may be exactly average.
    """
    unit = normalize(embeddings)
    sims = unit @ unit.T
    n = len(embeddings)
    return float((sims.sum() - np.trace(sims)) / (n * (n - 1)))


def nearest_neighbours(
    word: str,
    embeddings: np.ndarray,
    word_to_idx: dict[str, int],
    idx_to_word: dict[int, str],
    top_k: int = 9000000000,
) -> list[tuple[str, float]]:
    """
    Returns the `top_k` most cosine-similar words, excluding the query itself.

    Neighbour rankings are the most informative diagnostic available: unlike a
    handful of chosen pairs, they cannot be cherry-picked after the fact.
    """
    if word not in word_to_idx:
        return []

    unit = normalize(embeddings)
    idx = word_to_idx[word]
    sims = unit @ unit[idx]
    sims[idx] = -np.inf

    best = np.argpartition(-sims, top_k)[:top_k]
    best = best[np.argsort(-sims[best])]
    return [(idx_to_word[int(j)], float(sims[j])) for j in best]


def neighbour_table(
    embeddings: np.ndarray,
    idx_to_word: dict[int, str],
    rows: list[int],
    top_k: int = 5,
) -> dict[int, list[tuple[str, float]]]:
    """
    Nearest neighbours for many words at once.

    Calling `nearest_neighbours` in a loop renormalises the whole matrix each
    time; this shares that work across the batch. Used to build hover text for
    the interactive plots.
    """
    unit = normalize(embeddings)
    sims = unit[rows] @ unit.T
    for position, row in enumerate(rows):
        sims[position, row] = -np.inf

    best = np.argpartition(-sims, top_k, axis=1)[:, :top_k]
    out = {}
    for position, row in enumerate(rows):
        ordered = best[position][np.argsort(-sims[position, best[position]])]
        out[row] = [(idx_to_word[int(j)], float(sims[position, j])) for j in ordered]
    return out


def cluster_score(
    embeddings: np.ndarray,
    word_to_idx: dict[str, int],
    categories: dict[str, list[str]] = None,
) -> tuple[float, float, int, dict[str, float]]:
    """
    Silhouette score of the labelled word groups, with a random-vector baseline.

    Silhouette runs from -1 to +1: around 0 means no cluster structure at all.
    Comparing against random vectors of the same shape is essential, since the
    baseline is not 0 for small labelled subsets.

    The per-group breakdown matters as much as the overall figure. One average
    over every labelled word hides which groups the model actually agreed with,
    and a few tight groups will carry a scattered one to a respectable total.

    Returns:
        score: Silhouette score of the trained embeddings.
        baseline: Mean silhouette of random vectors, same shape and labels.
        n_words: How many labelled words were found in the vocabulary.
        per_group: Mean silhouette within each group, in spec order.
    """
    from sklearn.metrics import silhouette_samples, silhouette_score

    if categories is None:
        categories = load_categories().categories

    rows, labels = [], []
    for name, words in categories.items():
        for w in words:
            if w in word_to_idx:
                rows.append(word_to_idx[w])
                labels.append(name)

    if len(set(labels)) < 2:
        return float("nan"), float("nan"), len(rows), {}

    rows = np.array(rows)
    labels = np.array(labels)

    # silhouette_score is the mean of silhouette_samples, so taking the samples
    # gives the overall figure and the per-group split from one computation.
    samples = silhouette_samples(normalize(embeddings[rows]), labels, metric="cosine")
    score = samples.mean()
    per_group = {
        name: float(samples[labels == name].mean())
        for name in categories
        if (labels == name).any()
    }

    rng = np.random.default_rng(0)
    baseline = float(
        np.mean(
            [
                silhouette_score(
                    normalize(rng.normal(size=(len(rows), embeddings.shape[1]))),
                    labels,
                    metric="cosine",
                )
                for _ in range(20)
            ]
        )
    )
    return float(score), baseline, len(rows), per_group


def report(
    embeddings: np.ndarray,
    word_to_idx: dict[str, int],
    idx_to_word: dict[int, str],
    categories: CategorySet = None,
    probe_words: list[str] = None,
) -> dict:
    """Prints the full diagnostic block and returns the headline numbers."""
    if categories is None:
        categories = load_categories()
    if probe_words is None:
        # Falling back to one word per group keeps the neighbour block useful
        # for a spec that never listed probes of its own.
        probe_words = categories.probes or [
            members[0] for members in categories.categories.values()
        ]

    baseline = global_mean_similarity(embeddings)
    score, random_score, n_words, per_group = cluster_score(
        embeddings, word_to_idx, categories.categories
    )

    print("\n--- Embedding Diagnostics ---")
    print(f"  Global mean pairwise cosine : {baseline:+.4f}")
    print("    (the level two arbitrary words sit at; judge all values against it)")
    print(f"  Cluster silhouette          : {score:+.4f}  over {n_words} labelled words")
    print(f"    random-vector baseline    : {random_score:+.4f}")

    verdict = "structure found" if score > random_score + 0.05 else "NO real structure"
    print(f"    verdict                   : {verdict}")

    if per_group:
        print("\n  By group. A group scoring below the baseline above is one the")
        print("  model disagrees with: those words do not keep each other's company.")
        for name, value in sorted(per_group.items(), key=lambda kv: -kv[1]):
            flag = "" if value > random_score + 0.05 else "   <-- no better than random"
            print(f"    {name:<24}{value:+.4f}{flag}")

    print("\n--- Nearest Neighbours ---")
    for word in probe_words:
        hits = nearest_neighbours(word, embeddings, word_to_idx, idx_to_word, top_k=6)
        if hits:
            joined = ", ".join(f"{w} ({s:.2f})" for w, s in hits)
            print(f"  {word:>8} -> {joined}")

    return {
        "global_mean_cosine": baseline,
        "silhouette": score,
        "silhouette_random_baseline": random_score,
        "labelled_words": n_words,
        "silhouette_by_group": per_group,
    }


def check_categories(
    categories: CategorySet,
    word_to_idx: dict[str, int],
    counts: np.ndarray,
) -> dict:
    """
    Reports how much of a category spec survived the vocabulary cutoff, without
    training anything.

    Words below `min_count` are dropped from the vocabulary, so a category can
    quietly lose most of its members on a corpus that does not use those words
    often. Silhouette over three surviving words is not a measurement of
    anything, and finding that out after a full training run is a waste of two
    minutes.
    """
    print("\n--- Category Coverage ---")

    total_found = 0
    per_category = {}
    for name, members in categories.categories.items():
        found = [w for w in members if w in word_to_idx]
        missing = [w for w in members if w not in word_to_idx]
        per_category[name] = {"found": found, "missing": missing}
        total_found += len(found)

        rarest = min((int(counts[word_to_idx[w]]) for w in found), default=0)
        print(f"  {name:<14} {len(found):>2}/{len(members):<3} kept   rarest {rarest:>5}x")
        if missing:
            print(f"    below cutoff : {', '.join(missing)}")

    usable = [n for n, d in per_category.items() if len(d["found"]) >= 2]
    print(f"\n  {total_found} labelled words across {len(usable)} usable categories")
    if len(usable) < 2:
        print("  a silhouette score needs 2+ categories with 2+ words each")

    return {"per_category": per_category, "labelled_words": total_found,
            "usable_categories": len(usable)}
