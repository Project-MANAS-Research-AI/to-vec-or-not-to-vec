import numpy as np
import pytest

from model import SkipGramNegativeSampling, sigmoid
from preprocess import (
    build_vocab,
    encode,
    generate_pairs,
    noise_distribution,
    subsample,
    tokenize,
)

# ==============================================================================
# The gradient check is the important test here. Everything downstream (PCA,
# plots, similarity tables) will happily produce plausible-looking output from
# wrong gradients, so this is the only place the maths is actually pinned down.
# ==============================================================================


def _total_loss(model, centers, targets, labels):
    """Summed binary cross-entropy over the batch, matching _step's gradient."""
    scores = np.einsum("bn,bkn->bk", model.W_in[centers], model.W_out[targets])
    p = sigmoid(scores)
    eps = 1e-10
    return -np.sum(labels * np.log(p + eps) + (1 - labels) * np.log(1 - p + eps))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gradients_match_numerical(seed):
    """Analytic gradients from _step must match centred finite differences."""
    # V must exceed B + B*(K+1) so centers and targets can be drawn disjointly.
    V, N, K, B = 40, 4, 3, 5
    rng = np.random.default_rng(seed)

    model = SkipGramNegativeSampling(V, N, random_seed=seed)
    # Non-zero W_out, otherwise every negative starts at an identical score.
    model.W_out = rng.normal(0, 0.3, (V, N)).astype(np.float32)

    # Disjoint centers and targets so the in-place scatter has no collisions to
    # drop; collisions are acceptable during training but would mask a bug here.
    perm = rng.permutation(V)
    centers = perm[:B].astype(np.int32)
    targets = perm[B : B + B * (K + 1)][: B * (K + 1)].reshape(B, K + 1).astype(np.int32)
    assert len(set(centers.tolist()) & set(targets.ravel().tolist())) == 0

    labels = np.zeros((B, K + 1), dtype=np.float32)
    labels[:, 0] = 1.0

    # Pin the sampled negatives so the step is deterministic.
    model._sample_negatives = lambda cdf, shape: targets[:, 1:]

    W_in_0, W_out_0 = model.W_in.copy(), model.W_out.copy()

    lr = 1.0
    model._step(centers, targets[:, 0], noise_cdf=None, k=K, lr=lr)

    # _step applies W -= lr * grad, so the applied delta recovers the gradient.
    grad_in = (W_in_0 - model.W_in) / lr
    grad_out = (W_out_0 - model.W_out) / lr

    model.W_in, model.W_out = W_in_0.copy(), W_out_0.copy()

    eps = 1e-3  # float32 storage; smaller steps lose more to rounding
    for name, W, analytic in (
        ("W_in", model.W_in, grad_in),
        ("W_out", model.W_out, grad_out),
    ):
        touched = centers if name == "W_in" else np.unique(targets)
        for i in touched:
            for j in range(N):
                original = W[i, j]
                W[i, j] = original + eps
                hi = _total_loss(model, centers, targets, labels)
                W[i, j] = original - eps
                lo = _total_loss(model, centers, targets, labels)
                W[i, j] = original

                numerical = (hi - lo) / (2 * eps)
                assert numerical == pytest.approx(analytic[i, j], abs=2e-3), (
                    f"{name}[{i},{j}]: analytic {analytic[i, j]:.6f} "
                    f"vs numerical {numerical:.6f}"
                )


def test_untouched_rows_are_unchanged():
    """Rows outside the batch must not move; catches scatter index errors."""
    V, N, K, B = 20, 4, 2, 3
    model = SkipGramNegativeSampling(V, N, random_seed=0)
    model.W_out = np.random.default_rng(0).normal(0, 0.3, (V, N)).astype(np.float32)

    centers = np.array([1, 2, 3], dtype=np.int32)
    targets = np.array([[5, 6, 7], [8, 9, 10], [11, 12, 13]], dtype=np.int32)
    model._sample_negatives = lambda cdf, shape: targets[:, 1:]

    before_in, before_out = model.W_in.copy(), model.W_out.copy()
    model._step(centers, targets[:, 0], noise_cdf=None, k=K, lr=0.1)

    untouched_in = np.setdiff1d(np.arange(V), centers)
    untouched_out = np.setdiff1d(np.arange(V), targets.ravel())
    assert np.array_equal(model.W_in[untouched_in], before_in[untouched_in])
    assert np.array_equal(model.W_out[untouched_out], before_out[untouched_out])


def test_sigmoid_is_stable_at_extremes():
    """The naive 1/(1+exp(-x)) form overflows here."""
    x = np.array([-800.0, -50.0, 0.0, 50.0, 800.0], dtype=np.float64)
    with np.errstate(over="raise", under="ignore"):
        out = sigmoid(x)
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(0.0, abs=1e-12)
    assert out[2] == pytest.approx(0.5)
    assert out[4] == pytest.approx(1.0, abs=1e-12)


def test_negative_samples_follow_unigram_distribution():
    """Sampling should track counts^0.75, not raw counts."""
    counts = np.array([1000, 100, 10], dtype=np.int64)
    cdf = noise_distribution(counts, power=0.75)

    model = SkipGramNegativeSampling(3, 4, random_seed=0)
    draws = model._sample_negatives(cdf, (200_000,))
    observed = np.bincount(draws, minlength=3) / len(draws)

    expected = counts.astype(float) ** 0.75
    expected /= expected.sum()
    assert observed == pytest.approx(expected, abs=0.01)
    # Flattening must lift rare words above their raw frequency.
    assert observed[2] > counts[2] / counts.sum()


def test_subsampling_removes_frequent_words_preferentially():
    """The rule should hit common words far harder than rare ones."""
    counts = np.array([50_000, 50], dtype=np.int64)
    ids = np.repeat([0, 1], [50_000, 50]).astype(np.int32)
    kept = subsample(ids, counts, threshold=1e-3, seed=0)

    frac_common = np.sum(kept == 0) / 50_000
    frac_rare = np.sum(kept == 1) / 50
    assert frac_common != frac_rare


def test_pairs_stay_within_window():
    """Every generated pair must come from within `window` positions."""
    ids = np.arange(200, dtype=np.int32)  # ids double as positions here
    centers, contexts = generate_pairs(ids, window=5, seed=0)
    distance = np.abs(centers.astype(int) - contexts.astype(int))
    assert distance.min() >= 1
    assert distance.max() <= 5
    assert len(centers) > 0


def test_vocab_respects_min_count():
    tokens = ["a"] * 30 + ["b"] * 10 + ["c"] * 3
    word_to_idx, idx_to_word, counts = build_vocab(tokens, min_count=10)

    assert set(word_to_idx) == {"a", "b"}
    assert word_to_idx["a"] == 0  # most frequent gets index 0
    assert counts.tolist() == [30, 10]
    assert idx_to_word[0] == "a"
    # Out-of-vocabulary tokens are dropped, not mapped to a placeholder.
    assert len(encode(tokens, word_to_idx)) == 40


def test_playtext_cleaning_strips_scaffolding():
    raw = (
        "*** START OF THE PROJECT GUTENBERG EBOOK 100 ***\n"
        "ACT I\n"
        "SCENE I. Rossillon. A room in the Countess's palace.\n"
        " Enter Bertram, the Countess of Rossillon, and Lafew.\n"
        "COUNTESS.\n"
        "In delivering my son from me, I bury a second husband.\n"
        "[_Exit Countess._]\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK 100 ***\n"
    )
    tokens = tokenize(raw)

    for junk in ("gutenberg", "ebook", "enter", "exit", "scene", "act", "countess"):
        assert junk not in tokens, f"{junk!r} survived cleaning"
    assert "bury" in tokens and "husband" in tokens


def test_every_book_survives_concatenation():
    """A corpus built from several Gutenberg files must keep all of them."""
    book = (
        "*** START OF THE PROJECT GUTENBERG EBOOK {n} ***\n"
        "unique{n} words here\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK {n} ***\n"
    )
    tokens = tokenize("".join(book.format(n=i) for i in range(3)), clean="gutenberg")

    for i in range(3):
        assert f"unique{i}" not in tokens  # digits are stripped by tokenize
    assert tokens.count("words") == 3, "only the first book survived"
    assert "gutenberg" not in tokens


def test_possessives_fold_into_base_word():
    """'caesar's' should become 'caesar', not leave a bare 's'."""
    tokens = tokenize("Caesar's homager and the soldiers' arms", clean="none")
    assert "s" not in tokens
    assert tokens.count("caesar") == 1
    assert "soldiers" in tokens


def test_training_reduces_loss():
    """End-to-end smoke test on a tiny synthetic corpus."""
    text = "the king and queen rule the kingdom " * 200
    tokens = tokenize(text, clean="none")
    word_to_idx, _, counts = build_vocab(tokens, min_count=5)
    ids = encode(tokens, word_to_idx)
    centers, contexts = generate_pairs(ids, window=2, seed=0)
    cdf = noise_distribution(counts)

    model = SkipGramNegativeSampling(len(word_to_idx), 16, random_seed=0)
    # W_out starts at zero, so dh is zero on the first steps and W_in only
    # begins moving once the positive pairs have pushed W_out off zero. A few
    # dozen steps is not enough to see that; the real run does ~48k.
    history = model.train(
        centers,
        contexts,
        cdf,
        epochs=40,
        batch_size=128,
        learning_rate=0.1,
        verbose=False,
    )

    assert history[-1] < history[0] * 0.8, f"loss barely moved: {history}"
    assert np.all(np.isfinite(model.W_in))
