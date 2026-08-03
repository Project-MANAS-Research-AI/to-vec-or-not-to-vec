import re
import numpy as np

# ==============================================================================
# File: preprocess.py
# Purpose: Corpus loading, Shakespeare-aware cleaning, integer token encoding,
#          vocabulary construction with a frequency cutoff, frequent-word
#          subsampling, skip-gram pair generation, and the noise distribution
#          used for negative sampling.
#
# Tokens are carried as int32 arrays throughout, never one-hot. A dense one-hot
# matrix of shape (num_pairs, vocab_size) is ~900 GB at Shakespeare scale.
# ==============================================================================

# The actual text sits between these two markers; everything else is licence.
_GUTENBERG_START = "*** START OF THE PROJECT GUTENBERG EBOOK"
_GUTENBERG_END = "*** END OF THE PROJECT GUTENBERG EBOOK"

# Some stage directions use bracketed underscores: [_Exit Countess._]
_STAGE_DIRECTION = re.compile(r"\[_.*?_\]", re.DOTALL)
# Most do not — they are plain indented lines ("Enter Bertram, the Countess").
# Only 2 of ~2000 'Enter' directions in the corpus are bracketed.
_STAGE_LINE = re.compile(
    r"^\s*(Enter|Re-enter|Exit|Exeunt|Manet|Flourish|Alarum|Alarums|Sennet|"
    r"Fanfare|Trumpets?|Drums?|Hautboys)\b.*$",
    re.MULTILINE,
)
# Speaker labels and dramatis personae entries are ALLCAPS lines: "CLEOPATRA."
_SPEAKER_LINE = re.compile(r"^[A-Z][A-Z' .\-]*\.?\s*$", re.MULTILINE)
# Act/scene headers: "SCENE I. Rossillon. A room in the Countess's palace."
_SCENE_HEADER = re.compile(r"^\s*(ACT|SCENE)\b.*$", re.MULTILINE | re.IGNORECASE)
# Possessives, after curly quotes have been normalised to ASCII.
_POSSESSIVE = re.compile(r"'s\b|s'\b")
# Anything that is not a letter, apostrophe, or whitespace.
_NON_WORD = re.compile(r"[^a-z'\s]")


def load_corpus(file_path: str) -> str:
    """Reads the raw text of a corpus file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def strip_gutenberg(text: str) -> str:
    """
    Removes the Project Gutenberg licence header and footer, and normalises
    typographic quotes to ASCII.

    Applies to any book downloaded from Gutenberg, not just plays. The licence
    text is about 500 words repeated at both ends; left in, 'gutenberg' and
    'ebook' end up in the vocabulary. Curly apostrophes have to become straight
    ones or the possessive and contraction handling below cannot see them.

    Every marked body is kept, not just the first. Concatenating several books
    into one corpus leaves a header/footer pair around each of them, and taking
    only the text between the first START and the first END silently discards
    everything after book one.
    """
    parts, pos = [], 0
    while (start := text.find(_GUTENBERG_START, pos)) != -1:
        body = text.index("\n", start) + 1
        end = text.find(_GUTENBERG_END, body)
        if end == -1:
            parts.append(text[body:])
            break
        parts.append(text[body:end])
        pos = end + len(_GUTENBERG_END)

    if parts:
        text = "\n".join(parts)
    else:
        # No header at all, but a footer can still be present in a partial file.
        end = text.find(_GUTENBERG_END)
        if end != -1:
            text = text[:end]

    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return text


def strip_playscript(text: str) -> str:
    """
    Removes stage directions, speaker labels and act/scene headers.

    Specific to drama. Without it, 'enter' (2496 occurrences) and 'scene' (1632)
    rank among the most frequent tokens and dominate the contexts of every word
    near them. Run this on prose and the ALLCAPS rule will eat chapter headings,
    which is harmless, but nothing else here will find anything to do.
    """
    text = _STAGE_DIRECTION.sub(" ", text)
    text = _STAGE_LINE.sub(" ", text)
    text = _SCENE_HEADER.sub(" ", text)
    text = _SPEAKER_LINE.sub(" ", text)
    return text


def clean_playtext(text: str) -> str:
    """Both cleaning passes, which is what a Gutenberg play needs."""
    return strip_playscript(strip_gutenberg(text))


def tokenize(text: str, clean: str = "play") -> list[str]:
    """
    Lowercases, strips punctuation, and splits into word tokens.

    Possessives are removed so that 'caesar's' folds into 'caesar' rather than
    leaving a bare 's' (8621 occurrences in the raw text). Internal apostrophes
    are kept, so Shakespeare's elisions ("do't", "i'll") stay intact instead of
    colliding with unrelated words.

    `clean` selects how much scaffolding to remove first:
        "play"      — Gutenberg licence and playscript markup (the default)
        "gutenberg" — licence only, for Gutenberg books that are not plays
        "none"      — nothing; the text is already plain
    """
    if clean not in ("play", "gutenberg", "none"):
        raise ValueError(f"clean must be 'play', 'gutenberg' or 'none', got {clean!r}")

    if clean == "play":
        text = clean_playtext(text)
    elif clean == "gutenberg":
        text = strip_gutenberg(text)

    text = text.lower()
    text = _POSSESSIVE.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    # Plural possessives ("soldiers'") leave a trailing apostrophe that the
    # regex above cannot see, since there is no word boundary after it.
    return [stripped for t in text.split() if (stripped := t.strip("'"))]


def build_vocab(
    tokens: list[str], min_count: int = 10
) -> tuple[dict[str, int], dict[int, str], np.ndarray]:
    """
    Builds vocabulary mappings, discarding words seen fewer than `min_count`
    times. Rare words cannot be learned from a handful of contexts, and keeping
    them only adds noise to the embedding space.

    Indices are assigned in descending frequency order, so index 0 is the most
    common word.

    Returns:
        word_to_idx: Map of word string to integer index.
        idx_to_word: Map of integer index to word string.
        counts: Occurrence count per index, shape (vocab_size,).
    """
    from collections import Counter

    counter = Counter(tokens)
    kept = [(w, n) for w, n in counter.most_common() if n >= min_count]

    word_to_idx = {w: i for i, (w, _) in enumerate(kept)}
    idx_to_word = {i: w for w, i in word_to_idx.items()}
    counts = np.array([n for _, n in kept], dtype=np.int64)
    return word_to_idx, idx_to_word, counts


def encode(tokens: list[str], word_to_idx: dict[str, int]) -> np.ndarray:
    """Maps tokens to integer ids, dropping any word not in the vocabulary."""
    return np.fromiter(
        (word_to_idx[t] for t in tokens if t in word_to_idx), dtype=np.int32
    )


def subsample(
    ids: np.ndarray, counts: np.ndarray, threshold: float = 1e-3, seed: int = 42
) -> np.ndarray:
    """
    Randomly discards frequent words using the word2vec subsampling rule:

        P(keep w) = (sqrt(f/t) + 1) * (t/f)

    where f is the word's corpus frequency. This is what stops 'the' and 'and'
    from dominating training. Note that `threshold` should be ~1e-3 for corpora
    of ~1M tokens; the 1e-5 used for 17M-token corpora would gut a small one.
    """
    rng = np.random.default_rng(seed)
    freq = counts / counts.sum()
    keep_prob = np.minimum((np.sqrt(freq / threshold) + 1) * (threshold / freq), 1.0)
    return ids[rng.random(len(ids)) > keep_prob[ids]]


def generate_pairs(
    ids: np.ndarray, window: int = 5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates (center, context) skip-gram pairs with a dynamic window.

    Following word2vec, each position draws its own window size uniformly from
    1..window, which weights nearby words more heavily than distant ones.

    Returns:
        centers: int32 array of center word ids, shape (num_pairs,)
        contexts: int32 array of context word ids, shape (num_pairs,)
    """
    rng = np.random.default_rng(seed)
    n = len(ids)
    reach = rng.integers(1, window + 1, size=n)

    centers, contexts = [], []
    for d in range(1, window + 1):
        left = np.arange(n - d)

        # Pair (i, i+d): valid when position i's window reaches distance d.
        m = left[reach[left] >= d]
        centers.append(ids[m])
        contexts.append(ids[m + d])

        # Pair (i+d, i): the mirrored direction, gated by position i+d's window.
        m = left[reach[left + d] >= d]
        centers.append(ids[m + d])
        contexts.append(ids[m])

    return np.concatenate(centers), np.concatenate(contexts)


def noise_distribution(counts: np.ndarray, power: float = 0.75) -> np.ndarray:
    """
    Builds the cumulative unigram^0.75 distribution that negative samples are
    drawn from. The 0.75 exponent flattens the unigram distribution so rare
    words are sampled as negatives more often than raw frequency would allow.

    Returns a CDF suitable for `np.searchsorted`.
    """
    weights = counts.astype(np.float64) ** power
    cdf = np.cumsum(weights)
    return cdf / cdf[-1]
