# To Vec or Not To Vec

Word2Vec (skip-gram with negative sampling) implemented from scratch in pure
NumPy, trained on the complete works of Shakespeare, with PCA projection to 2D
and evaluation against a random baseline.

---

## Project structure

```
.
├── shakespeare_full.txt  # Corpus: Gutenberg ebook #100 (~993k words)
├── preprocess.py         # Cleaning, vocab, pair generation
├── model.py              # Pure NumPy skip-gram + negative sampling
├── evaluate.py           # Nearest neighbours, silhouette, baselines
├── pca.py                # PCA projection to 2D
├── visualize.py          # Category scatter, frequency scatter, loss curve
├── main.py               # Pipeline entry point 
├── tests/test_model.py   # Gradient check and preprocessing tests
└── artifacts/            # Generated plots and embedding checkpoint
```

---

## Quickstart

```bash
uv run python main.py            # full run, ~2 minutes
uv run python -m pytest tests/   # ~half a second
```

`uv` installs dependencies on first use. All outputs land in `artifacts/`.

| flag | default | meaning |
|---|---|---|
| `--dim` | 50 | embedding dimension |
| `--epochs` | 15 | passes over the pair set |
| `--window` | 5 | max skip-gram window (dynamic per position) |
| `--min-count` | 10 | drop words rarer than this |
| `--negatives` | 5 | negative samples per positive pair |
| `--batch-size` | 1024 | minibatch size |
| `--lr` | 0.025 | initial learning rate |
| `--frames` | 60 | animation frames captured during training (0 disables) |
| `--no-interactive` | off | skip the plotly HTML outputs |
| `--no-clean` | off | skip playscript cleaning (for non-Shakespeare corpora) |

```bash
uv run python main.py --epochs 3 --frames 0     # fast iteration
uv run python main.py --corpus mytext.txt --no-clean
```

---

## Results

Vocabulary 5,260 words from 804,464 cleaned tokens, 3.3M training pairs per epoch, dim 50, 15 epochs.

| metric | value |
|---|---|
| Final loss | 0.4164 (from 0.4938) |
| Global mean pairwise cosine | +0.075 |
| **Cluster silhouette** | **+0.213** |
| Random-vector baseline | −0.044 |
| PCA variance shown in 2D | 28% |

Nearest neighbours:

```
  king  -> henry, lewis, protector, afterwards, richard
  sword -> weapon, rapier, knife, rebellious, blade
 father -> brother, mother, son, child, youngest
  night -> morn, day, morning, dark, noon
  death -> life, die, fearing, doom, revenge
   love -> hate, hermia, dearly, kindness, modesty
```

`love → hate` and `death → life` are expected rather than wrong. Skip-gram
places antonyms close together because they appear in near-identical contexts;
the model captures distributional similarity, not sentiment.

---

## Training animation

![Embedding space separating over the course of training](artifacts/training_animation.gif)

60 snapshots captured during training, spaced over steps rather than epochs —
most of the visible movement happens inside the first epoch.

Two implementation details worth knowing if you modify it:

- **The PCA basis is fitted once** on the final snapshot and reused for every
  frame. Re-fitting per frame lets components flip sign and rotate between
  frames, which makes the animation strobe.
- **Each frame is rescaled** to a constant radius. Vectors start near zero and
  grow by orders of magnitude, so on a fixed absolute scale the words stay an
  indistinguishable dot for most of the run. The axes are therefore unitless.

---

## How it works

### Preprocessing

The Gutenberg text is playscript, not prose. Without cleaning, `enter` appears
2,496 times — comparable to `king` — and pollutes the context of every word near
a stage direction.

- Strips the Gutenberg licence header/footer
- Removes stage directions (`Enter Bertram, ...`), ALLCAPS speaker labels
  (`CLEOPATRA.`) and act/scene headers
- Normalises curly apostrophes and folds possessives (`caesar's` → `caesar`), so
  they do not leave a bare `s` as a top-15 token
- Keeps internal apostrophes, so elisions (`do't`, `i'll`) survive

`king` dropping from 3,204 to 1,474 occurrences after cleaning is correct —
those were `KING.` speaker labels, not dialogue.

Words appearing fewer than `min_count` times are dropped; a vector cannot be
learned from three occurrences.

### Model

Two changes from a naive implementation make real corpora tractable:

**Embedding lookup instead of one-hot matmul.** `X @ W1` where `X` is one-hot is
just a row gather. Written the long way it needs an `(num_pairs, vocab_size)`
matrix — roughly 900 GB at this corpus size.

**Negative sampling instead of full softmax.** Rather than normalising over all
V words, score the true context plus `k` sampled negatives. At V=5,260 and k=5
that is ~900× less work per pair. Negatives are drawn from the unigram
distribution raised to the 0.75 power.

The objective is binary cross-entropy over one positive and `k` negative
targets:

$$\mathcal{L} = -\log\sigma(v_c \cdot v_o) - \sum_{i=1}^{k}\log\sigma(-v_c \cdot v_{n_i})$$

Training is minibatch SGD with a learning rate decaying linearly across the run.

### Evaluation

A scatter plot cannot tell you whether the model learned anything — an untrained
model produces a plot that looks much like a trained one, because the eye
supplies structure that is not present. So every run reports:

- **Global mean pairwise cosine** — the level two arbitrary words already sit
  at. Word vectors share a large frequency-driven common component that lifts
  all cosines well above zero, so a similarity of 0.4 is meaningless without it.
- **Silhouette score** against hand-labelled word categories, compared to the
  same score computed on random vectors of identical shape.
- **Nearest neighbour lists**, which unlike a handful of chosen pairs cannot be
  cherry-picked after the fact.

### Visualisation

Written to `artifacts/`:

| file | shows |
|---|---|
| `embeddings_categories.png` | labelled words coloured by category |
| `embeddings_frequent.png` | 250 most frequent words |
| `loss_curve.png` | training loss per epoch |
| `embeddings_categories.html` | interactive — hover for neighbours, filter by category |
| `embeddings_frequent.html` | interactive — hover, zoom, coloured by corpus count |
| `training_animation.gif` | the space separating over the course of training |

Note when reading the category plot: **positions are learned, colours are
supplied by us.** The legend will always look tidy; only the spatial separation
of the colours means anything. The silhouette and the PCA explained-variance
fraction are both printed in the title so the figure cannot overstate its case.

---

## Testing

```bash
uv run python -m pytest tests/ -q
```

The gradient check is the important one. Everything downstream — PCA, plots,
similarity tables — will happily produce plausible-looking output from wrong
gradients, so it is the only place the maths is actually pinned down. It
compares analytic gradients from the training step against centred finite
differences across three seeds.
