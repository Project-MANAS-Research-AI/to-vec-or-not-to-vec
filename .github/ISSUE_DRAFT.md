# Embedding quality has collapsed — every word is similar to every other word

**Labels:** `bug`, `good first issue`

---

Re-ran the pipeline on current `main` and the model has stopped working. Hard to
say when it started, because nothing about it looks broken:

- All 12 tests pass.
- `loss_curve.png` descends smoothly. The final loss is **lower** than the
  figure quoted in the README, which if anything reads as an improvement.
- The cluster plot renders normally.

The neighbour lists, however:

```
  king  -> never (1.00), though (1.00), affection (1.00), feather (1.00)
  sword -> any (1.00), elements (1.00), something (1.00), minds (1.00)
  heart -> myself (1.00), office (1.00), dark (1.00), patience (1.00)
   love -> i (0.99), will (0.99), me (0.99), if (0.99)
```

Every word is every other word's nearest neighbour, at a cosine of 1.00.

### Expected vs actual

| | README | current `main` |
|---|---|---|
| Silhouette | +0.213 | **−0.335** |
| Random baseline | −0.044 | −0.044 |
| Global mean cosine | +0.075 | **+0.951** |
| Verdict line | `structure found` | `NO real structure` |

### Reproducing

```bash
uv run python main.py
```

Everything you need is in the pipeline's own console output. Read all of it —
more of it is informative than you'd expect, and at least one number that looks
perfectly healthy is the opposite.

---

## Submitting a fix

**One pull request per bug.** If you find more than one thing wrong, that is
more than one pull request.

Every PR needs three things:

1. **The fix.**
2. **A regression test** that fails before your change and passes after it. This
   is the part you'll be graded hardest on. A fix without a test is a fix that
   gets quietly undone in six months by somebody in a hurry.
3. **Evidence** in the description: silhouette, random baseline and global mean
   cosine, before and after. Numbers, not adjectives.

### Two rules

**Don't trust the comments.** They describe what the code was meant to do.
Nobody updated them on the way through.

**Don't trust the plot.** It renders just as convincingly either way.

### One warning

A metric moving in the right direction is not proof you fixed the right thing.
Two wrongs make a very convincing scatter plot.
