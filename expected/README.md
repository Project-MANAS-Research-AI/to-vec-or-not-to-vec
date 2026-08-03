# What this folder is

A reference run, committed so you have something to compare against.

`uv run python main.py` writes its output to `artifacts/`, which is gitignored.
Nothing you do will overwrite anything in here. Open both side by side.

| File | What it shows |
|---|---|
| `embeddings_categories.png` | The six labelled word groups, projected to 2D |
| `embeddings_categories.html` | The same plot, but hover a point for its nearest neighbours |
| `embeddings_frequent.png` | The 250 most common words |
| `embeddings_frequent.html` | The same, coloured by how often each word occurs |
| `loss_curve.png` | Training loss per epoch |
| `training_animation.gif` | The space forming, 60 frames across the run |

**Open the `.html` files at least once.** They hold things the images cannot —
neighbour lists on hover, a colour scale for word frequency, and the ability to
zoom in when two hundred labels sit on top of each other.

## The numbers behind this run

```
Global mean pairwise cosine : +0.0750
Cluster silhouette          : +0.2130   over 72 labelled words
  random-vector baseline    : -0.0436
  verdict                   : structure found

  By group:
    Time                    +0.4363
    Kinship                 +0.3223
    Body                    +0.1932
    Emotion                 +0.1479
    Royalty                 +0.1356
    War                     +0.0426

Final loss                  :  0.4164
```

Produced by `uv run python main.py` with every default unchanged. The seed is
fixed, so the same code gives the same answer. Small wobbles in the last decimal
place are normal and come from floating-point accumulation order, not from
anything you did.

The six groups are worth reading separately. `+0.2130` is their average, and an
average of six numbers spanning `+0.44` to `+0.04` is not a good summary of any
of them. Time and Kinship are tight. War is barely off the floor — those twelve
words do not, in this corpus, keep each other's company the way the label
assumes they should. Ask yourself why before accepting it.
