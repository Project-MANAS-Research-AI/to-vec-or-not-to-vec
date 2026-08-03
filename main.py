import argparse
import time
from pathlib import Path

import numpy as np

import evaluate
import visualize
from model import SkipGramNegativeSampling
from pca import reduce_dimensions
from preprocess import (
    build_vocab,
    encode,
    generate_pairs,
    load_corpus,
    noise_distribution,
    subsample,
    tokenize,
)

# ==============================================================================
# File: main.py
# Purpose: Entry point running the full pipeline:
#          1. Load, clean, and tokenize the corpus
#          2. Build vocabulary, subsample frequent words, generate pairs
#          3. Train skip-gram with negative sampling (pure NumPy)
#          4. Score the result against a random baseline
#          5. Project to 2D with PCA and render the figures
#
# The trained embeddings are written to artifacts/embeddings.npz alongside the
# figures, so a run can be picked apart afterwards without training again.
# ==============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default="shakespeare_full.txt", help="path to corpus")
    p.add_argument(
        "--categories",
        default=None,
        help="path to a category JSON (default: categories/shakespeare.json)",
    )
    p.add_argument("--dim", type=int, default=50, help="embedding dimension")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--window", type=int, default=5, help="max skip-gram window")
    p.add_argument("--min-count", type=int, default=10, help="vocabulary cutoff")
    p.add_argument("--negatives", type=int, default=5, help="negatives per pair")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.025, help="initial learning rate")
    p.add_argument(
        "--subsample",
        type=float,
        default=1e-3,
        help="frequent-word subsampling threshold (1e-3 suits ~1M-token corpora)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="artifacts")
    p.add_argument(
        "--frames",
        type=int,
        default=60,
        help="animation frames captured during training (0 disables)",
    )
    p.add_argument(
        "--fps",
        type=int,
        default=4,
        help="animation playback speed (lower is slower)",
    )
    p.add_argument(
        "--no-interactive",
        action="store_true",
        help="skip the plotly HTML outputs",
    )
    p.add_argument(
        "--clean",
        choices=["play", "gutenberg", "none"],
        default="play",
        help="how much scaffolding to strip: playscript markup, Gutenberg "
        "licence only, or nothing",
    )
    p.add_argument(
        "--check-vocab",
        action="store_true",
        help="report category coverage and stop, without training",
    )
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    # parents=True so --outdir can name a path that does not exist yet, which
    # is the normal case when writing into submissions/<name>/artifacts/.
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  Word Embedding Visualizer — Skip-gram + Negative Sampling")
    print("=" * 62)

    categories = evaluate.load_categories(args.categories)

    # ---- Step 1: corpus -----------------------------------------------------
    print(f"\n[1/5] Loading and cleaning '{args.corpus}'...")
    t0 = time.perf_counter()
    tokens = tokenize(load_corpus(args.corpus), clean=args.clean)
    word_to_idx, idx_to_word, counts = build_vocab(tokens, min_count=args.min_count)
    print(f"      - tokens after cleaning : {len(tokens):,}")
    print(f"      - vocabulary (min_count={args.min_count}) : {len(word_to_idx):,}")
    print(f"      - corpus coverage       : {counts.sum() / len(tokens):.1%}")

    if args.check_vocab:
        evaluate.check_categories(categories, word_to_idx, counts)
        print("\nStopped before training (--check-vocab).")
        return

    # ---- Step 2: training pairs --------------------------------------------
    print(f"\n[2/5] Building skip-gram pairs (window={args.window})...")
    ids = encode(tokens, word_to_idx)
    kept = subsample(ids, counts, threshold=args.subsample, seed=args.seed)
    centers, contexts = generate_pairs(kept, window=args.window, seed=args.seed)
    noise_cdf = noise_distribution(counts)
    print(f"      - after subsampling     : {len(kept):,} ({len(kept)/len(ids):.1%} kept)")
    print(f"      - training pairs        : {len(centers):,}")
    print(f"      - preprocessing took    : {time.perf_counter() - t0:.1f}s")

    # ---- Step 3: training ---------------------------------------------------
    print(
        f"\n[3/5] Training (dim={args.dim}, epochs={args.epochs}, "
        f"k={args.negatives}, lr={args.lr})..."
    )
    model = SkipGramNegativeSampling(
        vocab_size=len(word_to_idx), embedding_dim=args.dim, random_seed=args.seed
    )
    t0 = time.perf_counter()
    loss_history = model.train(
        centers,
        contexts,
        noise_cdf,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        negatives=args.negatives,
        n_snapshots=args.frames,
    )
    train_time = time.perf_counter() - t0
    print(f"      - trained in {train_time:.0f}s ({train_time/60:.1f} min)")

    embeddings = model.get_embeddings()
    np.savez_compressed(
        outdir / "embeddings.npz",
        embeddings=embeddings,
        words=np.array([idx_to_word[i] for i in range(len(idx_to_word))]),
        loss_history=np.array(loss_history),
    )
    print(f"      - checkpoint saved to {outdir / 'embeddings.npz'}")

    # ---- Step 4: evaluation -------------------------------------------------
    metrics = evaluate.report(embeddings, word_to_idx, idx_to_word, categories)

    # ---- Step 5: figures ----------------------------------------------------
    print("\n[5/5] Rendering figures...")

    rows, words, labels = visualize.collect_category_words(
        word_to_idx, categories.categories
    )
    coords, var_ratio = reduce_dimensions(embeddings[rows], n_components=2)
    visualize.plot_categories(
        coords,
        words,
        labels,
        explained_variance=var_ratio,
        silhouette=metrics["silhouette"],
        output_path=str(outdir / "embeddings_categories.png"),
        corpus=categories.title,
    )

    top_n = min(250, len(word_to_idx))
    freq_rows = list(range(top_n))
    freq_words = [idx_to_word[i] for i in freq_rows]
    freq_coords, _ = reduce_dimensions(embeddings[:top_n], n_components=2)
    visualize.plot_frequent_words(
        freq_coords,
        freq_words,
        output_path=str(outdir / "embeddings_frequent.png"),
    )

    visualize.plot_loss_curve(loss_history, str(outdir / "loss_curve.png"))

    if not args.no_interactive:
        category_neighbours = evaluate.neighbour_table(embeddings, idx_to_word, rows)
        visualize.plot_interactive_categories(
            coords,
            words,
            labels,
            neighbours=category_neighbours,
            rows=rows,
            explained_variance=var_ratio,
            silhouette=metrics["silhouette"],
            output_path=str(outdir / "embeddings_categories.html"),
            corpus=categories.title,
        )

        freq_neighbours = evaluate.neighbour_table(embeddings, idx_to_word, freq_rows)
        visualize.plot_interactive_frequent(
            freq_coords,
            freq_words,
            counts[:top_n],
            neighbours=freq_neighbours,
            output_path=str(outdir / "embeddings_frequent.html"),
        )

    if args.frames and model.snapshots:
        visualize.animate_training(
            model.snapshots,
            rows,
            words,
            labels,
            output_path=str(outdir / "training_animation.gif"),
            fps=args.fps,
        )

    print("\n" + "=" * 62)
    print(f"  Done in {train_time:.0f}s of training.")
    print(f"  Final loss     : {loss_history[-1]:.4f}")
    print(f"  Silhouette     : {metrics['silhouette']:+.4f} "
          f"(random baseline {metrics['silhouette_random_baseline']:+.4f})")
    print(f"  Artifacts      : {outdir}/")
    print("                   the .html files are interactive — open them in a")
    print("                   browser; they carry more than the .png versions do")
    print(f"  Compare against: expected/")
    print("=" * 62)


if __name__ == "__main__":
    main()
