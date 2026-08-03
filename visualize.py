import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# File: visualize.py
# Purpose: Plots of the learned embedding space.
#
# A caveat worth keeping in mind when reading these: point positions are learned
# by the model, but the colours are category labels we supply by hand. Colour
# groupings will always look tidy in the legend; only the spatial separation of
# the colours says anything about what was learned. The silhouette score is
# printed in the title so the plot cannot overstate its case.
# ==============================================================================

# Categories are read from a data file, so their names and how many there are is
# not known here. Colours are handed out in the order the categories appear,
# which keeps them stable across runs of the same spec.
PALETTE = [
    "#E6A100",  # amber
    "#8B5CF6",  # violet
    "#EF4444",  # red
    "#06B6D4",  # cyan
    "#10B981",  # green
    "#EC4899",  # pink
    "#0EA5E9",  # sky
    "#84CC16",  # lime
    "#F97316",  # orange
    "#A855F7",  # purple
    "#14B8A6",  # teal
    "#DC2626",  # crimson
]


def build_palette(labels: list[str]) -> dict[str, str]:
    """
    Maps each category to a colour, in order of first appearance.

    Past the end of the palette colours repeat, so a spec with more than twelve
    categories will have two groups sharing a colour. That is a readability
    problem rather than a correctness one — the silhouette score does not care.
    """
    unique = list(dict.fromkeys(labels))
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(unique)}


def plot_categories(
    embeddings_2d: np.ndarray,
    words: list[str],
    labels: list[str],
    explained_variance: float,
    silhouette: float,
    output_path: str,
    corpus: str = "",
):
    """
    Scatter of the labelled category words, coloured by their known group.

    Args:
        embeddings_2d: 2D coordinates, shape (n_words, 2)
        words: Word string for each row
        labels: Category name for each row
        explained_variance: Fraction of variance captured by the two components
        silhouette: Cluster separation score, printed in the title
        output_path: Where to write the PNG
        corpus: Name of the corpus, for the title
    """
    fig, ax = plt.subplots(figsize=(13, 10), dpi=150)
    colors = build_palette(labels)

    for category in dict.fromkeys(labels):
        mask = [i for i, lab in enumerate(labels) if lab == category]
        color = colors[category]
        ax.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            color=color,
            s=150,
            alpha=0.85,
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
            label=category,
        )
        for i in mask:
            ax.annotate(
                words[i],
                embeddings_2d[i],
                xytext=(7, 5),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                color="#1E293B",
                zorder=4,
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.7,
                ),
            )

    ax.set_title(
        f"{corpus} Word Embeddings (Skip-gram + Negative Sampling)".lstrip() + "\n"
        f"PCA shows {explained_variance:.0%} of total variance  |  "
        f"cluster silhouette = {silhouette:+.3f}",
        fontsize=15,
        fontweight="bold",
        pad=16,
        color="#0F172A",
    )
    ax.set_xlabel("PCA Component 1", fontsize=12, fontweight="bold", color="#475569")
    ax.set_ylabel("PCA Component 2", fontsize=12, fontweight="bold", color="#475569")
    ax.legend(loc="best", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    ax.grid(True, linestyle="--", alpha=0.4, zorder=1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      - saved {output_path}")


def plot_frequent_words(
    embeddings_2d: np.ndarray,
    words: list[str],
    output_path: str,
    label_every: int = 3,
):
    """
    Scatter of the most frequent words, giving a sense of the overall shape.

    Only every `label_every`-th point is annotated; labelling all of them makes
    the figure unreadable at this density.
    """
    fig, ax = plt.subplots(figsize=(14, 11), dpi=150)
    ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        s=28,
        color="#3B82F6",
        alpha=0.55,
        edgecolors="none",
        zorder=3,
    )
    for i in range(0, len(words), label_every):
        ax.annotate(
            words[i],
            embeddings_2d[i],
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.5,
            color="#334155",
            alpha=0.9,
            zorder=4,
        )

    ax.set_title(
        f"Embedding Space — {len(words)} most frequent words",
        fontsize=15,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    ax.set_xlabel("PCA Component 1", fontsize=11, fontweight="bold", color="#475569")
    ax.set_ylabel("PCA Component 2", fontsize=11, fontweight="bold", color="#475569")
    ax.grid(True, linestyle="--", alpha=0.35, zorder=1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      - saved {output_path}")


def plot_loss_curve(loss_history: list[float], output_path: str):
    """
    Training loss per epoch.

    Worth plotting rather than printing: a curve still descending steeply at the
    final epoch means the run stopped early, which a single final loss value
    hides completely.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    epochs = np.arange(1, len(loss_history) + 1)

    ax.plot(epochs, loss_history, color="#6366F1", linewidth=2.2, zorder=3)
    ax.scatter(epochs, loss_history, color="#6366F1", s=28, zorder=4)

    ax.set_title(
        "Training Loss (negative sampling objective)",
        fontsize=14,
        fontweight="bold",
        pad=12,
        color="#0F172A",
    )
    ax.set_xlabel("Epoch", fontsize=11, fontweight="bold", color="#475569")
    ax.set_ylabel("Mean loss", fontsize=11, fontweight="bold", color="#475569")
    ax.grid(True, linestyle="--", alpha=0.4, zorder=1)

    drop = (loss_history[0] - loss_history[-1]) / loss_history[0]
    ax.annotate(
        f"{loss_history[0]:.4f} → {loss_history[-1]:.4f}  ({drop:.1%} reduction)",
        xy=(0.97, 0.94),
        xycoords="axes fraction",
        ha="right",
        fontsize=10,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#E2E8F0"),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      - saved {output_path}")


def _hover_text(word: str, neighbours: list[tuple[str, float]], extra: str = "") -> str:
    """Builds the HTML hover label: the word, its group, and its neighbours."""
    lines = [f"<b>{word}</b>"]
    if extra:
        lines.append(f"<i>{extra}</i>")
    if neighbours:
        lines.append("<br>nearest:")
        lines += [f"  {w} ({s:.2f})" for w, s in neighbours]
    return "<br>".join(lines)


def plot_interactive_categories(
    embeddings_2d: np.ndarray,
    words: list[str],
    labels: list[str],
    neighbours: dict[int, list[tuple[str, float]]],
    rows: list[int],
    explained_variance: float,
    silhouette: float,
    output_path: str,
    corpus: str = "",
):
    """
    Interactive version of the category scatter, written as a standalone HTML
    file. Hovering a point shows its nearest neighbours, which is the detail a
    static image cannot carry; clicking legend entries isolates a category.
    """
    import plotly.graph_objects as go

    colors = build_palette(labels)

    fig = go.Figure()
    for category in dict.fromkeys(labels):
        mask = [i for i, lab in enumerate(labels) if lab == category]
        fig.add_trace(
            go.Scatter(
                x=embeddings_2d[mask, 0],
                y=embeddings_2d[mask, 1],
                mode="markers+text",
                name=category,
                text=[words[i] for i in mask],
                textposition="top center",
                textfont=dict(size=10, color="#1E293B"),
                marker=dict(
                    size=13,
                    color=colors[category],
                    line=dict(width=1.5, color="white"),
                ),
                hovertext=[
                    _hover_text(words[i], neighbours.get(rows[i], []), category)
                    for i in mask
                ],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"{corpus} Word Embeddings — Skip-gram + Negative Sampling".lstrip()
            + "<br>"
            f"<sup>PCA shows {explained_variance:.0%} of variance  |  "
            f"silhouette = {silhouette:+.3f}  |  "
            "hover for neighbours, click legend to filter</sup>",
            x=0.5,
        ),
        xaxis_title="PCA Component 1",
        yaxis_title="PCA Component 2",
        hovermode="closest",
        template="plotly_white",
        width=1100,
        height=800,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    print(f"      - saved {output_path}")


def plot_interactive_frequent(
    embeddings_2d: np.ndarray,
    words: list[str],
    counts: np.ndarray,
    neighbours: dict[int, list[tuple[str, float]]],
    output_path: str,
):
    """
    Interactive scatter of the most frequent words, coloured by corpus count.

    At this density a static plot has to drop most labels to stay readable;
    here every point keeps its label on hover and the view can be zoomed.
    """
    import plotly.graph_objects as go

    fig = go.Figure(
        go.Scatter(
            x=embeddings_2d[:, 0],
            y=embeddings_2d[:, 1],
            mode="markers",
            marker=dict(
                size=9,
                color=np.log10(counts),
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="log₁₀(count)"),
                line=dict(width=0.5, color="white"),
            ),
            hovertext=[
                _hover_text(w, neighbours.get(i, []), f"{c:,} occurrences")
                for i, (w, c) in enumerate(zip(words, counts))
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Embedding Space — {len(words)} most frequent words<br>"
            "<sup>hover for neighbours, drag to zoom, double-click to reset</sup>",
            x=0.5,
        ),
        xaxis_title="PCA Component 1",
        yaxis_title="PCA Component 2",
        template="plotly_white",
        width=1100,
        height=850,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    print(f"      - saved {output_path}")


def animate_training(
    snapshots: list[np.ndarray],
    rows: list[int],
    words: list[str],
    labels: list[str],
    output_path: str,
    fps: int = 4,
):
    """
    Animates how the embedding space separates over the course of training.

    Two details matter for this to be readable:

    1. The PCA basis is fitted once on the final snapshot and reused for every
       frame. Re-fitting per frame lets the components flip sign and rotate
       between frames, which makes the animation strobe.
    2. Each frame is centred on its own mean and rescaled to a constant RMS
       radius. Vectors start near zero and grow by orders of magnitude, so on a
       fixed absolute scale the words sit in an indistinguishable dot for most
       of the run. The centring matters as much as the scaling: projecting
       through the basis without it leaves early frames offset by the final
       snapshot's mean, which then dominates the radius and pins the cloud in a
       corner. Axes are therefore unitless.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    from sklearn.decomposition import PCA

    basis = PCA(n_components=2).fit(snapshots[-1][rows])
    components = basis.components_  # (2, dim); orientation shared by all frames

    frames = []
    for snapshot in snapshots:
        coords = snapshot[rows] @ components.T
        coords = coords - coords.mean(axis=0)
        # Median radius rather than RMS: a couple of words drift far from the
        # centre and would otherwise set the scale for everything else.
        radius = np.median(np.sqrt((coords**2).sum(axis=1)))
        frames.append(coords / max(radius, 1e-12))

    # Percentile rather than max, for the same reason. A few outliers falling
    # outside the axes is preferable to squeezing the bulk into the middle.
    limit = max(np.percentile(np.abs(np.stack(frames)), 99) * 1.15, 1e-6)

    # Hold on the finished layout for ~2s. A GIF loops immediately otherwise,
    # and the final arrangement — the only one worth reading closely — flashes
    # past in a single frame.
    n_real = len(frames)
    frames.extend([frames[-1]] * (fps * 2))

    fig, ax = plt.subplots(figsize=(11, 9), dpi=110)
    palette = build_palette(labels)
    colors = [palette[lab] for lab in labels]

    scatter = ax.scatter(
        frames[0][:, 0], frames[0][:, 1],
        c=colors, s=120, alpha=0.85,
        edgecolors="white", linewidths=1.4, zorder=3,
    )
    annotations = [
        ax.annotate(
            word, frames[0][i], xytext=(6, 4), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color="#1E293B", zorder=4,
        )
        for i, word in enumerate(words)
    ]

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("PCA Component 1 (fixed basis, rescaled)", fontsize=11,
                  fontweight="bold", color="#475569")
    ax.set_ylabel("PCA Component 2 (fixed basis, rescaled)", fontsize=11,
                  fontweight="bold", color="#475569")
    ax.grid(True, linestyle="--", alpha=0.35, zorder=1)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=9,
                   markerfacecolor=palette[c],
                   markeredgecolor="white", label=c)
        for c in dict.fromkeys(labels)
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True,
              facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=9)
    title = ax.set_title("", fontsize=14, fontweight="bold", pad=14, color="#0F172A")

    def update(frame_idx):
        coords = frames[frame_idx]
        scatter.set_offsets(coords)
        for i, annotation in enumerate(annotations):
            annotation.xy = coords[i]
            annotation.set_position((6, 4))
        progress = min(frame_idx / (n_real - 1), 1.0) if n_real > 1 else 1.0
        title.set_text(f"Embedding space forming — training {progress:.0%} complete")
        return [scatter, title, *annotations]

    animation = FuncAnimation(fig, update, frames=len(frames), interval=1000 // fps)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close()
    print(f"      - saved {output_path} ({n_real} frames at {fps} fps)")


def collect_category_words(
    word_to_idx: dict[str, int],
    categories: dict[str, list[str]],
) -> tuple[list[int], list[str], list[str]]:
    """Finds which labelled category words survived the vocabulary cutoff."""
    rows, words, labels = [], [], []
    for category, members in categories.items():
        for word in members:
            if word in word_to_idx:
                rows.append(word_to_idx[word])
                words.append(word)
                labels.append(category)
    return rows, words, labels
