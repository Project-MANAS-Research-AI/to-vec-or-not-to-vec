import numpy as np
from sklearn.decomposition import PCA

# ==============================================================================
# File: pca.py
# Purpose: Wrapper around scikit-learn's PCA for projecting embeddings to 2D.
# ==============================================================================


def reduce_dimensions(
    embedding_matrix: np.ndarray, n_components: int = 2
) -> tuple[np.ndarray, float]:
    """
    Projects an (n_words, embedding_dim) matrix down to `n_components` dimensions.

    Note that PCA centres its input, so the coordinates plotted here and the raw
    cosine similarities reported by `evaluate` are measured on slightly
    different geometries: centring removes the shared frequency direction that
    inflates every pairwise cosine.

    Returns:
        reduced: Array of shape (n_words, n_components)
        explained_variance: Fraction of total variance the components retain.
            Usually well under half, so most structure is not visible in 2D —
            worth stating on any figure produced from it.
    """
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(embedding_matrix)
    return reduced, float(pca.explained_variance_ratio_.sum())
