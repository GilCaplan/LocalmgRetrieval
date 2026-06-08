"""Visual vocabulary (codebook) training and nearest-centroid assignment.

A codebook is a set of K cluster centers learned with MiniBatchKMeans over a
sample of local descriptors. BoW and VLAD each use their own codebook (BoW
wants many clusters, VLAD wants few). Codebooks are saved as .npy arrays and
reused for all subsequent encoding so the index stays incrementally appendable.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def train_codebook(
    descriptors: np.ndarray,
    n_clusters: int,
    seed: int = 0,
) -> np.ndarray:
    """Train and return cluster centers, shape (n_clusters, dim)."""
    if descriptors.shape[0] < n_clusters:
        n_clusters = max(1, descriptors.shape[0])
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=max(256, 3 * n_clusters),
        max_iter=100,
        n_init=3,
        reassignment_ratio=0.01,
    )
    km.fit(descriptors)
    return km.cluster_centers_.astype(np.float32)


def assign(descriptors: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return the index of the nearest center for each descriptor.

    Uses the identity ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x.c and drops the
    ||x||^2 term (constant per row) for the argmin.
    """
    if descriptors.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    c_sq = np.einsum("ij,ij->i", centers, centers)  # (K,)
    # (N, K) = -2 X C^T + ||c||^2 ; argmin over K.
    # errstate: Apple's Accelerate BLAS raises spurious divide/overflow/invalid
    # flags from `@` on macOS; the result is exact (verified vs float64).
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = c_sq[None, :] - 2.0 * descriptors @ centers.T
    return np.argmin(scores, axis=1)


def save(centers: np.ndarray, path: str) -> None:
    np.save(path, centers.astype(np.float32))


def load(path: str) -> np.ndarray:
    return np.load(path)
