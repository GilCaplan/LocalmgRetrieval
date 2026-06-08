"""BoW and VLAD encoders: turn an image's local descriptors into a single
fixed-length vector using a trained codebook.

BoW  -> raw visual-word count histogram (length = #bow clusters).
       TF-IDF weighting + cosine similarity is applied at search time
       (see search.py) so the index stays correct as the collection grows.

VLAD -> aggregated residuals to each center, with power-law ("signed sqrt")
       normalization, per-cluster intra-normalization and final L2 norm. The
       resulting vectors are directly comparable by dot product / cosine.
"""

from __future__ import annotations

import numpy as np

from .codebook import assign


def encode_bow(descriptors: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return a raw count histogram, shape (K,) float32."""
    k = centers.shape[0]
    hist = np.zeros(k, dtype=np.float32)
    if descriptors.shape[0] == 0:
        return hist
    words = assign(descriptors, centers)
    counts = np.bincount(words, minlength=k).astype(np.float32)
    return counts


def encode_vlad(descriptors: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return an L2-normalized VLAD vector, shape (K*dim,) float32."""
    k, dim = centers.shape
    vlad = np.zeros((k, dim), dtype=np.float32)
    if descriptors.shape[0] == 0:
        return vlad.ravel()
    words = assign(descriptors, centers)
    for i in range(k):
        mask = words == i
        if np.any(mask):
            residual = descriptors[mask] - centers[i]
            agg = residual.sum(axis=0)
            # intra-normalization (per-cluster L2) improves robustness
            n = np.linalg.norm(agg)
            if n > 1e-12:
                agg = agg / n
            vlad[i] = agg
    v = vlad.ravel()
    # power-law normalization
    v = np.sign(v) * np.sqrt(np.abs(v))
    # global L2 normalization
    n = np.linalg.norm(v)
    if n > 1e-12:
        v = v / n
    return v.astype(np.float32)
