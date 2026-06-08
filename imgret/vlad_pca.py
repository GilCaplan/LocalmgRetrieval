"""PCA whitening for VLAD vectors.

Standard VLAD practice: project the high-dimensional VLAD vector (k * desc_dim,
e.g. 8192) down to a few hundred whitened dimensions, then L2-normalize. This
cuts memory ~30x and usually *improves* retrieval by decorrelating the
dimensions. The PCA is fit once on the collection and reused, so new images are
projected with the stored model (keeping the index incrementally appendable).
"""

from __future__ import annotations

import numpy as np


class VladPCA:
    def __init__(self, mean: np.ndarray, components: np.ndarray):
        # components already include the whitening scale (rows = output dims)
        self.mean = mean.astype(np.float32)
        self.components = components.astype(np.float32)  # (out_dim, in_dim)
        self.out_dim = components.shape[0]

    @classmethod
    def fit(cls, vlad: np.ndarray, out_dim: int) -> "VladPCA":
        """Fit whitening PCA on (N, in_dim) VLAD vectors."""
        from sklearn.decomposition import PCA
        out_dim = int(min(out_dim, vlad.shape[1], max(1, vlad.shape[0] - 1)))
        pca = PCA(n_components=out_dim, whiten=True, svd_solver="auto", random_state=0)
        pca.fit(vlad)
        # fold whitening (divide by sqrt(explained_variance)) into the components
        scale = 1.0 / np.sqrt(pca.explained_variance_ + 1e-12)
        comps = pca.components_ * scale[:, None]
        return cls(pca.mean_, comps)

    def transform(self, vlad: np.ndarray) -> np.ndarray:
        """Project (… , in_dim) -> (… , out_dim), L2-normalized rows."""
        x = np.atleast_2d(vlad).astype(np.float32) - self.mean
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            y = x @ self.components.T  # spurious Accelerate BLAS flags on macOS
        n = np.linalg.norm(y, axis=1, keepdims=True)
        n[n < 1e-12] = 1.0
        y = (y / n).astype(np.float32)
        return y[0] if vlad.ndim == 1 else y

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean, components=self.components)

    @classmethod
    def load(cls, path: str) -> "VladPCA":
        d = np.load(path)
        return cls(d["mean"], d["components"])
