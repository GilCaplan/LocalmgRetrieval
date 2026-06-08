"""Local feature extraction (SIFT or ORB) used by both BoW and VLAD.

SIFT (128-d float) is the default and works best for BoW/VLAD. RootSIFT
(L1-normalize then sqrt) typically improves retrieval at zero extra cost.
ORB (32-d binary, treated as float here) is a faster lower-quality fallback.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception as e:  # pragma: no cover
    cv2 = None
    _CV2_ERR = e


class FeatureExtractor:
    def __init__(
        self,
        kind: str = "sift",
        max_features: int = 500,
        root_sift: bool = True,
        max_side: int = 1024,
    ):
        if cv2 is None:
            raise RuntimeError(f"OpenCV (cv2) is required but failed to import: {_CV2_ERR}")
        self.kind = kind.lower()
        self.max_features = int(max_features)
        self.root_sift = bool(root_sift)
        self.max_side = int(max_side)

        if self.kind == "sift":
            self._det = cv2.SIFT_create(nfeatures=self.max_features)
            self.dim = 128
        elif self.kind == "orb":
            self._det = cv2.ORB_create(nfeatures=self.max_features)
            self.dim = 32
        else:
            raise ValueError(f"unknown feature type: {kind!r} (use 'sift' or 'orb')")

    def _load_gray(self, path: str):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback via Pillow (handles some formats cv2 misses).
            try:
                from PIL import Image
                with Image.open(path) as im:
                    img = np.array(im.convert("L"))
            except Exception:
                return None
        h, w = img.shape[:2]
        longest = max(h, w)
        if self.max_side and longest > self.max_side:
            scale = self.max_side / longest
            img = cv2.resize(
                img, (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return img

    def extract(self, path: str) -> np.ndarray:
        """Return an (N, dim) float32 array of descriptors (possibly N=0)."""
        return self.extract_full(path)[1]

    def extract_full(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (keypoints_xy (N,2) float32, descriptors (N,dim) float32).

        Keypoint pixel coordinates are needed for geometric (RANSAC)
        re-ranking; they are cached alongside descriptors.
        """
        img = self._load_gray(path)
        if img is None:
            return (np.zeros((0, 2), np.float32), np.zeros((0, self.dim), np.float32))
        kps, desc = self._det.detectAndCompute(img, None)
        if desc is None or len(desc) == 0:
            return (np.zeros((0, 2), np.float32), np.zeros((0, self.dim), np.float32))
        desc = desc.astype(np.float32)
        if self.kind == "sift" and self.root_sift:
            desc = self._rootsift(desc)
        xy = np.array([kp.pt for kp in kps], dtype=np.float32)
        return (xy, desc)

    @staticmethod
    def _rootsift(desc: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        desc = desc / (desc.sum(axis=1, keepdims=True) + eps)  # L1 normalize
        return np.sqrt(desc)
