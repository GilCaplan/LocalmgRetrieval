"""CLIP embeddings: map images and text into one shared, L2-normalized space.

This is what powers text->image and text+image fusion search: a text query and
an image query become vectors in the same space, so retrieval is a dot product
against the image embeddings either way (and a fused query is just a normalized
combination of the two).

Heavy deps (torch, transformers) are imported lazily. On Apple Silicon the
model runs on the MPS GPU automatically.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image


class ClipEmbedder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._torch = None
        self.dim: Optional[int] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        dev = self.device
        if dev == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        self._device = dev
        self._model = CLIPModel.from_pretrained(self.model_name).to(dev)
        self._model.eval()
        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self.dim = int(self._model.config.projection_dim)

    @staticmethod
    def _l2(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        n[n < 1e-12] = 1.0
        return v / n

    def embed_text(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        inputs = self._processor(text=[text], return_tensors="pt", padding=True).to(self._device)
        with self._torch.no_grad():
            # explicit encoder -> projection (stable across transformers versions;
            # get_text_features in transformers 5.x returns the pre-projection output)
            pooled = self._model.text_model(**inputs).pooler_output
            feats = self._model.text_projection(pooled)
        return self._l2(feats.cpu().numpy())[0].astype(np.float32)

    def embed_image(self, path: str) -> np.ndarray:
        return self.embed_images([path])[0]

    def embed_images(self, paths: list[str], batch_size: int = 32,
                     progress=None) -> np.ndarray:
        """Embed a list of image paths -> (N, dim) float32, L2-normalized.
        Unreadable images yield a zero row (won't match anything)."""
        self._ensure_loaded()
        out = np.zeros((len(paths), self.dim), dtype=np.float32)
        for start in range(0, len(paths), batch_size):
            chunk = paths[start:start + batch_size]
            imgs, idx = [], []
            for j, p in enumerate(chunk):
                try:
                    with Image.open(p) as im:
                        imgs.append(im.convert("RGB"))
                    idx.append(j)
                except Exception:
                    pass  # leave zero row
            if imgs:
                inputs = self._processor(images=imgs, return_tensors="pt").to(self._device)
                with self._torch.no_grad():
                    pooled = self._model.vision_model(**inputs).pooler_output
                    feats = self._model.visual_projection(pooled)
                vecs = self._l2(feats.cpu().numpy()).astype(np.float32)
                for k, j in enumerate(idx):
                    out[start + j] = vecs[k]
            if progress:
                progress(min(start + batch_size, len(paths)), len(paths))
        return out
