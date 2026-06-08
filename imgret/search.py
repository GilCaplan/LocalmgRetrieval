"""Retrieval over the index.

* image -> BoW : TF-IDF weight both query and corpus histograms, cosine.
* image -> VLAD: vectors are pre-normalized, so cosine == dot product.
* text  -> caption: lightweight TF-IDF over stored captions (cross-modal via
  the captions generated at index time).

The TF-IDF matrices for BoW and captions are computed lazily and cached,
invalidated whenever the index size changes (so incremental adds stay correct).
"""

from __future__ import annotations

import re
import threading
from typing import Optional

import numpy as np

from . import encoders
from .index import IndexManager

_WORD = re.compile(r"[a-z0-9]+")


def _l2norm_rows(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n < 1e-12] = 1.0
    return m / n


class Searcher:
    def __init__(self, manager: IndexManager):
        self.m = manager
        self._lock = threading.Lock()   # guards lazy cache (re)builds
        self._bow_cache_n = -1
        self._bow_tfidf: Optional[np.ndarray] = None   # L2-normalized (N, K)
        self._bow_idf: Optional[np.ndarray] = None
        self._cap_cache_n = -1
        self._cap_ids: list[int] = []
        self._cap_vecs: Optional[np.ndarray] = None     # L2-normalized (M, V)
        self._cap_vocab: dict[str, int] = {}
        self._cap_idf: Optional[np.ndarray] = None

    # ---- BoW -----------------------------------------------------------
    def _ensure_bow(self) -> None:
        with self._lock:
            self._ensure_bow_locked()

    def _ensure_bow_locked(self) -> None:
        store = self.m.store
        if store.bow is None or len(store) == 0:
            self._bow_tfidf = None
            return
        if self._bow_cache_n == len(store):
            return
        counts = store.bow.astype(np.float32)            # (N, K) raw counts
        n_docs = counts.shape[0]
        df = (counts > 0).sum(axis=0)                    # (K,)
        idf = np.log((n_docs + 1) / (df + 1)) + 1.0
        tf = counts / np.clip(counts.sum(axis=1, keepdims=True), 1e-12, None)
        tfidf = _l2norm_rows(tf * idf[None, :])
        self._bow_tfidf = tfidf.astype(np.float32)
        self._bow_idf = idf.astype(np.float32)
        self._bow_cache_n = n_docs

    def search_bow(self, descriptors: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        self._ensure_bow()
        if self._bow_tfidf is None:
            return []
        q_counts = encoders.encode_bow(descriptors, self.m.bow_centers)
        tf = q_counts / max(q_counts.sum(), 1e-12)
        q = tf * self._bow_idf
        n = np.linalg.norm(q)
        if n < 1e-12:
            return []
        q = q / n
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = self._bow_tfidf @ q
        return self._top(scores, top_k)

    # ---- VLAD ----------------------------------------------------------
    def search_vlad(self, descriptors: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        store = self.m.store
        if store.vlad is None or len(store) == 0:
            return []
        q = self.m.encode_vlad_query(descriptors)  # PCA-aware if enabled
        if np.linalg.norm(q) < 1e-12:
            return []
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = store.vlad @ q  # both L2-normalized -> cosine
        return self._top(scores, top_k)

    # ---- captions / text ----------------------------------------------
    def _ensure_captions(self) -> None:
        with self._lock:
            self._ensure_captions_locked()

    def _ensure_captions_locked(self) -> None:
        rows = self.m.db.captioned_rows()
        if self._cap_cache_n == len(rows):
            return
        docs = [(r["id"], _WORD.findall(r["caption"].lower())) for r in rows]
        vocab: dict[str, int] = {}
        for _, toks in docs:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        V = len(vocab)
        ids: list[int] = []
        mat = np.zeros((len(docs), V), dtype=np.float32)
        for i, (img_id, toks) in enumerate(docs):
            ids.append(img_id)
            for t in toks:
                mat[i, vocab[t]] += 1.0
        if V > 0 and len(docs) > 0:
            df = (mat > 0).sum(axis=0)
            idf = np.log((len(docs) + 1) / (df + 1)) + 1.0
            tf = mat / np.clip(mat.sum(axis=1, keepdims=True), 1e-12, None)
            vecs = _l2norm_rows(tf * idf[None, :])
        else:
            idf = np.zeros((V,), np.float32)
            vecs = mat
        self._cap_ids = ids
        self._cap_vecs = vecs.astype(np.float32)
        self._cap_vocab = vocab
        self._cap_idf = idf.astype(np.float32)
        self._cap_cache_n = len(rows)

    def search_text(self, text: str, top_k: int) -> list[tuple[int, float]]:
        self._ensure_captions()
        if self._cap_vecs is None or len(self._cap_ids) == 0 or not self._cap_vocab:
            return []
        toks = _WORD.findall(text.lower())
        q = np.zeros((len(self._cap_vocab),), dtype=np.float32)
        for t in toks:
            j = self._cap_vocab.get(t)
            if j is not None:
                q[j] += 1.0
        if q.sum() < 1e-12:
            return []
        q = (q / q.sum()) * self._cap_idf
        n = np.linalg.norm(q)
        if n < 1e-12:
            return []
        q = q / n
        scores = self._cap_vecs @ q
        ranked = self._top(scores, top_k)
        # map row positions back to image ids
        return [(self._cap_ids[i], s) for i, s in ranked if s > 0]

    # ---- CLIP (text / image / fusion) ---------------------------------
    def _clip_available(self) -> bool:
        return (
            self.m.clip_enabled
            and self.m.store.clip is not None
            and self.m.store.clip.size > 0
        )

    def _clip_search(self, qvec: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        """qvec: L2-normalized (dim,). Returns (image_id, cosine) list."""
        clip = self.m.store.clip
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = clip @ qvec
        ranked = self._top(scores, top_k)
        ids = self.m.store.clip_ids
        return [(int(ids[row]), s) for row, s in ranked]

    def query_clip_text(self, text: str, top_k: int) -> list[dict]:
        if not self._clip_available():
            return []
        q = self.m._clip_obj().embed_text(text)
        return self._materialize_by_id(self._clip_search(q, top_k), "text")

    def query_clip_image(self, image_path: str, top_k: int) -> list[dict]:
        if not self._clip_available():
            return []
        q = self.m._clip_obj().embed_image(image_path)
        return self._materialize_by_id(self._clip_search(q, top_k), "clip")

    def query_fusion(self, text: str, image_path: str, top_k: int,
                     alpha: float = 0.5) -> list[dict]:
        """Combine a text and an image query in CLIP space. alpha weights text
        (0 = image only, 1 = text only)."""
        if not self._clip_available():
            return []
        emb = self.m._clip_obj()
        tv = emb.embed_text(text)
        iv = emb.embed_image(image_path)
        q = alpha * tv + (1.0 - alpha) * iv
        n = np.linalg.norm(q)
        if n < 1e-12:
            return []
        q = q / n
        return self._materialize_by_id(self._clip_search(q, top_k), "fusion")

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _top(scores: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        k = min(top_k, scores.shape[0])
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    # ---- top-level dispatch -------------------------------------------
    def query_image(self, image_path: str, method: str, top_k: int) -> list[dict]:
        q_kp, desc = self.m.extractor.extract_full(image_path)
        cfg = self.m.cfg.search
        rerank = bool(cfg.get("rerank", True))
        # Fetch extra candidates when re-ranking so geometry can reorder them.
        n = max(top_k, int(cfg.get("rerank_candidates", 50))) if rerank else top_k

        if method == "bow":
            hits = self.search_bow(desc, n)
        elif method == "vlad":
            hits = self.search_vlad(desc, n)
        else:
            raise ValueError(f"unknown image method: {method}")

        results = self._materialize_by_row(hits, method)
        if rerank and results:
            results = self._geometric_rerank(q_kp, desc, results, top_k,
                                             int(cfg.get("rerank_min_inliers", 8)))
        return results[:top_k]

    def _geometric_rerank(self, q_kp, q_desc, results, top_k, min_inliers):
        """Re-rank appearance candidates by RANSAC inliers vs the query."""
        from .geomverify import ransac_inliers
        from . import extract as extract_mod
        desc_dir = self.m.cfg.desc_dir
        for r in results:
            row = self.m.db.get(r["id"])
            feats = extract_mod.load_features(desc_dir, row["content_hash"]) if row else None
            if feats is None:
                r["inliers"] = 0
                continue
            c_kp, c_desc = feats
            r["inliers"] = ransac_inliers(q_kp, q_desc, c_kp, c_desc)
        # Sort: verified matches (>= min_inliers) first by inliers, then by the
        # original appearance score; unverified keep appearance order after.
        verified = [r for r in results if r.get("inliers", 0) >= min_inliers]
        rest = [r for r in results if r.get("inliers", 0) < min_inliers]
        verified.sort(key=lambda r: (r["inliers"], r["score"]), reverse=True)
        return verified + rest

    def query_text(self, text: str, top_k: int) -> list[dict]:
        hits = self.search_text(text, top_k)  # already (image_id, score)
        return self._materialize_by_id(hits, "caption")

    def _materialize_by_row(self, hits, method) -> list[dict]:
        ids = self.m.store.ids
        out = []
        for row_idx, score in hits:
            image_id = int(ids[row_idx])
            out.append(self._row_dict(image_id, score, method))
        return [r for r in out if r]

    def _materialize_by_id(self, hits, method) -> list[dict]:
        return [r for r in (self._row_dict(i, s, method) for i, s in hits) if r]

    def _row_dict(self, image_id: int, score: float, method: str) -> Optional[dict]:
        row = self.m.db.get(image_id)
        if row is None:
            return None
        return {
            "id": image_id,
            "score": round(float(score), 4),
            "method": method,
            "path": row["path"],
            "caption": row["caption"],
            "width": row["width"],
            "height": row["height"],
        }
