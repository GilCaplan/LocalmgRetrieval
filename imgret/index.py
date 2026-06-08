"""Index manager: orchestrates scan -> extract -> (train codebook) -> encode
-> append, plus persistence of the vector index.

Incremental contract
--------------------
* Images are deduped by content hash; descriptors are cached per hash.
* The codebook is trained once (first index run) and then reused, so new
  images are encoded against the existing vocabulary and *appended* to the
  index — existing rows are untouched. No full rebuild on add.
* `retrain()` rebuilds the vocabulary from all cached descriptors and
  re-encodes everything (use when the collection has grown/shifted a lot).
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np

from . import codebook as cb
from . import encoders
from .config import Config
from .db import DB
from .features import FeatureExtractor

Progress = Callable[[dict], None]


class IndexStore:
    """In-memory matrices for BoW (raw counts) and VLAD (normalized), with a
    parallel list of image ids. Persisted as a single .npz; appended in place."""

    def __init__(self, path: str):
        self.path = path
        self.ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.bow: Optional[np.ndarray] = None     # (N, Kbow) float32 raw counts
        self.vlad: Optional[np.ndarray] = None    # (N, Kvlad*d) float32 normalized
        # CLIP is a separately-aligned sub-index (its own id list) so it can be
        # backfilled independently of the SIFT-based BoW/VLAD rows.
        self.clip: Optional[np.ndarray] = None    # (M, dim) float32 L2-normalized
        self.clip_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.path):
            data = np.load(self.path, allow_pickle=False)
            self.ids = data["ids"]
            self.bow = data["bow"] if "bow" in data and data["bow"].size else None
            self.vlad = data["vlad"] if "vlad" in data and data["vlad"].size else None
            if "clip" in data and data["clip"].size:
                self.clip = data["clip"]
                self.clip_ids = data["clip_ids"]

    def save(self) -> None:
        np.savez(
            self.path,
            ids=self.ids,
            bow=self.bow if self.bow is not None else np.zeros((0, 0), np.float32),
            vlad=self.vlad if self.vlad is not None else np.zeros((0, 0), np.float32),
            clip=self.clip if self.clip is not None else np.zeros((0, 0), np.float32),
            clip_ids=self.clip_ids,
        )

    def append(self, image_id: int, bow_vec: np.ndarray, vlad_vec: np.ndarray) -> None:
        self.ids = np.concatenate([self.ids, [image_id]])
        self.bow = (
            bow_vec[None, :] if self.bow is None
            else np.vstack([self.bow, bow_vec[None, :]])
        )
        self.vlad = (
            vlad_vec[None, :] if self.vlad is None
            else np.vstack([self.vlad, vlad_vec[None, :]])
        )

    def set_clip(self, ids: np.ndarray, matrix: np.ndarray) -> None:
        """Replace the entire CLIP sub-index (ids aligned to rows)."""
        self.clip_ids = np.asarray(ids, dtype=np.int64)
        self.clip = matrix.astype(np.float32) if matrix.size else None

    def clip_covered_ids(self) -> set:
        return set(int(i) for i in self.clip_ids.tolist())

    def reset(self) -> None:
        self.ids = np.zeros((0,), dtype=np.int64)
        self.bow = None
        self.vlad = None
        # keep clip; it is keyed by image id and survives a BoW/VLAD rebuild

    def __len__(self) -> int:
        return int(self.ids.shape[0])


class IndexManager:
    def __init__(self, config: Config):
        self.cfg = config
        config.ensure_dirs()
        self.db = DB(config.db_path)
        self.extractor = FeatureExtractor(
            kind=config.feature["type"],
            max_features=config.feature["max_features"],
            root_sift=config.feature.get("root_sift", True),
            max_side=config.feature.get("max_side", 1024),
        )
        self.store = IndexStore(config.index_path)
        self._bow_centers: Optional[np.ndarray] = None
        self._vlad_centers: Optional[np.ndarray] = None
        self._vlad_pca = None   # VladPCA or None
        self._load_codebooks()
        self._load_vlad_pca()
        self._captioner = None  # lazy
        self._clip = None       # lazy ClipEmbedder

    # ---- codebooks -----------------------------------------------------
    def _load_codebooks(self) -> None:
        bp, vp = self.cfg.codebook_path("bow"), self.cfg.codebook_path("vlad")
        if os.path.exists(bp):
            self._bow_centers = cb.load(bp)
        if os.path.exists(vp):
            self._vlad_centers = cb.load(vp)

    @property
    def has_codebooks(self) -> bool:
        return self._bow_centers is not None and self._vlad_centers is not None

    # ---- VLAD PCA whitening (optional) ---------------------------------
    def _load_vlad_pca(self) -> None:
        if os.path.exists(self.cfg.pca_path):
            from .vlad_pca import VladPCA
            self._vlad_pca = VladPCA.load(self.cfg.pca_path)

    @property
    def vlad_pca_dim_cfg(self) -> int:
        return int(self.cfg.codebook.get("vlad_pca_dim", 0) or 0)

    def _encode_vlad_final(self, desc: np.ndarray) -> np.ndarray:
        """Raw VLAD, projected through PCA if a model is loaded."""
        raw = encoders.encode_vlad(desc, self._vlad_centers)
        if self._vlad_pca is not None:
            return self._vlad_pca.transform(raw)
        return raw

    def encode_vlad_query(self, desc: np.ndarray) -> np.ndarray:
        """Encode a query's VLAD in the same space as the stored index."""
        return self._encode_vlad_final(desc)

    def _features(self, content_hash: str, path: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (keypoints (N,2), descriptors (N,dim)) from the npz cache,
        extracting + caching on a miss. Used for single-image needs (queries,
        re-ranking). Bulk indexing uses extract.extract_many (parallel)."""
        from . import extract as extract_mod
        cached = extract_mod.load_features(self.cfg.desc_dir, content_hash)
        if cached is not None:
            return cached
        kp, desc = self.extractor.extract_full(path)
        np.savez(extract_mod.cache_path(self.cfg.desc_dir, content_hash), kp=kp, desc=desc)
        return kp, desc

    def _descriptors(self, content_hash: str, path: str) -> np.ndarray:
        return self._features(content_hash, path)[1]

    # ---- CLIP ----------------------------------------------------------
    @property
    def clip_enabled(self) -> bool:
        return bool(self.cfg.clip.get("enabled"))

    def _clip_obj(self):
        if self._clip is None:
            from .clip_embed import ClipEmbedder
            self._clip = ClipEmbedder(
                self.cfg.clip["model"], self.cfg.clip.get("device", "auto")
            )
        return self._clip

    def ensure_clip(self, progress: Optional[Progress] = None) -> int:
        """Compute CLIP embeddings for any indexed image not yet covered, and
        append them to the (separately-aligned) CLIP sub-index. Returns the
        number of newly embedded images."""
        if not self.clip_enabled:
            return 0
        covered = self.store.clip_covered_ids()
        rows = [r for r in self.db.all_images() if int(r["id"]) not in covered]
        if not rows:
            return 0

        def emit(**kw):
            if progress:
                progress(kw)

        emit(stage="clip", message=f"CLIP embedding {len(rows)} images…",
             current=0, total=len(rows))
        paths = [r["path"] for r in rows]
        new_ids = np.array([int(r["id"]) for r in rows], dtype=np.int64)
        vecs = self._clip_obj().embed_images(
            paths,
            batch_size=int(self.cfg.clip.get("batch_size", 32)),
            progress=lambda c, t: emit(stage="clip",
                                       message=f"CLIP embedding {c}/{t}",
                                       current=c, total=t),
        )
        # merge with existing coverage
        if self.store.clip is not None and self.store.clip.size:
            merged_ids = np.concatenate([self.store.clip_ids, new_ids])
            merged = np.vstack([self.store.clip, vecs])
        else:
            merged_ids, merged = new_ids, vecs
        self.store.set_clip(merged_ids, merged)
        self.store.save()
        return len(rows)

    def _captioner_obj(self):
        if self._captioner is None:
            from .captioner import Captioner
            self._captioner = Captioner(
                self.cfg.captioning["model"], self.cfg.captioning.get("device", "auto")
            )
        return self._captioner

    def ensure_captions(self, progress: Optional[Progress] = None) -> int:
        """Generate a BLIP caption for every indexed image that lacks one.
        Returns the number newly captioned. Safe to re-run / resume."""
        if not bool(self.cfg.captioning.get("enabled")):
            return 0
        rows = [r for r in self.db.all_images() if not (r["caption"] or "").strip()]
        if not rows:
            return 0
        cap = self._captioner_obj()
        done = 0
        for i, r in enumerate(rows):
            text = cap.caption(r["path"])
            if text:
                self.db.set_caption(int(r["id"]), text)
                done += 1
            if progress:
                progress({"stage": "caption",
                          "message": f"Captioning {i+1}/{len(rows)}",
                          "current": i + 1, "total": len(rows)})
        return done

    # ---- main entry points --------------------------------------------
    def build(self, progress: Optional[Progress] = None) -> dict:
        """Scan configured folders and incrementally index new/changed images."""
        from .scanner import scan

        def emit(**kw):
            if progress:
                progress(kw)

        cap_enabled = bool(self.cfg.captioning.get("enabled"))
        known = self.db.known_paths()

        # 1) discover new/changed images and register them in the DB
        emit(stage="scan", message="Scanning folders…")
        new_items: list[tuple[int, str, str]] = []  # (image_id, hash, path)
        n_seen = 0
        for d in scan(self.cfg.folders, known):
            n_seen += 1
            existing = self.db.get_by_hash(d.content_hash)
            if existing is not None:
                # duplicate content found at a new path -> record alias only
                if existing["path"] != d.path:
                    self.db.add_alias(existing["id"], d.path)
                continue
            image_id = self.db.add_image(
                d.content_hash, d.path, d.mtime, d.size, d.width, d.height
            )
            new_items.append((image_id, d.content_hash, d.path))
            emit(stage="scan", message=f"Found {len(new_items)} new images…",
                 found=len(new_items))

        if not new_items:
            return {"new": 0, "scanned": n_seen, "total": self.store.__len__(),
                    "message": "No new images."}

        # 2) extract + cache features for the new images (PARALLEL)
        from . import extract as extract_mod
        workers = extract_mod.resolve_workers(self.cfg.feature.get("workers", 0))
        emit(stage="extract", message=f"Extracting features (×{workers} workers)…",
             current=0, total=len(new_items))
        extract_mod.extract_many(
            new_items, self.cfg.feature, self.cfg.desc_dir, workers,
            progress=lambda c, t: emit(stage="extract",
                                       message=f"Extracting features {c}/{t} (×{workers})",
                                       current=c, total=t),
        )

        # 3) ensure codebooks exist (train from a sample on first run)
        if not self.has_codebooks:
            emit(stage="codebook", message="Training visual vocabulary…")
            self._train_codebooks(
                self._descriptors(ch, p) for (_, ch, p) in new_items
            )

        # 4) encode + append + (optional) caption
        for i, (image_id, chash, path) in enumerate(new_items):
            desc = self._descriptors(chash, path)
            bow_vec = encoders.encode_bow(desc, self._bow_centers)
            vlad_vec = self._encode_vlad_final(desc)
            self.store.append(image_id, bow_vec, vlad_vec)
            self.db.mark_encoded(image_id, int(desc.shape[0]))
            if cap_enabled:
                cap = self._captioner_obj().caption(path)
                if cap:
                    self.db.set_caption(image_id, cap)
            emit(stage="encode", message=f"Encoding {i+1}/{len(new_items)}",
                 current=i + 1, total=len(new_items))

        self.store.save()

        # 5) CLIP embeddings for the new images (text/fusion search)
        clip_added = self.ensure_clip(progress=progress)

        return {"new": len(new_items), "scanned": n_seen,
                "total": self.store.__len__(), "clip_added": clip_added,
                "message": "Done."}

    def _train_codebooks(self, descriptor_arrays) -> None:
        arrays = [d for d in descriptor_arrays if d.shape[0] > 0]
        per = int(self.cfg.codebook["train_sample_per_image"])
        sample_imgs = int(self.cfg.codebook["train_sample_images"])
        rng = np.random.default_rng(0)
        if len(arrays) > sample_imgs:
            idx = rng.choice(len(arrays), sample_imgs, replace=False)
            arrays = [arrays[i] for i in idx]
        sampled = []
        for d in arrays:
            if d.shape[0] > per:
                sel = rng.choice(d.shape[0], per, replace=False)
                sampled.append(d[sel])
            else:
                sampled.append(d)
        if not sampled:
            raise RuntimeError("No descriptors available to train the codebook.")
        pool = np.vstack(sampled)
        self._bow_centers = cb.train_codebook(pool, self.cfg.codebook["bow_clusters"])
        self._vlad_centers = cb.train_codebook(pool, self.cfg.codebook["vlad_clusters"])
        cb.save(self._bow_centers, self.cfg.codebook_path("bow"))
        cb.save(self._vlad_centers, self.cfg.codebook_path("vlad"))

    def retrain(self, progress: Optional[Progress] = None) -> dict:
        """Rebuild the vocabulary from ALL cached descriptors and re-encode
        every image (parallel extraction for any missing cache). Also fits the
        VLAD PCA when codebook.vlad_pca_dim > 0. Use sparingly."""
        def emit(**kw):
            if progress:
                progress(kw)

        rows = self.db.all_images()
        items = [(int(r["id"]), r["content_hash"], r["path"]) for r in rows]

        # ensure every image has a cached feature file (parallel)
        from . import extract as extract_mod
        workers = extract_mod.resolve_workers(self.cfg.feature.get("workers", 0))
        emit(stage="extract", message=f"Extracting features (×{workers})…",
             current=0, total=len(items))
        extract_mod.extract_many(
            items, self.cfg.feature, self.cfg.desc_dir, workers,
            progress=lambda c, t: emit(stage="extract",
                                       message=f"Extracting features {c}/{t} (×{workers})",
                                       current=c, total=t),
        )

        emit(stage="codebook", message="Retraining visual vocabulary…")
        self._bow_centers = self._vlad_centers = None
        self._train_codebooks(self._descriptors(ch, p) for (_, ch, p) in items)

        # First pass: raw VLAD for everyone (needed to fit PCA), plus BoW.
        emit(stage="encode", message="Encoding BoW/VLAD…", current=0, total=len(items))
        bow_rows, vlad_raw, id_list = [], [], []
        for i, (image_id, chash, path) in enumerate(items):
            desc = self._descriptors(chash, path)
            bow_rows.append(encoders.encode_bow(desc, self._bow_centers))
            vlad_raw.append(encoders.encode_vlad(desc, self._vlad_centers))
            id_list.append(image_id)
            emit(stage="encode", message=f"Encoding {i+1}/{len(items)}",
                 current=i + 1, total=len(items))
        vlad_raw = np.vstack(vlad_raw) if vlad_raw else np.zeros((0, 1), np.float32)

        # Optionally fit + apply PCA whitening to VLAD.
        self._vlad_pca = None
        if self.vlad_pca_dim_cfg > 0 and vlad_raw.shape[0] > 2:
            from .vlad_pca import VladPCA
            emit(stage="pca", message=f"Fitting VLAD PCA -> {self.vlad_pca_dim_cfg}d…")
            self._vlad_pca = VladPCA.fit(vlad_raw, self.vlad_pca_dim_cfg)
            self._vlad_pca.save(self.cfg.pca_path)
            vlad_final = self._vlad_pca.transform(vlad_raw)
        else:
            if os.path.exists(self.cfg.pca_path):
                os.remove(self.cfg.pca_path)
            vlad_final = vlad_raw

        self.store.reset()
        self.store.ids = np.array(id_list, dtype=np.int64)
        self.store.bow = np.vstack(bow_rows) if bow_rows else None
        self.store.vlad = vlad_final if vlad_final.size else None
        self.store.save()
        return {"reencoded": len(items), "total": self.store.__len__(),
                "vlad_pca_dim": (self._vlad_pca.out_dim if self._vlad_pca else 0)}

    def status(self) -> dict:
        return {
            "images": self.db.count(),
            "encoded": len(self.store),
            "captioned": self.db.count_captioned(),
            "has_codebooks": self.has_codebooks,
            "feature": self.cfg.feature["type"],
            "bow_clusters": (int(self._bow_centers.shape[0]) if self._bow_centers is not None else None),
            "vlad_clusters": (int(self._vlad_centers.shape[0]) if self._vlad_centers is not None else None),
            "captioning_enabled": bool(self.cfg.captioning.get("enabled")),
            "clip_enabled": self.clip_enabled,
            "clip_embedded": int(self.store.clip_ids.shape[0]),
            "vlad_pca_dim": (self._vlad_pca.out_dim if self._vlad_pca is not None else 0),
            "rerank": bool(self.cfg.search.get("rerank", True)),
            "folders": self.cfg.folder_paths,
        }

    @property
    def bow_centers(self):
        return self._bow_centers

    @property
    def vlad_centers(self):
        return self._vlad_centers
