"""Parallel feature extraction.

SIFT extraction is the indexing bottleneck. OpenCV's detectAndCompute and image
decoding both release the GIL, so a thread pool gives real parallelism here
without the pickling / spawn / __main__ re-import headaches of processes (which
also break when launched from `-c`/stdin). Each thread keeps its own
FeatureExtractor (OpenCV detectors aren't guaranteed thread-safe to share).

Cache format (one file per content hash): `{hash}.npz` with arrays
    kp   -> (N, 2) float32 keypoint pixel coords (for RANSAC re-ranking)
    desc -> (N, dim) float32 descriptors
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np

from .features import FeatureExtractor

_tls = threading.local()


def cache_path(desc_dir: str, content_hash: str) -> str:
    return os.path.join(desc_dir, f"{content_hash}.npz")


def load_features(desc_dir: str, content_hash: str):
    """Return (kp float32, desc float32) from cache, or None if missing.

    Descriptors are stored float16 on disk to halve the cache; RootSIFT values
    are in [0,1] where float16 is plenty precise. We cast back to float32 on
    load so all downstream code (encoding, matching) is unchanged.
    """
    p = cache_path(desc_dir, content_hash)
    if not os.path.exists(p):
        return None
    try:
        d = np.load(p)
        return d["kp"].astype(np.float32), d["desc"].astype(np.float32)
    except Exception:
        return None


def _save(desc_dir: str, content_hash: str, kp: np.ndarray, desc: np.ndarray) -> None:
    # float16 descriptors halve the on-disk cache with negligible accuracy loss.
    np.savez(cache_path(desc_dir, content_hash),
             kp=kp.astype(np.float32), desc=desc.astype(np.float16))


def _thread_extractor(feature_cfg: dict) -> FeatureExtractor:
    ex = getattr(_tls, "extractor", None)
    if ex is None:
        ex = FeatureExtractor(
            kind=feature_cfg["type"],
            max_features=feature_cfg["max_features"],
            root_sift=feature_cfg.get("root_sift", True),
            max_side=feature_cfg.get("max_side", 1024),
        )
        _tls.extractor = ex
    return ex


def resolve_workers(cfg_workers: int) -> int:
    if cfg_workers and cfg_workers > 0:
        return int(cfg_workers)
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def extract_many(
    items: list[tuple[int, str, str]],
    feature_cfg: dict,
    desc_dir: str,
    workers: int,
    progress: Optional[Callable[[int, int], None]] = None,
) -> dict[int, int]:
    """Extract (or load-from-cache) features for many images. items are
    (image_id, content_hash, path). Returns {image_id: n_descriptors}."""
    n = len(items)
    counts: dict[int, int] = {}
    done = 0

    def work(item):
        image_id, chash, path = item
        cached = load_features(desc_dir, chash)
        if cached is not None:
            return image_id, int(cached[1].shape[0])
        ex = _thread_extractor(feature_cfg)
        kp, desc = ex.extract_full(path)
        _save(desc_dir, chash, kp, desc)
        return image_id, int(desc.shape[0])

    if workers <= 1:
        for item in items:
            image_id, c = work(item)
            counts[image_id] = c
            done += 1
            if progress:
                progress(done, n)
        return counts

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for image_id, c in ex.map(work, items):
            counts[image_id] = c
            done += 1
            if progress:
                progress(done, n)
    return counts
