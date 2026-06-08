"""Geometric verification for re-ranking BoW/VLAD candidates.

BoW/VLAD score appearance only — a candidate can share many visual words yet be
a different scene. Matching the query's local features to a candidate's and
fitting a homography with RANSAC counts how many matches are *geometrically
consistent* (inliers). Re-ranking by inliers strongly favours true
same-object / same-scene matches and suppresses coincidental bag overlap.

Needs keypoint coordinates, which is why extraction caches (kp, desc).
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def ransac_inliers(
    q_kp: np.ndarray, q_desc: np.ndarray,
    c_kp: np.ndarray, c_desc: np.ndarray,
    ratio: float = 0.75,
    min_matches: int = 4,
    reproj_thresh: float = 5.0,
) -> int:
    """Return the number of RANSAC-inlier matches between two feature sets."""
    if cv2 is None:
        return 0
    if q_desc.shape[0] < min_matches or c_desc.shape[0] < min_matches:
        return 0

    bf = cv2.BFMatcher(cv2.NORM_L2)
    try:
        knn = bf.knnMatch(q_desc.astype(np.float32), c_desc.astype(np.float32), k=2)
    except cv2.error:
        return 0

    src, dst = [], []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:           # Lowe's ratio test
            src.append(q_kp[m.queryIdx])
            dst.append(c_kp[m.trainIdx])
    if len(src) < min_matches:
        return 0

    src = np.asarray(src, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray(dst, dtype=np.float32).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, reproj_thresh)
    if mask is None:
        return 0
    return int(mask.sum())
