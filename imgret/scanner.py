"""Filesystem scanner: discover image files under configured folders,
hash them for de-duplication, and report only the *new or changed* ones so
indexing stays incremental.

We never move or copy images. A file is considered "already known" if its
absolute path is on record with the same (mtime, size). Otherwise we hash the
bytes: if the hash already exists (same image in another folder, or moved) we
record an alias rather than re-indexing.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from PIL import Image

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp",
}
# HEIC/HEIF are common on Mac but need pillow-heif; included opportunistically.
HEIC_EXTS = {".heic", ".heif"}


@dataclass
class Discovered:
    path: str
    content_hash: str
    mtime: float
    size: int
    width: int
    height: int


def _walk_folder(folder: str) -> list[str]:
    found: list[str] = []
    for root, dirs, files in os.walk(folder, followlinks=False):
        # Skip hidden/system dirs and obvious cache dirs to cut noise.
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".")
            and d not in {"node_modules", "Caches", "Cache"}
        ]
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTS or ext in HEIC_EXTS:
                found.append(os.path.join(root, name))
    return found


def _sample(paths: list[str], n: int) -> list[str]:
    """Deterministically pick n paths by hashing the path. Stable across runs,
    so the sampled subset stays the same when re-indexing incrementally."""
    if n is None or len(paths) <= n:
        return paths
    return sorted(paths, key=lambda p: hashlib.blake2b(p.encode("utf-8")).digest())[:n]


def iter_image_files(folders: list[dict]) -> Iterator[str]:
    """folders: list of {"path": str, "sample": int | None}."""
    seen: set[str] = set()
    for spec in folders:
        folder = spec["path"] if isinstance(spec, dict) else spec
        sample = spec.get("sample") if isinstance(spec, dict) else None
        if not os.path.isdir(folder):
            continue
        paths = _walk_folder(folder)
        if sample:
            paths = _sample(paths, int(sample))
        for p in paths:
            if p not in seen:
                seen.add(p)
                yield p


def file_hash(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _dims(path: str) -> tuple[int, int]:
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return (0, 0)


def scan(
    folders: list[str],
    known_paths: dict[str, tuple[float, int]],
    progress: Optional[Callable[[str], None]] = None,
) -> Iterator[Discovered]:
    """Yield Discovered records for files that are new or changed.

    `known_paths` maps absolute path -> (mtime, size) for everything already
    on record (see DB.known_paths). Unchanged paths are skipped without hashing.
    """
    for path in iter_image_files(folders):
        try:
            st = os.stat(path)
        except OSError:
            continue
        prev = known_paths.get(path)
        if prev is not None and abs(prev[0] - st.st_mtime) < 1e-6 and prev[1] == st.st_size:
            continue  # already indexed, unchanged
        try:
            chash = file_hash(path)
        except OSError:
            continue
        w, h = _dims(path)
        if progress:
            progress(path)
        yield Discovered(
            path=path,
            content_hash=chash,
            mtime=st.st_mtime,
            size=st.st_size,
            width=w,
            height=h,
        )
