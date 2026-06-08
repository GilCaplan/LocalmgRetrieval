"""SQLite metadata store.

One row per *unique image* (deduped by content hash). We never copy image
bytes — only the absolute path(s), a content hash, basic metadata and an
optional caption. The visual feature vectors live in the NumPy index
(see index.py); descriptor caches live on disk keyed by hash.

Thread-safety: FastAPI serves sync endpoints from a threadpool, so several
requests can touch this one connection at once. A single sqlite3.Connection is
NOT safe for concurrent use (it can segfault in the C layer), so every access
goes through a re-entrant lock.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash  TEXT UNIQUE NOT NULL,
    path          TEXT NOT NULL,
    mtime         REAL,
    size          INTEGER,
    width         INTEGER,
    height        INTEGER,
    caption       TEXT,
    n_descriptors INTEGER DEFAULT 0,
    encoded       INTEGER DEFAULT 0,   -- 1 once present in the vector index
    added_at      REAL
);
CREATE INDEX IF NOT EXISTS idx_images_path ON images(path);

-- Extra paths where the same (deduped) image was also found.
CREATE TABLE IF NOT EXISTS aliases (
    image_id INTEGER NOT NULL,
    path     TEXT NOT NULL,
    UNIQUE(image_id, path)
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


class DB:
    def __init__(self, path: str):
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ---- lock-guarded primitives --------------------------------------
    def _write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _one(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    def _many(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    # ---- meta key/value ------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        self._write(
            "INSERT INTO meta(key, value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._one("SELECT value FROM meta WHERE key=?", (key,))
        return row["value"] if row else default

    # ---- images --------------------------------------------------------
    def get_by_hash(self, content_hash: str) -> Optional[sqlite3.Row]:
        return self._one("SELECT * FROM images WHERE content_hash=?", (content_hash,))

    def get_by_path(self, path: str) -> Optional[sqlite3.Row]:
        return self._one("SELECT * FROM images WHERE path=?", (path,))

    def get(self, image_id: int) -> Optional[sqlite3.Row]:
        return self._one("SELECT * FROM images WHERE id=?", (image_id,))

    def add_image(
        self,
        content_hash: str,
        path: str,
        mtime: float,
        size: int,
        width: int,
        height: int,
    ) -> int:
        cur = self._write(
            "INSERT INTO images(content_hash, path, mtime, size, width, height, added_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (content_hash, path, mtime, size, width, height, time.time()),
        )
        return int(cur.lastrowid)

    def add_alias(self, image_id: int, path: str) -> None:
        self._write(
            "INSERT OR IGNORE INTO aliases(image_id, path) VALUES(?,?)",
            (image_id, path),
        )

    def set_caption(self, image_id: int, caption: str) -> None:
        self._write("UPDATE images SET caption=? WHERE id=?", (caption, image_id))

    def mark_encoded(self, image_id: int, n_descriptors: int) -> None:
        self._write(
            "UPDATE images SET encoded=1, n_descriptors=? WHERE id=?",
            (n_descriptors, image_id),
        )

    def all_images(self) -> list[sqlite3.Row]:
        return self._many("SELECT * FROM images ORDER BY id")

    def known_paths(self) -> dict[str, tuple[float, int]]:
        """path -> (mtime, size) for every indexed path + alias, for fast
        incremental scanning (skip files we've already seen unchanged)."""
        out: dict[str, tuple[float, int]] = {}
        for row in self._many("SELECT path, mtime, size FROM images"):
            out[row["path"]] = (row["mtime"], row["size"])
        for row in self._many(
            "SELECT a.path AS path, i.mtime AS mtime, i.size AS size "
            "FROM aliases a JOIN images i ON i.id=a.image_id"
        ):
            out[row["path"]] = (row["mtime"], row["size"])
        return out

    def count(self) -> int:
        return int(self._one("SELECT COUNT(*) AS c FROM images")["c"])

    def count_captioned(self) -> int:
        return int(
            self._one(
                "SELECT COUNT(*) AS c FROM images WHERE caption IS NOT NULL AND caption<>''"
            )["c"]
        )

    def captioned_rows(self) -> list[sqlite3.Row]:
        return self._many(
            "SELECT id, caption FROM images WHERE caption IS NOT NULL AND caption<>''"
        )

    def close(self) -> None:
        with self._lock:
            self.conn.close()
