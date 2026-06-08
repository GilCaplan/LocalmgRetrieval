"""Configuration loading. Defaults are merged with config.yaml so a partial
file still works. All paths are expanded (~ and relative -> absolute)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "folders": [],
    "data_dir": "./data",
    "feature": {
        "type": "sift",
        "max_features": 500,
        "root_sift": True,
        "max_side": 1024,
        "workers": 0,   # 0 = auto (cpu_count - 1); 1 = serial
    },
    "codebook": {
        "bow_clusters": 1024,
        "vlad_clusters": 64,
        "train_sample_images": 300,
        "train_sample_per_image": 200,
        "vlad_pca_dim": 0,   # 0 = no PCA; else whiten VLAD down to this many dims
    },
    "captioning": {
        "enabled": False,
        "model": "Salesforce/blip-image-captioning-base",
        "device": "auto",
    },
    "clip": {
        "enabled": True,   # powers text->image and text+image fusion search
        "model": "openai/clip-vit-base-patch32",
        "device": "auto",
        "batch_size": 32,
    },
    "search": {
        "default_top_k": 12,
        "rerank": True,            # geometric (RANSAC) re-ranking of top candidates
        "rerank_candidates": 50,   # how many initial hits to geometrically verify
        "rerank_min_inliers": 8,   # below this, treat as no geometric support
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _expand(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _normalize_folders(entries: list) -> list[dict]:
    """Each folder entry may be a plain path string or a mapping
    {path: ..., sample: N}. Returns a list of {path, sample} dicts."""
    out: list[dict] = []
    for e in entries or []:
        if isinstance(e, dict):
            out.append({"path": _expand(e["path"]), "sample": e.get("sample")})
        else:
            out.append({"path": _expand(e), "sample": None})
    return out


@dataclass
class Config:
    folders: list[dict]   # each: {"path": str, "sample": int | None}
    data_dir: str
    feature: dict
    codebook: dict
    captioning: dict
    clip: dict
    search: dict
    path: str = ""
    _raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        path = path or os.environ.get("IMGRET_CONFIG", "config.yaml")
        raw: dict = {}
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        merged = _deep_merge(DEFAULTS, raw)
        return cls(
            folders=_normalize_folders(merged["folders"]),
            data_dir=_expand(merged["data_dir"]),
            feature=merged["feature"],
            codebook=merged["codebook"],
            captioning=merged["captioning"],
            clip=merged["clip"],
            search=merged["search"],
            path=_expand(path) if path else "",
            _raw=merged,
        )

    # Convenience paths inside data_dir -----------------------------------
    @property
    def db_path(self) -> str:
        return os.path.join(self.data_dir, "imgret.db")

    @property
    def desc_dir(self) -> str:
        return os.path.join(self.data_dir, "descriptors")

    @property
    def thumb_dir(self) -> str:
        return os.path.join(self.data_dir, "thumbs")

    @property
    def index_path(self) -> str:
        return os.path.join(self.data_dir, "index.npz")

    def codebook_path(self, kind: str) -> str:
        return os.path.join(self.data_dir, f"codebook_{kind}.npy")

    @property
    def pca_path(self) -> str:
        return os.path.join(self.data_dir, "vlad_pca.npz")

    @property
    def folder_paths(self) -> list[str]:
        return [f["path"] for f in self.folders]

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.desc_dir, self.thumb_dir):
            os.makedirs(d, exist_ok=True)
