"""Fetch a small, NON-SENSITIVE demo image set for the portfolio demo.

Source: picsum.photos — real photographs under the Unsplash license (free to
use). Deterministic by `seed`, so the demo is reproducible. We also synthesize
a few geometric *variants* (rotate / crop / scale / brightness) of the most
texture-rich photos to showcase VLAD + RANSAC near-duplicate retrieval.

No personal data is touched. Everything lands in demo/images/.
"""

from __future__ import annotations

import io
import os
import urllib.request

import numpy as np
from PIL import Image, ImageEnhance

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "images")

# Varied scenes (content is whatever picsum maps each seed to — captions/CLIP
# label them automatically). ~26 base photos.
SEEDS = [
    "alps", "harbor", "market", "forest", "desert", "bridge", "cafe", "library",
    "stadium", "vineyard", "lighthouse", "subway", "canyon", "rooftop", "garden",
    "waterfall", "skyline", "barn", "pier", "temple", "meadow", "glacier",
    "bazaar", "cathedral", "orchard", "lagoon",
]

# Bases we generate near-duplicate variants from are chosen by texture (below).
N_VARIANT_BASES = 2


def _download(seed: str, w: int = 1024, h: int = 768) -> Image.Image:
    url = f"https://picsum.photos/seed/{seed}/{w}/{h}"
    req = urllib.request.Request(url, headers={"User-Agent": "imgRetrieval-demo"})
    with urllib.request.urlopen(req, timeout=30) as r:  # follows 302 redirect
        data = r.read()
    return Image.open(io.BytesIO(data)).convert("RGB")


def _sift_count(img: Image.Image) -> int:
    import cv2
    gray = np.array(img.convert("L"))
    sift = cv2.SIFT_create(nfeatures=1500)
    kp = sift.detect(gray, None)
    return len(kp)


def _variants(img: Image.Image) -> dict[str, Image.Image]:
    w, h = img.size
    out = {}
    out["rot8"] = img.rotate(8, expand=True, resample=Image.BICUBIC)
    # center crop 68%
    cw, ch = int(w * 0.68), int(h * 0.68)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    out["crop"] = img.crop((x0, y0, x0 + cw, y0 + ch))
    out["scale75"] = img.resize((int(w * 0.75), int(h * 0.75)), Image.BICUBIC)
    out["bright"] = ImageEnhance.Brightness(img).enhance(1.35)
    return out


def main() -> None:
    os.makedirs(IMG_DIR, exist_ok=True)
    bases = {}
    print(f"Downloading {len(SEEDS)} public photos from picsum.photos…")
    for i, seed in enumerate(SEEDS, 1):
        path = os.path.join(IMG_DIR, f"{seed}.jpg")
        try:
            if os.path.exists(path):
                img = Image.open(path).convert("RGB")
            else:
                img = _download(seed)
                img.save(path, "JPEG", quality=88)
            bases[seed] = img
            print(f"  [{i:2d}/{len(SEEDS)}] {seed}.jpg")
        except Exception as e:
            print(f"  [{i:2d}/{len(SEEDS)}] {seed}: FAILED ({e})")

    if not bases:
        raise SystemExit("No images downloaded — check your network connection.")

    # Pick the most texture-rich photos for near-duplicate variants.
    print("Scoring texture (SIFT) to pick near-duplicate bases…")
    scored = sorted(bases.items(), key=lambda kv: _sift_count(kv[1]), reverse=True)
    chosen = [s for s, _ in scored[:N_VARIANT_BASES]]
    print(f"  variant bases: {chosen}")
    for seed in chosen:
        for name, v in _variants(bases[seed]).items():
            v.save(os.path.join(IMG_DIR, f"{seed}__{name}.jpg"), "JPEG", quality=88)
    total = len([f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".png"))])
    print(f"Done. {total} images in {IMG_DIR}")
    # record which bases have variants (for the examples generator)
    with open(os.path.join(HERE, "variant_bases.txt"), "w") as fh:
        fh.write("\n".join(chosen))


if __name__ == "__main__":
    main()
