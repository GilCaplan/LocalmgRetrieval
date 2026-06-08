"""Generate result-montage PNGs for the portfolio demo.

Runs real queries against the demo index and renders each as a labeled image:
the query (an example image or a text string) on the left, the top retrieved
images on the right with their scores / RANSAC inliers / captions. Output goes
to demo/examples/ for embedding in the README.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont

from imgret.config import Config
from imgret.index import IndexManager
from imgret.search import Searcher

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "examples")

BG = (15, 17, 21)
PANEL = (24, 27, 34)
FG = (230, 233, 239)
MUTED = (154, 163, 178)
ACCENT = (91, 140, 255)
GREEN = (90, 200, 140)

TW, TH = 240, 180     # thumbnail size
LABEL_H = 70
GAP = 14
PAD = 22
TITLE_H = 54


def _font(size, bold=False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_TITLE = _font(22, bold=True)
F_LABEL = _font(13)
F_SCORE = _font(14, bold=True)
F_TAG = _font(13, bold=True)


def _thumb(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((TW, TH))
    canvas = Image.new("RGB", (TW, TH), PANEL)
    canvas.paste(im, ((TW - im.width) // 2, (TH - im.height) // 2))
    return canvas


def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines[:2]


def _draw_cell(canvas, draw, x, y, img, top_label, caption, accent=ACCENT, border=False):
    if border:
        draw.rectangle([x - 3, y - 3, x + TW + 2, y + TH + 2], outline=accent, width=3)
    canvas.paste(img, (x, y))
    ty = y + TH + 6
    if top_label:
        draw.text((x, ty), top_label, font=F_SCORE, fill=accent)
        ty += 18
    for line in _wrap(draw, caption, F_LABEL, TW):
        draw.text((x, ty), line, font=F_LABEL, fill=MUTED)
        ty += 16


def make_montage(title, query, results, out_name, show_inliers=False):
    """query = ('image', path) or ('text', str). results = list of row dicts."""
    n = len(results)
    width = PAD * 2 + TW + GAP + n * (TW + GAP)
    height = TITLE_H + TH + LABEL_H + PAD * 2
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((PAD, PAD), title, font=F_TITLE, fill=FG)
    y = TITLE_H + PAD

    # query cell
    qx = PAD
    if query[0] == "image":
        _draw_cell(canvas, draw, qx, y, _thumb(query[1]), "QUERY",
                   os.path.basename(query[1]), accent=GREEN, border=True)
    else:
        box = Image.new("RGB", (TW, TH), PANEL)
        bd = ImageDraw.Draw(box)
        bd.rectangle([0, 0, TW - 1, TH - 1], outline=GREEN, width=3)
        bd.text((12, 12), "TEXT QUERY", font=F_TAG, fill=GREEN)
        ty = 44
        for line in _wrap(bd, f'"{query[1]}"', _font(18, bold=True), TW - 24):
            bd.text((12, ty), line, font=_font(18, bold=True), fill=FG); ty += 26
        canvas.paste(box, (qx, y))

    # arrow separator
    ax = qx + TW + GAP // 2
    draw.text((ax - 4, y + TH // 2 - 12), "→", font=_font(26, bold=True), fill=MUTED)

    # result cells
    rx = PAD + TW + GAP
    for r in results:
        top = f"{r['score']:.3f}"
        if show_inliers and r.get("inliers") is not None:
            top += f"  · {r['inliers']} inliers"
        _draw_cell(canvas, draw, rx, y, _thumb(r["path"]), top, r.get("caption") or "")
        rx += TW + GAP

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, out_name)
    canvas.save(path)
    print("wrote", os.path.relpath(path, HERE))


def main():
    m = IndexManager(Config.load(os.path.join(HERE, "config.yaml")))
    s = Searcher(m)
    img_dir = m.cfg.folders[0]["path"]

    def p(name):
        return os.path.join(img_dir, name)

    # 1) VLAD + RANSAC near-duplicate retrieval (the SIFT showcase)
    make_montage(
        "VLAD + RANSAC geometric re-ranking  —  finds transformed copies of the same scene",
        ("image", p("cafe.jpg")),
        [r for r in s.query_image(p("cafe.jpg"), "vlad", 6) if r["id"] != _id(m, p("cafe.jpg"))][:5],
        "01_vlad_neardup.png", show_inliers=True,
    )

    # 2) CLIP image -> image (semantic visual similarity)
    make_montage(
        "CLIP image → image  —  semantic visual similarity",
        ("image", p("alps.jpg")),
        [r for r in s.query_clip_image(p("alps.jpg"), 6) if r["id"] != _id(m, p("alps.jpg"))][:5],
        "02_clip_image.png",
    )

    # 3) text -> image
    make_montage("Text → image  (CLIP)", ("text", "ocean waves"),
                 s.query_clip_text("ocean waves", 5), "03_text_ocean.png")
    make_montage("Text → image  (CLIP)", ("text", "a cup of coffee"),
                 s.query_clip_text("a cup of coffee", 5), "04_text_coffee.png")

    # 4) fusion: image + text
    make_montage(
        "Fusion  —  image + text  (α=0.5)",
        ("image", p("alps.jpg")),
        s.query_fusion("at sunset", p("alps.jpg"), 5, alpha=0.45),
        "05_fusion.png",
    )


def _id(m, path):
    row = m.db.get_by_path(path)
    return row["id"] if row else -1


if __name__ == "__main__":
    main()
