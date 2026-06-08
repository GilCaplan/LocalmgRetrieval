#!/usr/bin/env python3
"""One-command portfolio demo:

    python demo/run.py            # fetch public images -> index -> launch UI

Uses ONLY the public demo image set and an isolated demo/data index. Touches
nothing personal. Re-running is cheap: images and the index are reused.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFG = os.path.join("demo", "config.yaml")
PORT = os.environ.get("DEMO_PORT", "8000")


def main() -> None:
    os.chdir(ROOT)  # config paths are relative to the project root

    # 1) fetch public demo images if they aren't here yet
    if len(glob.glob(os.path.join(HERE, "images", "*.jpg"))) < 5:
        subprocess.run([sys.executable, os.path.join("demo", "fetch_images.py")], check=True)

    # 2) (incrementally) index them — trains codebook + CLIP + captions on first run
    subprocess.run([sys.executable, "-m", "imgret.cli", "--config", CFG, "index"], check=True)

    # 3) launch the web UI
    print(f"\n→ Demo UI at http://127.0.0.1:{PORT}\n")
    subprocess.run([sys.executable, "-m", "imgret.cli", "--config", CFG,
                    "serve", "--port", PORT])


if __name__ == "__main__":
    main()
