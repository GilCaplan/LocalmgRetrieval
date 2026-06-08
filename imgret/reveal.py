"""Open the OS file manager at a given file (cross-platform).

* macOS:   `open -R <path>`            -> reveals & selects the file in Finder
* Windows: `explorer /select,<path>`   -> opens Explorer with the file selected
* Linux:   tries file managers that support selecting a file (nautilus, dolphin,
           nemo, …); otherwise opens the containing folder via `xdg-open`.

Also supports just opening a file in its default app (`open` / `start` /
`xdg-open`). Paths are never taken from the client directly — callers pass a
path resolved from the database by image id.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess


def reveal_in_file_manager(path: str) -> None:
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", "-R", path], check=False)
        return
    if system == "Windows":
        # explorer returns exit code 1 even on success; don't check it.
        subprocess.run(["explorer", "/select,", os.path.normpath(path)], check=False)
        return
    # Linux / other: prefer a file manager that can select the file.
    folder = os.path.dirname(path)
    selectors = [
        (["nautilus", "--select", path], "nautilus"),
        (["dolphin", "--select", path], "dolphin"),
        (["nemo", path], "nemo"),
        (["caja", path], "caja"),
        (["thunar", folder], "thunar"),
    ]
    for cmd, exe in selectors:
        if shutil.which(exe):
            subprocess.Popen(cmd)
            return
    # Last resort: open the containing directory.
    if shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", folder])


def open_in_default_app(path: str) -> None:
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", path], check=False)
    elif system == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", path])
