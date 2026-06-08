"""FastAPI app: serves the browser UI and the search/index API.

Run via:  python -m imgret.cli serve   (or)   uvicorn imgret.app:create_app --factory
"""

from __future__ import annotations

import io
import os
import tempfile
import threading
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image

from .config import Config
from .index import IndexManager
from .search import Searcher

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# Indexing runs in a background thread; this holds live progress for the UI.
_job = {"running": False, "stage": "", "message": "", "current": 0, "total": 0, "result": None}
_job_lock = threading.Lock()


def create_app(config_path: Optional[str] = None) -> FastAPI:
    cfg = Config.load(config_path)
    manager = IndexManager(cfg)
    searcher = Searcher(manager)
    app = FastAPI(title="imgRetrieval")

    @app.get("/", response_class=HTMLResponse)
    def home():
        with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as fh:
            return HTMLResponse(fh.read())

    @app.get("/api/status")
    def status():
        st = manager.status()
        with _job_lock:
            st["job"] = dict(_job)
        return st

    @app.post("/api/index")
    def start_index():
        with _job_lock:
            if _job["running"]:
                return JSONResponse({"error": "indexing already running"}, status_code=409)
            _job.update(running=True, stage="start", message="Starting…",
                        current=0, total=0, result=None)

        def run():
            def progress(info: dict):
                with _job_lock:
                    _job.update(info)
            try:
                res = manager.build(progress=progress)
                with _job_lock:
                    _job.update(running=False, stage="done",
                                message=res.get("message", "Done."), result=res)
            except Exception as e:  # surface failures to the UI
                with _job_lock:
                    _job.update(running=False, stage="error", message=str(e), result=None)

        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    @app.post("/api/retrain")
    def start_retrain():
        with _job_lock:
            if _job["running"]:
                return JSONResponse({"error": "job already running"}, status_code=409)
            _job.update(running=True, stage="start", message="Retraining…",
                        current=0, total=0, result=None)

        def run():
            def progress(info: dict):
                with _job_lock:
                    _job.update(info)
            try:
                res = manager.retrain(progress=progress)
                with _job_lock:
                    _job.update(running=False, stage="done", message="Retrained.", result=res)
            except Exception as e:
                with _job_lock:
                    _job.update(running=False, stage="error", message=str(e), result=None)

        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    async def _save_upload(image: UploadFile) -> str:
        data = await image.read()
        suffix = os.path.splitext(image.filename or "q.jpg")[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            return tmp.name

    @app.post("/api/search")
    async def search(
        method: str = Form(...),
        top_k: int = Form(12),
        text: Optional[str] = Form(None),
        alpha: float = Form(0.5),
        image: Optional[UploadFile] = File(None),
    ):
        method = method.lower()
        top_k = max(1, min(int(top_k), 100))
        text = (text or "").strip()
        has_img = image is not None and (image.filename or "")

        # text-only (CLIP)
        if method == "text":
            if not text:
                raise HTTPException(400, "text search needs a query")
            return {"method": method, "results": searcher.query_clip_text(text, top_k)}

        # everything else needs an image
        if not has_img:
            need = "text and an image" if method == "fusion" else "an uploaded image"
            raise HTTPException(400, f"{method} search needs {need}")
        if method == "fusion" and not text:
            raise HTTPException(400, "fusion search needs both text and an image")

        tmp_path = await _save_upload(image)
        try:
            if method in ("bow", "vlad"):
                results = searcher.query_image(tmp_path, method, top_k)
            elif method == "clip":
                results = searcher.query_clip_image(tmp_path, top_k)
            elif method == "fusion":
                results = searcher.query_fusion(text, tmp_path, top_k, alpha=float(alpha))
            else:
                raise HTTPException(400, f"unknown method: {method}")
        finally:
            os.unlink(tmp_path)
        return {"method": method, "results": results}

    @app.get("/api/thumb/{image_id}")
    def thumb(image_id: int):
        row = manager.db.get(image_id)
        if row is None or not os.path.exists(row["path"]):
            raise HTTPException(404, "not found")
        cache = os.path.join(cfg.thumb_dir, f"{image_id}.jpg")
        if not os.path.exists(cache):
            try:
                with Image.open(row["path"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((320, 320))
                    im.save(cache, "JPEG", quality=82)
            except Exception:
                raise HTTPException(415, "cannot render thumbnail")
        return FileResponse(cache, media_type="image/jpeg")

    @app.get("/api/image/{image_id}")
    def full_image(image_id: int):
        row = manager.db.get(image_id)
        if row is None or not os.path.exists(row["path"]):
            raise HTTPException(404, "not found")
        return FileResponse(row["path"])

    @app.post("/api/reveal/{image_id}")
    def reveal(image_id: int):
        # Path is resolved from the DB by id — never taken from the client.
        row = manager.db.get(image_id)
        if row is None:
            raise HTTPException(404, "not found")
        if not os.path.exists(row["path"]):
            raise HTTPException(404, "file no longer exists at its indexed path")
        from .reveal import reveal_in_file_manager
        reveal_in_file_manager(row["path"])
        return {"ok": True, "path": row["path"]}

    @app.post("/api/open/{image_id}")
    def open_file(image_id: int):
        row = manager.db.get(image_id)
        if row is None:
            raise HTTPException(404, "not found")
        if not os.path.exists(row["path"]):
            raise HTTPException(404, "file no longer exists at its indexed path")
        from .reveal import open_in_default_app
        open_in_default_app(row["path"])
        return {"ok": True, "path": row["path"]}

    return app
