"""Optional image captioning via BLIP (Salesforce/blip-image-captioning-base).

Heavy deps (torch, transformers) are imported lazily so the core system works
without them. If captioning is disabled or deps are missing, this is a no-op
and text queries simply fall back to whatever captions already exist.
"""

from __future__ import annotations

from typing import Optional

from PIL import Image


class Captioner:
    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: WPS433 (lazy import on purpose)
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._torch = torch
        dev = self.device
        if dev == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        self._device = dev
        self._processor = BlipProcessor.from_pretrained(self.model_name)
        self._model = BlipForConditionalGeneration.from_pretrained(self.model_name).to(dev)
        self._model.eval()

    def caption(self, path: str) -> Optional[str]:
        try:
            self._ensure_loaded()
            with Image.open(path) as im:
                image = im.convert("RGB")
            inputs = self._processor(image, return_tensors="pt").to(self._device)
            with self._torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=30)
            text = self._processor.decode(out[0], skip_special_tokens=True)
            return text.strip() or None
        except Exception as e:  # never let captioning break indexing
            print(f"[captioner] failed on {path}: {e}")
            return None
