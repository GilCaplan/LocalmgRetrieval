"""imgRetrieval — local, cross-platform image retrieval (BoW / VLAD / captions)."""

__version__ = "0.1.0"

# Register HEIC/HEIF support for Pillow if available (common on macOS).
# Optional: install `pillow-heif`. Without it, .heic files are simply skipped.
try:  # pragma: no cover
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass
