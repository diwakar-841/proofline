"""Shared multimodal embeddings with a safe deterministic fallback."""
from io import BytesIO
import hashlib
import logging
import time
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from app.config import settings
from app.rag.model_loader import LazyModel

logger = logging.getLogger(__name__)

_embedder = LazyModel("embedding model", lambda: SentenceTransformer(settings.clip_model_name))
_last_fallback_log = 0.0


def _model() -> Any:
    if SentenceTransformer is None:
        raise RuntimeError("ML embedding extras are not installed")
    return _embedder.get()


def _note_fallback(exc: Exception) -> None:
    """Say (at most once a minute) that hash-embeddings are being used.

    CLIP vectors and the hash fallback live in *different* vector spaces, so
    silently mixing them -- documents indexed under one, queries embedded under
    the other -- makes retrieval quietly return nonsense. It must be visible.
    A deliberate lightweight install (no ML extras) is logged at INFO only.
    """
    global _last_fallback_log
    now = time.monotonic()
    if now - _last_fallback_log < 60:
        return
    _last_fallback_log = now
    level = logging.INFO if SentenceTransformer is None else logging.WARNING
    logger.log(level, "embeddings: using the hash fallback (%s: %s)", type(exc).__name__, exc)


def _fallback(text: str) -> list[float]:
    values = [0.0] * settings.embedding_dim
    for token in text.lower().split():
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % settings.embedding_dim
        values[index] += 1.0
    norm = sum(value * value for value in values) ** 0.5 or 1.0
    return [value / norm for value in values]


def embed_text(text: str) -> list[float]:
    try:
        if np is None:
            raise RuntimeError("NumPy is not installed")
        vec = _model().encode(text or " ", convert_to_numpy=True, normalize_embeddings=True)
        return vec.astype(np.float32).tolist()
    except Exception as exc:
        _note_fallback(exc)
        return _fallback(text)


def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        if np is None:
            raise RuntimeError("NumPy is not installed")
        vecs = _model().encode(texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=32)
        return vecs.astype(np.float32).tolist()
    except Exception as exc:
        _note_fallback(exc)
        return [_fallback(text) for text in texts]


def embed_image(image_bytes: bytes, fallback_text: str | None = None) -> list[float]:
    try:
        if Image is None or np is None:
            raise RuntimeError("ML image extras are not installed")
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        vec = _model().encode(image, convert_to_numpy=True, normalize_embeddings=True)
        return vec.astype(np.float32).tolist()
    except Exception as exc:
        _note_fallback(exc)
        # Without CLIP (the common case on a lightweight/mobile install --
        # see clip_model_name's docstring), there is no real visual
        # embedding available. Previously this fell back to a hash of
        # "image <byte count> bytes", a string that shares no vocabulary
        # with real user queries and therefore never had any meaningful
        # cosine similarity to them -- images could only be retrieved by
        # coincidence. Embedding the caller-supplied description (a
        # caption, or the filename-derived text chunk_image() now always
        # produces) instead keeps images in the *same* fallback hash space
        # that embed_text() uses for queries, so a query that mentions
        # words from the image's caption or filename can actually match it.
        return _fallback(fallback_text or f"image {len(image_bytes)} bytes")


def embed_query(query: str) -> list[float]:
    return embed_text(query)