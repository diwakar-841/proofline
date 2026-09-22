"""Lazy, thread-safe loader for optional heavyweight ML models.

Replaces the `@lru_cache` on the model getters in rag/embeddings.py and
rag/reranker.py, which had two production problems:

1. `lru_cache` does not cache *exceptions*. On an install where
   sentence-transformers is present but the model cannot be loaded (offline,
   Hugging Face unreachable, out of memory), every single embed/rerank call
   retried the load -- a multi-second network attempt on the hot path of every
   query -- before falling back anyway.
2. It takes no lock, so several threads hitting a cold cache each started
   loading their own copy of the model.

A failed load is now remembered for `retry_after` seconds (and logged once per
failure) so callers fall back immediately instead of re-attempting on every call.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


class LazyModel:
    def __init__(self, description: str, factory: Callable[[], Any], retry_after: float = 60.0) -> None:
        self._description = description
        self._factory = factory
        self._retry_after = retry_after
        self._lock = threading.Lock()
        self._instance: Any = None
        self._failed_at: float | None = None
        self._failure: Exception | None = None

    def get(self) -> Any:
        instance = self._instance
        if instance is not None:
            return instance
        with self._lock:
            if self._instance is not None:
                return self._instance
            if self._failed_at is not None and time.monotonic() - self._failed_at < self._retry_after:
                raise RuntimeError(f"{self._description} unavailable (recent load failure: {self._failure})")
            try:
                self._instance = self._factory()
            except Exception as exc:
                self._failed_at = time.monotonic()
                self._failure = exc
                logger.warning(
                    "could not load %s (%s: %s); using the built-in fallback and retrying in %ds",
                    self._description, type(exc).__name__, exc, int(self._retry_after),
                )
                raise
            self._failed_at = None
            self._failure = None
            return self._instance
