"""Embedding-similarity cache for full pipeline answers.

Two users asking the same question in different words ("what's our refund
window" vs "how long do customers have to request a refund") produce
different exact-match cache keys but can safely share an already-verified
answer. This cache stores the normalized query embedding alongside each
cached result and, on lookup, scans stored entries for the closest match by
cosine similarity, returning it only if it clears `similarity_threshold`.

Every entry is scoped by an opaque `context_key` supplied by the caller
(see graph/pipeline.py's `kb_fingerprint`, built from the current set of
valid document ids). A lookup only ever considers entries written under an
identical context_key. This is what lets the cache be safely shared across
users/questions while still being invalidated automatically the moment the
knowledge base changes -- a stale cached answer citing a deleted document
can never be served, because its context_key no longer matches.

Callers decide *what* is worth caching (graph/pipeline.py only ever stores
answers that passed groundedness/relevance grading); this module only
handles the storage/lookup mechanics.

Linear scan over stored entries is O(n) in cache size, which is fine at the
scale this is built for (low hundreds of entries per process). A deployment
caching millions of distinct questions would want an ANN index instead --
noted rather than solved here because it isn't the bottleneck at this scale.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
import time
from typing import Any

from app.rag.embeddings import embed_query


@dataclass
class _Entry:
    embedding: list[float]
    value: Any
    context_key: str
    expires_at: float


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0


def _cosine(a: list[float], b: list[float]) -> float:
    # app.rag.embeddings always returns L2-normalized vectors (both the
    # CLIP-backed model path and the deterministic hash fallback), so a
    # plain dot product already *is* cosine similarity -- no need to
    # re-normalize on every lookup.
    return sum(x * y for x, y in zip(a, b))


class SemanticCache:
    """Thread-safe, size- and time-bounded, embedding-similarity cache."""

    def __init__(self, max_entries: int, ttl_seconds: float, similarity_threshold: float) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than zero")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._entries: "OrderedDict[int, _Entry]" = OrderedDict()
        self._next_id = 0
        self._lock = Lock()
        self.stats = CacheStats()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if entry.expires_at < now]
        for key in expired:
            del self._entries[key]
            self.stats.expirations += 1

    def get(self, query: str, *, context_key: str = "") -> Any | None:
        embedding = embed_query(query)
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            best_key = None
            best_score = 0.0
            for key, entry in self._entries.items():
                if entry.context_key != context_key:
                    continue
                score = _cosine(embedding, entry.embedding)
                if score > best_score:
                    best_score = score
                    best_key = key
            if best_key is not None and best_score >= self.similarity_threshold:
                self.stats.hits += 1
                return self._entries[best_key].value
            self.stats.misses += 1
            return None

    def put(self, query: str, value: Any, *, context_key: str = "") -> None:
        embedding = embed_query(query)
        with self._lock:
            self._entries[self._next_id] = _Entry(
                embedding=embedding,
                value=value,
                context_key=context_key,
                expires_at=time.monotonic() + self.ttl_seconds,
            )
            self._next_id += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.stats.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._next_id = 0
            self.stats = CacheStats()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
