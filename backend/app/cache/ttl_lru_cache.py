"""Small, dependency-free, thread-safe cache: bounded by both size (LRU
eviction) and age (TTL expiry).

Used wherever we want to avoid repeating an expensive call for input we've
already seen recently, without pulling in an external cache server. See
app/cache/semantic_cache.py for the embedding-similarity cache built on top
of the same size/TTL bounding used here; this one does plain exact-key
lookups (e.g. "have we already graded this exact passage against this exact
question this process's lifetime?").
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
import time
from typing import Generic, TypeVar

V = TypeVar("V")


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


class TTLLRUCache(Generic[V]):
    """At most `max_entries` items, each valid for `ttl_seconds` after being
    written. Reading an entry refreshes its recency (true LRU); it does not
    refresh its expiry -- a stale-but-frequently-read entry still expires on
    schedule instead of living forever.
    """

    def __init__(self, max_entries: int, ttl_seconds: float) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than zero")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: "OrderedDict[str, tuple[float, V]]" = OrderedDict()
        self._lock = Lock()
        self.stats = CacheStats()

    def get(self, key: str) -> V | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.stats.misses += 1
                return None
            expires_at, value = entry
            if expires_at < now:
                del self._store[key]
                self.stats.expirations += 1
                self.stats.misses += 1
                return None
            self._store.move_to_end(key)
            self.stats.hits += 1
            return value

    def put(self, key: str, value: V) -> None:
        with self._lock:
            self._store[key] = (time.monotonic() + self.ttl_seconds, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
                self.stats.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.stats = CacheStats()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
