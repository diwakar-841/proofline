"""Unit tests for the semantic answer cache in app/cache/.

test_semantic_cache_* exercises real embedding similarity via
app.rag.embeddings.embed_query, which falls back to a deterministic
hash-based embedding when sentence-transformers isn't installed (see
rag/embeddings.py) -- so these tests are meaningful and deterministic
with or without the optional ML extras installed.
"""
import time

import pytest

from app.cache.semantic_cache import SemanticCache


def test_semantic_cache_exact_repeat_is_a_hit():
    cache = SemanticCache(max_entries=10, ttl_seconds=60, similarity_threshold=0.9)
    cache.put("What is the refund window?", {"answer": "30 days"}, context_key="kb-1")
    hit = cache.get("What is the refund window?", context_key="kb-1")
    assert hit == {"answer": "30 days"}
    assert cache.stats.hits == 1


def test_semantic_cache_misses_on_unrelated_query():
    cache = SemanticCache(max_entries=10, ttl_seconds=60, similarity_threshold=0.9)
    cache.put("What is the refund window?", {"answer": "30 days"}, context_key="kb-1")
    miss = cache.get("How do I reset my password?", context_key="kb-1")
    assert miss is None
    assert cache.stats.misses == 1


def test_semantic_cache_scoped_by_context_key():
    """A cache entry written for one knowledge-base fingerprint must never be
    served to a lookup under a different fingerprint -- this is what lets
    graph/pipeline.py invalidate cached answers automatically whenever a
    document is added or removed (see kb_fingerprint)."""
    cache = SemanticCache(max_entries=10, ttl_seconds=60, similarity_threshold=0.9)
    cache.put("What is the refund window?", {"answer": "30 days"}, context_key="kb-before-delete")
    miss = cache.get("What is the refund window?", context_key="kb-after-delete")
    assert miss is None


def test_semantic_cache_evicts_oldest_when_full():
    cache = SemanticCache(max_entries=1, ttl_seconds=60, similarity_threshold=0.9)
    cache.put("first question", "first answer", context_key="kb")
    cache.put("second question", "second answer", context_key="kb")
    assert len(cache) == 1
    assert cache.stats.evictions == 1
    # The first entry was evicted to make room for the second.
    assert cache.get("first question", context_key="kb") is None


def test_semantic_cache_expires_entries():
    cache = SemanticCache(max_entries=10, ttl_seconds=0.01, similarity_threshold=0.9)
    cache.put("a question", "an answer", context_key="kb")
    time.sleep(0.02)
    assert cache.get("a question", context_key="kb") is None


def test_semantic_cache_rejects_invalid_construction():
    with pytest.raises(ValueError):
        SemanticCache(max_entries=0, ttl_seconds=60, similarity_threshold=0.9)
    with pytest.raises(ValueError):
        SemanticCache(max_entries=10, ttl_seconds=60, similarity_threshold=1.5)
