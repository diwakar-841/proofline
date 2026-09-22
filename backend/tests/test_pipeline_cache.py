"""Tests for the semantic answer cache wired into graph/pipeline.py.

These exercise `kb_fingerprint`, `lookup_cached_answer`, and
`store_cached_answer` directly against hand-built GraphState-shaped dicts,
without building or invoking the actual LangGraph pipeline (see
test_pipeline_routing.py for the same style applied to the routing
functions) -- so these stay fast and don't need a real LLM/vector store.
"""
from app.config import settings
from app.graph import pipeline


def _verified_state(answer: str = "30 days [1].") -> dict:
    return {
        "answer": answer,
        "grounded": True,
        "relevant": True,
        "groundedness_score": max(settings.min_groundedness_score, 0.9),
        "critic_reason": "",
        "claims": [],
        "claim_coverage": 1.0,
        "query_variants": ["refund window"],
        "model_calls": [],
        "correction_count": 0,
        "trace": [{"node": "generate", "detail": "draft 1"}],
        "docs": [],
        "cited_docs": [],
    }


def _unverified_state() -> dict:
    state = _verified_state()
    state["grounded"] = False
    state["groundedness_score"] = 0.1
    return state


def setup_function(_):
    if pipeline._answer_cache is not None:
        pipeline._answer_cache.clear()


def test_kb_fingerprint_is_order_independent():
    assert pipeline.kb_fingerprint({"a", "b", "c"}) == pipeline.kb_fingerprint({"c", "b", "a"})


def test_kb_fingerprint_changes_when_documents_change():
    before = pipeline.kb_fingerprint({"doc-1", "doc-2"})
    after_delete = pipeline.kb_fingerprint({"doc-1"})
    assert before != after_delete


def test_kb_fingerprint_handles_empty_or_none():
    assert pipeline.kb_fingerprint(None) == pipeline.kb_fingerprint(set())


def test_store_then_lookup_round_trips_a_verified_answer():
    if not settings.cache_enabled:
        return  # nothing to test when the cache is disabled in this environment
    docs = {"doc-1", "doc-2"}
    state = _verified_state()
    pipeline.store_cached_answer("What is the refund window?", docs, state)
    hit = pipeline.lookup_cached_answer("What is the refund window?", docs)
    assert hit is not None
    assert hit["answer"] == "30 days [1]."


def test_unverified_answers_are_never_cached():
    """An answer that failed grounding/relevance grading must never be served
    to a different user's paraphrased question from cache."""
    if not settings.cache_enabled:
        return
    docs = {"doc-1"}
    state = _unverified_state()
    pipeline.store_cached_answer("What is the refund window?", docs, state)
    hit = pipeline.lookup_cached_answer("What is the refund window?", docs)
    assert hit is None


def test_cache_lookup_is_scoped_to_the_current_knowledge_base():
    """Deleting/adding a document changes the kb fingerprint, so a cached
    answer tied to the old document set must stop being reachable -- this is
    the automatic invalidation guarantee, not a bug in the similarity match."""
    if not settings.cache_enabled:
        return
    state = _verified_state()
    pipeline.store_cached_answer("What is the refund window?", {"doc-1", "doc-2"}, state)
    stale = pipeline.lookup_cached_answer("What is the refund window?", {"doc-1"})
    assert stale is None


def test_cache_stats_reports_enabled_flag():
    stats = pipeline.cache_stats()
    assert stats["enabled"] == settings.cache_enabled
