"""Unit tests for app/evidence/registry.py -- pure functions, no live
services, in the same style as test_pipeline_cache.py/test_model_store.py.
"""
from app.evidence.registry import (
    attach_evidence_ids,
    evidence_id_for,
    evidence_id_for_model,
    evidence_id_for_query,
    locator_for,
    stamp_vector_payload,
)


def test_evidence_id_is_deterministic_for_same_document_and_locator():
    first = evidence_id_for("doc-1", "page:1:chunk:0")
    second = evidence_id_for("doc-1", "page:1:chunk:0")
    assert first == second


def test_evidence_id_differs_across_documents_or_locators():
    base = evidence_id_for("doc-1", "page:1:chunk:0")
    assert base != evidence_id_for("doc-2", "page:1:chunk:0")
    assert base != evidence_id_for("doc-1", "page:1:chunk:1")


def test_locator_prefers_page_and_chunk_index_when_both_present():
    assert locator_for({"page": 3, "chunk_index": 2}, position=99) == "page:3:chunk:2"


def test_locator_falls_back_to_chunk_index_then_page_then_position():
    assert locator_for({"chunk_index": 5}, position=0) == "chunk:5"
    assert locator_for({"page": 7}, position=0) == "page:7"
    assert locator_for({}, position=4) == "pos:4"


def test_stamp_vector_payload_is_stable_across_repeated_ingestion():
    """The whole point of a stable evidence_id: re-ingesting the same
    document (a retried failed upload -- see api/routes_documents.py's
    doc.attempts) must not mint a new id for the same chunk."""
    first_payload = stamp_vector_payload({"chunk_index": 0}, document_id="doc-1", position=0, version=1)
    second_payload = stamp_vector_payload({"chunk_index": 0}, document_id="doc-1", position=0, version=2)
    assert first_payload["evidence_id"] == second_payload["evidence_id"]
    assert first_payload["version"] == 1
    assert second_payload["version"] == 2
    assert "ingested_at" in first_payload


def test_evidence_id_for_query_depends_on_table_and_normalized_sql():
    a = evidence_id_for_query("customers", "SELECT avg(age) FROM customers")
    b = evidence_id_for_query("customers", "SELECT   avg(age)   FROM customers")
    c = evidence_id_for_query("orders", "SELECT avg(age) FROM customers")
    assert a == b  # whitespace-only difference normalizes to the same evidence
    assert a != c  # different table is different evidence


def test_evidence_id_for_model_depends_on_discriminator():
    base = evidence_id_for_model("customers", "churn", {"kind": "feature", "feature": "tenure"})
    other_feature = evidence_id_for_model("customers", "churn", {"kind": "feature", "feature": "income"})
    assert base != other_feature


def test_attach_evidence_ids_resolves_citation_indices_to_stable_ids():
    docs = [{"evidence_id": "ev_a"}, {"evidence_id": "ev_b"}, {}]
    claims = [
        {"claim": "x", "supported": True, "citation_indices": [1, 2]},
        {"claim": "y", "supported": True, "citation_indices": [3]},  # doc has no evidence_id
        {"claim": "z", "supported": False, "citation_indices": [99]},  # out of range
    ]
    result = attach_evidence_ids(claims, docs)
    assert result[0]["evidence_ids"] == ["ev_a", "ev_b"]
    assert result[1]["evidence_ids"] == []
    assert result[2]["evidence_ids"] == []


def test_attach_evidence_ids_handles_no_citations():
    claims = [{"claim": "x", "supported": True, "citation_indices": []}]
    result = attach_evidence_ids(claims, [{"evidence_id": "ev_a"}])
    assert result[0]["evidence_ids"] == []
