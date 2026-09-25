"""Versioned evidence registry: stable, content-addressed IDs for every
retrievable unit crossing this pipeline -- a text/image chunk, a
structured SQL result, or a predictive-model explanation -- plus the
small amount of provenance metadata every citation and claim needs to
point at *evidence*, not just a position in whatever list happened to be
retrieved this turn.

Why a stable id and not the vector store's own point id
---------------------------------------------------------
`VectorStore.add_chunks` assigns each chunk a fresh `uuid.uuid4()` point id
on every ingestion (see rag/vector_store.py) -- the right identity for the
storage layer (Qdrant/local-JSON point keys must be unique per write), but
the wrong identity for provenance: re-ingesting the same document (a
retried failed upload -- see api/routes_documents.py's `doc.attempts`)
would silently mint new point ids for what is conceptually the same
chunk, breaking any citation/claim that had already captured the old one.

`evidence_id_for()` instead derives a deterministic id from
(document_id, locator): the same document/page/chunk-index always yields
the same id, independent of *when* or *how many times* it was ingested.
`version` travels alongside it separately (see `stamp_vector_payload`),
so a claim's evidence reference means "this document's chunk N, as it
stood in ingestion version V" -- stable identity, mutable version.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any


def evidence_id_for(document_id: str, locator: str) -> str:
    """Deterministic, content-addressed id for one piece of document
    evidence. Stable across re-ingestion: the same (document_id, locator)
    pair always yields the same id, so a citation/claim captured before a
    document was reprocessed still resolves to the same evidence_id
    afterwards (see this module's docstring). Not a secret and never
    reversed anywhere -- a short hash keeps ids compact and
    collision-safe without encoding anything about document content.
    """
    digest = hashlib.blake2b(f"{document_id}:{locator}".encode("utf-8"), digest_size=10).hexdigest()
    return f"ev_{digest}"


def locator_for(metadata: dict[str, Any], position: int) -> str:
    """A short, stable-within-a-document locator string for a chunk's
    metadata (see rag/chunking.py's Chunk.metadata): page + chunk_index
    when both are present (a PDF), just chunk_index for plain text, or
    the chunk's ordinal `position` in ingestion order as a last resort
    (image chunks, and anything else with no page/chunk_index). Preferring
    the most structural locator available keeps ids meaningful even
    though `position` alone would technically also be unique.
    """
    page = metadata.get("page")
    chunk_index = metadata.get("chunk_index")
    if page is not None and chunk_index is not None:
        return f"page:{page}:chunk:{chunk_index}"
    if chunk_index is not None:
        return f"chunk:{chunk_index}"
    if page is not None:
        return f"page:{page}"
    return f"pos:{position}"


def evidence_id_for_query(table: str, sql: str) -> str:
    """Evidence id for a structured (SQL) answer -- see
    agents/structured_query.py. The evidence *is* the exact read-only
    query executed against a specific table, not a row range, so the id
    is derived from (table, normalized sql) rather than a locator: the
    same query against the same table is the same evidence; a
    byte-for-byte different query against the same table is not.
    """
    normalized = " ".join(sql.split())
    digest = hashlib.blake2b(f"{table}:{normalized}".encode("utf-8"), digest_size=10).hexdigest()
    return f"ev_{digest}"


def evidence_id_for_model(table: str, target_column: str, discriminator: dict[str, Any]) -> str:
    """Evidence id for one passage of a predictive-model explanation (see
    agents/predict_agent.py) -- identified by the trained model
    (table + target column) plus a caller-supplied discriminator (the
    input values the prediction was made for, together with which part
    of the explanation this passage is), so distinct passages for the
    same prediction get distinct, still-deterministic ids.
    """
    normalized = ",".join(f"{k}={discriminator[k]!r}" for k in sorted(discriminator))
    digest = hashlib.blake2b(f"{table}:{target_column}:{normalized}".encode("utf-8"), digest_size=10).hexdigest()
    return f"ev_{digest}"


@dataclass
class EvidenceRef:
    """The common shape every evidence source in this app normalizes
    into once it reaches a citation or a claim -- text/image passages
    from the vector store, a structured SQL result, or a predictive
    model's explanation. Not every retrieval stage builds one of these
    directly (the vector store still returns its own richer per-chunk
    dict, stamped with the same fields by `stamp_vector_payload` below)
    -- this dataclass documents the *contract* the rest of the pipeline
    can rely on regardless of which source produced the evidence, and is
    the extension point for a future evidence source (OCR spans, layout
    regions) to normalize into the same shape.
    """

    evidence_id: str
    document_id: str | None
    version: int | None
    modality: str  # "text" | "image" | "structured_sql" | "model_evidence"
    locator: str
    source: str | None
    text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def stamp_vector_payload(payload: dict[str, Any], *, document_id: str, position: int, version: int) -> dict[str, Any]:
    """Add the provenance fields (`evidence_id`, `locator`, `version`,
    `ingested_at`) a vector-store payload needs to become resolvable,
    versioned evidence, without disturbing any of its existing keys.
    Called once per chunk at ingestion time (see rag/vector_store.py's
    add_chunks) so every downstream reader -- retrieval, grading,
    citations, claims -- sees the same stable id with no extra plumbing.
    Mutates and returns `payload` for convenient use at the call site.
    """
    locator = locator_for(payload, position)
    payload["evidence_id"] = evidence_id_for(document_id, locator)
    payload["locator"] = locator
    payload["version"] = version
    # Used by evaluation/confidence.py's source-freshness component. A
    # wall-clock timestamp (not a document-authored date, which this app
    # has no way to extract reliably across text/PDF/image/CSV uploads)
    # -- "freshness" here means "how long has this been sitting in the
    # knowledge base", a reasonable proxy in the absence of real
    # per-document authored/updated dates.
    payload.setdefault("ingested_at", time.time())
    return payload


def attach_evidence_ids(claims: list[dict], docs: list[dict]) -> list[dict]:
    """Add an `evidence_ids` list to each claim dict (GraderAgent's
    grade_answer() output shape -- see agents/grader.py), resolving each
    claim's `citation_indices` (1-indexed positions into `docs`) to the
    stable evidence_id of the doc/passage at that position. Shared by
    every path that produces claims -- the main text-RAG/hybrid grading
    pass (agents/grader.py) and the predictive-modeling path's
    deterministic template answer (agents/predict_agent.py) -- so a
    claim always points at durable evidence, not just a citation number
    that only means something within this one turn's response.

    A citation index with no resolvable evidence_id (an older ingestion
    that predates this field, or an out-of-range index a model
    hallucinated) is silently skipped rather than raising -- an
    incomplete evidence_ids list is a smaller problem than failing the
    whole turn over a citation-mapping edge case.
    """
    for claim in claims:
        indices = claim.get("citation_indices") or []
        evidence_ids = sorted(
            {
                docs[i - 1]["evidence_id"]
                for i in indices
                if isinstance(i, int) and 1 <= i <= len(docs) and docs[i - 1].get("evidence_id")
            }
        )
        claim["evidence_ids"] = evidence_ids
    return claims
