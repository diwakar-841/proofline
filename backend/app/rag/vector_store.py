"""Hybrid vector store with a durable local backend and a Qdrant adapter.

Qdrant is the recommended production backend. The local backend is deliberately
more than an in-memory mock: it persists vectors and payloads in an atomic JSON
file, which makes a single-process Termux deployment restart-safe without
requiring Docker.

The local backend's dense search is vectorized with numpy: vectors are kept
normalized in a cached matrix and scored with a single batched dot product
(`matrix @ query`) plus `argpartition` for top-k selection, instead of calling
a pure-Python cosine function once per candidate (and, previously, twice --
once to sort, once to attach the score). For a few thousand chunks this is the
difference between a search that visibly stalls and one that's instant; it
also degrades gracefully to the old per-item loop if numpy isn't available.
"""
from __future__ import annotations

import json
import math
import logging
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

try:
    import numpy as np
except ImportError:  # Keeps the local backend usable even without numpy.
    np = None  # type: ignore[assignment]

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
except ImportError:  # Optional on Termux/local-only installations.
    QdrantClient = None  # type: ignore[assignment,misc]
    qmodels = None  # type: ignore[assignment]

from app.config import settings
from app.evidence.registry import stamp_vector_payload
from app.rag.chunking import Chunk
from app.rag.embeddings import embed_image, embed_texts

logger = logging.getLogger(__name__)

# Upper bounds for the Qdrant-side lexical scan and for one upsert request.
_LEXICAL_SCAN_CAP = 2000
_UPSERT_BATCH = 128


def _cosine(a: list[float], b: list[float]) -> float:
    """Pure-Python fallback used only when numpy is unavailable."""
    numerator = sum(x * y for x, y in zip(a, b))
    left = math.sqrt(sum(x * x for x in a)) or 1
    right = math.sqrt(sum(y * y for y in b)) or 1
    return numerator / (left * right)


class VectorStore:
    def __init__(self) -> None:
        self._memory: list[dict] = []
        self._lexical: list[dict] = []
        self._lock = threading.RLock()
        self.client: QdrantClient | None = None
        index_path = Path(settings.local_index_path).expanduser()
        if not index_path.is_absolute():
            # A relative path resolves against the process's *current working
            # directory*, not against this file's location. Two different
            # ways of launching the same backend (a terminal cwd'd into
            # backend/, a systemd unit, an IDE run config, a --reload
            # respawn from a different shell) can each have a different
            # CWD, which silently points them at two different JSON files.
            # The relational DB (documents table) is always the same
            # Postgres server regardless of CWD, so that divergence shows
            # up as exactly this bug: the Knowledge Base list (DB-backed)
            # looks correct/empty after a delete, while chat retrieval
            # (vector-store-backed) keeps surfacing chunks from whatever
            # older index file this particular launch happened to load --
            # including documents that were deleted through a different
            # launch of the same app. Anchoring relative paths to a fixed
            # location (next to this backend package) makes the local index
            # restart- and launch-method-independent, matching the DB.
            backend_root = Path(__file__).resolve().parents[2]
            index_path = (backend_root / index_path).resolve()
        self._index_path = index_path
        # Cached normalized-vector matrix for the local backend's dense search.
        # Rebuilt lazily whenever `_memory` changes (see `_matrix_dirty`).
        self._matrix: "np.ndarray | None" = None
        self._matrix_dirty = True
        if settings.vector_store_mode == "qdrant" and QdrantClient is not None:
            try:
                client = QdrantClient(
                    url=settings.qdrant_url,
                    timeout=settings.qdrant_timeout_seconds,
                    prefer_grpc=settings.qdrant_prefer_grpc,
                )
                self.client = client
                self._ensure_collection()
            except Exception:
                if settings.environment == "production":
                    raise
                self.client = None
        elif settings.vector_store_mode == "qdrant" and settings.environment == "production":
            raise RuntimeError("qdrant-client is required when VECTOR_STORE_MODE=qdrant in production")
        if self.client is None:
            self._load_local()

    def _ensure_collection(self) -> None:
        assert self.client is not None
        collections = [c.name for c in self.client.get_collections().collections]
        if settings.qdrant_collection not in collections:
            self.client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=qmodels.VectorParams(size=settings.embedding_dim, distance=qmodels.Distance.COSINE),
            )

    def _load_local(self) -> None:
        try:
            with self._index_path.open("r", encoding="utf-8") as handle:
                records = json.load(handle)
            if not isinstance(records, list):
                raise ValueError("local index must be a list")
            self._memory = [item for item in records if isinstance(item, dict) and item.get("vector")]
            self._lexical = [{k: v for k, v in item.items() if k != "vector"} for item in self._memory]
        except FileNotFoundError:
            return
        except (OSError, ValueError, json.JSONDecodeError):
            # A corrupt local index should not make the API unusable. The
            # caller can re-index documents; preserve the broken file for
            # diagnosis instead of silently overwriting it.
            self._memory = []
            self._lexical = []
            # Leave the broken file exactly where it is, but keep a copy: the next
            # successful upload rewrites the index file, which would otherwise
            # destroy the only evidence of what went wrong.
            try:
                backup = self._index_path.with_name(f"{self._index_path.name}.corrupt-{int(time.time())}")
                shutil.copy2(self._index_path, backup)
                logger.error("local vector index %s is unreadable; backed up to %s and starting empty", self._index_path, backup)
            except OSError:
                logger.error("local vector index %s is unreadable and could not be backed up", self._index_path)
        finally:
            self._matrix_dirty = True

    def _persist_local(self) -> None:
        if self.client is not None:
            return
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._index_path.with_suffix(self._index_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self._memory, handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self._index_path)

    def add_chunks(self, chunks: list[Chunk], document_id: str, version: int = 1) -> int:
        """`version` is this document's ingestion attempt number (see
        api/routes_documents.py's `doc.attempts`) -- a plain monotonic
        counter for "which revision of this document produced this
        evidence", threaded into every chunk's payload alongside its
        stable evidence_id (see evidence/registry.py's docstring on why
        those are two separate, independently-tracked things).
        """
        points = []
        memory_records: list[dict] = []
        # One batched call for all text chunks (per-chunk calls made ingesting a
        # large PDF thousands of sequential model invocations).
        text_positions = [i for i, c in enumerate(chunks) if not (c.modality == "image" and c.image_bytes)]
        text_vectors = dict(zip(text_positions, embed_texts([chunks[i].text or "" for i in text_positions]))) if text_positions else {}
        for position, chunk in enumerate(chunks):
            # Pass the chunk's own text (caption, or -- as of the chunking
            # fix -- a filename-derived description) as a fallback hint so
            # a CLIP-less deployment still embeds something related to the
            # image instead of an opaque "image N bytes" string that shares
            # no vocabulary with real user queries.
            vector = (
                embed_image(chunk.image_bytes, fallback_text=chunk.text)
                if chunk.modality == "image" and chunk.image_bytes
                else text_vectors[position]
            )
            point_id = str(uuid.uuid4())
            payload = {
                **chunk.metadata,
                "document_id": document_id,
                "modality": chunk.modality,
                "text": chunk.text,
            }
            # Stable evidence_id + locator + version + ingested_at -- see
            # evidence/registry.py. `position` (this chunk's ordinal index
            # within THIS call) is only the locator's last-resort fallback;
            # page/chunk_index in `chunk.metadata` are preferred when present.
            stamp_vector_payload(payload, document_id=document_id, position=position, version=version)
            record = {"id": point_id, "vector": vector, **payload}
            memory_records.append(record)
            if self.client is not None:
                points.append(qmodels.PointStruct(id=point_id, vector=vector, payload=payload))
        if self.client is not None and points:
            # Batched: one request holding every chunk of a big document can exceed
            # Qdrant's request-size limit.
            for start in range(0, len(points), _UPSERT_BATCH):
                self.client.upsert(
                    collection_name=settings.qdrant_collection, points=points[start:start + _UPSERT_BATCH], wait=True
                )
        else:
            with self._lock:
                self._memory.extend(memory_records)
                self._lexical.extend([{k: v for k, v in item.items() if k != "vector"} for item in memory_records])
                self._matrix_dirty = True
                self._persist_local()
        return len(chunks)

    def _rebuild_matrix(self) -> None:
        """Recompute the cached L2-normalized vector matrix for the local backend.

        Caller must hold `self._lock`. A no-op when numpy isn't installed --
        `search()` falls back to the pure-Python path in that case.
        """
        if np is None:
            self._matrix_dirty = False
            return
        if not self._memory:
            self._matrix = None
            self._matrix_dirty = False
            return
        vectors = np.array([item["vector"] for item in self._memory], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = vectors / norms
        self._matrix_dirty = False

    def _search_local_vectorized(
        self,
        query_vector: list[float],
        top_k: int,
        modality: str | None,
        valid_document_ids: set[str] | None = None,
    ) -> list[dict]:
        assert np is not None
        if self._matrix_dirty or self._matrix is None:
            self._rebuild_matrix()
        matrix, memory = self._matrix, self._memory
        if matrix is None or not memory or top_k <= 0:
            return []
        if modality or valid_document_ids is not None:
            mask = np.array([
                (not modality or item.get("modality") == modality)
                and (valid_document_ids is None or item.get("document_id") in valid_document_ids)
                for item in memory
            ])
            if not mask.any():
                return []
            sub_matrix = matrix[mask]
            sub_memory = [item for item, keep in zip(memory, mask) if keep]
        else:
            sub_matrix = matrix
            sub_memory = memory
        query = np.asarray(query_vector, dtype=np.float32)
        query_norm = float(np.linalg.norm(query)) or 1.0
        query = query / query_norm
        scores = sub_matrix @ query
        k = min(top_k, len(scores))
        if k >= len(scores):
            order = np.argsort(-scores)
        else:
            # Partial selection: only sort the top-k, not the full candidate set.
            partial = np.argpartition(-scores, k - 1)[:k]
            order = partial[np.argsort(-scores[partial])]
        return [
            {k: v for k, v in sub_memory[i].items() if k != "vector"} | {"score": float(scores[i])}
            for i in order[:k]
        ]

    def _search_local_fallback(
        self,
        query_vector: list[float],
        top_k: int,
        modality: str | None,
        valid_document_ids: set[str] | None = None,
    ) -> list[dict]:
        """Pure-Python path used only when numpy is unavailable."""
        with self._lock:
            records = [
                item
                for item in self._memory
                if (not modality or item.get("modality") == modality)
                and (valid_document_ids is None or item.get("document_id") in valid_document_ids)
            ]
        scored = [(item, _cosine(query_vector, item["vector"])) for item in records]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            {k: v for k, v in item.items() if k != "vector"} | {"score": score}
            for item, score in scored[:top_k]
        ]

    def _qdrant_search(self, query_vector: list[float], limit: int, query_filter) -> list:
        """Nearest-neighbour search across qdrant-client versions.

        `QdrantClient.search()` was deprecated in favour of `query_points()` and
        has been removed from current releases, while requirements-qdrant.txt
        allows any 1.x -- a fresh install could therefore fail with
        AttributeError on the first query. Prefer the new API, fall back to the
        old one for older clients.
        """
        assert self.client is not None
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=settings.qdrant_collection,
                query=query_vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
            return list(response.points)
        return self.client.search(
            collection_name=settings.qdrant_collection,
            query_vector=query_vector,
            limit=limit,
            query_filter=query_filter,
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        modality: str | None = None,
        valid_document_ids: set[str] | None = None,
    ) -> list[dict]:
        if valid_document_ids is not None and not valid_document_ids:
            # "No documents" must mean "no results". Never let an empty allow-list
            # reach a backend where its semantics (match-nothing vs. no filter)
            # are not ours to guarantee -- that would be a cross-tenant leak.
            return []
        if self.client is not None:
            must: list = []
            if modality:
                must.append(qmodels.FieldCondition(key="modality", match=qmodels.MatchValue(value=modality)))
            if valid_document_ids is not None:
                # Defense-in-depth: even if the Qdrant collection retains
                # points for a document whose row was already removed from
                # the relational DB (a crashed delete, a restored snapshot,
                # a race), a live query never surfaces them -- the DB is
                # the single source of truth for what currently exists.
                must.append(qmodels.FieldCondition(key="document_id", match=qmodels.MatchAny(any=list(valid_document_ids))))
            query_filter = qmodels.Filter(must=must) if must else None
            hits = self._qdrant_search(query_vector, top_k, query_filter)
            return [{"id": h.id, "score": h.score, **(h.payload or {})} for h in hits]
        with self._lock:
            if np is not None:
                return self._search_local_vectorized(query_vector, top_k, modality, valid_document_ids)
            return self._search_local_fallback(query_vector, top_k, modality, valid_document_ids)

    def _scroll_qdrant_records(self, modality: str | None, valid_document_ids: set[str] | None) -> list[dict]:
        """Candidate chunks for token-overlap scoring when Qdrant is the backend.

        The old code scrolled the first ~200 points of the WHOLE collection --
        every tenant's chunks, unfiltered -- and only then discarded the ones
        the caller may not see, so lexical retrieval effectively covered a tiny
        arbitrary slice and silently found nothing for most users. The tenant /
        modality filter is now applied by Qdrant itself, and the scan is
        paginated up to `_LEXICAL_SCAN_CAP` chunks. (For large corpora use a
        real full-text / sparse-vector index instead of scanning.)
        """
        assert self.client is not None
        must: list = []
        if modality:
            must.append(qmodels.FieldCondition(key="modality", match=qmodels.MatchValue(value=modality)))
        if valid_document_ids is not None:
            must.append(qmodels.FieldCondition(key="document_id", match=qmodels.MatchAny(any=list(valid_document_ids))))
        scroll_filter = qmodels.Filter(must=must) if must else None
        records: list[dict] = []
        offset = None
        while len(records) < _LEXICAL_SCAN_CAP:
            points, offset = self.client.scroll(
                collection_name=settings.qdrant_collection,
                scroll_filter=scroll_filter,
                limit=min(256, _LEXICAL_SCAN_CAP - len(records)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records.extend({"id": point.id, **(point.payload or {})} for point in points)
            if offset is None or not points:
                break
        return records

    def search_lexical(
        self,
        query: str,
        top_k: int,
        modality: str | None = None,
        valid_document_ids: set[str] | None = None,
    ) -> list[dict]:
        query_tokens = set(re.findall(r"\w+", query.lower()))
        if not query_tokens:
            return []
        if valid_document_ids is not None and not valid_document_ids:
            return []
        with self._lock:
            records = [
                item
                for item in self._lexical
                if (not modality or item.get("modality") == modality)
                and (valid_document_ids is None or item.get("document_id") in valid_document_ids)
            ]
        if self.client is not None:
            try:
                records = self._scroll_qdrant_records(modality, valid_document_ids)
            except Exception:
                logger.exception("lexical search: Qdrant scroll failed; continuing with dense results only")
                records = []
        ranked: list[dict] = []
        for record in records:
            text = str(record.get("text") or record.get("caption") or "")
            tokens = set(re.findall(r"\w+", text.lower()))
            overlap = len(query_tokens & tokens)
            if overlap:
                ranked.append({**record, "lexical_score": overlap / len(query_tokens)})
        return sorted(ranked, key=lambda item: item["lexical_score"], reverse=True)[:top_k]

    def search_hybrid(
        self,
        query: str,
        query_vector: list[float],
        top_k: int,
        *,
        strategy: str = "hybrid",
        rrf_k: int = 60,
        valid_document_ids: set[str] | None = None,
    ) -> list[dict]:
        # Only run the searches the strategy actually uses (a "dense" query used to
        # also pay for a full lexical scan, and vice versa).
        dense = self.search(query_vector, top_k * 2, valid_document_ids=valid_document_ids) if strategy != "lexical" else []
        lexical = self.search_lexical(query, top_k * 2, valid_document_ids=valid_document_ids) if strategy != "dense" else []
        if strategy == "dense":
            return dense[:top_k]
        if strategy == "lexical":
            return lexical[:top_k]

        fused: dict[str, dict] = {}
        for rank, item in enumerate(dense):
            key = str(item.get("id") or f"dense-{rank}")
            fused.setdefault(key, dict(item))
            fused[key]["dense_rank"] = rank + 1
            fused[key]["fusion_score"] = fused[key].get("fusion_score", 0.0) + 1 / (rrf_k + rank + 1)
        for rank, item in enumerate(lexical):
            key = str(item.get("id") or f"lexical-{rank}")
            fused.setdefault(key, dict(item))
            fused[key]["lexical_rank"] = rank + 1
            fused[key]["fusion_score"] = fused[key].get("fusion_score", 0.0) + 1 / (rrf_k + rank + 1)
        return sorted(fused.values(), key=lambda item: item.get("fusion_score", 0.0), reverse=True)[:top_k]

    def delete_document(self, document_id: str) -> None:
        if self.client is not None:
            self.client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=qmodels.Filter(
                    must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=document_id))]
                ),
                wait=True,
            )
        with self._lock:
            self._lexical = [item for item in self._lexical if item.get("document_id") != document_id]
            self._memory = [item for item in self._memory if item.get("document_id") != document_id]
            self._matrix_dirty = True
            self._persist_local()

    def has_document(self, document_id: str) -> bool:
        """True when at least one chunk for `document_id` is in the store.

        A cheap existence check (a filtered count on Qdrant, a scan of the
        in-process list otherwise) used to confirm that a document the
        relational database calls "completed" really is searchable.
        """
        if self.client is not None:
            result = self.client.count(
                collection_name=settings.qdrant_collection,
                count_filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=document_id))]
                ),
                exact=False,
            )
            return result.count > 0
        with self._lock:
            return any(item.get("document_id") == document_id for item in self._memory)

    def status(self) -> dict:
        with self._lock:
            count = len(self._memory)
        return {
            "backend": "qdrant" if self.client is not None else "local-durable",
            "collection": settings.qdrant_collection,
            "indexed_chunks": count if self.client is None else None,
            "local_index_path": str(self._index_path) if self.client is None else None,
            "vectorized_search": np is not None if self.client is None else None,
        }

    def list_document_ids(self, limit: int = 50_000) -> set[str]:
        """Distinct document_id values currently present in the store.

        Used by the offline reconciliation job (see
        scripts/reconcile_ingestion.py) to find vectors left behind by a
        crash between a chunk write and the relational Document row that
        should track it (or, conversely, is only reachable from a
        Postgres row whose vectors never made it in) -- see
        app/api/routes_documents.py's ingestion-state handling. `limit`
        bounds the Qdrant scroll so this stays a bounded, occasional
        maintenance scan rather than something that could run unbounded
        against a very large collection; raise it for a one-off deep scan.
        """
        if self.client is not None:
            ids: set[str] = set()
            offset = None
            scanned = 0
            while scanned < limit:
                points, offset = self.client.scroll(
                    collection_name=settings.qdrant_collection,
                    limit=min(256, limit - scanned),
                    offset=offset,
                    with_payload=["document_id"],
                    with_vectors=False,
                )
                for point in points:
                    doc_id = (point.payload or {}).get("document_id")
                    if doc_id:
                        ids.add(doc_id)
                scanned += len(points)
                if offset is None or not points:
                    break
            return ids
        with self._lock:
            return {item.get("document_id") for item in self._memory if item.get("document_id")}


_store: VectorStore | None = None
_store_lock = threading.Lock()


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        # Two first callers must not each build a store: each would hold its own
        # in-memory copy of the local index and overwrite the other's writes.
        with _store_lock:
            if _store is None:
                _store = VectorStore()
    return _store
