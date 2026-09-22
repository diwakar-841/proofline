"""Retriever with lazy dependencies so health checks work before Qdrant starts."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from app.config import settings
from app.rag.embeddings import embed_texts
from app.rag.vector_store import get_vector_store
from app.rag.reranker import rerank
from app.agents.llm import call_json, last_model_call


PLANNER_SYSTEM = (
    "You are a retrieval planner. Produce up to three diverse search queries "
    "for the same user intent. Include the original intent, a terminology-expanded "
    "query, and a query focused on likely evidence. Return JSON only as "
    '{"queries":["..."]}. Never invent a new requirement.'
)


@dataclass
class RetrievalResult:
    docs: list[dict]
    query_variants: list[str]
    model_calls: list[dict] = field(default_factory=list)


class RetrieverAgent:
    """Stateless aside from the lazily-built vector store handle: `retrieve()`
    returns everything a caller needs (docs, the planned query variants, and
    model-call metadata) instead of stashing it on `self`.

    This class is a module-level singleton (see graph/pipeline.py) shared by
    every concurrent request. It previously stored its last call's results
    on `self.last_queries` / `self.last_model_calls`, which two concurrent
    requests would overwrite on top of each other -- the *reason*
    graph/pipeline.py had to wrap the entire graph invocation in a
    process-wide lock, serializing every RAG query behind whichever one
    happened to be running, regardless of how many CPU cores or how much
    retrieval/grading concurrency was available within a single query. See
    graph/pipeline.py's `run_pipeline` docstring for the other half of this
    fix.
    """

    def __init__(self) -> None:
        self.store = None

    def retrieve(self, query: str, valid_document_ids: set[str] | None = None) -> RetrievalResult:
        if self.store is None:
            self.store = get_vector_store()
        query_variants, model_calls = self._plan_queries(query)
        # One batched embedding call for every query variant instead of one
        # call per variant -- the underlying model amortizes batching overhead
        # across the batch, so this scales much better as multi_query_count grows.
        query_vectors = embed_texts(query_variants)

        # Each query variant needs its own independent round trip to the
        # vector store (a Qdrant network call, or a numpy search against the
        # local index) -- none of them depend on another variant's result.
        # Running them one at a time made retrieval latency scale linearly
        # with multi_query_count (3 by default). httpx/Qdrant-client I/O
        # releases the GIL while waiting on the network, so fanning these
        # out across a small thread pool turns that into roughly one round
        # trip's worth of wall-clock time regardless of how many variants
        # were planned. pool.map preserves input order, so the zip below
        # still pairs each variant with its own results.
        def _search(args: tuple[str, list[float]]) -> list[dict]:
            variant, query_vector = args
            return self.store.search_hybrid(
                variant,
                query_vector,
                top_k=settings.top_k_retrieval,
                strategy=settings.retrieval_strategy,
                rrf_k=settings.rrf_k,
                valid_document_ids=valid_document_ids,
            )

        worker_count = min(settings.retrieval_max_workers, len(query_variants)) or 1
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            results = list(pool.map(_search, zip(query_variants, query_vectors)))

        merged: dict[str, dict] = {}
        for variant, candidates in zip(query_variants, results):
            for rank, candidate in enumerate(candidates):
                key = str(candidate.get("id") or f"{variant}-{rank}")
                existing = merged.get(key)
                if existing is None or candidate.get("fusion_score", 0.0) > existing.get("fusion_score", 0.0):
                    replacement = {**candidate, "retrieval_query": variant}
                    if existing is not None:
                        # keep the hit count when a higher-scoring duplicate wins
                        replacement["query_hits"] = int(existing.get("query_hits", 1)) + 1
                    merged[key] = replacement
                else:
                    existing["query_hits"] = int(existing.get("query_hits", 1)) + 1
        docs = rerank(query, list(merged.values()), top_k=settings.top_k_after_rerank)
        return RetrievalResult(docs=docs, query_variants=query_variants, model_calls=model_calls)

    def _plan_queries(self, query: str) -> tuple[list[str], list[dict]]:
        try:
            result = call_json(
                PLANNER_SYSTEM,
                f"Original user query: {query}",
                max_tokens=1200,
                role="planner",
            )
            model_calls = [{"role": "planner", **last_model_call()}]
            raw_queries = result.get("queries", [])
            if not isinstance(raw_queries, list):
                raw_queries = []  # a bare string would otherwise be split into one "query" per character
            queries = [str(item).strip() for item in raw_queries if str(item).strip()]
            if queries:
                return list(dict.fromkeys([query, *queries]))[: settings.multi_query_count], model_calls
            return [query], model_calls
        except Exception:
            return [query], []
