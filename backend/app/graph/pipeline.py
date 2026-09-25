"""Bounded self-correcting RAG graph.

The graph has two independent correction loops: retrieval correction rewrites
the query when evidence is weak, while answer correction regenerates or
re-retrieves when the critic finds unsupported or irrelevant claims.

A semantic answer cache sits in front of the graph (see `lookup_cached_answer`
/ `store_cached_answer` below): a paraphrase of an already-answered, already
*verified* question can be served without re-running retrieval, grading, and
generation at all. Both entry points into the graph -- the REST endpoint's
`run_pipeline` and the websocket endpoint's direct `graph.stream` loop -- call
these two functions so a query answered over one channel can be served from
cache on the other.
"""
from typing import Callable, TypedDict
from threading import Lock
import hashlib

from langgraph.graph import END, StateGraph

from app.config import settings
from app.agents import arbiter
from app.agents.grader import GraderAgent
from app.agents.retriever import RetrieverAgent
from app.agents.writer import WriterAgent
from app.cache.semantic_cache import SemanticCache
from app.evaluation import confidence as confidence_module
from app.memory import contextualize_query
from app.observability.metrics import observe_cache_lookup


class GraphState(TypedDict):
    query: str
    original_query: str
    docs: list[dict]
    cited_docs: list[dict]
    valid_document_ids: "set[str] | None"
    answer: str
    retrieval_retries: int
    generation_retries: int
    grounded: bool
    relevant: bool
    groundedness_score: float
    critic_reason: str
    claims: list[dict]
    claim_coverage: float
    query_variants: list[str]
    model_calls: list[dict]
    correction_count: int
    trace: list[dict]
    cache_hit: bool
    memory_context: str
    # Independent-provider disagreement + cross-claim contradiction check
    # (see agents/arbiter.py), and the calibrated confidence breakdown
    # derived from it (see evaluation/confidence.py) -- both computed in
    # grade_answer_node/run_hybrid, alongside the existing grounding check.
    arbitration: dict
    confidence: dict


retriever = RetrieverAgent()
grader = GraderAgent()
writer = WriterAgent()

_answer_cache = (
    SemanticCache(
        max_entries=settings.cache_max_entries,
        ttl_seconds=settings.cache_ttl_seconds,
        similarity_threshold=settings.cache_similarity_threshold,
    )
    if settings.cache_enabled
    else None
)


def kb_fingerprint(valid_document_ids: "set[str] | None") -> str:
    """A short, order-independent fingerprint of the currently active
    knowledge base, used to scope cache entries (see cache/semantic_cache.py).

    The moment a document is added or deleted, `valid_document_ids` changes,
    this fingerprint changes, and every answer cached under the old
    fingerprint stops being reachable -- automatically, with no explicit
    invalidation step required. This is what makes it safe to cache answers
    at all in a system where the underlying evidence can be deleted out
    from under a cached response.
    """
    if not valid_document_ids:
        return "empty-kb"
    digest = hashlib.sha256("|".join(sorted(valid_document_ids)).encode()).hexdigest()
    return digest[:16]


def lookup_cached_answer(query: str, valid_document_ids: "set[str] | None") -> GraphState | None:
    """Return a cached, previously-verified GraphState for a paraphrase of
    `query` against the current knowledge base, or None on a miss.

    Callers should treat the returned state as read-only: it's the same
    object stored in the cache, shared across every future cache hit for
    this entry, so mutating it (e.g. appending to its trace in place)
    would corrupt what later callers see. `run_pipeline` and the websocket
    handler both copy it before use -- see their `dict(cached)` calls.
    """
    if _answer_cache is None:
        return None
    cached = _answer_cache.get(query, context_key=kb_fingerprint(valid_document_ids))
    observe_cache_lookup(hit=cached is not None)
    return cached


def store_cached_answer(query: str, valid_document_ids: "set[str] | None", final_state: GraphState) -> None:
    """Cache `final_state` for future paraphrases of `query`, but only if it
    passed grounding/relevance grading -- an unverified draft must never be
    the thing a *different* user's question gets served from cache."""
    if _answer_cache is None:
        return
    verified = (
        final_state["grounded"]
        and final_state["relevant"]
        and final_state["groundedness_score"] >= settings.min_groundedness_score
    )
    if verified:
        _answer_cache.put(query, dict(final_state), context_key=kb_fingerprint(valid_document_ids))


def cache_stats() -> dict:
    """Summary suitable for /api/system/status -- see main.py."""
    if _answer_cache is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "entries": len(_answer_cache),
        "max_entries": _answer_cache.max_entries,
        "similarity_threshold": _answer_cache.similarity_threshold,
        "hits": _answer_cache.stats.hits,
        "misses": _answer_cache.stats.misses,
        "hit_rate": round(_answer_cache.stats.hit_rate, 3),
        "evictions": _answer_cache.stats.evictions,
    }


def _log(state: GraphState, node: str, detail: str) -> None:
    state["trace"] = (state["trace"] + [{"node": node, "detail": detail}])[-settings.max_trace_items:]


def retrieve_node(state: GraphState) -> GraphState:
    result = retriever.retrieve(state["query"], valid_document_ids=state.get("valid_document_ids"))
    state["docs"] = result.docs
    state["query_variants"] = result.query_variants
    state["model_calls"] = (state["model_calls"] + result.model_calls)[-settings.max_trace_items:]
    _log(state, "retrieve", f"{len(result.docs)} fused candidates from {len(result.query_variants)} query variants")
    return state


def grade_documents_node(state: GraphState) -> GraphState:
    graded_docs, model_calls = grader.grade_documents(state["query"], state["docs"])
    state["docs"] = graded_docs
    state["model_calls"] = (state["model_calls"] + model_calls)[-settings.max_trace_items:]
    relevant_count = sum(1 for d in state["docs"] if d.get("relevant"))
    _log(state, "grade_documents", f"{relevant_count}/{len(state['docs'])} passages passed relevance grading")
    return state


def transform_query_node(state: GraphState) -> GraphState:
    rewritten, model_calls = grader.rewrite_query(state["query"], state["docs"])
    state["model_calls"] = (state["model_calls"] + model_calls)[-settings.max_trace_items:]
    if rewritten.strip() == state["query"].strip():
        rewritten = f"{state['original_query']} supporting evidence"
    _log(state, "transform_query", "rewrote query for evidence recovery")
    state["query"] = rewritten[:settings.max_query_chars]
    state["retrieval_retries"] += 1
    return state


def generate_node(state: GraphState) -> GraphState:
    # Deliberately NOT `or state["docs"]`: falling back to the ungraded/
    # irrelevant candidates here used to make WriterAgent.generate()'s
    # "no docs -> NO_EVIDENCE_MESSAGE" fail-closed path essentially
    # unreachable, because the retriever almost always returns *some*
    # candidates even for a question the knowledge base has zero evidence
    # for -- they just don't pass grading. That silently swapped the
    # correct, instant "no evidence in the knowledge base" answer for an
    # LLM call over irrelevant context, which both produced a misleading
    # answer and burned an extra provider call (see route_after_answer_grading's
    # matching short-circuit below for why that call could then also
    # trigger a full unnecessary retry/repair storm) for a case that should
    # end immediately.
    relevant_docs = [doc for doc in state["docs"] if doc.get("relevant")]
    # Record the exact, ordered list of docs the writer was given so the
    # numbered citations embedded in the answer text ([1], [2], ...) can
    # never drift from the citations list the API/websocket layer returns --
    # both now read from this single list instead of each recomputing their
    # own "relevant" filter over state["docs"], which could disagree with
    # what the writer actually saw (e.g. after a later retry replaces docs).
    state["cited_docs"] = relevant_docs
    answer, model_calls = writer.generate(
        state["original_query"], relevant_docs, state.get("memory_context", "")
    )
    state["answer"] = answer
    state["generation_retries"] += 1
    state["model_calls"] = (state["model_calls"] + model_calls)[-settings.max_trace_items:]
    _log(state, "generate", f"draft {state['generation_retries']} created from {len(relevant_docs)} passages")
    return state


def repair_answer_node(state: GraphState) -> GraphState:
    # See generate_node's comment: no fallback to ungraded docs here either,
    # for the same reason. In practice route_after_answer_grading now ends
    # the graph before this node is ever reached with an empty cited_docs
    # (there's nothing to "repair" a no-evidence answer against), but this
    # keeps the two nodes' handling of "no relevant docs" consistent rather
    # than silently reintroducing junk context if that routing ever changes.
    relevant_docs = [doc for doc in state["docs"] if doc.get("relevant")]
    state["cited_docs"] = relevant_docs
    answer, model_calls = writer.revise(
        state["original_query"],
        relevant_docs,
        state["answer"],
        state["critic_reason"],
        state.get("memory_context", ""),
    )
    state["answer"] = answer
    state["generation_retries"] += 1
    state["correction_count"] += 1
    state["model_calls"] = (state["model_calls"] + model_calls)[-settings.max_trace_items:]
    _log(state, "repair_answer", f"repaired draft {state['generation_retries']} using claim-level validator feedback")
    return state


def grade_answer_node(state: GraphState) -> GraphState:
    # No fallback to ungraded docs here either (see generate_node's
    # comment) -- with an empty list, grader.grade_answer() takes its own
    # existing "no evidence was retrieved" fail-closed path immediately
    # instead of spending another provider call grading an answer against
    # context that was never actually relevant.
    relevant_docs = [doc for doc in state["docs"] if doc.get("relevant")]
    result, model_calls = grader.grade_answer(state["original_query"], relevant_docs, state["answer"])
    state["grounded"] = bool(result.get("grounded"))
    state["relevant"] = bool(result.get("relevant"))
    state["groundedness_score"] = float(result.get("score", 1.0 if state["grounded"] else 0.0))
    state["critic_reason"] = str(result.get("reason", ""))
    state["claims"] = result.get("claims", [])
    state["claim_coverage"] = float(result.get("claim_coverage", state["groundedness_score"]))
    state["model_calls"] = (state["model_calls"] + model_calls)[-settings.max_trace_items:]

    # A second, independently-provider-routed grading pass (when one is
    # actually configured -- see agents/arbiter.py) plus a zero-cost
    # cross-claim contradiction check, folded into the calibrated
    # confidence this turn reports alongside the raw groundedness score.
    primary_role = "validator" if result.get("validator") == "validator-router" else "critic"
    arbitration, arb_calls = arbiter.arbitrate(
        state["original_query"], relevant_docs, state["answer"], result, primary_role
    )
    state["arbitration"] = arbitration
    state["model_calls"] = (state["model_calls"] + arb_calls)[-settings.max_trace_items:]
    state["confidence"] = confidence_module.calibrate(
        cited_docs=state["cited_docs"],
        groundedness_score=state["groundedness_score"],
        arbitration=arbitration,
    ).as_dict()

    _log(
        state,
        "grade_answer",
        f"grounded={state['grounded']} relevant={state['relevant']} score={state['groundedness_score']:.2f} claim_coverage={state['claim_coverage']:.2f}",
    )
    if arbitration.get("ran") or arbitration.get("contradictions"):
        _log(
            state,
            "arbitrate",
            f"independent verifier score_spread={arbitration.get('score_spread', 0.0):.2f}, "
            f"{len(arbitration.get('contradictions', []))} contradiction(s) flagged",
        )
    return state


def route_after_document_grading(state: GraphState) -> str:
    relevant_count = sum(1 for doc in state["docs"] if doc.get("relevant"))
    if relevant_count:
        return "generate"
    if state["retrieval_retries"] < settings.max_retrieval_retries:
        return "transform_query"
    return "generate"


def route_after_answer_grading(state: GraphState) -> str:
    # generate_node only ever produces an empty `cited_docs` once
    # retrieval has already exhausted its retry budget (see
    # route_after_document_grading) and WriterAgent.generate() has already
    # returned its honest, instant NO_EVIDENCE_MESSAGE. There is no
    # context left to repair or retrieve against, so looping into
    # transform_query/repair_answer here would only spend extra provider
    # calls trying to "fix" an answer that was already correct -- and, for
    # a knowledge-base question with no real evidence, was previously the
    # single biggest source of avoidable LLM calls (and the resulting
    # rate-limit/circuit-breaker failures other, unrelated chat turns on
    # the same provider would then see as a spurious "server error").
    if "cited_docs" in state and not state["cited_docs"]:
        return "end"
    verified = state["grounded"] and state["relevant"] and state["groundedness_score"] >= settings.min_groundedness_score
    if verified or state["generation_retries"] >= settings.max_generation_retries:
        return "end"
    if not state["relevant"] and state["retrieval_retries"] < settings.max_retrieval_retries:
        return "transform_query"
    return "repair_answer"


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("transform_query", transform_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("repair_answer", repair_answer_node)
    graph.add_node("grade_answer", grade_answer_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges("grade_documents", route_after_document_grading, {"generate": "generate", "transform_query": "transform_query"})
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("generate", "grade_answer")
    graph.add_conditional_edges(
        "grade_answer",
        route_after_answer_grading,
        {"end": END, "generate": "generate", "repair_answer": "repair_answer", "transform_query": "transform_query"},
    )
    graph.add_edge("repair_answer", "grade_answer")
    return graph.compile()


_compiled = None
_compiled_lock = Lock()


def run_pipeline(
    query: str,
    valid_document_ids: "set[str] | None" = None,
    memory_context: str = "",
) -> GraphState:
    global _compiled
    if _compiled is None:
        # Guards the one-time lazy build only, not every invocation -- see
        # below for why per-invocation serialization was removed entirely.
        with _compiled_lock:
            if _compiled is None:
                _compiled = build_graph()

    # A cached answer is safe only when no earlier turns can change the
    # meaning of the current question. Follow-ups deliberately bypass it.
    cached = None if memory_context else lookup_cached_answer(query, valid_document_ids)
    if cached is not None:
        state = dict(cached)
        state["trace"] = state["trace"] + [{"node": "cache", "detail": "served from semantic answer cache"}]
        state["cache_hit"] = True
        return state

    initial_state: GraphState = {
        "query": contextualize_query(query, memory_context),
        "original_query": query,
        "docs": [],
        "cited_docs": [],
        "valid_document_ids": valid_document_ids,
        "answer": "",
        "retrieval_retries": 0,
        "generation_retries": 0,
        "grounded": False,
        "relevant": False,
        "groundedness_score": 0.0,
        "critic_reason": "",
        "claims": [],
        "claim_coverage": 0.0,
        "query_variants": [],
        "model_calls": [],
        "correction_count": 0,
        "trace": [],
        "cache_hit": False,
        "memory_context": memory_context,
        "arbitration": {},
        "confidence": {},
    }
    # This used to run under a single process-wide lock, serializing every
    # RAG query behind whichever one happened to be running -- regardless of
    # how many CPU cores were available or how much concurrency existed
    # within a single query (see agents/retriever.py and agents/grader.py).
    # The lock wasn't protecting the graph itself; LangGraph's compiled
    # graph takes the entire state as a plain argument and each node
    # function only reads/writes that argument, so concurrent `invoke()`
    # calls with independent state dicts don't share anything through the
    # graph. What they *did* share was the retriever/grader/writer
    # singletons' `self.last_*` attributes, which one request's read could
    # observe another concurrent request's write to. Making those agents
    # return their metadata (see RetrievalResult and the grader/writer
    # tuple returns) instead of storing it removed the last piece of shared
    # mutable state `invoke()` touches, so multiple users can now run
    # queries through this graph at the same time instead of queueing
    # behind each other.
    final_state = _compiled.invoke(initial_state)
    final_state["cache_hit"] = False
    if not memory_context:
        store_cached_answer(query, valid_document_ids, final_state)
    return final_state


def run_hybrid(
    query: str,
    valid_document_ids: "set[str] | None" = None,
    on_step: "Callable[[dict], None] | None" = None,
    memory_context: str = "",
) -> GraphState:
    """Chat mode "hybrid": retrieve and grade knowledge-base evidence the
    same way `run_pipeline` (mode "knowledge_base") does, but hand the
    graded docs to WriterAgent.generate_hybrid instead of WriterAgent.generate
    -- so the answer blends knowledge-base evidence with the model's own
    general knowledge instead of refusing the moment evidence is thin.

    Deliberately reuses the module-level `retrieve_node`/`grade_documents_node`/
    `transform_query_node` functions the compiled graph itself calls, rather
    than duplicating their logic, so retrieval/grading behave identically
    across every mode.

    No repair loop and no semantic-answer cache here, unlike run_pipeline:
    a hybrid answer is *allowed* to contain unsupported general-knowledge
    sentences by design, so grade_answer below is informational (feeds the
    trust badge / trace) rather than a gate that would otherwise force
    endless repair attempts against an answer that was never meant to be
    fully grounded. Caching an intentionally-partial-evidence answer under
    the same semantic cache as verified knowledge_base answers would also
    risk serving a hybrid (general-knowledge-blended) answer to a strict
    knowledge_base-mode query later, which must never happen.

    `on_step`, when given, is called with the newest `trace` entry as soon
    as each stage finishes (retrieve, grade_documents, an optional
    transform_query/retrieve/grade_documents retry loop, generate_hybrid,
    grade_answer). See api/websocket.py's `_run_hybrid_streaming`, which
    forwards each one to the client immediately instead of collecting the
    whole `trace` and sending it only after this function returns.
    Previously this function had no way to report progress mid-run, so
    hybrid mode -- which runs the exact same multi-step, multi-LLM-call
    retrieval/grading work knowledge_base mode does -- produced zero
    visible activity until it finished completely: the frontend's activity
    panel sat on its empty-trace "starting the evidence pipeline"
    placeholder for the entire run instead of updating step by step the
    way knowledge_base mode always has. `run_pipeline`/the compiled graph
    don't need this: `graph.stream()` already yields after every node,
    which `_run_graph_streaming` forwards directly.
    """
    state: GraphState = {
        "query": contextualize_query(query, memory_context),
        "original_query": query,
        "docs": [],
        "cited_docs": [],
        "valid_document_ids": valid_document_ids,
        "answer": "",
        "retrieval_retries": 0,
        "generation_retries": 0,
        "grounded": False,
        "relevant": False,
        "groundedness_score": 0.0,
        "critic_reason": "",
        "claims": [],
        "claim_coverage": 0.0,
        "query_variants": [],
        "model_calls": [],
        "correction_count": 0,
        "trace": [],
        "cache_hit": False,
        "memory_context": memory_context,
        "arbitration": {},
        "confidence": {},
    }

    # `_step()` reports progress after each node the same way `graph.stream()`
    # does for the compiled graph -- see this function's docstring for why
    # that matters here specifically (no-op when `on_step` is None, e.g. the
    # REST endpoint, which has no live channel to report progress over).
    def _step() -> None:
        if on_step is not None and state["trace"]:
            on_step(state["trace"][-1])

    state = retrieve_node(state)
    _step()
    state = grade_documents_node(state)
    _step()
    while (
        not any(doc.get("relevant") for doc in state["docs"])
        and state["retrieval_retries"] < settings.max_retrieval_retries
    ):
        state = transform_query_node(state)
        _step()
        state = retrieve_node(state)
        _step()
        state = grade_documents_node(state)
        _step()

    relevant_docs = [doc for doc in state["docs"] if doc.get("relevant")]
    state["cited_docs"] = relevant_docs
    answer, model_calls = writer.generate_hybrid(
        state["original_query"], relevant_docs, state.get("memory_context", "")
    )
    state["answer"] = answer
    state["generation_retries"] = 1
    state["model_calls"] = (state["model_calls"] + model_calls)[-settings.max_trace_items:]
    _log(
        state,
        "generate_hybrid",
        f"blended draft created from {len(relevant_docs)} knowledge-base passage(s) plus general knowledge",
    )
    _step()

    result, grade_model_calls = grader.grade_answer(state["original_query"], relevant_docs, state["answer"])
    state["grounded"] = bool(result.get("grounded"))
    state["relevant"] = bool(result.get("relevant"))
    state["groundedness_score"] = float(result.get("score", 0.0))
    state["critic_reason"] = (
        str(result.get("reason", ""))
        or "Hybrid mode: answer may combine knowledge-base evidence with general knowledge."
    )
    state["claims"] = result.get("claims", [])
    state["claim_coverage"] = float(result.get("claim_coverage", state["groundedness_score"]))
    state["model_calls"] = (state["model_calls"] + grade_model_calls)[-settings.max_trace_items:]

    primary_role = "validator" if result.get("validator") == "validator-router" else "critic"
    arbitration, arb_calls = arbiter.arbitrate(
        state["original_query"], relevant_docs, state["answer"], result, primary_role
    )
    state["arbitration"] = arbitration
    state["model_calls"] = (state["model_calls"] + arb_calls)[-settings.max_trace_items:]
    state["confidence"] = confidence_module.calibrate(
        cited_docs=relevant_docs,
        groundedness_score=state["groundedness_score"],
        arbitration=arbitration,
    ).as_dict()

    _log(
        state,
        "grade_answer",
        f"informational grading only, no repair loop in hybrid mode: grounded={state['grounded']} score={state['groundedness_score']:.2f}",
    )
    return state