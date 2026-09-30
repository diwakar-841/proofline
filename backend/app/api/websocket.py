"""
WebSocket endpoint that streams each graph node's activity live, so the
frontend's AgentActivityPanel can show "retrieving -> grading -> 2/8
relevant -> rewriting query -> retrieving again -> generating -> grading
answer -> done" as it happens, instead of waiting for the final answer.

A prediction question over a tabular upload ("will a customer with these
attributes churn") is resolved with orchestrator.try_predict() and an
aggregate/filter question with orchestrator.try_structured(), both before
any of that: neither is a multi-step graph, so they're reported as a few
"predict_*" steps / a single "structured_route" step rather than streamed
node-by-node. This mirrors the REST endpoint's OrchestratorAgent.handle_query
exactly -- predict first, then SQL, then text-RAG -- so a CSV-backed question
gets the same treatment over either channel.

(This module used to call only try_structured(). The chat UI talks to this
websocket, not the REST endpoint, so every prediction question skipped the
predictive-modeling path entirely and fell through to text-RAG, which can't
fit a model and, when the LLM provider hiccuped, answered with "the AI
provider is temporarily unavailable".)

Every turn is also persisted to the same Conversation/Message tables the
REST endpoint uses (via OrchestratorAgent), so a chat survives navigating
away, refreshing, or reopening the app -- it's just read back through
GET /api/chat/conversations and GET /api/chat/conversations/{id}/messages.
"""
import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from app.graph.pipeline import build_graph, lookup_cached_answer, run_hybrid, store_cached_answer
from app.config import settings
from app.api.auth import _WS_AUTH_SUBPROTOCOL, websocket_authorized, websocket_user
from app.api.rate_limit import client_identifier, get_chat_rate_limiter
from app.db.session import SessionLocal
from app.db.models import Document
from app.agents.orchestrator import ConversationGone, OrchestratorAgent, normalize_mode, route_of
from app.agents.llm import reset_token_sink, set_token_sink
from app.memory import build_conversation_memory, contextualize_query

logger = logging.getLogger(__name__)

router = APIRouter()
_graph = None
orchestrator = OrchestratorAgent()


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def _oversized(raw: str) -> bool:
    """Mirrors routes_chat.py's _check_body_size for the REST endpoint.

    The REST route rejects an oversized JSON body via a Content-Length
    check before FastAPI even parses it (dependencies=[..., _check_body_size]).
    A websocket message carries no Content-Length header, so the only way
    to apply the same ceiling here is after receive_text() returns the full
    text -- this doesn't stop the bytes from hitting the socket buffer, but
    it does stop them from being json.loads()'d, logged, or handed to the
    pipeline, and it gives the same settings.max_chat_body_bytes ceiling on
    both channels instead of leaving the websocket unbounded. (Also set
    uvicorn's --ws-max-size so oversized frames are refused at the socket.)
    """
    return len(raw.encode("utf-8")) > settings.max_chat_body_bytes


def _try_tabular(
    query: str, structured_docs: list[dict], memory_context: str = ""
) -> dict | None:
    """Same order as OrchestratorAgent.handle_query: predictive model first
    (a new, hypothetical case), then SQL (a statistic over existing rows).
    Returns None to fall through to the text-RAG graph.

    Blocking (LLM calls, model fitting), so the caller runs it on a worker
    thread with asyncio.to_thread instead of stalling the event loop -- and
    with it every other connected client -- the way a plain synchronous call
    here would.
    """
    final_state = orchestrator.try_predict(query, structured_docs, memory_context)
    if final_state is None:
        final_state = orchestrator.try_structured(query, structured_docs, memory_context)
    return final_state


def _route_of(state: dict) -> str:
    """Route label for a non-general turn. Kept as a thin alias so existing
    imports/tests keep working; the logic lives in orchestrator.route_of, which
    the REST endpoint uses too."""
    return route_of(state)


class _ThreadSafeEventQueue:
    """Hands events from the worker thread running the (blocking) pipeline to
    the async handler that forwards them to the client.

    Exposes `put()` like `queue.Queue`, so the worker functions below are
    unchanged, but the consumer awaits an `asyncio.Queue` natively. The
    previous design consumed a `queue.Queue` with
    `await asyncio.to_thread(queue.get)`, which parked a *second* thread of the
    event loop's small default executor (min(32, cpu+4) threads) for the whole
    turn. Two threads per in-flight turn meant a 4-core host stalled after ~4
    concurrent chats -- new turns, uploads and every other `to_thread` call all
    queued behind threads that were only waiting.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._queue: "asyncio.Queue[tuple]" = asyncio.Queue()

    def put(self, item: tuple) -> None:
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)
        except RuntimeError:
            # The loop is already closed (server shutting down) -- nobody is left
            # to receive the event.
            pass

    async def get(self) -> tuple:
        return await self._queue.get()


def _run_graph_streaming(graph, initial_state: dict, event_queue: "_ThreadSafeEventQueue") -> None:
    """Runs the (blocking, synchronous) graph invocation on a worker thread
    (see the `asyncio.to_thread` call site below) and pushes every node's
    step event onto `event_queue` as it completes, plus every writer token
    the graph's generate/repair_answer nodes emit through the token sink
    set just before this is scheduled -- both land on the same queue so the
    async consumer can interleave and forward them to the client in the
    order they actually happened, instead of only being able to report
    progress once an entire node (which can itself take several seconds of
    model-generation time) has finished.

    Runs entirely off the event loop, so a turn never blocks other clients.
    """
    final_state = None
    try:
        for step in graph.stream(initial_state):
            for node_name, node_state in step.items():
                final_state = node_state
                last_event = node_state["trace"][-1] if node_state["trace"] else {}
                event_queue.put(("step", node_name, last_event.get("detail", "")))
    finally:
        event_queue.put(("done", final_state, None))


def _run_general_streaming(
    query: str, memory_context: str, event_queue: "_ThreadSafeEventQueue"
) -> None:
    """Mode "general" twin of `_run_graph_streaming` above: runs
    GeneralAgent.run() (blocking: one LLM call) on a worker thread and
    pushes a "done" sentinel with the result, or None on an unexpected
    exception, so the async consumer's loop always terminates instead of
    hanging forever."""
    result = None
    try:
        result = orchestrator.general_query.run(query, memory_context)
    finally:
        event_queue.put(("done", result, None))


def _run_hybrid_streaming(
    query: str,
    valid_document_ids: "set[str] | None",
    memory_context: str,
    event_queue: "_ThreadSafeEventQueue",
) -> None:
    """Mode "hybrid" twin of `_run_graph_streaming` above: runs run_hybrid()
    (retrieve -> grade -> optional retry loop -> generate_hybrid -> grade_answer)
    on a worker thread, forwarding each stage's trace entry to the event queue
    as soon as it happens via run_hybrid's `on_step` callback.

    Previously this mode called `run_hybrid()` directly with no callback and
    only sent its "step" events to the client after the entire run finished,
    so the frontend's activity panel showed nothing but its empty-trace
    "starting the evidence pipeline" placeholder for the full duration of a
    hybrid turn -- which runs the same multi-step, multi-LLM-call retrieval
    and grading work knowledge_base mode does, so that could easily be
    15-30+ seconds of apparent silence before the answer (and every step
    that led to it) appeared all at once. See run_hybrid's docstring in
    graph/pipeline.py for the full explanation."""
    final_state = None
    try:
        def _on_step(step: dict) -> None:
            event_queue.put(("step", step["node"], step.get("detail", "")))

        final_state = run_hybrid(
            query,
            valid_document_ids,
            on_step=_on_step,
            memory_context=memory_context,
        )
    finally:
        event_queue.put(("done", final_state, None))


def _observe_worker(task: "asyncio.Task") -> None:
    """Retrieve the worker's outcome even when the handler stopped awaiting it
    (client disconnected mid-turn), so asyncio doesn't log 'Task exception was
    never retrieved'."""
    if not task.cancelled() and task.exception() is not None:
        logger.debug("chat worker ended with %r after the client left", task.exception())


async def _drain_events(websocket: WebSocket, event_queue: "_ThreadSafeEventQueue") -> dict | None:
    """Forward step/token events to the client until the worker signals "done";
    returns the worker's final state (None if it produced nothing)."""
    while True:
        kind, first, second = await event_queue.get()
        if kind == "step":
            await websocket.send_json({"type": "step", "node": first, "detail": second})
        elif kind == "token":
            # `phase` ("draft" vs "repair") lets the frontend tell a live
            # self-correction rewrite apart from the first draft -- see
            # agents/writer.py's _call_writer.
            await websocket.send_json({"type": "token", "text": first, "phase": second})
        elif kind == "done":
            return first


async def _run_streamed(websocket: WebSocket, worker_fn, *worker_args) -> dict | None:
    """Run `worker_fn(*worker_args, event_queue)` on a worker thread with a live
    token sink, streaming its events to `websocket`. Returns its final state."""
    event_queue = _ThreadSafeEventQueue(asyncio.get_running_loop())

    def _token_sink(chunk: str, phase: str) -> None:
        event_queue.put(("token", chunk, phase))

    sink_token = set_token_sink(_token_sink)
    try:
        worker = asyncio.create_task(asyncio.to_thread(worker_fn, *worker_args, event_queue))
        worker.add_done_callback(_observe_worker)
        final_state = await _drain_events(websocket, event_queue)
        await worker  # re-raises anything the pipeline raised
        return final_state
    finally:
        reset_token_sink(sink_token)


@router.websocket("/ws/chat")
async def chat_ws(websocket: WebSocket):
    if not websocket_authorized(websocket):
        await websocket.close(code=1008, reason="authentication required")
        return
    # Select only the fixed protocol marker. Credential-bearing subprotocols
    # are read from the request by app.api.auth but are never echoed back in
    # the handshake response.
    scope = getattr(websocket, "scope", {})
    offered_protocols = scope.get("subprotocols", []) if isinstance(scope, dict) else []
    if _WS_AUTH_SUBPROTOCOL in offered_protocols:
        await websocket.accept(subprotocol=_WS_AUTH_SUBPROTOCOL)
    else:
        # Keep compatibility with lightweight ASGI test doubles and older
        # clients that do not offer the new marker.
        await websocket.accept()
    graph = _get_graph()
    # The REST endpoint and this socket share one rate limiter keyed by client
    # IP, so a client can't dodge the REST throttle just by switching
    # transports -- every query, over either channel, draws from the same
    # per-minute budget.
    client_key = client_identifier(websocket.headers, websocket.client.host if websocket.client else None)
    limiter = get_chat_rate_limiter()
    try:
        while True:
            try:
                raw = await websocket.receive_text()
            except KeyError:
                # A binary frame: Starlette has no "text" key to read.
                await websocket.send_json({"type": "error", "message": "only text messages are supported"})
                continue

            if _oversized(raw):
                await websocket.send_json({"type": "error", "message": "message too large"})
                continue

            if not limiter.allow(client_key):
                await websocket.send_json({"type": "error", "message": "rate limit exceeded"})
                continue

            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "payload must be valid JSON"})
                continue
            if not isinstance(payload, dict):
                await websocket.send_json({"type": "error", "message": "payload must be an object"})
                continue
            query = str(payload.get("query", "")).strip()
            if not query or len(query) > settings.max_query_chars:
                await websocket.send_json({"type": "error", "message": "query is empty or too long"})
                continue

            # "knowledge_base" (unchanged self-correcting RAG graph) is the
            # default so an older client that never sends `mode` at all --
            # or sends a garbled value -- keeps getting exactly the
            # behavior it always has. See agents/orchestrator.py's
            # CHAT_MODES / normalize_mode for the full mode contract, and
            # ChatRequest.mode in routes_chat.py for the REST-side twin.
            mode = normalize_mode(payload.get("mode") if isinstance(payload.get("mode"), str) else None)

            raw_conversation_id = payload.get("conversation_id")
            conversation_id = str(raw_conversation_id)[:80] if raw_conversation_id else None

            # Each turn gets its own short-lived DB session, mirroring the
            # REST endpoint's per-request session rather than holding one
            # open for the lifetime of the socket.
            db = SessionLocal()
            try:
                # Resolves the same optional X-User-Token/query-param that
                # get_current_user_optional reads for the REST endpoint --
                # see auth.websocket_user. None for an anonymous/no-accounts
                # connection (the shared local workspace this project has
                # always had); the connecting account's id once accounts
                # are in use. A present-but-invalid token raises 401 here
                # too, same as the REST path.
                try:
                    owner = websocket_user(websocket, db)
                except HTTPException:
                    await websocket.send_json({"type": "error", "message": "not authenticated"})
                    continue
                owner_id = owner.id if owner is not None else None

                try:
                    conversation_id = orchestrator.get_or_create_conversation(
                        conversation_id, query, db, user_id=owner_id
                    )
                    memory_context = build_conversation_memory(conversation_id, db)
                    # ConversationGone (a ValueError subclass -- see
                    # agents/orchestrator.py) is the same "conversation not
                    # found" case get_or_create_conversation just raised
                    # plain ValueError for above, just caught a moment
                    # later: the conversation existed when this line
                    # started but was deleted by some other request in the
                    # instant before this commit. Handling both here, the
                    # same way, means a stale/deleted conversation_id is
                    # never a surprise to the client regardless of exactly
                    # which line noticed it was gone.
                    orchestrator.record_user_message(conversation_id, query, db)
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    continue
                # Tell the client which conversation this turn (and any
                # newly-created conversation id) belongs to right away, so a
                # page reload mid-answer still resumes the right thread.
                await websocket.send_json({"type": "meta", "conversation_id": conversation_id})

                try:
                    if mode == "general":
                        # "general" bypasses the documents table / structured
                        # / predictive routing and the knowledge-base cache
                        # entirely -- the user explicitly asked for a direct,
                        # ungrounded answer, not one that happens to fall
                        # back to it. See agents/general.py. Notably, this
                        # means it never needs `valid_document_ids` below, so
                        # that lookup is skipped for this mode entirely: it
                        # used to run unconditionally before this branch on
                        # every single turn regardless of mode, which meant
                        # every general-mode message paid for a Documents
                        # table scan its own code path never touches -- pure
                        # overhead that grows with the size of the knowledge
                        # base the user had already built up, and the kind
                        # of thing that reads as "general mode feels slower
                        # right after using knowledge_base/hybrid mode" even
                        # though it's really just wasted, mode-independent
                        # per-turn work.
                        await websocket.send_json({
                            "type": "step",
                            "node": "general",
                            "detail": "answering directly from general knowledge, without knowledge-base retrieval",
                        })
                        final_state = await _run_streamed(
                            websocket, _run_general_streaming, query, memory_context
                        )
                        if final_state is None:
                            await websocket.send_json({"type": "error", "message": "general mode produced no result"})
                            continue
                        citations = orchestrator.record_assistant_message(conversation_id, final_state, db, mode=mode)
                        await websocket.send_json({
                            "type": "final",
                            "conversation_id": conversation_id,
                            "answer": final_state["answer"],
                            "citations": citations,
                            "verified": False,
                            "groundedness_score": final_state["groundedness_score"],
                            "relevant": final_state["relevant"],
                            "critic_reason": final_state["critic_reason"],
                            "claims": final_state.get("claims", []),
                            "claim_coverage": final_state.get("claim_coverage", 0.0),
                            "query_variants": final_state.get("query_variants", []),
                            "model_calls": final_state.get("model_calls", []),
                            "correction_count": final_state.get("correction_count", 0),
                            "trace": final_state["trace"],
                            "cache_hit": False,
                            "mode": mode,
                            "route": "general",
                            "structured_sql": None,
                            "predicted_outcome": None,
                            "confidence": final_state.get("confidence"),
                            "arbitration": final_state.get("arbitration"),
                            "degraded": any(item.get("provider") == "local" for item in final_state.get("model_calls", [])),
                        })
                        continue

                    # Same guarantee as the REST path (see OrchestratorAgent.handle_query):
                    # resolve the currently active Knowledge Base sources from the DB and
                    # constrain retrieval to them, so a deleted document's chunks can never
                    # be surfaced over this channel either. Filtering by owner_id is what
                    # keeps this channel tenant-isolated the same way the REST path is.
                    # Only knowledge_base and hybrid ever use this, hence it living here
                    # rather than unconditionally above (see the "general" branch's comment).
                    valid_document_ids = {
                        row.id for row in db.query(Document.id).filter(Document.user_id == owner_id).all()
                    }

                    # Structured (tabular) questions are resolved before the
                    # graph is even touched -- see this module's docstring
                    # and OrchestratorAgent.try_structured. A router hiccup
                    # or provider outage falls through to the text-RAG graph
                    # below, same as the REST endpoint. Applies to both
                    # "knowledge_base" and "hybrid": either way a computed
                    # aggregate/predictive question is better answered by
                    # querying the table directly than by blending passages.
                    structured_docs = orchestrator.structured_documents(db, user_id=owner_id)
                    final_state = (
                        await asyncio.to_thread(
                            _try_tabular, query, structured_docs, memory_context
                        )
                        if structured_docs
                        else None
                    )

                    if final_state is not None:
                        if _route_of(final_state) == "predictive_model":
                            # Multi-step (route -> parse -> fit/explain ->
                            # generate), so surface every step in the
                            # activity panel, not just the first.
                            for item in final_state["trace"] or [{"node": "predict_route", "detail": "answered via predictive model"}]:
                                await websocket.send_json({"type": "step", "node": item["node"], "detail": item["detail"]})
                        else:
                            detail = final_state["trace"][0]["detail"] if final_state["trace"] else "answered via SQL"
                            await websocket.send_json({"type": "step", "node": "structured_route", "detail": detail})
                    elif mode == "hybrid":
                        # No semantic-answer cache for hybrid (see
                        # graph/pipeline.run_hybrid's docstring on why an
                        # intentionally-partial-evidence answer must never
                        # be cached under the same key a strict
                        # knowledge_base query could later hit). Streamed via
                        # _run_hybrid_streaming/_run_streamed, same as the
                        # graph below: runs on a worker thread (blocking LLM
                        # calls, vector search) so it doesn't stall the event
                        # loop for every other connected client, and forwards
                        # each stage's "step" event to the client as it
                        # happens rather than only after the whole run
                        # finishes -- see _run_hybrid_streaming's docstring.
                        final_state = await _run_streamed(
                            websocket,
                            _run_hybrid_streaming,
                            query,
                            valid_document_ids,
                            memory_context,
                        )
                        if final_state is None:
                            await websocket.send_json({"type": "error", "message": "hybrid mode produced no result"})
                            continue
                    else:
                        # Same semantic answer cache the REST endpoint uses (see
                        # graph/pipeline.py) -- a paraphrase of a question this
                        # process has already answered *and verified* over
                        # either channel can be served here without re-running
                        # the graph at all. We still emit one synthetic "step"
                        # event so the frontend's activity panel shows something
                        # rather than a silent instant jump to the final answer.
                        cached = (
                            None
                            if memory_context
                            else lookup_cached_answer(query, valid_document_ids)
                        )
                        if cached is not None:
                            final_state = dict(cached)
                            final_state["trace"] = final_state["trace"] + [
                                {"node": "cache", "detail": "served from semantic answer cache"}
                            ]
                            final_state["cache_hit"] = True
                            await websocket.send_json({
                                "type": "step",
                                "node": "cache",
                                "detail": "served from semantic answer cache",
                            })
                        else:
                            initial_state = {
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
                            final_state = await _run_streamed(websocket, _run_graph_streaming, graph, initial_state)
                            if final_state is None:
                                await websocket.send_json({"type": "error", "message": "pipeline produced no result"})
                                continue
                            final_state["cache_hit"] = False
                            if not memory_context:
                                store_cached_answer(query, valid_document_ids, final_state)

                    citations = orchestrator.record_assistant_message(conversation_id, final_state, db, mode=mode)

                    await websocket.send_json({
                        "type": "final",
                        "conversation_id": conversation_id,
                        "answer": final_state["answer"],
                        "citations": citations,
                        "verified": final_state["grounded"] and final_state["relevant"] and final_state["groundedness_score"] >= settings.min_groundedness_score,
                        "groundedness_score": final_state["groundedness_score"],
                        "relevant": final_state["relevant"],
                        "critic_reason": final_state["critic_reason"],
                        "claims": final_state.get("claims", []),
                        "claim_coverage": final_state.get("claim_coverage", final_state["groundedness_score"]),
                        "query_variants": final_state.get("query_variants", []),
                        "model_calls": final_state.get("model_calls", []),
                        "correction_count": final_state.get("correction_count", 0),
                        "trace": final_state["trace"],
                        "cache_hit": final_state.get("cache_hit", False),
                        "mode": mode,
                        "route": route_of(final_state, mode),
                        "structured_sql": final_state.get("structured_sql"),
                        "predicted_outcome": final_state.get("predicted_outcome"),
                        "confidence": final_state.get("confidence"),
                        "arbitration": final_state.get("arbitration"),
                        "degraded": any(item.get("provider") == "local" for item in final_state.get("model_calls", [])),
                    })
                except WebSocketDisconnect:
                    raise
                except ConversationGone as exc:
                    # The pipeline work above (an LLM call, possibly several
                    # retries, a self-correction loop, model fitting) ran to
                    # completion, but the conversation it was answering was
                    # deleted -- from some other tab, device, or session --
                    # while that work was in flight, so record_assistant_message
                    # couldn't save the result (see agents/orchestrator.py's
                    # ConversationGone). That's an honest, specific thing to
                    # tell the client -- "you can try again" would be
                    # misleading, since retrying with this same conversation_id
                    # will just hit the same "conversation not found" the
                    # get_or_create_conversation branch above already reports
                    # plainly. Logged at info in record_assistant_message
                    # itself, not here -- this is an expected race, not a
                    # server error worth an exception-level log entry.
                    await websocket.send_json({
                        "type": "error",
                        "code": "conversation_gone",
                        "message": str(exc),
                    })
                except Exception:
                    # A single failed turn (a rate-limited provider, a transient
                    # vector-store error, an unexpected node exception, etc.)
                    # must not take the whole connection down -- the client is
                    # kept connected and told plainly that it failed.
                    #
                    # The details are logged server-side with a short reference,
                    # NOT echoed to the client: this used to send str(exc), which
                    # can carry database errors, file paths or upstream URLs, and
                    # -- because nothing was logged -- was also the only place the
                    # failure was ever recorded.
                    error_ref = uuid.uuid4().hex[:8]
                    logger.exception("chat turn failed (ref %s)", error_ref)
                    await websocket.send_json({
                        "type": "error",
                        "message": f"The pipeline could not complete this query. You can try again. (ref {error_ref})",
                    })
            finally:
                db.close()
    except WebSocketDisconnect:
        pass
