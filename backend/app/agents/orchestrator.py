"""
OrchestratorAgent: the single entry point the API/websocket layer calls.
Wraps the compiled LangGraph pipeline and shapes its output into the
plain dict the frontend expects (answer, citations, trace), and persists
the exchange to the relational DB.

As of the structured-data pass, this is also where a turn gets routed:
tabular uploads (CSVs, see rag/structured_store.py) get a table-shaped
answer via StructuredQueryAgent instead of the text-passage RAG graph,
because "what's the average of column X" can never be answered by
grounding a computed value in a handful of retrieved chunks. Both the
REST endpoint (via handle_query) and the websocket endpoint call the
same `structured_documents()` / `try_structured()` methods, so a
CSV-backed question gets identical treatment over either channel -- the
same "one behavior, two channels" property graph/pipeline.py's semantic
cache already relies on.
"""
import logging

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.agents.general import GeneralAgent
from app.agents.predict_agent import PredictAgent
from app.agents.structured_query import StructuredQueryAgent
from app.graph.pipeline import run_hybrid, run_pipeline
from app.db.models import Conversation, Document, Message
from app.config import settings
from app.memory import build_conversation_memory

# The three chat modes this project supports (see api/routes_chat.py's
# ChatRequest.mode and api/websocket.py's payload["mode"] for the two
# entry points): "knowledge_base" is the original self-correcting RAG
# graph and stays the default so existing callers are unaffected;
# "general" is a direct, ungrounded API-style answer; "hybrid" blends the
# two. Any unrecognized value falls back to "knowledge_base" rather than
# raising, so a stale/older client that never sends `mode` at all keeps
# getting exactly the behavior it always has.
CHAT_MODES = ("general", "knowledge_base", "hybrid")

logger = logging.getLogger(__name__)


class ConversationGone(ValueError):
    """The conversation a turn was writing to no longer exists by the time
    that write happened -- it was deleted (via DELETE
    /api/chat/conversations/{id}, see routes_chat.py) by some other
    request while this turn's own pipeline work (an LLM call, a retry
    loop, model fitting, ...) was still running. get_or_create_conversation
    already catches an id that's missing *before* a turn starts and raises
    plain ValueError; this is the same "conversation not found" case, just
    caught *after* the (potentially slow) pipeline work already ran,
    inside record_user_message/record_assistant_message's own commit --
    hence its own subclass rather than reusing that ValueError directly,
    so a caller that wants to tell the two apart (see api/websocket.py) can.
    Subclassing ValueError rather than a bare Exception means the REST
    endpoint's existing `except ValueError as exc: raise HTTPException(400,
    ...)` in routes_chat.py already handles this correctly with no
    changes there.

    No frontend action can fully close this race: it's inherent to
    allowing a conversation to be deleted from any tab/device/session
    while a *different* one still has a turn in flight for it (the
    ChatContext busy-guard in the frontend only stops the same tab from
    deleting its own currently-streaming conversation). The pipeline work
    that already ran (and, for a paid provider, was already billed) is
    simply lost -- there's nowhere left to put its answer -- so the goal
    here is just to fail cleanly and say so plainly, instead of an
    unhandled IntegrityError.
    """


def normalize_mode(mode: str | None) -> str:
    return mode if mode in CHAT_MODES else "knowledge_base"


def route_of(state: dict, mode: str = "knowledge_base") -> str:
    """Which path produced `state`: "general", "predictive_model",
    "structured_sql", "hybrid_rag" or "text_rag".

    Shared by the REST endpoint and the websocket. They used to derive this
    independently and disagreed: a *degraded* prediction (no `predicted_outcome`
    key) was labelled "text_rag" over REST but "predictive_model" over the
    socket, and a degraded SQL answer the other way round. The first trace node
    identifies the path even when the answer itself failed.
    """
    if mode == "general":
        return "general"
    trace = state.get("trace") or []
    first_node = trace[0].get("node") if trace and isinstance(trace[0], dict) else None
    if "predicted_outcome" in state or first_node == "predict_route":
        return "predictive_model"
    if state.get("structured_sql") or first_node == "structured_route":
        return "structured_sql"
    return "hybrid_rag" if mode == "hybrid" else "text_rag"


class OrchestratorAgent:
    def __init__(self) -> None:
        self.structured_query = StructuredQueryAgent()
        self.predict_query = PredictAgent()
        self.general_query = GeneralAgent()

    def get_or_create_conversation(
        self, conversation_id: str | None, query: str, db: Session, user_id: str | None = None
    ) -> str:
        """Resolve the conversation a turn belongs to, creating a new row the
        first time a client sends a turn with no conversation_id. Shared by
        the REST endpoint and the websocket endpoint so both persist chats
        the same way.

        `user_id` is the requesting account's id, or None for the shared/
        anonymous local workspace (see app/db/models.py's
        Conversation.user_id and app/api/auth.get_current_user_optional).
        A caller resuming an existing conversation_id must own that
        conversation (or both be anonymous) -- an id that exists but
        belongs to someone else raises the same "not found" error as an id
        that doesn't exist at all, so ownership is never leaked."""
        if conversation_id is None:
            conversation = Conversation(title=query[:60], user_id=user_id)
            db.add(conversation)
            db.commit()
            db.refresh(conversation)
            return conversation.id
        conversation = db.get(Conversation, conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise ValueError("conversation not found")
        return conversation_id

    def record_user_message(self, conversation_id: str, query: str, db: Session) -> None:
        db.add(Message(conversation_id=conversation_id, role="user", content=query))
        try:
            db.commit()
        except IntegrityError:
            # Narrow window (get_or_create_conversation just confirmed this
            # conversation exists moments ago, in the same db session) but
            # not impossible -- see ConversationGone's docstring.
            db.rollback()
            raise ConversationGone(
                "This conversation was deleted before your message could be saved."
            ) from None

    def structured_documents(self, db: Session, user_id: str | None = None) -> list[dict]:
        """Currently indexed tabular uploads owned by `user_id` (or the
        shared/anonymous workspace when None), shaped for
        StructuredQueryAgent."""
        rows = (
            db.query(Document)
            .filter(Document.is_structured.is_(True), Document.user_id == user_id)
            .all()
        )
        return [{"id": row.id, "filename": row.filename, "table_name": row.table_name} for row in rows]

    def try_structured(
        self, query: str, structured_docs: list[dict], memory_context: str = ""
    ) -> dict | None:
        """Return a GraphState-shaped dict if `query` was answered via the
        structured (SQL) path, or None if it should fall through to the
        text-RAG graph. Any failure here (router hiccup, provider outage)
        also returns None rather than raising -- see StructuredQueryAgent's
        own docstring for why that's the right default."""
        if not structured_docs:
            return None
        try:
            use_sql, router_calls = self.structured_query.applicable(
                query, structured_docs, memory_context
            )
        except Exception:
            return None
        if not use_sql:
            return None
        final_state = self.structured_query.run(query, structured_docs, memory_context)
        final_state["model_calls"] = router_calls + final_state["model_calls"]
        return final_state

    def try_predict(
        self, query: str, structured_docs: list[dict], memory_context: str = ""
    ) -> dict | None:
        """Return a GraphState-shaped dict if `query` was answered via the
        predictive-modeling path (agents/predict_agent.py), or None if it
        should fall through to the SQL path and then text-RAG. Checked
        before try_structured: a question naming specific input values for
        a new case ("will a customer with X churn") is a narrower, more
        specific shape than a general aggregate question, so it's worth
        the one extra cheap router call to check first rather than let the
        SQL router either mishandle it or (correctly) decline it and lose
        the question to text-RAG, which has no way to fit a model at all.
        Same fail-closed default as try_structured: any failure here falls
        through rather than raising."""
        if not structured_docs:
            return None
        try:
            use_predict, router_calls = self.predict_query.applicable(
                query, structured_docs, memory_context
            )
        except Exception:
            return None
        if not use_predict:
            return None
        final_state = self.predict_query.run(query, structured_docs, memory_context)
        final_state["model_calls"] = router_calls + final_state["model_calls"]
        return final_state

    def citations_from_state(self, final_state: dict) -> list[dict]:
        # The structured path already returns fully-formed citations (file
        # name + the exact SQL executed) -- use those as-is instead of
        # recomputing from a "docs" list it never populates.
        if "citations" in final_state:
            return final_state["citations"]
        # Read the exact doc list the writer was given (see pipeline.py's
        # generate_node/repair_answer_node) rather than recomputing a
        # "relevant" filter here -- a second, independent filter over
        # final_state["docs"] can disagree with what the answer text was
        # actually generated from and produce citations that don't match
        # the numbered references ([1], [2], ...) in the answer.
        used_docs = final_state.get("cited_docs") or final_state["docs"]
        return [
            {
                "index": i + 1,
                "source": d.get("source"),
                "modality": d.get("modality"),
                "page": d.get("page"),
                "score": d.get("rerank_score", d.get("score")),
                # Stable provenance (see evidence/registry.py's
                # stamp_vector_payload) -- lets a citation be resolved back
                # to durable evidence, not just "the 2nd doc this turn".
                "evidence_id": d.get("evidence_id"),
                "version": d.get("version"),
            }
            for i, d in enumerate(used_docs)
        ]

    def record_assistant_message(
        self, conversation_id: str, final_state: dict, db: Session, mode: str = "knowledge_base"
    ) -> list[dict]:
        citations = self.citations_from_state(final_state)
        # Same pass/fail expression the REST and websocket handlers send
        # live in the "final" payload (see handle_query below and
        # api/websocket.py) -- persisted here too so the trust badge
        # still has something to render after a page reload, not only
        # for the turn that just streamed in.
        verified = (
            final_state["grounded"]
            and final_state["relevant"]
            and final_state["groundedness_score"] >= settings.min_groundedness_score
        )
        confidence_breakdown = final_state.get("confidence") or {}
        message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=final_state["answer"],
            citations=citations,
            correction_trace=final_state["trace"],
            claims=final_state.get("claims", []),
            groundedness_score=final_state["groundedness_score"],
            verified=verified,
            mode=mode,
            # Calibrated confidence (evaluation/confidence.py) and the
            # independent-verifier/contradiction check that fed it (see
            # agents/arbiter.py) -- persisted the same way groundedness_score
            # and claims already are, so a reloaded conversation doesn't lose
            # them (see migrations/versions/0010_evidence_plane.py).
            confidence=confidence_breakdown.get("overall"),
            confidence_breakdown=confidence_breakdown or None,
            arbitration=final_state.get("arbitration"),
            # Structured predictive-modeling verdict (see
            # agents/predict_agent.py) -- persisted the same way
            # claims/confidence/arbitration already are, so a reloaded
            # conversation doesn't lose it (see migrations/versions/
            # 0011_message_predicted_outcome.py). None for every route
            # other than the predictive-modeling path.
            predicted_outcome=final_state.get("predicted_outcome"),
        )
        db.add(message)
        try:
            db.commit()
        except IntegrityError:
            # The conversation existed when this turn started (see
            # get_or_create_conversation/record_user_message above) but was
            # deleted by some other request while the pipeline work above
            # -- an LLM call, possibly several retries against a failing
            # provider, a self-correction loop, model fitting -- was still
            # running. That work (and its answer) is simply lost; there's
            # no conversation left to attach it to. Logged at info, not as
            # an exception/error: this is an expected outcome of allowing
            # concurrent deletes, not a bug to alarm on, and the caller
            # (api/routes_chat.py, api/websocket.py) reports it to the
            # client plainly instead of the generic "pipeline could not
            # complete this query" every other failure here gets.
            db.rollback()
            logger.info("assistant message dropped: conversation %s no longer exists", conversation_id)
            raise ConversationGone(
                "This conversation was deleted before the answer could be saved."
            ) from None
        return citations

    def handle_query(
        self,
        query: str,
        conversation_id: str | None,
        db: Session,
        user_id: str | None = None,
        mode: str = "knowledge_base",
    ) -> dict:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        if len(query) > settings.max_query_chars:
            raise ValueError(f"query exceeds {settings.max_query_chars} characters")
        mode = normalize_mode(mode)

        conversation_id = self.get_or_create_conversation(conversation_id, query, db, user_id=user_id)
        memory_context = build_conversation_memory(conversation_id, db)
        self.record_user_message(conversation_id, query, db)

        if mode == "general":
            # Deliberately skips the documents table / structured-data /
            # predictive-model routing entirely -- "general" means the user
            # explicitly wants an ordinary, ungrounded API-style answer, not
            # one that happens to fall back to it.
            final_state = self.general_query.run(query, memory_context)
        else:
            # The relational documents table is the single source of truth for
            # what's currently in the Knowledge Base (that's what the KB page
            # and the delete endpoint operate on). Passing the live set of ids
            # down into retrieval guarantees a deleted document's chunks can
            # never be surfaced in an answer even if they were somehow left
            # behind in the vector index (a prior bug, a crashed delete, a
            # restored backup, etc.) -- retrieval is correct by construction,
            # not just by hoping every deletion path stays in sync. Filtering
            # by user_id here as well is what keeps retrieval itself
            # tenant-isolated: a logged-in user's query can only ever surface
            # chunks from documents that same user (or, if anonymous, the
            # shared workspace) uploaded -- see app/agents/retriever.py, which
            # threads this same set all the way to the vector store's search.
            valid_document_ids = {
                row.id for row in db.query(Document.id).filter(Document.user_id == user_id).all()
            }

            structured_docs = self.structured_documents(db, user_id=user_id)
            final_state = self.try_predict(query, structured_docs, memory_context)
            if final_state is None:
                final_state = self.try_structured(query, structured_docs, memory_context)
            if final_state is None:
                final_state = (
                    run_pipeline(
                        query,
                        valid_document_ids=valid_document_ids,
                        memory_context=memory_context,
                    )
                    if mode == "knowledge_base"
                    else run_hybrid(
                        query,
                        valid_document_ids=valid_document_ids,
                        memory_context=memory_context,
                    )
                )

        citations = self.record_assistant_message(conversation_id, final_state, db, mode=mode)

        return {
            "conversation_id": conversation_id,
            "answer": final_state["answer"],
            "citations": citations,
            "trace": final_state["trace"],
            "verified": final_state["grounded"] and final_state["relevant"] and final_state["groundedness_score"] >= settings.min_groundedness_score,
            "groundedness_score": final_state["groundedness_score"],
            "relevant": final_state["relevant"],
            "critic_reason": final_state["critic_reason"],
            "claims": final_state.get("claims", []),
            "claim_coverage": final_state.get("claim_coverage", final_state["groundedness_score"]),
            "query_variants": final_state.get("query_variants", []),
            "model_calls": final_state.get("model_calls", []),
            "correction_count": final_state.get("correction_count", 0),
            "degraded": any(item.get("provider") == "local" for item in final_state.get("model_calls", [])),
            "cache_hit": final_state.get("cache_hit", False),
            "mode": mode,
            "route": route_of(final_state, mode),
            "structured_sql": final_state.get("structured_sql"),
            "predicted_outcome": final_state.get("predicted_outcome"),
            "confidence": final_state.get("confidence"),
            "arbitration": final_state.get("arbitration"),
        }
