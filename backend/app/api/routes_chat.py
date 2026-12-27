"""REST endpoints for chat with bounded inputs and explicit response quality."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session, selectinload

from app.core.timeutil import to_utc_iso
from app.db.session import get_db
from app.db.models import Conversation, Message, User
from app.agents.orchestrator import OrchestratorAgent
from app.config import settings
from app.api.auth import require_api_key, get_current_user_optional
from app.api.rate_limit import client_identifier, get_chat_rate_limiter

router = APIRouter(prefix="/api/chat", tags=["chat"])
orchestrator = OrchestratorAgent()


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=settings.max_query_chars)
    conversation_id: str | None = Field(default=None, max_length=80)
    # "knowledge_base" (default): the original self-correcting RAG graph,
    # answers only from retrieved/graded evidence. "general": a direct,
    # ungrounded API-style answer with no retrieval at all. "hybrid":
    # retrieves and grades knowledge-base evidence like "knowledge_base",
    # but lets the answer blend that evidence with the model's own general
    # knowledge instead of refusing when the knowledge base falls short.
    mode: Literal["general", "knowledge_base", "hybrid"] = "knowledge_base"


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    citations: list[dict]
    trace: list[dict]
    verified: bool
    groundedness_score: float
    relevant: bool
    critic_reason: str
    claims: list[dict] = Field(default_factory=list)
    claim_coverage: float = 0.0
    query_variants: list[str] = Field(default_factory=list)
    model_calls: list[dict] = Field(default_factory=list)
    correction_count: int = 0
    degraded: bool
    cache_hit: bool = False
    # Which chat mode actually answered this turn (see ChatRequest.mode) --
    # always one of "general", "knowledge_base", "hybrid".
    mode: str = "knowledge_base"
    # Which path answered this turn: "predictive_model" / "structured_sql"
    # (see agents/predict_agent.py / agents/structured_query.py) for a
    # tabular upload, "general" for mode "general", "hybrid_rag" for mode
    # "hybrid", or "text_rag" for the usual knowledge_base passage-retrieval
    # graph.
    route: str = "text_rag"
    structured_sql: str | None = None
    # Calibrated confidence breakdown (see evaluation/confidence.py) and
    # the independent-verifier/contradiction check that feeds it (see
    # agents/arbiter.py) -- None for routes/turns where nothing was computed.
    confidence: dict | None = None
    arbitration: dict | None = None


def _check_rate_limit(request: Request) -> None:
    key = client_identifier(request.headers, request.client.host if request.client else None)
    if not get_chat_rate_limiter().allow(key):
        raise HTTPException(status_code=429, detail="rate limit exceeded")


def _check_body_size(request: Request) -> None:
    """Reject obviously-oversized JSON bodies before FastAPI reads them.

    This is a defense-in-depth header check, not a hard guarantee: a client
    that sends a false (small) Content-Length while streaming more data isn't
    stopped by this alone. Pair it with a body-size limit at the reverse
    proxy / ASGI server in front of this app for a real ceiling.
    """
    content_length = request.headers.get("content-length")
    if content_length is None:
        return
    try:
        size = int(content_length)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid content-length header")
    if size > settings.max_chat_body_bytes:
        raise HTTPException(status_code=413, detail="request body too large")


@router.post(
    "",
    response_model=ChatResponse,
    dependencies=[Depends(require_api_key), Depends(_check_body_size)],
)
def chat(
    req: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    _check_rate_limit(request)
    try:
        return orchestrator.handle_query(
            req.query, req.conversation_id, db, user_id=user.id if user else None, mode=req.mode
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# The stored trace lists every pipeline step (retrieve, grade, generate, ...),
# not just corrections, so its length says nothing about how much
# self-correction a run needed. Only these steps are actual corrections: a
# query rewrite after weak retrieval, or a repaired draft / retried SQL after
# a failed check.
CORRECTION_NODES = frozenset({"transform_query", "repair_answer", "sql_repair", "predict_repair"})


def count_corrections(trace) -> int:
    return sum(
        1 for step in (trace or []) if isinstance(step, dict) and step.get("node") in CORRECTION_NODES
    )


@router.get("/conversations", dependencies=[Depends(require_api_key)])
def list_conversations(
    limit: int = Query(200, ge=1, le=500),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    """List runs for the audit-trail page, each with a lightweight summary
    derived from its already-stored messages: how much evidence backs it, what
    kind, how much self-correction it took, and whether it was answered by
    querying a table directly instead of retrieved passages. Scoped to the
    requesting account (or the shared/anonymous workspace) -- see
    app.api.auth.get_current_user_optional.

    Newest `limit` runs only (default 200). Messages are eager-loaded in ONE
    extra query, and only the columns the summary needs -- the previous version
    lazy-loaded every conversation's full message rows one query at a time
    (N+1) for the account's entire history on every call.

    `assistant_messages` and `sources` let the Insights page compute its totals
    from this one response instead of fetching every conversation's messages.
    """
    owner_id = user.id if user is not None else None
    convs = (
        db.query(Conversation)
        .options(
            selectinload(Conversation.messages).load_only(
                Message.conversation_id,
                Message.role,
                Message.citations,
                Message.correction_trace,
                Message.groundedness_score,
                Message.verified,
            )
        )
        .filter(Conversation.user_id == owner_id)
        .order_by(Conversation.pinned.desc(), Conversation.created_at.desc())
        .limit(limit)
        .all()
    )
    result = []
    for c in convs:
        assistant_msgs = [m for m in c.messages if m.role == "assistant"]
        citation_count = 0
        correction_steps = 0
        used_structured_query = False
        modality_counts: dict[str, int] = {}
        sources: set[str] = set()
        verified_count = 0
        unverified_count = 0
        scores: list[float] = []
        for m in assistant_msgs:
            if m.verified is True:
                verified_count += 1
            elif m.verified is False:
                unverified_count += 1
            if m.groundedness_score is not None:
                scores.append(m.groundedness_score)
            citations = m.citations or []
            citation_count += len(citations)
            correction_steps += count_corrections(m.correction_trace)
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                modality = citation.get("modality")
                if modality:
                    modality_counts[modality] = modality_counts.get(modality, 0) + 1
                if citation.get("sql"):
                    used_structured_query = True
                if citation.get("source"):
                    sources.add(str(citation["source"]))
        result.append(
            {
                "id": c.id,
                "title": c.title,
                "created_at": to_utc_iso(c.created_at),
                "message_count": len(c.messages),
                "assistant_messages": len(assistant_msgs),
                "citation_count": citation_count,
                "corrected": correction_steps > 0,
                "correction_steps": correction_steps,
                "used_structured_query": used_structured_query,
                "modalities": modality_counts,
                "sources": sorted(sources),
                "pinned": bool(c.pinned),
                # Per-run trust summary for the Runs page: how many assistant
                # answers passed / failed verification, and the mean score.
                "verified_count": verified_count,
                "unverified_count": unverified_count,
                "avg_groundedness": round(sum(scores) / len(scores), 3) if scores else None,
            }
        )
    return result


def _owned_conversation(db: Session, conversation_id: str, user: User | None) -> Conversation:
    """The conversation, only if it belongs to the requesting account (or the
    shared anonymous workspace). Ownership is folded into the same 404 as
    "doesn't exist" -- see the matching comment in routes_documents.py's
    delete_document -- so ids of other accounts' chats can't be probed."""
    owner_id = user.id if user is not None else None
    conversation = db.get(Conversation, conversation_id)
    if conversation is None or conversation.user_id != owner_id:
        raise HTTPException(status_code=404, detail="conversation not found")
    return conversation


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    pinned: bool | None = None

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        collapsed = " ".join(value.split())
        if not collapsed:
            raise ValueError("title cannot be empty")
        return collapsed


@router.patch("/conversations/{conversation_id}", dependencies=[Depends(require_api_key)])
def update_conversation(
    conversation_id: str,
    payload: ConversationUpdate,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    """Rename and/or pin a chat."""
    conversation = _owned_conversation(db, conversation_id, user)
    if payload.title is None and payload.pinned is None:
        raise HTTPException(status_code=400, detail="nothing to update")
    if payload.title is not None:
        conversation.title = payload.title
    if payload.pinned is not None:
        conversation.pinned = payload.pinned
    db.commit()
    return {"id": conversation.id, "title": conversation.title, "pinned": bool(conversation.pinned)}


@router.delete("/conversations/{conversation_id}", dependencies=[Depends(require_api_key)])
def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    """Permanently delete a chat and all of its messages (ORM cascade)."""
    conversation = _owned_conversation(db, conversation_id, user)
    db.delete(conversation)
    db.commit()
    return {"deleted": conversation_id}


@router.get("/conversations/{conversation_id}/messages", dependencies=[Depends(require_api_key)])
def get_messages(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    _owned_conversation(db, conversation_id, user)
    msgs = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    return [
        {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "citations": m.citations,
            "correction_trace": m.correction_trace,
            "claims": m.claims or [],
            # Persisted per turn (migration 0005) but never returned, so the trust
            # badge vanished from every reloaded conversation.
            "groundedness_score": m.groundedness_score,
            "verified": m.verified,
            # Persisted per turn (migration 0008) -- rows recorded before that
            # column existed fall back to "knowledge_base" (the only mode
            # that existed then) instead of leaving the frontend's mode
            # badge with nothing to key off of. See ChatContext.tsx's
            # hydrateConversation and ChatWindow.tsx's MODE_LABELS.
            "mode": m.mode or "knowledge_base",
            # Persisted per turn (migration 0010) -- rows recorded before
            # that column existed just come back None, same "no badge
            # detail" fallback as groundedness_score/verified above.
            "confidence": m.confidence,
            "confidence_breakdown": m.confidence_breakdown,
            "arbitration": m.arbitration,
            # Persisted per turn (migration 0011) -- rows recorded before
            # that column existed, and every non-predictive turn, come back
            # None the same way confidence/arbitration do above. See
            # types.ts's Message.predicted_outcome.
            "predicted_outcome": m.predicted_outcome,
            "created_at": to_utc_iso(m.created_at),
        }
        for m in msgs
    ]
