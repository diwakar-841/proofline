"""
Relational tables. Note: the actual chunk *vectors* live in Qdrant, and
structured (tabular) data lives in SQLite (see rag/vector_store.py and
rag/structured_store.py) -- these tables only track document/chat
metadata and the self-correction trace for each answer (so the
frontend's AgentActivityPanel can replay what the graph did).
"""
import uuid

from sqlalchemy import Boolean, Column, String, DateTime, ForeignKey, Text, Integer, JSON, Float, false
from sqlalchemy.orm import relationship

from app.core.timeutil import utcnow
from app.db.session import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=_uuid)
    # Owning account, or NULL for the shared/anonymous local workspace (no
    # ENVIRONMENT=production account system in use -- see
    # app/api/auth.get_current_user_optional). Once a request IS
    # authenticated, every document/query/list/delete for that request is
    # filtered on this column so one logged-in account can never see,
    # retrieve from, or delete another account's uploads (see
    # app/api/routes_documents.py). Nullable rather than required so a
    # single-user/Termux install that never enables accounts keeps working
    # exactly as before.
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)
    filename = Column(String, nullable=False)
    modality = Column(String, nullable=False)  # "text" | "image" | "pdf" | "structured"
    num_chunks = Column(Integer, default=0)
    content_hash = Column(String(64), nullable=False, default="", index=True)
    size_bytes = Column(Integer, default=0)
    created_at = Column(DateTime, default=utcnow)
    # Structured (tabular, e.g. CSV) uploads get a real SQLite table
    # instead of being chunked as prose -- see rag/structured_store.py and
    # agents/structured_query.py. table_name/row_count/schema_json are
    # only populated when is_structured is True; schema_json is a JSON-
    # encoded list of {"name", "dtype"} column descriptors.
    is_structured = Column(Boolean, nullable=False, default=False)
    table_name = Column(String, nullable=True)
    row_count = Column(Integer, nullable=True)
    schema_json = Column(Text, nullable=True)
    # Durable ingestion state. A row is written with status="processing"
    # *before* any chunking/embedding/table-creation happens (see
    # app/api/routes_documents.py's _ingest_document_with_session), so a
    # crash mid-upload leaves a row a reconciliation job can find instead of
    # leaving only orphaned Qdrant vectors / SQLite tables with nothing in
    # Postgres pointing at them. "completed" is the only status the rest of
    # the app (search, chat, list_documents) ever sees -- see
    # scripts/reconcile_ingestion.py for what happens to a row stuck in
    # "processing" past ingestion_reconcile_stuck_after_seconds, and to
    # vectors/tables with no matching row at all.
    status = Column(String, nullable=False, default="completed")
    error_message = Column(Text, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=False)
    # Uniqueness is enforced case-insensitively at the query layer (see
    # app/api/routes_auth.py) since SQLite/Postgres default collations
    # differ; the unique index still guards the exact-value case.
    username = Column(String, nullable=False, unique=True, index=True)
    email = Column(String, nullable=False, unique=True, index=True)
    # Null until the "set password" step completes -- a registered-but-
    # unverified or verified-but-no-password-yet user can't log in (see
    # routes_auth.py's login()), so this being null is itself meaningful
    # state, not just an unset column.
    password_hash = Column(String, nullable=True)
    email_verified_at = Column(DateTime, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)
    # Bumped on logout and on password reset to revoke every session token
    # already issued for this account. Session tokens are stateless HMAC-
    # signed values with no server-side session table (see
    # app/core/security.py's docstring) -- there's nothing to delete on
    # logout, so instead the token embeds the token_version it was issued
    # with, and app/api/auth.py's get_current_user/_resolve_optional_user
    # reject any token whose embedded version no longer matches this
    # column. This revokes *every* session for the account at once (there's
    # no per-device session table to target one session individually).
    token_version = Column(Integer, nullable=False, default=0)


class AuthChallenge(Base):
    """A one-time email-verification or password-reset challenge.

    Covers both delivery methods from a single row: the email sent to the
    user includes both a 6-digit OTP and a clickable link, and either one
    consumes the same challenge (see routes_auth.py's verify_otp and
    verify_email_link). Only hashes of the OTP/token are stored, never the
    raw values -- the raw values only ever exist in the outbound email and
    the brief in-memory request that issued them.
    """
    __tablename__ = "auth_challenges"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    purpose = Column(String, nullable=False)  # "email_verify" | "password_reset"
    otp_hash = Column(String, nullable=True)
    token_hash = Column(String, nullable=True, index=True)
    attempts = Column(Integer, nullable=False, default=0)
    expires_at = Column(DateTime, nullable=False)
    consumed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=utcnow)


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String, primary_key=True, default=_uuid)
    # Same tenant-isolation column and NULL-means-shared-anonymous-workspace
    # convention as Document.user_id above -- see
    # app/agents/orchestrator.py's get_or_create_conversation and
    # app/api/routes_chat.py, which both filter/verify on this column so a
    # logged-in user can list, resume, or read only their own conversations.
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)
    title = Column(String, default="New conversation")
    created_at = Column(DateTime, default=utcnow)
    # Pinned chats are listed first (see routes_chat.list_conversations and
    # migration 0007). `false()` renders as the right literal per dialect.
    pinned = Column(Boolean, nullable=False, default=False, server_default=false())

    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"

    id = Column(String, primary_key=True, default=_uuid)
    # Indexed: every history/message read filters on this column (migration 0006).
    conversation_id = Column(String, ForeignKey("conversations.id"), index=True)
    role = Column(String, nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    citations = Column(JSON, default=list)       # list of source chunk metadata
    correction_trace = Column(JSON, default=list)  # self-correction steps taken
    # Per-claim verification detail (see agents/grader.py's grade_answer:
    # [{claim, supported, citation_indices}]) -- previously computed for
    # every turn but never persisted, so a page reload lost it even though
    # the websocket "final" event carried it live. Nullable/defaulted to []
    # so existing rows (recorded before this column existed) just render as
    # "no claim-level detail available" instead of erroring.
    claims = Column(JSON, default=list)
    # The trust signal shown as a badge on every assistant turn (see
    # ChatWindow.tsx's TrustBadge): GraderAgent's groundedness score and
    # the derived pass/fail against settings.min_groundedness_score (see
    # OrchestratorAgent.record_assistant_message). Like `claims` above,
    # this was always computed and sent live over the websocket "final"
    # event, but never written to the row, so a reloaded conversation
    # silently lost the very signal the self-correction pipeline exists
    # to produce. Nullable so existing rows (recorded before this column
    # existed) and user-role messages just render with no badge instead
    # of a fabricated 0%/unverified one.
    groundedness_score = Column(Float, nullable=True)
    verified = Column(Boolean, nullable=True)
    # Which chat mode answered this turn ("knowledge_base" / "general" /
    # "hybrid" -- see agents/orchestrator.py's CHAT_MODES). Like `claims`
    # and `groundedness_score` above, this was always computed and sent
    # live over the websocket/REST "final" payload, but never written to
    # the row -- so the mode badge in ChatWindow.tsx rendered correctly
    # for a turn that just streamed in, then silently vanished the moment
    # that same turn was reloaded from history (its `mode` came back
    # undefined). Nullable so rows recorded before this column existed
    # just fall back to "knowledge_base" (see routes_chat.py's
    # get_messages) instead of erroring.
    mode = Column(String, nullable=True)
    # Calibrated confidence (see evaluation/confidence.py) and the
    # independent-verifier/contradiction check that feeds it (see
    # agents/arbiter.py) -- like `claims`/`groundedness_score` above, both
    # were always computed and sent live over the websocket/REST "final"
    # payload but, before this, never written to the row, so a reloaded
    # conversation lost them. `confidence` mirrors `groundedness_score`
    # (a quick-filter/sort scalar); `confidence_breakdown` mirrors `claims`
    # (the full per-component detail). Nullable/defaulted so rows recorded
    # before this column existed just render with no confidence detail.
    confidence = Column(Float, nullable=True)
    confidence_breakdown = Column(JSON, nullable=True)
    arbitration = Column(JSON, nullable=True)
    # The predictive-modeling path's structured verdict (see
    # agents/predict_agent.py's PredictAgent.run: target_column, predicted
    # value/probability, per-feature drivers, training-row count, model
    # metric, etc.) -- same "computed every turn but never persisted" gap
    # as claims/groundedness_score/mode/confidence above: it was always
    # built and sent live over the REST/websocket "final" payload, but
    # OrchestratorAgent.record_assistant_message never wrote it to the row,
    # so a reloaded conversation silently lost the structured breakdown for
    # every past prediction turn (the prose answer remained, but the
    # numbers behind the frontend's prediction card did not). Nullable so
    # rows recorded before this column existed, and every non-predictive
    # turn, just have nothing here instead of a fabricated value.
    predicted_outcome = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utcnow)

    conversation = relationship("Conversation", back_populates="messages")
