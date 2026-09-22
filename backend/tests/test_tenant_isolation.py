"""Tests for the tenant-isolation fix: Document.user_id / Conversation.user_id
and the query-side scoping in app/agents/orchestrator.py and
app/api/auth.py's get_current_user_optional / websocket_user.

Before this fix, accounts existed (User/AuthChallenge, see
tests/test_auth.py) but nothing scoped Document or Conversation rows to
the account that created them -- any two logged-in users shared one
knowledge base and one chat history. These tests exercise the actual
SQLAlchemy models/queries (via a throwaway in-memory SQLite engine, not
Postgres) rather than re-deriving the same assertions against fakes, since
the whole point is to prove real query filters behave correctly.
"""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.session import Base
from app.db.models import Document, Conversation, User
from app.agents.orchestrator import OrchestratorAgent
from app.api.auth import get_current_user_optional, websocket_user
from app.core.security import create_session_token
from fastapi import HTTPException


@pytest.fixture
def db():
    # A fresh in-memory database per test -- schema is generic enough
    # (String/Boolean/Integer/JSON, no Postgres-specific types) to create
    # cleanly against SQLite, and each test gets total isolation from every
    # other test instead of sharing one process-lifetime engine.
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def two_users(db):
    alice = User(name="Alice", username="alice", email="alice@example.com")
    bob = User(name="Bob", username="bob", email="bob@example.com")
    db.add_all([alice, bob])
    db.commit()
    return alice, bob


# --- Document ownership ---


def test_document_query_scoped_by_owner_excludes_other_users(db, two_users):
    alice, bob = two_users
    db.add_all(
        [
            Document(filename="alice.txt", modality="text", user_id=alice.id),
            Document(filename="bob.txt", modality="text", user_id=bob.id),
            Document(filename="anon.txt", modality="text", user_id=None),
        ]
    )
    db.commit()

    alice_docs = db.query(Document).filter(Document.user_id == alice.id).all()
    assert [d.filename for d in alice_docs] == ["alice.txt"]

    anon_docs = db.query(Document).filter(Document.user_id == None).all()  # noqa: E711
    assert [d.filename for d in anon_docs] == ["anon.txt"]


# --- OrchestratorAgent.structured_documents ---


def test_structured_documents_scoped_by_owner(db, two_users):
    alice, bob = two_users
    db.add_all(
        [
            Document(filename="a.csv", modality="structured", is_structured=True, user_id=alice.id, table_name="t_a"),
            Document(filename="b.csv", modality="structured", is_structured=True, user_id=bob.id, table_name="t_b"),
        ]
    )
    db.commit()
    orchestrator = OrchestratorAgent()

    alice_rows = orchestrator.structured_documents(db, user_id=alice.id)
    assert [r["filename"] for r in alice_rows] == ["a.csv"]

    anon_rows = orchestrator.structured_documents(db, user_id=None)
    assert anon_rows == []


# --- OrchestratorAgent.get_or_create_conversation ---


def test_get_or_create_conversation_creates_with_owner(db, two_users):
    alice, _ = two_users
    orchestrator = OrchestratorAgent()
    conversation_id = orchestrator.get_or_create_conversation(None, "hello", db, user_id=alice.id)
    stored = db.get(Conversation, conversation_id)
    assert stored.user_id == alice.id


def test_get_or_create_conversation_rejects_cross_user_resume(db, two_users):
    alice, bob = two_users
    orchestrator = OrchestratorAgent()
    conversation_id = orchestrator.get_or_create_conversation(None, "hello", db, user_id=alice.id)

    with pytest.raises(ValueError):
        orchestrator.get_or_create_conversation(conversation_id, "hi again", db, user_id=bob.id)

    # Anonymous (no account) resuming a logged-in user's conversation is
    # rejected the same way -- not just other-account access.
    with pytest.raises(ValueError):
        orchestrator.get_or_create_conversation(conversation_id, "hi again", db, user_id=None)


def test_get_or_create_conversation_allows_same_user_resume(db, two_users):
    alice, _ = two_users
    orchestrator = OrchestratorAgent()
    conversation_id = orchestrator.get_or_create_conversation(None, "hello", db, user_id=alice.id)
    again = orchestrator.get_or_create_conversation(conversation_id, "follow up", db, user_id=alice.id)
    assert again == conversation_id


# --- app.api.auth.get_current_user_optional / websocket_user ---


class _FakeHeaders(dict):
    def get(self, key, default=""):
        return super().get(key.lower(), default)


class _FakeRequest:
    def __init__(self, headers=None):
        self.headers = _FakeHeaders(headers or {})


class _FakeWebSocket:
    def __init__(self, headers=None, query_params=None):
        self.headers = _FakeHeaders(headers or {})
        self.query_params = query_params or {}


def test_get_current_user_optional_returns_none_with_no_token(db):
    assert get_current_user_optional(_FakeRequest(), db) is None


def test_get_current_user_optional_resolves_valid_token(db, two_users):
    alice, _ = two_users
    token = create_session_token(alice.id)
    request = _FakeRequest(headers={"x-user-token": token})
    resolved = get_current_user_optional(request, db)
    assert resolved is not None
    assert resolved.id == alice.id


def test_get_current_user_optional_rejects_invalid_token_instead_of_falling_back_anonymous(db):
    request = _FakeRequest(headers={"x-user-token": "not-a-real-token"})
    with pytest.raises(HTTPException) as excinfo:
        get_current_user_optional(request, db)
    assert excinfo.value.status_code == 401


def test_websocket_user_reads_query_param_fallback(db, two_users):
    alice, _ = two_users
    token = create_session_token(alice.id)
    ws = _FakeWebSocket(query_params={"user_token": token})
    resolved = websocket_user(ws, db)
    assert resolved is not None
    assert resolved.id == alice.id


def test_websocket_user_none_when_unauthenticated(db):
    assert websocket_user(_FakeWebSocket(), db) is None
