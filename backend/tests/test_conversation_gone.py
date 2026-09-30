"""Tests for the "conversation deleted while a turn was still in flight"
race: another tab/device/session can call DELETE
/api/chat/conversations/{id} at any point while this turn's own pipeline
work (an LLM call, a retry loop, model fitting, ...) is still running for
that same conversation_id -- get_or_create_conversation already checked it
existed at the *start* of the turn, but nothing holds a lock on it for the
turn's duration. record_user_message/record_assistant_message must turn
the resulting foreign-key violation into a clean, specific ConversationGone
instead of letting an unhandled IntegrityError blow up the turn (see
app/agents/orchestrator.py's ConversationGone docstring for the full
picture, and app/api/websocket.py's `except ConversationGone` for how the
client is told).

Uses a real foreign-key-enforcing SQLite engine (unlike
tests/test_tenant_isolation.py's plain `db` fixture) specifically so the
IntegrityError this is testing for is the genuine article, not simulated --
SQLite does not enforce FOREIGN KEY constraints unless a connection
explicitly turns them on, which app/db/session.py's production engine
setup never needs to do because Postgres enforces them unconditionally.
"""
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.db.session import Base
from app.db.models import Conversation, Message
from app.agents.orchestrator import ConversationGone, OrchestratorAgent


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _final_state(answer: str = "an answer") -> dict:
    """Minimal GraphState-shaped dict -- just enough for
    OrchestratorAgent.record_assistant_message/citations_from_state (see
    graph/pipeline.py's GraphState for the full shape a real turn produces)."""
    return {
        "answer": answer,
        "citations": [],
        "trace": [],
        "grounded": True,
        "relevant": True,
        "groundedness_score": 0.9,
        "claims": [],
    }


def test_record_assistant_message_raises_conversation_gone_when_deleted_mid_flight(db):
    orchestrator = OrchestratorAgent()
    conversation_id = orchestrator.get_or_create_conversation(None, "hello", db, user_id=None)
    orchestrator.record_user_message(conversation_id, "hello", db)

    # Simulates a *different* session deleting the conversation (e.g. from
    # another tab -- see ChatContext.tsx's busy-guard, which only stops the
    # same tab from deleting its own currently-streaming conversation)
    # while this turn's pipeline work was still running, in between here
    # and the record_assistant_message call below. The real DELETE endpoint
    # (routes_chat.delete_conversation) uses db.delete(conversation), an ORM
    # delete, so its cascade="all, delete-orphan" relationship cleans up the
    # user message recorded above along with it -- a bulk Query.delete()
    # would bypass that relationship and hit the FK violation here instead
    # of at the insert below, which isn't the race this test is for.
    db.delete(db.get(Conversation, conversation_id))
    db.commit()

    with pytest.raises(ConversationGone):
        orchestrator.record_assistant_message(conversation_id, _final_state(), db)

    # The cascade delete above already took the user message down with the
    # conversation, and the failed commit must not leave the session
    # unusable for whatever the caller (api/websocket.py's per-turn loop)
    # does next -- it keeps reading the next message on the same socket
    # with the same db object until it's closed in the `finally` block.
    assert db.query(Message).count() == 0


def test_record_user_message_raises_conversation_gone_when_deleted_mid_flight(db):
    orchestrator = OrchestratorAgent()
    conversation_id = orchestrator.get_or_create_conversation(None, "hello", db, user_id=None)

    # Narrower window than the assistant-message case above (nothing slow
    # runs between conversation creation and this call in the real
    # handlers), but the same race is possible in principle, so it gets the
    # same handling.
    db.delete(db.get(Conversation, conversation_id))
    db.commit()

    with pytest.raises(ConversationGone):
        orchestrator.record_user_message(conversation_id, "hello", db)

    assert db.query(Message).count() == 0
