"""Rename / pin / delete a chat, and the per-run trust summary on the list.

Runs against a throwaway in-memory SQLite database and calls the route
functions directly (same approach as test_tenant_isolation.py)."""
from datetime import timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api import routes_chat
from app.core.timeutil import utcnow
from app.db.models import Conversation, Message, User
from app.db.session import Base


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _user(db, name):
    user = User(name=name, username=name, email=f"{name}@example.com")
    db.add(user)
    db.commit()
    return user


def _chat(db, owner, title="A chat", age_minutes=0):
    conversation = Conversation(
        title=title, user_id=owner.id if owner else None, created_at=utcnow() - timedelta(minutes=age_minutes)
    )
    db.add(conversation)
    db.commit()
    return conversation


def _answer(db, conversation, verified, score):
    db.add(
        Message(
            conversation_id=conversation.id, role="assistant", content="a", citations=[],
            correction_trace=[], verified=verified, groundedness_score=score,
        )
    )
    db.commit()


def _list(db, user):
    return routes_chat.list_conversations(limit=200, db=db, user=user)


# --- rename ---


def test_rename_collapses_whitespace_and_persists(db):
    user = _user(db, "ann")
    chat = _chat(db, user)
    result = routes_chat.update_conversation(
        chat.id, routes_chat.ConversationUpdate(title="  Quarterly \n  review  "), db=db, user=user
    )
    assert result["title"] == "Quarterly review"
    assert db.get(Conversation, chat.id).title == "Quarterly review"


@pytest.mark.parametrize("title", ["", "   ", "\n\t"])
def test_blank_titles_are_rejected(title):
    with pytest.raises(ValueError):
        routes_chat.ConversationUpdate(title=title)


def test_overlong_titles_are_rejected():
    with pytest.raises(ValueError):
        routes_chat.ConversationUpdate(title="x" * 121)


def test_an_update_with_no_fields_is_a_400(db):
    user = _user(db, "ann")
    chat = _chat(db, user)
    with pytest.raises(HTTPException) as excinfo:
        routes_chat.update_conversation(chat.id, routes_chat.ConversationUpdate(), db=db, user=user)
    assert excinfo.value.status_code == 400


# --- pin ---


def test_pinned_chats_are_listed_first_even_when_older(db):
    user = _user(db, "ann")
    _chat(db, user, "new", age_minutes=1)
    old = _chat(db, user, "old", age_minutes=500)
    assert [c["title"] for c in _list(db, user)] == ["new", "old"]

    routes_chat.update_conversation(old.id, routes_chat.ConversationUpdate(pinned=True), db=db, user=user)
    listed = _list(db, user)
    assert [c["title"] for c in listed] == ["old", "new"]
    assert listed[0]["pinned"] is True and listed[1]["pinned"] is False

    routes_chat.update_conversation(old.id, routes_chat.ConversationUpdate(pinned=False), db=db, user=user)
    assert [c["title"] for c in _list(db, user)] == ["new", "old"]


# --- delete ---


def test_delete_removes_the_chat_and_its_messages(db):
    user = _user(db, "ann")
    chat = _chat(db, user)
    _answer(db, chat, True, 0.9)
    chat_id = chat.id
    assert routes_chat.delete_conversation(chat_id, db=db, user=user) == {"deleted": chat_id}
    assert db.get(Conversation, chat_id) is None
    assert db.query(Message).filter(Message.conversation_id == chat_id).count() == 0


def test_deleting_twice_is_a_404(db):
    user = _user(db, "ann")
    chat = _chat(db, user)
    routes_chat.delete_conversation(chat.id, db=db, user=user)
    with pytest.raises(HTTPException) as excinfo:
        routes_chat.delete_conversation(chat.id, db=db, user=user)
    assert excinfo.value.status_code == 404


# --- ownership: another account's chat looks like it doesn't exist ---


def test_another_accounts_chat_cannot_be_renamed_pinned_or_deleted(db):
    ann, bob = _user(db, "ann"), _user(db, "bob")
    chat = _chat(db, ann, "private")
    for action in (
        lambda: routes_chat.update_conversation(chat.id, routes_chat.ConversationUpdate(title="mine now"), db=db, user=bob),
        lambda: routes_chat.update_conversation(chat.id, routes_chat.ConversationUpdate(pinned=True), db=db, user=bob),
        lambda: routes_chat.delete_conversation(chat.id, db=db, user=bob),
    ):
        with pytest.raises(HTTPException) as excinfo:
            action()
        assert excinfo.value.status_code == 404
    untouched = db.get(Conversation, chat.id)
    assert untouched.title == "private" and untouched.pinned is False


def test_the_anonymous_workspace_cannot_touch_an_accounts_chat(db):
    ann = _user(db, "ann")
    chat = _chat(db, ann)
    with pytest.raises(HTTPException) as excinfo:
        routes_chat.delete_conversation(chat.id, db=db, user=None)
    assert excinfo.value.status_code == 404


# --- per-run trust summary ---


def test_list_reports_verified_and_unverified_answer_counts_and_mean_score(db):
    user = _user(db, "ann")
    chat = _chat(db, user)
    _answer(db, chat, True, 0.9)
    _answer(db, chat, False, 0.5)
    _answer(db, chat, None, None)  # recorded before the trust signal was stored
    summary = _list(db, user)[0]
    assert summary["verified_count"] == 1
    assert summary["unverified_count"] == 1
    assert summary["avg_groundedness"] == 0.7
    assert summary["assistant_messages"] == 3


def test_a_run_with_no_scored_answers_has_no_average(db):
    user = _user(db, "ann")
    _chat(db, user)
    summary = _list(db, user)[0]
    assert summary["avg_groundedness"] is None
    assert summary["verified_count"] == 0 and summary["unverified_count"] == 0
