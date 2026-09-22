"""Behavioural tests for app/api/routes_auth.py against a throwaway in-memory
SQLite database (same approach as test_tenant_isolation.py)."""
from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api import routes_auth
from app.core.security import create_set_password_token
from app.core.timeutil import utcnow
from app.db.models import User
from app.db.session import Base


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def _fresh_limiters():
    routes_auth._auth_limiter.reset()
    routes_auth._check_limiter.reset()


class _Headers(dict):
    def get(self, key, default=""):
        return super().get(key.lower(), default)


def _request(host="203.0.113.7"):
    return SimpleNamespace(headers=_Headers(), client=SimpleNamespace(host=host))


def _register(db, username, email, name="Someone"):
    payload = routes_auth.RegisterRequest(name=name, username=username, email=email)
    return routes_auth.register(payload, _request(), db)


# --- input validation ---


def test_username_with_a_trailing_newline_is_rejected():
    """`^...$` matches before a trailing newline; fullmatch does not."""
    with pytest.raises(ValueError):
        routes_auth.RegisterRequest(name="A", username="abc\n", email="a@example.com")


def test_check_username_rejects_a_trailing_newline():
    assert routes_auth.check_username(_request(), "abc\n", db=None) == {"available": False, "reason": "invalid format"}


# --- set-password token is single-use ---


def test_set_password_token_cannot_be_replayed_to_overwrite_the_password(db):
    user = User(name="V", username="verified", email="v@example.com", email_verified_at=utcnow())
    db.add(user)
    db.commit()
    token = create_set_password_token(user.id)
    body = routes_auth.SetPasswordRequest(
        set_password_token=token, password="correct horse battery", confirm_password="correct horse battery"
    )
    assert "token" in routes_auth.set_password(body, _request(), db)

    replay = routes_auth.SetPasswordRequest(
        set_password_token=token, password="attacker chosen pw", confirm_password="attacker chosen pw"
    )
    with pytest.raises(HTTPException) as excinfo:
        routes_auth.set_password(replay, _request(), db)
    assert excinfo.value.status_code == 400


# --- login does the same work whether or not the account exists ---


def test_login_for_an_unknown_email_still_runs_a_password_hash(db, monkeypatch):
    calls = []

    def spy(password, hashed):
        calls.append(hashed)
        return False

    monkeypatch.setattr(routes_auth, "verify_password", spy)
    with pytest.raises(HTTPException) as excinfo:
        routes_auth.login(routes_auth.LoginRequest(email="nobody@example.com", password="whatever"), _request(), db)
    assert excinfo.value.status_code == 401
    assert len(calls) == 1 and calls[0]  # verified against a real (dummy) hash


# --- username availability agrees with registration ---


def _unfinished(db, username, email, age):
    db.add(User(name="Old", username=username, email=email, updated_at=utcnow() - age, created_at=utcnow() - age))
    db.commit()


def test_a_stale_abandoned_registration_does_not_block_its_username(db):
    _unfinished(db, "taken", "old@example.com", timedelta(days=1))
    assert routes_auth.check_username(_request(), "taken", db=db) == {"available": True}
    assert _register(db, "taken", "new@example.com")["email"] == "new@example.com"
    assert db.query(User).filter(User.email == "old@example.com").count() == 0


def test_a_recent_unfinished_registration_blocks_the_username_consistently(db):
    _unfinished(db, "taken", "other@example.com", timedelta(seconds=5))
    assert routes_auth.check_username(_request(), "taken", db=db) == {"available": False}
    with pytest.raises(HTTPException) as excinfo:
        _register(db, "taken", "new@example.com")
    assert excinfo.value.status_code == 409


def test_retrying_your_own_registration_is_not_blocked_by_your_earlier_attempt(db):
    _unfinished(db, "mine", "me@example.com", timedelta(seconds=5))
    assert routes_auth.check_username(_request(), "mine", "me@example.com", db=db) == {"available": True}
    assert _register(db, "mine", "me@example.com")["email"] == "me@example.com"


def test_a_completed_account_always_blocks_its_username_and_email(db):
    db.add(User(name="Done", username="done", email="done@example.com", password_hash="x", email_verified_at=utcnow()))
    db.commit()
    assert routes_auth.check_username(_request(), "done", db=db) == {"available": False}
    assert routes_auth.check_email(_request(), "done@example.com", db=db) == {"available": False}


def test_availability_checks_are_rate_limited(db):
    request = _request(host="198.51.100.9")
    limit = routes_auth._check_limiter.limit
    for _ in range(limit):
        routes_auth.check_email(request, "x@example.com", db=db)
    with pytest.raises(HTTPException) as excinfo:
        routes_auth.check_email(request, "x@example.com", db=db)
    assert excinfo.value.status_code == 429
