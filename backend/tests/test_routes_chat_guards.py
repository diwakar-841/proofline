"""Tests for the REST /api/chat route's pre-handler guards.

`_check_rate_limit` and `_check_body_size` are tested directly against a
fake Request (same style as test_auth.py's _FakeRequest) rather than
through a real HTTP call, so these stay hermetic like the rest of this
suite -- no TestClient, no DB, no real socket. The `chat()` handler itself
(the part that actually calls OrchestratorAgent and touches the DB) is out
of scope for the same reason it's out of scope in test_websocket.py: there
is no real-or-mocked-DB test fixture anywhere in this project yet (see that
file's docstring).
"""
import pytest
from fastapi import HTTPException

from app.api.routes_chat import _check_body_size, _check_rate_limit
from app.config import settings


class _FakeHeaders(dict):
    def get(self, key, default=None):
        return super().get(key.lower(), default)


class _FakeClient:
    def __init__(self, host):
        self.host = host


class _FakeRequest:
    def __init__(self, headers=None, client_host="1.2.3.4"):
        self.headers = _FakeHeaders(headers or {})
        self.client = _FakeClient(client_host) if client_host is not None else None


class _AlwaysAllow:
    def allow(self, key: str) -> bool:
        return True


class _AlwaysBlock:
    def allow(self, key: str) -> bool:
        return False


# --- _check_rate_limit ---


def test_rate_limit_allows_when_limiter_allows(monkeypatch):
    monkeypatch.setattr("app.api.routes_chat.get_chat_rate_limiter", lambda: _AlwaysAllow())
    _check_rate_limit(_FakeRequest())  # must not raise


def test_rate_limit_blocks_with_429_when_limiter_blocks(monkeypatch):
    monkeypatch.setattr("app.api.routes_chat.get_chat_rate_limiter", lambda: _AlwaysBlock())
    with pytest.raises(HTTPException) as excinfo:
        _check_rate_limit(_FakeRequest())
    assert excinfo.value.status_code == 429


def test_rate_limit_falls_back_to_unknown_key_with_no_client(monkeypatch):
    """request.client can be None (e.g. certain test/proxy setups); the
    limiter must still be called with a stable key instead of raising."""
    seen_keys = []

    class _RecordingLimiter:
        def allow(self, key):
            seen_keys.append(key)
            return True

    monkeypatch.setattr("app.api.routes_chat.get_chat_rate_limiter", lambda: _RecordingLimiter())
    _check_rate_limit(_FakeRequest(client_host=None))
    assert seen_keys == ["unknown"]


def test_rate_limit_keys_on_direct_host_when_proxy_headers_not_trusted(monkeypatch):
    """Default (untrusted) config: a caller can't spoof its rate-limit
    identity just by sending its own X-Forwarded-For."""
    seen_keys = []

    class _RecordingLimiter:
        def allow(self, key):
            seen_keys.append(key)
            return True

    monkeypatch.setattr(settings, "trust_proxy_headers", False)
    monkeypatch.setattr("app.api.routes_chat.get_chat_rate_limiter", lambda: _RecordingLimiter())
    request = _FakeRequest(headers={"x-forwarded-for": "9.9.9.9"}, client_host="1.2.3.4")
    _check_rate_limit(request)
    assert seen_keys == ["1.2.3.4"]


def test_rate_limit_keys_on_forwarded_address_when_proxy_headers_trusted(monkeypatch):
    """Behind a trusted reverse proxy, the limiter must key on the real
    client from X-Forwarded-For, not the proxy's own address -- otherwise
    every client sharing that proxy would collapse onto one budget."""
    seen_keys = []

    class _RecordingLimiter:
        def allow(self, key):
            seen_keys.append(key)
            return True

    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    monkeypatch.setattr("app.api.routes_chat.get_chat_rate_limiter", lambda: _RecordingLimiter())
    request = _FakeRequest(headers={"x-forwarded-for": "203.0.113.5, 10.0.0.1"}, client_host="10.0.0.1")
    _check_rate_limit(request)
    assert seen_keys == ["203.0.113.5"]


# --- _check_body_size ---


def test_body_size_allows_missing_content_length():
    _check_body_size(_FakeRequest())  # must not raise


def test_body_size_allows_content_length_within_limit():
    _check_body_size(_FakeRequest(headers={"content-length": str(settings.max_chat_body_bytes - 1)}))


def test_body_size_rejects_content_length_over_limit():
    oversized = str(settings.max_chat_body_bytes + 1)
    with pytest.raises(HTTPException) as excinfo:
        _check_body_size(_FakeRequest(headers={"content-length": oversized}))
    assert excinfo.value.status_code == 413


def test_body_size_rejects_non_numeric_content_length():
    with pytest.raises(HTTPException) as excinfo:
        _check_body_size(_FakeRequest(headers={"content-length": "not-a-number"}))
    assert excinfo.value.status_code == 400
