"""Unit tests for app.api.auth: the optional API-key guard shared by REST
routes (require_api_key) and the websocket (websocket_authorized). Uses
lightweight fakes instead of real Request/WebSocket objects, since only
`.headers.get(...)` (and, for the socket, `.query_params.get(...)`) is used."""
import pytest
from fastapi import HTTPException

from app.api.auth import require_api_key, websocket_authorized
from app.config import settings


class _FakeHeaders(dict):
    def get(self, key, default=""):
        return super().get(key.lower(), default)


class _FakeRequest:
    def __init__(self, headers=None):
        self.headers = _FakeHeaders(headers or {})


class _FakeWebSocket:
    def __init__(self, headers=None, query_params=None, subprotocols=None):
        self.headers = _FakeHeaders(headers or {})
        self.query_params = query_params or {}
        self.scope = {"subprotocols": subprotocols or []}


@pytest.fixture
def auth_enabled(monkeypatch):
    monkeypatch.setattr(settings, "api_auth_token", "secret-token")
    yield "secret-token"


@pytest.fixture
def auth_disabled(monkeypatch):
    monkeypatch.setattr(settings, "api_auth_token", "")


def test_auth_disabled_allows_any_request(auth_disabled):
    require_api_key(_FakeRequest())  # must not raise


def test_missing_credentials_are_rejected_when_auth_enabled(auth_enabled):
    with pytest.raises(HTTPException) as excinfo:
        require_api_key(_FakeRequest())
    assert excinfo.value.status_code == 401


def test_wrong_bearer_token_is_rejected(auth_enabled):
    with pytest.raises(HTTPException):
        require_api_key(_FakeRequest({"authorization": "Bearer wrong-token"}))


def test_correct_bearer_token_is_accepted(auth_enabled):
    require_api_key(_FakeRequest({"authorization": f"Bearer {auth_enabled}"}))


def test_correct_x_api_key_header_is_accepted(auth_enabled):
    require_api_key(_FakeRequest({"x-api-key": auth_enabled}))


def test_x_api_key_takes_precedence_over_authorization(auth_enabled):
    # If both are present, the explicit API-key header wins.
    require_api_key(_FakeRequest({"x-api-key": auth_enabled, "authorization": "Bearer wrong-token"}))


def test_websocket_disabled_auth_allows_connection(auth_disabled):
    assert websocket_authorized(_FakeWebSocket()) is True


def test_websocket_rejects_missing_token(auth_enabled):
    assert websocket_authorized(_FakeWebSocket()) is False


def test_websocket_accepts_token_via_header(auth_enabled):
    assert websocket_authorized(_FakeWebSocket(headers={"x-api-key": auth_enabled})) is True


def test_websocket_accepts_token_via_query_param(auth_enabled):
    assert websocket_authorized(_FakeWebSocket(query_params={"token": auth_enabled})) is True


def test_websocket_accepts_token_via_subprotocol(auth_enabled):
    assert websocket_authorized(
        _FakeWebSocket(subprotocols=["proofline-auth", f"proofline-api.{auth_enabled}"])
    ) is True


def test_websocket_user_token_is_read_from_subprotocol(monkeypatch):
    from app.api.auth import _resolve_optional_user, websocket_user

    captured = []

    def resolve(token, db):
        captured.append(token)
        return None

    monkeypatch.setattr("app.api.auth._resolve_optional_user", resolve)
    websocket_user(
        _FakeWebSocket(subprotocols=["proofline-auth", "proofline-user.session-token"]),
        None,
    )
    assert captured == ["session-token"]


def test_websocket_rejects_wrong_query_param_token(auth_enabled):
    assert websocket_authorized(_FakeWebSocket(query_params={"token": "wrong-token"})) is False


# --- hardening ---


def test_non_ascii_api_key_is_a_401_not_a_server_error(auth_enabled):
    """hmac.compare_digest raises TypeError for non-ASCII *str* arguments, which
    used to turn `X-API-Key: caf\u00e9` into an HTTP 500."""
    with pytest.raises(HTTPException) as excinfo:
        require_api_key(_FakeRequest({"x-api-key": "caf\u00e9"}))
    assert excinfo.value.status_code == 401


def test_non_ascii_websocket_token_is_rejected_cleanly(auth_enabled):
    assert websocket_authorized(_FakeWebSocket(query_params={"token": "caf\u00e9"})) is False


def test_bearer_api_key_is_not_mistaken_for_a_user_session_token(auth_enabled):
    """`Authorization: Bearer <api key>` is the documented way to send the
    deployment key; it used to be parsed as a user token, fail verification and
    hard-401 every anonymous request."""
    from app.api.auth import get_current_user_optional

    request = _FakeRequest({"authorization": f"Bearer {auth_enabled}"})
    assert get_current_user_optional(request, None) is None


def test_other_bearer_values_are_still_treated_as_user_tokens(auth_enabled):
    from app.api.auth import get_current_user_optional

    with pytest.raises(HTTPException) as excinfo:
        get_current_user_optional(_FakeRequest({"authorization": "Bearer not-the-api-key"}), None)
    assert excinfo.value.status_code == 401


def test_require_user_auth_rejects_requests_without_a_session(monkeypatch):
    from app.api.auth import get_current_user_optional

    monkeypatch.setattr(settings, "require_user_auth", True)
    with pytest.raises(HTTPException) as excinfo:
        get_current_user_optional(_FakeRequest(), None)
    assert excinfo.value.status_code == 401
