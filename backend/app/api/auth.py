"""Small, optional API-key guard for private deployments, plus per-user
session authentication for the register/login/password-reset flow (see
app/api/routes_auth.py).

The application is intentionally usable on localhost without credentials. If
API_AUTH_TOKEN is set, REST clients must send either
``Authorization: Bearer <token>`` or ``X-API-Key: <token>``. The same check is
used by the websocket endpoint.

The two schemes are independent: API_AUTH_TOKEN is a single, deployment-wide
secret (gating access to the service itself), while a user session token
(``X-User-Token``) identifies one logged-in account. A request can be
required to satisfy either, both, or neither depending on the route.
"""
from __future__ import annotations

import hmac

from fastapi import Depends, HTTPException, Request, WebSocket
from sqlalchemy.orm import Session

from app.config import settings
from app.core.security import verify_session_token
from app.db.models import User
from app.db.session import get_db


def _provided_token(headers: object) -> str:
    # Starlette Headers and WebSocket headers both expose get().
    getter = getattr(headers, "get", None)
    if getter is None:
        return ""
    api_key = getter("x-api-key", "")
    if api_key:
        return api_key.strip()
    authorization = getter("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _token_matches(provided: str, expected: str) -> bool:
    """Constant-time comparison on *bytes*.

    `hmac.compare_digest` raises TypeError for `str` arguments containing
    non-ASCII characters, and HTTP header values are decoded as latin-1, so a
    client could turn any request into a 500 just by sending `X-API-Key: é`.
    """
    return hmac.compare_digest(provided.strip().encode("utf-8"), expected.strip().encode("utf-8"))


def require_api_key(request: Request) -> None:
    if not settings.auth_enabled:
        return
    if not _token_matches(_provided_token(request.headers), settings.api_auth_token):
        raise HTTPException(status_code=401, detail="authentication required")


def websocket_authorized(websocket: WebSocket) -> bool:
    if not settings.auth_enabled:
        return True
    token = _provided_token(websocket.headers) or websocket.query_params.get("token", "")
    return _token_matches(token, settings.api_auth_token)


def _provided_user_token(request: Request) -> str:
    token = request.headers.get("x-user-token", "")
    if token:
        return token.strip()
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()
        # `Authorization: Bearer <token>` is also the documented way to send the
        # deployment-wide API key (see require_api_key). When that is what the
        # header carries it is NOT a user session token -- treating it as one
        # made every anonymous request fail with a hard 401 as soon as
        # API_AUTH_TOKEN was configured.
        if settings.auth_enabled and _token_matches(candidate, settings.api_auth_token):
            return ""
        return candidate
    return ""


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    """FastAPI dependency for routes that require a logged-in user, e.g.
    ``GET /api/auth/me``. Distinct from require_api_key above: this checks a
    per-user session token, not the deployment-wide API key."""
    token = _provided_user_token(request)
    user_id = verify_session_token(token) if token else None
    if not user_id:
        raise HTTPException(status_code=401, detail="not authenticated")
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="not authenticated")
    return user


def _resolve_optional_user(token: str, db: Session) -> User | None:
    """Shared by get_current_user_optional (REST) and websocket_user
    (``/ws/chat``) below -- see both docstrings for why this needs to
    exist as a third mode distinct from require_api_key/get_current_user."""
    if not token:
        if settings.require_user_auth:
            raise HTTPException(status_code=401, detail="not authenticated")
        return None
    user_id = verify_session_token(token)
    if not user_id:
        # A token was sent but doesn't verify: treat as a real auth
        # failure rather than silently falling back to the anonymous/
        # shared workspace, which would let a client with an expired or
        # tampered token quietly land in a different data scope than the
        # one it thought it was authenticating into.
        raise HTTPException(status_code=401, detail="not authenticated")
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="not authenticated")
    return user


def get_current_user_optional(request: Request, db: Session = Depends(get_db)) -> User | None:
    """Like get_current_user, but returns None instead of raising when no
    session token is present at all, rather than requiring every install
    to have accounts enabled.

    This is what document/chat routes (routes_documents.py, routes_chat.py)
    use for tenant isolation: a request with a valid ``X-User-Token`` is
    scoped strictly to that account's own documents/conversations, while a
    request with no token at all falls back to the single shared/anonymous
    workspace (``user_id IS NULL``) that this project has always used --
    see app/db/models.py's Document.user_id / Conversation.user_id. A
    *present but invalid* token still raises 401 (see
    _resolve_optional_user) instead of silently degrading to anonymous."""
    return _resolve_optional_user(_provided_user_token(request), db)


def websocket_user(websocket: WebSocket, db: Session) -> User | None:
    """The ``/ws/chat`` equivalent of get_current_user_optional above --
    not a FastAPI dependency (websocket routes construct their own short-
    lived DB session per turn, see websocket.py), so this takes the
    session explicitly and is called directly from the handler.

    A websocket has no per-message headers, only the ones sent at
    connection time, so the user token is read the same way
    websocket_authorized above reads the deployment API key: from
    ``X-User-Token``/``Authorization`` headers, or a ``user_token`` query
    parameter for browser clients that can't set custom headers on the
    initial upgrade request."""
    token = _provided_user_token(websocket)
    if not token:
        token = websocket.query_params.get("user_token", "")
    return _resolve_optional_user(token.strip(), db)