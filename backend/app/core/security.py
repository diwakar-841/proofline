"""Password hashing, OTP/token generation, and stateless signed tokens.

Deliberately stdlib-only (hashlib/hmac/secrets), no passlib/bcrypt or a JWT
library. This project already fights compiled-dependency build failures on
Termux/Android (see app/db/session.py's docstring and the project memory of
Rust/maturin failures for other packages) -- pure-Python primitives sidestep
that entirely for a service this size, at the cost of writing the token
format ourselves instead of using an off-the-shelf one.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets
import time

from app.config import settings

_PBKDF2_ALGORITHM = "pbkdf2_sha256"
_PBKDF2_ITERATIONS = 260_000

# Falls back to a random per-process secret when AUTH_JWT_SECRET isn't set,
# so local/dev works out of the box -- every issued token is invalidated on
# the next process restart in that case. app/config.py's production guard
# refuses to start with ENVIRONMENT=production and no configured secret, so
# this fallback only ever applies to local/dev installs.
_FALLBACK_SECRET = secrets.token_hex(32)


def _secret_key() -> bytes:
    return (settings.auth_jwt_secret.strip() or _FALLBACK_SECRET).encode("utf-8")


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"{_PBKDF2_ALGORITHM}${_PBKDF2_ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, hashed: str | None) -> bool:
    if not hashed:
        return False
    try:
        algorithm, iterations_str, salt_b64, digest_b64 = hashed.split("$")
        if algorithm != _PBKDF2_ALGORITHM:
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations_str))
        return hmac.compare_digest(candidate, expected)
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# OTPs / verification & reset tokens
#
# Only a SHA-256 hash of the raw OTP/token is ever persisted (see
# app/db/models.py's AuthChallenge) -- the raw value exists only in the
# outbound email and the request that just issued or is currently
# validating it, the same way a password would never be stored in plain
# text.
# ---------------------------------------------------------------------------

def generate_otp(length: int | None = None) -> str:
    digits = "0123456789"
    return "".join(secrets.choice(digits) for _ in range(length or settings.auth_otp_length))


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def hash_lookup_value(value: str) -> str:
    """One-way hash used to look up an OTP/token by equality without ever
    storing the raw value. Not a password hash (no per-value salt/rounds):
    OTPs and tokens are already high-entropy random values or short-lived,
    rate-limited, attempt-capped codes, so this only needs to resist casual
    disclosure if the database leaks -- not offline brute force."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Stateless signed tokens (session tokens + short-lived "set password" and
# similar handoff tokens). Format: "<base64url payload>.<hex hmac-sha256>".
# ---------------------------------------------------------------------------

def create_signed_token(subject: str, purpose: str, ttl_seconds: int) -> str:
    expires_at = int(time.time()) + ttl_seconds
    payload = f"{subject}:{purpose}:{expires_at}"
    payload_b64 = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("utf-8").rstrip("=")
    signature = hmac.new(_secret_key(), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{signature}"


def verify_signed_token(token: str, expected_purpose: str) -> str | None:
    """Returns the token's subject (e.g. a user id) if the signature is
    valid, the purpose matches, and it hasn't expired -- else None."""
    try:
        payload_b64, signature = token.split(".", 1)
    except ValueError:
        return None
    expected_signature = hmac.new(_secret_key(), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        return None
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8")
        subject, purpose, expires_at_str = payload.split(":", 2)
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    if purpose != expected_purpose:
        return None
    try:
        expires_at = int(expires_at_str)
    except (TypeError, ValueError, OverflowError):
        return None
    if expires_at < int(time.time()):
        return None
    return subject


def create_session_token(user_id: str, token_version: int = 0) -> str:
    """Like create_signed_token(..., "session", ...), but also embeds the
    User.token_version the token was issued with, so a later logout/
    password-reset (which bumps that column) can revoke it -- see
    app/db/models.py's User.token_version docstring. Session tokens are
    otherwise stateless (no server-side session table), so this embedded
    value is the only thing revocation has to check against.

    A dedicated payload format (not create_signed_token's generic
    "subject:purpose:expires_at") because create_signed_token's subject is
    an opaque string reused for other token purposes (e.g. "set password")
    that have no notion of a token_version -- splitting a compound
    "subject:version" back out of that generic format would collide with
    its own ":"-based parsing. token_version defaults to 0 so existing
    callers that only ever cared about identifying the user (e.g. this
    project's own tests) keep working unchanged.
    """
    expires_at = int(time.time()) + settings.auth_session_ttl_seconds
    payload = f"{user_id}:{token_version}:session:{expires_at}"
    payload_b64 = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("utf-8").rstrip("=")
    signature = hmac.new(_secret_key(), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{signature}"


def verify_session_token(token: str) -> tuple[str, int] | None:
    """Returns (user_id, token_version) if the signature is valid, the
    purpose matches, and it hasn't expired -- else None. Callers (see
    app/api/auth.py) must additionally check the returned token_version
    against the live User.token_version column; this function only proves
    the token is authentic and unexpired, not that it hasn't been revoked
    since it was issued.
    """
    try:
        payload_b64, signature = token.split(".", 1)
    except ValueError:
        return None
    expected_signature = hmac.new(_secret_key(), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        return None
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8")
        # rsplit, not split: the token_version/purpose/expires_at fields are
        # always the last three, plain-numeric-or-fixed-string components,
        # so splitting from the right is safe even though user_id (a UUID)
        # itself contains no colons today.
        subject, token_version_str, purpose, expires_at_str = payload.rsplit(":", 3)
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    if purpose != "session":
        return None
    try:
        expires_at = int(expires_at_str)
        token_version = int(token_version_str)
    except (TypeError, ValueError, OverflowError):
        return None
    if expires_at < int(time.time()):
        return None
    return subject, token_version


def create_set_password_token(user_id: str) -> str:
    return create_signed_token(user_id, "set_password", settings.auth_set_password_ttl_seconds)


def verify_set_password_token(token: str) -> str | None:
    return verify_signed_token(token, "set_password")
