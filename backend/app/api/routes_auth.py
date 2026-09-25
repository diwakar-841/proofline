"""Account registration, email verification, login, and password reset.

Flow: register (name, username, email) -> a challenge is emailed containing
both a 6-digit OTP and a verification link -> verify via either one -> a
short-lived set-password token is issued -> set-password activates the
account and logs the user in. Login is by email + password. Forgot/reset
password mirrors the verification step using a link-only challenge.

Username and email uniqueness are enforced case-insensitively at register
time, plus exposed as standalone availability checks so the frontend can
validate the register form field-by-field before submit.
"""
from __future__ import annotations

import re
from datetime import timedelta
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.auth import get_current_user
from app.api.rate_limit import SlidingWindowRateLimiter, client_identifier
from app.config import settings
from app.core.email import (
    EmailDeliveryError,
    password_reset_email_body,
    send_email,
    verification_email_body,
)
from app.core.security import (
    create_session_token,
    create_set_password_token,
    generate_otp,
    generate_token,
    hash_lookup_value,
    hash_password,
    verify_password,
    verify_set_password_token,
)
from app.core.timeutil import utcnow
from app.db.models import AuthChallenge, User
from app.db.session import get_db

router = APIRouter(prefix="/api/auth", tags=["auth"])

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.]{3,32}$")
# Deliberately not RFC 5322-complete -- this is enough to reject typos and
# non-email input without adding the email-validator dependency (this
# project avoids extra compiled/third-party dependencies where a plain
# stdlib check suffices; see app/core/security.py's docstring).
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _validate_email_format(value: str) -> str:
    value = value.strip()
    if len(value) > 254 or not EMAIL_PATTERN.match(value):
        raise ValueError("enter a valid email address")
    return value

# A small, separate budget from the chat/document rate limiter -- these
# endpoints guard account takeover/enumeration paths (login, OTP guesses,
# password reset requests), which warrant a much tighter limit than normal
# API traffic.
_auth_limiter = SlidingWindowRateLimiter(limit_per_window=max(settings.auth_rate_limit_per_minute, 1))
# The live "is this taken?" checks fire on (debounced) keystrokes, so they need a
# much larger budget than login/OTP attempts -- but they must still be limited,
# otherwise they are a free, unauthenticated e-mail/username enumeration oracle.
_check_limiter = SlidingWindowRateLimiter(limit_per_window=max(settings.auth_rate_limit_per_minute * 12, 60))


def _rate_limit(request: Request, scope: str, limiter: SlidingWindowRateLimiter | None = None) -> None:
    key = f"{scope}:{client_identifier(request.headers, request.client.host if request.client else None)}"
    if not (limiter or _auth_limiter).allow(key):
        raise HTTPException(status_code=429, detail="too many attempts, please try again in a minute")


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """A real PBKDF2 hash used to burn the same CPU time when a login names an
    account that doesn't exist, so response time doesn't reveal which e-mail
    addresses are registered."""
    return hash_password("proofline-timing-equaliser")


def _is_stale_unfinished(user: User) -> bool:
    """A registration that never reached "set password" and whose challenge /
    set-password windows have both long since expired. Its e-mail and username
    can safely be reclaimed by a new registration."""
    if user.password_hash is not None:
        return False
    last_touch = user.updated_at or user.created_at
    if last_touch is None:
        return True
    window = max(settings.auth_otp_ttl_seconds, settings.auth_set_password_ttl_seconds)
    return (utcnow() - last_touch).total_seconds() > window


def _find_user_by_email(db: Session, email: str) -> User | None:
    return db.query(User).filter(func.lower(User.email) == email.lower()).first()


def _find_user_by_username(db: Session, username: str) -> User | None:
    return db.query(User).filter(func.lower(User.username) == username.lower()).first()


def _public_user(user: User) -> dict:
    return {"id": user.id, "name": user.name, "username": user.username, "email": user.email}


def _issue_email_verify_challenge(db: Session, user: User) -> tuple[str, str]:
    """Invalidate any pending verification challenge for this user and
    create a fresh one. Returns (otp, raw_token) -- the only place either
    raw value exists outside the outbound email."""
    db.query(AuthChallenge).filter(
        AuthChallenge.user_id == user.id,
        AuthChallenge.purpose == "email_verify",
        AuthChallenge.consumed_at.is_(None),
    ).delete()
    otp = generate_otp()
    token = generate_token()
    challenge = AuthChallenge(
        user_id=user.id,
        purpose="email_verify",
        otp_hash=hash_lookup_value(otp),
        token_hash=hash_lookup_value(token),
        expires_at=utcnow() + timedelta(seconds=settings.auth_otp_ttl_seconds),
    )
    db.add(challenge)
    db.commit()
    return otp, token


def _send_verification_email(user: User, otp: str, token: str) -> None:
    link = f"{settings.frontend_base_url.rstrip('/')}/verify-email?token={token}"
    try:
        send_email(user.email, "Verify your Proofline account", verification_email_body(user.name, otp, link))
    except EmailDeliveryError as exc:
        raise HTTPException(status_code=503, detail="could not send verification email, please try again shortly") from exc


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    username: str = Field(min_length=3, max_length=32)
    email: str = Field(min_length=3, max_length=254)

    @field_validator("username")
    @classmethod
    def username_format(cls, value: str) -> str:
        if not USERNAME_PATTERN.fullmatch(value):
            raise ValueError("username must be 3-32 characters: letters, numbers, '.' or '_'")
        return value

    @field_validator("name")
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name is required")
        return value

    @field_validator("email")
    @classmethod
    def email_format(cls, value: str) -> str:
        return _validate_email_format(value)


class VerifyOtpRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    otp: str = Field(min_length=4, max_length=10)

    @field_validator("email")
    @classmethod
    def email_format(cls, value: str) -> str:
        return _validate_email_format(value)


class VerifyLinkRequest(BaseModel):
    token: str = Field(min_length=10, max_length=200)


class SetPasswordRequest(BaseModel):
    set_password_token: str = Field(min_length=10, max_length=400)
    password: str = Field(min_length=1, max_length=200)
    confirm_password: str = Field(min_length=1, max_length=200)


class UpdateProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    username: str = Field(min_length=3, max_length=32)

    @field_validator("username")
    @classmethod
    def username_format(cls, value: str) -> str:
        if not USERNAME_PATTERN.fullmatch(value):
            raise ValueError("username must be 3-32 characters: letters, numbers, '.' or '_'")
        return value

    @field_validator("name")
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name is required")
        return value


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=200)

    @field_validator("email")
    @classmethod
    def email_format(cls, value: str) -> str:
        return _validate_email_format(value)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)

    @field_validator("email")
    @classmethod
    def email_format(cls, value: str) -> str:
        return _validate_email_format(value)


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=10, max_length=200)
    password: str = Field(min_length=1, max_length=200)
    confirm_password: str = Field(min_length=1, max_length=200)


def _check_password_strength(password: str, confirm_password: str) -> None:
    if password != confirm_password:
        raise HTTPException(status_code=422, detail="passwords do not match")
    if len(password) < settings.auth_password_min_length:
        raise HTTPException(
            status_code=422,
            detail=f"password must be at least {settings.auth_password_min_length} characters",
        )


# ---------------------------------------------------------------------------
# Availability checks (live form validation)
# ---------------------------------------------------------------------------

@router.get("/check-username")
def check_username(request: Request, username: str, email: str | None = None, db: Session = Depends(get_db)):
    _rate_limit(request, "check-username", _check_limiter)
    if not USERNAME_PATTERN.fullmatch(username):
        return {"available": False, "reason": "invalid format"}
    # Must agree with register(): a username is unavailable if a completed
    # account owns it, or if a *recent* unfinished registration for a different
    # e-mail does. Stale abandoned rows are reclaimable, and a visitor who is
    # simply retrying their own registration (same e-mail) is never blocked by
    # their own earlier attempt.
    existing = _find_user_by_username(db, username)
    taken = existing is not None and not _is_stale_unfinished(existing)
    if taken and email and existing.password_hash is None and existing.email.lower() == email.strip().lower():
        taken = False
    return {"available": not taken}


@router.get("/check-email")
def check_email(request: Request, email: str, db: Session = Depends(get_db)):
    _rate_limit(request, "check-email", _check_limiter)
    existing = _find_user_by_email(db, email)
    taken = existing is not None and existing.password_hash is not None
    return {"available": not taken}


# ---------------------------------------------------------------------------
# Register -> verify -> set password
# ---------------------------------------------------------------------------

@router.post("/register")
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "register")

    existing_by_email = _find_user_by_email(db, payload.email)
    existing_by_username = _find_user_by_username(db, payload.username)

    if existing_by_email is not None and existing_by_email.password_hash is not None:
        raise HTTPException(status_code=409, detail={"email": "an account with this email already exists"})
    if existing_by_username is not None and (
        existing_by_email is None or existing_by_username.id != existing_by_email.id
    ):
        if not _is_stale_unfinished(existing_by_username):
            raise HTTPException(status_code=409, detail={"username": "this username is already taken"})
        # The holder abandoned its registration long ago (never set a password,
        # so it has no data). Free the username instead of blocking it forever.
        db.query(AuthChallenge).filter(AuthChallenge.user_id == existing_by_username.id).delete()
        db.delete(existing_by_username)
        db.flush()

    try:
        if existing_by_email is not None:
            # A prior registration never finished verifying/setting a password.
            # Reuse that row instead of permanently blocking the email address.
            user = existing_by_email
            user.name = payload.name
            user.username = payload.username
            user.updated_at = utcnow()
        else:
            user = User(name=payload.name, username=payload.username, email=payload.email)
            db.add(user)
        db.commit()
    except IntegrityError:
        # Two concurrent registrations raced past the checks above and hit the
        # unique indexes -- a clean 409 instead of an unhandled 500.
        db.rollback()
        raise HTTPException(
            status_code=409, detail={"username": "this username or email was just registered by someone else"}
        )
    db.refresh(user)

    otp, token = _issue_email_verify_challenge(db, user)
    _send_verification_email(user, otp, token)
    return {"message": "Verification code sent to your email.", "email": user.email}


@router.post("/resend-verification")
def resend_verification(payload: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "resend-verification")
    user = _find_user_by_email(db, payload.email)
    # Always return the same message whether or not the account exists (or
    # is already verified) to avoid leaking which emails are registered.
    if user is not None and user.password_hash is None:
        otp, token = _issue_email_verify_challenge(db, user)
        _send_verification_email(user, otp, token)
    return {"message": "If that email needs verifying, a new code has been sent."}


def _consume_email_verify_challenge(db: Session, user: User, challenge: AuthChallenge) -> dict:
    challenge.consumed_at = utcnow()
    user.email_verified_at = utcnow()
    db.commit()
    set_password_token = create_set_password_token(user.id)
    return {"message": "Email verified.", "set_password_token": set_password_token}


@router.post("/verify-otp")
def verify_otp(payload: VerifyOtpRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "verify-otp")
    user = _find_user_by_email(db, payload.email)
    if user is None:
        raise HTTPException(status_code=400, detail="invalid or expired code")

    challenge = (
        db.query(AuthChallenge)
        .filter(
            AuthChallenge.user_id == user.id,
            AuthChallenge.purpose == "email_verify",
            AuthChallenge.consumed_at.is_(None),
        )
        .order_by(AuthChallenge.created_at.desc())
        .first()
    )
    if challenge is None or challenge.expires_at < utcnow():
        raise HTTPException(status_code=400, detail="invalid or expired code")
    if challenge.attempts >= settings.auth_otp_max_attempts:
        raise HTTPException(status_code=400, detail="too many attempts, request a new code")

    challenge.attempts += 1
    if challenge.otp_hash != hash_lookup_value(payload.otp.strip()):
        db.commit()
        raise HTTPException(status_code=400, detail="invalid or expired code")

    return _consume_email_verify_challenge(db, user, challenge)


@router.post("/verify-email-link")
def verify_email_link(payload: VerifyLinkRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "verify-email-link")
    challenge = (
        db.query(AuthChallenge)
        .filter(
            AuthChallenge.purpose == "email_verify",
            AuthChallenge.token_hash == hash_lookup_value(payload.token),
            AuthChallenge.consumed_at.is_(None),
        )
        .first()
    )
    if challenge is None or challenge.expires_at < utcnow():
        raise HTTPException(status_code=400, detail="invalid or expired link")
    user = db.get(User, challenge.user_id)
    if user is None:
        raise HTTPException(status_code=400, detail="invalid or expired link")
    return _consume_email_verify_challenge(db, user, challenge)


@router.post("/set-password")
def set_password(payload: SetPasswordRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "set-password")
    _check_password_strength(payload.password, payload.confirm_password)
    user_id = verify_set_password_token(payload.set_password_token)
    if not user_id:
        raise HTTPException(status_code=400, detail="invalid or expired session, please verify your email again")
    user = db.get(User, user_id)
    # `password_hash is not None` closes a replay hole: the token is a stateless
    # 15-minute credential, so without this anyone holding a copy could keep
    # calling this endpoint after the account was created and overwrite the
    # password. Changing a password later goes through the reset-link flow.
    if (
        user is None
        or not user.is_active
        or user.email_verified_at is None
        or user.password_hash is not None
    ):
        raise HTTPException(status_code=400, detail="invalid or expired session, please verify your email again")

    user.password_hash = hash_password(payload.password)
    user.updated_at = utcnow()
    db.commit()

    token = create_session_token(user.id, user.token_version)
    return {"token": token, "user": _public_user(user)}


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------

@router.post("/login")
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "login")
    user = _find_user_by_email(db, payload.email)
    # Same generic error whether the account doesn't exist, was never
    # verified/completed registration, is deactivated, or the password is
    # wrong -- avoids confirming which emails are registered.
    invalid = HTTPException(status_code=401, detail="invalid email or password")
    usable_hash = (
        user.password_hash
        if user is not None and user.is_active and user.email_verified_at is not None
        else None
    )
    # Always run one full PBKDF2 verification -- against a dummy hash when there
    # is no usable account -- so the response time is the same either way.
    password_ok = verify_password(payload.password, usable_hash or _dummy_password_hash())
    if usable_hash is None or not password_ok:
        raise invalid

    token = create_session_token(user.id, user.token_version)
    return {"token": token, "user": _public_user(user)}


@router.post("/logout")
def logout(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Revoke every session token already issued for this account.

    Session tokens are stateless (HMAC-signed, no server-side session
    table -- see app/core/security.py's docstring), so there is no session
    row to delete. Instead this bumps User.token_version, which every
    token embeds a copy of at issue time (see create_session_token);
    app/api/auth.py's get_current_user/_resolve_optional_user reject any
    token whose embedded version no longer matches the live column. This
    is necessarily a logout-everywhere: without a per-device session table
    there is no way to revoke a single device's token without revoking
    every other still-valid one too.
    """
    user.token_version += 1
    user.updated_at = utcnow()
    db.commit()
    return {"message": "Logged out."}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return _public_user(user)


@router.patch("/me")
def update_me(
    payload: UpdateProfileRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Edit the signed-in user's own name/username -- the only two fields the
    Profile page exposes for editing (email changes aren't supported)."""
    _rate_limit(request, "update-me")

    existing = _find_user_by_username(db, payload.username)
    if existing is not None and existing.id != user.id:
        raise HTTPException(status_code=409, detail={"username": "this username is already taken"})

    user.name = payload.name
    user.username = payload.username
    user.updated_at = utcnow()
    try:
        db.commit()
    except IntegrityError:
        # Someone else grabbed the same username between the check above and
        # this commit -- surface the same conflict instead of a raw 500.
        db.rollback()
        raise HTTPException(status_code=409, detail={"username": "this username is already taken"})
    db.refresh(user)
    return _public_user(user)


# ---------------------------------------------------------------------------
# Forgot / reset password
# ---------------------------------------------------------------------------

@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "forgot-password")
    user = _find_user_by_email(db, payload.email)
    if user is not None and user.password_hash is not None:
        db.query(AuthChallenge).filter(
            AuthChallenge.user_id == user.id,
            AuthChallenge.purpose == "password_reset",
            AuthChallenge.consumed_at.is_(None),
        ).delete()
        token = generate_token()
        db.add(
            AuthChallenge(
                user_id=user.id,
                purpose="password_reset",
                token_hash=hash_lookup_value(token),
                expires_at=utcnow() + timedelta(seconds=settings.auth_reset_password_ttl_seconds),
            )
        )
        db.commit()
        link = f"{settings.frontend_base_url.rstrip('/')}/reset-password?token={token}"
        try:
            send_email(user.email, "Reset your Proofline password", password_reset_email_body(user.name, link))
        except EmailDeliveryError as exc:
            raise HTTPException(status_code=503, detail="could not send reset email, please try again shortly") from exc
    # Always the same response, whether or not an account exists for this
    # email -- avoids leaking which emails are registered.
    return {"message": "If an account exists for that email, a reset link has been sent."}


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest, request: Request, db: Session = Depends(get_db)):
    _rate_limit(request, "reset-password")
    _check_password_strength(payload.password, payload.confirm_password)

    challenge = (
        db.query(AuthChallenge)
        .filter(
            AuthChallenge.purpose == "password_reset",
            AuthChallenge.token_hash == hash_lookup_value(payload.token),
            AuthChallenge.consumed_at.is_(None),
        )
        .first()
    )
    if challenge is None or challenge.expires_at < utcnow():
        raise HTTPException(status_code=400, detail="invalid or expired reset link")
    user = db.get(User, challenge.user_id)
    if user is None:
        raise HTTPException(status_code=400, detail="invalid or expired reset link")

    user.password_hash = hash_password(payload.password)
    user.updated_at = utcnow()
    # A password reset is exactly the moment a session token might be
    # compromised (e.g. the reset was triggered because the account was
    # taken over) -- revoke every session issued before this point, the
    # same way logout() does, rather than leaving an attacker's existing
    # session token valid after the password that would otherwise stop
    # them has just been changed.
    user.token_version += 1
    challenge.consumed_at = utcnow()
    db.commit()
    return {"message": "Password has been reset. You can now log in."}
