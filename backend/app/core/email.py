"""Outbound transactional email (verification codes/links, password reset).

Tries, in order:
  1. Resend (HTTPS API) -- works on hosts that block outbound SMTP entirely
     (e.g. Railway's Free/Hobby tiers block ports 25/465/587 outright, so
     smtplib fails there with "Network is unreachable" regardless of
     credentials). Set RESEND_API_KEY to use this path.
  2. stdlib smtplib/email -- no extra dependency, good for Termux/local mail
     relays that do allow SMTP egress. Set SMTP_HOST to use this path.
  3. If neither is configured (the local/dev default), the message is
     written to the application log instead of actually being sent, so the
     register -> verify -> set-password and forgot-password -> reset flows
     can be exercised end-to-end without standing up either.
"""
from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage

import httpx

from app.config import settings

logger = logging.getLogger("app.email")

RESEND_API_URL = "https://api.resend.com/emails"


class EmailDeliveryError(Exception):
    """Raised when a provider is configured but the message could not be sent."""


def send_email(to_email: str, subject: str, body_text: str) -> None:
    if settings.resend_api_key.strip():
        _send_via_resend(to_email, subject, body_text)
        return
    if settings.smtp_host.strip():
        _send_via_smtp(to_email, subject, body_text)
        return
    logger.info("dev-mode email (no email provider configured) to=%s subject=%r\n%s", to_email, subject, body_text)


def _send_via_resend(to_email: str, subject: str, body_text: str) -> None:
    payload = {
        "from": settings.smtp_from_email,
        "to": [to_email],
        "subject": subject,
        "text": body_text,
    }
    headers = {"Authorization": f"Bearer {settings.resend_api_key}"}
    try:
        response = httpx.post(RESEND_API_URL, json=payload, headers=headers, timeout=10)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        detail = exc.response.text if isinstance(exc, httpx.HTTPStatusError) else str(exc)
        logger.warning("resend email delivery failed to=%s subject=%r: %s", to_email, subject, detail)
        raise EmailDeliveryError(detail) from exc


def _send_via_smtp(to_email: str, subject: str, body_text: str) -> None:
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings.smtp_from_email
    message["To"] = to_email
    message.set_content(body_text)

    try:
        if settings.smtp_use_tls:
            context = ssl.create_default_context()
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as server:
                server.starttls(context=context)
                if settings.smtp_username:
                    server.login(settings.smtp_username, settings.smtp_password)
                server.send_message(message)
        else:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as server:
                if settings.smtp_username:
                    server.login(settings.smtp_username, settings.smtp_password)
                server.send_message(message)
    except (smtplib.SMTPException, OSError) as exc:
        logger.warning("smtp email delivery failed to=%s subject=%r: %s", to_email, subject, exc)
        raise EmailDeliveryError(str(exc)) from exc


def verification_email_body(name: str, otp: str, verify_link: str) -> str:
    return (
        f"Hi {name},\n\n"
        f"Your Proofline verification code is: {otp}\n"
        f"This code expires in {settings.auth_otp_ttl_seconds // 60} minutes.\n\n"
        f"Alternatively, you can verify by opening this link:\n{verify_link}\n\n"
        f"If you didn't request this, you can ignore this email."
    )


def password_reset_email_body(name: str, reset_link: str) -> str:
    return (
        f"Hi {name},\n\n"
        f"We received a request to reset your Proofline password. Open this "
        f"link to choose a new one:\n{reset_link}\n\n"
        f"This link expires in {settings.auth_reset_password_ttl_seconds // 60} minutes. "
        f"If you didn't request this, you can ignore this email -- your "
        f"password won't be changed."
    )
