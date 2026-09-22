"""Outbound transactional email (verification codes/links, password reset).

Uses stdlib smtplib/email -- no extra dependency to build on Termux. When
SMTP_HOST isn't configured (the local/dev default), the message is written
to the application log instead of actually being sent, so the register ->
verify -> set-password and forgot-password -> reset flows can be exercised
end-to-end without standing up a mail server.
"""
from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage

from app.config import settings

logger = logging.getLogger("app.email")


class EmailDeliveryError(Exception):
    """Raised when SMTP is configured but the message could not be sent."""


def send_email(to_email: str, subject: str, body_text: str) -> None:
    if not settings.smtp_host.strip():
        logger.info("dev-mode email (SMTP_HOST not set) to=%s subject=%r\n%s", to_email, subject, body_text)
        return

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
        logger.warning("email delivery failed to=%s subject=%r: %s", to_email, subject, exc)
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
