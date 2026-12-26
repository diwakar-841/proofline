import logging
import smtplib

import httpx
import pytest

from app.core import email as email_module
from app.core.email import EmailDeliveryError, send_email


@pytest.fixture(autouse=True)
def _no_provider(monkeypatch):
    monkeypatch.setattr(email_module.settings, "resend_api_key", "")
    monkeypatch.setattr(email_module.settings, "smtp_host", "")
    monkeypatch.setattr(email_module.settings, "smtp_username", "")
    monkeypatch.setattr(email_module.settings, "smtp_password", "")
    monkeypatch.setattr(email_module.settings, "smtp_use_tls", True)


def test_no_provider_logs_the_message_instead_of_sending(caplog):
    with caplog.at_level(logging.INFO, logger="app.email"):
        send_email("a@example.com", "Hello", "your code is 123456")

    assert "dev-mode email" in caplog.text
    assert "123456" in caplog.text


def test_resend_is_used_when_api_key_is_set(monkeypatch):
    monkeypatch.setattr(email_module.settings, "resend_api_key", "re_test_key")
    monkeypatch.setattr(email_module.settings, "smtp_host", "smtp.example.com")
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json, headers))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(email_module.httpx, "post", fake_post)

    send_email("a@example.com", "Hello", "body")

    assert len(calls) == 1
    url, payload, headers = calls[0]
    assert url == email_module.RESEND_API_URL
    assert payload["to"] == ["a@example.com"]
    assert payload["subject"] == "Hello"
    assert payload["text"] == "body"
    assert headers["Authorization"] == "Bearer re_test_key"


def test_resend_http_error_raises_delivery_error(monkeypatch):
    monkeypatch.setattr(email_module.settings, "resend_api_key", "re_test_key")

    def fake_post(url, json=None, headers=None, timeout=None):
        return httpx.Response(422, text="bad sender", request=httpx.Request("POST", url))

    monkeypatch.setattr(email_module.httpx, "post", fake_post)

    with pytest.raises(EmailDeliveryError, match="bad sender"):
        send_email("a@example.com", "Hello", "body")


def test_resend_network_error_raises_delivery_error(monkeypatch):
    monkeypatch.setattr(email_module.settings, "resend_api_key", "re_test_key")

    def fake_post(url, json=None, headers=None, timeout=None):
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(email_module.httpx, "post", fake_post)

    with pytest.raises(EmailDeliveryError, match="network down"):
        send_email("a@example.com", "Hello", "body")


class _FakeSMTP:
    instances: list["_FakeSMTP"] = []

    def __init__(self, host, port, timeout=None):
        self.host = host
        self.port = port
        self.started_tls = False
        self.logged_in = None
        self.sent = []
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        self.started_tls = True

    def login(self, username, password):
        self.logged_in = (username, password)

    def send_message(self, message):
        self.sent.append(message)


def test_smtp_is_used_with_starttls_and_login(monkeypatch):
    _FakeSMTP.instances = []
    monkeypatch.setattr(email_module.settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(email_module.settings, "smtp_port", 587)
    monkeypatch.setattr(email_module.settings, "smtp_username", "user")
    monkeypatch.setattr(email_module.settings, "smtp_password", "secret")
    monkeypatch.setattr(email_module.smtplib, "SMTP", _FakeSMTP)

    send_email("a@example.com", "Hello", "body")

    (server,) = _FakeSMTP.instances
    assert (server.host, server.port) == ("smtp.example.com", 587)
    assert server.started_tls is True
    assert server.logged_in == ("user", "secret")
    assert server.sent[0]["To"] == "a@example.com"
    assert server.sent[0]["Subject"] == "Hello"


def test_smtp_without_tls_or_login_skips_both(monkeypatch):
    _FakeSMTP.instances = []
    monkeypatch.setattr(email_module.settings, "smtp_host", "localhost")
    monkeypatch.setattr(email_module.settings, "smtp_use_tls", False)
    monkeypatch.setattr(email_module.smtplib, "SMTP", _FakeSMTP)

    send_email("a@example.com", "Hello", "body")

    (server,) = _FakeSMTP.instances
    assert server.started_tls is False
    assert server.logged_in is None
    assert len(server.sent) == 1


@pytest.mark.parametrize("error", [smtplib.SMTPException("rejected"), OSError("unreachable")])
def test_smtp_failure_raises_delivery_error(monkeypatch, error):
    class _Broken(_FakeSMTP):
        def send_message(self, message):
            raise error

    monkeypatch.setattr(email_module.settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(email_module.smtplib, "SMTP", _Broken)

    with pytest.raises(EmailDeliveryError):
        send_email("a@example.com", "Hello", "body")


def test_email_bodies_contain_the_code_and_the_link():
    body = email_module.verification_email_body("Di", "654321", "https://app.example/verify?token=abc")
    assert "654321" in body and "https://app.example/verify?token=abc" in body and "Hi Di" in body

    reset = email_module.password_reset_email_body("Di", "https://app.example/reset?token=xyz")
    assert "https://app.example/reset?token=xyz" in reset and "Hi Di" in reset
