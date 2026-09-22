"""Tests for the model router's provider handling (app/agents/llm.py)."""

import pytest

from app.agents import llm
from app.agents.llm import LLMProviderError, ModelRouter
from app.config import settings


class _Resp:
    """Just enough of httpx.Response for the code under test."""

    def __init__(self, status_code=200, body=None, text_body=None):
        self.status_code = status_code
        self._body = body
        self.is_success = 200 <= status_code < 300

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class _FakeClient:
    def __init__(self, responder):
        self._responder = responder
        self.requests = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        return self._responder(url, kwargs)


def _no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))
    return slept


# --- the "local" pseudo-provider ---


@pytest.mark.parametrize("configured", ["local", "auto"])
def test_local_mode_answers_immediately_without_retrying_a_fake_provider(monkeypatch, configured):
    monkeypatch.setattr(settings, "llm_provider", configured)
    for name in ("planner_provider", "generator_provider", "critic_provider", "validator_provider"):
        monkeypatch.setattr(settings, name, "")
    for key in ("openai_api_key", "anthropic_api_key", "gemini_api_key"):
        monkeypatch.setattr(settings, key, "")
    for key in (
        "ai_integrations_openai_api_key",
        "ai_integrations_anthropic_api_key",
        "ai_integrations_gemini_api_key",
    ):
        monkeypatch.setattr(settings, key, "")
    slept = _no_sleep(monkeypatch)
    router = ModelRouter()

    result = router.call("critic", "system", "user", json_mode=False)

    assert result.provider == "local" and result.degraded is True
    # It used to "call" a provider named local, fail, sleep 1s + 2s and retry.
    assert slept == []


def test_local_mode_streaming_also_skips_the_fake_provider(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "local")
    monkeypatch.setattr(settings, "generator_provider", "")
    chunks = []
    result = ModelRouter().stream("generator", "system", "user", on_token=chunks.append)
    assert result.provider == "local"
    assert "".join(chunks) == result.text


# --- error classification: bad credentials must not be retried ---


@pytest.mark.parametrize("call_name", ["_openai_call", "_anthropic_call"])
def test_auth_failure_is_reported_as_non_retryable(monkeypatch, call_name):
    client = _FakeClient(lambda url, kw: _Resp(401, {"error": {"message": "bad key"}}))
    monkeypatch.setattr(llm, "_client", lambda: client)
    fn = getattr(llm, call_name)
    args = ("https://x.test", "k", "m", "sys", "usr", 100) if call_name == "_anthropic_call" else ("https://x.test", "k", "m", "sys", "usr", False, 100)
    with pytest.raises(LLMProviderError) as excinfo:
        fn(*args)
    assert excinfo.value.retryable is False
    assert "401" in str(excinfo.value) and "bad key" in str(excinfo.value)


def test_rate_limit_and_server_errors_are_retryable(monkeypatch):
    for status in (429, 500, 503):
        client = _FakeClient(lambda url, kw, s=status: _Resp(s, {"error": {"message": "slow down"}}))
        monkeypatch.setattr(llm, "_client", lambda c=client: c)
        with pytest.raises(LLMProviderError) as excinfo:
            llm._openai_call("https://x.test", "k", "m", "sys", "usr", False, 100)
        assert excinfo.value.retryable is True


def test_router_does_not_retry_or_trip_the_breaker_on_a_bad_api_key(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "generator_provider", "")
    monkeypatch.setattr(settings, "openai_api_key", "sk-bad")
    monkeypatch.setattr(settings, "ai_integrations_openai_api_key", "")
    slept = _no_sleep(monkeypatch)
    calls = []

    def responder(url, kw):
        calls.append(url)
        return _Resp(401, {"error": {"message": "Incorrect API key"}})

    monkeypatch.setattr(llm, "_client", lambda: _FakeClient(responder))
    router = ModelRouter()
    with pytest.raises(llm.LLMUnavailable):
        router.call("generator", "s", "u")
    assert len(calls) == 1 and slept == []
    assert router._circuit_for("openai", "generator").allow() is True  # breaker untouched


@pytest.mark.parametrize(
    "body",
    [{"error": "plain string"}, ["not", "a", "dict"], {"error": {"message": "x" * 1000}}, None, {"error": None}],
)
def test_error_body_parsing_never_raises_and_bounds_the_message(body):
    with pytest.raises(LLMProviderError) as excinfo:
        llm._raise_provider_response(_Resp(400, body))
    assert len(str(excinfo.value)) < 400


# --- credentials never travel in a URL ---


def test_gemini_api_key_is_sent_in_a_header_not_the_url(monkeypatch):
    ok = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}], "modelVersion": "g-1"}
    client = _FakeClient(lambda url, kw: _Resp(200, ok))
    monkeypatch.setattr(llm, "_client", lambda: client)
    text, _ = llm._gemini_call("https://g.test/v1beta", "SECRET-KEY", "gemini-x", "sys", "usr", 100)
    assert text == "hi"
    url, kwargs = client.requests[0]
    assert "SECRET-KEY" not in url and "key=" not in url
    assert "params" not in kwargs
    assert kwargs["headers"]["x-goog-api-key"] == "SECRET-KEY"
