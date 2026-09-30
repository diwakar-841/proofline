"""Provider-neutral model router with retries, fallback, and local degraded mode."""
from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from app.config import settings
from app.observability.metrics import observe_llm_call

# Every agent that calls into this router (general.py, writer.py,
# structured_query.py, predict_agent.py, retriever.py, grader.py,
# arbiter.py) catches LLMUnavailable/LLMProviderError and fails closed --
# a degraded canned answer or an empty fallback -- without importing
# `logging` or logging anything itself (by design: none of them should
# know or care whether a failure is worth an operator's attention, only
# whether *this turn* can proceed). That leaves this module the one place
# that sees every attempt against every provider, so it's also the one
# place that can log *why* a turn ended up degraded. Before this, a
# provider outage was completely invisible in the application log -- the
# only trace of it was the user-facing "AI provider is temporarily
# unavailable" text, with the actual reason (rate limit, bad model name,
# expired key, timeout, ...) discarded the moment LLMUnavailable's caller
# caught it.
logger = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """Raised when a configured provider cannot serve a request."""


class LLMProviderError(LLMUnavailable):
    """Provider response with enough metadata for the retry policy."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class ModelCall:
    text: str
    provider: str
    model: str
    latency_ms: float
    degraded: bool = False


class _Circuit:
    """Per-provider failure counter and breaker state.

    FastAPI runs synchronous route handlers (every REST chat request, and
    every /ws/chat turn) in a thread pool, and every one of those threads
    shares this same object through ModelRouter's module-level singleton
    (see `_router` below). The previous version of this class mutated
    `failures`/`open_until` with no locking at all, so two concurrent
    requests hitting the same provider could race on incrementing
    `failures` (a classic lost-update: both threads read the same starting
    value before either writes back), silently under-counting failures and
    making the breaker trip later than `llm_circuit_breaker_failures`
    promises -- or, in the other direction, corrupt `open_until` into a
    value that never elapses. Each method now takes this circuit's own lock
    for its full body, which is cheap (no network I/O happens while held)
    and keeps the fix local to this class instead of serializing unrelated
    provider calls against each other.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.failures = 0
        self.open_until = 0.0
        # Remembered so a tripped breaker can still explain *why* it tripped,
        # instead of every short-circuited call reporting the same generic
        # "no provider configured" message regardless of the real cause.
        self.last_error: str = ""

    def allow(self) -> bool:
        with self._lock:
            return time.monotonic() >= self.open_until

    def success(self) -> None:
        with self._lock:
            self.failures = 0
            self.open_until = 0.0

    def failure(self, reason: str = "") -> None:
        with self._lock:
            self.failures += 1
            if reason:
                self.last_error = reason
            if self.failures >= settings.llm_circuit_breaker_failures:
                self.open_until = time.monotonic() + settings.llm_circuit_breaker_seconds

    def status(self) -> str:
        with self._lock:
            remaining = max(0.0, self.open_until - time.monotonic())
            if remaining:
                detail = f" (last error: {self.last_error})" if self.last_error else ""
                return f"circuit open for {remaining:.0f}s after repeated failures{detail}"
            return self.last_error or "unavailable"


class ModelRouter:
    def __init__(self) -> None:
        self._circuits: dict[tuple[str, str], _Circuit] = {}
        self._lock = threading.Lock()

    def _circuit_for(self, provider: str, role: str) -> _Circuit:
        # Keyed by (provider, role), not provider alone. A single knowledge-
        # base/hybrid turn fans out many concurrent "critic" (grading) and
        # "planner" (query rewrite) calls alongside the "generator" call --
        # see agents/grader.py and agents/retriever.py. When every role
        # shared one breaker per provider, a burst of failures from that
        # grading/planning fan-out (e.g. a free-tier rate limit) could trip
        # the breaker and then block a completely unrelated "generator"
        # call -- including one from a different chat turn in General or
        # Hybrid mode that never touched the failing calls itself -- for
        # the full `llm_circuit_breaker_seconds` window, surfacing as a
        # spurious "server error" for a request that had nothing wrong
        # with it. Giving each role its own failure budget per provider
        # keeps one role's outage from taking down another's.
        #
        # Only the get-or-create step needs the router-level lock; the
        # returned _Circuit protects its own fields from here on, so this
        # never holds a lock across a network call.
        with self._lock:
            return self._circuits.setdefault((provider, role), _Circuit())

    def _configured(self, provider: str) -> bool:
        _, key, _ = settings.provider_config(provider)
        return bool(key)

    def _providers(self, role: str) -> list[str]:
        override = {
            "planner": settings.planner_provider,
            "generator": settings.generator_provider,
            "critic": settings.critic_provider,
            "validator": settings.validator_provider,
        }.get(role, "")
        requested = override or settings.llm_provider
        if requested != "auto":
            return [requested]
        # Keep the order deterministic so traces are reproducible, but allow
        # each role to fail over to a different vendor. This is intentionally
        # provider-neutral: the same app can use a fast planner, a strong
        # generator, and an independent validator.
        configured = [p for p in ("openai", "anthropic", "gemini") if self._configured(p)]
        return configured or ["local"]

    def call(self, role: str, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 8192) -> ModelCall:
        last_error: Exception | None = None
        # Per-provider human-readable reasons, collected even for providers
        # skipped outright because their breaker was already open -- so the
        # final error always reflects a real cause instead of going blank
        # whenever every attempt this call made was skipped, not failed.
        reasons: list[str] = []
        for provider in self._providers(role):
            if provider == "local":
                # "local" is the built-in extractive fallback, not a remote
                # provider: it is served by the fallback branch below. Treating
                # it as one made every call in the documented no-API-key mode
                # "fail" three times, sleeping ~3s and polluting the metrics.
                continue
            circuit = self._circuit_for(provider, role)
            if not circuit.allow():
                reasons.append(f"{provider}: {circuit.status()}")
                logger.info("LLM call skipped role=%s provider=%s: %s", role, provider, circuit.status())
                continue
            for attempt in range(settings.llm_max_attempts):
                started = time.perf_counter()
                try:
                    text, model = self._call_provider(provider, system, user, json_mode=json_mode, max_tokens=max_tokens)
                    circuit.success()
                    elapsed = time.perf_counter() - started
                    observe_llm_call(role, provider, "success", elapsed)
                    return ModelCall(text=text, provider=provider, model=model, latency_ms=round(elapsed * 1000, 2))
                except Exception as exc:
                    observe_llm_call(role, provider, "error", time.perf_counter() - started)
                    reason = f"{type(exc).__name__}: {exc}"
                    # Invalid model names, credentials, and request payloads
                    # will not be fixed by retrying. In particular, retrying a
                    # 404 three times used to trip the breaker and hide the
                    # useful Google error behind "circuit open".
                    retryable = not isinstance(exc, LLMProviderError) or exc.retryable
                    if retryable:
                        circuit.failure(reason)
                    last_error = exc
                    reasons.append(f"{provider}: {reason}")
                    # This is the only place the *actual* provider error
                    # (rate limit, bad model name, expired key, timeout,
                    # malformed request, ...) is ever recorded anywhere --
                    # every caller of ModelRouter.call() catches
                    # LLMUnavailable/LLMProviderError and replaces it with a
                    # generic degraded answer, so without this log line the
                    # real reason is gone the moment this except block ends.
                    logger.warning(
                        "LLM call failed role=%s provider=%s attempt=%d/%d retryable=%s: %s",
                        role, provider, attempt + 1, settings.llm_max_attempts, retryable, reason,
                    )
                    if retryable and attempt + 1 < settings.llm_max_attempts:
                        time.sleep(min(2 ** attempt, 4))
                    if not retryable or not circuit.allow():
                        break
        # Auto mode is explicitly fail-soft: a provider outage must not turn
        # every answer into a 500. Explicit provider selection remains strict
        # so misconfiguration is visible in staging/production.
        if "local" in self._providers(role) or settings.llm_provider == "auto":
            logger.warning(
                "LLM role=%s falling back to local degraded mode after every configured provider failed: %s",
                role, "; ".join(reasons) or "no reasons recorded",
            )
            return ModelCall(
                text=_local_response(system, user, json_mode=json_mode),
                provider="local",
                model="extractive-v1",
                latency_ms=0,
                degraded=True,
            )
        message = "; ".join(reasons) or str(last_error or "No LLM provider is configured")
        logger.warning("LLM role=%s unavailable, no local fallback configured: %s", role, message)
        raise LLMUnavailable(message)

    def stream(
        self, role: str, system: str, user: str, *, on_token: Callable[[str], None], max_tokens: int = 8192
    ) -> ModelCall:
        """Token-by-token variant of call() for the writer role (see
        agents/writer.py). Provider fan-out/circuit-breaker semantics are
        the same, with one deliberate difference: once any chunk has
        already been handed to `on_token` for a given provider attempt
        (i.e. already sent over the websocket and visible to the user),
        this does NOT fail over to a different provider on a later error --
        switching mid-stream would mean either duplicating or contradicting
        text the client already rendered. Instead it returns whatever was
        streamed so far as a degraded ModelCall, the same fail-soft
        contract every other agent in this pipeline follows for provider
        outages.
        """
        last_error: Exception | None = None
        reasons: list[str] = []
        for provider in self._providers(role):
            if provider == "local":
                continue  # served by the fallback branch below, see call()
            circuit = self._circuit_for(provider, role)
            if not circuit.allow():
                reasons.append(f"{provider}: {circuit.status()}")
                logger.info("LLM stream skipped role=%s provider=%s: %s", role, provider, circuit.status())
                continue
            started = time.perf_counter()
            buffer: list[str] = []
            emitted_any = False

            def _sink(chunk: str) -> None:
                nonlocal emitted_any
                if not chunk:
                    return
                emitted_any = True
                buffer.append(chunk)
                on_token(chunk)

            try:
                model = self._stream_provider(provider, system, user, max_tokens=max_tokens, on_token=_sink)
                circuit.success()
                elapsed = time.perf_counter() - started
                observe_llm_call(role, provider, "success", elapsed)
                return ModelCall(text="".join(buffer), provider=provider, model=model, latency_ms=round(elapsed * 1000, 2))
            except Exception as exc:
                observe_llm_call(role, provider, "error", time.perf_counter() - started)
                reason = f"{type(exc).__name__}: {exc}"
                retryable = not isinstance(exc, LLMProviderError) or exc.retryable
                if retryable:
                    circuit.failure(reason)
                last_error = exc
                reasons.append(f"{provider}: {reason}")
                # Same reasoning as call() above -- this is the only record
                # of the actual failure; stream()'s callers (WriterAgent)
                # catch LLMUnavailable and discard it too.
                logger.warning(
                    "LLM stream failed role=%s provider=%s emitted_any=%s retryable=%s: %s",
                    role, provider, emitted_any, retryable, reason,
                )
                if emitted_any:
                    return ModelCall(
                        text="".join(buffer),
                        provider=provider,
                        model="partial-stream",
                        latency_ms=round((time.perf_counter() - started) * 1000, 2),
                        degraded=True,
                    )
                # Nothing reached the caller yet for this provider -- safe
                # to fail over to the next one, same as call() above.
        if "local" in self._providers(role) or settings.llm_provider == "auto":
            logger.warning(
                "LLM role=%s falling back to local degraded streaming mode after every configured provider failed: %s",
                role, "; ".join(reasons) or "no reasons recorded",
            )
            text = _local_response(system, user, json_mode=False)
            for chunk in _chunk_words(text):
                on_token(chunk)
            return ModelCall(text=text, provider="local", model="extractive-v1", latency_ms=0, degraded=True)
        message = "; ".join(reasons) or str(last_error or "No LLM provider is configured")
        logger.warning("LLM role=%s unavailable (stream), no local fallback configured: %s", role, message)
        raise LLMUnavailable(message)

    def _stream_provider(
        self, provider: str, system: str, user: str, *, max_tokens: int, on_token: Callable[[str], None]
    ) -> str:
        base_url, api_key, model = settings.provider_config(provider)
        if not api_key:
            raise LLMUnavailable(f"{provider} is not configured")
        if provider == "openai":
            return _openai_stream(base_url, api_key, model, system, user, max_tokens, on_token)
        if provider == "anthropic":
            return _anthropic_stream(base_url, api_key, model, system, user, max_tokens, on_token)
        if provider == "gemini":
            # No streaming endpoint wired up for Gemini yet (it needs a
            # different path -- streamGenerateContent -- and a different
            # SSE-ish framing than OpenAI/Anthropic's). Falling back to the
            # existing non-streaming call and re-emitting its result in
            # word-sized pieces keeps the on_token contract honest (the
            # caller still sees incremental chunks) without pretending this
            # is real token-level provider streaming.
            text, used_model = _gemini_call(base_url, api_key, model, system, user, max_tokens)
            for chunk in _chunk_words(text):
                on_token(chunk)
            return used_model
        raise LLMUnavailable(f"Unsupported provider: {provider}")

    def _call_provider(self, provider: str, system: str, user: str, *, json_mode: bool, max_tokens: int) -> tuple[str, str]:
        base_url, api_key, model = settings.provider_config(provider)
        if not api_key:
            raise LLMUnavailable(f"{provider} is not configured")
        if provider == "openai":
            return _openai_call(base_url, api_key, model, system, user, json_mode, max_tokens)
        if provider == "anthropic":
            return _anthropic_call(base_url, api_key, model, system, user, max_tokens)
        if provider == "gemini":
            return _gemini_call(base_url, api_key, model, system, user, max_tokens)
        raise LLMUnavailable(f"Unsupported provider: {provider}")


def _client() -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=10))


def _openai_call(base_url: str, api_key: str, model: str, system: str, user: str, json_mode: bool, max_tokens: int) -> tuple[str, str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    with _client() as client:
        response = client.post(f"{base_url.rstrip('/')}/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=payload)
        _raise_provider_response(response)
        data = response.json()
    return data["choices"][0]["message"]["content"], data.get("model", model)


def _anthropic_call(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int) -> tuple[str, str]:
    with _client() as client:
        response = client.post(
            f"{base_url.rstrip('/')}/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": model, "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": user}]},
        )
        _raise_provider_response(response)
        data = response.json()
    return "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"), data.get("model", model)


def _gemini_call(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int) -> tuple[str, str]:
    # Accept both "gemini-..." and "models/gemini-..." in .env. The REST
    # path already adds the models/ prefix.
    requested_model = model.removeprefix("models/").strip()
    fallback_model = settings.gemini_fallback_model.removeprefix("models/").strip()
    candidates = [requested_model]
    if fallback_model and fallback_model != requested_model:
        candidates.append(fallback_model)

    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    with _client() as client:
        for index, candidate_model in enumerate(candidates):
            # The key goes in a header, not `?key=`: httpx logs every request URL
            # at INFO, which wrote the API key into the application log.
            response = client.post(
                f"{base_url.rstrip('/')}/models/{candidate_model}:generateContent",
                headers={"x-goog-api-key": api_key},
                json=payload,
            )
            if response.status_code == 404 and index + 1 < len(candidates):
                # A model can disappear from an account without the API key
                # itself being invalid. Try the known-good fallback once.
                continue
            _raise_provider_response(response)
            data = response.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
            if not text.strip():
                finish_reason = data.get("candidates", [{}])[0].get("finishReason", "unknown")
                raise LLMProviderError(
                    f"Gemini returned no text (finish reason: {finish_reason})",
                    retryable=False,
                )
            return text, data.get("modelVersion", candidate_model)
    raise LLMProviderError("Gemini did not return a response", retryable=True)


def _openai_stream(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int, on_token) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    used_model = model
    with _client() as client:
        with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=payload
        ) as response:
            if response.status_code >= 400:
                response.read()
                _raise_provider_response(response)
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                used_model = event.get("model", used_model)
                choices = event.get("choices") or []
                if not choices:
                    continue
                text_piece = (choices[0].get("delta") or {}).get("content")
                if text_piece:
                    on_token(text_piece)
    return used_model


def _anthropic_stream(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int, on_token) -> str:
    used_model = model
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "stream": True,
    }
    with _client() as client:
        with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json=payload,
        ) as response:
            if response.status_code >= 400:
                response.read()
                _raise_provider_response(response)
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if not data_str:
                    continue
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                event_type = event.get("type")
                if event_type == "message_start":
                    used_model = (event.get("message") or {}).get("model", used_model)
                elif event_type == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        text_piece = delta.get("text", "")
                        if text_piece:
                            on_token(text_piece)
    return used_model


def _chunk_words(text: str, words_per_chunk: int = 3):
    """Split `text` into pieces that concatenate back to it exactly (no
    dropped/added whitespace), grouped a few words at a time. Used to give
    non-streaming paths (Gemini, the local degraded-mode fallback) the same
    on_token contract as real provider streaming, without claiming a
    token-level guarantee those paths don't actually have."""
    tokens = re.findall(r"\S+\s*", text)
    for start in range(0, len(tokens), words_per_chunk):
        yield "".join(tokens[start : start + words_per_chunk])


def _raise_provider_response(response: httpx.Response) -> None:
    """Turn provider errors into safe, actionable messages without leaking keys."""
    if response.is_success:
        return
    message = ""
    try:
        body = response.json()
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            message = str(error.get("message") or "")
        elif isinstance(error, str):  # some gateways return {"error": "text"}
            message = error
    except ValueError:
        message = ""
    message = message[:300]
    detail = f": {message}" if message else ""
    retryable = response.status_code == 429 or response.status_code >= 500 or response.status_code in {408, 409}
    raise LLMProviderError(
        f"provider HTTP {response.status_code}{detail}",
        retryable=retryable,
    )


def _local_response(system: str, user: str, *, json_mode: bool) -> str:
    """Deterministic fallback for smoke tests and no-key local installs."""
    if json_mode:
        if "rewritten_query" in system.lower():
            question = user.split("Original query:", 1)[-1].splitlines()[0].strip()
            return json.dumps({"rewritten_query": question})
        if "grounded" in system.lower() and "drafted answer" in user.lower():
            has_context = "Context:" in user and "[1]" in user
            return json.dumps({
                "grounded": False,
                "relevant": bool(has_context),
                "score": 0.5 if has_context else 0.0,
                "reason": "local mode cannot independently verify claims",
                "claims": [],
            })
        return json.dumps({"relevant": True, "score": 0.75, "reason": "local lexical fallback"})
    passages = re.findall(r"\[\d+\][^\n]*\s(.+)", user)
    if passages:
        return f"Local mode found supporting context: {passages[0][:500]} [1]"
    return "No configured model is available. Configure an LLM provider to generate a verified answer."


_router = ModelRouter()
# Thread-local, not a plain module global. FastAPI serves every synchronous
# route handler (the REST chat endpoint and each /ws/chat turn) from a
# thread pool, so concurrent requests were previously reading and writing
# the same global `_last_call` from different threads at the same time.
# Two requests landing back-to-back could each see the *other* request's
# provider/model/latency in their own trace (last_model_call() has no way
# to tell whose call it's reporting once the global has been overwritten).
# This bug was latent rather than theoretical: agents/grader.py's
# grade_documents() now grades multiple passages concurrently on purpose
# (see agents/grader.py), which makes the same race trivially reproducible
# *within a single request* too, not just across requests. Thread-local
# storage gives every thread -- and therefore every concurrently-graded
# passage -- its own slot, so each caller's last_model_call() can only ever
# see the result of its own most recent call.
_local = threading.local()


def _remember(result: ModelCall) -> ModelCall:
    _local.last_call = result
    return result


def call_json(system: str, user: str, max_tokens: int = 8192, *, role: str = "critic") -> dict:
    result = _remember(_router.call(role, system, user, json_mode=True, max_tokens=max_tokens))
    cleaned = _extract_json(result.text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMUnavailable(f"{result.provider} returned invalid JSON: {exc}") from exc


def call_text(system: str, user: str, max_tokens: int = 8192, *, role: str = "generator") -> str:
    return _remember(_router.call(role, system, user, max_tokens=max_tokens)).text


# Set by the websocket handler for the duration of one turn's graph
# invocation (see api/websocket.py), read by agents/writer.py to decide
# whether to stream tokens live or just call the model normally. A
# contextvar rather than a thread-local: it needs to propagate correctly
# into the worker thread the graph now runs in via asyncio.to_thread (which
# copies the current context), and REST's /api/chat never sets it, so
# call_text() above stays the only path that endpoint ever takes -- nothing
# about the REST response shape changes.
_token_sink: contextvars.ContextVar[Callable[[str, str], None] | None] = contextvars.ContextVar(
    "token_sink", default=None
)


def set_token_sink(sink: Callable[[str, str], None]) -> contextvars.Token:
    return _token_sink.set(sink)


def reset_token_sink(token: contextvars.Token) -> None:
    _token_sink.reset(token)


def get_token_sink() -> Callable[[str, str], None] | None:
    return _token_sink.get()


def stream_text(
    system: str, user: str, max_tokens: int = 8192, *, role: str = "generator", on_token: Callable[[str], None]
) -> ModelCall:
    return _remember(_router.stream(role, system, user, on_token=on_token, max_tokens=max_tokens))


def last_model_call() -> dict[str, Any]:
    """Return safe, non-secret metadata for the *calling thread's* most
    recent routed call (see the `_local` docstring above)."""
    last_call: ModelCall | None = getattr(_local, "last_call", None)
    if last_call is None:
        return {}
    return {
        "provider": last_call.provider,
        "model": last_call.model,
        "latency_ms": last_call.latency_ms,
        "degraded": last_call.degraded,
    }


def _extract_json(text: str) -> str:
    """Accept fenced JSON and prose-wrapped JSON without weakening validation."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def model_status() -> dict[str, Any]:
    providers = {}
    for provider in ("openai", "anthropic", "gemini"):
        base, key, model = settings.provider_config(provider)
        providers[provider] = {"configured": bool(key), "base_url": base, "model": model}
    return {
        "mode": settings.llm_provider,
        "providers": providers,
        "local_fallback": True,
        "role_routing": {
            "planner": settings.planner_provider or "auto",
            "generator": settings.generator_provider or "auto",
            "critic": settings.critic_provider or "auto",
            "validator": settings.validator_provider or "auto",
        },
    }