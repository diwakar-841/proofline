"""Prometheus instrumentation for the RAG service.

Kept as a thin, optional layer: importing this module never raises, even if
`prometheus_client` isn't installed (see requirements-observability.txt),
and every `observe_*` call is a safe no-op in that case. This matches the
project's existing pattern of optional ML/vector-store extras degrading
gracefully (see rag/embeddings.py, rag/vector_store.py) rather than making
an optional capability a hard dependency of the whole app.
"""
from __future__ import annotations

try:
    from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest
except ImportError:  # pragma: no cover - optional dependency
    CONTENT_TYPE_LATEST = "text/plain; charset=utf-8"
    REGISTRY = None
    Counter = None
    Histogram = None

    def generate_latest() -> bytes:  # type: ignore[misc]
        return b""


def _counter(name: str, doc: str, labelnames: tuple[str, ...] = ()):
    if Counter is None:
        return None
    try:
        return Counter(name, doc, labelnames)
    except ValueError:
        # Already registered under this name -- happens when a test runner
        # reloads this module within the same process. Reuse the existing
        # collector rather than crash the app over an observability nicety.
        return REGISTRY._names_to_collectors.get(name)  # type: ignore[union-attr]


def _histogram(name: str, doc: str, labelnames: tuple[str, ...] = ()):
    if Histogram is None:
        return None
    try:
        return Histogram(name, doc, labelnames)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)  # type: ignore[union-attr]


HTTP_REQUEST_DURATION = _histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ("method", "path", "status"),
)

LLM_CALLS = _counter(
    "llm_calls_total",
    "LLM provider calls by role, provider, and outcome",
    ("role", "provider", "outcome"),
)

LLM_CALL_DURATION = _histogram(
    "llm_call_duration_seconds",
    "LLM provider call latency in seconds",
    ("role", "provider"),
)

CACHE_LOOKUPS = _counter(
    "semantic_cache_lookups_total",
    "Semantic answer cache lookups by outcome",
    ("outcome",),
)

RATE_LIMIT_DECISIONS = _counter(
    "rate_limit_decisions_total",
    "Rate limiter decisions",
    ("outcome",),
)


def observe_http_request(method: str, path: str, status: int, duration_seconds: float) -> None:
    if HTTP_REQUEST_DURATION is not None:
        HTTP_REQUEST_DURATION.labels(method=method, path=path, status=str(status)).observe(duration_seconds)


def observe_llm_call(role: str, provider: str, outcome: str, duration_seconds: float) -> None:
    if LLM_CALLS is not None:
        LLM_CALLS.labels(role=role, provider=provider, outcome=outcome).inc()
    if LLM_CALL_DURATION is not None:
        LLM_CALL_DURATION.labels(role=role, provider=provider).observe(duration_seconds)


def observe_cache_lookup(hit: bool) -> None:
    if CACHE_LOOKUPS is not None:
        CACHE_LOOKUPS.labels(outcome="hit" if hit else "miss").inc()


def observe_rate_limit_decision(allowed: bool) -> None:
    if RATE_LIMIT_DECISIONS is not None:
        RATE_LIMIT_DECISIONS.labels(outcome="allowed" if allowed else "throttled").inc()


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
