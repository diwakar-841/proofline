"""Unit tests for the sliding-window limiter shared by the REST chat route
and the /ws/chat websocket -- pure logic, no FastAPI/network involved."""
import time

import pytest

from app.api.rate_limit import SlidingWindowRateLimiter, client_identifier, get_chat_rate_limiter
from app.config import settings


class _FakeHeaders(dict):
    def get(self, key, default=""):
        return super().get(key.lower(), default)


# --- client_identifier ---


def test_client_identifier_uses_direct_host_when_proxy_headers_not_trusted(monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", False)
    headers = _FakeHeaders({"x-forwarded-for": "9.9.9.9"})
    # Even though a forwarded header is present, an untrusted deployment
    # must ignore it -- otherwise any direct caller could pick its own
    # rate-limit identity just by sending that header.
    assert client_identifier(headers, "1.2.3.4") == "1.2.3.4"


def test_client_identifier_falls_back_to_unknown_with_no_client_and_headers_untrusted():
    assert client_identifier(_FakeHeaders({}), None) == "unknown"


def test_client_identifier_uses_first_forwarded_address_when_trusted(monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    # X-Forwarded-For is a comma-separated hop chain; the first entry is the
    # original client as recorded by the nearest trusted proxy.
    headers = _FakeHeaders({"x-forwarded-for": "203.0.113.5, 10.0.0.1, 10.0.0.2"})
    assert client_identifier(headers, "10.0.0.1") == "203.0.113.5"


def test_client_identifier_falls_back_to_real_ip_when_trusted_and_no_forwarded_for(monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    headers = _FakeHeaders({"x-real-ip": "203.0.113.9"})
    assert client_identifier(headers, "10.0.0.1") == "203.0.113.9"


def test_client_identifier_trusted_but_no_proxy_headers_falls_back_to_direct_host(monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    assert client_identifier(_FakeHeaders({}), "10.0.0.1") == "10.0.0.1"


def test_allows_up_to_the_limit_then_blocks():
    limiter = SlidingWindowRateLimiter(limit_per_window=3, window_seconds=60)
    key = "1.2.3.4"
    results = [limiter.allow(key) for _ in range(5)]
    assert results == [True, True, True, False, False]


def test_different_keys_have_independent_budgets():
    limiter = SlidingWindowRateLimiter(limit_per_window=1, window_seconds=60)
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False
    assert limiter.allow("b") is True  # unaffected by "a"'s budget


def test_budget_recovers_after_the_window_elapses():
    limiter = SlidingWindowRateLimiter(limit_per_window=2, window_seconds=0.15)
    key = "client"
    assert limiter.allow(key) is True
    assert limiter.allow(key) is True
    assert limiter.allow(key) is False
    time.sleep(0.2)
    assert limiter.allow(key) is True


def test_remaining_reflects_consumed_budget_without_consuming_more():
    limiter = SlidingWindowRateLimiter(limit_per_window=3, window_seconds=60)
    key = "client"
    limiter.allow(key)
    limiter.allow(key)
    assert limiter.remaining(key) == 1
    assert limiter.remaining(key) == 1  # calling remaining() must not consume budget


def test_reset_clears_all_state():
    limiter = SlidingWindowRateLimiter(limit_per_window=1, window_seconds=60)
    limiter.allow("a")
    limiter.reset()
    assert limiter.remaining("a") == 1


@pytest.mark.parametrize("bad_kwargs", [{"limit_per_window": 0}, {"window_seconds": 0}])
def test_rejects_non_positive_configuration(bad_kwargs):
    kwargs = {"limit_per_window": 5, "window_seconds": 60}
    kwargs.update(bad_kwargs)
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(**kwargs)


def test_get_chat_rate_limiter_is_a_process_wide_singleton():
    # Both /api/chat and /ws/chat call this, and must share one limiter so a
    # client can't dodge the REST limit by switching to the websocket.
    assert get_chat_rate_limiter() is get_chat_rate_limiter()


class _FakeScript:
    """Stands in for redis.client.Script: runs the same check-then-write
    logic the real Lua script performs, against the fake in-process sorted
    sets below, so RedisSlidingWindowRateLimiter's calling contract is
    tested without a real Redis server."""

    def __init__(self, client: "FakeRedisClient") -> None:
        self._client = client

    def __call__(self, keys, args):
        key = keys[0]
        now, window, limit, member = float(args[0]), float(args[1]), int(args[2]), args[3]
        zset = self._client._data.setdefault(key, {})
        cutoff = now - window
        for stale_member in [m for m, score in zset.items() if score < cutoff]:
            del zset[stale_member]
        if len(zset) < limit:
            zset[member] = now
            return 1
        return 0


class FakeRedisClient:
    """Minimal in-process stand-in for redis.Redis -- only the sorted-set and
    script operations RedisSlidingWindowRateLimiter actually calls. Not a
    general Redis emulator."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, float]] = {}

    def register_script(self, script_body: str) -> _FakeScript:
        return _FakeScript(self)

    def zremrangebyscore(self, key, min_score, max_score) -> None:
        zset = self._data.get(key, {})
        cutoff = float(max_score)
        for member in [m for m, score in zset.items() if score < cutoff]:
            del zset[member]

    def zcard(self, key) -> int:
        return len(self._data.get(key, {}))

    def scan_iter(self, pattern: str):
        prefix = pattern.rstrip("*")
        return [k for k in list(self._data.keys()) if k.startswith(prefix)]

    def delete(self, key) -> None:
        self._data.pop(key, None)


def test_redis_limiter_allows_up_to_the_limit_then_blocks():
    from app.api.rate_limit import RedisSlidingWindowRateLimiter

    limiter = RedisSlidingWindowRateLimiter(FakeRedisClient(), limit_per_window=3, window_seconds=60)
    key = "1.2.3.4"
    results = [limiter.allow(key) for _ in range(5)]
    assert results == [True, True, True, False, False]


def test_redis_limiter_remaining_reflects_consumed_budget():
    from app.api.rate_limit import RedisSlidingWindowRateLimiter

    limiter = RedisSlidingWindowRateLimiter(FakeRedisClient(), limit_per_window=3, window_seconds=60)
    limiter.allow("client")
    limiter.allow("client")
    assert limiter.remaining("client") == 1


def test_redis_limiter_reset_clears_state():
    from app.api.rate_limit import RedisSlidingWindowRateLimiter

    limiter = RedisSlidingWindowRateLimiter(FakeRedisClient(), limit_per_window=1, window_seconds=60)
    limiter.allow("a")
    limiter.reset()
    assert limiter.remaining("a") == 1


@pytest.mark.parametrize("bad_kwargs", [{"limit_per_window": 0}, {"window_seconds": 0}])
def test_redis_limiter_rejects_non_positive_configuration(bad_kwargs):
    from app.api.rate_limit import RedisSlidingWindowRateLimiter

    kwargs = {"limit_per_window": 5, "window_seconds": 60}
    kwargs.update(bad_kwargs)
    with pytest.raises(ValueError):
        RedisSlidingWindowRateLimiter(FakeRedisClient(), **kwargs)


def test_chat_limiter_fails_open_to_memory_when_redis_is_unreachable(monkeypatch):
    """settings.rate_limit_backend='redis' pointed at an address nothing is
    listening on (or the redis package not being installed at all) must
    never take the API down -- get_chat_rate_limiter() should fall back to
    the in-memory limiter instead of raising."""
    from app import config
    from app.api import rate_limit

    monkeypatch.setattr(config.settings, "rate_limit_backend", "redis")
    monkeypatch.setattr(config.settings, "redis_url", "redis://127.0.0.1:1/0")  # nothing listens on port 1
    previous = rate_limit._chat_limiter
    rate_limit._chat_limiter = None
    try:
        limiter = rate_limit.get_chat_rate_limiter()
        assert isinstance(limiter, SlidingWindowRateLimiter)
    finally:
        rate_limit._chat_limiter = previous
