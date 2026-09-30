"""Sliding-window rate limiter, with an optional distributed backend.

Both the REST chat endpoint and the streaming websocket endpoint hit the
*same* limiter instance, keyed by client IP. Previously only the REST route
was throttled, so a client could bypass the limit entirely by opening a
websocket connection and sending queries as fast as the pipeline could churn
through them. Sharing one limiter closes that gap without duplicating the
bookkeeping logic in two places.

Two backends are available, selected by `settings.rate_limit_backend`:

- "memory" (default): the original process-local limiter. Correct for a
  single-process/Termux install, meaningless once you run more than one
  process or replica behind a load balancer -- each process would enforce
  its own independent budget, so the *effective* limit becomes
  `limit * process_count`.
- "redis": backed by a Redis sorted set and a Lua script (see
  `RedisSlidingWindowRateLimiter`), so every process/replica pointed at the
  same Redis instance shares one real budget per key. If Redis is
  unreachable or misconfigured at startup, this fails open to the in-memory
  limiter rather than taking the whole API down over a sidecar cache being
  unavailable -- matching the fail-soft philosophy agents/llm.py already
  uses for LLM provider outages.
"""
from __future__ import annotations

from collections import defaultdict, deque
import logging
from threading import Lock
import time
import uuid

from app.observability.metrics import observe_rate_limit_decision

try:
    import redis as _redis
except ImportError:  # pragma: no cover - optional dependency, see requirements-redis.txt
    _redis = None

logger = logging.getLogger(__name__)


def client_identifier(headers, direct_host: str | None) -> str:
    """Resolve the key used for per-client rate limiting on both /api/chat
    and /ws/chat.

    Default (`TRUST_PROXY_HEADERS=false`, the safe default): use the
    direct TCP peer address as-is. This is correct when the app is
    reachable directly -- trusting a client-supplied header in that setup
    would let any client pick its own rate-limit identity for free by
    just sending a different X-Forwarded-For value.

    Behind a reverse proxy or load balancer (nearly every real production
    deployment), the direct TCP peer is the proxy itself, so every distinct
    client would collapse onto that one address and share a single budget
    -- the limiter would effectively rate-limit "everyone" rather than
    "each client". Set `TRUST_PROXY_HEADERS=true` there so the *first*
    address in X-Forwarded-For (the original client, as recorded by the
    nearest trusted proxy) is used instead, falling back to X-Real-IP for
    proxies that only set that one. Only enable this when every request
    genuinely passes through a proxy you control that sets or overwrites
    these headers itself -- otherwise this flips the vulnerability the
    default avoids, letting any direct caller spoof its identity via a
    header instead of by reconnecting.
    """
    from app.config import settings  # deferred, see get_chat_rate_limiter below

    if settings.trust_proxy_headers:
        forwarded = headers.get("x-forwarded-for", "")
        if forwarded:
            first = forwarded.split(",")[0].strip()
            if first:
                return first
        real_ip = headers.get("x-real-ip", "")
        if real_ip.strip():
            return real_ip.strip()
    return direct_host or "unknown"


class SlidingWindowRateLimiter:
    """Fixed-budget sliding window: at most `limit` calls per `window` seconds per key."""

    def __init__(self, limit_per_window: int, window_seconds: float = 60.0) -> None:
        if limit_per_window <= 0:
            raise ValueError("limit_per_window must be greater than zero")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero")
        self.limit = limit_per_window
        self.window = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()
        self._last_sweep = time.monotonic()

    def _sweep_locked(self, now: float) -> None:
        """Drop buckets whose newest hit has left the window. Without this every
        distinct client key ever seen (an IP, or a spoofed X-Forwarded-For when
        proxy headers are trusted) kept a deque in memory forever. Caller must
        hold `self._lock`; runs at most once per window."""
        if now - self._last_sweep < self.window:
            return
        self._last_sweep = now
        for key in [k for k, bucket in self._buckets.items() if not bucket or now - bucket[-1] > self.window]:
            del self._buckets[key]

    def allow(self, key: str) -> bool:
        """Record an attempt for `key`, returning whether it is within budget."""
        now = time.monotonic()
        with self._lock:
            self._sweep_locked(now)
            bucket = self._buckets[key]
            while bucket and now - bucket[0] > self.window:
                bucket.popleft()
            if len(bucket) >= self.limit:
                observe_rate_limit_decision(allowed=False)
                return False
            bucket.append(now)
            observe_rate_limit_decision(allowed=True)
            return True

    def remaining(self, key: str) -> int:
        """How many calls `key` has left in the current window (does not consume budget)."""
        now = time.monotonic()
        with self._lock:
            # .get(): indexing the defaultdict would create (and leak) an empty
            # bucket for every key that merely asked how much budget it had.
            bucket = self._buckets.get(key, ())
            active = sum(1 for t in bucket if now - t <= self.window)
            return max(0, self.limit - active)

    def reset(self) -> None:
        """Clear all bucket state. Primarily useful for tests."""
        with self._lock:
            self._buckets.clear()


class RedisSlidingWindowRateLimiter:
    """Sliding-window limiter backed by a Redis sorted set, shared across
    every process/replica pointed at the same Redis instance.

    The check-then-increment sequence (drop entries older than the window,
    count what's left, add the new entry if under budget) has to be atomic,
    or two requests arriving at the same instant on two different processes
    could both read "9 of 10 used" and both get admitted, pushing the true
    count to 11. A Lua script executes atomically inside Redis (Redis is
    single-threaded per script execution), which is the standard way to get
    a correct distributed sliding window without a second round trip for a
    distributed lock.
    """

    _ALLOW_SCRIPT = """
    local key = KEYS[1]
    local now = tonumber(ARGV[1])
    local window = tonumber(ARGV[2])
    local limit = tonumber(ARGV[3])
    local member = ARGV[4]

    redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
    local count = redis.call('ZCARD', key)
    if count < limit then
        redis.call('ZADD', key, now, member)
        redis.call('EXPIRE', key, math.ceil(window))
        return 1
    else
        return 0
    end
    """

    def __init__(self, redis_client, limit_per_window: int, window_seconds: float = 60.0, key_prefix: str = "ratelimit:") -> None:
        if limit_per_window <= 0:
            raise ValueError("limit_per_window must be greater than zero")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero")
        self.limit = limit_per_window
        self.window = window_seconds
        self.key_prefix = key_prefix
        self._client = redis_client
        self._script = redis_client.register_script(self._ALLOW_SCRIPT)
        # Used only while Redis is failing at runtime (see allow()).
        self._fallback = SlidingWindowRateLimiter(limit_per_window, window_seconds)
        self._last_error_log = 0.0

    def _log_redis_failure(self, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._last_error_log > 30:  # don't flood the log during an outage
            self._last_error_log = now
            logger.warning("rate limiter: Redis unavailable (%s: %s); using per-process fallback", type(exc).__name__, exc)

    def allow(self, key: str) -> bool:
        now = time.time()
        # Sorted-set members must be unique; two calls landing in the same
        # process within the same float tick would otherwise collide and
        # silently deduplicate into a single entry.
        member = f"{now}:{uuid.uuid4()}"
        try:
            allowed = bool(int(self._script(keys=[self.key_prefix + key], args=[now, self.window, self.limit, member])))
        except Exception as exc:
            # Only construction used to fail open. A Redis blip *after* startup
            # raised straight out of here and turned every chat request into a
            # 500. Degrade to the per-process limiter instead.
            self._log_redis_failure(exc)
            return self._fallback.allow(key)
        observe_rate_limit_decision(allowed=allowed)
        return allowed

    def remaining(self, key: str) -> int:
        now = time.time()
        full_key = self.key_prefix + key
        try:
            self._client.zremrangebyscore(full_key, "-inf", now - self.window)
            count = self._client.zcard(full_key)
        except Exception as exc:
            self._log_redis_failure(exc)
            return self._fallback.remaining(key)
        return max(0, self.limit - int(count))

    def reset(self) -> None:
        """Clear all bucket state. Primarily useful for tests."""
        self._fallback.reset()
        for full_key in self._client.scan_iter(f"{self.key_prefix}*"):
            self._client.delete(full_key)


_chat_limiter: "SlidingWindowRateLimiter | RedisSlidingWindowRateLimiter | None" = None


def get_chat_rate_limiter() -> "SlidingWindowRateLimiter | RedisSlidingWindowRateLimiter":
    """Lazily build the process-wide limiter used for both /api/chat and /ws/chat."""
    global _chat_limiter
    if _chat_limiter is None:
        from app.config import settings  # deferred so this module has zero import-time deps

        if settings.rate_limit_backend == "redis" and _redis is None:
            # RATE_LIMIT_BACKEND=redis was requested but the optional `redis`
            # package (see requirements-redis.txt) isn't installed. This used
            # to fall through to the else branch below with zero logging, so
            # a multi-replica deployment that believed it had one shared
            # rate-limit budget was silently enforcing `limit * replica_count`
            # instead -- the exact failure mode this backend exists to avoid.
            # Warn loudly so the misconfiguration is visible at startup
            # rather than discovered later as "why did the limit not apply".
            logger.warning(
                "RATE_LIMIT_BACKEND=redis is set but the 'redis' package is not "
                "installed; falling back to the per-process in-memory limiter. "
                "Install requirements-redis.txt to enable a shared budget across replicas."
            )
        if settings.rate_limit_backend == "redis" and _redis is not None:
            try:
                client = _redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=2)
                client.ping()
                _chat_limiter = RedisSlidingWindowRateLimiter(client, settings.rate_limit_per_minute)
            except Exception as exc:
                # Redis is unreachable/misconfigured right now -- fail open to
                # the single-process limiter rather than taking the whole API
                # down because a sidecar cache isn't up yet. Logged (unlike
                # before) so this is diagnosable instead of a silent downgrade.
                logger.warning(
                    "rate limiter: could not connect to Redis at startup (%s: %s); "
                    "using per-process fallback until it becomes reachable",
                    type(exc).__name__,
                    exc,
                )
                _chat_limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)
        else:
            _chat_limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)
    return _chat_limiter
