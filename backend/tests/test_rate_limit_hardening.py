"""Memory-safety and failure-mode tests for the rate limiters."""
import time

from app.api.rate_limit import RedisSlidingWindowRateLimiter, SlidingWindowRateLimiter


def test_idle_buckets_are_swept_so_memory_does_not_grow_forever():
    limiter = SlidingWindowRateLimiter(limit_per_window=5, window_seconds=0.05)
    for i in range(500):  # 500 distinct clients, each seen once
        limiter.allow(f"client-{i}")
    time.sleep(0.12)  # everything has left the window
    limiter.allow("someone-new")  # triggers the periodic sweep
    assert len(limiter._buckets) <= 2


def test_asking_for_remaining_budget_does_not_create_a_bucket():
    limiter = SlidingWindowRateLimiter(limit_per_window=3, window_seconds=60)
    assert limiter.remaining("never-seen") == 3
    assert "never-seen" not in limiter._buckets


class _ExplodingScript:
    def __call__(self, keys, args):
        raise ConnectionError("redis went away")


class _ExplodingRedis:
    def register_script(self, body):
        return _ExplodingScript()

    def zremrangebyscore(self, *a):
        raise ConnectionError("redis went away")

    def zcard(self, key):
        raise ConnectionError("redis went away")

    def scan_iter(self, pattern):
        return []

    def delete(self, key):
        pass


def test_redis_outage_after_startup_degrades_to_in_process_limiting_instead_of_raising():
    limiter = RedisSlidingWindowRateLimiter(_ExplodingRedis(), limit_per_window=2, window_seconds=60)
    # used to raise ConnectionError straight into the request handler (HTTP 500)
    assert [limiter.allow("k") for _ in range(4)] == [True, True, False, False]
    assert limiter.remaining("k") == 0


def test_redis_limiter_still_uses_redis_when_healthy():
    from tests.test_rate_limit import FakeRedisClient

    limiter = RedisSlidingWindowRateLimiter(FakeRedisClient(), limit_per_window=1, window_seconds=60)
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False
