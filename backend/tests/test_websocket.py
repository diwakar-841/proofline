"""Tests for the /ws/chat endpoint's guards: authentication, message size,
rate limiting, and payload validation.

These exercise `chat_ws` directly against a fake WebSocket (same style as
test_auth.py's _FakeHeaders/_FakeWebSocket) instead of a real socket, driven
via asyncio.run() rather than a pytest-asyncio plugin so no new test
dependency or config file is needed. Every scenario here is rejected before
the handler ever opens a DB session or touches the LangGraph pipeline -- so,
like the rest of this suite, these stay fast and need no real
Postgres/vector-store/LLM.

A full round trip through the pipeline (auth passes, rate limit allows, DB
session, graph execution) is deliberately out of scope for the same reason
the rest of this test suite avoids it: it would need a real Postgres
instance and a real or heavily mocked LangGraph invocation, which this
project's tests don't currently set up anywhere (see test_pipeline_routing.py
/ test_pipeline_cache.py, which exercise the graph's logic directly instead
of running it end to end).
"""
import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import WebSocketDisconnect

from app.api import websocket as ws_module
from app.config import settings


def _run(coro):
    return asyncio.run(coro)


class _FakeHeaders(dict):
    def get(self, key, default=""):
        return super().get(key.lower(), default)


class _FakeWebSocket:
    """Feeds `messages` to receive_text() one at a time, then raises
    WebSocketDisconnect once exhausted -- mirroring a client that sends a
    few frames and disconnects. Records everything sent back and any
    accept()/close() call so tests can assert on them."""

    def __init__(self, messages, headers=None, query_params=None, client_host="1.2.3.4"):
        self.headers = _FakeHeaders(headers or {})
        self.query_params = query_params or {}
        self.client = SimpleNamespace(host=client_host)
        self._incoming = list(messages)
        self.sent: list[dict] = []
        self.accepted = False
        self.closed = None

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)

    async def receive_text(self) -> str:
        if not self._incoming:
            raise WebSocketDisconnect(code=1000)
        return self._incoming.pop(0)

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)


class _AlwaysAllow:
    def allow(self, key: str) -> bool:
        return True


class _AlwaysBlock:
    def allow(self, key: str) -> bool:
        return False


@pytest.fixture(autouse=True)
def _authorized_and_unthrottled(monkeypatch):
    """Most scenarios below test a guard that runs *after* auth/rate-limit,
    so default both open unless a test overrides them."""
    monkeypatch.setattr(ws_module, "websocket_authorized", lambda websocket: True)
    monkeypatch.setattr(ws_module, "get_chat_rate_limiter", lambda: _AlwaysAllow())


def test_unauthorized_connection_is_closed_before_accept(monkeypatch):
    monkeypatch.setattr(ws_module, "websocket_authorized", lambda websocket: False)
    fake = _FakeWebSocket([])

    _run(ws_module.chat_ws(fake))

    assert fake.accepted is False
    assert fake.closed == (1008, "authentication required")


def test_oversized_message_is_rejected_without_being_parsed(monkeypatch):
    monkeypatch.setattr(settings, "max_chat_body_bytes", 32)
    huge_payload = json.dumps({"query": "x" * 200})
    fake = _FakeWebSocket([huge_payload])

    _run(ws_module.chat_ws(fake))

    assert fake.accepted is True
    assert fake.sent == [{"type": "error", "message": "message too large"}]


def test_rate_limited_client_gets_an_error_and_the_turn_is_dropped(monkeypatch):
    monkeypatch.setattr(ws_module, "get_chat_rate_limiter", lambda: _AlwaysBlock())
    fake = _FakeWebSocket([json.dumps({"query": "how many days is the refund window?"})])

    _run(ws_module.chat_ws(fake))

    assert fake.sent == [{"type": "error", "message": "rate limit exceeded"}]


def test_malformed_json_is_rejected():
    fake = _FakeWebSocket(["not valid json {{"])

    _run(ws_module.chat_ws(fake))

    assert fake.sent == [{"type": "error", "message": "payload must be valid JSON"}]


def test_non_object_json_payload_is_rejected():
    fake = _FakeWebSocket([json.dumps(["a", "list", "not", "an", "object"])])

    _run(ws_module.chat_ws(fake))

    assert fake.sent == [{"type": "error", "message": "payload must be an object"}]


def test_empty_query_is_rejected():
    fake = _FakeWebSocket([json.dumps({"query": "   "})])

    _run(ws_module.chat_ws(fake))

    assert fake.sent == [{"type": "error", "message": "query is empty or too long"}]


def test_query_over_the_character_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "max_query_chars", 10)
    fake = _FakeWebSocket([json.dumps({"query": "this query is definitely too long"})])

    _run(ws_module.chat_ws(fake))

    assert fake.sent == [{"type": "error", "message": "query is empty or too long"}]


def test_client_disconnecting_before_sending_anything_closes_cleanly():
    fake = _FakeWebSocket([])

    _run(ws_module.chat_ws(fake))  # must not raise

    assert fake.accepted is True
    assert fake.sent == []


class _BinaryThenDisconnect(_FakeWebSocket):
    """First receive_text() fails the way Starlette does for a binary frame."""

    async def receive_text(self) -> str:
        if not getattr(self, "_binary_sent", False):
            self._binary_sent = True
            raise KeyError("text")
        return await super().receive_text()


def test_binary_frame_gets_an_error_and_the_connection_stays_open():
    fake = _BinaryThenDisconnect([])

    _run(ws_module.chat_ws(fake))

    assert fake.sent == [{"type": "error", "message": "only text messages are supported"}]


def test_event_queue_delivers_worker_thread_events_in_order():
    """Replaces `await asyncio.to_thread(queue.get)`, which parked a second
    executor thread per in-flight turn and could deadlock the whole pool."""

    async def scenario():
        queue = ws_module._ThreadSafeEventQueue(asyncio.get_running_loop())

        def worker():
            for index in range(3):
                queue.put(("step", index, None))
            queue.put(("done", "final", None))

        task = asyncio.create_task(asyncio.to_thread(worker))
        received = [await queue.get() for _ in range(4)]
        await task
        return received

    assert [item[1] for item in _run(scenario())] == [0, 1, 2, "final"]


def test_many_concurrent_turns_do_not_starve_a_small_thread_pool():
    import concurrent.futures
    import time

    async def scenario():
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=4))

        def worker(event_queue):
            time.sleep(0.05)
            event_queue.put(("step", "n", "d"))
            event_queue.put(("done", {"answer": "ok"}, None))

        async def one_turn():
            return await ws_module._run_streamed(_FakeWebSocket([]), worker)

        return await asyncio.wait_for(asyncio.gather(*[one_turn() for _ in range(24)]), timeout=20)

    results = _run(scenario())
    assert all(result == {"answer": "ok"} for result in results)
