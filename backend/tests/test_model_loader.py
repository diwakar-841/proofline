import app.rag.model_loader as model_loader
from app.rag.model_loader import LazyModel


def test_successful_load_happens_once():
    calls = []
    lazy = LazyModel("thing", lambda: calls.append(1) or object())
    assert lazy.get() is lazy.get()
    assert len(calls) == 1


def test_a_failed_load_is_remembered_instead_of_retried_on_every_call():
    """lru_cache does not cache exceptions, so an offline install retried the
    (slow) model download on EVERY embed / rerank call."""
    attempts = []

    def factory():
        attempts.append(1)
        raise OSError("no network")

    lazy = LazyModel("thing", factory, retry_after=60)
    for _ in range(5):
        try:
            lazy.get()
        except Exception:
            pass
    assert len(attempts) == 1


def test_load_is_retried_after_the_cooldown(monkeypatch):
    attempts = []
    clock = [1000.0]
    monkeypatch.setattr(model_loader.time, "monotonic", lambda: clock[0])

    def factory():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("temporary")
        return "model"

    lazy = LazyModel("thing", factory, retry_after=60)
    try:
        lazy.get()
    except OSError:
        pass
    clock[0] += 61
    assert lazy.get() == "model"
    assert len(attempts) == 2
