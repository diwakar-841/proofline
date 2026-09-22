"""Qdrant-backend code paths, exercised against a tiny in-process fake client
(no server, no qdrant-client install needed)."""
import threading
from types import SimpleNamespace


import app.rag.vector_store as vs
from app.rag.chunking import Chunk


class _Q:
    class FieldCondition:
        def __init__(self, key, match):
            self.key, self.match = key, match

    class MatchValue:
        def __init__(self, value):
            self.value = value

    class MatchAny:
        def __init__(self, any):
            self.any = any

    class Filter:
        def __init__(self, must):
            self.must = must

    class PointStruct:
        def __init__(self, id, vector, payload):
            self.id, self.vector, self.payload = id, vector, payload


def _point(i, doc):
    return SimpleNamespace(id=i, score=0.9, payload={"document_id": doc, "text": f"qdrant chunk {i}", "modality": "text"})


class FakeQdrant:
    def __init__(self, n=600):
        self.calls = []
        self.data = [_point(i, "d1" if i % 2 else "d2") for i in range(n)]

    def query_points(self, collection_name, query, limit, query_filter, with_payload):
        self.calls.append(("query_points", limit))
        return SimpleNamespace(points=self.data[:limit])

    def upsert(self, collection_name, points, wait):
        self.calls.append(("upsert", len(points)))

    def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
        wanted = None
        for cond in scroll_filter.must if scroll_filter else []:
            if cond.key == "document_id":
                wanted = set(cond.match.any)
        pool = [p for p in self.data if wanted is None or p.payload["document_id"] in wanted]
        start = offset or 0
        page = pool[start : start + limit]
        self.calls.append(("scroll", len(page)))
        return page, (start + limit if start + limit < len(pool) else None)


class OnlyLegacySearch:
    """qdrant-client < 1.10 style: search() exists, query_points() does not."""

    def __init__(self):
        self.calls = []

    def search(self, collection_name, query_vector, limit, query_filter):
        self.calls.append("search")
        return [SimpleNamespace(id=1, score=0.5, payload={"text": "x"})]


class Forbidden:
    """Fails the test if the backend is contacted at all."""

    def __getattr__(self, name):
        raise AssertionError(f"backend must not be contacted ({name})")


def _store(client, monkeypatch):
    monkeypatch.setattr(vs, "qmodels", _Q)
    store = vs.VectorStore.__new__(vs.VectorStore)
    store._lock = threading.RLock()
    store._memory, store._lexical, store._matrix, store._matrix_dirty = [], [], None, True
    store.client = client
    return store


def test_uses_query_points_on_current_clients(monkeypatch):
    client = FakeQdrant()
    hits = _store(client, monkeypatch).search([0.1] * 8, 5)
    assert len(hits) == 5 and client.calls == [("query_points", 5)]


def test_falls_back_to_legacy_search_on_old_clients(monkeypatch):
    client = OnlyLegacySearch()
    assert _store(client, monkeypatch).search([0.1] * 8, 3)[0]["text"] == "x"
    assert client.calls == ["search"]


def test_empty_allow_list_never_reaches_the_backend(monkeypatch):
    """No documents must mean no results -- never 'no filter'."""
    store = _store(Forbidden(), monkeypatch)
    assert store.search([0.1] * 8, 5, valid_document_ids=set()) == []
    assert store.search_lexical("qdrant chunk", 5, valid_document_ids=set()) == []


def test_lexical_search_filters_by_tenant_inside_qdrant_and_paginates(monkeypatch):
    client = FakeQdrant()
    hits = _store(client, monkeypatch).search_lexical("qdrant chunk", 5, valid_document_ids={"d1"})
    assert hits and all(h["document_id"] == "d1" for h in hits)
    # 300 matching chunks were scanned in pages (256 + 44), not just the first 200 of the collection
    assert [n for kind, n in client.calls if kind == "scroll"] == [256, 44]


def test_upserts_are_batched(monkeypatch):
    client = FakeQdrant(n=0)
    store = _store(client, monkeypatch)
    store.add_chunks([Chunk(text=f"t{i}", modality="text", metadata={"source": "a"}) for i in range(300)], "doc-x")
    assert [n for kind, n in client.calls if kind == "upsert"] == [128, 128, 44]


def test_dense_strategy_skips_the_lexical_scan(monkeypatch):
    client = FakeQdrant()
    _store(client, monkeypatch).search_hybrid("q", [0.1] * 8, 3, strategy="dense", valid_document_ids={"d1"})
    assert all(kind != "scroll" for kind, _ in client.calls)


def test_lexical_strategy_skips_dense_search(monkeypatch):
    client = FakeQdrant()
    _store(client, monkeypatch).search_hybrid("qdrant", [0.1] * 8, 3, strategy="lexical", valid_document_ids={"d1"})
    assert all(kind != "query_points" for kind, _ in client.calls)


def test_corrupt_index_is_left_in_place_and_a_backup_copy_is_made(tmp_path, monkeypatch):
    from app.config import settings

    index = tmp_path / "index.json"
    index.write_text("not valid json")
    monkeypatch.setattr(settings, "vector_store_mode", "memory")
    monkeypatch.setattr(settings, "local_index_path", str(index))
    vs.VectorStore()
    assert index.read_text() == "not valid json"
    backups = list(tmp_path.glob("index.json.corrupt-*"))
    assert len(backups) == 1 and backups[0].read_text() == "not valid json"
