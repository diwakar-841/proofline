"""Unit tests for the local (non-Qdrant) vector store backend: dense search
correctness, modality filtering, hybrid fusion, deletion, and the
restart-safe JSON persistence. These force VECTOR_STORE_MODE=memory so they
never require a running Qdrant instance."""
import pytest

from app.config import settings
from app.rag.chunking import Chunk
from app.rag.vector_store import VectorStore


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vector_store_mode", "memory")
    monkeypatch.setattr(settings, "local_index_path", str(tmp_path / "index.json"))
    return VectorStore()


def _chunks():
    return [
        Chunk(text="Qdrant is the vector database used in production.", modality="text", metadata={"source": "a.txt"}),
        Chunk(text="The self-correcting loop rewrites weak queries.", modality="text", metadata={"source": "a.txt"}),
        Chunk(text="Unrelated cooking recipe about pasta.", modality="text", metadata={"source": "b.txt"}),
    ]


def test_uses_local_backend_when_configured_for_memory(local_store):
    assert local_store.client is None
    assert local_store.status()["backend"] == "local-durable"


def test_search_returns_most_similar_chunk_first(local_store):
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks(), document_id="doc-a")
    results = local_store.search(embed_query("what vector database is used"), top_k=3)
    assert len(results) == 3
    assert "Qdrant" in results[0]["text"]
    assert "vector" not in results[0]  # raw embedding must never leak into the payload


def test_search_respects_top_k(local_store):
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks(), document_id="doc-a")
    assert len(local_store.search(embed_query("anything"), top_k=1)) == 1
    assert len(local_store.search(embed_query("anything"), top_k=100)) == 3


def test_search_on_empty_store_returns_empty_list(local_store):
    from app.rag.embeddings import embed_query

    assert local_store.search(embed_query("anything"), top_k=5) == []


def test_modality_filter_only_returns_matching_chunks(local_store):
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks(), document_id="doc-a")
    image_chunk = [Chunk(text="a red bicycle", modality="image", image_bytes=b"fake", metadata={"source": "c.png", "caption": "a red bicycle"})]
    local_store.add_chunks(image_chunk, document_id="doc-c")

    text_only = local_store.search(embed_query("bicycle"), top_k=5, modality="text")
    image_only = local_store.search(embed_query("bicycle"), top_k=5, modality="image")
    assert all(r["modality"] == "text" for r in text_only)
    assert len(image_only) == 1 and image_only[0]["caption"] == "a red bicycle"


def test_lexical_search_matches_on_token_overlap(local_store):
    local_store.add_chunks(_chunks(), document_id="doc-a")
    hits = local_store.search_lexical("vector database", top_k=3)
    assert hits
    assert "Qdrant" in hits[0]["text"]


def test_hybrid_search_never_exceeds_top_k(local_store):
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks(), document_id="doc-a")
    hits = local_store.search_hybrid("vector database", embed_query("vector database"), top_k=2, strategy="hybrid")
    assert len(hits) <= 2


def test_delete_document_removes_only_its_own_chunks(local_store):
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks()[:2], document_id="doc-a")
    local_store.add_chunks(_chunks()[2:], document_id="doc-b")
    local_store.delete_document("doc-a")

    remaining = local_store.search(embed_query("anything"), top_k=10)
    assert all(r.get("document_id") != "doc-a" for r in remaining)
    assert any(r.get("document_id") == "doc-b" for r in remaining)


def test_valid_document_ids_filters_out_orphaned_chunks_even_without_delete(local_store):
    """Defense-in-depth: search/search_hybrid must never surface a chunk
    whose document_id isn't in the caller-supplied set of currently active
    documents, regardless of whether delete_document was ever called. This
    is what protects chat retrieval against an index that has drifted out
    of sync with the documents table (e.g. two processes with different
    CWDs each persisting to a different local index file)."""
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks()[:2], document_id="doc-a")
    local_store.add_chunks(_chunks()[2:], document_id="doc-b")

    # doc-a's chunks are still physically present in the store...
    everything = local_store.search(embed_query("anything"), top_k=10)
    assert any(r.get("document_id") == "doc-a" for r in everything)

    # ...but a caller that only considers doc-b "currently active" (e.g.
    # because doc-a was deleted from the DB) never sees doc-a's chunks.
    filtered = local_store.search(embed_query("anything"), top_k=10, valid_document_ids={"doc-b"})
    assert all(r.get("document_id") != "doc-a" for r in filtered)
    assert any(r.get("document_id") == "doc-b" for r in filtered)


def test_valid_document_ids_filters_lexical_search(local_store):
    local_store.add_chunks(_chunks()[:2], document_id="doc-a")
    local_store.add_chunks(_chunks()[2:], document_id="doc-b")

    hits = local_store.search_lexical("vector database", top_k=5, valid_document_ids={"doc-b"})
    assert all(hit.get("document_id") != "doc-a" for hit in hits)


def test_valid_document_ids_filters_hybrid_search(local_store):
    from app.rag.embeddings import embed_query

    local_store.add_chunks(_chunks()[:2], document_id="doc-a")
    local_store.add_chunks(_chunks()[2:], document_id="doc-b")

    hits = local_store.search_hybrid(
        "vector database",
        embed_query("vector database"),
        top_k=5,
        valid_document_ids={"doc-b"},
    )
    assert all(hit.get("document_id") != "doc-a" for hit in hits)


def test_local_index_path_is_anchored_to_backend_root_not_cwd(monkeypatch, tmp_path):
    """A relative LOCAL_INDEX_PATH must resolve to the same file regardless
    of the process's current working directory, or two launches from
    different directories silently diverge (see VectorStore.__init__)."""
    import os
    from pathlib import Path

    monkeypatch.setattr(settings, "vector_store_mode", "memory")
    monkeypatch.setattr(settings, "local_index_path", "./data/relative-index.json")

    original_cwd = os.getcwd()
    other_cwd = tmp_path / "some_other_launch_directory"
    other_cwd.mkdir()
    try:
        os.chdir(other_cwd)
        store = VectorStore()
    finally:
        os.chdir(original_cwd)

    backend_root = Path(__file__).resolve().parents[1]  # backend/tests/.. -> backend/
    assert store._index_path == (backend_root / "data" / "relative-index.json").resolve()
    assert not str(store._index_path).startswith(str(other_cwd))


def test_local_index_persists_across_instances(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vector_store_mode", "memory")
    monkeypatch.setattr(settings, "local_index_path", str(tmp_path / "index.json"))

    first = VectorStore()
    first.add_chunks(_chunks(), document_id="doc-a")

    second = VectorStore()
    assert len(second._memory) == len(first._memory)
    assert sorted(item["id"] for item in first._memory) == sorted(item["id"] for item in second._memory)


def test_corrupt_local_index_does_not_crash_startup(tmp_path, monkeypatch):
    index_path = tmp_path / "index.json"
    index_path.write_text("not valid json")
    monkeypatch.setattr(settings, "vector_store_mode", "memory")
    monkeypatch.setattr(settings, "local_index_path", str(index_path))

    store = VectorStore()
    assert store._memory == []
    assert index_path.read_text() == "not valid json"  # preserved for diagnosis, not overwritten
