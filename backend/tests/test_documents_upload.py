import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import routes_documents
from app.config import settings
from app.db.models import Document
from app.db.session import Base
from app.rag.embeddings import embed_query
from app.rag.vector_store import VectorStore

RESUME = (
    b"Diwakar S\nVellore, Tamil Nadu\nEDUCATION\nVellore Institute of Technology, B.Sc. Computer Science\n"
    b"PROJECTS\nChatly - real-time chat app. Civic Ledger - blockchain e-voting system.\n"
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vector_store_mode", "memory")
    monkeypatch.setattr(settings, "local_index_path", str(tmp_path / "index.json"))
    vector_store = VectorStore()
    monkeypatch.setattr(routes_documents, "get_vector_store", lambda: vector_store)
    return vector_store


def _upload(db, content=RESUME, filename="resume.txt", content_type="text/plain", owner=None):
    return routes_documents._ingest_document_with_session(db, owner, filename, content_type, content, None)


def _search(store, question):
    return store.search(embed_query(question), top_k=5)


def test_upload_indexes_the_file_and_makes_it_searchable(db, store):
    result = _upload(db)

    assert result["filename"] == "resume.txt"
    assert result["chunks_indexed"] >= 1
    assert "deduplicated" not in result
    assert store.has_document(result["document_id"]) is True
    hits = _search(store, "Which projects are listed?")
    assert any("Chatly" in hit["text"] for hit in hits)
    row = db.query(Document).one()
    assert row.status == "completed"
    assert row.num_chunks == result["chunks_indexed"]


def test_uploading_the_same_file_again_is_deduplicated(db, store):
    first = _upload(db)
    second = _upload(db)

    assert second["deduplicated"] is True
    assert second["document_id"] == first["document_id"]
    assert db.query(Document).count() == 1


def test_same_file_for_different_owners_is_not_shared(db, store):
    first = _upload(db, owner="user-a")
    second = _upload(db, owner="user-b")

    assert second["document_id"] != first["document_id"]
    assert "deduplicated" not in second
    assert db.query(Document).count() == 2


def test_reupload_repairs_a_document_whose_vectors_are_missing(db, store):
    first = _upload(db)
    store.delete_document(first["document_id"])
    assert store.has_document(first["document_id"]) is False
    assert _search(store, "Which projects are listed?") == []

    repaired = _upload(db)

    assert "deduplicated" not in repaired
    assert repaired["document_id"] == first["document_id"]
    assert repaired["chunks_indexed"] >= 1
    assert store.has_document(first["document_id"]) is True
    assert any("Chatly" in hit["text"] for hit in _search(store, "Which projects are listed?"))
    assert db.query(Document).count() == 1
    assert db.query(Document).one().status == "completed"


def test_a_repaired_document_is_deduplicated_on_the_next_upload(db, store):
    first = _upload(db)
    store.delete_document(first["document_id"])
    _upload(db)

    third = _upload(db)

    assert third["deduplicated"] is True


def test_vector_store_errors_do_not_trigger_a_reindex(db, store, monkeypatch):
    first = _upload(db)

    def broken(_document_id):
        raise RuntimeError("store unreachable")

    monkeypatch.setattr(store, "has_document", broken)

    again = _upload(db)

    assert again["deduplicated"] is True
    assert again["document_id"] == first["document_id"]


def test_empty_text_file_is_rejected_without_leaving_a_completed_row(db, store):
    with pytest.raises(HTTPException) as excinfo:
        _upload(db, content=b"   \n  ", filename="blank.txt")

    assert excinfo.value.status_code == 422
    assert all(row.status != "completed" for row in db.query(Document).all())


def test_unsupported_file_type_is_rejected(db, store):
    with pytest.raises(HTTPException) as excinfo:
        _upload(db, content=b"MZ\x90\x00", filename="tool.exe", content_type="application/octet-stream")

    assert excinfo.value.status_code == 415


def test_corrupt_pdf_is_rejected_as_unparseable(db, store):
    with pytest.raises(HTTPException) as excinfo:
        _upload(db, content=b"this is not a pdf", filename="broken.pdf", content_type="application/pdf")

    assert excinfo.value.status_code == 422
    assert db.query(Document).one().status == "failed"


def test_failed_upload_can_be_retried_with_the_same_bytes(db, store):
    with pytest.raises(HTTPException):
        _upload(db, content=b"not a pdf", filename="notes.pdf", content_type="application/pdf")
    failed = db.query(Document).one()
    assert failed.status == "failed"

    result = _upload(db, content=b"not a pdf", filename="notes.txt", content_type="text/plain")

    assert result["document_id"] == failed.id
    assert db.query(Document).count() == 1
    assert db.query(Document).one().status == "completed"
